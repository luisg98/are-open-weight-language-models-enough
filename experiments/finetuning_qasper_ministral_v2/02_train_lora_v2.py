"""LoRA fine-tuning v2 of Ministral 3 3B on 100% full-paper Qasper, with token-normalized loss
and paired-batch self-generated replay.

Fixes four diagnosed weaknesses of v1:
  1. Uses 100% full-paper training examples (train_full.jsonl), matching full-paper evaluation.
  2. Uses a single full cosine-decay epoch (or configurable epochs) with tuned LR and weight decay
     so the selected checkpoint anneals cleanly to LR -> 0 instead of stopping mid-cosine.
  3. Uses exact batch token-mean loss (reduction='sum' / T_batch) so 4-token 'unanswerable'
     targets do not receive 5x-50x larger per-token gradients than longer extractive answers.
  4. In replay mode, accumulates a paired batch of 16 replay examples (token-mean weighted by
     --replay-weight) alongside each 16-example Qasper batch, keeping the exact same Qasper
     step count, batch composition, and LR schedule as Qasper-only training.

Run with the CUDA venv (Ollama models unloaded first):
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral_v2/02_train_lora_v2.py \
        --lr 5e-5 --lora-alpha 16 --weight-decay 0.01 --epochs 1 --out lora_lr5e5
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from v2common import HF_BASE, OLLAMA, PARENT, STUDY, V1_WORK, WORK, load_ministral, read_jsonl, tokenizer

spec = importlib.util.spec_from_file_location("lfm_train", PARENT / "02_train_lora.py")
lfm_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lfm_train)
PowerSampler, energy, idle_power, encode = (
    lfm_train.PowerSampler, lfm_train.energy, lfm_train.idle_power, lfm_train.encode,
)

TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def count_target_tokens(lab: list[int]) -> int:
    return sum(1 for x in lab if x != -100)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--loss-mode", choices=("token_mean", "example_mean"), default="token_mean")
    ap.add_argument("--replay", action="store_true", help="add paired-batch self-generated replay from v1 replay.jsonl")
    ap.add_argument("--replay-weight", type=float, default=1.0, help="weight on replay token-mean loss")
    ap.add_argument("--save-mid-epoch", action="store_true", help="also save & validate at 0.5 of epoch 1")
    ap.add_argument("--skip-base-val", action="store_true", help="skip step-0 base_val_loss computation")
    ap.add_argument("--vram-cap-gib", type=float, default=15.3)
    ap.add_argument("--empty-cache", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="probe/limit steps")
    ap.add_argument("--base-dir", type=Path, default=HF_BASE)
    ap.add_argument("--qlora", action="store_true", help="use a frozen NF4 backbone")
    ap.add_argument("--train-items", type=int, help="fixed seeded subset of the v2 training rows")
    ap.add_argument("--validation-items", type=int, help="fixed seeded subset of the v2 validation rows")
    ap.add_argument("--max-sequence", type=int, help="optional total token limit with a middle crop")
    ap.add_argument("--out", required=True, help="output folder under work_ministral_v2/")
    args = ap.parse_args()
    out_dir = WORK / args.out

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    for server in sorted({"http://127.0.0.1:11434", OLLAMA}):
        try:
            for m in json.loads(urlopen(server + "/api/ps", timeout=10).read()).get("models", []):
                urlopen(Request(server + "/api/generate", data=json.dumps(
                    {"model": m["name"], "keep_alive": 0, "stream": False}).encode(),
                    headers={"Content-Type": "application/json"}), timeout=60).read()
        except Exception:
            pass
    time.sleep(3)
    p_idle = idle_power()

    if args.vram_cap_gib:
        total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_gib / total_gib), 0)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok = (
        tokenizer() if args.base_dir == HF_BASE else
        AutoTokenizer.from_pretrained(str(args.base_dir), fix_mistral_regex=True)
    )
    model = load_ministral(args.base_dir, args.qlora)
    if args.qlora:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=TARGETS, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train_rows = read_jsonl(WORK / "train_full.jsonl")
    val_rows = read_jsonl(WORK / "val_full.jsonl")
    if args.train_items is not None:
        train_rows = random.Random(args.seed).sample(train_rows, args.train_items)
    if args.validation_items is not None:
        val_rows = random.Random(args.seed).sample(val_rows, args.validation_items)

    def bounded_encoding(row):
        ids, lab = encode(tok, row)
        if args.max_sequence is None or len(ids) <= args.max_sequence:
            return ids, lab
        target_count = count_target_tokens(lab)
        prompt_budget = args.max_sequence - target_count
        if prompt_budget < 256:
            raise ValueError(f"Too little prompt space for {row['question_id']}")
        head = prompt_budget // 2
        tail = args.max_sequence - head
        return ids[:head] + ids[-tail:], lab[:head] + lab[-tail:]

    train_qasper = [bounded_encoding(r) for r in train_rows]
    val_qasper = [bounded_encoding(r) for r in val_rows]
    train_replay = [encode(tok, r) for r in read_jsonl(V1_WORK / "replay.jsonl")] if args.replay else []

    accum = args.accum
    steps_per_epoch = math.ceil(len(train_qasper) / accum)
    total_steps = steps_per_epoch * args.epochs if not args.max_steps else args.max_steps
    warmup_steps = max(1, round(args.warmup_ratio * total_steps))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )
    sched = get_cosine_schedule_with_warmup(opt, warmup_steps, total_steps)

    def target_nll_sum(ids: list[int], lab: list[int]):
        t = count_target_tokens(lab)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.qlora):
            out = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=t + 1)
        logits = out.logits[0, :-1].float()
        nll = torch.nn.functional.cross_entropy(logits, torch.tensor(ids[-t:], device="cuda"), reduction="sum")
        return nll, t

    def run_val() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids, lab in val_qasper:
                nll, k = target_nll_sum(ids, lab)
                tot += nll.item()
                n += k
        model.train()
        return tot / n

    base_val_loss = None if args.skip_base_val else run_val()
    bvl_str = f"{base_val_loss:.4f}" if base_val_loss is not None else "skipped"
    print(f"Base val_loss (step 0): {bvl_str} | steps_per_epoch={steps_per_epoch} | "
          f"total_steps={total_steps} | lr={args.lr} | alpha={args.lora_alpha} | wd={args.weight_decay} | "
          f"loss_mode={args.loss_mode} | replay={args.replay} (w={args.replay_weight})", flush=True)

    sampler = PowerSampler()
    time.sleep(1)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.monotonic()
    history = []
    if base_val_loss is not None:
        history.append({"checkpoint": "base", "epoch": 0.0, "step": 0, "val_loss": base_val_loss, "elapsed_s": 0.0, "adapter": None})
    step, tokens = 0, 0
    model.train()
    q_rng = random.Random(args.seed)
    r_rng = random.Random(args.seed + 1000)
    mid_step = steps_per_epoch // 2
    done = False

    for epoch in range(1, args.epochs + 1):
        q_order = list(range(len(train_qasper)))
        q_rng.shuffle(q_order)
        r_order = list(range(len(train_replay)))
        if r_order:
            r_rng.shuffle(r_order)

        run_q_loss, run_r_loss, run_steps = 0.0, 0.0, 0
        for b_start in range(0, len(q_order), accum):
            q_batch = [train_qasper[i] for i in q_order[b_start:b_start + accum]]
            q_total_tok = sum(count_target_tokens(lab) for _, lab in q_batch)
            q_nll_val = 0.0
            for ids, lab in q_batch:
                nll, t = target_nll_sum(ids, lab)
                if args.loss_mode == "token_mean":
                    (nll / q_total_tok).backward()
                else:
                    (nll / (t * len(q_batch))).backward()
                q_nll_val += nll.item()
                tokens += len(ids)
                if args.empty_cache:
                    torch.cuda.empty_cache()
            run_q_loss += q_nll_val / q_total_tok

            if args.replay:
                r_idxs = [r_order[(b_start + k) % len(r_order)] for k in range(len(q_batch))]
                r_batch = [train_replay[i] for i in r_idxs]
                r_total_tok = sum(count_target_tokens(lab) for _, lab in r_batch)
                r_nll_val = 0.0
                for ids, lab in r_batch:
                    nll, t = target_nll_sum(ids, lab)
                    if args.loss_mode == "token_mean":
                        (args.replay_weight * nll / r_total_tok).backward()
                    else:
                        (args.replay_weight * nll / (t * len(r_batch))).backward()
                    r_nll_val += nll.item()
                    tokens += len(ids)
                    if args.empty_cache:
                        torch.cuda.empty_cache()
                run_r_loss += r_nll_val / r_total_tok

            if args.empty_cache or torch.cuda.memory_reserved() > 13.5 * 2**30:
                torch.cuda.empty_cache()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_steps += 1

            if step % 10 == 0 or args.max_steps or args.qlora:
                el = time.monotonic() - t_start
                cur_lr = sched.get_last_lr()[0]
                rep_str = f" r_loss {run_r_loss / run_steps:.4f}" if args.replay else ""
                print(f"[{datetime.now():%H:%M:%S}] ep {epoch} step {step}/{total_steps} lr {cur_lr:.2e} "
                      f"q_loss {run_q_loss / run_steps:.4f}{rep_str} {tokens / el:.0f} tok/s "
                      f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
                run_q_loss, run_r_loss, run_steps = 0.0, 0.0, 0

            if args.save_mid_epoch and epoch == 1 and step == mid_step and not args.max_steps:
                vl = run_val()
                path = out_dir / "epoch_0_5"
                model.save_pretrained(str(path))
                history.append({"checkpoint": "epoch_0_5", "epoch": 0.5, "step": step, "val_loss": vl,
                                "elapsed_s": time.monotonic() - t_start, "adapter": str(path)})
                print(f"epoch 0.5 done (step {step}): val_loss {vl:.4f}", flush=True)

            if args.max_steps and step >= args.max_steps:
                done = True
                break
        if done:
            break

        vl = run_val()
        path = out_dir / f"epoch_{epoch}"
        model.save_pretrained(str(path))
        history.append({"checkpoint": f"epoch_{epoch}", "epoch": float(epoch), "step": step, "val_loss": vl,
                        "elapsed_s": time.monotonic() - t_start, "adapter": str(path)})
        print(f"epoch {epoch} done (step {step}): val_loss {vl:.4f}", flush=True)

    t_end = time.monotonic()
    samples = sampler.stop()
    gross, used = energy(samples, t_start, t_end)
    watts = [w for _, w in used]
    saved_ckpts = [h for h in history if h["adapter"]]
    rec = {
        "study_id": STUDY,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "args": {**vars(args), "base_dir": str(args.base_dir)},
        "steps": step,
        "train_qasper_examples": len(train_qasper),
        "train_replay_examples": len(train_replay),
        "val_examples": len(val_qasper),
        "trainable_params": trainable,
        "total_params": total,
        "tokens_processed": tokens,
        "train_time_s": t_end - t_start,
        "tokens_per_s": tokens / (t_end - t_start),
        "peak_allocated_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
        "idle_gpu_power_w": p_idle,
        "power_samples": len(used),
        "mean_gpu_power_w": sum(watts) / len(watts) if watts else None,
        "gross_gpu_energy_j": gross,
        "net_gpu_energy_j": gross - p_idle * (t_end - t_start),
        "base_val_loss": base_val_loss,
        "history": history,
        "selected_by_val_loss": min(saved_ckpts, key=lambda h: h["val_loss"]) if saved_ckpts else None,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "sdpa_kernel": "memory-efficient",
    }
    if args.qlora or args.train_items is not None:
        rec["training_item_ids"] = [r["question_id"] for r in train_rows]
        rec["validation_item_ids"] = [r["question_id"] for r in val_rows]
        rec["training_tokens_sha256"] = sha256(
            json.dumps([ids for ids, _ in train_qasper], separators=(",", ":")).encode()
        ).hexdigest()
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "probe_record.json" if args.max_steps else "train_record.json"
    (out_dir / name).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    archived_detail = {"history", "training_item_ids", "validation_item_ids"}
    print(json.dumps({k: v for k, v in rec.items() if k not in archived_detail}, indent=2))


if __name__ == "__main__":
    main()
