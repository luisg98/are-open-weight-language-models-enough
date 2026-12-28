"""LoRA fine-tuning of Ministral 3 3B on Qasper train (protocol.json), with GPU energy telemetry.

The training loop, hyperparameters and telemetry are those of experiments/finetuning_qasper/02_train_lora.py;
only the model class, the adapted modules (the language model's linear projections) and the folders differ.
Run with the CUDA venv; Ollama models are unloaded first so the GPU is free:

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/02_train_lora.py --max-steps 3 --probe-longest
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/02_train_lora.py --out lora
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/02_train_lora.py --replay --out lora_replay

Writes adapters (one per epoch) and train_record.json (probe_record.json for a probe) under
~/.cache/qasper-ft/work_ministral/<out>/.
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

from urllib.request import Request

from mcommon import HF_BASE, OLLAMA, PARENT, PROTOCOL, STUDY, WORK, read_jsonl, tokenizer

spec = importlib.util.spec_from_file_location("lfm_train", PARENT / "02_train_lora.py")
lfm_train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lfm_train)
PowerSampler, energy, idle_power, encode = lfm_train.PowerSampler, lfm_train.energy, lfm_train.idle_power, lfm_train.encode

TARGETS = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=0, help="memory and throughput probe only; no adapter kept")
    ap.add_argument("--probe-longest", action="store_true", help="probe on the longest training examples first")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--replay", action="store_true", help="add work_ministral/replay.jsonl to the training examples")
    ap.add_argument("--out", default="lora")
    ap.add_argument("--vram-cap-gib", type=float, default=0.0,
                    help="cap PyTorch's CUDA memory (reserved + cache) at this many GiB; 0 = no cap")
    ap.add_argument("--empty-cache", action="store_true",
                    help="release PyTorch's cached CUDA blocks after every training example")
    args = ap.parse_args()
    out_dir = WORK / args.out

    import torch
    import transformers.integrations.sdpa_attention as sdpa_attention
    from peft import LoraConfig, get_peft_model
    from transformers import Mistral3ForConditionalGeneration, get_cosine_schedule_with_warmup

    # Amendment of 2026-12-13 (protocol.json): PyTorch's Windows build has no flash attention, and with grouped
    # key/value heads SDPA fell back to its math kernel, which materializes the full attention matrix (4.8 GiB
    # per layer at 6,112 tokens) and overflowed the card. Repeating the key/value heads, as transformers does
    # when it does not pass them grouped, and allowing only the memory-efficient kernel computes the same exact
    # attention; an unsupported case fails instead of falling back.
    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key, value: False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

    from urllib.request import urlopen
    for server in sorted({"http://127.0.0.1:11434", OLLAMA}):  # unload every Ollama model so its VRAM is released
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
    tok = tokenizer()
    model = Mistral3ForConditionalGeneration.from_pretrained(str(HF_BASE), dtype=torch.bfloat16,
                                                             attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS, bias="none",
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train_rows = read_jsonl(WORK / "train.jsonl")
    if args.replay:
        train_rows += read_jsonl(WORK / "replay.jsonl")
    train = [encode(tok, r) for r in train_rows]
    val = [encode(tok, r) for r in read_jsonl(WORK / "val.jsonl")]
    accum, epochs = 16, PROTOCOL["fine_tuning"]["epochs"]
    steps_per_epoch = math.ceil(len(train) / accum)
    total_steps = steps_per_epoch * epochs if not args.max_steps else args.max_steps
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, round(0.03 * total_steps)), total_steps)

    def target_loss(ids, lab):
        """Cross-entropy on the answer tokens only, projecting only the answer positions to the vocabulary."""
        t = sum(1 for x in lab if x != -100)
        out = model(input_ids=torch.tensor([ids], device="cuda"), logits_to_keep=t + 1)
        logits = out.logits[0, :-1].float()
        return torch.nn.functional.cross_entropy(logits, torch.tensor(ids[-t:], device="cuda")), t

    def run_val():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for ids, lab in val:
                loss, k = target_loss(ids, lab)
                tot += loss.item() * k
                n += k
        model.train()
        return tot / n

    sampler = PowerSampler()
    time.sleep(1)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.monotonic()
    history, step, tokens = [], 0, 0
    model.train()
    order_rng = random.Random(args.seed)
    done = False
    for epoch in range(1, epochs + 1):
        order = list(range(len(train)))
        order_rng.shuffle(order)
        if args.max_steps and args.probe_longest:
            order.sort(key=lambda i: -len(train[i][0]))
        run_loss, run_n = 0.0, 0
        for i, idx in enumerate(order):
            ids, lab = train[idx]
            loss, _ = target_loss(ids, lab)
            (loss / accum).backward()
            if args.empty_cache:
                torch.cuda.empty_cache()
            run_loss += loss.item()
            run_n += 1
            tokens += len(ids)
            if (i + 1) % accum == 0 or i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0 or args.max_steps:
                    el = time.monotonic() - t_start
                    print(f"[{datetime.now():%H:%M:%S}] epoch {epoch} step {step}/{total_steps} "
                          f"loss {run_loss / run_n:.4f} {tokens / el:.0f} tok/s "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB "
                          f"reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
                    run_loss, run_n = 0.0, 0
                if args.max_steps and step >= args.max_steps:
                    done = True
                    break
        if done:
            break
        vl = run_val()
        path = out_dir / f"epoch_{epoch}"
        model.save_pretrained(str(path))
        history.append({"epoch": epoch, "val_loss": vl, "step": step,
                        "elapsed_s": time.monotonic() - t_start, "adapter": str(path)})
        print(f"epoch {epoch} done: val_loss {vl:.4f}", flush=True)

    t_end = time.monotonic()
    samples = sampler.stop()
    gross, used = energy(samples, t_start, t_end)
    watts = [w for _, w in used]
    rec = {
        "study_id": STUDY, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "probe_only": bool(args.max_steps), "probe_longest": args.probe_longest, "seed": args.seed,
        "replay": args.replay, "vram_cap_gib": args.vram_cap_gib or None, "empty_cache": args.empty_cache,
        "steps": step, "train_examples": len(train), "val_examples": len(val),
        "trainable_params": trainable, "total_params": total, "tokens_processed": tokens,
        "train_time_s": t_end - t_start, "tokens_per_s": tokens / (t_end - t_start),
        "peak_allocated_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_vram_gib": torch.cuda.max_memory_reserved() / 2**30,
        "idle_gpu_power_w": p_idle, "power_samples": len(used),
        "mean_gpu_power_w": sum(watts) / len(watts) if watts else None,
        "gross_gpu_energy_j": gross, "net_gpu_energy_j": gross - p_idle * (t_end - t_start),
        "history": history,
        "selected": min(history, key=lambda h: h["val_loss"]) if history else None,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "sdpa_kernel": "memory-efficient",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "probe_record.json" if args.max_steps else "train_record.json"
    (out_dir / name).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
