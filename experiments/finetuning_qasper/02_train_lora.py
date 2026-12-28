"""LoRA fine-tuning of LFM3-1.7B on Qasper train (protocol.json), with GPU energy telemetry.

Run with the CUDA venv; stop Ollama models first so the GPU is free:
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/02_train_lora.py [--max-steps N]
Writes adapters (one per epoch) and train_record.json to ~/.cache/qasper-ft/work/lora/.

The robustness study (protocol_robustness.json) reruns the same procedure with
another seed, or with the replay set of 13_prepare_replay.py added to the training examples:
    ... 02_train_lora.py --seed 43 --out lora_s43
    ... 02_train_lora.py --replay --out lora_replay
Without these options the run is the archived seed-42 run.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

from common import HF_BASE, PROTOCOL, WORK, post, read_jsonl

FT = PROTOCOL["fine_tuning"]


class PowerSampler:
    """nvidia-smi power.draw at ~8 Hz with trapezoidal integration."""

    def __init__(self):
        self.samples, self._stop = [], threading.Event()
        self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                                      "-lms", "125"], stdout=subprocess.PIPE, text=True)
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.samples.append((time.monotonic(), float(line.strip())))
            except ValueError:
                pass
            if self._stop.is_set():
                break

    def stop(self):
        self._stop.set()
        self.proc.terminate()
        return self.samples


def energy(samples, t0, t1):
    s = [(t, w) for t, w in samples if t0 <= t <= t1]
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(s, s[1:])), s


def idle_power() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.strip().splitlines()[0])


def encode(tok, row):
    p = tok(row["prompt"], add_special_tokens=False)["input_ids"]
    t = tok(row["target"], add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=0, help="throughput probe only; no adapter kept")
    ap.add_argument("--seed", type=int, default=FT["seed"], help="training seed (default: the protocol's 42)")
    ap.add_argument("--replay", action="store_true", help="add work/replay.jsonl to the training examples")
    ap.add_argument("--out", default="lora", help="output folder under the work directory")
    # A replay run slowed from ~680 to ~160 tok/s after step 60 with the
    # card full (15.6 of 16.3 GB) although its peak allocation (13.99 GiB) was below the seeds'
    # (14.09 GiB). Mixing short replay examples with ~6K-token Qasper prompts fragments PyTorch's
    # cache, the reserved memory outgrows the card and Windows falls back to shared system memory.
    # A cap makes the allocator free cached blocks instead; the computation itself is unchanged.
    ap.add_argument("--vram-cap-gib", type=float, default=0.0,
                    help="cap PyTorch's CUDA memory (reserved + cache) at this many GiB; 0 = no cap")
    # The cap alone failed at 14.75 GiB within 5 minutes: OOM with 2.49 GiB reserved but fragmented
    # (expandable_segments is not supported on Windows). Emptying the cache after every example
    # returns each example to a clean cache, as with the uniform-length seed runs.
    ap.add_argument("--empty-cache", action="store_true",
                    help="release PyTorch's cached CUDA blocks after every training example")
    args = ap.parse_args()
    out_dir = WORK / args.out

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    # unload any Ollama model so its VRAM is released
    try:
        from urllib.request import urlopen
        ps = json.loads(urlopen("http://127.0.0.1:11434/api/ps", timeout=10).read())
        for m in ps.get("models", []):
            post("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
    except Exception:
        pass
    time.sleep(3)
    p_idle = idle_power()

    if args.vram_cap_gib:
        total_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_gib / total_gib), 0)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tok = AutoTokenizer.from_pretrained(str(HF_BASE))
    model = AutoModelForCausalLM.from_pretrained(str(HF_BASE), dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=FT["target_modules"],
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    train_rows = read_jsonl(WORK / "train.jsonl")
    if args.replay:
        train_rows += read_jsonl(WORK / "replay.jsonl")
    train = [encode(tok, r) for r in train_rows]
    val = [encode(tok, r) for r in read_jsonl(WORK / "val.jsonl")]
    accum, epochs = 16, FT["epochs"]
    steps_per_epoch = math.ceil(len(train) / accum)
    total_steps = steps_per_epoch * epochs if not args.max_steps else args.max_steps
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, max(1, round(0.03 * total_steps)), total_steps)

    def target_loss(ids, lab):
        """Cross-entropy on the answer tokens only. logits_to_keep restricts the 128K-vocabulary
        projection to the answer positions; projecting all ~6K prompt positions overflowed the
        16 GB card into shared memory. Numerically identical to labels-based loss with masking."""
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
                if step % 10 == 0:
                    el = time.monotonic() - t_start
                    print(f"[{datetime.now():%H:%M:%S}] epoch {epoch} step {step}/{total_steps} "
                          f"loss {run_loss / run_n:.4f} {tokens / el:.0f} tok/s "
                          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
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
    rec = {
        "study_id": PROTOCOL["study_id"], "finished_utc": datetime.now(timezone.utc).isoformat(),
        "probe_only": bool(args.max_steps), "seed": args.seed, "replay": args.replay, "vram_cap_gib": args.vram_cap_gib or None, "empty_cache": args.empty_cache,"steps": step, "train_examples": len(train), "val_examples": len(val),
        "trainable_params": trainable, "total_params": total, "tokens_processed": tokens,
        "train_time_s": t_end - t_start, "tokens_per_s": tokens / (t_end - t_start),
        "peak_allocated_vram_gib": torch.cuda.max_memory_allocated() / 2**30,
        "idle_gpu_power_w": p_idle, "power_samples": len(used),
        "mean_gpu_power_w": statistics_mean([w for _, w in used]),
        "gross_gpu_energy_j": gross, "net_gpu_energy_j": gross - p_idle * (t_end - t_start),
        "history": history,
        "selected": min(history, key=lambda h: h["val_loss"]) if history else None,
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "probe_record.json" if args.max_steps else "train_record.json"
    (out_dir / name).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in rec.items() if k != "history"}, indent=2))


def statistics_mean(v):
    return sum(v) / len(v) if v else None


if __name__ == "__main__":
    main()
