"""Repeat replay training at seeds 43 and 44 on the RTX.

The original cache was removed. The LFM3 inputs were restored exactly.
For the approved Ministral reconstruction, use ../finetuning_qasper_ministral_v2/
run_rebuilt_replay.py instead. The original seed-42 records remain untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from urllib.error import URLError
from urllib.request import urlopen

from common import ROOT, WORK, HF_BASE, CACHE

MINISTRAL_WORK = CACHE / "work_ministral"
MINISTRAL_V2_WORK = CACHE / "work_ministral_v2"
REPORTS = ROOT / "results/finetuning_qasper_replay_seeds"
MINISTRAL_DIR = ROOT / "experiments/finetuning_qasper_ministral_v2"
LFM_DIR = ROOT / "experiments/finetuning_qasper"
MINISTRAL_BASE = Path.home() / ".cache/huggingface/hub/models--mistralai--Ministral-3-3B-Instruct-2512-BF16/snapshots/ef287ce8b4b5f858eaf679e9d6402265beb8624f"

INPUTS = {
    "lfm3": {
        WORK / "train.jsonl": "2dad9d320b31e83b8dbb0f3e09be675c97ae4373c2bf1a8b5d07a0e927d0f795",
        WORK / "val.jsonl": "704ad1a1b9894ba883bcd2f0df96bc262038fc85cdaa18ef675377926b3f76d7",
        WORK / "replay.jsonl": "0efb026a79ba7c03e2feece342d06678e55e5261529def4443e8b88409cf23af",
    },
    "ministral": {
        MINISTRAL_V2_WORK / "train_full.jsonl": "c0c8c60b757fef34b9354ca2ebd8e73721e03a715b2ac879ae53a6395a97fe0e",
        MINISTRAL_V2_WORK / "val_full.jsonl": "6dbac4029cf92e1a7e4d1b9bd3a8cb580e832ebd176ede25d4735239ef7f02d4",
        MINISTRAL_WORK / "replay.jsonl": "e88563278445114d4b7e3c4aecd16410c65fb3a46da1c953a4756e270685115a",
    },
}
BASES = {"lfm3": HF_BASE, "ministral": MINISTRAL_BASE}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def input_problems(model: str) -> list[str]:
    problems = []
    for path, digest in INPUTS[model].items():
        if not path.is_file():
            problems.append(f"missing {path}")
        elif sha256(path) != digest:
            problems.append(f"SHA-256 differs {path}")
    base = BASES[model]
    if not (base / "config.json").is_file() or not (base / "tokenizer_config.json").is_file():
        problems.append(f"missing base configuration {base}")
        return problems
    indices = list(base.glob("*.safetensors.index.json"))
    if indices:
        shards = set(json.loads(indices[0].read_bytes())["weight_map"].values())
        if any(not (base / name).is_file() for name in shards):
            problems.append(f"missing base weight shards {base}")
    elif not list(base.glob("*.safetensors")):
        problems.append(f"missing base weights {base}")
    return problems


def gpu_busy() -> bool:
    for port in (11434, 11435):
        try:
            with urlopen(f"http://127.0.0.1:{port}/api/ps", timeout=5) as response:
                if json.load(response)["models"]:
                    return True
        except (URLError, TimeoutError):
            if port == 11434:
                raise
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
        text=True,
    )
    for line in processes.splitlines():
        if "," in line:
            _, name = line.split(",", 1)
            executable = PureWindowsPath(name.strip()).name.lower()
            if executable.startswith(("python", "llama", "ollama", "mlc", "tvm")):
                return True
    utilization = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    return any(int(v) >= 10 for v in utilization.splitlines())


def ministral_command(python: str, seed: int, name: str) -> list[str]:
    return [python, "-u", str(MINISTRAL_DIR / "02_train_lora_v2.py"),
            "--seed", str(seed), "--lr", "1e-4", "--lora-r", "16", "--lora-alpha", "16",
            "--lora-dropout", "0.05", "--weight-decay", "0.01", "--warmup-ratio", "0.05",
            "--epochs", "1", "--accum", "16", "--loss-mode", "token_mean", "--replay",
            "--replay-weight", "1.0", "--save-mid-epoch", "--skip-base-val",
            "--vram-cap-gib", "15.3", "--out", name]


def train(model: str, seed: int) -> None:
    name = f"lora_replay_s{seed}"
    if model == "lfm3":
        directory = WORK / name
        cmd = [sys.executable, "-u", str(LFM_DIR / "02_train_lora.py"), "--seed", str(seed),
               "--replay", "--vram-cap-gib", "15.3", "--empty-cache", "--out", name]
        expected_steps = 574
    else:
        directory = MINISTRAL_V2_WORK / name
        cmd = ministral_command(sys.executable, seed, name)
        expected_steps = 144
    record = directory / "train_record.json"
    if not record.exists():
        if directory.exists():
            raise RuntimeError(f"Unfinished training exists at {directory}; investigate before restarting")
        print(f"Starting {model} replay seed {seed}", flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, env=dict(os.environ))
    data = json.loads(record.read_bytes())
    if data["steps"] != expected_steps:
        raise RuntimeError(f"{record}: unexpected training step count")
    if model == "lfm3":
        if data["seed"] != seed or not data["replay"] or data["train_examples"] != 4588:
            raise RuntimeError(f"{record}: wrong seed or training data")
    else:
        if (data["args"]["seed"] != seed or not data["args"]["replay"]
                or data["train_qasper_examples"] != 2294 or data["train_replay_examples"] != 2294):
            raise RuntimeError(f"{record}: wrong seed or training data")
    write(REPORTS / "train_records" / f"{model}_replay_s{seed}.json", {
        **data, "input_sha256": {p.name: sha256(p) for p in INPUTS[model]},
        "training_record_sha256": sha256(record),
    })
    print(f"Completed {model} replay seed {seed}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-ministral", action="store_true",
                        help="also run the historical Ministral protocol if the original replay is recovered")
    parser.add_argument("--wait", action="store_true", help="wait for original inputs and an idle GPU")
    args = parser.parse_args()
    protocol = REPORTS / "protocol.json"
    if not protocol.exists():
        write(protocol, {
            "study": "qasper_replay_training_seed_extension_20261221",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": [43, 44],
            "seed_42_reference": "archived run, conditional on byte-identical data",
            "inputs": {model: {str(p.relative_to(CACHE)): h for p, h in files.items()}
                       for model, files in INPUTS.items()},
            "lfm3_training": "original robustness replay protocol, cap 15.3 GiB, empty CUDA cache per example",
            "ministral_training": "original v2 paired-batch replay protocol, cap 15.3 GiB, checkpoint at half and full epoch",
            "evaluation": "use a common runtime and compare both new seeds with the seed-42 replay checkpoint on the original seven-task battery; select Ministral checkpoint using the archived validation procedure before test inference",
        })
    models = ("lfm3", "ministral") if args.original_ministral else ("lfm3",)
    pending = [(model, seed) for model in models for seed in (43, 44)]
    previous = None
    while pending:
        problems = {model: input_problems(model) for model in INPUTS
                    if any(job[0] == model for job in pending)}
        ready = [job for job in pending if not problems[job[0]]]
        if ready and not gpu_busy():
            job = ready[0]
            train(*job)
            pending.remove(job)
            previous = None
            continue
        if ready:
            problems["gpu"] = ["waiting for the GPU and Ollama to be idle"]
        if problems != previous:
            for model, messages in problems.items():
                if messages:
                    print(f"{model}: " + "; ".join(messages), flush=True)
            previous = problems
        if not args.wait:
            raise SystemExit("Training deferred until original inputs and GPU are ready")
        time.sleep(60)


if __name__ == "__main__":
    main()
