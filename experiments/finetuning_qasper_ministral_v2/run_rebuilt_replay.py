"""Train and evaluate the three Ministral v2 seeds on one frozen reconstruction.

Use Python for the RQ1 scorers. Training and export use the CUDA venv.
    python -u experiments/finetuning_qasper_ministral_v2/run_rebuilt_replay.py --check
    python -u experiments/finetuning_qasper_ministral_v2/run_rebuilt_replay.py --run

A restart verifies and reuses finished stages. The archived runs are read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "finetuning_qasper"))
import common
import run_replay_seeds as original
from parallel_runtime import EvaluationRuntime, SERVER_SETTINGS

REPORT = original.REPORTS / "ministral_rebuilt"
ARCHIVE = common.ROOT / "results/finetuning_qasper_ministral_v2"
SNAP = common.CACHE / "replay_seeds" / REPORT.name
WORK = SNAP / "work_ministral_v2"
CUDA = str(common.ROOT / ".venv_cuda/Scripts/python.exe")
PROTOCOL = REPORT / "protocol.json"
P = json.loads(PROTOCOL.read_bytes())
SEEDS = P["training_seeds"]
PRIVATE = "http://127.0.0.1:11435"
os.environ.update(QASPER_PARALLEL=str(P["parallel_requests"]), QASPER_OLLAMA=PRIVATE)


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


battery = load(HERE / "05_run_battery_v2.py")
validation = load(HERE / "01b_eval_val.py")
analysis = load(common.HERE / "16_analyze_robustness.py")
battery.V1_WORK = SNAP / "work_ministral"
battery.FITS = battery.V1_WORK / "multinews_fit.jsonl"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    original.write(tmp, data)
    tmp.replace(path)


def status(stage, **details):
    now = datetime.now(timezone.utc).isoformat()
    print(now, stage, details, flush=True)
    save(SNAP / "status.json", dict(utc=now, pid=os.getpid(), stage=stage, **details))


def freeze_inputs():
    for name, digest in P["input_sha256"].items():
        target = SNAP / name
        backup = REPORT / "local_inputs" / target.name
        if not target.exists():
            source = backup if backup.is_file() else common.CACHE / name
            require(original.sha256(source) == digest, f"Unexpected input {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        require(original.sha256(target) == digest, f"Input changed: {target}")
        if target.name.startswith("replay"):
            if not backup.exists():
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(target, backup)
            require(original.sha256(backup) == digest, f"Backup mismatch: {backup}")
    replay = common.read_jsonl(battery.V1_WORK / "replay.jsonl")
    require(Counter(r["source"] for r in replay) == {"gsm8k_train": 1147, "no_robots": 1147}
            and len({(r["source"], r["id"]) for r in replay}) == 2294, "Replay quotas or IDs differ")


def score(rows, ids):
    results = {}
    require(len(rows) == sum(analysis.FULL.values()), "Incomplete battery")
    scorer = analysis.Scorer()
    for task, expected in ids.items():
        by_id = {r["item_id"]: r for r in rows if r["task"] == task}
        require(by_id.keys() == expected, f"Unmatched items for {task}")
        for metric, values in scorer.metrics(task, by_id).items():
            require(values.keys() == expected, f"Unmatched scores for {task}/{metric}")
            results[f"{task}:{metric}"] = 100 * statistics.mean(values.values())
    return results


def preflight():
    freeze_inputs()
    require(Path(CUDA).is_file() and shutil.which("ollama"), "CUDA Python or Ollama missing")
    base = original.MINISTRAL_BASE
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        require((base / name).is_file(), f"Missing {base / name}")
    require(list(base.glob("*.safetensors")), "Missing Ministral weights")
    for idx in base.glob("*.safetensors.index.json"):
        shards = set(json.loads(idx.read_bytes())["weight_map"].values())
        require(all((base / shard).is_file() for shard in shards), "Missing Ministral weight shard")
    commit = subprocess.check_output(["git", "-C", str(common.LLAMA_CPP), "rev-parse", "HEAD"], text=True).strip()
    require(commit == P["llama_cpp_commit"], "Unexpected llama.cpp revision")
    with urlopen("http://127.0.0.1:11434/api/version", timeout=10) as response:
        require(json.load(response)["version"] == P["ollama"], "Unexpected Ollama version")
    ids = {}
    hashes = {}
    fits = {r["item_id"]: r for r in common.read_jsonl(battery.FITS)}
    for task, n in analysis.FULL.items():
        jobs = battery.jobs(task)
        ids[task] = {j["item"]["item_id"] for j in jobs}
        require(len(jobs) == len(ids[task]) == n, f"Unexpected count for {task}")
        hashes[task] = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
        if task == "multinews200":
            for job in jobs:
                template, context, _ = battery.prompt(job["benchmark"], job["item"])
                require(fits[job["item"]["item_id"]]["full_sha256"] ==
                        hashlib.sha256(template(context).encode()).hexdigest(), "Mismatched MultiNews prompt")
    old = common.read_jsonl(ARCHIVE / "qasper_ministral3_v2_battery.jsonl")
    historical = score([r for r in old if r["model_key"] == "ft_replay"], ids)
    ref = json.loads((ARCHIVE / "qasper_ministral3_v2_summary.json").read_bytes())["scores"]["ft_replay"]
    require(ref.keys() == historical.keys() and all(math.isclose(ref[k], v, abs_tol=1e-8)
            for k, v in historical.items()), "Historical scoring mismatch")
    manifest = {"protocol_sha256": original.sha256(PROTOCOL), "job_sha256": hashes,
                "counts": analysis.FULL, "server_settings": SERVER_SETTINGS, "base_revision": base.name,
                "historical_scores_verified": True}
    path = REPORT / "checks.json"
    if path.exists():
        require(json.loads(path.read_bytes()) == manifest, "Protocol or evaluation inputs changed")
    else:
        save(path, manifest)
    print("Verified frozen inputs, evaluation jobs and historical scores", flush=True)
    return ids


def wait_for_gpu():
    waiting = False
    while original.gpu_busy():
        if not waiting:
            status("waiting_for_idle_gpu")
            waiting = True
        time.sleep(30)


def train(seed, out):
    freeze_inputs()
    name = f"lora_replay_s{seed}"
    record = WORK / name / "train_record.json"
    if not record.is_file():
        require(not record.parent.exists(), f"Unfinished training in {record.parent}")
        wait_for_gpu()
        status("training", seed=seed)
        env = dict(os.environ, QASPER_FT_CACHE=str(SNAP))
        subprocess.run(original.ministral_command(CUDA, seed, name), check=True, cwd=common.ROOT, env=env)
    rec = json.loads(record.read_bytes())
    args = json.loads((ARCHIVE / "train_record_replay.json").read_bytes())["args"]
    args.update(seed=seed, out=name)
    require(all(rec["args"][k] == v for k, v in args.items()), "Training settings changed")
    require([rec[k] for k in ("steps", "train_qasper_examples", "train_replay_examples", "val_examples")]
            == [144, 2294, 2294, 299] and [c["step"] for c in rec["history"]] == [72, 144],
            "Unexpected training counts")
    freeze_inputs()
    for c in rec["history"]:
        path = Path(c["adapter"])
        require(path.parent == record.parent, "Wrong adapter directory")
        c["adapter_sha256"] = original.sha256(path / "adapter_model.safetensors")
    save(out / "training.json", dict(rec, protocol_sha256=original.sha256(PROTOCOL),
                                     input_sha256=P["input_sha256"], training_record_sha256=original.sha256(record)))
    return rec["history"]


def export(seed, checkpoint, out, runtime):
    name = f"rebuilt_20261222_s{seed}_{checkpoint['checkpoint']}"
    tag = f"ministral3-qasper-v2-{name.replace('_', '-')}:f16"
    path = out / f"export_{name}.json"
    if not path.exists():
        status("export", seed=seed, step=checkpoint["step"])
        require(original.sha256(original.MINISTRAL_WORK / "eval_prompts.jsonl")
                == P["input_sha256"]["work_ministral/eval_prompts.jsonl"], "Export check prompts changed")
        subprocess.run([CUDA, "-u", str(HERE / "03_export_gguf_v2.py"), "--adapter", checkpoint["adapter"],
                        "--tag", tag, "--name", name, "--overwrite"], check=True, cwd=common.ROOT)
        build = json.loads((original.MINISTRAL_V2_WORK / "gguf" / path.name).read_bytes())
        save(path, dict(build, adapter_sha256=checkpoint["adapter_sha256"]))
    build = json.loads(path.read_bytes())
    tags = {m["name"]: m["digest"] for m in runtime.api("/api/tags")["models"]}
    require(build["tag"] == tag and build["adapter"] == checkpoint["adapter"]
            and build["adapter_sha256"] == checkpoint["adapter_sha256"]
            and build["ollama_digest"] == tags.get(tag) and build["llama_cpp_commit"] == P["llama_cpp_commit"]
            and len(build["prompt_check"]) == 4 and all(c["tokenizer"] == c["ollama"] and not c["error"]
                                                       for c in build["prompt_check"]), "Export mismatch")
    return tag, tags[tag]


def validation_result(rows, val_ids, step, tag, digest):
    require(len(rows) == 299 and {r["question_id"] for r in rows} == val_ids
            and not any(r["error"] for r in rows), "Incomplete validation")
    gold = sum(r["gold_unanswerable"] for r in rows)
    pred = sum("unanswerable" in r["response"].lower() for r in rows)
    return dict(tag=tag, digest=digest, step=step, n=len(rows), val_f1=100 * statistics.mean(
        r["score"] for r in rows), gold_unanswerable=gold, pred_unanswerable=pred,
        false_unanswerable=sum(not r["gold_unanswerable"] and "unanswerable" in r["response"].lower()
                               for r in rows))


def select(candidates):
    return max(candidates, key=lambda x: (x["val_f1"], -abs(x["pred_unanswerable"] - x["gold_unanswerable"]),
                                          -x["step"]))


def evaluate(seed, out, history, ids):
    wait_for_gpu()
    common.REPORTS = SNAP  # Keep private Ollama logs out of the historical LFM3 archive.
    runtime = EvaluationRuntime({}, {}, P["ollama"])
    # The private server is ours. Leave models on any other Ollama server alone.
    validation.unload = battery.unload = runtime.unload
    try:
        runtime.start(P["parallel_requests"])
        require(battery.OLLAMA == runtime.url == common.OLLAMA and battery.PARALLEL == validation.PARALLEL
                == runtime.parallel, "Wrong evaluation runtime")
        builds = [export(seed, c, out, runtime) for c in history]
        val = common.read_jsonl(WORK / "val_full.jsonl")
        val_ids = {v["question_id"] for v in val}
        candidates = []
        for c, (tag, digest) in zip(history, builds):
            path = out / f"validation_{c['step']}.jsonl"
            tmp = path.with_suffix(".tmp")
            if not path.exists():
                status("validation", seed=seed, step=c["step"])
                validation.eval_model(tag, val, tmp)
            rows = common.read_jsonl(path if path.exists() else tmp)
            candidates.append(validation_result(rows, val_ids, c["step"], tag, digest))
            if not path.exists():
                tmp.replace(path)
        best = select(candidates)
        decision = dict(candidates=candidates, selected=best)
        path = out / "selection.json"
        if path.exists():
            require(json.loads(path.read_bytes()) == decision, "Selection changed on restart")
        else:
            save(path, decision)
        status("evaluation", seed=seed, step=best["step"])
        battery.TAGS = {"ft_replay": best["tag"]}
        battery.REPORTS = out
        battery.OUT, battery.RUNS = out / "battery.jsonl", out / "runs.jsonl"
        if battery.RUNS.exists():
            require(all(r["digest"] == best["digest"] and r["ollama"] == P["ollama"]
                        and r["parallel_requests"] == runtime.parallel for r in common.read_jsonl(battery.RUNS)),
                    "Previous battery used a different build or runtime")
        battery.main(["ft_replay"])
        rows = common.read_jsonl(battery.OUT)
        require(all(r["model"] == best["tag"] and r["parallel_requests"] == runtime.parallel
                    for r in rows), "Wrong model or concurrency")
        freeze_inputs()
        save(out / "scores.json", dict(seed=seed, selected=best, battery_sha256=original.sha256(battery.OUT),
                                       errors=sum(bool(r["error"]) for r in rows), scores=score(rows, ids)))
    finally:
        runtime.stop()


def summarize():
    results = [json.loads((REPORT / f"seed_{s}/scores.json").read_bytes()) for s in SEEDS]
    require([r["seed"] for r in results] == SEEDS, "Seed mismatch")
    summary = {}
    for key in results[0]["scores"]:
        values = [r["scores"][key] for r in results]
        summary[key] = dict(by_seed=dict(zip(SEEDS, values)), mean=statistics.mean(values),
                            sample_sd=statistics.stdev(values), minimum=min(values), maximum=max(values))
    save(REPORT / "summary.json", dict(study=P["study"], seeds=SEEDS, metrics=summary,
                                      errors={r["seed"]: r["errors"] for r in results}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    ids = preflight()
    if args.check:
        return
    import msvcrt
    with (SNAP / "queue.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            status("queued_after_lfm3", seeds=SEEDS)
            record = original.REPORTS / "train_records/lfm3_replay_s44.json"
            while not record.exists() or not record.stat().st_size:
                time.sleep(20)
            data = json.loads(record.read_bytes())
            require(data["seed"] == 44 and data["steps"] == 574 and data["replay"], "LFM3 record mismatch")
            for seed in SEEDS:
                out = REPORT / f"seed_{seed}"
                history = train(seed, out)
                if (out / "scores.json").exists():
                    require(json.loads((out / "scores.json").read_bytes())["battery_sha256"] ==
                            original.sha256(out / "battery.jsonl"), "Battery changed on restart")
                else:
                    evaluate(seed, out, history, ids)
                status("seed_complete", seed=seed)
            summarize()
            status("complete", seeds=SEEDS)
        except BaseException as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
