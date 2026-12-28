"""Evaluate the two new LFM3 replay adapters once the Ministral queue finishes.

Use Python for the archived battery's scorers, and the CUDA environment
for export. Inference uses the installed Ollama version with the original
single-request settings. The historical seed 42 is reported with its original
runtime because its adapter and GGUF were removed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import common
import run_replay_seeds as training
from parallel_runtime import EvaluationRuntime, SERVER_SETTINGS

REPORT = training.REPORTS / "lfm3_evaluation"
LOG = common.CACHE / "replay_seeds" / REPORT.name
OLD = common.REPORTS
CUDA = str(common.ROOT / ".venv_cuda/Scripts/python.exe")
MODELS = {f"replay_s{s}": f"lfm3-qasper-ft-replay-s{s}:f16" for s in (43, 44)}


def load(filename):
    path = common.HERE / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


battery = load("14_run_robustness.py")
analysis = load("16_analyze_robustness.py")


def api(route):
    with urlopen("http://127.0.0.1:11434" + route, timeout=30) as response:
        return json.load(response)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    training.write(tmp, data)
    tmp.replace(path)


def status(stage, **details):
    utc = datetime.now(timezone.utc).isoformat()
    print(utc, stage, details, flush=True)
    write(LOG / "status.json", dict(utc=utc, pid=os.getpid(), stage=stage, **details))


def per_task(rows, jobs):
    scorer = analysis.Scorer()
    scores = {}
    require(len(rows) == sum(analysis.FULL.values()), "Battery incomplete")
    for task, ids in jobs.items():
        cell = {r["item_id"]: r for r in rows if r["task"] == task}
        require(cell.keys() == ids, f"Unmatched rows for {task}")
        for metric, values in scorer.metrics(task, cell).items():
            require(values.keys() == ids, f"Unmatched scores for {task}")
            scores[f"{task}:{metric}"] = 100 * statistics.mean(values.values())
    return scores


def checks():
    problems = training.input_problems("lfm3")
    require(not problems, str(problems))
    historical = json.loads((OLD / "qasper_robustness_execution.json").read_bytes())
    ref = json.loads((OLD / "qasper_lfm3_robustness_summary.json").read_bytes())["battery"]["scores"]["ft_replay"]
    archived = [r for r in common.read_jsonl(OLD / "qasper_lfm3_robustness_20261210.jsonl")
                if r["model_key"] == "ft_replay"]
    jobs, hashes = {}, {}
    for task in battery.TASKS:
        items = battery.jobs(task)
        jobs[task] = {j["item"]["item_id"] for j in items}
        require(len(items) == len(jobs[task]) == analysis.FULL[task], f"Wrong job count: {task}")
        hashes[task] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    old_scores = per_task(archived, jobs)
    require(old_scores.keys() == ref.keys() and all(math.isclose(v, ref[k], abs_tol=1e-8)
            for k, v in old_scores.items()), "Historical scorer mismatch")
    # The recovered test file includes newly generated retrieval fields. Only full-paper
    # prompts enter this battery. Verify the pinned raw test data, references and full
    # token counts for every question against the historical evidence.
    followups = json.loads((OLD / "qasper_followups_inputs.json").read_bytes())
    require(common.sha256(common.RAW / "qasper-test-v0.3.json") == followups["test_json_sha256"],
            "Raw test split differs")
    refs = json.loads((OLD / "qasper_test_references.json").read_bytes())
    prompts = {r["item_id"]: r for r in common.read_jsonl(common.WORK / "test_prompts.jsonl")}
    for row in (r for r in archived if r["task"] == "qasper_test"):
        item = prompts[row["item_id"]]
        ref_item = refs[row["item_id"]]
        require(item["answers"] == ref_item["answers"] and item["paper_id"] == ref_item["paper_id"]
                and item["full_tokens"] == row["prompt_tokens"], "Qasper test reference or token count differs")
    prepared = json.loads((common.WORK / "prepare_manifest.json").read_bytes())
    require(common.sha256(common.WORK / "eval_prompts.jsonl") == prepared["sha256"]["eval_prompts.jsonl"]
            == "b93967f9c0a6560fbbb648d7c9515e555632efbbd3ac489fbfaab02eac18a20e", "LongBench prompts differ")
    adapters = {}
    for seed in (43, 44):
        record = training.REPORTS / "train_records" / f"lfm3_replay_s{seed}.json"
        data = json.loads(record.read_bytes())
        require(data["seed"] == seed and data["replay"] and data["steps"] == 574, "Wrong train record")
        adapter = Path(data["selected"]["adapter"])
        require(adapter.parent == common.WORK / f"lora_replay_s{seed}", "Unexpected adapter")
        require(data["training_record_sha256"] == training.sha256(adapter.parent / "train_record.json"),
                "Training record changed")
        adapters[str(seed)] = dict(path=str(adapter), sha256=training.sha256(adapter / "adapter_model.safetensors"))
    version = api("/api/version")["version"]
    protocol = dict(seeds=[43, 44], adapters=adapters, training_input_sha256={
        p.name: h for p, h in training.INPUTS["lfm3"].items()}, job_sha256=hashes,
        ollama=version, historical_ollama=historical["signature"]["ollama"],
        parallel_requests=1, server_settings=SERVER_SETTINGS, historical_scores=old_scores,
        test_prompts_sha256=training.sha256(common.WORK / "test_prompts.jsonl"),
        test_full_count_verified=1451,
        historical_seed_42="Archived results only. Compare descriptively across runtime versions.")
    manifest = REPORT / "execution.json"
    if manifest.exists():
        require(json.loads(manifest.read_bytes()) == protocol, "Evaluation inputs or runtime changed")
    else:
        write(manifest, protocol)
    print("Verified both adapters, all seven evaluation item sets and historical scores", flush=True)
    return jobs, protocol


def evaluate(jobs, protocol):
    tags = {}
    for seed in (43, 44):
        name = f"ft_replay_s{seed}"
        tag = MODELS[f"replay_s{seed}"]
        path = REPORT / f"export_s{seed}.json"
        if not path.exists():
            status("export", seed=seed)
            subprocess.run([CUDA, "-u", str(common.HERE / "03_export_gguf.py"), name],
                           cwd=common.ROOT, check=True)
            data = json.loads((common.WORK / "gguf" / f"export_{name}.json").read_bytes())
            write(path, dict(data, adapter_sha256=protocol["adapters"][str(seed)]["sha256"]))
        export = json.loads(path.read_bytes())
        current = {m["name"]: m["digest"] for m in api("/api/tags")["models"]}
        require(export["tag"] == tag and export["ollama_digest"] == current.get(tag)
                and export["adapter_sha256"] == protocol["adapters"][str(seed)]["sha256"],
                "Export tag or adapter mismatch")
        tags[tag] = export["ollama_digest"]
    require(api("/api/version")["version"] == protocol["ollama"], "Ollama version changed")
    common.REPORTS = LOG
    runtime = EvaluationRuntime(MODELS, tags, protocol["ollama"])
    runtime.freeze = REPORT / "execution.json"
    battery.MODELS = MODELS
    battery.OUT = REPORT / "battery.jsonl"
    battery.RUNS = REPORT / "runs.jsonl"
    scores = {}
    try:
        runtime.start(1)
        if battery.RUNS.exists():
            require(all(r["digest"] == tags[r["model"]] and r["ollama"] == protocol["ollama"]
                        for r in common.read_jsonl(battery.RUNS)), "Previous run used different weights or runtime")
        for key in MODELS:
            for task in battery.TASKS:
                status("evaluation", model=key, task=task)
                battery.run(key, task, tags, protocol["ollama"], runtime)
            rows = [r for r in common.read_jsonl(battery.OUT) if r["model_key"] == key]
            scores[key] = dict(scores=per_task(rows, jobs), errors=sum(bool(r["error"]) for r in rows))
            write(REPORT / f"{key}_scores.json", scores[key])
        write(REPORT / "summary.json", dict(
            ollama=protocol["ollama"], historical_ollama=protocol["historical_ollama"],
            historical_seed_42=protocol["historical_scores"], new_seeds=scores,
            seed_43_44_statistics={metric: dict(
                mean=statistics.mean(v["scores"][metric] for v in scores.values()),
                sample_sd=statistics.stdev(v["scores"][metric] for v in scores.values()),
                minimum=min(v["scores"][metric] for v in scores.values()),
                maximum=max(v["scores"][metric] for v in scores.values()))
                for metric in protocol["historical_scores"]}))
    finally:
        runtime.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    jobs, protocol = checks()
    if args.check:
        return
    import msvcrt
    LOG.mkdir(parents=True, exist_ok=True)
    with (LOG / "queue.lock").open("a+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            status("queued_after_ministral")
            finished = training.REPORTS / "ministral_rebuilt/summary.json"
            while not finished.is_file():
                time.sleep(20)
            data = json.loads(finished.read_bytes())
            require(data["seeds"] == [42, 43, 44], "Ministral summary incomplete")
            while training.gpu_busy():
                time.sleep(20)
            jobs, protocol = checks()
            evaluate(jobs, protocol)
            status("complete")
        except BaseException as exc:
            status("failed", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
