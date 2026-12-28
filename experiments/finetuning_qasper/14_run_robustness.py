"""Evaluate the models of the robustness study through Ollama (protocol_robustness.json, "evaluation").

System Python with the RQ1 scorers, as 09_run_controls.py and 12_run_followups.py. Five models, each on
the same battery, in this order: qasper200 (full paper), gsm8k300, ifeval541, qasper_test (1,451, full
paper), multinews200, euroifeval541, eummlu527. The base and the archived seed-42 build are re-run so
that every model is compared within one Ollama version. Prompts, options and jobs come from
09_run_controls.py and 12_run_followups.py, unchanged.

    python experiments/finetuning_qasper/14_run_robustness.py                  # every installed model
    python experiments/finetuning_qasper/14_run_robustness.py ft_s43 ft_s44    # selected models
    python experiments/finetuning_qasper/14_run_robustness.py ft_s43:qasper200 # one model and task

Appends one JSON line per item to results/finetuning_qasper/qasper_lfm3_robustness_20261210.jsonl,
skips what is already recorded and refuses to start if a requested model is missing.

Before the first evaluation response, parallel_runtime.py tests 1/2/4 concurrent
requests on synthetic prompts and freezes one condition for the whole battery.
It uses a private Ollama server after training; the normal server is left alone.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import common
from common import REPORTS, WORK, read_jsonl
from parallel_runtime import EvaluationRuntime, completed_rows

HERE = Path(__file__).resolve().parent
OUT = REPORTS / "qasper_lfm3_robustness_20261210.jsonl"
RUNS = OUT.with_name("qasper_lfm3_robustness_20261210_runs.jsonl")
MODELS = {"own_base": "lfm3-qasper-own-base:f16", "ft_s42": "lfm3-qasper-ft:f16",
          "ft_s43": "lfm3-qasper-ft-s43:f16", "ft_s44": "lfm3-qasper-ft-s44:f16",
          "ft_replay": "lfm3-qasper-ft-replay:f16"}
TASKS = ["qasper200", "gsm8k300", "ifeval541", "qasper_test", "multinews200", "euroifeval541", "eummlu527"]


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


controls = load("controls", "09_run_controls.py")
followups = load("followups", "12_run_followups.py")
load_items, prompt, score = followups.load_items, followups.prompt, followups.score


def jobs(task: str) -> list[dict]:
    if task == "qasper200":
        items = {x["item_id"]: x for x in load_items("longbench_qasper")}
        return [{"benchmark": "longbench_qasper", "item": items[p["item_id"]], "kind": "generate",
                 "text": p["full_user"]} for p in read_jsonl(WORK / "eval_prompts.jsonl")]
    if task == "gsm8k300":
        out = []
        for item in controls.gsm8k_items():
            fn, ctx, stop = prompt("gsm8k", item)
            out.append({"benchmark": "gsm8k", "item": item, "kind": "generate", "text": fn(ctx), "stop": stop})
        return out
    if task == "ifeval541":
        out = []
        for item in load_items("ifeval"):
            fn, ctx, stop = prompt("ifeval", item)
            out.append({"benchmark": "ifeval", "item": item, "kind": "generate", "text": fn(ctx), "stop": stop})
        return out
    if task == "qasper_test":
        return followups.jobs("test_own_base_full")
    return followups.jobs({"multinews200": "multinews_own_base", "euroifeval541": "euroifeval_own_base",
                           "eummlu527": "eummlu_own_base"}[task])


def run(key: str, task: str, tags: dict, version: str, runtime: EvaluationRuntime) -> None:
    model = MODELS[key]
    arm = f"{key}:{task}"
    recorded = read_jsonl(OUT) if OUT.exists() else []
    if any(r.get("parallel_requests") != runtime.parallel or r.get("server_parallel") != runtime.parallel or
           r.get("execution_manifest") != runtime.freeze.name for r in recorded):
        raise RuntimeError("Stored responses do not match the frozen concurrency")
    done = {(r["arm"], r["item_id"]) for r in recorded}
    if len(done) != len(recorded):
        raise RuntimeError("Duplicate response identities in the evaluation file")
    todo = [j for j in jobs(task) if (arm, j["item"]["item_id"]) not in done]
    if not todo:
        return
    runtime.unload()
    warm, _ = followups.generate(model, "Reply with only: OK")
    if "error" in warm:
        raise SystemExit(f"{model}: {warm['error']}")
    runtime.require_gpu(model)
    with RUNS.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"arm": arm, "model": model, "digest": tags[model], "ollama": version,
                            "started_utc": datetime.now(timezone.utc).isoformat(),
                            "parallel_requests": runtime.parallel, "server_parallel": runtime.parallel,
                            "execution_manifest": runtime.freeze.name}) + "\n")
    print(f"[{datetime.now():%H:%M:%S}] {arm}: {model}, {len(todo)} items", flush=True)
    def answer(j):
        cropped = None
        if j["kind"] == "chat":
            r, dt = followups.chat(model, j["system"], j["user"], j["options"])
        elif j["kind"] == "fit":
            template_fn, context, stop = prompt(j["benchmark"], j["item"])
            text, cropped = followups.fit(model, template_fn, context)
            r, dt = followups.generate(model, text, stop)
        else:
            r, dt = followups.generate(model, j["text"], j.get("stop"))
        raw = r.get("response", "") if "error" not in r else ""
        return j, r, dt, raw, cropped

    # Generate concurrently; score and append in the main thread. Some scorers
    # initialize shared modules, so they must not run inside request threads.
    with OUT.open("a", encoding="utf-8", newline="\n") as handle:
        for n, (j, r, dt, raw, cropped) in enumerate(completed_rows(answer, todo, runtime.parallel), 1):
            sc, loose = None, None
            if j["benchmark"] in ("longbench_qasper", "longbench_multinews", "gsm8k", "ifeval"):
                s = score(j["benchmark"], j["item"], raw)
                sc, loose = s["score"], s.get("prompt_loose")
            elif j["benchmark"] == "qasper_test":
                sc = score("longbench_qasper", j["item"], raw)["score"]
            row = {"arm": arm, "model_key": key, "model": model, "task": task, "benchmark": j["benchmark"],
                   "item_id": j["item"]["item_id"], "paper_id": j.get("paper_id"), "score": sc, "prompt_loose": loose,
                   "cropped": cropped, "prompt_tokens": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
                   "done_reason": "error" if "error" in r else r.get("done_reason"), "error": r.get("error"),
                   "latency_s": dt, "prompt_eval_s": (r.get("prompt_eval_duration") or 0) / 1e9,
                   "eval_s": (r.get("eval_duration") or 0) / 1e9, "response": raw,
                   "parallel_requests": runtime.parallel, "server_parallel": runtime.parallel,
                   "execution_manifest": runtime.freeze.name}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if n % 100 == 0:
                print(f"[{datetime.now():%H:%M:%S}]   {arm} {n}/{len(todo)}", flush=True)
    runtime.require_gpu(model)
    runtime.unload()


def main(wanted: list[str]) -> None:
    tags = {m["name"]: m["digest"] for m in json.loads(urlopen(common.OLLAMA + "/api/tags", timeout=30).read())["models"]}
    version = json.loads(urlopen(common.OLLAMA + "/api/version", timeout=30).read()).get("version")
    selected = {key: model for key, model in MODELS.items()
                if not wanted or any(w == key or w in TASKS or w.startswith(key + ":") for w in wanted)}
    missing = [model for model in selected.values() if model not in tags]
    if missing:
        raise SystemExit(f"Models missing; evaluation left incomplete: {missing}")
    identities = {model: tags[model] for model in MODELS.values() if model in tags}
    with EvaluationRuntime(MODELS, identities, version) as runtime:
        for key in selected:
            for task in TASKS:
                if wanted and not any(w in (key, f"{key}:{task}", task) for w in wanted):
                    continue
                run(key, task, tags, version, runtime)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
