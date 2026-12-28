"""Generate and score the control arms of the Qasper experiment through Ollama.

Same generation settings as 04_run_eval.py (temperature 0,
seed 42, an 8,192-token context, a 2,048-token output cap, hidden reasoning disabled) and the same
scorers (rq1.tasks). Arms, in order of priority:

- own_base_{full,rag}_fewshot: the F16 base with three answered Qasper training examples before the
  question (07_prepare_controls.py), a control for answer format;
- ft_retention_worked, own_base_retention_worked: GSM8K-300 with an explicit request for worked steps
  before the 8-shot chain-of-thought prompt, a control for how much of the adapted model's loss a
  prompt recovers (the base model shows the effect of the instruction itself);
- {own_base,ft}_q4_{full,rag} and {own_base,ft}_q4_retention: the matched Q4_K_M builds of
  08_build_q4.py on Qasper, GSM8K-300 and IFEval-541, the precision a phone would run.

Appends one JSON line per item to results/finetuning_qasper/qasper_lfm3_controls_20261203.jsonl and
skips items already recorded, so an interrupted run resumes.

    python experiments/finetuning_qasper/09_run_controls.py            # all arms
    python experiments/finetuning_qasper/09_run_controls.py ft_q4_full # selected arms
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

from common import NUM_CTX, NUM_PREDICT, REPORTS, ROOT, WORK, post, read_jsonl

sys.path.insert(0, str(ROOT / "experiments/rq1_local_matrix"))
from rq1.tasks import load_items, prompt, score  # noqa: E402

OUT = REPORTS / "qasper_lfm3_controls_20261203.jsonl"
RUNS = REPORTS / "qasper_lfm3_controls_20261203_runs.jsonl"
ARCHIVED = REPORTS / "qasper_lfm3_rag_ft_predictions.jsonl"
F16 = {"own_base": "lfm3-qasper-own-base:f16", "ft": "lfm3-qasper-ft:f16"}
Q4 = {"own_base": "lfm3-qasper-own-base:q4_K_M", "ft": "lfm3-qasper-ft:q4_K_M"}
WORKED = ("Solve the problem step by step, showing each calculation, and end with "
          "\"The answer is\" followed by the final number.\n\n")
# arm -> (model, task, prompt file or variant)
ARMS = {
    "own_base_full_fewshot": (F16["own_base"], "qasper_full", "eval_prompts_fewshot.jsonl"),
    "own_base_rag_fewshot": (F16["own_base"], "qasper_rag", "eval_prompts_fewshot.jsonl"),
    "ft_retention_worked": (F16["ft"], "gsm8k_worked", None),
    "own_base_retention_worked": (F16["own_base"], "gsm8k_worked", None),
    "ft_q4_full": (Q4["ft"], "qasper_full", "eval_prompts.jsonl"),
    "ft_q4_rag": (Q4["ft"], "qasper_rag", "eval_prompts.jsonl"),
    "own_base_q4_full": (Q4["own_base"], "qasper_full", "eval_prompts.jsonl"),
    "own_base_q4_rag": (Q4["own_base"], "qasper_rag", "eval_prompts.jsonl"),
    "ft_q4_retention": (Q4["ft"], "retention", None),
    "own_base_q4_retention": (Q4["own_base"], "retention", None),
}


def generate(model: str, text: str, stop=None) -> tuple[dict, float]:
    opts = {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}
    if stop:
        opts["stop"] = stop
    t0 = time.monotonic()
    r = post("/api/generate", {"model": model, "prompt": text, "think": False, "stream": False, "options": opts})
    return r, time.monotonic() - t0


def unload_all() -> None:
    from urllib.request import urlopen
    for m in json.loads(urlopen("http://127.0.0.1:11434/api/ps", timeout=30).read()).get("models", []):
        post("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
    time.sleep(1)


def gsm8k_items() -> list[dict]:
    """The 300 GSM8K items of the retention check, in the archived order."""
    ids = []
    for r in read_jsonl(ARCHIVED):
        if r["arm"] == "own_base_retention" and r["benchmark"] == "gsm8k":
            ids.append(r["item_id"])
    assert len(ids) == 300
    byid = {x["item_id"]: x for x in load_items("gsm8k")}
    return [byid[i] for i in ids]


def jobs(task: str, prompt_file: str | None) -> list[tuple[str, dict, str, list | None]]:
    """(benchmark, item, prompt text, stop) for an arm."""
    out = []
    if task.startswith("qasper"):
        mode = task.split("_")[1]
        items = {x["item_id"]: x for x in load_items("longbench_qasper")}
        for p in read_jsonl(WORK / prompt_file):
            out.append(("longbench_qasper", items[p["item_id"]], p[f"{mode}_user"], None))
    elif task == "gsm8k_worked":
        for item in gsm8k_items():
            fn, ctx, stop = prompt("gsm8k", item)
            out.append(("gsm8k", item, WORKED + fn(ctx), stop))
    else:
        for item in gsm8k_items():
            fn, ctx, stop = prompt("gsm8k", item)
            out.append(("gsm8k", item, fn(ctx), stop))
        for item in load_items("ifeval"):
            fn, ctx, stop = prompt("ifeval", item)
            out.append(("ifeval", item, fn(ctx), stop))
    return out


def run(arm: str) -> None:
    model, task, prompt_file = ARMS[arm]
    from urllib.request import urlopen
    tags = {m["name"]: m["digest"] for m in json.loads(urlopen("http://127.0.0.1:11434/api/tags", timeout=30).read())["models"]}
    if model not in tags:
        print(f"{arm}: model {model} is not installed; skipped (run 08_build_q4.py first)", flush=True)
        return
    done = {(r["arm"], r["benchmark"], r["item_id"]) for r in read_jsonl(OUT)} if OUT.exists() else set()
    todo = [j for j in jobs(task, prompt_file) if (arm, j[0], j[1]["item_id"]) not in done]
    if not todo:
        return
    unload_all()
    warm, _ = generate(model, "Reply with only: OK")
    if "error" in warm:
        raise SystemExit(f"{model}: {warm['error']}")
    version = json.loads(urlopen("http://127.0.0.1:11434/api/version", timeout=30).read()).get("version")
    with RUNS.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"arm": arm, "model": model, "digest": tags[model], "ollama": version,
                            "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    print(f"[{datetime.now():%H:%M:%S}] {arm}: {model}, {len(todo)} items", flush=True)
    for n, (bench, item, text, stop) in enumerate(todo, 1):
        r, dt = generate(model, text, stop)
        raw = r.get("response", "") if "error" not in r else ""
        sc = score(bench, item, raw)
        row = {"arm": arm, "model": model, "benchmark": bench, "item_id": item["item_id"],
               "score": sc["score"], "prompt_loose": sc.get("prompt_loose"),
               "prompt_tokens": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
               "done_reason": "error" if "error" in r else r.get("done_reason"), "error": r.get("error"),
               "latency_s": dt, "prompt_eval_s": (r.get("prompt_eval_duration") or 0) / 1e9,
               "eval_s": (r.get("eval_duration") or 0) / 1e9, "response": raw}
        with OUT.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if n % 50 == 0:
            print(f"[{datetime.now():%H:%M:%S}]   {arm} {n}/{len(todo)}", flush=True)
    unload_all()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for a in (sys.argv[1:] or list(ARMS)):
        run(a)
