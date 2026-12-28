"""Generate and score the evaluation arms of protocol.json through Ollama (Python, which has
the LongBench/IFEval scorer dependencies used by the RQ1 suite).

    python experiments/finetuning_qasper/04_run_eval.py lib_base_full lib_base_rag ...
    python experiments/finetuning_qasper/04_run_eval.py retention:own_base retention:ft
Appends one JSON line per item to results/finetuning_qasper/qasper_lfm3_rag_ft_predictions.jsonl and
skips items already recorded, so an interrupted run resumes.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime

from common import NUM_CTX, NUM_PREDICT, REPORTS, ROOT, STUDY, WORK, post, read_jsonl

sys.path.insert(0, str(ROOT / "experiments/rq1_local_matrix"))
from rq1.common import HERE as RQ1_HERE, read  # noqa: E402
from rq1.tasks import load_items, prompt, score  # noqa: E402

MODELS = {"lib_base": "lfm3:1.7b-q4_K_M", "own_base": "lfm3-qasper-own-base:f16", "ft": "lfm3-qasper-ft:f16"}
OUT = REPORTS / f"{STUDY}.jsonl"


def done_keys() -> set:
    return {(r["arm"], r["benchmark"], r["item_id"]) for r in read_jsonl(OUT)} if OUT.exists() else set()


def generate(model: str, text: str, stop=None) -> tuple[dict, float]:
    opts = {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}
    if stop:
        opts["stop"] = stop
    t0 = time.monotonic()
    r = post("/api/generate", {"model": model, "prompt": text, "think": False, "stream": False, "options": opts})
    return r, time.monotonic() - t0


def unload_all() -> None:
    from urllib.request import urlopen
    for m in json.loads(urlopen("http://127.0.0.1:11434/api/ps", timeout=10).read()).get("models", []):
        post("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
    time.sleep(0.5)


def record(row: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(arm: str) -> None:
    done = done_keys()
    if arm.startswith("retention:"):
        key = arm.split(":", 1)[1]
        model = MODELS[key]
        jobs = []
        for b in ("gsm8k", "ifeval"):
            items = load_items(b)
            if b == "gsm8k":
                ids = read(RQ1_HERE / "budget_selection.json")[b]["item_ids"]
                byid = {x["item_id"]: x for x in items}
                items = [byid[i] for i in ids]
            jobs += [(b, it) for it in items]
        label = f"{key}_retention"
    else:
        key, mode = arm.rsplit("_", 1)
        model = MODELS[key]
        items = {x["item_id"]: x for x in load_items("longbench_qasper")}
        jobs = [("longbench_qasper", (items[p["item_id"]], p)) for p in read_jsonl(WORK / "eval_prompts.jsonl")]
        label = arm
    unload_all()
    warm, _ = generate(model, "Reply with only: OK")
    if "error" in warm:
        raise SystemExit(f"{model}: {warm['error']}")
    print(f"[{datetime.now():%H:%M:%S}] {label}: {model} loaded", flush=True)
    for n, (b, payload) in enumerate(jobs, 1):
        if b == "longbench_qasper":
            item, pr = payload
            text, stop = pr[f"{mode}_user"], None
        else:
            item = payload
            fn, ctx, stop = prompt(b, item)
            text = fn(ctx)
        if (label, b, item["item_id"]) in done:
            continue
        r, dt = generate(model, text, stop)
        if "error" in r:
            print(f"  {b} {item['item_id']}: ERROR {r['error']}", flush=True)
            continue
        raw = r.get("response", "")
        sc = score(b, item, raw)
        record({"arm": label, "model": model, "benchmark": b, "item_id": item["item_id"],
                "score": sc["score"], "prompt_loose": sc.get("prompt_loose"),
                "prompt_tokens": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
                "done_reason": r.get("done_reason"), "latency_s": dt,
                "prompt_eval_s": (r.get("prompt_eval_duration") or 0) / 1e9,
                "eval_s": (r.get("eval_duration") or 0) / 1e9, "response": raw})
        if n % 25 == 0:
            print(f"[{datetime.now():%H:%M:%S}]   {label} {n}/{len(jobs)}", flush=True)
    unload_all()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for a in sys.argv[1:]:
        run(a)
