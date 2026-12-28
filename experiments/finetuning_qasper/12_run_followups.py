"""Run the follow-up Qasper studies.

Arms, all with the two F16 builds of the experiment (the unmodified base and the merged adapter):

- test_{own_base,ft}_{full,rag}: the Qasper v0.3 test split prepared by 10_prepare_followups.py,
  with the generation settings of 04_run_eval.py (8,192-token context, 2,048-token cap, temperature 0,
  seed 42, reasoning off) and LongBench's F1, best match over every annotator's answer.
- cropped_{own_base,ft}: the 200 LongBench items with the paper cropped to the length of the item's
  retrieval prompt, compared with the archived retrieval arms.
- multinews_{own_base,ft}: LongBench MultiNews (200 items) with the RQ1 prompt and ROUGE-L, the
  context cropped head-and-tail to the 6,112-token budget measured by Ollama.
- euroifeval_{own_base,ft}: European IFEval PT (541 prompts) with the protocol of the published runs
  (/api/chat with an empty system message, 4,096-token context, 1,024-token cap); scored offline.
- eummlu_{own_base,ft}: the 527 EU-MMLU questions with the protocol of the published runs (Portuguese
  system instruction, 4,096-token context, 16-token cap); scored offline.

Appends one JSON line per item to results/finetuning_qasper/qasper_lfm3_followups_20261204.jsonl and
resumes. Arms can be selected on the command line, by name or prefix:

    python experiments/finetuning_qasper/12_run_followups.py
    python experiments/finetuning_qasper/12_run_followups.py cropped multinews
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone

from common import NUM_CTX, NUM_PREDICT, REPORTS, ROOT, WORK, post, read_jsonl

sys.path.insert(0, str(ROOT / "experiments/rq1_local_matrix"))
from rq1.tasks import load_items, prompt, score  # noqa: E402

OUT = REPORTS / "qasper_lfm3_followups_20261204.jsonl"
RUNS = OUT.with_name("qasper_lfm3_followups_20261204_runs.jsonl")
MODELS = {"own_base": "lfm3-qasper-own-base:f16", "ft": "lfm3-qasper-ft:f16"}
BUDGET = NUM_CTX - NUM_PREDICT - 32
EUMMLU_PROTOCOL = ROOT / "experiments/rq2_portuguese/eu_mmlu/additional_300/protocol.json"
EUMMLU_RUNS = ROOT / "results/rq2_portuguese/eu_mmlu/runs"
ARMS = [f"{task}_{m}" for task in ("cropped", "multinews", "euroifeval", "eummlu") for m in MODELS] + \
       [f"test_{m}_{mode}" for m in MODELS for mode in ("full", "rag")]


def generate(model: str, text: str, stop=None) -> tuple[dict, float]:
    opts = {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}
    if stop:
        opts["stop"] = stop
    t0 = time.monotonic()
    r = post("/api/generate", {"model": model, "prompt": text, "think": False, "stream": False, "options": opts})
    return r, time.monotonic() - t0


def chat(model: str, system: str, user: str, options: dict) -> tuple[dict, float]:
    t0 = time.monotonic()
    r = post("/api/chat", {"model": model, "stream": False, "think": False, "options": options,
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    if "message" in r:
        r["response"] = r["message"].get("content", "")
    return r, time.monotonic() - t0


def prompt_tokens(model: str, text: str) -> int | None:
    r = post("/api/generate", {"model": model, "prompt": text, "think": False, "stream": False,
                               "options": {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": 1}})
    return r.get("prompt_eval_count")


def fit(model: str, template_fn, context: str) -> tuple[str, bool]:
    """Head-and-tail crop of the context until Ollama counts at most BUDGET prompt tokens."""
    n = prompt_tokens(model, template_fn(context))
    if n is not None and n <= BUDGET:
        return template_fn(context), False
    low, high, best = 0, len(context), template_fn("")
    while low <= high:
        keep = (low + high) // 2
        left, right = (keep + 1) // 2, keep // 2
        candidate = template_fn(context[:left] + (context[-right:] if right else ""))
        n = prompt_tokens(model, candidate)
        if n is not None and n <= BUDGET:
            best, low = candidate, keep + 1
        else:
            high = keep - 1
    return best, True


def unload_all() -> None:
    from urllib.request import urlopen
    for m in json.loads(urlopen("http://127.0.0.1:11434/api/ps", timeout=30).read()).get("models", []):
        post("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
    time.sleep(1)


def jobs(arm: str) -> list[dict]:
    """One dict per item: benchmark, item (for scoring), and how to generate it."""
    task, key = arm.split("_", 1)
    if task == "test":
        out = []
        for p in read_jsonl(WORK / "test_prompts.jsonl"):
            mode = key.rsplit("_", 1)[1]
            out.append({"benchmark": "qasper_test", "item": {"item_id": p["item_id"], "answers": p["answers"]},
                        "paper_id": p["paper_id"], "kind": "generate", "text": p[f"{mode}_user"]})
        return out
    if task == "cropped":
        items = {x["item_id"]: x for x in load_items("longbench_qasper")}
        return [{"benchmark": "longbench_qasper", "item": items[p["item_id"]], "kind": "generate",
                 "text": p["cropped_user"]} for p in read_jsonl(WORK / "eval_prompts_cropped.jsonl")]
    if task == "multinews":
        return [{"benchmark": "longbench_multinews", "item": it, "kind": "fit"} for it in load_items("longbench_multinews")]
    if task == "euroifeval":
        rows = [json.loads(x) for x in (ROOT / "data/european_ifeval_pt/data/pt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        assert len(rows) == 541
        return [{"benchmark": "european_ifeval_pt", "item": {"item_id": str(r["key"])}, "kind": "chat",
                 "system": "", "user": r["prompt"],
                 "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024, "num_gpu": -1}}
                for r in rows]
    if task == "eummlu":
        protocol = json.loads(EUMMLU_PROTOCOL.read_text(encoding="utf-8"))
        tasks = {t["id"]: t for t in json.loads((ROOT / "data/eu_mmlu_ptpt/tasks.json").read_text(encoding="utf-8"))}
        ids = []
        for run in sorted(EUMMLU_RUNS.iterdir()):
            for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip() and json.loads(line)["task_id"] not in ids:
                    ids.append(json.loads(line)["task_id"])
        assert len(ids) == 527, len(ids)
        return [{"benchmark": "eu_mmlu", "item": {"item_id": i}, "kind": "chat", "system": protocol["system_prompt"],
                 "user": tasks[i]["objective"] + protocol["user_suffix"], "options": protocol["generation"]} for i in ids]
    raise ValueError(arm)


def run(arm: str) -> None:
    from urllib.request import urlopen
    model = MODELS[arm.split("_", 1)[1].rsplit("_", 1)[0] if arm.startswith("test_") else arm.split("_", 1)[1]]
    done = {(r["arm"], r["item_id"]) for r in read_jsonl(OUT)} if OUT.exists() else set()
    todo = [j for j in jobs(arm) if (arm, j["item"]["item_id"]) not in done]
    if not todo:
        return
    unload_all()
    warm, _ = generate(model, "Reply with only: OK")
    if "error" in warm:
        raise SystemExit(f"{model}: {warm['error']}")
    tags = {m["name"]: m["digest"] for m in json.loads(urlopen("http://127.0.0.1:11434/api/tags", timeout=30).read())["models"]}
    version = json.loads(urlopen("http://127.0.0.1:11434/api/version", timeout=30).read()).get("version")
    with RUNS.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"arm": arm, "model": model, "digest": tags[model], "ollama": version,
                            "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    print(f"[{datetime.now():%H:%M:%S}] {arm}: {model}, {len(todo)} items", flush=True)
    for n, j in enumerate(todo, 1):
        cropped = None
        if j["kind"] == "chat":
            r, dt = chat(model, j["system"], j["user"], j["options"])
        elif j["kind"] == "fit":
            template_fn, context, stop = prompt(j["benchmark"], j["item"])
            text, cropped = fit(model, template_fn, context)
            r, dt = generate(model, text, stop)
        else:
            r, dt = generate(model, j["text"])
        raw = r.get("response", "") if "error" not in r else ""
        sc = None
        if j["benchmark"] in ("longbench_qasper", "longbench_multinews"):
            sc = score(j["benchmark"], j["item"], raw)["score"]
        elif j["benchmark"] == "qasper_test":
            sc = score("longbench_qasper", j["item"], raw)["score"]
        row = {"arm": arm, "model": model, "benchmark": j["benchmark"], "item_id": j["item"]["item_id"],
               "paper_id": j.get("paper_id"), "score": sc, "cropped": cropped,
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
    wanted = sys.argv[1:]
    for a in ARMS:
        if not wanted or any(a == w or a.startswith(w) for w in wanted):
            run(a)
