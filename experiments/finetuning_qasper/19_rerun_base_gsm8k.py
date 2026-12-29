"""Repeat the 300 GSM8K questions on the LFM3 base without the harness stop strings.

The GSM8K configuration of lm-evaluation-harness ends a generation at "Q:", "</s>" or "<|im_end|>". The
prompt itself is written as "Q: ... A: ...", so the base was cut whenever its hidden reasoning quoted the
prompt, and the visible answer came back empty (18 of 300 in the robustness battery, 11 of 300 at Q4_K_M).
No other benchmark of the dissertation passes stop strings. The fine-tuned builds were never cut.

Everything else is unchanged: items and order, prompt, options and scorer come from 09_run_controls.py. The
model digests must be the archived ones. Archived files are only read.

    python experiments/finetuning_qasper/19_rerun_base_gsm8k.py                 # summary of the stored answers
    python experiments/finetuning_qasper/19_rerun_base_gsm8k.py f16             # answer with the F16 base (Ollama)
    python experiments/finetuning_qasper/19_rerun_base_gsm8k.py q4              # answer with the Q4_K_M base
    python experiments/finetuning_qasper/19_rerun_base_gsm8k.py f16 --limit 3   # short check, not saved

A run resumes where it stopped. The two bases ran at the same time, so their latencies are not comparable with
the archived ones.
"""
from __future__ import annotations

import importlib.util
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import common
from common import NUM_CTX, NUM_PREDICT, REPORTS, post, read_jsonl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rq1_local_matrix"))
from gsm8k_answers import gsm8k_items  # noqa: E402

NAME = "qasper_lfm3_base_gsm8k_nostop_20261229"
RUNS = REPORTS / f"{NAME}_runs.jsonl"
SUMMARY = REPORTS / f"{NAME}_summary.json"
BUILDS = {
    "f16": {"model": "lfm3-qasper-own-base:f16", "arm": "own_base:gsm8k300",
            "archive": "qasper_lfm3_robustness_20261210.jsonl", "runs": "qasper_lfm3_robustness_20261210_runs.jsonl"},
    "q4": {"model": "lfm3-qasper-own-base:q4_K_M", "arm": "own_base_q4_retention",
           "archive": "qasper_lfm3_controls_20261203.jsonl", "runs": "qasper_lfm3_controls_20261203_runs.jsonl"},
}


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def output(build: str) -> Path:
    return REPORTS / f"{NAME}_{build}.jsonl"


def get(route: str) -> dict:
    return json.loads(urlopen(common.OLLAMA + route, timeout=30).read())


def archived(build: str) -> dict[str, dict]:
    b = BUILDS[build]
    rows = {r["item_id"]: r for r in read_jsonl(REPORTS / b["archive"])
            if r["arm"] == b["arm"] and r["benchmark"] == "gsm8k"}
    assert len(rows) == 300, f"{build}: {len(rows)} archived rows"
    return rows


def was_cut(row: dict) -> bool:
    """The stop string fired: nothing visible, or a visible answer that ends where "Q:" would follow."""
    text = row["response"] or ""
    return row["done_reason"] == "stop" and (not text.strip() or bool(re.search(r'(\s|"|\(|:|>)$', text)))


def generate(model: str, text: str) -> tuple[dict, float]:
    options = {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}
    started = time.monotonic()
    result = post("/api/generate", {"model": model, "prompt": text, "think": False, "stream": False,
                                    "keep_alive": "10m", "options": options})
    return result, time.monotonic() - started


def run(build: str, limit: int | None) -> None:
    controls = load("controls", "09_run_controls.py")
    b = BUILDS[build]
    model = b["model"]
    tags = {m["name"]: m["digest"] for m in get("/api/tags")["models"]}
    expected = {r["digest"] for r in read_jsonl(REPORTS / b["runs"]) if r["arm"] == b["arm"]}
    if {tags.get(model)} != expected:
        raise SystemExit(f"{model}: digest {tags.get(model)} is not the archived one {expected}")
    out = output(build)
    done = {r["item_id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [x for x in controls.gsm8k_items() if x["item_id"] not in done][:limit]
    if not todo:
        print(f"{build}: complete")
        return
    warm, _ = generate(model, "Reply with only: OK")
    if "error" in warm:
        raise SystemExit(f"{model}: {warm['error']}")
    if limit is None:
        with RUNS.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"arm": b["arm"], "build": build, "model": model, "digest": tags[model],
                                "ollama": get("/api/version")["version"], "stop": None, "num_ctx": NUM_CTX,
                                "num_predict": NUM_PREDICT, "items": len(todo),
                                "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    print(f"[{datetime.now():%H:%M:%S}] {build}: {model}, {len(todo)} items", flush=True)
    for n, item in enumerate(todo, 1):
        fn, context, _ = controls.prompt("gsm8k", item)  # the third value, the stop list, is not sent
        r, seconds = generate(model, fn(context))
        if "error" in r:
            raise SystemExit(f"{build} {item['item_id']}: {r['error']}")
        raw = r.get("response", "")
        row = {"arm": b["arm"], "model_key": "own_base" if build == "f16" else "own_base_q4", "model": model,
               "task": "gsm8k300", "benchmark": "gsm8k", "item_id": item["item_id"],
               "score": controls.score("gsm8k", item, raw)["score"], "prompt_loose": None,
               "prompt_tokens": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
               "done_reason": r.get("done_reason"), "error": None, "latency_s": seconds,
               "prompt_eval_s": (r.get("prompt_eval_duration") or 0) / 1e9,
               "eval_s": (r.get("eval_duration") or 0) / 1e9, "response": raw, "thinking": r.get("thinking"),
               "stop": None}
        if limit is None:
            with out.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            print(row["item_id"], row["done_reason"], row["eval_count"], f"{seconds:.1f} s", repr(raw[-60:]))
        if n % 25 == 0:
            print(f"[{datetime.now():%H:%M:%S}]   {build} {n}/{len(todo)}", flush=True)
    post("/api/generate", {"model": model, "keep_alive": 0, "stream": False})


def summary() -> None:
    analysis = load("robustness", "16_analyze_robustness.py")
    scorer = analysis.Scorer()
    ids = [x["item_id"] for x in gsm8k_items()]
    battery = read_jsonl(REPORTS / "qasper_lfm3_robustness_20261210.jsonl")
    seeds = read_jsonl(REPORTS.parent / "finetuning_qasper_replay_seeds/lfm3_evaluation/battery.jsonl")
    tuned = {arm: {r["item_id"]: r for r in rows if r["arm"] == arm} for rows, arm in (
        (battery, "ft_s42:gsm8k300"), (battery, "ft_s43:gsm8k300"), (battery, "ft_s44:gsm8k300"),
        (battery, "ft_replay:gsm8k300"), (seeds, "replay_s43:gsm8k300"), (seeds, "replay_s44:gsm8k300"))}
    report = {"metric": "percent of 300 GSM8K questions; ai2 = last number, strict = exact answer cue"}
    for build in BUILDS:
        new = {r["item_id"]: r for r in read_jsonl(output(build))}
        assert set(new) == set(ids), f"{build}: {len(new)} of 300 answers"
        old = archived(build)
        a, b = scorer.metrics("gsm8k300", new), scorer.metrics("gsm8k300", old)
        cut = [i for i in ids if was_cut(old[i])]
        kept = [i for i in ids if i not in cut]
        mean = lambda values, which: 100 * statistics.mean(values[i] for i in which)  # noqa: E731
        report[build] = {
            "archived": {k: mean(v, ids) for k, v in b.items()}, "rerun": {k: mean(v, ids) for k, v in a.items()},
            "cut_in_archive": len(cut), "cut_now_right_ai2": sum(a["ai2"][i] for i in cut),
            "not_cut": {"n": len(kept), "same_text": sum(new[i]["response"] == old[i]["response"] for i in kept),
                        "archived_ai2": mean(b["ai2"], kept), "rerun_ai2": mean(a["ai2"], kept)},
            "output_cap": {"archived": sum(r["done_reason"] == "length" for r in old.values()),
                           "rerun": sum(r["done_reason"] == "length" for r in new.values())},
            "empty": {"archived": sum(not r["response"].strip() for r in old.values()),
                      "rerun": sum(not r["response"].strip() for r in new.values())}}
        if build == "f16":
            report["tuned_minus_base_f16"] = {
                arm: {m: analysis.compare("gsm8k300", scorer.metrics("gsm8k300", rows)[m], a[m], {})
                      for m in ("ai2", "strict")} for arm, rows in tuned.items()}
    SUMMARY.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    limit = int(args[args.index("--limit") + 1]) if "--limit" in args else None
    builds = [a for a in args if a in BUILDS]
    for build in builds:
        run(build, limit)
    if not builds:
        summary()
