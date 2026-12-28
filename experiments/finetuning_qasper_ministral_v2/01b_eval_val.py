"""Evaluate one or more Ollama builds on the held-out 299-item Qasper validation split (val_full.jsonl).

Strictly uses val_full.jsonl (89 held-out training papers, disjoint from LongBench Qasper and Qasper test)
to measure generative validation F1, answer length, and 'unanswerable' calibration without touching any test set.

    python experiments/finetuning_qasper_ministral_v2/01b_eval_val.py ministral3-qasper-own-base:f16 ...
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import time
from urllib.request import Request, urlopen

from v2common import NUM_CTX, NUM_PREDICT, OLLAMA, PARALLEL, PARENT, REPORTS, WORK, generate, read_jsonl

spec_f = importlib.util.spec_from_file_location("followups", PARENT / "12_run_followups.py")
followups = importlib.util.module_from_spec(spec_f)
spec_f.loader.exec_module(followups)

spec_p = importlib.util.spec_from_file_location("parallel_runtime", PARENT / "parallel_runtime.py")
parallel_runtime = importlib.util.module_from_spec(spec_p)
spec_p.loader.exec_module(parallel_runtime)

score_fn = followups.score
completed_rows = parallel_runtime.completed_rows
GEN = {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}


def unload() -> None:
    for server in sorted({"http://127.0.0.1:11434", OLLAMA}):
        try:
            for m in json.loads(urlopen(server + "/api/ps", timeout=15).read()).get("models", []):
                req = Request(server + "/api/generate", headers={"Content-Type": "application/json"},
                              data=json.dumps({"model": m["name"], "keep_alive": 0, "stream": False}).encode())
                urlopen(req, timeout=60).read()
        except Exception:
            pass


def eval_model(tag: str, val_items: list[dict], out_path) -> dict:
    unload()
    warm, _ = generate(tag, "Reply with only: OK", GEN)
    if "error" in warm:
        raise SystemExit(f"{tag}: {warm['error']}")

    def ask(it: dict):
        r, dt = generate(tag, it["user"], GEN)
        return it, r, dt

    t0 = time.monotonic()
    rows = []
    for n, (it, r, dt) in enumerate(completed_rows(ask, val_items, PARALLEL), 1):
        raw = r.get("response", "") if "error" not in r else ""
        sc = score_fn("longbench_qasper", {"answers": it["answers"]}, raw)["score"]
        rows.append({
            "question_id": it["question_id"],
            "paper_id": it["paper_id"],
            "score": sc,
            "eval_count": r.get("eval_count"),
            "done_reason": "error" if "error" in r else r.get("done_reason"),
            "error": r.get("error"),
            "response": raw,
            "gold_unanswerable": any("unanswerable" in a.lower() for a in it["answers"]),
        })
        if n % 100 == 0:
            print(f"  [{tag}] {n}/{len(val_items)} ({time.monotonic() - t0:.0f}s)", flush=True)
    unload()

    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    f1_all = 100.0 * statistics.mean(r["score"] for r in rows)
    ans_rows = [r for r in rows if not r["gold_unanswerable"]]
    unans_rows = [r for r in rows if r["gold_unanswerable"]]
    f1_ans = 100.0 * statistics.mean(r["score"] for r in ans_rows)
    f1_unans = 100.0 * statistics.mean(r["score"] for r in unans_rows)
    pred_unans = sum(1 for r in rows if "unanswerable" in (r["response"] or "").lower())
    fp_unans = sum(1 for r in ans_rows if "unanswerable" in (r["response"] or "").lower())
    med_tok = statistics.median(r["eval_count"] or 0 for r in rows)
    empty = sum(1 for r in rows if not (r["response"] or "").strip())
    summary = {
        "tag": tag,
        "n": len(rows),
        "val_f1": round(f1_all, 2),
        "val_f1_answerable": round(f1_ans, 2),
        "val_f1_unanswerable": round(f1_unans, 2),
        "pred_unanswerable": pred_unans,
        "pred_unanswerable_pct": round(100.0 * pred_unans / len(rows), 1),
        "false_unanswerable_on_answerable": fp_unans,
        "median_tokens": med_tok,
        "empty": empty,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    print(json.dumps(summary), flush=True)
    return summary


def main(tags: list[str]) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    val_items = read_jsonl(WORK / "val_full.jsonl")
    out_dir = REPORTS / "val_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for tag in tags:
        safe = tag.replace(":", "_").replace("/", "_")
        summaries.append(eval_model(tag, val_items, out_dir / f"{safe}.jsonl"))
    print("\n=== SUMMARY ===")
    for s in summaries:
        print(f"{s['tag']:38s} | F1={s['val_f1']:5.2f} (ans={s['val_f1_answerable']:5.2f}, unans={s['val_f1_unanswerable']:5.2f}) "
              f"| pred_unans={s['pred_unanswerable']:3d}/{s['n']} ({s['pred_unanswerable_pct']:4.1f}%, FP={s['false_unanswerable_on_answerable']:3d}) "
              f"| med_tok={s['median_tokens']:4.1f}")


if __name__ == "__main__":
    main(sys.argv[1:])
