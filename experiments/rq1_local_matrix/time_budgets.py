"""Accuracy within time budgets on the laptop, and a check of the latency equation.

1. For every configuration and binary benchmark (HumanEval+, GSM8K read robustly, IFEval), the share of
   items solved within 5, 10 and 30 seconds of end-to-end latency, from the archived per-item records.
2. Latency as prompt reading plus token generation: each item's latency predicted from its prompt and
   output token counts and its configuration's median prefill and decode rates (Ollama's own timings),
   against the measured end-to-end latency; and the accuracy within each budget computed from the predicted
   latencies against that computed from the measured ones.

Offline and deterministic:

    python experiments/rq1_local_matrix/time_budgets.py
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gsm8k_answers import gsm8k_items  # noqa: E402

spec = importlib.util.spec_from_file_location("rq1_matrix", HERE / "analyze_matrix.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

ROOT = HERE.parents[1]
OUT = ROOT / "results/rq1_local_matrix/time_budgets.json"
BUDGETS = [5, 10, 30]
BINARY = ["humaneval_plus", "gsm8k", "ifeval"]


def laptop_records() -> dict[tuple[str, str], list[dict]]:
    targets = {x["item_id"]: a.normalise_number(x["answer"].split("####")[-1].strip()) for x in gsm8k_items()}
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with tarfile.open(a.ARCHIVE, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or not name.endswith(".jsonl") or "__" not in name:
                continue
            model, bench = name[:-6].split("__")
            for line in tar.extractfile(member).read().decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                t = r.get("terminal") or {}
                ok = float(r["score"]) if r.get("score") is not None else 0.0
                if bench == "gsm8k":
                    robust, _ = a.robust_final_answer(r.get("raw_response") or "")
                    ok = float(robust is not None and robust == targets[r["item_id"]])
                cells[(model, bench)].append({
                    "ok": ok, "latency": float(r["latency_seconds"]) if r.get("latency_seconds") else None,
                    "n_in": int(r["input_tokens"]) if r.get("input_tokens") else None,
                    "n_prefill": t.get("prompt_eval_count"), "prefill_ns": t.get("prompt_eval_duration"),
                    "n_out": t.get("eval_count"), "decode_ns": t.get("eval_duration")})
    return cells


def within(rows: list[dict], budget: float, key: str = "latency") -> float:
    return 100 * sum(r["ok"] for r in rows if r[key] is not None and r[key] <= budget) / len(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    report: dict = {"budgets_s": BUDGETS, "laptop": {}, "equation": {}}
    cells = laptop_records()
    models = sorted({m for m, _ in cells})
    print("Laptop: % of items solved within 5 / 10 / 30 s (and without a time limit)")
    for m in models:
        report["laptop"][m] = {}
        for b in BINARY:
            rows = cells[(m, b)]
            report["laptop"][m][b] = {"any": 100 * sum(r["ok"] for r in rows) / len(rows),
                                      **{str(t): within(rows, t) for t in BUDGETS}}
        print(f"  {m:18s} " + "  ".join(f"{b[:9]} " + "/".join(f"{report['laptop'][m][b][str(t)]:.1f}" for t in BUDGETS)
                                         + f" ({report['laptop'][m][b]['any']:.1f})" for b in BINARY))

    print("Equation on the laptop: median |predicted - measured| / measured, and accuracy within budgets")
    errors_all = []
    for m in models:
        rows = [r for b in BINARY + ["longbench_qasper", "longbench_multinews"] for r in cells[(m, b)]
                if r["latency"] and r["n_prefill"] and r["prefill_ns"] and r["n_out"] and r["decode_ns"]]
        prefill = statistics.median(r["n_prefill"] / (r["prefill_ns"] / 1e9) for r in rows if r["n_prefill"] >= 64)
        decode = statistics.median(r["n_out"] / (r["decode_ns"] / 1e9) for r in rows if r["n_out"] >= 16)
        errs = []
        for b in BINARY + ["longbench_qasper", "longbench_multinews"]:
            for r in cells[(m, b)]:
                n_in = r["n_in"] or r["n_prefill"] or 0
                r["predicted"] = n_in / prefill + (r["n_out"] or 0) / decode
                if r["latency"]:
                    errs.append(abs(r["predicted"] - r["latency"]) / r["latency"])
        gaps = {str(t): max(abs(within(cells[(m, b)], t, "predicted") - within(cells[(m, b)], t)) for b in BINARY)
                for t in BUDGETS}
        report["equation"][m] = {"prefill_tok_s": prefill, "decode_tok_s": decode,
                                 "median_abs_pct_error": 100 * statistics.median(errs), "max_budget_gap_points": gaps}
        errors_all += errs
        print(f"  {m:18s} prefill {prefill:7.1f} tok/s, decode {decode:6.1f} tok/s, median error "
              f"{100 * statistics.median(errs):5.1f}%, largest gap in accuracy within 5/10/30 s: "
              + "/".join(f"{gaps[str(t)]:.1f}" for t in BUDGETS))
    report["equation_overall_median_abs_pct_error"] = 100 * statistics.median(errors_all)
    print(f"  overall median error {report['equation_overall_median_abs_pct_error']:.1f}%")
    OUT.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
