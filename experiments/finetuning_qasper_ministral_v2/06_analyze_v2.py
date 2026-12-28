"""Analyse the Ministral 3 3B v2 battery beside LFM3-1.7B, including calibration diagnostics."""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import defaultdict

import numpy as np

from v2common import PARENT, REPORTS, ROOT, WORK, read_jsonl

spec = importlib.util.spec_from_file_location("lfm_analysis", PARENT / "16_analyze_robustness.py")
lfm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lfm)
Scorer, compare, describe, METRICS, FULL = lfm.Scorer, lfm.compare, lfm.describe, lfm.METRICS, lfm.FULL

BATTERY = REPORTS / "qasper_ministral3_v2_battery.jsonl"
OUT_JSON = REPORTS / "qasper_ministral3_v2_summary.json"
OUT_MD = OUT_JSON.with_suffix(".md")
LFM_SUMMARY = ROOT / "results/finetuning_qasper/qasper_lfm3_robustness_summary.json"
MODELS = ["own_base", "ft", "ft_replay"]
LFM_KEYS = {"own_base": "own_base", "ft": "ft_s42", "ft_replay": "ft_replay"}


def lengths(by: dict) -> dict:
    out = {}
    for (model, task), rows in by.items():
        counts = [r["eval_count"] or 0 for r in rows.values()]
        unans = sum(1 for r in rows.values() if "unanswerable" in (r["response"] or "").lower())
        out[f"{model}|{task}"] = {
            "mean_generated": statistics.mean(counts),
            "median_generated": statistics.median(counts),
            "empty": sum(not (r["response"] or "").strip() for r in rows.values()),
            "capped": sum(r["done_reason"] == "length" for r in rows.values()),
            "pred_unanswerable": unans,
            "pred_unanswerable_pct": round(100.0 * unans / len(rows), 2),
            "median_latency_s": statistics.median(r["latency_s"] for r in rows.values()),
        }
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    md = ["# Qasper fine-tuning v2 with Ministral 3 3B", ""]
    rows = read_jsonl(BATTERY) if BATTERY.exists() else []
    by = defaultdict(dict)
    for r in rows:
        by[(r["model_key"], r["task"])][r["item_id"]] = r
    complete = {k: v for k, v in by.items() if len(v) == FULL[k[1]]}
    papers = {
        "qasper200": {
            i: v["document"] for i, v in
            json.loads((ROOT / "results/finetuning_qasper/qasper_audit_inputs.json").read_text(encoding="utf-8"))["items"].items()
        },
        "qasper_test": {r["item_id"]: r["paper_id"] for r in rows if r["task"] == "qasper_test"},
    }
    scorer = Scorer()
    scores = {k: scorer.metrics(k[1], v) for k, v in complete.items()}
    cols = [(t, m) for t in FULL for m in METRICS[t]]
    lfm3 = json.loads(LFM_SUMMARY.read_text(encoding="utf-8"))["battery"]
    summary: dict = {
        "complete": sorted(f"{m}:{t}" for m, t in complete),
        "scores": {}, "vs_base": {}, "replay_vs_ft": {}, "lengths": lengths(complete),
    }

    md += ["## Scores (complete cells; LFM3-1.7B in brackets)", ""]
    md += ["| Model | " + " | ".join(f"{t} {m}" for t, m in cols) + " |", "|---|" + "---:|" * len(cols)]
    for model in MODELS:
        cells = []
        for t, m in cols:
            s = scores.get((model, t), {}).get(m)
            val = None if s is None else 100 * float(np.mean(list(s.values())))
            summary["scores"].setdefault(model, {})[f"{t}:{m}"] = val
            ref = lfm3["scores"].get(LFM_KEYS[model], {}).get(f"{t}:{m}")
            cells.append(("" if val is None else f"{val:.2f}") + ("" if ref is None else f" [{ref:.2f}]"))
        md.append(f"| {model} | " + " | ".join(cells) + " |")
    md.append("")

    md += ["## Each fine-tuned build minus the base (LFM3-1.7B in brackets)", "",
           "| Build | Task | Metric | Difference | LFM3 |", "|---|---|---|---|---:|"]
    for model in MODELS[1:]:
        for t, m in cols:
            if (model, t) in scores and ("own_base", t) in scores:
                r = compare(t, scores[(model, t)][m], scores[("own_base", t)][m], papers)
                summary["vs_base"][f"{model}|{t}:{m}"] = r
                ref = lfm3["vs_base"].get(f"{LFM_KEYS[model]}|{t}:{m}", {}).get("difference")
                md.append(f"| {model} | {t} | {m} | {describe(r)} | {'' if ref is None else f'{ref:+.2f}'} |")
    md.append("")

    md += ["## Replay against Qasper-only (ft_replay - ft)", "", "| Task | Metric | Difference | LFM3 |", "|---|---|---|---:|"]
    for t, m in cols:
        if ("ft_replay", t) in scores and ("ft", t) in scores:
            r = compare(t, scores[("ft_replay", t)][m], scores[("ft", t)][m], papers)
            summary["replay_vs_ft"][f"{t}:{m}"] = r
            ref = lfm3["replay"].get(f"{t}:{m}", {}).get("difference")
            md.append(f"| {t} | {m} | {describe(r)} | {'' if ref is None else f'{ref:+.2f}'} |")
    md.append("")

    md += ["## Response length & unanswerable calibration", "",
           "| Build | Task | Mean tok | Med tok | Empty | Capped | Pred unans (%) | Med latency s |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for key, v in summary["lengths"].items():
        model, task = key.split("|")
        md.append(f"| {model} | {task} | {v['mean_generated']:.1f} | {v['median_generated']:.1f} | {v['empty']} | "
                  f"{v['capped']} | {v['pred_unanswerable']} ({v['pred_unanswerable_pct']:.1f}%) | {v['median_latency_s']:.2f} |")
    md.append("")

    REPORTS.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    OUT_MD.write_bytes(("\n".join(md) + "\n").encode("utf-8"))
    print("\n".join(md))


if __name__ == "__main__":
    main()
