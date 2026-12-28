"""Analyse the Ministral 3 3B repetition (protocol.json, "statistics") beside the LFM3-1.7B results.

System Python. Scores every stored response with the scorers of experiments/finetuning_qasper/16_analyze_robustness.py
(the AI2 verifier for GSM8K, the strict European IFEval PT check, exact and first-character EU-MMLU), and the
paired tests of that study: paper-level bootstrap and sign-flip permutation for the two Qasper tasks, an item
bootstrap for MultiNews and exact McNemar tests for the binary tasks. The LFM3 rows are read from
results/finetuning_qasper/qasper_lfm3_robustness_summary.json and set beside, never pooled.

    python experiments/finetuning_qasper_ministral/06_analyze.py

Writes results/finetuning_qasper_ministral/qasper_ministral3_summary.{json,md}.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import defaultdict

import numpy as np

from mcommon import PARENT, REPORTS, ROOT, read_jsonl

spec = importlib.util.spec_from_file_location("lfm_analysis", PARENT / "16_analyze_robustness.py")
lfm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lfm)
Scorer, compare, describe, METRICS, FULL = lfm.Scorer, lfm.compare, lfm.describe, lfm.METRICS, lfm.FULL

BATTERY = REPORTS / "qasper_ministral3_battery_20261213.jsonl"
OUT_JSON = REPORTS / "qasper_ministral3_summary.json"
OUT_MD = OUT_JSON.with_suffix(".md")
LFM_SUMMARY = ROOT / "results/finetuning_qasper/qasper_lfm3_robustness_summary.json"
MODELS = ["own_base", "ft", "ft_replay"]
LFM_KEYS = {"own_base": "own_base", "ft": "ft_s42", "ft_replay": "ft_replay"}


def training(md: list[str]) -> dict:
    out = {}
    md += ["## Training runs", "", "| Run | Examples | Selected epoch | Val loss (epochs) | Hours | Tok/s | GPU kWh | Peak VRAM GiB |",
           "|---|---:|---:|---|---:|---:|---:|---:|"]
    for name in ("ft", "ft_replay"):
        p = REPORTS / "train_records" / f"{name}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        out[name] = {"examples": r["train_examples"], "selected_epoch": r["selected"]["epoch"],
                     "val_loss": {h["epoch"]: h["val_loss"] for h in r["history"]}, "hours": r["train_time_s"] / 3600,
                     "tokens_per_s": r["tokens_per_s"], "gross_kwh": r["gross_gpu_energy_j"] / 3.6e6,
                     "peak_vram_gib": r["peak_allocated_vram_gib"], "trainable_params": r["trainable_params"],
                     "total_params": r["total_params"]}
        o = out[name]
        losses = ", ".join(f"{v:.4f}" for v in o["val_loss"].values())
        md.append(f"| {name} | {o['examples']} | {o['selected_epoch']} | {losses} | {o['hours']:.2f} | "
                  f"{o['tokens_per_s']:.0f} | {o['gross_kwh']:.2f} | {o['peak_vram_gib']:.1f} |")
    md.append("")
    return out


def lengths(by: dict) -> dict:
    """Mean and median generated tokens, empty answers and output-cap hits per model and task."""
    out = {}
    for (model, task), rows in by.items():
        counts = [r["eval_count"] or 0 for r in rows.values()]
        out[f"{model}|{task}"] = {"mean_generated": statistics.mean(counts), "median_generated": statistics.median(counts),
                                 "empty": sum(not (r["response"] or "").strip() for r in rows.values()),
                                 "capped": sum(r["done_reason"] == "length" for r in rows.values()),
                                 "median_latency_s": statistics.median(r["latency_s"] for r in rows.values())}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    md = ["# Qasper fine-tuning repeated with Ministral 3 3B (protocol.json)", ""]
    summary: dict = {"training": training(md)}

    rows = read_jsonl(BATTERY) if BATTERY.exists() else []
    by = defaultdict(dict)
    for r in rows:
        by[(r["model_key"], r["task"])][r["item_id"]] = r
    complete = {k: v for k, v in by.items() if len(v) == FULL[k[1]]}
    papers = {"qasper200": {i: v["document"] for i, v in
                            json.loads((ROOT / "results/finetuning_qasper/qasper_audit_inputs.json").read_text(encoding="utf-8"))["items"].items()},
              "qasper_test": {r["item_id"]: r["paper_id"] for r in rows if r["task"] == "qasper_test"}}
    scorer = Scorer()
    scores = {k: scorer.metrics(k[1], v) for k, v in complete.items()}
    cols = [(t, m) for t in FULL for m in METRICS[t]]
    lfm3 = json.loads(LFM_SUMMARY.read_text(encoding="utf-8"))["battery"]
    summary.update({"complete": sorted(f"{m}:{t}" for m, t in complete), "scores": {}, "vs_base": {}, "replay_vs_ft": {},
                    "lengths": lengths(complete)})

    md += ["## Scores (complete cells; LFM3-1.7B of the round-3 battery in brackets)", ""]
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

    md += ["## Each fine-tuned build minus the base (LFM3-1.7B difference in brackets)", "",
           "| Build | Task | Metric | Difference | LFM3 |", "|---|---|---|---|---:|"]
    for model in MODELS[1:]:
        for t, m in cols:
            if (model, t) in scores and ("own_base", t) in scores:
                r = compare(t, scores[(model, t)][m], scores[("own_base", t)][m], papers)
                summary["vs_base"][f"{model}|{t}:{m}"] = r
                ref = lfm3["vs_base"].get(f"{LFM_KEYS[model]}|{t}:{m}", {}).get("difference")
                md.append(f"| {model} | {t} | {m} | {describe(r)} | {'' if ref is None else f'{ref:+.2f}'} |")
    md.append("")

    md += ["## Replay against the Qasper-only build (ft_replay - ft)", "", "| Task | Metric | Difference | LFM3 |", "|---|---|---|---:|"]
    for t, m in cols:
        if ("ft_replay", t) in scores and ("ft", t) in scores:
            r = compare(t, scores[("ft_replay", t)][m], scores[("ft", t)][m], papers)
            summary["replay_vs_ft"][f"{t}:{m}"] = r
            ref = lfm3["replay"].get(f"{t}:{m}", {}).get("difference")
            md.append(f"| {t} | {m} | {describe(r)} | {'' if ref is None else f'{ref:+.2f}'} |")
    md.append("")

    md += ["## Response length", "", "| Build | Task | Mean generated | Median generated | Empty | Capped | Median latency s |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for key, v in summary["lengths"].items():
        model, task = key.split("|")
        md.append(f"| {model} | {task} | {v['mean_generated']:.1f} | {v['median_generated']:.1f} | {v['empty']} | "
                  f"{v['capped']} | {v['median_latency_s']:.2f} |")
    md.append("")

    OUT_JSON.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    OUT_MD.write_bytes(("\n".join(md) + "\n").encode("utf-8"))
    print("\n".join(md))


if __name__ == "__main__":
    main()
