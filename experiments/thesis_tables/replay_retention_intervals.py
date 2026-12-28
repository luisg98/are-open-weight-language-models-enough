"""Verify paired replay-minus-base retention intervals from archived predictions.

Run with ``python -B experiments/verification/replay_retention_intervals.py``.
Uses NumPy and the existing offline robustness scorer, including its local
European IFEval PT evaluator, py3langid fallback and NLTK tokenizer data.
"""

from __future__ import annotations

import json
import math
import runpy
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
# Lowercase, as git tracks these folders, so the script also runs on case-sensitive checkouts.
OUTPUT = ROOT / "results/finetuning_qasper/replay_retention_intervals.json"
SCORER = "experiments/finetuning_qasper/16_analyze_robustness.py"
BASE, REPLAY = "own_base", "ft_replay"
METRICS = {
    "gsm8k300": ("ai2", "strict"),
    "ifeval541": ("strict",),
    "euroifeval541": ("strict",),
    "multinews200": ("score",),
    "eummlu527": ("exact", "first_char"),
}
BATTERIES = {
    "LFM3-1.7B": (
        "results/finetuning_qasper/qasper_lfm3_robustness_20261210.jsonl",
        "results/finetuning_qasper/qasper_lfm3_robustness_summary.json",
    ),
    "Ministral 3 3B": (
        "results/finetuning_qasper_ministral_v2/qasper_ministral3_v2_battery.jsonl",
        "results/finetuning_qasper_ministral_v2/qasper_ministral3_v2_summary.json",
    ),
}
DRAWS = 10_000
BOOTSTRAP_SEED = 42
BATCH_SIZE = 256


def load_battery(path):
    rows = {task: {BASE: {}, REPLAY: {}} for task in METRICS}
    errors = {task: Counter() for task in METRICS}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            task, arm = row["task"], row["model_key"]
            if task not in rows or arm not in rows[task]:
                continue
            item_id = row["item_id"]
            if item_id in rows[task][arm]:
                raise ValueError(f"{path.name}: duplicate {task}/{arm}/{item_id}")
            if row["error"]:
                errors[task][arm] += 1
            rows[task][arm][item_id] = {
                key: row[key] for key in ("score", "prompt_loose", "response")
            }
    return rows, errors


def matched_ids(path, task, rows, expected_n):
    base_ids, replay_ids = rows[BASE].keys(), rows[REPLAY].keys()
    if base_ids != replay_ids or len(base_ids) != expected_n:
        raise ValueError(
            f"{path}: {task} expected {expected_n} matched IDs; "
            f"found {len(base_ids & replay_ids)} matched, "
            f"{len(base_ids - replay_ids)} base-only, {len(replay_ids - base_ids)} replay-only"
        )
    return sorted(base_ids)


def paired_stats(base_scores, replay_scores, ids):
    scores = np.array([[arm[item] for item in ids] for arm in (base_scores, replay_scores)], dtype=float)
    if not np.all((0 <= scores) & (scores <= 1)):
        raise ValueError("Item scores must be finite and in [0, 1]")
    base, replay = scores
    differences = (replay - base) * 100
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(DRAWS)
    for start in range(0, DRAWS, BATCH_SIZE):
        stop = min(start + BATCH_SIZE, DRAWS)
        sampled = generator.integers(len(ids), size=(stop - start, len(ids)))
        draws[start:stop] = differences[sampled].mean(axis=1)
    return {
        "base": float(base.mean() * 100),
        "replay": float(replay.mean() * 100),
        "delta": float(differences.mean()),
        "ci95": [float(endpoint) for endpoint in np.quantile(draws, (0.025, 0.975))],
    }


def check_archived(metric, stats, n, reference):
    values = {"n": (n, reference["n"])}
    for computed, archived in (("base", "b"), ("replay", "a"), ("delta", "difference")):
        values[computed] = (stats[computed], reference[archived])
    if "ci95" in reference:
        values["ci95_lower"], values["ci95_upper"] = zip(stats["ci95"], reference["ci95"])
    for field, (observed, expected) in values.items():
        if not math.isclose(observed, expected, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"{metric}: recomputed {field} {observed} != archived {expected}")


def main():
    analysis = runpy.run_path(str(ROOT / SCORER))
    scorer = analysis["Scorer"]()
    report = {
        "contrast": "ft_replay minus own_base",
        "units": "Percentage points, except MultiNews in ROUGE-L points (0-100).",
        "scorer": SCORER,
        "bootstrap": {
            "method": "Paired item bootstrap, percentile interval, linear quantiles",
            "resamples": DRAWS,
            "rng": "NumPy default_rng (PCG64)",
            "rng_seed": BOOTSTRAP_SEED,
            "nominal_coverage": 0.95,
            "scope": "Marginal per contrast, without multiplicity adjustment. Conditional on the fixed base and replay checkpoints and recorded generations. Both models have one replay training seed (42), so coverage over training seeds is not estimated.",
        },
        "denominators": {task: analysis["FULL"][task] for task in METRICS},
        "verification": "Identical unique item IDs across both arms and both models within each task. Denominators, scores, deltas and existing MultiNews intervals checked against archived analyses. Generation errors retained and scored under the archived protocol.",
        "models": {},
    }
    benchmark_ids = {}
    for model, (battery_path, summary_path) in BATTERIES.items():
        rows, errors = load_battery(ROOT / battery_path)
        summary = json.loads((ROOT / summary_path).read_text(encoding="utf-8"))
        reference = summary.get("battery", summary)["vs_base"]
        results = {}
        for task, metrics in METRICS.items():
            n = report["denominators"][task]
            ids = matched_ids(battery_path, task, rows[task], n)
            if ids != benchmark_ids.setdefault(task, ids):
                raise ValueError(f"{battery_path}: {task} IDs differ between model families")
            base = scorer.metrics(task, rows[task][BASE])
            replay = scorer.metrics(task, rows[task][REPLAY])
            for metric in metrics:
                key = f"{task}:{metric}"
                if sorted(base[metric]) != ids or sorted(replay[metric]) != ids:
                    raise ValueError(f"{battery_path}: scored IDs differ from archived IDs for {key}")
                stats = paired_stats(base[metric], replay[metric], ids)
                check_archived(f"{model} {key}", stats, n, reference[f"{REPLAY}|{key}"])
                results[key] = {
                    "base": round(stats["base"], 6),
                    "replay": round(stats["replay"], 6),
                    "delta": round(stats["delta"], 6),
                    "ci95": [round(endpoint, 6) for endpoint in stats["ci95"]],
                }
        report["models"][model] = {
            "battery": battery_path,
            "archived_summary": summary_path,
            "generation_errors": {task: dict(counts) for task, counts in errors.items() if counts},
            "results": results,
        }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(OUTPUT.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
