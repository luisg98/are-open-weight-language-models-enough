"""Holm adjustment of the secondary tests of the Ministral 3 3B repetition.

protocol.json names one primary test, the Qasper-only build against the base on LongBench Qasper, and leaves
the secondary contrasts unadjusted. This post hoc check asks which secondary decisions survive a Holm
adjustment, within each contrast and across all 20 tests of the family:

  * ft - own_base on the six other tasks (Qasper test split, GSM8K, IFEval, MultiNews, European IFEval PT and
    EU-MMLU);
  * ft_replay - own_base and ft_replay - ft on those six and on LongBench Qasper.

Each task enters once, with the primary scorer of 06_analyze.py: the AI2 verifier for GSM8K, strict IFEval and
European IFEval PT, exact EU-MMLU. The p values come from qasper_ministral3_summary.json, except MultiNews,
for which 06_analyze.py gives only a bootstrap interval. Its p value is a two-sided sign-flip permutation
test over items with the draws and seed of the Qasper tests (10,000, seed 42), computed here from the
per-item ROUGE-L scores of the battery; the difference must match the summary.

    python experiments/finetuning_qasper_ministral/secondary_holm.py

Needs Python with NumPy only. Writes results/finetuning_qasper_ministral/qasper_ministral3_secondary_holm.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "results/finetuning_qasper_ministral"
SUMMARY = REPORTS / "qasper_ministral3_summary.json"
BATTERY = REPORTS / "qasper_ministral3_battery_20261213.jsonl"
OUT = REPORTS / "qasper_ministral3_secondary_holm.json"
DRAWS, SEED, ALPHA = 10_000, 42, 0.05
PRIMARY = ("vs_base", "ft|qasper200:score")
TASKS = ["qasper200:score", "qasper_test:score", "gsm8k300:ai2", "ifeval541:strict", "multinews200:score",
         "euroifeval541:strict", "eummlu527:exact"]
CONTRASTS = {"ft - own_base": ("vs_base", "ft|{}", "ft", "own_base"),
             "ft_replay - own_base": ("vs_base", "ft_replay|{}", "ft_replay", "own_base"),
             "ft_replay - ft": ("replay_vs_ft", "{}", "ft_replay", "ft")}


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def multinews_scores() -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {}
    with BATTERY.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["task"] == "multinews200":
                scores.setdefault(r["model_key"], {})[r["item_id"]] = float(r["score"])
    if sorted(scores) != ["ft", "ft_replay", "own_base"] or any(len(v) != 200 for v in scores.values()):
        raise SystemExit("The battery does not hold three complete MultiNews cells")
    return scores


def sign_flip(a: dict[str, float], b: dict[str, float]) -> tuple[float, float]:
    """Mean paired difference x100 and two-sided sign-flip p, each item its own unit (paper_stats with one item per paper)."""
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids]) * 100
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(DRAWS, len(d)))
    null = np.abs((signs * d).sum(axis=1))
    p = (1 + np.sum(null >= abs(d.sum()) - 1e-9)) / (1 + DRAWS)
    return float(d.mean()), float(p)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    multinews = multinews_scores()
    tests = []
    for contrast, (section, pattern, a, b) in CONTRASTS.items():
        for task in TASKS:
            key = pattern.format(task)
            if (section, key) == PRIMARY:
                continue
            r = summary[section][key]
            if task == "multinews200:score":
                difference, p = sign_flip(multinews[a], multinews[b])
                if abs(difference - r["difference"]) > 1e-9:
                    raise SystemExit(f"{contrast} on MultiNews does not match the summary")
                source = "item-level sign-flip permutation, computed here"
            else:
                difference, p = r["difference"], r["p"]
                source = "qasper_ministral3_summary.json"
            tests.append({"contrast": contrast, "task": task, "difference": difference, "p": p, "p_source": source})
    if len(tests) != 20:
        raise SystemExit(f"Expected 20 secondary tests, found {len(tests)}")

    for t, q in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm_all20"] = q
    for contrast in CONTRASTS:
        idx = [i for i, t in enumerate(tests) if t["contrast"] == contrast]
        for i, q in zip(idx, holm([tests[i]["p"] for i in idx])):
            tests[i]["p_holm_within_contrast"] = q

    name = lambda t: f"{t['contrast']} | {t['task']}"
    primary = summary[PRIMARY[0]][PRIMARY[1]]
    report = {
        "study": "finetuning_qasper_ministral",
        "analysis": "post hoc Holm adjustment of the secondary tests",
        "primary_test_not_in_family": {"contrast": "ft - own_base", "task": "qasper200:score",
                                       "difference": primary["difference"], "ci95": primary["ci95"], "p": primary["p"]},
        "alpha": ALPHA, "multinews_draws": DRAWS, "multinews_seed": SEED, "tests": tests,
        "significant_unadjusted": [name(t) for t in tests if t["p"] < ALPHA],
        "not_significant_after_holm_within_contrast": [name(t) for t in tests if t["p"] < ALPHA <= t["p_holm_within_contrast"]],
        "not_significant_after_holm_all20": [name(t) for t in tests if t["p"] < ALPHA <= t["p_holm_all20"]],
    }
    OUT.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))

    print(f"{'Contrast':22s} {'Task':22s} {'Diff':>8s} {'p':>10s} {'Holm/contrast':>14s} {'Holm/20':>10s}")
    for t in tests:
        print(f"{t['contrast']:22s} {t['task']:22s} {t['difference']:+8.2f} {t['p']:10.3g} "
              f"{t['p_holm_within_contrast']:14.3g} {t['p_holm_all20']:10.3g}")
    print(f"\nSignificant unadjusted: {len(report['significant_unadjusted'])} of 20")
    print("Lost under Holm within each contrast:", report["not_significant_after_holm_within_contrast"] or "none")
    print("Lost under Holm across all 20:", report["not_significant_after_holm_all20"] or "none")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
