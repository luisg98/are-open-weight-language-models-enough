"""Minimum detectable Qasper difference with papers, not questions, as the sampling unit.

Size_quality_uncertainty.py computes the detectable
paired difference on Qasper from the item-level standard deviation of the paired differences, but
the Qasper tests resample the 148 papers with all their questions (paired_tests_paper_level.py).
This script repeats the calculation with a cluster (paper-level) standard error of the
question-weighted mean difference, using the median over the 45 configuration pairs as before,
for one unadjusted test and for the first Holm step over the 45 pairs (80% power, two-sided 5%).
Offline and deterministic; writes results/rq1_local_matrix/qasper_paper_mde_20261210.json:

    python experiments/rq1_local_matrix/qasper_paper_mde.py
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("paper_level", HERE / "paired_tests_paper_level.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
a = p.a

OUT = a.ROOT / "results/rq1_local_matrix/qasper_paper_mde_20261210.json"
Z_BETA = NormalDist().inv_cdf(0.80)
Z = {"unadjusted": NormalDist().inv_cdf(1 - 0.05 / 2),
     "holm_first_step_45_pairs": NormalDist().inv_cdf(1 - 0.05 / 90)}


def cluster_se(d: np.ndarray, groups: list[np.ndarray]) -> float:
    """Standard error of the question-weighted mean of d, with papers as clusters."""
    n, mean = len(d), float(d.mean())
    resid = np.array([float((d[g] - mean).sum()) for g in groups])
    k = len(groups)
    return math.sqrt(k / (k - 1) * float((resid ** 2).sum())) / n


def main() -> None:
    cells = a.load_items(a.ARCHIVE)
    models = list(a.MODELS)
    items = [d["item"] for d in cells[(models[0], p.QASPER)]]
    groups = p.paper_groups(items)
    vectors = {m: np.asarray(a.scores(cells, m, p.QASPER), dtype=float) for m in models}
    pairs = [(i, j) for i in range(len(models)) for j in range(i + 1, len(models))]
    item_se, paper_se = [], []
    for i, j in pairs:
        d = vectors[models[i]] - vectors[models[j]]
        item_se.append(float(d.std(ddof=1)) / math.sqrt(len(d)))
        paper_se.append(cluster_se(d, groups))
    se_item, se_paper = float(np.median(item_se)), float(np.median(paper_se))
    report = {"questions": len(items), "papers": len(groups), "pairs": len(pairs),
              "median_se_items": 100 * se_item, "median_se_papers": 100 * se_paper,
              "design_effect_median": (se_paper / se_item) ** 2,
              "mde_80pct_items": {k: 100 * (z + Z_BETA) * se_item for k, z in Z.items()},
              "mde_80pct_papers": {k: 100 * (z + Z_BETA) * se_paper for k, z in Z.items()}}
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
