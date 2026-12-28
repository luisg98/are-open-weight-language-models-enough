"""Paired tests on Qasper with papers as units.

The 200 LongBench Qasper questions come from 148 papers, so the paired bootstrap resamples papers with
all their questions (question-weighted mean difference) for the ten laptop configurations and AMALIA.
Holm covers the 45 pairs of the ten configurations, or the 55 pairs with AMALIA, as in
analyze_amalia_extension.py. The item-level bootstrap of the matrix is kept next to it for comparison.

Offline and deterministic:

    python experiments/rq1_local_matrix/paired_tests_paper_level.py
"""
from __future__ import annotations

import importlib.util
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1_matrix", HERE / "analyze_matrix.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

ROOT = a.ROOT
AMALIA_ARCHIVE = a.REPORTS / "rq1_amalia_raw_predictions_20261126.tar.gz"
PAPERS = ROOT / "results" / "finetuning_qasper" / "qasper_audit_inputs.json"
OUT = a.REPORTS / "paired_tests_paper_level.json"
QASPER = "longbench_qasper"
REPS, SEED = 20000, 11  # as analyze_matrix.paired_boot


def paper_groups(item_ids: list[str]) -> list[np.ndarray]:
    """Indices of the questions of each paper, in the order of item_ids."""
    docs = json.loads(PAPERS.read_text(encoding="utf-8"))["items"]
    assert set(item_ids) == set(docs), "Qasper item sets differ"
    by_doc = defaultdict(list)
    for i, item in enumerate(item_ids):
        by_doc[docs[item]["document"]].append(i)
    groups = [np.array(v) for v in by_doc.values()]
    assert len(item_ids) == 200 and len(groups) == 148
    return groups


def paper_boot(x: np.ndarray, y: np.ndarray, groups: list[np.ndarray]):
    """Paired bootstrap over papers; returns (difference, low, high, two-sided p) like paired_boot."""
    sums = np.array([float((x[g] - y[g]).sum()) for g in groups])
    sizes = np.array([len(g) for g in groups])
    draws = np.random.default_rng(SEED).integers(0, len(groups), size=(REPS, len(groups)))
    diffs = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    p = 2 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return (float(x.mean() - y.mean()), float(np.quantile(diffs, 0.025)),
            float(np.quantile(diffs, 0.975)), min(1.0, max(p, 1.0 / REPS)))


def pairwise(vectors: dict[str, np.ndarray], bench: str, groups=None) -> dict:
    order = sorted(vectors, key=lambda m: -vectors[m].mean())
    rows, raw = [], []
    for hi, lo in itertools.combinations(order, 2):
        if bench in a.BINARY:
            n01, n10, p = a.mcnemar(vectors[hi], vectors[lo])
            row = {"better": hi, "worse": lo, "test": "mcnemar_exact",
                   "discordant_better": n10, "discordant_worse": n01}
        elif groups is not None:
            d, l, h, p = paper_boot(vectors[hi], vectors[lo], groups)
            row = {"better": hi, "worse": lo, "test": "paper_bootstrap", "ci95": [100 * l, 100 * h]}
        else:
            d, l, h, p = a.paired_boot(vectors[hi], vectors[lo])
            row = {"better": hi, "worse": lo, "test": "paired_bootstrap", "ci95": [100 * l, 100 * h]}
        row["delta"] = 100 * float(vectors[hi].mean() - vectors[lo].mean())
        rows.append(row)
        raw.append(p)
    for row, p, q in zip(rows, raw, a.holm(raw)):
        row["p_raw"], row["p_holm"], row["significant"] = p, q, q < 0.05
    lookup = {(r["better"], r["worse"]): r["p_holm"] for r in rows}
    tiers = [[order[0]]]
    for m in order[1:]:
        if lookup[(tiers[-1][0], m)] < 0.05:
            tiers.append([m])
        else:
            tiers[-1].append(m)
    means = {m: 100 * float(vectors[m].mean()) for m in order}
    return {"means": means, "tiers": tiers, "comparisons": rows}


def show(title: str, result: dict) -> None:
    print(f"\n{title}")
    print("  means:", ", ".join(f"{m} {v:.2f}" for m, v in result["means"].items()))
    print("  tiers:", " | ".join(", ".join(t) for t in result["tiers"]))
    for r in result["comparisons"]:
        print(f"  {r['better']} - {r['worse']}: {r['delta']:+.2f}, p {r['p_raw']:.4g}, Holm {r['p_holm']:.4g}")


def main() -> None:
    report = {"method": __doc__.strip().splitlines()[0], "reps": REPS, "seed": SEED}

    cells = a.load_items(a.ARCHIVE)
    cells.update(a.load_items(AMALIA_ARCHIVE))
    laptop10 = list(a.MODELS)
    items = [d["item"] for d in cells[(laptop10[0], QASPER)]]
    groups = paper_groups(items)
    vectors = {m: a.scores(cells, m, QASPER) for m in laptop10}
    for m in laptop10:
        assert [d["item"] for d in cells[(m, QASPER)]] == items
    report["laptop_qasper_papers"] = pairwise(vectors, QASPER, groups)
    report["laptop_qasper_items"] = pairwise(vectors, QASPER)
    show("Laptop, Qasper, papers resampled (10 configurations)", report["laptop_qasper_papers"])
    show("Laptop, Qasper, questions resampled (original method)", report["laptop_qasper_items"])

    vectors["amalia9b"] = a.scores(cells, "amalia9b", QASPER)
    eleven = pairwise(vectors, QASPER, groups)
    report["amalia_qasper_papers"] = [r for r in eleven["comparisons"] if "amalia9b" in (r["better"], r["worse"])]
    print("\nAMALIA on Qasper, papers resampled, Holm over 55 pairs")
    for r in report["amalia_qasper_papers"]:
        print(f"  {r['better']} - {r['worse']}: {r['delta']:+.2f}, p {r['p_raw']:.4g}, Holm {r['p_holm']:.4g}")

    OUT.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"\nwritten {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
