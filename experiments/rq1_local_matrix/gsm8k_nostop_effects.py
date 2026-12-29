"""What the laptop ranking, tiers and Pareto front look like with the GSM8K repeats that ran without the stop strings.

    python experiments/rq1_local_matrix/gsm8k_nostop_effects.py

The laptop tables and figures of the dissertation keep the original runs. Here the 300 GSM8K answers of Llama 3.1 8B,
Gemma 4 E4B and LFM3-1.7B are replaced by the repeats of 29 December 2026 (laptop_gsm8k_nostop.py), with their scores
and response times, and the summaries are computed again with the same methods:

- composite score, mean response time and Pareto front, as in analyze_matrix.py;
- share of 2,000 item resamples in which each build stays on the front, as in size_quality_uncertainty.py;
- GSM8K tiers (exact McNemar, Holm over the 45 pairs), as in paired_tests_paper_level.py;
- GSM8K questions solved within 10 and 30 seconds.

Offline and deterministic. Writes effects.json next to the repeats.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import paired_tests_paper_level as paired

a = paired.a
RESULTS = Path(a.REPORTS)
SCORES = RESULTS / "gsm8k_ai2_verifier_20261208.json"
REPEATS = RESULTS / "laptop_gsm8k_nostop_20261229"
OUT = REPEATS / "effects.json"
REPEATED = ("llama31_8b", "gemma4_e4b", "lfm3_1_7b")
REPS, SEED = 2000, 3  # as size_quality_uncertainty.py


def load(with_repeats: bool) -> dict:
    """The laptop answers with their AI2 scores, and with the repeats in the place of the three original runs."""
    cells = a.load_items()
    audit = json.loads(SCORES.read_text(encoding="utf-8"))["laptop"]
    for m in a.MODELS:
        scores = {r["item_id"]: r["ai2_score"] for r in audit[m]["items"]}
        for r in cells[(m, "gsm8k")]:
            r["score"] = scores[r["item"]]
    for m in REPEATED if with_repeats else ():
        with (REPEATS / f"{m}.jsonl").open(encoding="utf-8") as lines:
            repeat = {r["item_id"]: r for r in map(json.loads, lines)}
        assert len(repeat) == 300, m
        for r in cells[(m, "gsm8k")]:
            r["score"] = float(repeat[r["item"]]["ai2_score"])
            r["latency"] = repeat[r["item"]]["latency_seconds"]
    return cells


def composite(S: dict) -> np.ndarray:
    X = np.array([[100 * S[b][i].mean() for b in a.BENCHES] for i in range(len(a.MODELS))])
    return ((X - X.mean(0)) / X.std(0)).mean(1)


def mean_latency(L: dict) -> np.ndarray:
    return np.array([np.nanmean(np.concatenate([L[b][k] for b in a.BENCHES])) for k in range(len(a.MODELS))])


def front(q: np.ndarray, lat: np.ndarray) -> list[bool]:
    return [not any(q[j] > q[i] and lat[j] < lat[i] for j in range(len(q))) for i in range(len(q))]


def effects(cells: dict) -> dict:
    M, B = a.MODELS, a.BENCHES
    S = {b: np.array([a.scores(cells, m, b) for m in M]) for b in B}
    L = {b: np.array([[np.nan if r["latency"] is None else r["latency"] for r in cells[(m, b)]] for m in M]) for b in B}
    q, lat = composite(S), mean_latency(L)
    rng, stays = np.random.default_rng(SEED), np.zeros(len(M))
    for _ in range(REPS):
        draw = {b: rng.integers(0, S[b].shape[1], S[b].shape[1]) for b in B}
        stays += front(composite({b: S[b][:, draw[b]] for b in B}), mean_latency({b: L[b][:, draw[b]] for b in B}))
    order, on_front = np.argsort(-q), front(q, lat)
    gsm = {m: a.scores(cells, m, "gsm8k") for m in M}
    seconds = {m: np.array([np.inf if r["latency"] is None else r["latency"] for r in cells[(m, "gsm8k")]]) for m in M}
    return {
        "composite_order": [{"model": M[i], "z": round(float(q[i]), 3), "mean_latency_s": round(float(lat[i]), 2),
                             "on_front": on_front[i], "front_share": float(stays[i] / REPS)} for i in order],
        "gsm8k_percent": {m: round(100 * float(gsm[m].mean()), 1) for m in M},
        "gsm8k_tiers": paired.pairwise(gsm, "gsm8k")["tiers"],
        "gsm8k_mean_latency_s": {m: round(float(seconds[m][np.isfinite(seconds[m])].mean()), 2) for m in REPEATED},
        "gsm8k_correct_within_s": {str(t): {m: int(((gsm[m] >= .5) & (seconds[m] <= t)).sum()) for m in REPEATED}
                                   for t in (10, 30)},
    }


def main() -> None:
    out = {"about": "Laptop summaries with the archived GSM8K answers and with the repeats without the stop strings",
           "original": effects(load(False)), "with_repeats": effects(load(True))}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    for label in ("original", "with_repeats"):
        e = out[label]
        print(label, "| front:", [r["model"] for r in e["composite_order"] if r["on_front"]])
        print("  order:", [(r["model"], r["z"]) for r in e["composite_order"]])
        print("  tiers:", e["gsm8k_tiers"])
        print("  within 30 s:", e["gsm8k_correct_within_s"]["30"], "| mean s:", e["gsm8k_mean_latency_s"])


if __name__ == "__main__":
    main()
