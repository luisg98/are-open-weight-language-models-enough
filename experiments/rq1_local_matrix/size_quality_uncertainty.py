"""Uncertainty of the laptop-matrix summaries that rest on ten configurations or on post-hoc budgets.

Reads the archived laptop journals with the pinned AI2 GSM8K verifier scores (as
gsm8k_ai2_effects.py does) and writes results/rq1_local_matrix/size_quality_uncertainty_20261209.json:

- R^2 of the composite quality index on log10 total / active parameters, with a Fisher-z 95%
  interval for the correlation, a permutation p value (100,000 permutations), a bootstrap over
  configurations and leave-one-configuration-out ranges;
- how often each configuration stays on the quality--latency Pareto front when items are
  resampled within each benchmark (2,000 replicates);
- the minimum detectable paired difference at 80% power for one unadjusted test and for the
  first Holm step over the 45 pairs;
- exact McNemar tests for the IFEval time-budget contrasts reported in Results.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("matrix", HERE / "analyze_matrix.py")
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

SCORES = ROOT / "results/rq1_local_matrix/gsm8k_ai2_verifier_20261208.json"
OUT = ROOT / "results/rq1_local_matrix/size_quality_uncertainty_20261209.json"
Z_BETA = 0.8416212336


def composite(S: dict) -> np.ndarray:
    X = np.array([[100 * S[b][i].mean() for b in a.BENCHES] for i in range(len(a.MODELS))])
    Z = (X - X.mean(0)) / X.std(0)
    return Z.mean(1)


def main() -> None:
    audit = json.loads(SCORES.read_text(encoding="utf-8"))
    cells = a.load_items()
    for m in a.MODELS:
        lookup = {r["item_id"]: r["ai2_score"] for r in audit["laptop"][m]["items"]}
        for r in cells[(m, "gsm8k")]:
            r["score"] = lookup[r["item"]]
    M, B = a.MODELS, a.BENCHES
    S = {b: np.array([a.scores(cells, m, b) for m in M]) for b in B}
    L = {b: np.array([[r["latency"] if r["latency"] is not None else np.nan for r in cells[(m, b)]]
                      for m in M]) for b in B}
    q = composite(S)
    out: dict = {"source": SCORES.name, "scaling": {}}

    for name, idx in (("total", 0), ("active", 1)):
        x = np.log10([a.PARAMS[m][idx] for m in M])
        r = float(np.corrcoef(x, q)[0, 1])
        rng = np.random.default_rng(9)
        p_perm = float(np.mean([abs(np.corrcoef(x, rng.permutation(q))[0, 1]) >= abs(r) - 1e-12
                                for _ in range(100_000)]))
        se = 1 / math.sqrt(len(M) - 3)
        lo, hi = math.tanh(math.atanh(r) - 1.96 * se), math.tanh(math.atanh(r) + 1.96 * se)
        rng = np.random.default_rng(1)
        boot = []
        while len(boot) < 20_000:
            i = rng.integers(0, len(M), len(M))
            if np.ptp(x[i]) > 0 and np.ptp(q[i]) > 0:
                boot.append(np.corrcoef(x[i], q[i])[0, 1] ** 2)
        loo = [float(np.corrcoef(np.delete(x, i), np.delete(q, i))[0, 1] ** 2) for i in range(len(M))]
        out["scaling"][name] = {
            "r": r, "r2": r * r, "p_permutation": p_perm, "r_ci95_fisher": [lo, hi],
            "r2_ci95_fisher": [max(lo, 0.0) ** 2 if lo > 0 else 0.0, hi ** 2],
            "r2_ci95_bootstrap_configurations": np.quantile(boot, [0.025, 0.975]).tolist(),
            "r2_leave_one_out": [min(loo), max(loo)]}
    # Holm adjustment across the two size regressions
    running = 0.0
    for rank, name in enumerate(sorted(out["scaling"], key=lambda k: out["scaling"][k]["p_permutation"])):
        running = max(running, min(1.0, (2 - rank) * out["scaling"][name]["p_permutation"]))
        out["scaling"][name]["p_holm_two_regressions"] = running

    rng = np.random.default_rng(3)
    on_front = np.zeros(len(M))
    reps = 2_000
    for _ in range(reps):
        Sb, Lb = {}, {}
        for b in B:
            i = rng.integers(0, S[b].shape[1], S[b].shape[1])
            Sb[b], Lb[b] = S[b][:, i], L[b][:, i]
        qq = composite(Sb)
        ll = np.array([np.nanmean(np.concatenate([Lb[b][k] for b in B])) for k in range(len(M))])
        for k in range(len(M)):
            if not any(qq[j] > qq[k] and ll[j] < ll[k] for j in range(len(M))):
                on_front[k] += 1
    out["pareto_front_share"] = {M[k]: on_front[k] / reps for k in range(len(M))}
    out["pareto_replicates"] = reps

    z = {"unadjusted": NormalDist().inv_cdf(1 - 0.05 / 2), "holm_first_step_45_pairs": NormalDist().inv_cdf(1 - 0.05 / 90)}
    mdd = {}
    pairs = [(i, j) for i in range(len(M)) for j in range(i + 1, len(M))]
    for b in B:
        V, n = S[b], S[b].shape[1]
        mdd[b] = {}
        if b in a.BINARY:
            disc = float(np.median([((V[i] >= .5) != (V[j] >= .5)).mean() for i, j in pairs]))
            for label, za in z.items():
                lo, hi = 1e-6, disc
                for _ in range(200):
                    mid = (lo + hi) / 2
                    need = (za * math.sqrt(disc) + Z_BETA * math.sqrt(max(disc - mid * mid, 1e-12))) ** 2 / mid ** 2
                    lo, hi = (mid, hi) if need > n else (lo, mid)
                mdd[b][label] = 100 * (lo + hi) / 2
        else:
            sd = float(np.median([(V[i] - V[j]).std(ddof=1) for i, j in pairs]))
            for label, za in z.items():
                mdd[b][label] = 100 * (za + Z_BETA) * sd / math.sqrt(n)
    out["minimum_detectable_difference_80pct"] = mdd

    def within(m: str, b: str, t: float) -> np.ndarray:
        k = M.index(m)
        return ((S[b][k] >= .5) & (np.nan_to_num(L[b][k], nan=np.inf) <= t)).astype(float)

    out["time_budget_tests"] = {}
    for m1, m2, t in (("lfm2_8b_a1b", "gemma4_26b_a4b", 10), ("gemma4_26b_a4b", "lfm2_8b_a1b", 30)):
        x1, x2 = within(m1, "ifeval", t), within(m2, "ifeval", t)
        n01, n10, p = a.mcnemar(x1, x2)
        out["time_budget_tests"][f"ifeval_{t}s_{m1}_vs_{m2}"] = {
            "first_pct": 100 * x1.mean(), "second_pct": 100 * x2.mean(),
            "first_only": n10, "second_only": n01, "p_exact_mcnemar": p}

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
