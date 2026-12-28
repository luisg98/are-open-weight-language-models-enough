"""Item-level statistical analysis of the closed 10-model RQ1 benchmark matrix.

Reads only archived artifacts (no model calls): the 50 prediction journals inside
``rq1_10model_raw_predictions_20261125.tar.gz``, the parent-v2 progress file, the
GSM8K offline rescore, and the vendored IFEval instruction-id map. Reproduces every
published cell from the raw items and then quantifies what the matrix can and cannot
support: interval estimates, paired tests with multiplicity control, significance
tiers, rank stability, output censoring, extraction validity, metric confounds,
scaffold overhead, achievable resolution, and local execution cost.

Writes results/rq1_local_matrix/matrix_analysis_10models.json.

Usage: python experiments/rq1_local_matrix/analyze_matrix.py [--out PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORTS = ROOT / "results" / "rq1_local_matrix"
ARCHIVE = REPORTS / "rq1_10model_raw_predictions_20261125.tar.gz"
PROGRESS = REPORTS / "matrix_parent_v2_progress.json"
PROTOCOL = REPORTS / "matrix_parent_v2_protocol.json"
RESCORE = REPORTS / "gsm8k_rescore_explicit_answer.json"
IFEVAL_IDS = ROOT / "data" / "european_ifeval_pt" / "data" / "pt.jsonl"
DEFAULT_OUT = REPORTS / "matrix_analysis_10models.json"

BENCHES = ["humaneval_plus", "gsm8k", "longbench_qasper", "longbench_multinews", "ifeval"]
BINARY = {"humaneval_plus", "gsm8k", "ifeval"}
MODELS = ["lfm2_8b_a1b", "lfm3_1_7b", "qwen35_4b_inst", "phi4_mini", "gemma4_e4b",
          "ministral3_3b", "gemma4_26b_a4b", "qwen35_9b_inst", "llama31_8b", "gptoss_20b"]
# total / active parameters in billions, as each developer states them; Gemma 4 from its
# technical report (arXiv:2607.02770): E4B 8B total / 4.5B effective, 26B-A4B 26B / 3.8B activated
PARAMS = {"lfm2_8b_a1b": (8.3, 1.5), "lfm3_1_7b": (1.7, 1.7), "qwen35_4b_inst": (4.0, 4.0),
          "phi4_mini": (3.8, 3.8), "gemma4_e4b": (8.0, 4.5), "ministral3_3b": (3.0, 3.0),
          "gemma4_26b_a4b": (26.0, 3.8), "qwen35_9b_inst": (9.0, 9.0), "llama31_8b": (8.0, 8.0),
          "gptoss_20b": (20.9, 3.6)}
Z_ALPHA, Z_BETA = 1.959963985, 0.8416212336
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


# ---------------------------------------------------------------- loading

def load_items(archive: Path = ARCHIVE) -> dict:
    """Stream the archived journals into per-cell item records sorted by item id."""
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or not name.endswith(".jsonl") or "__" not in name:
                continue
            model, bench = name[:-6].split("__")
            handle = tar.extractfile(member)
            for line in handle.read().decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                term = r.get("terminal") or {}
                mem = (r.get("telemetry") or {}).get("process_memory") or {}
                strict = r.get("instruction_strict")
                loose = r.get("instruction_loose")
                cells[(model, bench)].append(dict(
                    item=r.get("item_id"),
                    score=float(r["score"]) if r.get("score") is not None else 0.0,
                    scored=r.get("score") is not None,
                    status=r.get("generation_status"),
                    done=term.get("done_reason"),
                    latency=r.get("latency_seconds"),
                    ttft=r.get("ttft_seconds"),
                    out_tokens=term.get("eval_count"),
                    out_ns=term.get("eval_duration"),
                    in_tokens=r.get("input_tokens"),
                    clipped=r.get("context_removed_chars") or 0,
                    flexible=r.get("flexible_extract"),
                    prompt_loose=r.get("prompt_loose"),
                    instr_n=len(strict) if isinstance(strict, list) else None,
                    instr_strict=sum(1 for x in strict if x) if isinstance(strict, list) else None,
                    instr_loose=sum(1 for x in loose if x) if isinstance(loose, list) else None,
                    peak_rss=mem.get("sampled_max_rss_sum_bytes"),
                    base_rss=mem.get("baseline_rss_sum_bytes"),
                    prompt_sha=r.get("rendered_prompt_sha256"),
                    max_out=r.get("max_output_tokens"),
                    response=r.get("raw_response") or "",
                ))
    for key in cells:
        cells[key].sort(key=lambda d: d["item"])
    return cells


def scores(cells, model, bench) -> np.ndarray:
    """Primary metric per item; an operational failure stays in the denominator as 0."""
    return np.array([d["score"] for d in cells[(model, bench)]], float)


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = Z_ALPHA) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((centre - half) / denom, (centre + half) / denom)


def boot_ci(x: np.ndarray, reps: int = 20000, seed: int = 7, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(reps, len(x)))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_boot(a: np.ndarray, b: np.ndarray, reps: int = 20000, seed: int = 11, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    p = 2 * min(float((diffs <= 0).mean()), float((diffs >= 0).mean()))
    return (float(a.mean() - b.mean()), float(np.quantile(diffs, alpha / 2)),
            float(np.quantile(diffs, 1 - alpha / 2)), min(1.0, max(p, 1.0 / reps)))


def mcnemar(a: np.ndarray, b: np.ndarray):
    """Exact two-sided McNemar on paired pass/fail vectors."""
    ai, bi = (a >= 0.5).astype(int), (b >= 0.5).astype(int)
    n10 = int(((ai == 1) & (bi == 0)).sum())
    n01 = int(((ai == 0) & (bi == 1)).sum())
    n = n10 + n01
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, 2 * tail)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def spearman(x, y) -> float:
    rx = np.argsort(np.argsort(np.asarray(x, float))).astype(float)
    ry = np.argsort(np.argsort(np.asarray(y, float))).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def kendall(x, y) -> float:
    n, c, d = len(x), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            s = (x[i] - x[j]) * (y[i] - y[j])
            c += s > 0
            d += s < 0
    return (c - d) / (c + d) if c + d else float("nan")


def required_n_binary(a, b) -> float:
    """Items needed for 80% power on a paired pass/fail difference (McNemar, normal approximation)."""
    ai, bi = (a >= 0.5).astype(int), (b >= 0.5).astype(int)
    p10 = float(((ai == 1) & (bi == 0)).mean())
    p01 = float(((ai == 0) & (bi == 1)).mean())
    delta, disc = p10 - p01, p10 + p01
    if delta == 0:
        return float("inf")
    return (Z_ALPHA * math.sqrt(disc) + Z_BETA * math.sqrt(max(disc - delta ** 2, 0.0))) ** 2 / delta ** 2


def required_n_continuous(a, b) -> float:
    d = a - b
    if d.mean() == 0:
        return float("inf")
    return ((Z_ALPHA + Z_BETA) ** 2) * float(d.std(ddof=1)) ** 2 / float(d.mean()) ** 2


def detectable_binary(disc: float, n: int) -> float:
    lo, hi = 1e-6, max(disc, 1e-6)
    for _ in range(200):
        mid = (lo + hi) / 2
        need = (Z_ALPHA * math.sqrt(disc) + Z_BETA * math.sqrt(max(disc - mid * mid, 1e-12))) ** 2 / mid ** 2
        if need > n:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- GSM8K extraction

def normalise_number(text: str):
    s = text.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    try:
        f = float(s)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def robust_final_answer(text: str):
    """Re-implementation of the published offline rescore: answer cue, boxed, then tail number."""
    cues = list(re.finditer(r"(?:final answer|answer)\s*(?:is)?\s*[:\-]?\s*\**\s*", text, re.I))
    if cues:
        m = NUM.search(text[cues[-1].end(): cues[-1].end() + 80])
        if m:
            return normalise_number(m.group()), "answer_cue"
    boxed = list(re.finditer(r"\\boxed\{([^}]*)\}", text))
    if boxed:
        m = NUM.search(boxed[-1].group(1))
        if m:
            return normalise_number(m.group()), "boxed"
    tail = list(NUM.finditer(text[-240:]))
    if tail:
        return normalise_number(tail[-1].group()), "last_number_fallback"
    return None, "none"


# ---------------------------------------------------------------- analysis blocks

def integrity(cells, published) -> dict:
    out = {"records": sum(len(v) for v in cells.values()), "cells": len(cells),
           "item_sets_identical": {}, "prompt_hashes_per_item": {},
           "max_abs_score_diff": 0.0, "max_abs_latency_diff": 0.0,
           "generation_status": dict(Counter(d["status"] for v in cells.values() for d in v)),
           "done_reason": dict(Counter(d["done"] or "" for v in cells.values() for d in v)),
           "max_output_tokens": sorted({d["max_out"] for v in cells.values() for d in v})}
    for b in BENCHES:
        sets = {tuple(d["item"] for d in cells[(m, b)]) for m in MODELS}
        out["item_sets_identical"][b] = len(sets) == 1
        per_item = defaultdict(set)
        for m in MODELS:
            for d in cells[(m, b)]:
                per_item[d["item"]].add(d["prompt_sha"])
        out["prompt_hashes_per_item"][b] = sorted({len(v) for v in per_item.values()})
    for m in MODELS:
        for b in BENCHES:
            pub = published[f"{m}/{b}"]
            mine = 100 * float(scores(cells, m, b).mean())
            lat = [d["latency"] for d in cells[(m, b)] if d["latency"] is not None]
            out["max_abs_score_diff"] = max(out["max_abs_score_diff"], abs(mine - pub["score_percent"]))
            out["max_abs_latency_diff"] = max(out["max_abs_latency_diff"],
                                              abs(float(np.mean(lat)) - pub["mean_latency_seconds"]))
    return out


def intervals(cells) -> dict:
    """Per-cell score with interval, plus the diagnostics the report prints beside it."""
    out = {}
    for b in BENCHES:
        for m in MODELS:
            recs = cells[(m, b)]
            x = scores(cells, m, b)
            if b in BINARY:
                lo, hi = wilson(int(round(x.sum())), len(x))
            else:
                lo, hi = boot_ci(x)
            lat = [d["latency"] for d in recs if d["latency"] is not None]
            out[f"{m}/{b}"] = {
                "n": len(x), "score": 100 * float(x.mean()),
                "ci95": [100 * lo, 100 * hi], "half_width": 100 * (hi - lo) / 2,
                "mean_latency_s": float(np.mean(lat)),
                "mean_output_tokens": float(np.mean([d["out_tokens"] or 0 for d in recs])),
                "capped": int(sum(1 for d in recs if d["done"] == "length")),
                "backend_errors": int(sum(1 for d in recs if d["status"] != "ok"))}
    return out


def pairwise_and_tiers(cells):
    pairs_out, tiers_out, counts = {}, {}, {m: [] for m in MODELS}
    for b in BENCHES:
        V = {m: scores(cells, m, b) for m in MODELS}
        order = sorted(MODELS, key=lambda m: -V[m].mean())
        pairs = list(itertools.combinations(order, 2))
        raw, rows = [], []
        for a, c in pairs:
            if b in BINARY:
                n01, n10, p = mcnemar(V[a], V[c])
                rows.append({"better": a, "worse": c, "delta": 100 * float(V[a].mean() - V[c].mean()),
                             "discordant_better": n10, "discordant_worse": n01, "test": "mcnemar_exact"})
            else:
                d, lo, hi, p = paired_boot(V[a], V[c])
                rows.append({"better": a, "worse": c, "delta": 100 * d,
                             "ci95": [100 * lo, 100 * hi], "test": "paired_bootstrap"})
            raw.append(p)
        adj = holm(raw)
        for row, p, a in zip(rows, raw, adj):
            row["p_raw"], row["p_holm"], row["significant"] = p, a, a < 0.05
            row["required_n_80pct"] = (required_n_binary(V[row["better"]], V[row["worse"]]) if b in BINARY
                                       else required_n_continuous(V[row["better"]], V[row["worse"]]))
        pairs_out[b] = {"n_pairs": len(pairs), "n_significant": sum(r["significant"] for r in rows),
                        "comparisons": rows}
        lookup = {(r["better"], r["worse"]): r["p_holm"] for r in rows}
        tiers = [[order[0]]]
        for m in order[1:]:
            if lookup[(tiers[-1][0], m)] < 0.05:
                tiers.append([m])
            else:
                tiers[-1].append(m)
        tiers_out[b] = tiers
        for m in tiers[0]:
            counts[m].append(b)
        n = len(V[order[0]])
        if b in BINARY:
            disc = [float(((V[a] >= 0.5) != (V[c] >= 0.5)).mean()) for a, c in pairs]
            pairs_out[b]["resolution"] = {"median_discordance": float(np.median(disc)),
                                          "detectable_pp": 100 * detectable_binary(float(np.median(disc)), n)}
        else:
            sds = [float((V[a] - V[c]).std(ddof=1)) for a, c in pairs]
            med = float(np.median(sds))
            pairs_out[b]["resolution"] = {
                "median_paired_sd": med,
                "detectable_points": 100 * math.sqrt(((Z_ALPHA + Z_BETA) ** 2) * med ** 2 / n)}
    return pairs_out, tiers_out, {"top_tier_benchmarks": counts}


def rank_stability(cells, reps: int = 10000, seed: int = 23) -> dict:
    out = {}
    for b in BENCHES:
        V = np.array([scores(cells, m, b) for m in MODELS])
        n = V.shape[1]
        rng = np.random.default_rng(seed)
        top1 = np.zeros(len(MODELS))
        ranks = np.zeros((reps, len(MODELS)))
        for i in range(reps):
            mu = V[:, rng.integers(0, n, n)].mean(axis=1)
            top1[int(np.argmax(mu))] += 1
            ranks[i] = (-mu).argsort().argsort() + 1
        out[b] = {MODELS[j]: {"p_top1": float(top1[j] / reps),
                              "rank_median": float(np.median(ranks[:, j])),
                              "rank_ci95": [float(np.quantile(ranks[:, j], .025)),
                                            float(np.quantile(ranks[:, j], .975))]}
                  for j in range(len(MODELS))}
    return out


def reliability(cells, splits: int = 200, seed: int = 5) -> dict:
    out = {}
    for b in BENCHES:
        V = np.array([scores(cells, m, b) for m in MODELS])
        n = V.shape[1]
        solve = V.mean(axis=0)
        rng = np.random.default_rng(seed)
        rs = []
        for _ in range(splits):
            p = rng.permutation(n)
            h1, h2 = p[:n // 2], p[n // 2: 2 * (n // 2)]
            a, c = V[:, h1].mean(axis=1), V[:, h2].mean(axis=1)
            if a.std() == 0 or c.std() == 0:
                continue
            r = float(np.corrcoef(a, c)[0, 1])
            rs.append(2 * r / (1 + r))
        out[b] = {"n": n,
                  "all_models_pass": int((solve >= 0.999).sum()),
                  "all_models_fail": int((solve <= 0.001).sum()),
                  "discriminating": int(((solve > 0.001) & (solve < 0.999)).sum()),
                  "split_half_spearman_brown": float(np.mean(rs)) if rs else float("nan")}
    return out


def censoring(cells) -> dict:
    out = {"total_capped": 0, "cells": {}, "rank_changes": {}}
    for b in BENCHES:
        full, uncapped = [], []
        for m in MODELS:
            recs = cells[(m, b)]
            s = np.array([d["score"] for d in recs])
            cap = np.array([d["done"] == "length" for d in recs])
            full.append(100 * float(s.mean()))
            uncapped.append(100 * float(s[~cap].mean()) if (~cap).any() else float("nan"))
            if cap.any():
                out["total_capped"] += int(cap.sum())
                out["cells"][f"{m}/{b}"] = {
                    "capped": int(cap.sum()), "n": len(s),
                    "score_all": 100 * float(s.mean()),
                    "score_capped_only": 100 * float(s[cap].mean()),
                    "score_uncapped_only": 100 * float(s[~cap].mean()),
                    "upper_bound_if_capped_correct": 100 * float((s[~cap].sum() + cap.sum()) / len(s))}
        o1 = [MODELS[i] for i in np.argsort(-np.array(full))]
        o2 = [MODELS[i] for i in np.argsort(-np.array(uncapped))]
        out["rank_changes"][b] = [m for i, m in enumerate(o1) if o2[i] != m]
    return out


def scaffold(cells) -> dict:
    out = {"prompt_token_overhead": {}, "input_clipping": {}, "qasper_common_subset": {}}
    medians = {b: float(np.median([np.mean([d["in_tokens"] for d in cells[(m, b)]
                                            if d["in_tokens"] is not None]) for m in MODELS]))
               for b in BENCHES}
    for m in MODELS:
        out["prompt_token_overhead"][m] = {
            b: float(np.mean([d["in_tokens"] for d in cells[(m, b)] if d["in_tokens"] is not None]) - medians[b])
            for b in BENCHES}
        out["input_clipping"][m] = {b: int(sum(1 for d in cells[(m, b)] if d["clipped"] > 0)) for b in BENCHES}
    clipped_any = set()
    for m in MODELS:
        clipped_any |= {d["item"] for d in cells[(m, "longbench_qasper")] if d["clipped"] > 0}
    keep = {d["item"] for d in cells[(MODELS[0], "longbench_qasper")]} - clipped_any
    sub = out["qasper_common_subset"]
    sub["n_items"] = len(keep)
    for m in MODELS:
        recs = cells[(m, "longbench_qasper")]
        sub[m] = {"full": 100 * float(np.mean([d["score"] for d in recs])),
                  "subset": 100 * float(np.mean([d["score"] for d in recs if d["item"] in keep]))}
    sub["order_full"] = sorted(MODELS, key=lambda m: -sub[m]["full"])
    sub["order_subset"] = sorted(MODELS, key=lambda m: -sub[m]["subset"])
    return out


def gsm8k_extraction(cells) -> dict:
    published = json.loads(RESCORE.read_text(encoding="utf-8"))
    targets = {it["item_id"]: normalise_number(str(it["target"]))
               for d in published["models"].values() for it in d["items"]}
    out = {"models": {}, "published_covers": sorted(published["models"]), "n_targets": len(targets)}
    strict, flexible, robust = [], [], []
    for m in MODELS:
        recs = cells[(m, "gsm8k")]
        methods, hits, fmt_only, cue = Counter(), [], 0, 0
        for d in recs:
            pred, how = robust_final_answer(d["response"])
            methods[how] += 1
            ok = 1.0 if (pred is not None and pred == targets.get(d["item"])) else 0.0
            hits.append(ok)
            if ok and d["score"] == 0:
                fmt_only += 1
            if re.search(r"the answer is", d["response"], re.I):
                cue += 1
        s = 100 * float(np.mean([d["score"] for d in recs]))
        f = 100 * float(np.mean([d["flexible"] or 0.0 for d in recs]))
        r = 100 * float(np.mean(hits))
        strict.append(s)
        flexible.append(f)
        robust.append(r)
        out["models"][m] = {
            "strict": s, "flexible": f, "robust_reimplementation": r,
            "published_robust": published["models"].get(m, {}).get("robust_final_answer_percent"),
            "strict_zero_but_robust_correct": fmt_only,
            "share_emitting_strict_cue": 100 * cue / len(recs),
            "extraction_methods": dict(methods)}
    deltas = [abs(out["models"][m]["robust_reimplementation"] - out["models"][m]["published_robust"])
              for m in MODELS if out["models"][m]["published_robust"] is not None]
    out["replication_max_abs_delta_pp"] = max(deltas)
    out["kendall_tau"] = {"strict_flexible": kendall(strict, flexible),
                          "strict_robust": kendall(strict, robust),
                          "flexible_robust": kendall(flexible, robust)}
    out["order_strict"] = [MODELS[i] for i in np.argsort(-np.array(strict))]
    out["order_robust"] = [MODELS[i] for i in np.argsort(-np.array(robust))]
    return out


def ifeval_detail(cells) -> dict:
    out = {"levels": {}, "families": {}, "instruction_types": {}}
    for m in MODELS:
        recs = cells[(m, "ifeval")]
        total = sum(d["instr_n"] or 0 for d in recs)
        lv = {"prompt_strict": 100 * float(np.mean([d["score"] for d in recs])),
              "prompt_loose": 100 * float(np.mean([d["prompt_loose"] or 0.0 for d in recs])),
              "instruction_strict": 100 * sum(d["instr_strict"] or 0 for d in recs) / total,
              "instruction_loose": 100 * sum(d["instr_loose"] or 0 for d in recs) / total}
        lv["strict_loose_gap"] = lv["prompt_loose"] - lv["prompt_strict"]
        out["levels"][m] = lv
    if not IFEVAL_IDS.exists():
        out["id_map"] = "unavailable"
        return out
    meta = {}
    for line in IFEVAL_IDS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            meta[str(d["key"])] = d["instruction_id_list"]
    ids = {d["item"] for d in cells[(MODELS[0], "ifeval")]}
    out["id_map"] = {"source": IFEVAL_IDS.relative_to(ROOT).as_posix(), "identical_id_set": ids == set(meta)}
    if ids != set(meta):
        return out
    per_model = {m: {d["item"]: d["score"] for d in cells[(m, "ifeval")]} for m in MODELS}
    # Sort the item ids and the group keys: set iteration order varies between
    # processes, and the artifact has to be byte-identical on every re-run.
    fam, typ = defaultdict(set), defaultdict(set)
    for i in sorted(ids):
        for t in meta[i]:
            fam[t.split(":")[0]].add(i)
            typ[t].add(i)
    for name, group in (("families", fam), ("instruction_types", typ)):
        for key in sorted(group):
            items = group[key]
            per = {m: 100 * float(np.mean([per_model[m][i] for i in items])) for m in MODELS}
            out[name][key] = {"n_items": len(items), "mean_across_models": float(np.mean(list(per.values()))),
                              "sd_across_models": float(np.std(list(per.values()))), "per_model": per}
    return out


def structure(cells, gsm) -> dict:
    M = np.array([[100 * scores(cells, m, b).mean() for b in BENCHES] for m in MODELS])
    M2 = M.copy()
    M2[:, 1] = [gsm["models"][m]["robust_reimplementation"] for m in MODELS]
    out = {"variants": {}}
    for name, X in (("strict_gsm8k", M), ("robust_gsm8k", M2)):
        Z = (X - X.mean(0)) / X.std(0)
        w = np.linalg.eigvalsh(np.cov(Z.T))[::-1]
        out["variants"][name] = {
            "pc_variance_share": [float(v / w.sum()) for v in w],
            "spearman": {BENCHES[i]: {BENCHES[j]: spearman(X[:, i], X[:, j]) for j in range(len(BENCHES))}
                         for i in range(len(BENCHES))},
            "mean_abs_spearman": float(np.mean([abs(spearman(X[:, i], X[:, j]))
                                                for i in range(5) for j in range(i + 1, 5)]))}
    Z = (M2 - M2.mean(0)) / M2.std(0)
    out["specialisation"] = {MODELS[i]: {"z_spread": float(Z[i].max() - Z[i].min()),
                                         "best": BENCHES[int(np.argmax(Z[i]))],
                                         "worst": BENCHES[int(np.argmin(Z[i]))]}
                             for i in range(len(MODELS))}
    out["quality_index"] = {MODELS[i]: float(Z[i].mean()) for i in range(len(MODELS))}
    out["length_confound"] = {}
    for b in ("longbench_multinews", "longbench_qasper"):
        lens, sc, within = [], [], []
        for m in MODELS:
            recs = cells[(m, b)]
            tok = np.array([d["out_tokens"] or 0 for d in recs], float)
            s = np.array([d["score"] for d in recs], float)
            lens.append(float(tok.mean()))
            sc.append(100 * float(s.mean()))
            if tok.std() > 0:
                within.append(float(np.corrcoef(tok, s)[0, 1]))
        out["length_confound"][b] = {
            "mean_output_tokens": {MODELS[i]: lens[i] for i in range(len(MODELS))},
            "pearson_across_models": float(np.corrcoef(lens, sc)[0, 1]),
            "spearman_across_models": spearman(lens, sc),
            "within_model_item_level_median": float(np.median(within))}
    return out


def cost(cells, quality: dict) -> dict:
    out = {"runtime": {}, "seconds_per_correct": {}, "pareto": [], "scaling": {}}
    lat_mean = {}
    for m in MODELS:
        recs = [d for b in BENCHES for d in cells[(m, b)]]
        tps = np.array([d["out_tokens"] / (d["out_ns"] / 1e9) for d in recs if d["out_tokens"] and d["out_ns"]])
        ttft = np.array([d["ttft"] for d in recs if d["ttft"] is not None])
        peak = np.array([d["peak_rss"] for d in recs if d["peak_rss"]], float)
        base = np.array([d["base_rss"] for d in recs if d["base_rss"]], float)
        lat = np.array([d["latency"] for d in recs if d["latency"] is not None])
        lat_mean[m] = float(lat.mean())
        out["runtime"][m] = {
            "tokens_per_second_median": float(np.median(tps)), "tokens_per_second_p10": float(np.quantile(tps, .1)),
            "ttft_median_s": float(np.median(ttft)), "ttft_p95_s": float(np.quantile(ttft, .95)),
            "peak_rss_gib": float(peak.max()) / 2 ** 30,
            "peak_delta_rss_gib": float((peak - base).max()) / 2 ** 30 if len(base) == len(peak) else None,
            "mean_latency_s": lat_mean[m],
            "median_latency_s": float(np.median(lat)), "p95_latency_s": float(np.quantile(lat, .95)),
            "mean_output_tokens": float(np.mean([d["out_tokens"] for d in recs if d["out_tokens"]]))}
        out["seconds_per_correct"][m] = {}
        for b in ("humaneval_plus", "gsm8k", "ifeval"):
            recs_b = cells[(m, b)]
            total = float(np.sum([d["latency"] or 0 for d in recs_b]))
            right = float(np.sum([d["score"] for d in recs_b]))
            out["seconds_per_correct"][m][b] = total / right if right else None
    q = np.array([quality[m] for m in MODELS])
    lat = np.array([lat_mean[m] for m in MODELS])
    out["pareto"] = [MODELS[i] for i in range(len(MODELS))
                     if not any(q[j] > q[i] and lat[j] < lat[i] for j in range(len(MODELS)))]
    for name, x in (("total", np.log10([PARAMS[m][0] for m in MODELS])),
                    ("active", np.log10([PARAMS[m][1] for m in MODELS]))):
        r = float(np.corrcoef(x, q)[0, 1])
        out["scaling"][name] = {"pearson_r": r, "r2": r * r,
                                "slope_z_per_decade": float(np.polyfit(x, q, 1)[0])}
    x = np.log10([PARAMS[m][1] for m in MODELS])
    resid = q - np.polyval(np.polyfit(x, q, 1), x)
    out["scaling"]["residual_vs_active_params"] = {MODELS[i]: float(resid[i]) for i in range(len(MODELS))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Deep analysis of the closed RQ1 matrix")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    for required in (ARCHIVE, PROGRESS, PROTOCOL, RESCORE):
        if not required.exists():
            raise SystemExit(f"missing artifact: {required}")
    progress = json.loads(PROGRESS.read_text(encoding="utf-8"))
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    cells = load_items()
    missing = [(m, b) for m in MODELS for b in BENCHES if (m, b) not in cells]
    if missing:
        raise SystemExit(f"journals missing for {missing}")
    gsm = gsm8k_extraction(cells)
    pairs, tiers, top = pairwise_and_tiers(cells)
    struct = structure(cells, gsm)
    result = {
        "source": {
            "archive": ARCHIVE.name,
            "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
            "protocol_sha256": protocol["protocol_sha256"],
            "progress_status": progress["status"],
            "models": MODELS, "benchmarks": BENCHES,
            "params_b": {m: {"total": PARAMS[m][0], "active": PARAMS[m][1]} for m in MODELS},
            "conditions": {k: protocol[k] for k in ("context", "cap", "temperature", "seed", "thinking")}},
        "integrity": integrity(cells, progress["cells"]),
        "intervals": intervals(cells),
        "pairwise": pairs,
        "tiers": tiers,
        "top_tier": top,
        "rank_stability": rank_stability(cells),
        "reliability": reliability(cells),
        "censoring": censoring(cells),
        "scaffold": scaffold(cells),
        "gsm8k_extraction": gsm,
        "ifeval": ifeval_detail(cells),
        "structure": struct,
        "cost": cost(cells, struct["quality_index"]),
    }
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"integrity: {result['integrity']['records']} items in {result['integrity']['cells']} cells; "
          f"max |recomputed - published| score = {result['integrity']['max_abs_score_diff']:.2e} pp")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
