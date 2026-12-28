"""Summarize the Qasper controls of LFM3-1.7B and the AMALIA builds on European IFEval PT.

- Qasper controls: F1, visible words and tokens, generated tokens, empty and capped answers per
  arm; paper-level bootstrap intervals (10,000 draws, seed 42) for the contrasts that the controls
  were built for, also restricted to the questions that the base build answered; GSM8K robust and
  strict and IFEval strict for the retention arms, with exact McNemar tests.
- AMALIA from official weights: European IFEval PT strict scores (vendored scorer, py3langid
  fallback), and McNemar tests against the published third-party build and the two Qwen comparators.

Writes results/finetuning_controls/controls.json. Offline:

    python experiments/finetuning_controls/summarize_controls.py

Visible tokens are counted with the checkpoint's tokenizer. The counts of the control arms are stored in
results/finetuning_qasper/qasper_controls_visible_tokens.json, written once with --prepare-tokens (needs the
tokenizers package and the cached checkpoint).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "results/finetuning_qasper"
IFE = ROOT / "results/rq2_portuguese/european_ifeval_pt"
OUT_JSON = ROOT / "results/finetuning_controls/controls.json"
TOKENS = FT / "qasper_controls_visible_tokens.json"
TOKENIZER_SHA = "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"  # as 06_verify_archived


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mcnemar(x: list[float], y: list[float]) -> float:
    b = sum(1 for p, q in zip(x, y) if p and not q)
    c = sum(1 for p, q in zip(x, y) if q and not p)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paper_interval(a: dict, b: dict, groups: list[list[str]]) -> list[float]:
    """Question-weighted mean difference (x100) with a paper-level bootstrap 95% interval."""
    sums = np.array([sum(a[i] - b[i] for i in g) * 100 for g in groups])
    sizes = np.array([len(g) for g in groups])
    draws = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return [float(sums.sum() / sizes.sum()), *map(float, np.quantile(boot, [0.025, 0.975]))]


def prepare_tokens() -> None:
    """Count the visible tokens of the control arms with the checkpoint tokenizer (run once)."""
    from tokenizers import Tokenizer
    sys.path.insert(0, str(ROOT / "experiments/finetuning_qasper"))
    from common import HF_BASE
    path = HF_BASE / "tokenizer.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == TOKENIZER_SHA
    tokenizer = Tokenizer.from_file(str(path))
    counts = defaultdict(dict)
    for r in load(FT / "qasper_lfm3_controls_20261203.jsonl"):
        if r["benchmark"] == "longbench_qasper":
            counts[r["arm"]][r["item_id"]] = len(tokenizer.encode(r["response"] or "", add_special_tokens=False).ids)
    TOKENS.write_bytes((json.dumps({"tokenizer_sha256": TOKENIZER_SHA, "visible_tokens": counts},
                                   indent=1, sort_keys=True) + "\n").encode("utf-8"))
    print(f"written {TOKENS.relative_to(ROOT)}")


def qasper_section(md: list[str]) -> dict:
    rows = load(FT / "qasper_lfm3_rag_ft_predictions.jsonl") + load(FT / "qasper_lfm3_controls_20261203.jsonl")
    if not any(r["arm"].endswith(("fewshot", "worked")) or "_q4_" in r["arm"] for r in rows):
        return {}
    meta = json.loads((FT / "qasper_audit_inputs.json").read_text(encoding="utf-8"))
    docs = defaultdict(list)
    for item, v in meta["items"].items():
        docs[v["document"]].append(item)
    groups = list(docs.values())
    tokens = defaultdict(dict)  # archived arms from the audit inputs, control arms from TOKENS
    for item, v in meta["items"].items():
        for arm, n in v["visible_tokens"].items():
            tokens[arm][item] = n
    if TOKENS.exists():
        for arm, counts in json.loads(TOKENS.read_text(encoding="utf-8"))["visible_tokens"].items():
            tokens[arm].update(counts)
    qasper, retention = defaultdict(dict), defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["benchmark"] == "longbench_qasper":
            qasper[r["arm"]][r["item_id"]] = r
        else:
            retention[r["arm"]][r["benchmark"]][r["item_id"]] = r
    out = {"qasper_arms": {}, "qasper_contrasts": {}, "answered_contrasts": {}, "retention": {},
           "retention_tests": {}, "ifeval_tests": {}}
    md += ["## Qasper controls (LFM3-1.7B)", "",
           "| Arm | n | F1 | Visible words | Visible tokens | Generated tokens | Empty | Capped | Median latency (s) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, items in sorted(qasper.items()):
        n = len(items)
        f1 = 100 * float(np.mean([r["score"] for r in items.values()]))
        words = float(np.mean([len(r["response"].split()) for r in items.values()]))
        visible = float(np.mean([tokens[arm][i] for i in items])) if set(items) <= set(tokens[arm]) else None
        generated = float(np.mean([float(r["eval_count"] or 0) for r in items.values()]))
        latency = float(np.median([float(r["latency_s"]) for r in items.values()]))
        empty = sum(not r["response"].strip() for r in items.values())
        capped = sum(r["done_reason"] == "length" for r in items.values())
        out["qasper_arms"][arm] = {"n": n, "f1": f1, "visible_words": words, "visible_tokens": visible,
                                   "generated_tokens": generated, "median_latency_s": latency,
                                   "empty": empty, "capped": capped}
        vis = "" if visible is None else f"{visible:.1f}"
        md.append(f"| {arm} | {n} | {f1:.2f} | {words:.1f} | {vis} | {generated:.1f} | {empty} | {capped} | {latency:.2f} |")
    contrasts = [("own_base_full_fewshot", "own_base_full"), ("ft_full", "own_base_full_fewshot"),
                 ("own_base_rag_fewshot", "own_base_rag"), ("ft_rag", "own_base_rag_fewshot"),
                 ("ft_q4_full", "ft_full"), ("ft_q4_rag", "ft_rag"), ("own_base_q4_full", "own_base_full"),
                 ("ft_q4_full", "own_base_q4_full"), ("ft_q4_rag", "own_base_q4_rag")]
    md += ["", "| Contrast | Difference (F1) | 95% interval over papers |", "|---|---:|---|"]
    for a, b in contrasts:
        if len(qasper.get(a, {})) == 200 and len(qasper.get(b, {})) == 200:
            sa = {i: r["score"] for i, r in qasper[a].items()}
            sb = {i: r["score"] for i, r in qasper[b].items()}
            d, lo, hi = paper_interval(sa, sb, groups)
            out["qasper_contrasts"][f"{a} - {b}"] = [d, lo, hi]
            md.append(f"| {a} - {b} | {d:+.2f} | {lo:+.2f} to {hi:+.2f} |")
    # The same contrasts on the questions that the base build answered (non-empty visible answer).
    md += ["", "| Contrast, questions the base answered | Questions | Papers | Means (F1) | Difference | 95% interval over papers |",
           "|---|---:|---:|---|---:|---|"]
    for a, b in [("ft_full", "own_base_full"), ("ft_full", "own_base_full_fewshot"),
                 ("ft_rag", "own_base_rag"), ("ft_rag", "own_base_rag_fewshot")]:
        if len(qasper.get(a, {})) == 200 and len(qasper.get(b, {})) == 200:
            keep = {i for i, r in qasper[b].items() if r["response"].strip()}
            sub = [[i for i in g if i in keep] for g in groups]
            sub = [g for g in sub if g]
            sa = {i: qasper[a][i]["score"] for i in keep}
            sb = {i: qasper[b][i]["score"] for i in keep}
            d, lo, hi = paper_interval(sa, sb, sub)
            means = [100 * float(np.mean(list(sa.values()))), 100 * float(np.mean(list(sb.values())))]
            out["answered_contrasts"][f"{a} - {b}"] = {"questions": len(keep), "papers": len(sub),
                                                       "means": means, "difference": [d, lo, hi]}
            md.append(f"| {a} - {b} | {len(keep)} | {len(sub)} | {means[0]:.2f} vs {means[1]:.2f} | "
                      f"{d:+.2f} | {lo:+.2f} to {hi:+.2f} |")
    sys.path.insert(0, str(ROOT / "experiments/finetuning_qasper"))  # 05_analyze imports common
    analyze = module("ft_analyze", ROOT / "experiments/finetuning_qasper/05_analyze.py")
    gold = meta["gsm8k_answers"]
    md += ["", "| Retention arm | GSM8K robust | GSM8K strict | IFEval strict |", "|---|---:|---:|---:|"]
    robust_hits = {}
    for arm, benches in sorted(retention.items()):
        gsm, ife = benches.get("gsm8k", {}), benches.get("ifeval", {})
        hits = {i: float(analyze.parse(r["response"]) is not None and
                         analyze.norm(analyze.parse(r["response"])) == analyze.norm(gold[i])) for i, r in gsm.items()}
        robust_hits[arm] = hits
        entry = {"gsm8k_n": len(gsm), "gsm8k_robust": 100 * float(np.mean(list(hits.values()))) if hits else None,
                 "gsm8k_strict": 100 * float(np.mean([r["score"] for r in gsm.values()])) if gsm else None,
                 "ifeval_n": len(ife), "ifeval_strict": 100 * float(np.mean([r["score"] for r in ife.values()])) if ife else None}
        out["retention"][arm] = entry
        fmt = lambda v: "" if v is None else f"{v:.2f}"
        md.append(f"| {arm} | {fmt(entry['gsm8k_robust'])} | {fmt(entry['gsm8k_strict'])} | {fmt(entry['ifeval_strict'])} |")
    tests = [("ft_retention_worked", "ft_retention"), ("ft_retention_worked", "own_base_retention"),
             ("own_base_retention_worked", "own_base_retention"), ("ft_q4_retention", "ft_retention"),
             ("own_base_q4_retention", "own_base_retention")]
    md += ["", "| GSM8K robust test | Difference (points) | Exact McNemar p |", "|---|---:|---:|"]
    for a, b in tests:
        if len(robust_hits.get(a, {})) == 300 and len(robust_hits.get(b, {})) == 300:
            ids = sorted(robust_hits[a])
            x, y = [robust_hits[a][i] for i in ids], [robust_hits[b][i] for i in ids]
            p = mcnemar(x, y)
            diff = 100 * (sum(x) - sum(y)) / 300
            out["retention_tests"][f"{a} - {b}"] = {"difference": diff, "p": p}
            md.append(f"| {a} - {b} | {diff:+.2f} | {p:.3g} |")
    md += ["", "| IFEval strict test | Difference (points) | Exact McNemar p |", "|---|---:|---:|"]
    for a, b in [("ft_q4_retention", "ft_retention"), ("own_base_q4_retention", "own_base_retention"),
                 ("ft_q4_retention", "own_base_q4_retention")]:
        ia, ib = retention.get(a, {}).get("ifeval", {}), retention.get(b, {}).get("ifeval", {})
        if len(ia) == 541 and len(ib) == 541:
            ids = sorted(ia)
            x, y = [float(ia[i]["score"]) for i in ids], [float(ib[i]["score"]) for i in ids]
            p = mcnemar(x, y)
            diff = 100 * (sum(x) - sum(y)) / len(ids)
            out["ifeval_tests"][f"{a} - {b}"] = {"difference": diff, "p": p}
            md.append(f"| {a} - {b} | {diff:+.2f} | {p:.3g} |")
    md.append("")
    return out


def amalia_section(md: list[str]) -> dict:
    rows = load(IFE / "amalia_official_20261203_predictions.jsonl")
    if not rows:
        return {}
    sens = module("ife_sensitivity", ROOT / "experiments/rq2_portuguese/european_ifeval_pt/sensitivity.py")
    sens.use_fallback_detector()
    inputs = []
    for line in (ROOT / "data/european_ifeval_pt/data/pt.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ex = json.loads(line)
            inputs.append(sens.evaluation_main.InputExample(key=ex["key"], instruction_id_list=ex["instruction_id_list"],
                                                            prompt=ex["prompt"], kwargs=ex["kwargs"]))
    archived = load(IFE / "european_ifeval_pt_full541_predictions.jsonl")
    responses = defaultdict(dict)
    for r in archived:
        responses[r["model_key"]][r["key"]] = r
    for r in rows:
        responses[r["config"]][r["key"]] = r
    passed = {}
    for config, items in responses.items():
        if len(items) != len(inputs):
            continue
        text = {ex.prompt: items[ex.key]["response"] or "" for ex in inputs}
        passed[config] = {ex.key: float(sens.evaluation_main.test_instruction_following_strict(ex, text).follow_all_instructions)
                          for ex in inputs}
    out = {"strict": {}, "tests": {}}
    md += ["## AMALIA from official weights, European IFEval PT (HF default system prompt)", "",
           "| Configuration | Strict prompts | Capped or failed |", "|---|---:|---:|"]
    for config in ["amalia_dpo_hf_sys", "amalia_thirdparty_q4_hf_sys_rerun", "amalia_official_q4_hf_sys",
                   "amalia_official_q8_hf_sys", "qwen3_4b_inst", "qwen"]:
        if config in passed:
            rate = 100 * sum(passed[config].values()) / len(inputs)
            troubled = sum(1 for r in responses[config].values() if r.get("done_reason") != "stop")
            out["strict"][config] = rate
            md.append(f"| {config} | {rate:.1f}% | {troubled} |")
    rerun = responses.get("amalia_thirdparty_q4_hf_sys_rerun", {})
    if len(rerun) == len(inputs):
        same = sum(rerun[k]["response"] == responses["amalia_dpo_hf_sys"][k]["response"] for k in rerun)
        out["rerun_identical_responses"] = same
        md += ["", f"Re-run of the third-party build: {same} of {len(inputs)} responses identical to the published run."]
    md += ["", "| Test | Difference (points) | Exact McNemar p |", "|---|---:|---:|"]
    for a, b in [("amalia_thirdparty_q4_hf_sys_rerun", "amalia_dpo_hf_sys"),
                 ("amalia_official_q4_hf_sys", "amalia_dpo_hf_sys"), ("amalia_official_q8_hf_sys", "amalia_dpo_hf_sys"),
                 ("amalia_official_q8_hf_sys", "amalia_official_q4_hf_sys"),
                 ("amalia_official_q4_hf_sys", "amalia_thirdparty_q4_hf_sys_rerun"),
                 ("amalia_official_q4_hf_sys", "qwen3_4b_inst"), ("amalia_official_q8_hf_sys", "qwen3_4b_inst"),
                 ("amalia_official_q4_hf_sys", "qwen"), ("amalia_official_q8_hf_sys", "qwen")]:
        if a in passed and b in passed:
            keys = [ex.key for ex in inputs]
            x, y = [passed[a][k] for k in keys], [passed[b][k] for k in keys]
            diff, p = 100 * (sum(x) - sum(y)) / len(keys), mcnemar(x, y)
            out["tests"][f"{a} - {b}"] = {"difference": diff, "p": p}
            md.append(f"| {a} - {b} | {diff:+.2f} | {p:.3g} |")
    md.append("")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if "--prepare-tokens" in sys.argv[1:]:
        prepare_tokens()
    md = []
    summary = {"qasper": qasper_section(md), "amalia_official": amalia_section(md)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print("\n".join(md))


if __name__ == "__main__":
    main()
