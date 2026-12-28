"""Summarize the follow-up runs of the LFM3-1.7B study and of the Portuguese benchmarks.

- LFM3 on the Qasper test split: F1 per arm and the four contrasts of the frozen protocol, with
  paper-level bootstrap intervals and sign-flip permutation p values (10,000 draws, seed 42) and Holm
  adjustment over the four, as 06_verify_archived.py computes them for the 200 LongBench items.
- Context-limited retrieval: the paper cropped to the retrieval prompt's length against the retrieved
  passages, paper-level intervals.
- Retention battery: MultiNews ROUGE-L (paired bootstrap over items), European IFEval PT strict prompts
  (vendored scorer, py3langid fallback) and EU-MMLU (exact letter, and first character), exact McNemar.
- EuroLLM 9B 2512 from official weights on European IFEval PT; EU-MMLU on the desktop.

Writes results/finetuning_controls/followups.json. Offline:

    python experiments/finetuning_controls/summarize_followups.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "results/finetuning_qasper"
IFE = ROOT / "results/rq2_portuguese/european_ifeval_pt"
MMLU = ROOT / "results/rq2_portuguese/eu_mmlu"
OUT_JSON = ROOT / "results/finetuning_controls/followups.json"
DRAWS, SEED = 10000, 42


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mcnemar(x, y) -> float:
    b = sum(1 for p, q in zip(x, y) if p and not q)
    c = sum(1 for p, q in zip(x, y) if q and not p)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def paper_stats(a: dict, b: dict, paper: dict, levels=(0.95,)) -> dict:
    """Question-weighted difference x100 with paper-level bootstrap intervals and sign-flip p."""
    ids = sorted(set(a) & set(b))
    groups = defaultdict(list)
    for i in ids:
        groups[paper[i]].append(i)
    g = list(groups.values())
    sums = np.array([sum(a[i] - b[i] for i in x) * 100 for x in g])
    sizes = np.array([len(x) for x in g])
    draws = np.random.default_rng(SEED).integers(len(g), size=(DRAWS, len(g)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(DRAWS, len(g)))
    null = np.abs((signs * sums).sum(axis=1))
    p = (1 + np.sum(null >= abs(sums.sum()) - 1e-9)) / (1 + DRAWS)
    out = {"n": len(ids), "papers": len(g), "a": 100 * float(np.mean([a[i] for i in ids])),
           "b": 100 * float(np.mean([b[i] for i in ids])), "difference": float(sums.sum() / sizes.sum()), "p": float(p)}
    for lv in levels:
        lo, hi = np.quantile(boot, [(1 - lv) / 2, 1 - (1 - lv) / 2])
        out[f"ci{round(lv * 100)}"] = [float(lo), float(hi)]
    return out


def item_boot(a: dict, b: dict) -> dict:
    ids = sorted(set(a) & set(b))
    d = np.array([a[i] - b[i] for i in ids]) * 100
    boot = d[np.random.default_rng(SEED).integers(len(d), size=(DRAWS, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {"n": len(ids), "a": 100 * float(np.mean([a[i] for i in ids])), "b": 100 * float(np.mean([b[i] for i in ids])),
            "difference": float(d.mean()), "ci95": [float(lo), float(hi)]}


def fmt(r: dict, key: str = "ci95") -> str:
    lo, hi = r[key]
    return f"{r['difference']:+.2f} ({lo:+.2f} to {hi:+.2f})"


def lfm3_section(md: list[str]) -> dict:
    rows = load(FT / "qasper_lfm3_followups_20261204.jsonl")
    if not rows:
        return {}
    out: dict = {}
    by = defaultdict(dict)
    for r in rows:
        by[r["arm"]][r["item_id"]] = r
    # Test split.
    test = {arm: {i: r["score"] for i, r in v.items()} for arm, v in by.items() if arm.startswith("test_")}
    if test:
        paper = {i: r["paper_id"] for v in by.values() for i, r in v.items() if r.get("paper_id")}
        md += ["## LFM3-1.7B on the Qasper test split", "", "| Arm | n | F1 | Empty | Capped |", "|---|---:|---:|---:|---:|"]
        out["test_arms"] = {}
        for arm in sorted(test):
            v = by[arm]
            empty = sum(not r["response"].strip() for r in v.values())
            capped = sum(r["done_reason"] == "length" for r in v.values())
            out["test_arms"][arm] = {"n": len(v), "f1": 100 * float(np.mean(list(test[arm].values()))), "empty": empty, "capped": capped}
            md.append(f"| {arm} | {len(v)} | {out['test_arms'][arm]['f1']:.2f} | {empty} | {capped} |")
        pairs = [("test_own_base_rag", "test_own_base_full"), ("test_ft_full", "test_own_base_full"),
                 ("test_ft_rag", "test_own_base_full"), ("test_ft_rag", "test_ft_full")]
        pairs = [(x, y) for x, y in pairs if x in test and y in test and len(test[x]) == len(test[y])]
        res = [paper_stats(test[x], test[y], paper) for x, y in pairs]
        for r, q in zip(res, holm([r["p"] for r in res])):
            r["p_holm"] = q
        out["test_contrasts"] = {f"{x} - {y}": r for (x, y), r in zip(pairs, res)}
        md += ["", "| Contrast | Questions | Papers | Difference (95% interval over papers) | p | Holm p |", "|---|---:|---:|---|---:|---:|"]
        for (x, y), r in zip(pairs, res):
            md.append(f"| {x} - {y} | {r['n']} | {r['papers']} | {fmt(r)} | {r['p']:.4g} | {r['p_holm']:.4g} |")
        md.append("")
    # Context-limited retrieval, against the archived arms.
    archived = defaultdict(dict)
    for r in load(FT / "qasper_lfm3_rag_ft_predictions.jsonl"):
        if r["benchmark"] == "longbench_qasper":
            archived[r["arm"]][r["item_id"]] = r["score"]
    meta = json.loads((FT / "qasper_audit_inputs.json").read_text(encoding="utf-8"))["items"]
    paper200 = {i: v["document"] for i, v in meta.items()}
    md += ["## Context-limited retrieval (200 LongBench items)", "", "| Contrast | Difference (95% interval over papers) | p |", "|---|---|---:|"]
    out["cropped"] = {}
    for who in ("own_base", "ft"):
        arm = f"cropped_{who}"
        if len(by.get(arm, {})) == 200:
            cropped = {i: r["score"] for i, r in by[arm].items()}
            for ref in (f"{who}_rag", f"{who}_full"):
                r = paper_stats(archived[ref], cropped, paper200)
                out["cropped"][f"{ref} - {arm}"] = r
                md.append(f"| {ref} - {arm} | {fmt(r)} | {r['p']:.4g} |")
            out["cropped"][arm] = {"f1": 100 * float(np.mean(list(cropped.values()))),
                                   "tokens_median": statistics.median(r["prompt_tokens"] or 0 for r in by[arm].values())}
    md.append("")
    # Retention battery.
    md += ["## Retention battery (F16 builds)", "", "| Task | Base | Fine-tuned | Test |", "|---|---:|---:|---|"]
    out["retention"] = {}
    mn = {w: {i: r["score"] for i, r in by.get(f"multinews_{w}", {}).items()} for w in ("own_base", "ft")}
    if len(mn["own_base"]) == 200 and len(mn["ft"]) == 200:
        r = item_boot(mn["ft"], mn["own_base"])
        out["retention"]["multinews"] = r
        md.append(f"| MultiNews ROUGE-L | {r['b']:.2f} | {r['a']:.2f} | {fmt(r)} paired bootstrap |")
    ife = {w: by.get(f"euroifeval_{w}", {}) for w in ("own_base", "ft")}
    if all(len(v) == 541 for v in ife.values()):
        sens = module("ife_sensitivity", ROOT / "experiments/rq2_portuguese/european_ifeval_pt/sensitivity.py")
        sens.use_fallback_detector()
        inputs = [json.loads(x) for x in (ROOT / "data/european_ifeval_pt/data/pt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        exs = [sens.evaluation_main.InputExample(key=e["key"], instruction_id_list=e["instruction_id_list"],
                                                 prompt=e["prompt"], kwargs=e["kwargs"]) for e in inputs]
        passed = {}
        for w, v in ife.items():
            text = {ex.prompt: v[str(ex.key)]["response"] for ex in exs}
            passed[w] = [float(sens.evaluation_main.test_instruction_following_strict(ex, text).follow_all_instructions) for ex in exs]
        p = mcnemar(passed["ft"], passed["own_base"])
        out["retention"]["european_ifeval_pt"] = {"base": 100 * np.mean(passed["own_base"]), "ft": 100 * np.mean(passed["ft"]), "p": p,
                                                  "capped": {w: sum(r["done_reason"] == "length" for r in v.values()) for w, v in ife.items()}}
        md.append(f"| European IFEval PT strict | {100 * np.mean(passed['own_base']):.2f} | {100 * np.mean(passed['ft']):.2f} | McNemar p {p:.3g} |")
    mm = {w: by.get(f"eummlu_{w}", {}) for w in ("own_base", "ft")}
    if all(len(v) == 527 for v in mm.values()):
        key = {t["id"]: t["expected"] for t in json.loads((ROOT / "data/eu_mmlu_ptpt/tasks.json").read_text(encoding="utf-8"))}
        ids = sorted(mm["ft"])
        exact = {w: [float(v[i]["response"].strip() == key[i]) for i in ids] for w, v in mm.items()}
        first = {w: [float(v[i]["response"].strip()[:1] == key[i]) for i in ids] for w, v in mm.items()}
        out["retention"]["eu_mmlu"] = {"exact": {w: 100 * np.mean(x) for w, x in exact.items()}, "exact_p": mcnemar(exact["ft"], exact["own_base"]),
                                       "first_char": {w: 100 * np.mean(x) for w, x in first.items()}, "first_char_p": mcnemar(first["ft"], first["own_base"])}
        md.append(f"| EU-MMLU exact letter | {100 * np.mean(exact['own_base']):.2f} | {100 * np.mean(exact['ft']):.2f} | McNemar p {out['retention']['eu_mmlu']['exact_p']:.3g} |")
        md.append(f"| EU-MMLU first character | {100 * np.mean(first['own_base']):.2f} | {100 * np.mean(first['ft']):.2f} | McNemar p {out['retention']['eu_mmlu']['first_char_p']:.3g} |")
    md.append("")
    return out


def eurollm_section(md: list[str]) -> dict:
    rows = load(IFE / "eurollm_official_20261204_predictions.jsonl")
    if not rows:
        return {}
    sens = module("ife_sensitivity2", ROOT / "experiments/rq2_portuguese/european_ifeval_pt/sensitivity.py")
    sens.use_fallback_detector()
    inputs = [json.loads(x) for x in (ROOT / "data/european_ifeval_pt/data/pt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    exs = [sens.evaluation_main.InputExample(key=e["key"], instruction_id_list=e["instruction_id_list"],
                                             prompt=e["prompt"], kwargs=e["kwargs"]) for e in inputs]
    responses = defaultdict(dict)
    for r in load(IFE / "european_ifeval_pt_full541_predictions.jsonl"):
        responses[r["model_key"]][r["key"]] = r
    for r in rows + load(IFE / "amalia_official_20261203_predictions.jsonl"):
        responses[r["config"]][r["key"]] = r
    passed = {}
    for config, items in responses.items():
        if len(items) == len(exs):
            text = {ex.prompt: items[ex.key]["response"] or "" for ex in exs}
            passed[config] = [float(sens.evaluation_main.test_instruction_following_strict(ex, text).follow_all_instructions) for ex in exs]
    out = {"strict": {c: 100 * float(np.mean(v)) for c, v in passed.items() if c.startswith("eurollm")}, "tests": {}}
    md += ["## EuroLLM 9B 2512 from official weights, European IFEval PT", "", "| Configuration | Strict prompts |", "|---|---:|"]
    for c, v in out["strict"].items():
        md.append(f"| {c} | {v:.1f}% |")
    rerun = responses.get("eurollm_thirdparty_q4_rerun", {})
    if len(rerun) == len(exs):
        out["rerun_identical"] = sum(rerun[k]["response"] == responses["eurollm"][k]["response"] for k in rerun)
        md.append(f"\nRe-run identical responses: {out['rerun_identical']} of {len(exs)}")
    md += ["", "| Test | Difference | McNemar p |", "|---|---:|---:|"]
    for a, b in [("eurollm_official_q4", "eurollm"), ("eurollm_official_q8", "eurollm"), ("eurollm_thirdparty_q4_rerun", "eurollm"),
                 ("eurollm_official_q8", "eurollm_official_q4"), ("amalia_dpo_hf_sys", "eurollm_official_q4"),
                 ("amalia_dpo_hf_sys", "eurollm_official_q8"), ("amalia_official_q8_hf_sys", "eurollm_official_q8"),
                 ("amalia_official_q4_hf_sys", "eurollm_official_q4")]:
        if a in passed and b in passed:
            d, p = 100 * (np.mean(passed[a]) - np.mean(passed[b])), mcnemar(passed[a], passed[b])
            out["tests"][f"{a} - {b}"] = {"difference": float(d), "p": p}
            md.append(f"| {a} - {b} | {d:+.2f} | {p:.3g} |")
    md.append("")
    return out


def eummlu_section(md: list[str]) -> dict:
    rows = load(MMLU / "eu_mmlu_desktop_20261204_predictions.jsonl")
    if not rows:
        return {}
    by = defaultdict(dict)
    for r in rows:
        by[r["config"]][r["task_id"]] = float(r["correct"])
    full = {c: v for c, v in by.items() if len(v) == 527}
    out = {"accuracy": {c: 100 * float(np.mean(list(v.values()))) for c, v in full.items()}, "tests": {}}
    md += ["## EU-MMLU on the desktop (527 questions)", "", "| Configuration | Accuracy |", "|---|---:|"]
    for c, v in sorted(out["accuracy"].items(), key=lambda x: -x[1]):
        md.append(f"| {c} | {v:.1f}% |")
    md += ["", "| Test | Difference | McNemar p |", "|---|---:|---:|"]
    for a, b in [("amalia_official_q4", "amalia_thirdparty_q4"), ("amalia_official_q8", "amalia_thirdparty_q4"),
                 ("eurollm_official_q4", "eurollm_thirdparty_q4"), ("eurollm_official_q8", "eurollm_thirdparty_q4"),
                 ("amalia_thirdparty_q4", "qwen25_7b"), ("amalia_official_q8", "qwen25_7b"),
                 ("amalia_thirdparty_q4", "llama31_8b"), ("amalia_thirdparty_q4", "eurollm_thirdparty_q4"),
                 ("amalia_official_q8", "eurollm_official_q8")]:
        if a in full and b in full:
            ids = sorted(full[a])
            x, y = [full[a][i] for i in ids], [full[b][i] for i in ids]
            d, p = 100 * (np.mean(x) - np.mean(y)), mcnemar(x, y)
            out["tests"][f"{a} - {b}"] = {"difference": float(d), "p": p}
            md.append(f"| {a} - {b} | {d:+.2f} | {p:.3g} |")
    # Agreement with the laptop runs of the same builds (not a ranking across machines).
    laptop = defaultdict(dict)
    key = {t["id"]: t["expected"] for t in json.loads((ROOT / "data/eu_mmlu_ptpt/tasks.json").read_text(encoding="utf-8"))}
    for run in sorted((MMLU / "runs").iterdir()):
        for r in load(run / "predictions.jsonl"):
            laptop[r["model"]][r["task_id"]] = float(r.get("status") == "ok" and (r.get("output_text") or "").strip() == key[r["task_id"]])
    names = {"llama31_8b": "llama3.1:8b-instruct-q4_K_M", "qwen25_7b": "qwen2.5:7b-instruct",
             "eurollm_thirdparty_q4": "hf.co/mradermacher/EuroLLM-9B-Instruct-2512-GGUF:Q4_K_M",
             "amalia_thirdparty_q4": "hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M"}
    out["laptop_agreement"] = {}
    md += ["", "| Build | Desktop accuracy | Laptop accuracy | Items scored alike |", "|---|---:|---:|---:|"]
    for c, name in names.items():
        if c in full and len(laptop.get(name, {})) == 527:
            agree = sum(full[c][i] == laptop[name][i] for i in full[c])
            out["laptop_agreement"][c] = {"desktop": out["accuracy"][c], "laptop": 100 * float(np.mean(list(laptop[name].values()))), "agree": agree}
            md.append(f"| {c} | {out['accuracy'][c]:.1f}% | {out['laptop_agreement'][c]['laptop']:.1f}% | {agree}/527 |")
    md.append("")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    md = []
    summary = {"lfm3": lfm3_section(md), "eurollm_official": eurollm_section(md), "eu_mmlu_desktop": eummlu_section(md)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_bytes((json.dumps(summary, indent=2, default=float) + "\n").encode("utf-8"))
    print("\n".join(md))


if __name__ == "__main__":
    main()
