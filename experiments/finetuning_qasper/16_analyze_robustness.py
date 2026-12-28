"""Summarize the robustness study (protocol_robustness.json) from whatever records exist; offline.

    python experiments/finetuning_qasper/16_analyze_robustness.py

Reads results/finetuning_qasper/qasper_lfm3_robustness_20261210.jsonl (battery), the adapter-runtime
records of 15_adapter_runtime.py, the training records in results/finetuning_qasper/train_records/ and, for the
repeatability check, the archived runs. Writes qasper_lfm3_robustness_summary.json and .md next to them.
Statistics follow the protocol: Qasper differences with bootstrap intervals over papers (10,000 draws,
seed 42) and sign-flip p values, exact McNemar for pass/fail tasks, paired bootstrap over items for
ROUGE-L; across seeds, mean, standard deviation and range of each difference from the base.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FT = ROOT / "results/finetuning_qasper"
BATTERY = FT / "qasper_lfm3_robustness_20261210.jsonl"
ADAPTER = FT / "qasper_lfm3_adapter_runtime_20261210.jsonl"
SERVERS = FT / "qasper_lfm3_adapter_runtime_20261210_servers.jsonl"
OUT_JSON = FT / "qasper_lfm3_robustness_summary.json"
OUT_MD = OUT_JSON.with_suffix(".md")
MODELS = ["own_base", "ft_s42", "ft_s43", "ft_s44", "ft_replay"]
SEEDS = ["ft_s42", "ft_s43", "ft_s44"]
METRICS = {"qasper200": ["score"], "gsm8k300": ["ai2", "strict"], "ifeval541": ["strict", "loose"],
           "qasper_test": ["score"], "multinews200": ["score"], "euroifeval541": ["strict"], "eummlu527": ["exact", "first_char"]}
FULL = {"qasper200": 200, "gsm8k300": 300, "ifeval541": 541, "qasper_test": 1451, "multinews200": 200,
        "euroifeval541": 541, "eummlu527": 527}


def module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r2 = module("summarize_round2", ROOT / "experiments/finetuning_controls/summarize_followups.py")
ai2 = module("gsm8k_ai2_audit", ROOT / "experiments/rq1_local_matrix/gsm8k_ai2_audit.py")
load, mcnemar, paper_stats, item_boot, fmt = r2.load, r2.mcnemar, r2.paper_stats, r2.item_boot, r2.fmt


def gsm_gold() -> dict:
    return json.loads((FT / "qasper_audit_inputs.json").read_text(encoding="utf-8"))["gsm8k_answers"]


def verified(raw: str, gold: str) -> float:
    """GSM8K with the AI2 numerical verifier used in the dissertation."""
    return ai2.ai2_gsm8k(raw, gold)[0]


class Scorer:
    """Per-item scores (0-1) for each metric of a task, from the stored responses."""

    def __init__(self):
        self.gold = gsm_gold()
        self._ife = None
        self._mmlu = None

    def euroifeval(self, rows: dict) -> dict:
        if self._ife is None:
            sens = module("ife_sensitivity", ROOT / "experiments/rq2_portuguese/european_ifeval_pt/sensitivity.py")
            sens.use_fallback_detector()
            inputs = [json.loads(x) for x in (ROOT / "data/european_ifeval_pt/data/pt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            self._ife = (sens, [sens.evaluation_main.InputExample(key=e["key"], instruction_id_list=e["instruction_id_list"],
                                                                  prompt=e["prompt"], kwargs=e["kwargs"]) for e in inputs])
        sens, exs = self._ife
        text = {ex.prompt: rows[str(ex.key)]["response"] for ex in exs}
        return {str(ex.key): float(sens.evaluation_main.test_instruction_following_strict(ex, text).follow_all_instructions)
                for ex in exs}

    def metrics(self, task: str, rows: dict) -> dict[str, dict]:
        if task in ("qasper200", "qasper_test", "multinews200"):
            return {"score": {i: r["score"] for i, r in rows.items()}}
        if task == "gsm8k300":
            return {"ai2": {i: verified(r["response"], self.gold[i]) for i, r in rows.items()},
                    "strict": {i: r["score"] for i, r in rows.items()}}
        if task == "ifeval541":
            return {"strict": {i: r["score"] for i, r in rows.items()},
                    "loose": {i: r["prompt_loose"] for i, r in rows.items()}}
        if task == "euroifeval541":
            return {"strict": self.euroifeval(rows)}
        if task == "eummlu527":
            if self._mmlu is None:
                self._mmlu = {t["id"]: t["expected"] for t in json.loads((ROOT / "data/eu_mmlu_ptpt/tasks.json").read_text(encoding="utf-8"))}
            return {"exact": {i: float(r["response"].strip() == self._mmlu[i]) for i, r in rows.items()},
                    "first_char": {i: float(r["response"].strip()[:1] == self._mmlu[i]) for i, r in rows.items()}}
        raise ValueError(task)


def compare(task: str, a: dict, b: dict, papers: dict) -> dict:
    """a - b on the shared items, x100, with the protocol's test for the task."""
    if task in ("qasper200", "qasper_test"):
        return paper_stats(a, b, papers[task])
    if task == "multinews200":
        return item_boot(a, b)
    ids = sorted(set(a) & set(b))
    x, y = [a[i] for i in ids], [b[i] for i in ids]
    return {"n": len(ids), "a": 100 * float(np.mean(x)), "b": 100 * float(np.mean(y)),
            "difference": 100 * float(np.mean(x) - np.mean(y)), "p": mcnemar(x, y)}


def describe(r: dict) -> str:
    if "ci95" in r:
        return fmt(r) + (f", p {r['p']:.3g}" if "p" in r else "")
    return f"{r['difference']:+.2f}, McNemar p {r['p']:.3g}"


def training_section(md: list[str]) -> dict:
    out = {}
    md += ["## Training runs", "", "| Run | Seed | Replay | Examples | Selected epoch | Val loss | Hours | GPU kWh | Peak VRAM GiB |",
           "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("ft_s42", "ft_s43", "ft_s44", "ft_replay"):
        p = FT / "train_records" / f"{name}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        sel = r["selected"]
        out[name] = {"seed": r.get("seed", 42), "replay": r.get("replay", False), "examples": r["train_examples"],
                     "selected_epoch": sel["epoch"], "val_loss": {h["epoch"]: h["val_loss"] for h in r["history"]},
                     "hours": r["train_time_s"] / 3600, "net_kwh": r["net_gpu_energy_j"] / 3.6e6,
                     "peak_vram_gib": r["peak_allocated_vram_gib"]}
        o = out[name]
        md.append(f"| {name} | {o['seed']} | {'yes' if o['replay'] else 'no'} | {o['examples']} | {o['selected_epoch']} | "
                  f"{sel['val_loss']:.4f} | {o['hours']:.2f} | {o['net_kwh']:.2f} | {o['peak_vram_gib']:.1f} |")
    md.append("")
    return out


def battery_section(md: list[str], scorer: Scorer) -> dict:
    rows = load(BATTERY)
    by = defaultdict(dict)
    for r in rows:
        by[(r["model_key"], r["task"])][r["item_id"]] = r
    complete = {k: v for k, v in by.items() if len(v) == FULL[k[1]]}
    papers = {"qasper200": {i: v["document"] for i, v in
                            json.loads((FT / "qasper_audit_inputs.json").read_text(encoding="utf-8"))["items"].items()},
              "qasper_test": {r["item_id"]: r["paper_id"] for r in rows if r["task"] == "qasper_test"}}
    scores = {k: scorer.metrics(k[1], v) for k, v in complete.items()}
    out: dict = {"complete": sorted(f"{m}:{t}" for m, t in complete), "scores": {}, "vs_base": {}, "seeds": {}, "replay": {}}

    md += ["## Scores (complete cells)", ""]
    cols = [(t, m) for t in FULL for m in METRICS[t]]
    md += ["| Model | " + " | ".join(f"{t} {m}" for t, m in cols) + " |", "|---|" + "---:|" * len(cols)]
    for model in MODELS:
        cells = []
        for t, m in cols:
            s = scores.get((model, t), {}).get(m)
            val = None if s is None else 100 * float(np.mean(list(s.values())))
            out["scores"].setdefault(model, {})[f"{t}:{m}"] = val
            cells.append("" if val is None else f"{val:.2f}")
        md.append(f"| {model} | " + " | ".join(cells) + " |")
    md.append("")

    md += ["## Each fine-tuned model minus the base", "", "| Model | Task | Metric | Difference |", "|---|---|---|---|"]
    for model in MODELS[1:]:
        for t, m in cols:
            if (model, t) in scores and ("own_base", t) in scores:
                r = compare(t, scores[(model, t)][m], scores[("own_base", t)][m], papers)
                out["vs_base"][f"{model}|{t}:{m}"] = r
                md.append(f"| {model} | {t} | {m} | {describe(r)} |")
    md.append("")

    md += ["## Across the three seeds (difference from the base)", "", "| Task | Metric | s42 | s43 | s44 | Mean | SD | Range |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for t, m in cols:
        diffs = [out["vs_base"].get(f"{s}|{t}:{m}", {}).get("difference") for s in SEEDS]
        if all(d is not None for d in diffs):
            entry = {"differences": dict(zip(SEEDS, diffs)), "mean": statistics.mean(diffs), "sd": statistics.stdev(diffs),
                     "range": max(diffs) - min(diffs)}
            pair = {}
            for i, a in enumerate(SEEDS):
                for b in SEEDS[i + 1:]:
                    pair[f"{a}-{b}"] = compare(t, scores[(a, t)][m], scores[(b, t)][m], papers)
            entry["pairwise"] = pair
            out["seeds"][f"{t}:{m}"] = entry
            md.append(f"| {t} | {m} | " + " | ".join(f"{d:+.2f}" for d in diffs) +
                      f" | {entry['mean']:+.2f} | {entry['sd']:.2f} | {entry['range']:.2f} |")
    md.append("")

    md += ["## Replay against the same-seed run (ft_replay - ft_s42)", "", "| Task | Metric | Difference | Seed range of the plain runs |",
           "|---|---|---|---:|"]
    for t, m in cols:
        if ("ft_replay", t) in scores and ("ft_s42", t) in scores:
            r = compare(t, scores[("ft_replay", t)][m], scores[("ft_s42", t)][m], papers)
            out["replay"][f"{t}:{m}"] = r
            rng = out["seeds"].get(f"{t}:{m}", {}).get("range")
            md.append(f"| {t} | {m} | {describe(r)} | {'' if rng is None else f'{rng:.2f}'} |")
    md.append("")
    out["share_of_loss_avoided"] = {}
    for key in ("gsm8k300:ai2", "ifeval541:strict", "euroifeval541:strict", "multinews200:score"):
        base_s, ft_s, rep_s = (out["scores"].get(x, {}).get(key) for x in ("own_base", "ft_s42", "ft_replay"))
        if None not in (base_s, ft_s, rep_s) and base_s != ft_s:
            out["share_of_loss_avoided"][key] = (rep_s - ft_s) / (base_s - ft_s)
    if out["share_of_loss_avoided"]:
        md += ["Share of the seed-42 loss avoided by replay: " + "; ".join(f"{k} {100 * v:.0f}%" for k, v in out["share_of_loss_avoided"].items()), ""]
    return out


def repeatability_section(md: list[str], scorer: Scorer) -> dict:
    """Re-runs under Ollama 0.40.21 against the archived runs (same builds, same prompts)."""
    new = defaultdict(dict)
    for r in load(BATTERY):
        if r["model_key"] in ("own_base", "ft_s42"):
            new[(r["model_key"], r["task"])][r["item_id"]] = r
    old = defaultdict(dict)
    for r in load(FT / "qasper_lfm3_rag_ft_predictions.jsonl"):
        who = "own_base" if r["arm"].startswith("own_base") else "ft_s42" if r["arm"].startswith("ft") else None
        if who and r["arm"].endswith("_full"):
            old[(who, "qasper200")][r["item_id"]] = r
        elif who and r["arm"].endswith("_retention"):
            old[(who, {"gsm8k": "gsm8k300", "ifeval": "ifeval541"}[r["benchmark"]])][r["item_id"]] = r
    for r in load(FT / "qasper_lfm3_followups_20261204.jsonl"):
        who = "own_base" if "own_base" in r["arm"] else "ft_s42"
        task = {"test": "qasper_test", "multinews": "multinews200", "euroifeval": "euroifeval541", "eummlu": "eummlu527"}.get(r["arm"].split("_")[0])
        if task and (task != "qasper_test" or r["arm"].endswith("_full")):
            old[(who, task)][r["item_id"]] = r
    out = {}
    md += ["## Repeatability: archived runs against the re-runs", "", "| Model | Task | Same response | Archived | Re-run |", "|---|---|---:|---:|---:|"]
    for key in sorted(new):
        if key in old and len(new[key]) == FULL[key[1]] and len(old[key]) == FULL[key[1]]:
            same = statistics.mean(float(old[key][i]["response"] == new[key][i]["response"]) for i in new[key])
            a = scorer.metrics(key[1], old[key])
            b = scorer.metrics(key[1], new[key])
            first = next(iter(a))
            out[f"{key[0]}:{key[1]}"] = {"same_response": same, "metric": first,
                                         "archived": 100 * float(np.mean(list(a[first].values()))),
                                         "rerun": 100 * float(np.mean(list(b[first].values())))}
            o = out[f"{key[0]}:{key[1]}"]
            md.append(f"| {key[0]} | {key[1]} {first} | {100 * same:.1f}% | {o['archived']:.2f} | {o['rerun']:.2f} |")
    md.append("")
    return out


def adapter_section(md: list[str]) -> dict:
    rows = load(ADAPTER)
    if not rows:
        return {}
    gold = gsm_gold()
    by = defaultdict(dict)
    for r in rows:
        by[(r["arm"], r["task"])][r["item_id"]] = r
    out: dict = {"scores": {}, "identity": {}, "latency": {}, "servers": []}
    md += ["## Adapter on demand (llama-server b12870, CUDA)", "", "| Arm | Task | n | Score | Median latency s | P90 latency s | Median prompt tok/s | Median decode tok/s |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (arm, task), v in sorted(by.items()):
        rs = list(v.values())
        if task == "gsm8k":
            sc = 100 * statistics.mean(verified(r["response"], gold[r["item_id"]]) for r in rs)
        else:
            sc = 100 * statistics.mean(r["score"] for r in rs)
        lat = sorted(r["latency_s"] for r in rs)
        entry = {"n": len(rs), "score": sc, "latency_median": statistics.median(lat),
                 "latency_p90": lat[min(len(lat) - 1, int(0.9 * len(lat)))],
                 "prompt_tps_median": statistics.median(r["prompt_per_second"] for r in rs if r["prompt_per_second"]),
                 "decode_tps_median": statistics.median(r["predicted_per_second"] for r in rs if r["predicted_per_second"]),
                 "empty": sum(not r["response"].strip() for r in rs), "capped": sum(r["stop_type"] == "limit" for r in rs)}
        out["scores"][f"{arm}:{task}"] = entry
        md.append(f"| {arm} | {task} | {entry['n']} | {sc:.2f} | {entry['latency_median']:.2f} | {entry['latency_p90']:.2f} | "
                  f"{entry['prompt_tps_median']:.0f} | {entry['decode_tps_median']:.0f} |")
    md.append("")
    for task in ("gsm8k", "ifeval"):
        a, b = by.get(("adapter_off_retention", task), {}), by.get(("base_retention", task), {})
        ids = sorted(set(a) & set(b))
        if ids:
            out["identity"][task] = {"n": len(ids), "same_raw": sum(a[i]["raw"] == b[i]["raw"] for i in ids)}
    a, b = by.get(("adapter_on_qasper", "qasper"), {}), by.get(("merged_qasper", "qasper"), {})
    ids = sorted(set(a) & set(b))
    if ids:
        out["identity"]["qasper_on_vs_merged"] = {"n": len(ids), "same_raw": sum(a[i]["raw"] == b[i]["raw"] for i in ids)}
    if out["identity"]:
        md += ["Identical raw responses: " + "; ".join(f"{k} {v['same_raw']}/{v['n']}" for k, v in out["identity"].items()), ""]
    # Latency of the same items: interleaved (scale switched on every request) against blocked.
    for task, blocked in (("qasper", "adapter_on_qasper"), ("gsm8k", "adapter_off_retention")):
        x, y = by.get(("interleaved", task), {}), by.get((blocked, task), {})
        ids = sorted(set(x) & set(y))
        if ids:
            d = [x[i]["latency_s"] - y[i]["latency_s"] for i in ids]
            out["latency"][f"interleaved-{blocked}:{task}"] = {"n": len(ids), "median_difference_s": statistics.median(d),
                                                               "mean_difference_s": statistics.mean(d)}
    for task, (x_arm, y_arm) in (("qasper", ("adapter_on_qasper", "merged_qasper")), ("gsm8k", ("adapter_off_retention", "base_retention")),
                                 ("ifeval", ("adapter_off_retention", "base_retention"))):
        x, y = by.get((x_arm, task), {}), by.get((y_arm, task), {})
        ids = sorted(set(x) & set(y))
        if ids:
            ratio = [x[i]["predicted_per_second"] / y[i]["predicted_per_second"] for i in ids
                     if x[i]["predicted_per_second"] and y[i]["predicted_per_second"] and x[i]["predicted_tokens"] >= 8]
            pratio = [x[i]["prompt_per_second"] / y[i]["prompt_per_second"] for i in ids if x[i]["prompt_per_second"] and y[i]["prompt_per_second"]]
            out["latency"][f"{x_arm}/{y_arm}:{task}"] = {"n": len(ids), "decode_speed_ratio_median": statistics.median(ratio) if ratio else None,
                                                         "prompt_speed_ratio_median": statistics.median(pratio) if pratio else None}
    if out["latency"]:
        md += ["| Comparison | n | Result |", "|---|---:|---|"]
        for k, v in out["latency"].items():
            rest = ", ".join(f"{a} {b:.3f}" for a, b in v.items() if a != "n" and b is not None)
            md.append(f"| {k} | {v['n']} | {rest} |")
        md.append("")
    for s in load(SERVERS):
        out["servers"].append({k: s.get(k) for k in ("server", "load_s", "gpu_idle_mib", "gpu_loaded_mib", "gpu_peak_mib",
                                                     "gpu_end_mib", "process_mib", "process_end_mib", "arms")})
    if out["servers"]:
        md += ["| Server | Load s | Loaded over idle MiB | Peak over idle MiB | Process MiB |", "|---|---:|---:|---:|---:|"]
        for s in out["servers"]:
            md.append(f"| {s['server']} | {s['load_s']:.1f} | {s['gpu_loaded_mib'] - s['gpu_idle_mib']:.0f} | "
                      f"{(s['gpu_peak_mib'] or 0) - s['gpu_idle_mib']:.0f} | {s['process_mib']} |")
        md.append("")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    md = ["# Robustness of the Qasper fine-tuning (protocol_robustness.json)", ""]
    execution_path = FT / "qasper_robustness_execution.json"
    execution = json.loads(execution_path.read_text(encoding="utf-8")) if execution_path.exists() else None
    if execution:
        md += [f"Battery execution: {execution['parallel_requests']} concurrent request(s) per model, "
               "with the same server condition for all five models. The runtime condition and pilot "
               "are recorded in qasper_robustness_execution.json. Archived serial comparisons below "
               "are descriptive; concurrent-request latencies are not isolated-request latencies.", ""]
    scorer = Scorer()
    summary = {"execution": execution, "training": training_section(md), "battery": battery_section(md, scorer),
               "repeatability": repeatability_section(md, scorer), "adapter_runtime": adapter_section(md)}
    OUT_JSON.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    OUT_MD.write_bytes(("\n".join(md) + "\n").encode("utf-8"))
    print("\n".join(md))


if __name__ == "__main__":
    main()
