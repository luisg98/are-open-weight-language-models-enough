"""Paired difference between AMALIA and Qwen3-4B-Instruct-2507 on European IFEval PT.

For the archived third-party AMALIA run, with its default system prompt and with an empty one, and for the
two official-weight builds, reports the difference in strict prompt accuracy against Qwen3-4B, which ran
with an empty system prompt. Each difference has its 95% interval (paired bootstrap over the 541 prompts,
10,000 draws, seed 42) and an exact McNemar p value. The comparison was not pre-specified.
Scoring is that of sensitivity.py (vendored scorer, py3langid fallback). Offline and deterministic:

    python experiments/rq2_portuguese/european_ifeval_pt/paired_difference.py
"""
from __future__ import annotations

import importlib.util
import json
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("ife_sensitivity", HERE / "sensitivity.py")
sens = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sens)

ARCHIVED = ROOT / "results/rq2_portuguese/european_ifeval_pt/european_ifeval_pt_full541_predictions.jsonl"
OFFICIAL = ROOT / "results/rq2_portuguese/european_ifeval_pt/amalia_official_20261203_predictions.jsonl"
OUT = ROOT / "results/rq2_portuguese/european_ifeval_pt/paired_difference.json"
REFERENCE = "qwen3_4b_inst"
CONFIGS = ["amalia_dpo_hf_sys", "amalia", "amalia_official_q4_hf_sys", "amalia_official_q8_hf_sys"]  # "amalia" = empty system prompt


def mcnemar(won: int, lost: int) -> float:
    n, k = won + lost, min(won, lost)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    sens.use_fallback_detector()
    inputs = []
    for line in (ROOT / "data/european_ifeval_pt/data/pt.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ex = json.loads(line)
            inputs.append(sens.evaluation_main.InputExample(key=ex["key"], instruction_id_list=ex["instruction_id_list"],
                                                            prompt=ex["prompt"], kwargs=ex["kwargs"]))
    responses: dict[str, dict] = {}
    for path, field in ((ARCHIVED, "model_key"), (OFFICIAL, "config")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                responses.setdefault(r[field], {})[r["key"]] = r.get("response") or ""
    keys = [ex.key for ex in inputs]

    def passed(config: str) -> np.ndarray:
        text = {ex.prompt: responses[config][ex.key] for ex in inputs}
        return np.array([float(sens.evaluation_main.test_instruction_following_strict(ex, text).follow_all_instructions)
                         for ex in inputs])

    ref = passed(REFERENCE)
    draws = np.random.default_rng(42).integers(0, len(keys), size=(10000, len(keys)))
    report = {"reference": REFERENCE, "n": len(keys), "draws": 10000, "seed": 42, "comparisons": {}}
    for config in CONFIGS:
        diff = passed(config) - ref
        boot = 100 * diff[draws].mean(axis=1)
        lo95, hi95 = np.quantile(boot, [0.025, 0.975])
        row = {"difference": 100 * float(diff.mean()), "ci95": [float(lo95), float(hi95)],
               "only_amalia_passed": int((diff > 0).sum()), "only_reference_passed": int((diff < 0).sum())}
        row["mcnemar_p"] = mcnemar(row["only_amalia_passed"], row["only_reference_passed"])
        report["comparisons"][config] = row
        print(f"{config} - {REFERENCE}: {row['difference']:+.2f} points, 95% interval {lo95:+.2f} to {hi95:+.2f}, "
              f"McNemar p {row['mcnemar_p']:.3g}")
    OUT.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
