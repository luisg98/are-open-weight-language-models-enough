"""Holm adjustment of the LFM3-1.7B retention tests, seed 42, with the family used for Ministral 3 3B.

The family and the scorers are those of finetuning_qasper_ministral_v2/secondary_holm_v2.py: seven tasks and three
contrasts (Qasper-only - base, replay - base, replay - Qasper-only), without the Qasper-only gain on LongBench
Qasper, which is the primary test. The p values come from qasper_lfm3_robustness_summary.json, except those of
MultiNews, which use the same item-level sign-flip permutation (10,000 draws, seed 42). Added after the results
were known.

    python experiments/finetuning_qasper/18_secondary_holm.py
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "results/finetuning_qasper"
SUMMARY = FT / "qasper_lfm3_robustness_summary.json"
BATTERY = FT / "qasper_lfm3_robustness_20261210.jsonl"
OUT = FT / "qasper_lfm3_secondary_holm.json"
CONTRASTS = {
    "ft - own_base": ("vs_base", "ft_s42|{}", "ft_s42", "own_base"),
    "ft_replay - own_base": ("vs_base", "ft_replay|{}", "ft_replay", "own_base"),
    "ft_replay - ft": ("replay", "{}", "ft_replay", "ft_s42"),
}

spec = importlib.util.spec_from_file_location(
    "secondary_holm_v2", ROOT / "experiments/finetuning_qasper_ministral_v2/secondary_holm_v2.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)


def multinews_scores() -> dict[str, dict[str, float]]:
    scores: dict[str, dict[str, float]] = {k: {} for k in ("own_base", "ft_s42", "ft_replay")}
    with BATTERY.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["task"] == "multinews200" and r["model_key"] in scores:
                scores[r["model_key"]][r["item_id"]] = float(r["score"])
    if any(len(v) != 200 for v in scores.values()):
        raise SystemExit("The LFM3 battery does not hold three complete MultiNews cells")
    return scores


def main() -> None:
    battery = json.loads(SUMMARY.read_text(encoding="utf-8"))["battery"]
    multinews = multinews_scores()
    tests = []
    for contrast, (section, pattern, a, b) in CONTRASTS.items():
        for task in v2.TASKS:
            if contrast == "ft - own_base" and task == "qasper200:score":
                continue
            r = battery[section][pattern.format(task)]
            if task == "multinews200:score":
                difference, p = v2.sign_flip(multinews[a], multinews[b])
                if abs(difference - r["difference"]) > 1e-9:
                    raise SystemExit(f"{contrast} on MultiNews does not match the summary")
            else:
                difference, p = r["difference"], r["p"]
            tests.append({"contrast": contrast, "task": task, "difference": difference, "p": p})
    if len(tests) != 20:
        raise SystemExit(f"Expected 20 secondary tests, found {len(tests)}")
    for t, q in zip(tests, v2.holm([t["p"] for t in tests])):
        t["p_holm_all20"] = q
    primary = battery["vs_base"]["ft_s42|qasper200:score"]
    report = {
        "study": "finetuning_qasper, LFM3-1.7B, seed 42",
        "analysis": "Post-hoc Holm adjustment of 20 secondary tests, same family as the Ministral 3 3B v2 battery",
        "primary_test_not_in_family": {"contrast": "ft - own_base", "task": "qasper200:score",
                                       "difference": primary["difference"], "ci95": primary["ci95"], "p": primary["p"]},
        "multinews_draws": v2.DRAWS, "multinews_seed": v2.SEED, "tests": tests,
    }
    OUT.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    for t in tests:
        print(f"{t['contrast']:22s} {t['task']:22s} {t['difference']:+8.2f} {t['p']:10.3g} {t['p_holm_all20']:10.3g}")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
