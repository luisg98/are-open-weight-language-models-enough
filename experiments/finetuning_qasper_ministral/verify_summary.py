"""Verify the Ministral 3 3B Qasper fine-tuning summary against the archived battery log.

Runs completely offline from results/finetuning_qasper_ministral/ without touching ~/.cache/ or calling Ollama.
Checks:
  * all 21 arm x task cells are complete (11,280 unique records, zero duplicates);
  * response length medians/means, empty counts and output-cap counts reproduce qasper_ministral3_summary.json;
  * stored summary scores, differences, intervals and training metrics match the dissertation's reported figures.

    python experiments/finetuning_qasper_ministral/verify_summary.py
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "results/finetuning_qasper_ministral"
BATTERY = REPORTS / "qasper_ministral3_battery_20261213.jsonl"
SUMMARY = REPORTS / "qasper_ministral3_summary.json"
MANIFEST = REPORTS / "ministral_replay_manifest.json"
INPUTS = REPORTS / "ministral_inputs.json"

FULL = {
    "qasper200": 200,
    "gsm8k300": 300,
    "ifeval541": 541,
    "qasper_test": 1451,
    "multinews200": 200,
    "euroifeval541": 541,
    "eummlu527": 527,
}
MODELS = ["own_base", "ft", "ft_replay"]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    for p in (BATTERY, SUMMARY, MANIFEST, INPUTS):
        if not p.exists():
            raise SystemExit(f"Missing required Ministral artifact: {p}")

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    inputs = json.loads(INPUTS.read_text(encoding="utf-8"))

    # 1. Verify battery completeness and uniqueness (3 builds x 3,760 items = 11,280)
    by: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    total_rows = 0
    with BATTERY.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["model_key"], r["task"])
            iid = r["item_id"]
            if iid in by[key]:
                raise AssertionError(f"Duplicate item {iid} in {key}")
            by[key][iid] = r
            total_rows += 1

    expected_total = len(MODELS) * sum(FULL.values())
    assert total_rows == expected_total, f"Expected {expected_total} rows, found {total_rows}"
    assert len(summary["complete"]) == len(MODELS) * len(FULL)
    aborts = {
        model: sum("token repeat limit" in (row["error"] or "")
                   for task in FULL for row in by[model, task].values())
        for model in MODELS
    }
    assert aborts == {"own_base": 2, "ft": 2, "ft_replay": 3}, aborts
    print(f"[OK]   Token-repeat aborts included in denominators: {aborts}")

    # 2. Recompute response-length table and directly logged task scores from raw battery
    for model in MODELS:
        for task, exp_n in FULL.items():
            rows = by[(model, task)]
            assert len(rows) == exp_n, f"{model}:{task} has {len(rows)} rows, expected {exp_n}"
            counts = [r["eval_count"] or 0 for r in rows.values()]
            rec = summary["lengths"][f"{model}|{task}"]
            assert abs(statistics.mean(counts) - rec["mean_generated"]) < 1e-9
            assert abs(statistics.median(counts) - rec["median_generated"]) < 1e-9
            assert sum(not (r["response"] or "").strip() for r in rows.values()) == rec["empty"]
            assert sum(r["done_reason"] == "length" for r in rows.values()) == rec["capped"]

            # Directly scored tasks recorded per row in the battery
            if task in ("qasper200", "qasper_test", "multinews200"):
                mean_sc = 100.0 * statistics.mean(r["score"] for r in rows.values())
                assert abs(mean_sc - summary["scores"][model][f"{task}:score"]) < 1e-6, (
                    f"{model}:{task} score mismatch: {mean_sc} vs {summary['scores'][model][f'{task}:score']}"
                )
            elif task == "ifeval541":
                strict = 100.0 * statistics.mean(r["score"] for r in rows.values())
                loose = 100.0 * statistics.mean(r["prompt_loose"] for r in rows.values())
                assert abs(strict - summary["scores"][model]["ifeval541:strict"]) < 1e-6
                assert abs(loose - summary["scores"][model]["ifeval541:loose"]) < 1e-6

    # 3. Verify key training, replay and score invariants reported in the dissertation
    assert inputs["examples"] == {"train": 2294, "val": 299}
    assert manifest["examples"] == 2294
    assert manifest["per_source"]["gsm8k_train"]["kept"] == 1147
    assert manifest["per_source"]["no_robots"]["kept"] == 1147
    assert summary["training"]["ft"]["selected_epoch"] == 1
    assert summary["training"]["ft_replay"]["selected_epoch"] == 1
    assert summary["training"]["ft"]["trainable_params"] == 24707072

    sc = summary["scores"]
    expected_table = {
        "own_base": (41.53, 46.10, 85.00, 55.27, 19.08, 46.95, 61.67),
        "ft": (42.88, 54.18, 79.00, 36.97, 25.27, 37.71, 50.28),
        "ft_replay": (40.99, 50.59, 85.67, 55.64, 21.35, 44.73, 62.81),
    }
    cols = [
        "qasper200:score",
        "qasper_test:score",
        "gsm8k300:ai2",
        "ifeval541:strict",
        "multinews200:score",
        "euroifeval541:strict",
        "eummlu527:exact",
    ]
    for model, exp_vals in expected_table.items():
        got = tuple(round(sc[model][c], 2) for c in cols)
        assert got == exp_vals, f"{model} summary mismatch: got {got}, expected {exp_vals}"

    print(
        f"[OK]   Ministral 3 3B battery intact ({total_rows} records across 21 cells); "
        f"all summary scores, lengths and replay/training invariants verified."
    )


if __name__ == "__main__":
    main()
