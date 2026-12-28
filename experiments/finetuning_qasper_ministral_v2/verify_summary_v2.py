"""Verify the Ministral 3 3B v2 Qasper fine-tuning summary against the archived battery log.

Runs completely offline from results/finetuning_qasper_ministral_v2/ without touching ~/.cache/ or calling Ollama.

    python experiments/finetuning_qasper_ministral_v2/verify_summary_v2.py
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "results/finetuning_qasper_ministral_v2"
BATTERY = REPORTS / "qasper_ministral3_v2_battery.jsonl"
SUMMARY = REPORTS / "qasper_ministral3_v2_summary.json"
INPUTS = REPORTS / "v2_full_inputs.json"
TRAIN_FT = REPORTS / "train_record_ft.json"
TRAIN_REPLAY = REPORTS / "train_record_replay.json"
MANIFEST = ROOT / "results/finetuning_qasper_ministral/ministral_replay_manifest.json"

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
    for p in (BATTERY, SUMMARY, INPUTS, TRAIN_FT, TRAIN_REPLAY, MANIFEST):
        if not p.exists():
            raise SystemExit(f"Missing required Ministral v2 artifact: {p}")

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    inputs = json.loads(INPUTS.read_text(encoding="utf-8"))
    train_ft = json.loads(TRAIN_FT.read_text(encoding="utf-8"))
    train_rep = json.loads(TRAIN_REPLAY.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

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

    errors = {
        model: sum(bool(row.get("error")) for task in FULL for row in by[model, task].values())
        for model in MODELS
    }
    print(f"[OK]   Generation errors across all 11,280 records: {errors}")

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

            if task in ("qasper200", "qasper_test", "multinews200"):
                mean_sc = 100.0 * statistics.mean(r["score"] for r in rows.values())
                assert abs(mean_sc - summary["scores"][model][f"{task}:score"]) < 1e-6
            elif task == "ifeval541":
                strict = 100.0 * statistics.mean(r["score"] for r in rows.values())
                loose = 100.0 * statistics.mean(r["prompt_loose"] for r in rows.values())
                assert abs(strict - summary["scores"][model]["ifeval541:strict"]) < 1e-6
                assert abs(loose - summary["scores"][model]["ifeval541:loose"]) < 1e-6

    assert inputs["examples"]["train_full"] == 2294 and inputs["examples"]["val_full"] == 299
    assert manifest["examples"] == 2294
    assert train_ft["trainable_params"] == 24707072
    assert train_rep["trainable_params"] == 24707072

    sc = summary["scores"]
    expected_table = {
        "own_base": (41.00, 46.11, 84.67, 56.38, 19.02, 47.87, 61.86),
        "ft": (49.25, 60.48, 80.33, 44.55, 26.75, 40.48, 41.37),
        "ft_replay": (49.84, 60.64, 85.67, 58.60, 19.96, 47.13, 64.52),
    }
    cols = [
        "qasper200:score", "qasper_test:score", "gsm8k300:ai2", "ifeval541:strict",
        "multinews200:score", "euroifeval541:strict", "eummlu527:exact",
    ]
    for model, exp_vals in expected_table.items():
        got = tuple(round(sc[model][c], 2) for c in cols)
        assert got == exp_vals, f"{model} summary mismatch: got {got}, expected {exp_vals}"

    print(
        f"[OK]   Ministral 3 3B v2 battery intact ({total_rows} records across 21 cells); "
        f"all summary scores, lengths and training invariants verified."
    )


if __name__ == "__main__":
    main()
