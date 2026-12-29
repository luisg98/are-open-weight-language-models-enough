"""Verify the repeated replay battery and generate the dissertation's seed table.

Three series: LFM3-1.7B trained with replay and on Qasper alone, and Ministral 3 3B trained with replay.

Uses the archived item-level results and the original robustness scorer.
Run with Python, without inference or the model cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import runpy
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
EXTENSION = RESULTS / "finetuning_qasper_replay_seeds"
LFM = EXTENSION / "lfm3_evaluation"
MINISTRAL = EXTENSION / "ministral_rebuilt"
TABLE = ROOT / "thesis_tables/ReplaySeeds.tex"
OLD_LFM = RESULTS / "finetuning_qasper"
OLD_MINISTRAL = RESULTS / "finetuning_qasper_ministral_v2"
METRICS = (
    ("qasper200:score", "LongBench Qasper"),
    ("qasper_test:score", "Qasper test split"),
    ("gsm8k300:ai2", "GSM8K, numerical"),
    ("gsm8k300:strict", "GSM8K, strict cue"),
    ("ifeval541:strict", "IFEval, strict"),
    ("ifeval541:loose", "IFEval, loose"),
    ("euroifeval541:strict", "European IFEval PT"),
    ("multinews200:score", "MultiNews"),
    ("eummlu527:exact", "EU-MMLU, exact"),
    ("eummlu527:first_char", "EU-MMLU, first char."),
)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    assert a.keys() == b.keys(), (a.keys(), b.keys())
    assert all(math.isclose(a[k], b[k], rel_tol=0, abs_tol=1e-8) for k in a), (a, b)


def index(records):
    by_task = defaultdict(dict)
    for record in records:
        cell = by_task[record["task"]]
        assert record["item_id"] not in cell, ("Duplicate record", record["item_id"])
        cell[record["item_id"]] = record
    return by_task


def score(scorer, counts, records, historical):
    by_task = index(records)
    assert by_task.keys() == counts.keys()
    result = {}
    for task, count in counts.items():
        cell = by_task[task]
        assert len(cell) == count and cell.keys() == historical[task].keys(), ("Item mismatch", task)
        for metric, values in scorer.metrics(task, cell).items():
            assert values.keys() == cell.keys()
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in values.values())
            result[f"{task}:{metric}"] = 100 * statistics.mean(values.values())
    return result


def summarize(values):
    return dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values),
                minimum=min(values), maximum=max(values))


def verify():
    analysis = runpy.run_path(str(ROOT / "experiments/finetuning_qasper/16_analyze_robustness.py"))
    scorer, counts = analysis["Scorer"](), analysis["FULL"]
    historical = {
        "lfm3": OLD_LFM / "qasper_lfm3_robustness_20261210.jsonl",
        "ministral": OLD_MINISTRAL / "qasper_ministral3_v2_battery.jsonl",
    }
    references = {m: index(r for r in rows(p) if r["model_key"] == "ft_replay")
                  for m, p in historical.items()}
    for task in counts:
        assert references["lfm3"][task].keys() == references["ministral"][task].keys()
    lfm_summary = read(LFM / "summary.json")
    lfm_protocol = read(LFM / "execution.json")
    assert lfm_summary["ollama"] == lfm_protocol["ollama"] == "0.40.22"
    assert lfm_summary["historical_ollama"] == lfm_protocol["historical_ollama"] == "0.40.21"
    original_scores = score(scorer, counts,
                            [r for cell in references["lfm3"].values() for r in cell.values()], references["lfm3"])
    close(original_scores, lfm_summary["historical_seed_42"])
    lfm_rows, lfm_runs = rows(LFM / "battery.jsonl"), rows(LFM / "runs.jsonl")
    assert len(lfm_rows) == 2 * sum(counts.values())
    lfm_scores, ministral_scores = {}, {}
    original_lfm_hashes = read(EXTENSION / "protocol.json")["inputs"]["lfm3"]
    frozen_lfm_hashes = {k.replace("\\", "/").split("/")[-1]: v for k, v in original_lfm_hashes.items()}
    assert frozen_lfm_hashes == lfm_protocol["training_input_sha256"]
    for seed in (43, 44):
        key = f"replay_s{seed}"
        run = read(EXTENSION / "train_records" / f"lfm3_{key}.json")
        export = read(LFM / f"export_s{seed}.json")
        assert run["seed"] == seed and run["steps"] == 574 and run["replay"]
        assert run["train_examples"] == 4588 and run["val_examples"] == 299
        assert run["input_sha256"] == frozen_lfm_hashes
        assert run["selected"]["val_loss"] == min(c["val_loss"] for c in run["history"])
        assert export["adapter_sha256"] == lfm_protocol["adapters"][str(seed)]["sha256"]
        records = [r for r in lfm_rows if r["model_key"] == key]
        assert all(r["parallel_requests"] == 1 and r["model"] == export["tag"] for r in records)
        runs = [r for r in lfm_runs if r["model"] == export["tag"]]
        assert {r["arm"] for r in runs} == {f"{key}:{task}" for task in counts}
        assert all(r["ollama"] == lfm_protocol["ollama"] and r["digest"] == export["ollama_digest"]
                   and r["parallel_requests"] == 1 for r in runs)
        values = score(scorer, counts, records, references["lfm3"])
        close(values, lfm_summary["new_seeds"][key]["scores"])
        close(values, read(LFM / f"{key}_scores.json")["scores"])
        assert sum(bool(r["error"]) for r in records) == lfm_summary["new_seeds"][key]["errors"]
        lfm_scores[seed] = values
    mini_protocol, mini_summary = read(MINISTRAL / "protocol.json"), read(MINISTRAL / "summary.json")
    assert mini_summary["seeds"] == mini_protocol["training_seeds"] == [42, 43, 44]
    assert mini_protocol["original_replay_sha256"] == read(
        RESULTS / "finetuning_qasper_ministral/ministral_replay_manifest.json")["sha256"]["replay.jsonl"]
    assert mini_protocol["input_sha256"]["work_ministral/replay.jsonl"] != mini_protocol["original_replay_sha256"]
    original_full = read(OLD_MINISTRAL / "v2_full_inputs.json")["sha256"]
    assert all(mini_protocol["input_sha256"][f"work_ministral_v2/{file}"] == digest
               for file, digest in original_full.items())
    for seed in (42, 43, 44):
        folder = MINISTRAL / f"seed_{seed}"
        train, scores, selection = (read(folder / name) for name in ("training.json", "scores.json", "selection.json"))
        assert train["args"]["seed"] == scores["seed"] == seed and train["args"]["replay"]
        assert train["steps"] == 144 and train["train_qasper_examples"] == train["train_replay_examples"] == 2294
        assert train["val_examples"] == 299 and train["input_sha256"] == mini_protocol["input_sha256"]
        assert selection["selected"] == scores["selected"]
        for candidate in selection["candidates"]:
            val = rows(folder / f"validation_{candidate['step']}.jsonl")
            assert len(val) == len({r["question_id"] for r in val}) == 299
            assert not any(r["error"] for r in val)
            assert math.isclose(100 * statistics.mean(r["score"] for r in val), candidate["val_f1"], abs_tol=1e-8)
            assert sum("unanswerable" in r["response"].lower() for r in val) == candidate["pred_unanswerable"]
            assert sum(r["gold_unanswerable"] for r in val) == candidate["gold_unanswerable"]
        selected = max(selection["candidates"], key=lambda c: (c["val_f1"],
                       -abs(c["pred_unanswerable"] - c["gold_unanswerable"]), -c["step"]))
        assert selected == scores["selected"]
        records, runs = rows(folder / "battery.jsonl"), rows(folder / "runs.jsonl")
        assert sha256(folder / "battery.jsonl") == scores["battery_sha256"]
        assert all(r["model"] == selected["tag"] and r["parallel_requests"] == 4 for r in records)
        assert {r["arm"] for r in runs} == {f"ft_replay:{task}" for task in counts}
        assert all(r["ollama"] == mini_protocol["ollama"] and r["digest"] == selected["digest"]
                   and r["parallel_requests"] == 4 for r in runs)
        values = score(scorer, counts, records, references["ministral"])
        close(values, scores["scores"])
        assert sum(bool(r["error"]) for r in records) == scores["errors"] == mini_summary["errors"][str(seed)]
        ministral_scores[seed] = values
    for metric, _ in METRICS:
        lfm = summarize([v[metric] for v in lfm_scores.values()])
        mini = summarize([v[metric] for v in ministral_scores.values()])
        close(lfm, lfm_summary["seed_43_44_statistics"][metric])
        expected = mini_summary["metrics"][metric]
        close(mini, {k: expected[k] for k in mini})
        close({str(s): v[metric] for s, v in ministral_scores.items()}, expected["by_seed"])
    print(f"Verified five replay runs, {5 * sum(counts.values()):,} responses, matched item IDs, "
          "training records, validation selection and all seed statistics.")
    # Qasper-only builds of LFM3, from the battery of the robustness study.
    battery, archived = rows(historical["lfm3"]), read(OLD_LFM / "qasper_lfm3_robustness_summary.json")["battery"]["scores"]
    alone = {}
    for seed in (42, 43, 44):
        alone[seed] = score(scorer, counts, [r for r in battery if r["model_key"] == f"ft_s{seed}"], references["lfm3"])
        close(alone[seed], archived[f"ft_s{seed}"])
    # Attempts behind Ministral's second replay set, which the note gives.
    assert "1147 examples from each source but required 1278 GSM8K and 1365 No Robots attempts" in mini_protocol["reason"]
    return {42: original_scores, **lfm_scores}, ministral_scores, alone


def render(lfm, mini, alone):
    lines = [
        "% LFM3 seed 42 comes from the original replay run; the other seeds come from the repeat study.",
        r"\begin{table}[H]",
        r"\centering\singlespacing\footnotesize\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{@{}l" + "c" * 14 + "@{}}",  # an empty column between two series
        r"\toprule",
        " & " + " & & ".join(rf"\tblspan{{4}}{{\thsub{{{model}}}{{{training}}}}}" for model, training in (
            ("LFM3-1.7B", "with replay"), ("LFM3-1.7B", "Qasper alone"), ("Ministral 3 3B", "with replay"))) + r" \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){7-10}\cmidrule(lr){12-15}",
        r"\rowcolor{tblhead}\textbf{Metric} & " + " & & ".join(3 * [r"\textbf{42} & \textbf{43} & \textbf{44} & \thsub{Mean}{$\pm$ SD}"]) + r" \\",
        r"\midrule",
    ]
    for key, label in METRICS:
        blocks = []
        for series in (lfm, alone, mini):
            values = [v[key] for v in series.values()]
            stat = summarize(values)
            blocks.append(" & ".join([*(f"{v:.1f}" for v in values), "$" + f"{stat['mean']:.1f}\\pm{stat['sample_sd']:.1f}" + "$"]))
        lines.append(label + " & " + " & & ".join(blocks) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\vspace{2pt}",
        r"\begin{minipage}{\linewidth}\scriptsize",
        r"Units as in Table~\ref{tab:ft-retention-joint}. 42--44 are training seeds, and SD is the sample standard deviation. Ministral used its second replay set, kept from 1278 GSM8K and 1365 \texttt{no\_robots} attempts (the first is not archived), and trained on Qasper alone only with seed 42.",
        r"\end{minipage}",
        r"\caption{Scores across three training seeds.}",
        r"\label{tab:replay-seeds}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    table = render(*verify())
    if args.verify_only:
        assert TABLE.read_text(encoding="utf-8") == table, "Replay table differs from archived scores"
    else:
        TABLE.write_bytes(table.encode("utf-8"))
    print(f"Verified {TABLE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
