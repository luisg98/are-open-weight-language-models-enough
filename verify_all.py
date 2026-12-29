"""Run every offline check of the repository: recompute the results from the archived answers and compare.

    python download_data.py          # once: the public datasets
    python verify_all.py             # all checks, about a minute, no GPU and no model
    python verify_all.py exams       # only the checks whose topic or script contains "exams"
    python verify_all.py --list      # the checks and the files that each one recomputes

Each script reads the archived per-item answers in results/ and writes its result file again. This program keeps a
copy of the stored file, compares the new one with it (numbers to a relative tolerance of 1e-9, text exactly),
and puts the stored file back. A check reports:

    OK       the script finished, and its result files equal the stored ones
    DIFF     a recomputed value differs from the stored one (the first differences are listed)
    FAIL     the script stopped with an error (its last lines are printed)
    SKIP     a dataset is missing, or a part needs a source that cannot be redistributed
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LAPTOP = "experiments/rq1_local_matrix/"
PORTUGUESE = "experiments/rq2_portuguese/"
QASPER = "experiments/finetuning_qasper"
PUBLISHED = "published_evidence/scripts/"
R1 = "results/rq1_local_matrix/"
R2 = "results/rq2_portuguese/"
EXAMS = "data/external/national_exams_pt/test.jsonl"
NLTK = "data/external/nltk_data/tokenizers/punkt_tab/english/collocations.tab"

# wave (a check may read what an earlier wave wrote), topic, script, files that it recomputes, dataset that it needs
CHECKS = [
    (1, "laptop matrix", LAPTOP + "analyze_matrix.py", [R1 + "matrix_analysis_10models.json"], None),
    (1, "laptop matrix", LAPTOP + "gsm8k_ai2_audit.py", [R1 + "gsm8k_ai2_verifier_20261208.json"], None),
    (1, "laptop matrix", LAPTOP + "length_score_correlation.py", [], None),
    (1, "laptop matrix", LAPTOP + "qasper_paper_mde.py", [R1 + "qasper_paper_mde_20261210.json"], None),
    (1, "laptop matrix", LAPTOP + "paired_tests_paper_level.py", [R1 + "paired_tests_paper_level.json"], None),
    (1, "laptop matrix", LAPTOP + "laptop_gsm8k_nostop.py", [R1 + "laptop_gsm8k_nostop_20261229/summary.json"], None),
    (2, "laptop matrix", LAPTOP + "analyze_amalia_extension.py", [R1 + "matrix_analysis_amalia.json"], None),
    (2, "laptop matrix", LAPTOP + "gsm8k_ai2_effects.py", [R1 + "gsm8k_ai2_effects_20261208.json"], None),
    (2, "laptop matrix", LAPTOP + "size_quality_uncertainty.py", [R1 + "size_quality_uncertainty_20261209.json"], None),
    (2, "laptop matrix", LAPTOP + "time_budgets.py", [R1 + "time_budgets.json"], None),
    (2, "laptop matrix", LAPTOP + "gsm8k_nostop_effects.py", [R1 + "laptop_gsm8k_nostop_20261229/effects.json"], None),
    (1, "desktop matrix", LAPTOP + "analyze_desktop_humaneval.py", [R1 + "rtx_humaneval_20261228/analysis.json"], None),
    (1, "desktop matrix", LAPTOP + "desktop_execution_cost.py", [R1 + "desktop_execution_cost_20261210.json"], None),
    (1, "optimized engine", LAPTOP + "strata/analyze.py", [R1 + "strata_20261218/analysis.json"], None),
    (1, "optimized engine", LAPTOP + "strata/decode_rate.py", [R1 + "strata_20261218/posthoc_decode_rate.json"], None),
    (1, "optimized engine", LAPTOP + "strata/second_pass.py", [R1 + "strata_20261218/posthoc_second_pass.json"], None),
    (1, "document tasks", "experiments/document_tasks/analyze.py", ["results/document_tasks/analysis.json"], None),
    (1, "document tasks", "experiments/document_tasks/label_echo.py", ["results/document_tasks/posthoc_label_echo.json"], None),
    (1, "document tasks", "experiments/document_tasks/abstentions.py", ["results/document_tasks/posthoc_abstentions.json"], None),
    (1, "national exams", PORTUGUESE + "national_exams/analyze.py", [R2 + "national_exams/analysis.json"], EXAMS),
    (2, "national exams", PORTUGUESE + "national_exams/write_tables.py",
     [f"thesis_tables/{t}.tex" for t in ("PTPTCurrent", "PTPTCost", "PTPTOperational", "PTPTDesign")], EXAMS),
    (1, "national exams", PORTUGUESE + "national_exams/text_defects.py", [R2 + "national_exams/text_defects.json"], EXAMS),
    (1, "national exams", PORTUGUESE + "national_exams/check_dataset.py", [R2 + "national_exams/dataset_checks.json"], EXAMS),
    (1, "eu-mmlu", PORTUGUESE + "eu_mmlu/combine_527.py", [], None),
    (1, "eu-mmlu", PORTUGUESE + "eu_mmlu/paired_tests.py", [], None),
    (1, "european ifeval", PORTUGUESE + "european_ifeval_pt/paired_difference.py", [R2 + "european_ifeval_pt/paired_difference.json"], NLTK),
    (1, "european ifeval", PORTUGUESE + "european_ifeval_pt/sensitivity.py", [R2 + "european_ifeval_pt/european_ifeval_pt_sensitivity.json"], NLTK),
    (1, "domain fine-tunes, exams", PORTUGUESE + "domain_fine_tunes/analyze.py",
     [R2 + "domain_fine_tunes/summary.json", "thesis_tables/DomainPairs.tex"], EXAMS),
    (1, "phones, exams", "experiments/rq4_on_device/analyze.py",
     ["results/rq4_on_device/analysis.json", "thesis_tables/Mobile2000.tex", "thesis_tables/Mobile2000Format.tex"], EXAMS),
    (1, "device comparison, exams", "experiments/device_comparison/analyze.py",
     ["results/device_comparison/summary.json", "thesis_tables/DevicePairs2000.tex"], EXAMS),
    (1, "fine-tuning LFM3", QASPER + "/06_verify_archived.py", ["results/finetuning_qasper/qasper_lfm3_paper_contrasts.json"], None),
    (1, "fine-tuning LFM3", QASPER + "/16_analyze_robustness.py", ["results/finetuning_qasper/qasper_lfm3_robustness_summary.json"], NLTK),
    (1, "fine-tuning LFM3", QASPER + "/17_precision_recall.py", ["results/finetuning_qasper/qasper_precision_recall.json"], None),
    (2, "fine-tuning LFM3", QASPER + "/18_secondary_holm.py", ["results/finetuning_qasper/qasper_lfm3_secondary_holm.json"], None),
    (1, "fine-tuning LFM3", QASPER + "/19_rerun_base_gsm8k.py", ["results/finetuning_qasper/qasper_lfm3_base_gsm8k_nostop_20261229_summary.json"], NLTK),
    (1, "fine-tuning LFM3", "experiments/finetuning_controls/summarize_controls.py", ["results/finetuning_controls/controls.json"], NLTK),
    (1, "fine-tuning LFM3", "experiments/finetuning_controls/summarize_followups.py", ["results/finetuning_controls/followups.json"], NLTK),
    (1, "fine-tuning, unused papers", QASPER + "_fresh/03_analyze.py", ["results/finetuning_qasper_fresh/summary.json"], None),
    (1, "fine-tuning Ministral", QASPER + "_ministral/06_analyze.py", ["results/finetuning_qasper_ministral/qasper_ministral3_summary.json"], NLTK),
    (2, "fine-tuning Ministral", QASPER + "_ministral/verify_summary.py", [], None),
    (2, "fine-tuning Ministral", QASPER + "_ministral/secondary_holm.py", ["results/finetuning_qasper_ministral/qasper_ministral3_secondary_holm.json"], None),
    (1, "fine-tuning Ministral", QASPER + "_ministral_v2/06_analyze_v2.py", ["results/finetuning_qasper_ministral_v2/qasper_ministral3_v2_summary.json"], NLTK),
    (2, "fine-tuning Ministral", QASPER + "_ministral_v2/verify_summary_v2.py", [], None),
    (2, "fine-tuning Ministral", QASPER + "_ministral_v2/secondary_holm_v2.py", ["results/finetuning_qasper_ministral_v2/qasper_ministral3_v2_secondary_holm.json"], None),
    (1, "fine-tuning, replay", "experiments/thesis_tables/replay_retention_intervals.py", ["results/finetuning_qasper/replay_retention_intervals.json"], NLTK),
    (2, "fine-tuning, replay", "experiments/thesis_tables/write_replay_seed_table.py", ["thesis_tables/ReplaySeeds.tex"], NLTK),
    (3, "fine-tuning, appendix tables", "experiments/thesis_tables/write_ft_appendix_tables.py",
     [f"thesis_tables/{t}.tex" for t in ("FTScores", "FTChanges", "FTControls")], None),
    (2, "european ifeval, eu-mmlu, euroeval", "experiments/thesis_tables/write_portuguese_appendix_tables.py",
     [f"thesis_tables/{t}.tex" for t in ("IFEvalPTPlanned", "OfficialWeights", "EuroEvalGroups")], None),
    (1, "published evidence", PUBLISHED + "epoch_notable_language_models.py", [], None),
    (1, "published evidence", PUBLISHED + "epoch_european_lag.py", [], None),
    (1, "published evidence", PUBLISHED + "euroeval_european_gap.py", [], None),
    (1, "published evidence", PUBLISHED + "euroeval_amalia_slices.py", [], None),
    (1, "published evidence", PUBLISHED + "matched_leaderboards.py", [], None),
    (1, "published evidence", PUBLISHED + "rq3_frontier_update.py", [], None),
    (1, "published evidence", PUBLISHED + "aa_mobile_phones.py", [], None),
    (1, "published evidence", PUBLISHED + "usd_to_eur.py", [], None),
]


def differences(old, new, where=""):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in list(old) + [k for k in new if k not in old]:
            if key not in old or key not in new:
                yield f"{where}/{key}: only in the {'stored' if key in old else 'new'} file"
            else:
                yield from differences(old[key], new[key], f"{where}/{key}")
    elif isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        for i, (a, b) in enumerate(zip(old, new)):
            yield from differences(a, b, f"{where}[{i}]")
    elif isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool) and not isinstance(new, bool):
        if not (math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-12) or (old != old and new != new)):
            yield f"{where}: stored {old}, now {new}"
    elif old != new:
        yield f"{where}: stored {str(old)[:80]!r}, now {str(new)[:80]!r}"


def compare(name: str, stored: bytes) -> list[str]:
    new = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
    stored = stored.replace(b"\r\n", b"\n")
    if new == stored:
        return []
    if name.endswith(".json"):
        return [f"{name} {d}" for d in differences(json.loads(stored), json.loads(new))]
    return [f"{name}: the text differs"]


def run(check, stored):
    _, topic, script, outputs, dataset = check
    if dataset and not (ROOT / dataset).exists():
        return check, "SKIP", 0.0, [f"needs {dataset}: run  python download_data.py"]
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    start = time.monotonic()
    done = subprocess.run([sys.executable, script], cwd=ROOT, env=environment, capture_output=True, text=True, encoding="utf-8", errors="replace")
    seconds = time.monotonic() - start
    if done.returncode:
        return check, "FAIL", seconds, (done.stderr or done.stdout).strip().splitlines()[-6:]
    found = [line for name in outputs for line in compare(name, stored[name])]
    if found:
        return check, "DIFF", seconds, found[:8] + ([f"... {len(found) - 8} more"] if len(found) > 8 else [])
    return check, "OK", seconds, [line for line in done.stdout.splitlines() if line.startswith(("SKIP", "Raw "))]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("filter", nargs="?", default="", help="run only the checks whose topic or script contains this text")
    parser.add_argument("--list", action="store_true", help="list the checks and stop")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 2), help="checks that run at the same time")
    args = parser.parse_args()
    checks = [c for c in CHECKS if args.filter.lower() in f"{c[1]} {c[2]}".lower()]
    if args.list or not checks:
        for _, topic, script, outputs, _ in checks:
            print(f"{topic}: {script}" + "".join(f"\n    {name}" for name in outputs))
        return 0 if checks else 1
    stored = {name: (ROOT / name).read_bytes() for c in checks for name in c[3]}
    results = []
    try:
        for wave in sorted({c[0] for c in checks}):
            with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
                for check, status, seconds, notes in pool.map(lambda c: run(c, stored), [c for c in checks if c[0] == wave]):
                    results.append(status)
                    files = f"  ({len(check[3])} file{'s' if len(check[3]) > 1 else ''} equal)" if status == "OK" and check[3] else ""
                    print(f"{status:5}{seconds:6.1f} s  {check[1]}: {check[2]}{files}", flush=True)
                    for note in notes:
                        print(f"                 {note}", flush=True)
    finally:
        for name, content in stored.items():
            if (ROOT / name).read_bytes() != content:
                (ROOT / name).write_bytes(content)
    count = {status: results.count(status) for status in ("OK", "DIFF", "FAIL", "SKIP")}
    print("\n" + ", ".join(f"{n} {status}" for status, n in count.items() if n))
    return 1 if count["DIFF"] or count["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
