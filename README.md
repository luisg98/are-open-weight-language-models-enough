# Are Open-Weight Language Models Enough?

Code, archived model answers and results of the master's dissertation **Are Open-Weight Language Models Enough? Local Performance and European Autonomy** (Luís Filipe Gonçalves Silva Oliveira, Master's in Applied Artificial Intelligence, Instituto Politécnico do Cávado e do Ave, 2026).

The model answers behind the results are stored here, one record per question. The scripts recompute the scores, intervals and tests of the dissertation from those answers. This needs no GPU, no model and no account.

## Check the results

You need Python 3.12 or later and about 1 GB of free disk space.

**1. Get the repository and create an environment**

```sh
git clone https://github.com/luisg98/are-open-weight-language-models-enough
cd are-open-weight-language-models-enough
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS and Linux, or with `.venv\Scripts\activate` on Windows. Then install the packages:

```sh
pip install -r requirements.txt
```

**2. Download the public datasets** (about 40 MB)

```sh
python download_data.py
```

This gets [National Exams PT](https://huggingface.co/datasets/ai-lugon/exames-nacionais-ptpt) from Hugging Face, Qasper and XFUND from their publishers, and the sentence tables of NLTK that the IFEval scorer needs. Each file is checked against the SHA-256 of the copy used in the study.

**3. Run all the checks** (about a minute)

```sh
python verify_all.py
```

Each check reads the archived answers, scores them again, repeats the statistics and compares the outcome with the result file stored in `results/`. Tables that a script writes for the dissertation are compared as well, in `thesis_tables/`. A line looks like this:

```text
OK      5.5 s  national exams: experiments/rq2_portuguese/national_exams/analyze.py  (1 file equal)
```

`DIFF` means that a recomputed value is not the stored one, and lists it. `FAIL` means that a script stopped with an error. `SKIP` means that a source is missing. Three checks print a `SKIP` note for their Artificial Analysis part, because that data cannot be redistributed (see [What is not here](#what-is-not-here)).

### Check one result

Give a word from the topic or the script name to run only those checks, or list them all with the files that they recompute:

```sh
python verify_all.py exams
python verify_all.py --list
```

Each script also runs alone, from the root of the repository, and most of them print the numbers:

```sh
python experiments/rq2_portuguese/national_exams/analyze.py
```

## Where each result comes from

Paths in the second column are under `experiments/`, except the last row. Paths in the third column are under `results/`.

| Part of the dissertation | Script | Result file |
|---|---|---|
| **Laptop** (M1 Pro): scores, tests and latency of ten configurations | `rq1_local_matrix/analyze_matrix.py` | `rq1_local_matrix/matrix_analysis_10models.json` |
| Laptop: GSM8K with the AI2 verifier, and the summaries that depend on it | `rq1_local_matrix/gsm8k_ai2_audit.py`, `gsm8k_ai2_effects.py` | `rq1_local_matrix/gsm8k_ai2_*.json` |
| Laptop: GSM8K without the stop string of the harness, on the three builds that it cut, and what the repeats change in the ranking | `rq1_local_matrix/laptop_gsm8k_nostop.py`, `gsm8k_nostop_effects.py` | `rq1_local_matrix/laptop_gsm8k_nostop_20261229/` |
| Laptop: AMALIA as the eleventh configuration | `rq1_local_matrix/analyze_amalia_extension.py` | `rq1_local_matrix/matrix_analysis_amalia.json` |
| Laptop: items solved by deadline | `rq1_local_matrix/time_budgets.py` | `rq1_local_matrix/time_budgets.json` |
| Laptop: size and quality, minimum detectable differences | `rq1_local_matrix/size_quality_uncertainty.py`, `qasper_paper_mde.py`, `paired_tests_paper_level.py` | `rq1_local_matrix/size_quality_uncertainty_20261209.json` and two others |
| **Desktop** (RTX 5060 Ti): quality | `rq1_local_matrix/gsm8k_ai2_effects.py`, `analyze_desktop_humaneval.py` | `rq1_local_matrix/gsm8k_ai2_effects_20261208.json`, `rtx_humaneval_20261228/analysis.json` |
| Desktop: response time, output length, generation speed and GPU memory | `rq1_local_matrix/desktop_execution_cost.py` | `rq1_local_matrix/desktop_execution_cost_20261210.json` |
| **Optimized engine**: Strata against Ollama | `rq1_local_matrix/strata/analyze.py`, `decode_rate.py`, `second_pass.py` | `rq1_local_matrix/strata_20261218/` |
| **Document tasks**: cited answers (Qasper) and forms (XFUND) | `document_tasks/analyze.py`, `label_echo.py`, `abstentions.py` | `document_tasks/analysis.json`, `posthoc_*.json` |
| **National Exams PT**: six models, 6643 questions | `rq2_portuguese/national_exams/analyze.py`, `write_tables.py` | `rq2_portuguese/national_exams/analysis.json` |
| National Exams PT: checks of the published dataset, and accuracy without the 527 questions that have a defect in their text | `rq2_portuguese/national_exams/check_dataset.py`, `text_defects.py` | `rq2_portuguese/national_exams/dataset_checks.json`, `text_defects.json` |
| **EU-MMLU** in Portuguese, 527 questions | `rq2_portuguese/eu_mmlu/paired_tests.py`, `combine_527.py` | `rq2_portuguese/eu_mmlu/` |
| **European IFEval PT**, 541 prompts | `rq2_portuguese/european_ifeval_pt/paired_difference.py`, `sensitivity.py` | `rq2_portuguese/european_ifeval_pt/` |
| **Domain fine-tunes** against their base models | `rq2_portuguese/domain_fine_tunes/analyze.py` | `rq2_portuguese/domain_fine_tunes/summary.json` |
| **Phones**: seven builds on two iPhones, 2000 questions | `rq4_on_device/analyze.py` | `rq4_on_device/analysis.json` |
| **Device comparison**: the same questions on desktop, laptop and phones | `device_comparison/analyze.py` | `device_comparison/summary.json` |
| **Fine-tuning** LFM3-1.7B on Qasper | `finetuning_qasper/06_verify_archived.py`, `16_analyze_robustness.py`, `17_precision_recall.py`, `18_secondary_holm.py` | `finetuning_qasper/` |
| Fine-tuning: GSM8K on the LFM3 base without the stop string of the harness | `finetuning_qasper/19_rerun_base_gsm8k.py` | `finetuning_qasper/qasper_lfm3_base_gsm8k_nostop_20261229_summary.json` |
| Fine-tuning: format, precision and prompt controls | `finetuning_controls/summarize_controls.py`, `summarize_followups.py` | `finetuning_controls/` |
| Fine-tuning Ministral 3 3B, two recipes | `finetuning_qasper_ministral/06_analyze.py`, `finetuning_qasper_ministral_v2/06_analyze_v2.py` | `finetuning_qasper_ministral*/` |
| Fine-tuning: papers that no training step used | `finetuning_qasper_fresh/03_analyze.py` | `finetuning_qasper_fresh/summary.json` |
| Fine-tuning: replay and three training seeds | `thesis_tables/replay_retention_intervals.py`, `write_replay_seed_table.py` | `finetuning_qasper_replay_seeds/` |
| Appendix tables on fine-tuning and on the Portuguese evaluations | `thesis_tables/write_ft_appendix_tables.py`, `write_portuguese_appendix_tables.py` | written to `thesis_tables/` in the root |
| **European models** on EuroEval and the Epoch Capabilities Index, and prices in euros | `published_evidence/scripts/` | printed by each script |

## What is in each folder

```text
download_data.py       downloads the public datasets into data/external/
verify_all.py          runs every check
data/                  benchmark files that may be redistributed, and the settings of each exam question
experiments/           one folder per study: the scripts that ran the models and the scripts that analyse the answers
published_evidence/    dated copies of public leaderboards, and the scripts that read them
results/               archived answers, protocols and result files
thesis_tables/         LaTeX tables written by the scripts
```

The archived answers are JSON Lines files (`.jsonl`), one line per question. Most hold the identifier of the question, the text of the answer, its score, the number of tokens and the times. The laptop answers are inside two `.tar.gz` files, which the scripts read directly; the GSM8K repeats of 29 December are `.jsonl` files. Each study also keeps the identity of its models (Ollama digest or SHA-256 of the weights) and its settings.

Names with a date, such as `strata_20261218`, give the day on which that run or file was first created.

## Run the models again

This is not needed to check the results. It needs the model weights and hardware like that of the study: an Apple M1 Pro laptop with 32 GB, or a desktop with an NVIDIA RTX 5060 Ti of 16 GB. Small differences between runs are expected.

The exam runners are the simplest. With [Ollama](https://ollama.com) running and the model installed, they answer the questions, write to `reruns/` without touching the archive, and compare the new answers with the stored ones:

```sh
ollama pull qwen3.5:9b-q4_K_M
python experiments/rq2_portuguese/national_exams/run.py --model qwen35_9b --limit 50
python experiments/device_comparison/run_ollama.py --run rtx/qwen25_3b_q4_k_m --limit 50
```

The other studies have these entry points. Their first lines describe what they need. They are kept as the record of what was run: their paths were adapted to this repository, and the full campaigns were not repeated after that.

| Study | Scripts, in order |
|---|---|
| Laptop matrix | `rq1_local_matrix/prepare_benchmarks.py`, `matrix_campaign.py` (macOS; HumanEval+ runs its tests in Docker) |
| Laptop GSM8K without the stop string | `rq1_local_matrix/laptop_gsm8k_nostop.py --model llama31_8b`, and the same with `gemma4_e4b` and `lfm3_1_7b` |
| Desktop matrix | `rq1_local_matrix/prepare_benchmarks.py`, `run_desktop_matrix.py`, `desktop_humaneval.py`, `score_desktop_humaneval.py` |
| Document tasks | `document_tasks/prepare.py`, `run.py` |
| EU-MMLU and European IFEval PT | `rq2_portuguese/eu_mmlu/run_phase.py`, `rq2_portuguese/european_ifeval_pt/extend_full541.py` |
| Mac runs with the phone builds | `device_comparison/run_mlc.py` |
| Fine-tuning | the numbered scripts of `finetuning_qasper*/`, which also need PyTorch, Transformers, PEFT and llama.cpp |

## What is not here

- **Exam texts.** The questions and answers of National Exams PT are on [Hugging Face](https://huggingface.co/datasets/ai-lugon/exames-nacionais-ptpt), and `download_data.py` gets the version used here. The original papers are in the public archive of EduQA; each question gives their address. The scripts that extracted the questions from the PDF files are not included. `data/national_exams_pt/` keeps the records of the second review (`revision.json`) and of the check of 80 questions (`sample_check.json`). `text_defects.json`, with the results of the exams, lists by identifier the 527 questions whose published text has a defect.
- **Pilot runs.** The tests that chose the reasoning effort on the desktop and the settings on the phones are not included.
- **Raw Qasper and XFUND files.** They are downloaded from their publishers.
- **Artificial Analysis data.** Its terms do not allow redistribution, so the parts that use it are skipped: the cost comparison between European and other models, one column of the matched leaderboards, and the measurements of flagship phones. The scripts name the files that they expect, with their SHA-256.
- **Model weights.** The tags, digests and hashes identify them.
- **The iPhone app.** The phone answers came from [MLCChat](https://github.com/mlc-ai/mlc-llm) with a small change that reads the questions from a file.

## Licences

The results include material from these sources, which keep their own terms:

| Source | Licence |
|---|---|
| [Qasper](https://allenai.org/data/qasper) (questions and reference answers) | CC BY 4.0 |
| [XFUND](https://github.com/doc-analysis/XFUND) (labels and values of the Portuguese forms) | CC BY-NC-SA 4.0 |
| [LongBench](https://github.com/THUDM/LongBench) | MIT |
| [GSM8K](https://github.com/openai/grade-school-math), and the worked examples of [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), in `results/rq1_local_matrix/laptop_gsm8k_nostop_20261229/inputs.json` | MIT (`inputs.LICENSE.txt` in that folder) |
| [HumanEval+](https://github.com/evalplus/evalplus) | Apache 2.0 |
| IFEval, and European IFEval in `data/european_ifeval_pt/` | Apache 2.0 (`LICENSE`, `NOTICE` and `DATA_LICENSES.md` in that folder) |
| EU-MMLU in `data/eu_mmlu_ptpt/` | CC BY 4.0 |
| [Epoch AI](https://epoch.ai/data) data in `published_evidence/snapshots/` | CC BY 4.0 |
| [EuroEval](https://euroeval.com) leaderboard | MIT |

Everything else is © 2026 Luís Filipe Gonçalves Silva Oliveira.

## Citation

```bibtex
@mastersthesis{oliveira2026openweight,
  author = {Lu{\'i}s Filipe Gon{\c c}alves Silva Oliveira},
  title  = {Are Open-Weight Language Models Enough? Local Performance and European Autonomy},
  school = {Instituto Polit{\'e}cnico do C{\'a}vado e do Ave},
  year   = {2026}
}
```
