"""Write or verify the three fine-tuning tables of the appendix from the archived summaries.

FTScores.tex: scores of the base, the Qasper-only build and the build with replay, seed 42.
FTChanges.tex: the same comparisons as differences, with 95% intervals and adjusted p values, for both Ministral recipes.
FTControls.tex: LFM3-1.7B with other prompts, passages and 4-bit weights.

    python experiments/thesis_tables/write_ft_appendix_tables.py [--verify-only]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
TABLES = ROOT / "thesis_tables"
LFM, V1, V2 = RESULTS / "finetuning_qasper", RESULTS / "finetuning_qasper_ministral", RESULTS / "finetuning_qasper_ministral_v2"


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


FRESH = read(RESULTS / "finetuning_qasper_fresh/summary.json")
REPLAY = read(LFM / "replay_retention_intervals.json")["models"]
ROBUST = read(LFM / "qasper_lfm3_robustness_summary.json")
RECIPES = {  # scores and differences from the base, adjusted p values, keys of the unused papers, replay intervals
    "lfm3": (ROBUST["battery"], "ft_s42", read(LFM / "qasper_lfm3_secondary_holm.json"),
             ("lfm3_base", "lfm3_ft_s42", "lfm3_replay"), REPLAY["LFM3-1.7B"]["results"]),
    "v2": (read(V2 / "qasper_ministral3_v2_summary.json"), "ft", read(V2 / "qasper_ministral3_v2_secondary_holm.json"),
           ("ministral_base", "ministral_v2_ft", "ministral_v2_replay"), REPLAY["Ministral 3 3B"]["results"]),
    "v1": (read(V1 / "qasper_ministral3_summary.json"), "ft", read(V1 / "qasper_ministral3_secondary_holm.json"),
           ("ministral_base", "ministral_v1_ft", "ministral_v1_replay"), {}),
}
FRESH_TESTS = {**FRESH["primary"], **FRESH["secondary_holm"], **FRESH["descriptive"]}


def table(columns: str, colsep: str, header: list[str], body: list[str], note: str, caption: str, labels: list[str]) -> str:
    return "\n".join([
        r"\begin{table}[H]", rf"\centering\singlespacing\footnotesize\setlength{{\tabcolsep}}{{{colsep}}}",
        rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", *header, r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
        r"\par\vspace{2pt}", r"\begin{minipage}{\linewidth}\scriptsize", note, r"\end{minipage}",
        rf"\caption{{{caption}}}", *(rf"\label{{{name}}}" for name in labels), r"\end{table}"]) + "\n"


def row(label: str, cells: list[str], indent: bool = True) -> str:
    return " & ".join([(r"\hspace{0.75em}" if indent else "") + label, *cells]) + r" \\"


def scores() -> str:
    def battery(key: str, digits: int = 2) -> list[str]:
        cells = []
        for recipe in ("lfm3", "v2"):
            data, tuned, *_ = RECIPES[recipe]
            cells += [f"{data['scores'][build][key]:.{digits}f}" for build in ("own_base", tuned, "ft_replay")]
        return cells

    def unused(field: str, digits: int, source: str = "parts") -> list[str]:
        cells = []
        for family, recipe in (("lfm3", "lfm3"), ("ministral", "v2")):
            for build in RECIPES[recipe][3]:
                value = FRESH["parts"][family]["builds"][build][field] if source == "parts" else FRESH["checks"][build][field]
                cells.append(f"{value:.{digits}f}")
        return cells

    times = unused("median_seconds", 1, "checks")
    body = [
        r"\tblgroup{7}{QASPER} \\",
        row("LongBench (200), F1", battery("qasper200:score")),
        row("Test split (1451), F1", battery("qasper_test:score")),
        row("Unused papers (406), F1", unused("f1", 2)),
        row("Unused papers, precision", unused("precision", 2)),
        row("Unused papers, recall", unused("recall", 2)),
        row("Unused papers, words per answer", unused("mean_words", 1)),
        row("Unused papers, empty answers", unused("empty", 0, "checks")),
        row("Unused papers, median time (s)", [*times[:3], "", "", ""]),
        r"\midrule", r"\tblgroup{7}{OTHER TASKS} \\",
        row(r"GSM8K, numerical (\%)", battery("gsm8k300:ai2")),
        row(r"GSM8K, strict cue (\%)", battery("gsm8k300:strict")),
        row(r"IFEval, strict (\%)", battery("ifeval541:strict")),
        row(r"IFEval, loose (\%)", battery("ifeval541:loose")),
        row(r"European IFEval PT (\%)", battery("euroifeval541:strict")),
        row("MultiNews (ROUGE-L)", battery("multinews200:score")),
        row(r"EU-MMLU, exact letter (\%)", battery("eummlu527:exact")),
        row(r"EU-MMLU, first character (\%)", battery("eummlu527:first_char")),
    ]
    header = [r" & \tblspan{3}{LFM3-1.7B} & \tblspan{3}{Ministral 3 3B, second recipe} \\",
              r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
              r"\rowcolor{tblhead}\textbf{Measure}" + 2 * r" & \textbf{Base} & \textbf{Qasper-only} & \textbf{With replay}" + r" \\"]
    note = ("The number of questions follows each Qasper set. Ministral answered four requests at a time, so its response times are "
            "left out.")
    return table("lcccccc", "3pt", header, body, note, "Scores before and after fine-tuning, seed 42, F16 builds.",
                 ["tab:ft-retention-joint", "tab:app-ft-parts"])


TASKS = [  # label, key of the battery; None = the unused papers
    ("Qasper, LongBench", "qasper200:score"), ("Qasper, test split", "qasper_test:score"), ("Qasper, unused papers", None),
    ("GSM8K, numerical", "gsm8k300:ai2"), ("GSM8K, strict cue", "gsm8k300:strict"), ("IFEval, strict", "ifeval541:strict"),
    ("European IFEval PT", "euroifeval541:strict"), ("MultiNews", "multinews200:score"), ("EU-MMLU, exact letter", "eummlu527:exact"),
    ("EU-MMLU, first char.", "eummlu527:first_char"),
]
BLOCKS = [("lfm3", "LFM3-1.7B"), ("v2", "MINISTRAL 3 3B, SECOND RECIPE"), ("v1", "MINISTRAL 3 3B, FIRST RECIPE")]


def change(value: float, interval: list[float] | None = None) -> str:
    text = f"${value:+.1f}$"
    return text if interval is None else text + f" $[{interval[0]:.1f},{interval[1]:.1f}]$"


def show(p: float) -> str:
    return r"$<0.001$" if p < 0.001 else f"{p:.3f}"


def changes() -> str:
    better = FRESH["secondary_holm"]["ministral_v2_ft - ministral_v1_ft"]
    body = []
    for recipe, title in BLOCKS:
        data, tuned, holm, builds, replay = RECIPES[recipe]
        adjusted = {(t["contrast"], t["task"]): t["p_holm_all20"] for t in holm["tests"]}
        assert len(adjusted) == 20
        body += [*([r"\midrule"] if body else []), rf"\tblgroup{{6}}{{{title}}} \\"]
        for label, task in TASKS:
            cells = []
            if task is None:
                for build in builds[1:]:
                    name = f"{build} - {builds[0]}"
                    test = FRESH_TESTS[name]
                    p = show(test["p_holm"]) if "p_holm" in test else show(test["p"]) + r"$^\dagger$" if name in FRESH["primary"] else ""
                    cells += [change(test["difference"], test["ci95"]), p]
                cells.append("")
            else:
                if recipe == "v1" and task in ("gsm8k300:strict", "eummlu527:first_char"):
                    continue  # no interval or adjusted test was made for these two in the first recipe
                for build, contrast in ((tuned, "ft - own_base"), ("ft_replay", "ft_replay - own_base")):
                    test = data["vs_base"][f"{build}|{task}"]
                    interval = test["ci95"] if task.startswith("qasper") else None
                    if build == "ft_replay" and task in replay:
                        assert abs(replay[task]["delta"] - test["difference"]) < 1e-5
                        interval = replay[task]["ci95"]
                    if (contrast, task) == ("ft - own_base", "qasper200:score"):
                        primary = holm["primary_test_not_in_family"]
                        assert primary["difference"] == test["difference"] and primary["p"] == test["p"]
                        p = show(primary["p"]) + r"$^\dagger$"
                    else:
                        p = show(adjusted[contrast, task]) if (contrast, task) in adjusted else ""
                    cells += [change(test["difference"], interval), p]
                cells.append(show(adjusted["ft_replay - ft", task]) if ("ft_replay - ft", task) in adjusted else "")
            body.append(row(label, cells))
            if task is None and recipe == "v2":
                body.append(row("Unused papers, vs.\\ first recipe", [change(better["difference"], better["ci95"]), show(better["p_holm"]),
                                                                      "", "", ""]))
    header = [r" & \tblspan{2}{Qasper-only $-$ base} & \tblspan{2}{With replay $-$ base} & \thsub{Replay $-$}{Qasper-only} \\",
              r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-6}",
              r"\rowcolor{tblhead}\textbf{Task}" + 2 * r" & \thsub{Points}{[95\% interval]} & \textbf{$p$}" + r" & \textbf{$p$} \\"]
    note = (r"$^\dagger$Primary test, unadjusted. The other $p$-values have Holm's correction, over the 20 tests of each block and over "
            r"five tests on the unused papers. Blank cells were not part of these analyses.")
    return table("lccccc", "2pt", header, body, note, "Changes after fine-tuning, in points, seed 42.",
                 ["tab:ft-gains", "tab:app-ft-holm", "tab:replay-intervals", "tab:app-ministral-recipes"])


def controls() -> str:
    night = read(RESULTS / "finetuning_controls/controls.json")["qasper"]
    arms, contrasts = night["qasper_arms"], night["qasper_contrasts"]
    first = {c["contrast"]: c for c in read(LFM / "qasper_lfm3_rag_ft_summary.json")["contrasts"]}
    paper = read(LFM / "qasper_lfm3_paper_contrasts.json")["contrasts"]
    gsm8k = {k: 100 * v["accuracy"] for k, v in read(RESULTS / "rq1_local_matrix/gsm8k_ai2_verifier_20261208.json")["additional"].items()}
    tests = read(RESULTS / "rq1_local_matrix/gsm8k_ai2_effects_20261208.json")["fine_tuning_gsm8k_tests"]
    ifeval = {k: v["ifeval_strict"] for k, v in night["retention"].items()}

    def tested(value: float, p: float) -> str:
        return f"${value:+.1f}$ (" + (r"$<0.001$" if p < 0.001 else f"{p:.3f}") + ")"

    def f1(label: str, base: str, tuned: str, interval: list[float], base_change: str = "", tuned_change: str = "") -> str:
        a, b = arms[base]["f1"], arms[tuned]["f1"]
        assert abs(b - a - interval[0]) < 1e-9, (label, b - a, interval)
        return row(label, [f"{a:.1f}", base_change, f"{b:.1f}", tuned_change, change(interval[0], interval[1:])])

    def plain(label: str, base: float, tuned: float, base_change: str = "", tuned_change: str = "") -> str:
        return row(label, [f"{base:.1f}", base_change, f"{tuned:.1f}", tuned_change, change(tuned - base)])

    def moved(values: list[float]) -> str:
        return change(values[0], values[1:])

    answered = night["answered_contrasts"]["ft_full - own_base_full"]
    assert (answered["questions"], answered["papers"]) == (172, 130)
    for name in ("ft_full - own_base_full", "ft_rag - own_base_full"):
        assert abs(first[name]["diff"] - paper[name]["difference"][0]) < 1e-9 and paper[name]["p_holm"] < 0.001
    adapter = ROBUST["adapter_runtime"]
    off = [adapter["identity"][k] for k in ("gsm8k", "ifeval")]
    on, runs = adapter["identity"]["qasper_on_vs_merged"], adapter["scores"]
    assert (sum(o["same_raw"] for o in off), sum(o["n"] for o in off), on["n"]) == (841, 841, 200)
    q4 = night["ifeval_tests"]
    worked = [tests[name] for name in ("own_base_retention_worked__own_base_retention", "ft_retention_worked__ft_retention")]
    passages = moved(paper["ft_rag - ft_full"]["difference"])
    body = [
        r"\tblgroup{6}{LONGBENCH QASPER, F1} \\",
        f1("F16, full papers", "own_base_full", "ft_full", paper["ft_full - own_base_full"]["difference"]),
        f1("Three examples for the base", "own_base_full_fewshot", "ft_full", contrasts["ft_full - own_base_full_fewshot"],
           moved(contrasts["own_base_full_fewshot - own_base_full"])),
        f1(r"Q4\_K\_M", "own_base_q4_full", "ft_q4_full", contrasts["ft_q4_full - own_base_q4_full"],
           moved(contrasts["own_base_q4_full - own_base_full"]), moved(contrasts["ft_q4_full - ft_full"])),
        f1("Retrieved passages", "own_base_rag", "ft_rag", paper["ft_rag - own_base_rag"]["difference"],
           moved(paper["own_base_rag - own_base_full"]["difference"]), passages),
        f1("Passages for the tuned model", "own_base_full", "ft_rag", paper["ft_rag - own_base_full"]["difference"], "", passages),
        row("172 questions the base answered", [f"{answered['means'][1]:.1f}", "", f"{answered['means'][0]:.1f}", "",
                                                change(answered["difference"][0], answered["difference"][1:])]),
        r"\midrule", r"\tblgroup{6}{GSM8K, NUMERICAL (\%)} \\",
        plain("F16", gsm8k["own_base_retention"], gsm8k["ft_retention"]),
        plain("Worked answers requested", gsm8k["own_base_retention_worked"], gsm8k["ft_retention_worked"],
              *(tested(t["delta_pp"], t["p"]) for t in worked)),
        plain(r"Q4\_K\_M", gsm8k["own_base_q4_retention"], gsm8k["ft_q4_retention"],
              change(gsm8k["own_base_q4_retention"] - gsm8k["own_base_retention"]),
              tested(tests["ft_q4_retention__ft_retention"]["delta_pp"], tests["ft_q4_retention__ft_retention"]["p"])),
        r"\midrule", r"\tblgroup{6}{IFEVAL, STRICT (\%)} \\",
        plain("F16", ifeval["own_base_retention"], ifeval["ft_retention"]),
        plain(r"Q4\_K\_M", ifeval["own_base_q4_retention"], ifeval["ft_q4_retention"],
              *(tested(q4[name]["difference"], q4[name]["p"])
                for name in ("own_base_q4_retention - own_base_retention", "ft_q4_retention - ft_retention"))),
        r"\midrule", r"\tblgroup{6}{ADAPTER SERVED UNMERGED, IDENTICAL ANSWERS} \\",
        # \tblspan is bold, as a header, and \mdseries undoes it
        row("Switched off, vs.\\ the base", [r"\tblspan{2}{\mdseries " + f"{sum(o['same_raw'] for o in off)} of {sum(o['n'] for o in off)}" + "}",
                                             "", "", ""]),
        row("Switched on, vs.\\ merged", ["", "", r"\tblspan{2}{\mdseries " + f"{on['same_raw']} of {on['n']}" + "}", ""]),
        row("Median time, on / merged (s)", ["", "", r"\tblspan{2}{\mdseries " + " / ".join(
            f"{runs[k + ':qasper']['latency_median']:.2f}" for k in ("adapter_on_qasper", "merged_qasper")) + "}", ""]),
    ]
    header = [r" & \tblspan{2}{Base} & \tblspan{2}{Fine-tuned} & \textbf{Tuned $-$ base} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
              r"\rowcolor{tblhead}\textbf{Condition} & \textbf{Score} & \thsub{Change}{[95\% interval] or ($p$)} & \textbf{Score} & "
              r"\thsub{Change}{[95\% interval] or ($p$)} & \thsub{Points}{[95\% interval]} \\"]
    note = (r"Changes are from the F16 row of each block, with unadjusted McNemar $p$-values. The runs are not those of "
            r"Table~\ref{tab:ft-retention-joint}.")
    return table("lccccc", "3pt", header, body, note, "LFM3-1.7B and its Qasper-only build under other conditions.", ["tab:ft-controls"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for name, text in (("FTScores.tex", scores()), ("FTChanges.tex", changes()), ("FTControls.tex", controls())):
        path = TABLES / name
        if args.verify_only:
            assert path.read_text(encoding="utf-8") == text, f"{name} differs from the archived summaries"
        else:
            path.write_bytes(text.encode("utf-8"))
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
