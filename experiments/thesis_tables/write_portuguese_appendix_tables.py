"""Write or verify three tables of the appendix on the Portuguese evaluations, from the archived results.

IFEvalPTPlanned.tex: the eight planned comparisons on European IFEval PT and their three checks.
OfficialWeights.tex: AMALIA and EuroLLM 9B from official weights against the third-party builds.
EuroEvalGroups.tex: AMALIA's rank in the five groups of EuroEval models.

    python experiments/thesis_tables/write_portuguese_appendix_tables.py [--verify-only]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "thesis_tables"
sys.path.insert(0, str(ROOT / "published_evidence/scripts"))
import euroeval_amalia_slices as slices  # noqa: E402


def read(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def show(p: float, digits: int = 3) -> str:
    return r"$<0.001$" if p < 0.001 else f"{p:.{digits}f}"


def cell(difference: float, p: float, digits: int = 3) -> str:
    return f"${difference:+.1f}$ ({show(p, digits)})"


def table(columns: str, colsep: str, header: list[str], body: list[str], note: str, caption: str, label: str) -> str:
    return "\n".join([
        r"\begin{table}[H]", rf"\centering\singlespacing\footnotesize\setlength{{\tabcolsep}}{{{colsep}}}",
        rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"\toprule", *header, r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
        r"\par\vspace{2pt}", r"\begin{minipage}{\linewidth}\scriptsize", note, r"\end{minipage}",
        rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]) + "\n"


NAMES = {"amalia_dpo_hf_sys": "AMALIA", "amalia": r"AMALIA$^\ast$", "llama": "Llama 3.1 8B", "qwen": "Qwen2.5 7B",
         "eurollm": "EuroLLM 9B", "ministral3_8b": "Ministral 3 8B", "qwen3_4b_inst": "Qwen3-4B"}


def planned() -> str:
    data = read("results/rq2_portuguese/european_ifeval_pt/european_ifeval_pt_sensitivity.json")
    views = ["all prompts", "outside the first 135 prompts", "without language instructions", "without capped or failed responses"]
    tests = [[t for t in data[view] if t["p_holm_prespecified"] is not None] for view in views]
    pairs = [(t["first"], t["second"]) for t in tests[0]]
    assert len(pairs) == 8 and all([(t["first"], t["second"]) for t in view] == pairs for view in tests)
    sizes = [sorted({t["n"] for t in view}) for view in tests]
    assert [len(s) for s in sizes[:3]] == [1, 1, 1]
    body = [" & ".join([f"{NAMES[a]} $-$ {NAMES[b]}", *(cell(view[i]["difference"], view[i]["p_holm_prespecified"]) for view in tests)]) + r" \\"
            for i, (a, b) in enumerate(pairs)]
    header = [r"\textbf{Comparison} & " + " & ".join([
        rf"\thsub{{All prompts}}{{$n={sizes[0][0]}$}}", rf"\thsub{{Added prompts}}{{$n={sizes[1][0]}$}}",
        rf"\thsub{{No language rules}}{{$n={sizes[2][0]}$}}", rf"\thsub{{No failures}}{{$n={sizes[3][0]}$--${sizes[3][-1]}$}}"]) + r" \\"]
    note = (r"Differences in percentage points, with Holm-adjusted $p$-values in parentheses. $^\ast$Empty system prompt. The added prompts "
            r"are those beyond the first 135. The last two columns leave out the prompts that set the response language, checked with "
            r"\texttt{py3langid}, and the pairs with a capped or failed response.")
    return table("lcccc", "4pt", header, body, note, "The eight planned comparisons on European IFEval PT.", "tab:app-ifeval-planned")


def official() -> str:
    first = read("results/finetuning_controls/controls.json")["amalia_official"]
    second = read("results/finetuning_controls/followups.json")
    eurollm, mmlu = second["eurollm_official"], second["eu_mmlu_desktop"]
    laptop = [abs(r["desktop"] - r["laptop"]) for r in mmlu["laptop_agreement"].values()]
    assert len(laptop) == 4 and max(laptop) < 0.8

    def test(source: dict, name: str) -> str:
        return cell(source["tests"][name]["difference"], source["tests"][name]["p"])

    def row(label: str, cells: list[str]) -> str:
        return " & ".join([r"\hspace{0.75em}" + label, *cells]) + r" \\"

    body = []
    for title, source, base, rerun, prefix, key in (
            ("AMALIA 9B DPO", first, "amalia_dpo_hf_sys", "amalia_thirdparty_q4_hf_sys_rerun", ("amalia_official_", "_hf_sys"), "amalia"),
            ("EUROLLM 9B 2512", eurollm, "eurollm", "eurollm_thirdparty_q4_rerun", ("eurollm_official_", ""), "eurollm")):
        scores, accuracy = source["strict"], mmlu["accuracy"]
        body += [*([r"\midrule"] if body else []), rf"\tblgroup{{5}}{{{title}}} \\",
                 row(r"Third-party, Q4\_K\_M", [f"{scores[base]:.1f}", "", f"{accuracy[key + '_thirdparty_q4']:.1f}", ""]),
                 row(r"Third-party, Q4\_K\_M, repeated", [f"{scores[rerun]:.1f}", test(source, f"{rerun} - {base}"), "", ""])]
        for quantization, label in (("q4", r"Q4\_K\_M"), ("q8", r"Q8\_0")):
            build = quantization.join(prefix)
            body.append(row(f"Official weights, {label}", [
                f"{scores[build]:.1f}", test(source, f"{build} - {base}"), f"{accuracy[f'{key}_official_{quantization}']:.1f}",
                test(mmlu, f"{key}_official_{quantization} - {key}_thirdparty_q4")]))
    body += [r"\midrule", r"\tblgroup{5}{AMALIA MINUS EUROLLM} \\",
             row(r"Official weights, Q8\_0", ["", test(eurollm, "amalia_official_q8_hf_sys - eurollm_official_q8"), "",
                                              test(mmlu, "amalia_official_q8 - eurollm_official_q8")])]
    header = [r" & \tblspan{2}{European IFEval PT} & \tblspan{2}{EU-MMLU} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
              r"\rowcolor{tblhead}\textbf{Build}" + 2 * r" & \thsub{Score}{(\%)} & \thsub{Difference}{points ($p$)}" + r" \\"]
    note = (r"Desktop runs, with exact McNemar tests, unadjusted. The differences of each model are from its third-party build. The converted "
            r"builds kept the chat template and stop tokens of the third-party ones. EU-MMLU has 527 questions, after a screen for "
            r"Portuguese with Apple's NaturalLanguage framework and the exclusion of 35 that match the German split. On the laptop, the "
            r"four models of EU-MMLU scored within 0.8 points of the desktop, and equal weight per subject kept their order.")
    return table("lcccc", "8pt", header, body, note, "AMALIA and EuroLLM 9B converted from the official weights.", "tab:app-official-weights")


GROUPS = {"All": "All models", "Open": "Open-weight models", "At most 10B": "Up to 10B parameters",
          "Instruct or reasoning at most 10B": "Up to 10B, instruction or reasoning",
          "Non-reasoning instruct at most 10B": "Up to 10B, instruction without reasoning"}


def groups() -> str:
    pools = slices.pools()
    assert pools.keys() == GROUPS.keys()
    body, gains = [], []
    for name, label in GROUPS.items():
        english, portuguese = (pools[name][language] for language in slices.LANGUAGES)
        common = english.keys() & portuguese.keys()
        _, last, count = slices.rank(portuguese)
        _, before, matched = slices.rank({m: english[m] for m in common})
        _, after, _ = slices.rank({m: portuguese[m] for m in common})
        gains.append(before - after)
        body.append(f"{label} & {last} & {count} & {before} & {after} & {matched} & {before - after}" + r" \\")
    assert (min(gains), max(gains)) == (6, 15)  # the range given in the dissertation
    header = [r" & \tblspan{2}{Portuguese} & \tblspan{4}{Models ranked in both languages} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-7}",
              r"\rowcolor{tblhead}\textbf{Group} & \textbf{Rank} & \textbf{Models} & \thsub{Rank}{English} & \thsub{Rank}{Portuguese}"
              r" & \textbf{Models} & \thsub{Places}{gained} \\"]
    note = (r"We ranked the models by the scores of EuroEval's snapshot of 27 November 2026 \cite{euroeval2026european}. AMALIA takes the "
            r"lowest position of a tie at the published precision. The groups follow EuroEval's metadata, checked against the reasoning mode "
            r"of each checkpoint.")
    return table("lcccccc", "6pt", header, body, note, "AMALIA's rank on EuroEval in five groups of models.", "tab:app-euroeval-groups")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for name, text in (("IFEvalPTPlanned.tex", planned()), ("OfficialWeights.tex", official()), ("EuroEvalGroups.tex", groups())):
        path = TABLES / name
        if args.verify_only:
            assert path.read_text(encoding="utf-8") == text, f"{name} differs from the archived results"
        else:
            path.write_bytes(text.encode("utf-8"))
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
