"""Split the Qasper F1 gains into token precision and token recall; offline, from the archived answers.

F1 takes the reference that matches best, as LongBench does, and precision and recall are those of the same
reference. An answer can gain F1 by dropping words that are not in the reference (precision) or by stating
more of the reference (recall); only the second adds reference content. Intervals resample papers, with the
routine of the other Qasper comparisons (10,000 draws, seed 42).

    python experiments/finetuning_qasper/17_precision_recall.py

Covers LongBench Qasper and the Qasper test split for LFM3-1.7B and for both Ministral 3 3B recipes. Writes
results/finetuning_qasper/qasper_precision_recall.json. The test-split references come from Qasper v0.3
(CC BY 4.0) and are archived in results/finetuning_qasper/qasper_test_references.json.
"""
from __future__ import annotations

import importlib.util
import json
import re
import statistics
import string
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FT = ROOT / "results/finetuning_qasper"
TEST_REFERENCES = FT / "qasper_test_references.json"
OUT = FT / "qasper_precision_recall.json"
STUDIES = {
    "lfm3": (FT / "qasper_lfm3_robustness_20261210.jsonl", "own_base", ["ft_s42", "ft_s43", "ft_s44", "ft_replay"]),
    "ministral_v1": (ROOT / "results/finetuning_qasper_ministral/qasper_ministral3_battery_20261213.jsonl",
                     "own_base", ["ft", "ft_replay"]),
    "ministral_v2": (ROOT / "results/finetuning_qasper_ministral_v2/qasper_ministral3_v2_battery.jsonl",
                     "own_base", ["ft", "ft_replay"]),
}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


paper_stats = load("summarize_round2", ROOT / "experiments/finetuning_controls/summarize_followups.py").paper_stats


def tokens(text: str) -> list[str]:
    """LongBench's normalize_answer followed by split()."""
    text = "".join(c for c in text.lower() if c not in set(string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def overlap(answer: str, references: list[str]) -> tuple[float, float, float]:
    """F1, precision and recall against the reference with the highest F1."""
    best = (0.0, 0.0, 0.0)
    said = tokens(answer)
    for reference in references:
        wanted = tokens(reference)
        same = sum((Counter(said) & Counter(wanted)).values())
        if same:
            p, r = same / len(said), same / len(wanted)
            best = max(best, (2 * p * r / (p + r), p, r))
    return best


def says_unanswerable(text: str) -> bool:
    return "unanswerable" in text.lower()


def split(answers: dict[str, dict[str, dict]], references: dict[str, dict], base: str, builds: list[str]) -> dict:
    """Per build: mean F1, precision, recall, length and false abstentions; per contrast: the three differences."""
    papers = {i: r["paper_id"] for i, r in references.items()}
    answerable = [i for i, r in references.items() if not any(a.strip().lower() == "unanswerable" for a in r["answers"])]
    out = {"questions": len(references), "papers": len(set(papers.values())), "answerable": len(answerable), "builds": {}, "minus_base": {}}
    parts = {}
    for build in [base, *builds]:
        rows = answers[build]
        if set(rows) != set(references):
            raise SystemExit(f"{build}: {len(rows)} answers for {len(references)} questions")
        scored = {i: overlap(rows[i]["response"] or "", references[i]["answers"]) for i in references}
        worst = max(abs(scored[i][0] - rows[i]["score"]) for i in references)
        if worst > 1e-9:
            raise SystemExit(f"{build}: recomputed F1 differs from the stored score by {worst}")
        parts[build] = [{i: s[k] for i, s in scored.items()} for k in range(3)]
        out["builds"][build] = {
            "f1": 100 * statistics.mean(parts[build][0].values()),
            "precision": 100 * statistics.mean(parts[build][1].values()),
            "recall": 100 * statistics.mean(parts[build][2].values()),
            "mean_words": statistics.mean(len((rows[i]["response"] or "").split()) for i in references),
            "median_words": statistics.median(len((rows[i]["response"] or "").split()) for i in references),
            "false_unanswerable": sum(says_unanswerable(rows[i]["response"] or "") for i in answerable),
        }
    for build in builds:
        out["minus_base"][build] = {}
        for k, name in enumerate(("f1", "precision", "recall")):
            r = paper_stats(parts[build][k], parts[base][k], papers)
            out["minus_base"][build][name] = {"difference": r["difference"], "ci95": r["ci95"]}
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    audit = json.loads((FT / "qasper_audit_inputs.json").read_text(encoding="utf-8"))["items"]
    references = {
        "qasper200": {i: {"paper_id": v["document"], "answers": v["answers"]} for i, v in audit.items()},
        "qasper_test": json.loads(TEST_REFERENCES.read_text(encoding="utf-8")),
    }
    summary = {}
    for study, (path, base, builds) in STUDIES.items():
        by: dict = defaultdict(lambda: defaultdict(dict))
        for r in read_jsonl(path):
            if r["task"] in references:
                by[r["task"]][r["model_key"]][r["item_id"]] = r
        summary[study] = {task: split(by[task], references[task], base, builds) for task in references}
        for task, s in summary[study].items():
            print(f"\n{study} {task}: {s['questions']} questions, {s['papers']} papers, {s['answerable']} answerable")
            for build, v in s["builds"].items():
                d = s["minus_base"].get(build, {})
                extra = "".join(f"  d{n[0].upper()} {x['difference']:+.1f} ({x['ci95'][0]:+.1f} to {x['ci95'][1]:+.1f})" for n, x in d.items())
                print(f"  {build:10s} F1 {v['f1']:5.2f} P {v['precision']:5.2f} R {v['recall']:5.2f} "
                      f"words {v['mean_words']:5.1f} false unanswerable {v['false_unanswerable']:4d}{extra}")
    OUT.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
