"""Analyse the ten builds on the unused Qasper papers as protocol.json fixes; offline, from the archived answers.

    python experiments/finetuning_qasper_fresh/03_analyze.py

Writes results/finetuning_qasper_fresh/summary.json. Refuses to run while any build is incomplete.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results/finetuning_qasper_fresh"
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


parts = load("precision_recall", ROOT / "experiments/finetuning_qasper/17_precision_recall.py")


def holm(p: list[float]) -> list[float]:
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    references = json.loads((RESULTS / "references.json").read_text(encoding="utf-8"))
    papers = {i: r["paper_id"] for i, r in references.items()}
    answerable = [i for i, r in references.items() if "unanswerable" not in r["answers"]]
    answers: dict = defaultdict(dict)
    for r in parts.read_jsonl(RESULTS / "answers.jsonl"):
        if r["item_id"] in answers[r["build"]]:
            raise SystemExit(f"Two answers of {r['build']} to {r['item_id']}")
        answers[r["build"]][r["item_id"]] = r
    for build in PROTOCOL["builds"]:
        if set(answers[build]) != set(references):
            raise SystemExit(f"{build}: {len(answers[build])} of {len(references)} answers")
    f1 = {b: {i: r["score"] for i, r in rows.items()} for b, rows in answers.items()}

    def contrast(text: str, ids=None) -> dict:
        a, b = text.split(" - ")
        keep = ids or list(references)
        return parts.paper_stats({i: f1[a][i] for i in keep}, {i: f1[b][i] for i in keep}, papers)

    primary = PROTOCOL["analysis"]["primary"].split(",")[0]
    secondary = PROTOCOL["analysis"]["secondary_holm"]
    others = ["lfm3_ft_s43 - lfm3_base", "lfm3_ft_s44 - lfm3_base", "ministral_v1_replay - ministral_base",
              "ministral_v2_replay - ministral_v2_ft", "lfm3_replay - lfm3_ft_s42"]
    tests = {c: contrast(c) for c in (primary, *secondary)}
    for c, p in zip(secondary, holm([tests[c]["p"] for c in secondary])):
        tests[c]["p_holm"] = p
    summary = {
        "primary": {primary: tests[primary]}, "secondary_holm": {c: tests[c] for c in secondary},
        "descriptive": {c: contrast(c) for c in others},
        "answerable_only": {"questions": len(answerable), **{c: contrast(c, answerable) for c in (primary, *secondary)}},
        "parts": {family: parts.split({b: answers[b] for b in answers if b.startswith(family)}, references, f"{family}_base",
                                      [b for b in PROTOCOL["builds"] if b.startswith(family) and not b.endswith("_base")])
                  for family in ("ministral", "lfm3")},
        "checks": {b: {"errors": sum(bool(r["error"]) for r in rows.values()),
                       "empty": sum(not r["response"].strip() for r in rows.values()),
                       "stopped_at_cap": sum(r["done_reason"] == "length" for r in rows.values()),
                       "median_seconds": statistics.median(r["latency_s"] for r in rows.values()),
                       "prompt_token_mismatches": sum(r["prompt_tokens"] != r["expected_prompt_tokens"] for r in rows.values())}
                   for b, rows in answers.items()},
    }
    (RESULTS / "summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    for title in ("primary", "secondary_holm", "descriptive"):
        print(f"\n{title}")
        for c, r in summary[title].items():
            print(f"  {c:40s} {r['a']:6.2f} - {r['b']:6.2f} = {r['difference']:+6.2f} ({r['ci95'][0]:+.2f} to {r['ci95'][1]:+.2f})"
                  f"  p {r['p']:.4g}" + (f"  Holm {r['p_holm']:.4g}" if "p_holm" in r else ""))
    for family, s in summary["parts"].items():
        print(f"\n{family}: {s['questions']} questions, {s['papers']} papers, {s['answerable']} with no unanswerable reference")
        for b, v in s["builds"].items():
            d = s["minus_base"].get(b, {})
            extra = "".join(f"  d{n[0].upper()} {x['difference']:+.1f} ({x['ci95'][0]:+.1f} to {x['ci95'][1]:+.1f})" for n, x in d.items() if n != "f1")
            print(f"  {b:20s} F1 {v['f1']:5.2f} P {v['precision']:5.2f} R {v['recall']:5.2f} words {v['mean_words']:5.1f} "
                  f"false unanswerable {v['false_unanswerable']:3d}{extra}")
    print("\nchecks", json.dumps(summary["checks"], indent=1))


if __name__ == "__main__":
    main()
