"""Post-hoc Qasper diagnostic, chosen after the results were known.

For each model, count the answers that say "unanswerable", using the scorer's normalization
(document_protocol.exact) and JSON reader (output_object): on the questions that every annotator marked as
unanswerable, where this is the correct answer, and on the questions that the paper does answer. The share of
complete answers in analysis.json does not show how selectively each model abstained.

Run with Python:  python experiments/document_tasks/abstentions.py
"""
from __future__ import annotations

import json

from common import OUT, exact, journal, journal_path, models, output_object, read_json


def abstained(row):
    answer = output_object(row.get("response") or "").get("answer")
    return isinstance(answer, str) and exact(answer) == exact("unanswerable")


def main():
    items = {it["id"]: it for it in read_json(OUT / "inputs.json")["qasper"]["items"]}
    unanswerable = {i for i, it in items.items() if it["unanswerable"]}
    result = {"note": __doc__.strip().splitlines()[0], "questions": len(items),
              "unanswerable_questions": len(unanswerable),
              "answerable_questions": len(items) - len(unanswerable), "models": {}}
    for model in models():
        rows = journal(journal_path(model, "qasper"))
        if {r["id"] for r in rows} != set(items):
            raise SystemExit(f"{model['key']}: the answers do not match the {len(items)} questions")
        without = [r for r in rows if r["id"] in unanswerable]
        with_answer = [r for r in rows if r["id"] not in unanswerable]
        correct = sum(abstained(r) for r in without)
        wrong = sum(abstained(r) for r in with_answer)
        result["models"][model["key"]] = {
            "group": model["group"],
            "abstained_unanswerable": correct,
            "abstained_answerable": wrong,
            "share_of_abstentions_correct": correct / (correct + wrong) if correct + wrong else None,
            "complete_unanswerable": sum(bool(r["success"]) for r in without),
            "complete_answerable": sum(bool(r["success"]) for r in with_answer),
        }
    path = OUT / "posthoc_abstentions.json"
    path.write_bytes((json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    n0, n1 = result["unanswerable_questions"], result["answerable_questions"]
    for key, m in result["models"].items():
        share = m["share_of_abstentions_correct"]
        print(f"{key:14s} abstained {m['abstained_unanswerable']:3d}/{n0} unanswerable, {m['abstained_answerable']:3d}/{n1} answerable, "
              f"correct {'-' if share is None else f'{share:.1%}'}; "
              f"complete {m['complete_unanswerable']:3d} + {m['complete_answerable']:3d} ({m['complete_answerable'] / n1:.1%} of the answerable)")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
