"""Exact paired McNemar tests on the 527 EU-MMLU questions, Holm-adjusted over the six pairs.

Reads the archived predictions of the two EU-MMLU runs (300 + 227 questions) and the pinned answer
key; a response counts as correct only if it is exactly the right letter. As a format sensitivity, the same tests are repeated reading
only the first character of each response, the rule used for the fine-tuning retention check.
Offline and deterministic:

    python experiments/rq2_portuguese/eu_mmlu/paired_tests.py
"""
import json
from itertools import combinations
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUNS = ("eu_mmlu_additional_300_20261107", "eu_mmlu_remaining_227_20261107")


def mcnemar(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)


def main() -> None:
    key = {t["id"]: t["expected"] for t in json.loads((ROOT / "data/eu_mmlu_ptpt/tasks.json").read_text(encoding="utf-8"))}
    correct: dict[str, dict[str, bool]] = {}
    first: dict[str, dict[str, bool]] = {}
    for run in RUNS:
        lines = (ROOT / "results/rq2_portuguese/eu_mmlu/runs" / run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        for line in filter(str.strip, lines):
            r = json.loads(line)
            ok = r.get("status") == "ok" and (r.get("output_text") or "").strip() == key[r["task_id"]]
            correct.setdefault(r["model"], {})[r["task_id"]] = ok
            lead = r.get("status") == "ok" and (r.get("output_text") or "").strip()[:1] == key[r["task_id"]]
            first.setdefault(r["model"], {})[r["task_id"]] = lead
    subject = {t["id"]: t["difficulty"] for t in json.loads((ROOT / "data/eu_mmlu_ptpt/tasks.json").read_text(encoding="utf-8"))}
    for model, items in correct.items():
        assert len(items) == 527, (model, len(items))
        by_subject: dict[str, list[bool]] = {}
        for task, ok in items.items():
            by_subject.setdefault(subject[task], []).append(ok)
        macro = sum(sum(v) / len(v) for v in by_subject.values()) / len(by_subject)
        print(f"{model}: {sum(items.values())}/527 ({100 * sum(items.values()) / 527:.1f}%); "
              f"equal weight per subject ({len(by_subject)} subjects): {100 * macro:.1f}%")

    for label, scores in (("exact letter", correct), ("first character", first)):
        if scores is first:
            print("\nfirst character of the response:")
            for model, items in scores.items():
                print(f"{model}: {sum(items.values())}/527 ({100 * sum(items.values()) / 527:.1f}%)")
        rows = []
        for a, b in combinations(sorted(scores), 2):
            only_a = sum(scores[a][i] and not scores[b][i] for i in scores[a])
            only_b = sum(scores[b][i] and not scores[a][i] for i in scores[a])
            rows.append((mcnemar(only_a, only_b), a, b, only_a, only_b))
        rows.sort()
        adjusted = 0.0
        print(f"\n{label}: pair | discordant (a only / b only) | exact p | Holm-adjusted p (6 pairs)")
        for i, (p, a, b, only_a, only_b) in enumerate(rows):
            adjusted = min(1.0, max(adjusted, (len(rows) - i) * p))
            print(f"{a} vs {b} | {only_a} / {only_b} | {p:.4f} | {adjusted:.4f}")

    # Desktop re-run: the eight-bit builds converted from the official weights,
    # exact McNemar without adjustment, under both reading rules.
    desktop = [json.loads(line) for line in (ROOT / "results/rq2_portuguese/eu_mmlu/eu_mmlu_desktop_20261204_predictions.jsonl")
               .read_text(encoding="utf-8").splitlines() if line.strip()]
    pair = ("amalia-official:q8_0", "eurollm-official:q8_0")
    for label, width in (("exact letter", None), ("first character", 1)):
        marks = {m: {} for m in pair}
        for r in desktop:
            if r["model"] in marks:
                text = (r.get("output_text") or "").strip()
                marks[r["model"]][r["task_id"]] = not r.get("error") and (text[:width] if width else text) == key[r["task_id"]]
        a, b = (marks[m] for m in pair)
        assert len(a) == len(b) == 527
        only_a = sum(a[i] and not b[i] for i in a)
        only_b = sum(b[i] and not a[i] for i in a)
        print(f"\ndesktop official Q8_0, {label}: AMALIA {100 * sum(a.values()) / 527:.1f}%, EuroLLM {100 * sum(b.values()) / 527:.1f}%, "
              f"discordant {only_a} / {only_b}, exact p {mcnemar(only_a, only_b):.4f}")


if __name__ == "__main__":
    main()
