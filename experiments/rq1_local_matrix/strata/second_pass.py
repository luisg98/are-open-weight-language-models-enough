"""Second Strata pass over 50 items: which answers repeat, by prompt length, and the share of drafted tokens (post hoc).

An answer repeats when its reasoning and its final text are the same in both passes. Requests that Strata rejected in
both passes have no text to compare. Strata v0.2.34 reads short prompts two tokens at a time, as in decoding, and longer
ones in one batch. In these prompts the change falls between 68 and 69 tokens: the reading time of the first pass rises
up to 68 tokens and drops at 69.

    python experiments/rq1_local_matrix/strata/second_pass.py
"""
from __future__ import annotations

import json
import statistics
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/rq1_local_matrix"
STRATA = RESULTS / "strata_20261218"
OUT = STRATA / "posthoc_second_pass.json"
SHORT = 68  # longest prompt, in tokens, that Strata read two tokens at a time


def rows(path: Path) -> dict[tuple[str, str], dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {(r["benchmark"], r["item_id"]): r for r in map(json.loads, filter(str.strip, lines))}


def exact_mcnemar(a: int, b: int) -> float:
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2**n) if n else 1.0


def main() -> None:
    first, second = rows(STRATA / "predictions.jsonl"), rows(STRATA / "repeat_predictions.jsonl")
    ollama = rows(RESULTS / "qwen4_desktop_20261206/predictions.jsonl")
    assert len(first) == 1241 and set(first) == set(ollama) and len(second) == 50 and set(second) <= set(first)

    def repeated(keys: list[tuple[str, str]]) -> dict:
        answered = [k for k in keys if not first[k]["error"] and not second[k]["error"]]
        same = [k for k in answered if all(first[k][f] == second[k][f] for f in ("thinking", "response"))]
        return {"items": len(keys), "answered_twice": len(answered), "same_text": len(same),
                "same_score": sum(first[k]["score"] == second[k]["score"] for k in answered)}

    def scores(keys: list[tuple[str, str]]) -> dict:
        s, o = [first[k]["score"] for k in keys], [ollama[k]["score"] for k in keys]
        only_strata, only_ollama = sum(x > y for x, y in zip(s, o)), sum(x < y for x, y in zip(s, o))
        return {"items": len(keys), "strata": round(100 * statistics.mean(s), 1), "ollama": round(100 * statistics.mean(o), 1),
                "only_strata": only_strata, "only_ollama": only_ollama, "p": round(exact_mcnemar(only_strata, only_ollama), 3)}

    # A rejected request has no token count; both rejected items are long documents.
    short = [k for k in second if (second[k]["prompt_tokens"] or SHORT + 1) <= SHORT]
    ifeval = [k for k in first if k[0] == "ifeval"]
    served = [r for r in first.values() if not r["error"]]
    reading = {n: [r["timings"]["prompt_ms"] for r in served if r["prompt_tokens"] == n] for n in (SHORT, SHORT + 1)}
    accepted, output = sum(r["timings"].get("draft_n_accepted", 0) for r in served), sum(r["eval_count"] for r in served)
    result = {
        "second_pass": {b: repeated([k for k in second if k[0] == b]) for b in sorted({k[0] for k in second})},
        "second_pass_by_prompt_length": {f"up_to_{SHORT}_tokens": repeated(short),
                                         "longer": repeated([k for k in second if k not in short])},
        "short_prompts_by_benchmark": {b: sum(k[0] == b for k in short) for b in sorted({k[0] for k in short})},
        "median_reading_ms_by_prompt_tokens": {str(n): round(statistics.median(ms), 1) for n, ms in reading.items()},
        "first_pass_ifeval_scores": {
            f"up_to_{SHORT}_tokens": scores([k for k in ifeval if first[k]["prompt_tokens"] <= SHORT]),
            "longer": scores([k for k in ifeval if first[k]["prompt_tokens"] > SHORT])},
        "drafted_by_prompt_lookup": {
            "requests_with_drafts": sum(r["timings"].get("draft_n", 0) > 0 for r in served), "requests": len(served),
            "accepted_tokens": accepted, "output_tokens": output, "percent": round(100 * accepted / output, 1)},
    }
    OUT.write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
