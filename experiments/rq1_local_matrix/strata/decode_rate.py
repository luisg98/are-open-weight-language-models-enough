"""Generation speed of Qwen4-35B-A3B under Strata and Ollama on the desktop, on the same requests (post hoc).

Uses the 1230 of the 1241 pairs in which both engines answered. The decode rate of a request is its generated
tokens over the engine's own generation time (Strata: timings.predicted_ms; Ollama: eval_duration), and the result
is the median over requests, as in the laptop table.

    python experiments/rq1_local_matrix/strata/decode_rate.py
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results/rq1_local_matrix"
STRATA = RESULTS / "strata_20261218"
OUT = STRATA / "posthoc_decode_rate.json"


def rows(path: Path) -> dict[tuple[str, str], dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {(r["benchmark"], r["item_id"]): r for r in map(json.loads, filter(str.strip, lines))}


def main() -> None:
    strata, ollama = rows(STRATA / "predictions.jsonl"), rows(RESULTS / "qwen4_desktop_20261206/predictions.jsonl")
    assert set(strata) == set(ollama) and len(strata) == 1241
    pairs = [k for k in strata if not strata[k]["error"] and not ollama[k]["error"]]
    assert len(pairs) == 1230, len(pairs)
    for k in pairs:
        assert strata[k]["timings"]["predicted_n"] == strata[k]["eval_count"], k

    def summary(keys: list[tuple[str, str]]) -> dict:
        return {"pairs": len(keys),
                "strata_median_tok_s": round(statistics.median(
                    strata[k]["eval_count"] / strata[k]["timings"]["predicted_ms"] * 1e3 for k in keys), 1),
                "ollama_median_tok_s": round(statistics.median(ollama[k]["eval_count"] / ollama[k]["eval_s"] for k in keys), 1)}

    result = {"all": summary(pairs), "by_benchmark": {b: summary([k for k in pairs if k[0] == b])
                                                      for b in sorted({k[0] for k in pairs})}}
    OUT.write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
