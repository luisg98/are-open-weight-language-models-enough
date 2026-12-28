"""Paired tests on HumanEval+ for the four desktop configurations.

Same method as the laptop matrix (analyze_matrix.py): exact McNemar tests, Holm's correction over the six pairs, and tiers
formed against each tier's leader. Reads the answers of desktop_humaneval.py and the scores that score_desktop_humaneval.py
wrote on the laptop, and checks that each score belongs to the answer next to it. Offline and deterministic:

    python experiments/rq1_local_matrix/analyze_desktop_humaneval.py

Writes results/rq1_local_matrix/rtx_humaneval_20261228/analysis.json.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import paired_tests_paper_level as tests

RUN = tests.a.REPORTS / "rtx_humaneval_20261228"
MODELS = ["qwen4_35b", "gemma4_26b", "eurollm_22b", "gptoss_20b"]


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (RUN / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    items = json.loads((RUN / "protocol.json").read_text(encoding="utf-8"))["items"]
    assert len(items) == len(set(items)) == 164
    control = json.loads((RUN / "scores_summary.json").read_text(encoding="utf-8"))["control_reproduced"]
    assert control == "164/164", control
    vectors, empty = {}, {}
    for model in MODELS:
        answers = {r["item_id"]: r for r in rows(f"{model}_predictions.jsonl")}
        scores = {r["item_id"]: r for r in rows(f"{model}_scores.jsonl")}
        assert set(answers) == set(scores) == set(items), model
        for i in items:
            assert scores[i]["answer_sha256"] == hashlib.sha256(answers[i]["response"].encode("utf-8")).hexdigest(), (model, i)
        vectors[model] = np.array([float(scores[i]["score"]) for i in items])
        empty[model] = [i for i in items if not answers[i]["response"].strip()]
    result = tests.pairwise(vectors, "humaneval_plus")
    tests.show("Desktop, HumanEval+ (164 problems)", result)
    report = {"method": __doc__.strip().splitlines()[0], "items": 164,
              "solved": {m: int(v.sum()) for m, v in vectors.items()}, "empty_answers": empty, **result}
    (RUN / "analysis.json").write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
