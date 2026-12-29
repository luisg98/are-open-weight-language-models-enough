"""Sensitivity of the European IFEval PT results to the language detector and the output cap.

Rescores the archived responses (no model is run) with
the vendored European IFEval scorer and the same py3langid fallback used in the original run, checks
that the archived strict prompt counts are reproduced, and repeats the eight pre-specified McNemar
contrasts (Holm-adjusted within the family) plus AMALIA against Qwen3-4B-Instruct-2507:

- on all 541 prompts (the published result);
- without the 122 prompts that carry a response-language instruction, the only ones that the
  language detector can affect;
- without the prompts on which either configuration of a pair reached the 1,024-token output cap
  or failed;
- with both exclusions;
- on the 406 prompts outside the first run. The eight contrasts were first recorded with the results of a
  135-prompt sample, whose responses were reused when the run was extended to all 541 prompts, so only these
  406 are independent of that first look.

    python experiments/rq2_portuguese/european_ifeval_pt/sensitivity.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import nltk

ROOT = Path(__file__).resolve().parents[3]
VENDOR = ROOT / "data" / "european_ifeval_pt"
sys.path.insert(0, str(VENDOR))
nltk.data.path.insert(0, str(ROOT / "data/external/nltk_data"))  # download_data.py

from evaluation import evaluation_main, language_detector  # noqa: E402

RESULTS = ROOT / "results" / "rq2_portuguese" / "european_ifeval_pt"
PREDICTIONS = RESULTS / "european_ifeval_pt_full541_predictions.jsonl"
SUMMARY = RESULTS / "european_ifeval_pt_full541.json"

PRESPECIFIED = [  # the eight pre-specified contrasts of the original analysis
    ("amalia_dpo_hf_sys", "amalia"),
    ("amalia_dpo_hf_sys", "llama"),
    ("amalia_dpo_hf_sys", "qwen"),
    ("amalia_dpo_hf_sys", "eurollm"),
    ("amalia", "eurollm"),
    ("ministral3_8b", "amalia_dpo_hf_sys"),
    ("ministral3_8b", "qwen"),
    ("qwen3_4b_inst", "qwen"),
]
EXTRA = [("amalia_dpo_hf_sys", "qwen3_4b_inst")]  # not pre-specified


def use_fallback_detector() -> None:
    """The py3langid fallback of the original run (experiments/.../extend_full541.py)."""
    import py3langid

    def detect(value: str):
        if not value or not value.strip():
            raise language_detector.LanguageDetectionError("empty response")
        text = language_detector._build_language_detection_text(value)
        if not text:
            raise language_detector.LanguageDetectionError("empty response after preprocessing")
        lang, _ = py3langid.classify(text)
        return language_detector.LanguagePrediction(repo_code=lang, glotlid_label=f"py3langid:{lang}",
                                                    confidence=1.0)

    language_detector.detect = detect


def mcnemar(x: list[bool], y: list[bool]) -> float:
    b = sum(1 for p, q in zip(x, y) if p and not q)
    c = sum(1 for p, q in zip(x, y) if q and not p)
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=pvals.__getitem__)
    out, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        out[i] = min(1.0, running)
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # the scorer echoes model responses
    use_fallback_detector()
    inputs = []
    for line in (VENDOR / "data" / "pt.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            ex = json.loads(line)
            inputs.append(evaluation_main.InputExample(key=ex["key"], instruction_id_list=ex["instruction_id_list"],
                                                       prompt=ex["prompt"], kwargs=ex["kwargs"]))
    rows = [json.loads(line) for line in PREDICTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    models = sorted({r["model_key"] for r in rows})
    passed, troubled = {}, {}
    for m in models:
        mine = {r["key"]: r for r in rows if r["model_key"] == m}
        assert len(mine) == len(inputs)
        responses = {ex.prompt: mine[ex.key]["response"] or "" for ex in inputs}
        passed[m] = {ex.key: evaluation_main.test_instruction_following_strict(ex, responses).follow_all_instructions
                     for ex in inputs}
        troubled[m] = {ex.key for ex in inputs if mine[ex.key]["done_reason"] != "stop"}

    published = {s["model_key"]: s["strict_prompt_pass"] for s in json.loads(SUMMARY.read_text(encoding="utf-8"))["models"]}
    for m in models:
        assert sum(passed[m].values()) == published[m], (m, sum(passed[m].values()), published[m])
    print("Archived strict prompt counts reproduced for all", len(models), "configurations.")

    language = {ex.key for ex in inputs if any(i.startswith("language:") for i in ex.instruction_id_list)}
    print(f"Prompts with a response-language instruction: {len(language)} of {len(inputs)}")
    for m in models:
        print(f"  {m}: capped or failed on {len(troubled[m])} prompts")

    # Every configuration but Llama starts its journal with the 135 prompts of the first run; Llama's cache held 59 more.
    openings = {frozenset([r["key"] for r in rows if r["model_key"] == m][:135]) for m in models if m != "llama"}
    assert len(openings) == 1
    first_run = next(iter(openings))
    assert len(first_run) == 135

    keys = [ex.key for ex in inputs]
    variants = {
        "all prompts": lambda a, b: keys,
        "without language instructions": lambda a, b: [k for k in keys if k not in language],
        "without capped or failed responses": lambda a, b: [k for k in keys if k not in troubled[a] | troubled[b]],
        "both exclusions": lambda a, b: [k for k in keys if k not in language | troubled[a] | troubled[b]],
        "outside the first 135 prompts": lambda a, b: [k for k in keys if k not in first_run],
    }
    report = {}
    for name, select in variants.items():
        print(f"\n{name}")
        rows_out, raw = [], []
        for a, b in PRESPECIFIED + EXTRA:
            ks = select(a, b)
            x, y = [passed[a][k] for k in ks], [passed[b][k] for k in ks]
            p = mcnemar(x, y)
            rows_out.append({"first": a, "second": b, "n": len(ks), "first_rate": 100 * sum(x) / len(ks),
                             "second_rate": 100 * sum(y) / len(ks), "difference": 100 * (sum(x) - sum(y)) / len(ks),
                             "p_exact": p})
            raw.append(p)
        for row, q in zip(rows_out, holm(raw[:len(PRESPECIFIED)]) + [None]):
            row["p_holm_prespecified"] = q
            q_text = f"Holm {q:.2g}" if q is not None else "not pre-specified"
            print(f"  {row['first']} vs {row['second']} (n={row['n']}): {row['first_rate']:.1f} vs "
                  f"{row['second_rate']:.1f}, diff {row['difference']:+.1f}, p {row['p_exact']:.2g}, {q_text}")
        report[name] = rows_out
    out = RESULTS / "european_ifeval_pt_sensitivity.json"
    out.write_bytes((json.dumps(report, indent=2) + "\n").encode("utf-8"))
    print(f"\nwritten {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
