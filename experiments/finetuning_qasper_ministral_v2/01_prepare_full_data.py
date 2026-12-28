"""Build 100% full-paper train and validation splits for Ministral 3 3B v2.

Reuses the exact paper split and question order of the LFM3 / Ministral v1 study
(799 train papers / 2,294 questions; 89 held-out validation papers / 299 questions; seed 42),
rendering every example with the full paper (cropped head+tail to 6,112 tokens) to match
full-paper evaluation and remove missing-evidence RAG chunk noise.

Run with the CUDA venv (for the pinned transformers tokenizer):
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral_v2/01_prepare_full_data.py
"""
from __future__ import annotations

import json
import statistics
import sys

from v2common import (
    EOS, LFM_EOS, LFM_WORK, RAW, REPORTS, STUDY, WORK, all_answers, chat_prompt, check_template,
    fit_context, n_tokens, read_jsonl, render_paper, sha256, target_answer, tokenizer, user_prompt,
    write_jsonl,
)


def build_full(tok, papers: dict, rows: list[dict], include_all_answers: bool = False) -> list[dict]:
    qas = {(pid, qa["question_id"]): qa for pid, p in papers.items() for qa in p["qas"]}
    out = []
    for n, r in enumerate(rows):
        if n % 250 == 0:
            print(f"  {n}/{len(rows)}", flush=True)
        p, qa = papers[r["paper_id"]], qas[(r["paper_id"], r["question_id"])]
        answer = r["target"].removesuffix(LFM_EOS)
        assert r["target"].endswith(LFM_EOS) and answer == target_answer(qa), r["question_id"]
        q = qa["question"].strip()
        ctx, cropped = fit_context(tok, render_paper(p), q)
        user = user_prompt(ctx, q)
        prompt = chat_prompt(user)
        item = {
            "paper_id": r["paper_id"],
            "question_id": r["question_id"],
            "mode": "full",
            "prompt": prompt,
            "target": answer + EOS,
            "prompt_tokens": n_tokens(tok, prompt),
            "target_tokens": n_tokens(tok, answer + EOS),
            "cropped": cropped,
        }
        if include_all_answers:
            item["user"] = user
            item["answers"] = all_answers(qa)
        out.append(item)
    return out


def stats(values: list[int]) -> dict:
    return {"n": len(values), "sum": sum(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "max": max(values)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    tok = tokenizer()
    check_template(tok)
    papers = json.loads((RAW / "qasper-train-v0.3.json").read_text(encoding="utf-8"))

    print("train_full", flush=True)
    train = build_full(tok, papers, read_jsonl(LFM_WORK / "train.jsonl"), include_all_answers=False)
    write_jsonl(WORK / "train_full.jsonl", train)

    print("val_full", flush=True)
    val = build_full(tok, papers, read_jsonl(LFM_WORK / "val.jsonl"), include_all_answers=True)
    write_jsonl(WORK / "val_full.jsonl", val)

    manifest = {
        "study_id": STUDY,
        "examples": {"train_full": len(train), "val_full": len(val)},
        "train_prompt_tokens": stats([r["prompt_tokens"] for r in train]),
        "train_target_tokens": stats([r["target_tokens"] for r in train]),
        "train_cropped": sum(r["cropped"] for r in train),
        "val_prompt_tokens": stats([r["prompt_tokens"] for r in val]),
        "val_target_tokens": stats([r["target_tokens"] for r in val]),
        "val_cropped": sum(r["cropped"] for r in val),
        "val_gold_unanswerable": sum(any("unanswerable" in a.lower() for a in r["answers"]) for r in val),
        "sha256": {f: sha256(WORK / f) for f in ("train_full.jsonl", "val_full.jsonl")},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "v2_full_inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
