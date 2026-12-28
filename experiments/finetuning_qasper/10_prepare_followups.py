"""Prepare the prompts of the follow-up Qasper studies.

1. The Qasper v0.3 test split, which no earlier step used: every question of its papers that has a
   reference answer, with the paper rendered from Qasper's JSON exactly as for training, as a
   full-paper prompt (head-and-tail crop to the 6,112-token budget) and as a retrieval prompt (seven
   200-word chunks chosen by EmbeddingGemma), as 01_prepare_data.py builds the training prompts. The
   references are every annotator's answer, rendered as target_answer renders the training target,
   and F1 takes the best match over them, as LongBench does over its answer lists.
2. Context-limited prompts for the 200 LongBench items: the full paper cropped (head and tail) to the
   token length of the same item's retrieval prompt, so that the paper and the retrieved passages are
   compared at the same input length, as for a model whose context cannot hold the paper.

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/10_prepare_followups.py

Writes ~/.cache/qasper-ft/work/test_prompts.jsonl and eval_prompts_cropped.jsonl, and records the
counts and hashes in results/finetuning_qasper/qasper_followups_inputs.json. Idempotent.
"""
from __future__ import annotations

import json
import statistics
import sys

from common import (EVAL_ITEMS, HF_BASE, RAW, REPORTS, WORK, chat_prompt, fit_context, n_tokens, read_jsonl,
                    render_paper, retrieve, sha256, user_prompt, write_jsonl)

TEST_JSON = RAW / "qasper-test-v0.3.json"
TEST_PROMPTS = WORK / "test_prompts.jsonl"
CROPPED = WORK / "eval_prompts_cropped.jsonl"
RECORD = REPORTS / "qasper_followups_inputs.json"


def annotator_answers(qa: dict) -> list[str]:
    """Each annotator's answer, rendered with the precedence of common.target_answer."""
    out = []
    for ann in qa["answers"]:
        a = ann["answer"]
        if a["unanswerable"]:
            text = "unanswerable"
        elif a["yes_no"] is not None:
            text = "yes" if a["yes_no"] else "no"
        else:
            spans = [s.strip() for s in a["extractive_spans"] if s and s.strip()]
            text = ", ".join(spans) if spans else (a["free_form_answer"] or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def crop_to(tok, context: str, question: str, budget: int) -> str:
    """Longest head-and-tail crop whose chat-rendered prompt has at most `budget` tokens."""
    if n_tokens(tok, chat_prompt(tok, user_prompt(context, question))) <= budget:
        return context
    low, high, best = 0, len(context), ""
    while low <= high:
        keep = (low + high) // 2
        left, right = (keep + 1) // 2, keep // 2
        crop = context[:left] + (context[-right:] if right else "")
        if n_tokens(tok, chat_prompt(tok, user_prompt(crop, question))) <= budget:
            best, low = crop, keep + 1
        else:
            high = keep - 1
    return best


def stats(values: list[int]) -> dict:
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values), "max": max(values)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(HF_BASE))
    cache: dict = {}

    if not TEST_PROMPTS.exists():
        papers = json.loads(TEST_JSON.read_text(encoding="utf-8"))
        rows, skipped = [], 0
        for n, pid in enumerate(sorted(papers)):
            if n % 50 == 0:
                print(f"test split: {n}/{len(papers)} papers, {len(rows)} questions", flush=True)
            context = render_paper(papers[pid])
            for qa in papers[pid]["qas"]:
                refs = annotator_answers(qa)
                if not refs:
                    skipped += 1
                    continue
                q = qa["question"].strip()
                full_ctx, full_cropped = fit_context(tok, context, q)
                rag_ctx, chunk_ids = retrieve(context, q, cache)
                rag_ctx, rag_cropped = fit_context(tok, rag_ctx, q)
                rows.append({
                    "item_id": qa["question_id"], "paper_id": pid, "input": q, "answers": refs,
                    "full_user": user_prompt(full_ctx, q), "full_cropped": full_cropped,
                    "full_tokens": n_tokens(tok, chat_prompt(tok, user_prompt(full_ctx, q))),
                    "rag_user": user_prompt(rag_ctx, q), "rag_cropped": rag_cropped, "rag_chunks": chunk_ids,
                    "rag_tokens": n_tokens(tok, chat_prompt(tok, user_prompt(rag_ctx, q))),
                })
        assert len({r["item_id"] for r in rows}) == len(rows)
        write_jsonl(TEST_PROMPTS, rows)
        print(f"test split: {len(rows)} questions from {len({r['paper_id'] for r in rows})} papers "
              f"({skipped} without a reference answer skipped)", flush=True)

    if not CROPPED.exists():
        items = {x["item_id"]: x for x in read_jsonl(EVAL_ITEMS)}
        rows = []
        for p in read_jsonl(WORK / "eval_prompts.jsonl"):
            it = items[p["item_id"]]
            crop = crop_to(tok, it["context"], it["input"], p["rag_tokens"])
            rows.append({"item_id": p["item_id"], "cropped_user": user_prompt(crop, it["input"]),
                         "cropped_tokens": n_tokens(tok, chat_prompt(tok, user_prompt(crop, it["input"]))),
                         "rag_tokens": p["rag_tokens"], "full_tokens": p["full_tokens"]})
        write_jsonl(CROPPED, rows)
        print(f"context-limited prompts: {len(rows)} items", flush=True)

    test = read_jsonl(TEST_PROMPTS)
    cropped = read_jsonl(CROPPED)
    record = {
        "test_json_sha256": sha256(TEST_JSON),
        "test_questions": len(test), "test_papers": len({r["paper_id"] for r in test}),
        "references_per_question": stats([len(r["answers"]) for r in test]),
        "test_full_tokens": stats([r["full_tokens"] for r in test]),
        "test_rag_tokens": stats([r["rag_tokens"] for r in test]),
        "test_full_cropped": sum(r["full_cropped"] for r in test),
        "cropped_tokens": stats([r["cropped_tokens"] for r in cropped]),
        "cropped_over_rag": sum(r["cropped_tokens"] > r["rag_tokens"] for r in cropped),
        "sha256": {p.name: sha256(p) for p in (TEST_PROMPTS, CROPPED)},
    }
    RECORD.write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
