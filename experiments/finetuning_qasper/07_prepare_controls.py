"""Build the prompts of the answer-format control for the Qasper experiment (CPU only, no model run).

The LongBench Qasper prompt already asks twice for a
concise answer without explanation, and the base model still answered at greater length than the
adapted one. The control adds three answered examples from the Qasper training split (a short
extracted span, a yes/no question and an unanswerable question, chosen deterministically) right
before the evaluation question, and re-crops each article with the experiment's head-and-tail rule
so that the longer prompt still fits the 6,112-token budget. Retrieval prompts reuse the archived
chunk selection, so no embedding is computed. Writes work/eval_prompts_fewshot.jsonl and records
the examples in results/finetuning_qasper/qasper_fewshot_examples.json.

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/07_prepare_controls.py
"""
from __future__ import annotations

import json
import sys

from common import (BUDGET, EVAL_ITEMS, HF_BASE, RAW, REPORTS, WORK, chat_prompt, chunks, lb_template,
                    n_tokens, read_jsonl, target_answer, write_jsonl)

TAIL = "\n\nQuestion: {input}\n\nAnswer:"


def pick_examples(papers: dict) -> list[dict]:
    """First span (<= 4 words), yes/no and unanswerable questions, scanning papers in id order."""
    wanted = {"span": None, "yes_no": None, "unanswerable": None}
    for pid in sorted(papers):
        for qa in papers[pid]["qas"]:
            answer = target_answer(qa)
            if answer is None:
                continue
            kind = ("unanswerable" if answer == "unanswerable" else
                    "yes_no" if answer in ("yes", "no") else "span")
            first = qa["answers"][0]["answer"]
            if kind == "span" and (len(answer.split()) > 4 or not first["extractive_spans"]):
                continue
            if wanted[kind] is None:
                wanted[kind] = {"paper_id": pid, "question_id": qa["question_id"],
                                "question": qa["question"].strip(), "answer": answer, "kind": kind}
        if all(wanted.values()):
            break
    return [wanted["span"], wanted["yes_no"], wanted["unanswerable"]]


def template_with(examples: list[dict]) -> str:
    base = lb_template()
    assert base.count(TAIL) == 1, "LongBench Qasper template changed"
    block = "Examples of answers to questions about other articles:\n\n" + "".join(
        f"Question: {e['question']}\nAnswer: {e['answer']}\n\n" for e in examples)
    return base.replace(TAIL, "\n\n" + block + TAIL.lstrip("\n"))


def fit(tok, template: str, context: str, question: str) -> tuple[str, bool]:
    """common.fit_context with the extended template: crop head and tail until the prompt fits."""
    def size(ctx: str) -> int:
        return n_tokens(tok, chat_prompt(tok, template.format(context=ctx, input=question)))
    if size(context) <= BUDGET:
        return context, False
    low, high, best = 0, len(context), ""
    while low <= high:
        keep = (low + high) // 2
        left, right = (keep + 1) // 2, keep // 2
        crop = context[:left] + (context[-right:] if right else "")
        if size(crop) <= BUDGET:
            best, low = crop, keep + 1
        else:
            high = keep - 1
    return best, True


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(HF_BASE))
    papers = json.loads((RAW / "qasper-train-v0.3.json").read_text(encoding="utf-8"))
    examples = pick_examples(papers)
    template = template_with(examples)
    original = {r["item_id"]: r for r in read_jsonl(WORK / "eval_prompts.jsonl")}
    rows = []
    for it in read_jsonl(EVAL_ITEMS):
        q = it["input"]
        full_ctx, full_cropped = fit(tok, template, it["context"], q)
        rag_source = "\n\n".join(chunks(it["context"])[i] for i in original[it["item_id"]]["rag_chunks"])
        rag_ctx, rag_cropped = fit(tok, template, rag_source, q)
        rows.append({
            "item_id": it["item_id"],
            "full_user": template.format(context=full_ctx, input=q), "full_cropped": full_cropped,
            "full_tokens": n_tokens(tok, chat_prompt(tok, template.format(context=full_ctx, input=q))),
            "rag_user": template.format(context=rag_ctx, input=q), "rag_cropped": rag_cropped,
            "rag_tokens": n_tokens(tok, chat_prompt(tok, template.format(context=rag_ctx, input=q))),
        })
    write_jsonl(WORK / "eval_prompts_fewshot.jsonl", rows)
    record = {"examples": examples, "template": template, "items": len(rows),
              "full_cropped": sum(r["full_cropped"] for r in rows),
              "rag_cropped": sum(r["rag_cropped"] for r in rows),
              "max_full_tokens": max(r["full_tokens"] for r in rows),
              "max_rag_tokens": max(r["rag_tokens"] for r in rows), "budget": BUDGET}
    (REPORTS / "qasper_fewshot_examples.json").write_bytes(
        (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(json.dumps({k: v for k, v in record.items() if k != "template"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
