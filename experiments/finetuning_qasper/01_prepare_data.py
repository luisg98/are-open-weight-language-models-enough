"""Build the training/validation examples and the frozen evaluation prompts (protocol.json).

Run with the CUDA venv (needs transformers + numpy) while Ollama serves embeddinggemma:
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/01_prepare_data.py
Writes to ~/.cache/qasper-ft/work: train.jsonl, val.jsonl, eval_prompts.jsonl, prepare_manifest.json.
"""
from __future__ import annotations

import json
import random
import statistics
import sys

from common import (EVAL_ITEMS, HF_BASE, PROTOCOL, RAW, WORK, chat_prompt, fit_context, n_tokens,
                    read_jsonl, render_paper, retrieve, sha256, target_answer, user_prompt, write_jsonl)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(HF_BASE))

    train_json = RAW / "qasper-train-v0.3.json"
    assert sha256(train_json) == PROTOCOL["training_data"]["sha256_train_json"]
    assert sha256(EVAL_ITEMS) == PROTOCOL["evaluation_items"]["sha256"]
    papers = json.loads(train_json.read_text(encoding="utf-8"))

    # Template check: the full conversation must equal prompt + answer + <|im_end|>.
    probe_user = user_prompt("CONTEXT", "QUESTION")
    full = tok.apply_chat_template([{"role": "user", "content": probe_user},
                                    {"role": "assistant", "content": "ANSWER"}],
                                   tokenize=False, enable_thinking=False)
    assert full.startswith(chat_prompt(tok, probe_user) + "ANSWER<|im_end|>"), full[-120:]

    rng = random.Random(42)
    pids = sorted(papers)
    rng.shuffle(pids)
    n_val = round(0.1 * len(pids))
    val_ids = set(pids[:n_val])

    cache: dict = {}
    rows = {"train": [], "val": []}
    dropped = 0
    mode_rng = random.Random(42)
    for n_done, pid in enumerate(sorted(papers)):
        if n_done % 100 == 0:
            print(f"{n_done}/{len(papers)} papers ({len(rows['train'])} train / {len(rows['val'])} val)", flush=True)
        p = papers[pid]
        context = render_paper(p)
        for qa in p["qas"]:
            ans = target_answer(qa)
            mode = "full" if mode_rng.random() < 0.5 else "rag"
            if ans is None:
                dropped += 1
                continue
            q = qa["question"].strip()
            if mode == "full":
                ctx, cropped = fit_context(tok, context, q)
                chunk_ids = None
            else:
                ctx, chunk_ids = retrieve(context, q, cache)
                ctx, cropped = fit_context(tok, ctx, q)
            prompt = chat_prompt(tok, user_prompt(ctx, q))
            rows["val" if pid in val_ids else "train"].append({
                "paper_id": pid, "question_id": qa["question_id"], "mode": mode,
                "prompt": prompt, "target": ans + "<|im_end|>",
                "prompt_tokens": n_tokens(tok, prompt), "cropped": cropped, "chunks": chunk_ids,
            })

    write_jsonl(WORK / "train.jsonl", rows["train"])
    write_jsonl(WORK / "val.jsonl", rows["val"])

    eval_rows = []
    for it in read_jsonl(EVAL_ITEMS):
        q = it["input"]
        full_ctx, full_cropped = fit_context(tok, it["context"], q)
        rag_ctx, chunk_ids = retrieve(it["context"], q, cache)
        rag_ctx, rag_cropped = fit_context(tok, rag_ctx, q)
        eval_rows.append({
            "item_id": it["item_id"],
            "full_user": user_prompt(full_ctx, q), "full_cropped": full_cropped,
            "full_tokens": n_tokens(tok, chat_prompt(tok, user_prompt(full_ctx, q))),
            "rag_user": user_prompt(rag_ctx, q), "rag_cropped": rag_cropped, "rag_chunks": chunk_ids,
            "rag_tokens": n_tokens(tok, chat_prompt(tok, user_prompt(rag_ctx, q))),
            "n_chunks": len(it["context"].split()) // 200 + 1,
        })
    write_jsonl(WORK / "eval_prompts.jsonl", eval_rows)

    def stats(rs, key):
        v = [r[key] for r in rs]
        return {"n": len(v), "mean": statistics.mean(v), "median": statistics.median(v), "max": max(v)}

    manifest = {
        "study_id": PROTOCOL["study_id"],
        "papers": {"train": len(pids) - n_val, "val": n_val},
        "examples": {k: len(v) for k, v in rows.items()}, "dropped_no_answer": dropped,
        "mode_counts": {k: {m: sum(r["mode"] == m for r in v) for m in ("full", "rag")} for k, v in rows.items()},
        "train_prompt_tokens": stats(rows["train"], "prompt_tokens"),
        "train_cropped": sum(r["cropped"] for r in rows["train"]),
        "eval_full_tokens": stats(eval_rows, "full_tokens"),
        "eval_rag_tokens": stats(eval_rows, "rag_tokens"),
        "eval_full_cropped": sum(r["full_cropped"] for r in eval_rows),
        "eval_rag_cropped": sum(r["rag_cropped"] for r in eval_rows),
        "sha256": {n: sha256(WORK / n) for n in ("train.jsonl", "val.jsonl", "eval_prompts.jsonl")},
    }
    (WORK / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
