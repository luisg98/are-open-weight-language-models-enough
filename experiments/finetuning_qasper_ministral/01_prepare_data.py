"""Re-render the LFM3 study's examples and evaluation inputs for Ministral 3 3B (protocol.json, "data").

The training and validation examples are those of the LFM3 run (same papers, questions, targets, full-paper or
passage assignment and stored passage indices); only the chat format and the token budget's tokenizer change.
No embedding call is made: the passages are rebuilt from their stored indices.

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/01_prepare_data.py

Writes ~/.cache/qasper-ft/work_ministral/{train,val,eval_prompts,test_prompts}.jsonl and
results/finetuning_qasper_ministral/ministral_inputs.json.
"""
from __future__ import annotations

import json
import statistics
import sys

from mcommon import (EOS, EVAL_ITEMS, LFM_EOS, LFM_WORK, RAW, REPORTS, STUDY, WORK, chat_prompt, check_template,
                     chunks, fit_context, n_tokens, read_jsonl, render_paper, sha256, target_answer, tokenizer,
                     user_prompt, write_jsonl)


def examples(tok, papers: dict, rows: list[dict]) -> list[dict]:
    qas = {(pid, qa["question_id"]): qa for pid, p in papers.items() for qa in p["qas"]}
    out = []
    for n, r in enumerate(rows):
        if n % 250 == 0:
            print(f"  {n}/{len(rows)}", flush=True)
        p, qa = papers[r["paper_id"]], qas[(r["paper_id"], r["question_id"])]
        answer = r["target"].removesuffix(LFM_EOS)
        assert r["target"].endswith(LFM_EOS) and answer == target_answer(qa), r["question_id"]
        q = qa["question"].strip()
        context = render_paper(p)
        if r["mode"] == "rag":
            cs = chunks(context)
            context = "\n\n".join(cs[i] for i in r["chunks"])
        ctx, cropped = fit_context(tok, context, q)
        prompt = chat_prompt(user_prompt(ctx, q))
        out.append({"paper_id": r["paper_id"], "question_id": r["question_id"], "mode": r["mode"],
                    "prompt": prompt, "target": answer + EOS, "prompt_tokens": n_tokens(tok, prompt),
                    "cropped": cropped, "chunks": r["chunks"]})
    return out


def stats(values: list[int]) -> dict:
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values), "max": max(values)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    tok = tokenizer()
    check_template(tok)
    papers = json.loads((RAW / "qasper-train-v0.3.json").read_text(encoding="utf-8"))
    sets = {}
    for name in ("train", "val"):
        print(name, flush=True)
        sets[name] = examples(tok, papers, read_jsonl(LFM_WORK / f"{name}.jsonl"))
        write_jsonl(WORK / f"{name}.jsonl", sets[name])

    print("eval", flush=True)
    evals = []
    for it in read_jsonl(EVAL_ITEMS):
        ctx, cropped = fit_context(tok, it["context"], it["input"])
        user = user_prompt(ctx, it["input"])
        evals.append({"item_id": it["item_id"], "full_user": user, "full_cropped": cropped,
                      "full_tokens": n_tokens(tok, chat_prompt(user))})
    write_jsonl(WORK / "eval_prompts.jsonl", evals)

    print("test", flush=True)
    test_papers = json.loads((RAW / "qasper-test-v0.3.json").read_text(encoding="utf-8"))
    tests = []
    for n, r in enumerate(read_jsonl(LFM_WORK / "test_prompts.jsonl")):
        if n % 250 == 0:
            print(f"  {n}", flush=True)
        ctx, cropped = fit_context(tok, render_paper(test_papers[r["paper_id"]]), r["input"])
        user = user_prompt(ctx, r["input"])
        tests.append({"item_id": r["item_id"], "paper_id": r["paper_id"], "input": r["input"], "answers": r["answers"],
                      "full_user": user, "full_cropped": cropped, "full_tokens": n_tokens(tok, chat_prompt(user))})
    write_jsonl(WORK / "test_prompts.jsonl", tests)

    files = ("train.jsonl", "val.jsonl", "eval_prompts.jsonl", "test_prompts.jsonl")
    manifest = {
        "study_id": STUDY,
        "examples": {k: len(v) for k, v in sets.items()},
        "mode_counts": {k: {m: sum(r["mode"] == m for r in v) for m in ("full", "rag")} for k, v in sets.items()},
        "train_prompt_tokens": stats([r["prompt_tokens"] for r in sets["train"]]),
        "train_cropped": sum(r["cropped"] for r in sets["train"]),
        "eval_full_tokens": stats([r["full_tokens"] for r in evals]),
        "eval_full_cropped": sum(r["full_cropped"] for r in evals),
        "test_full_tokens": stats([r["full_tokens"] for r in tests]),
        "test_full_cropped": sum(r["full_cropped"] for r in tests),
        "sha256": {f: sha256(WORK / f) for f in files},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "ministral_inputs.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
