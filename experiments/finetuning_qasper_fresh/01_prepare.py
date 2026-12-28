"""Select the Qasper papers that no step of the fine-tuning studies used and build their prompts (protocol.json).

LongBench Qasper was drawn from the development split of Qasper v0.3. Each development paper is compared with
every LongBench context through the first twelve words of its paragraphs: the 148 LongBench papers match on
all of them, and every other paper on at most a few stock phrases. Those other papers were not in the training
or validation data, not in LongBench and not in the Qasper test split. Their questions are rendered exactly as the Qasper
test split was (10_prepare_followups.py): the paper from Qasper's JSON, cropped head and tail to the
6,112-token prompt budget with the tokenizer of each model family.

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_fresh/01_prepare.py

Writes ~/.cache/qasper-ft/work_fresh/prompts.jsonl, the references (Qasper v0.3, CC BY 4.0) in
results/finetuning_qasper_fresh/references.json, and the paper ids, counts and hashes in inputs.json next to
it. Generates no response.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in ("experiments/finetuning_qasper", "experiments/finetuning_qasper_ministral"):
    sys.path.insert(0, str(ROOT / folder))
import common as lfm  # noqa: E402
import mcommon as ministral  # noqa: E402

PROMPTS = lfm.CACHE / "work_fresh/prompts.jsonl"
RECORD = ROOT / "results/finetuning_qasper_fresh/inputs.json"
PROBE_WORDS, STOCK_SHARE = 12, 0.1  # a paper shares less than this with LongBench only through stock phrases


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


followups = load("prepare_followups", ROOT / "experiments/finetuning_qasper/10_prepare_followups.py")


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def paragraph_probes(paper: dict) -> list[str]:
    """The first twelve words of every paragraph that has at least twelve."""
    paragraphs = [norm(x).split() for s in paper["full_text"] for x in s["paragraphs"] if x]
    return [" ".join(p[:PROBE_WORDS]) for p in paragraphs if len(p) >= PROBE_WORDS]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from transformers import AutoTokenizer
    splits = {s: json.loads((lfm.RAW / f"qasper-{s}-v0.3.json").read_text(encoding="utf-8")) for s in ("train", "dev", "test")}
    dev = splits["dev"]
    contexts = sorted({norm(x["context"]) for x in lfm.read_jsonl(lfm.EVAL_ITEMS)})
    share = {}
    for pid, paper in dev.items():
        probes = paragraph_probes(paper)
        share[pid] = max(sum(p in c for p in probes) for c in contexts) / len(probes)
    used = {pid for pid, s in share.items() if s == 1}
    papers = sorted(set(dev) - used)
    unclear = {pid: share[pid] for pid in papers if share[pid] >= STOCK_SHARE}
    if unclear or len(used) != len(contexts):
        raise SystemExit(f"LongBench papers not identified cleanly: {len(used)} of {len(contexts)}, unclear {unclear}")
    if set(papers) & (set(splits["train"]) | set(splits["test"])):
        raise SystemExit("A selected paper is in the training or test split")
    titles = [pid for pid in papers if any(norm(dev[pid]["title"])[:60] in c for c in contexts)]
    if titles:
        raise SystemExit(f"Titles of selected papers occur in LongBench contexts: {titles}")

    ltok = AutoTokenizer.from_pretrained(str(lfm.HF_BASE))
    mtok = ministral.tokenizer()
    ministral.check_template(mtok)
    rows, skipped = [], 0
    for pid in papers:
        context = lfm.render_paper(dev[pid])
        for qa in dev[pid]["qas"]:
            refs = followups.annotator_answers(qa)
            if not refs:
                skipped += 1
                continue
            q = qa["question"].strip()
            l_ctx, l_cropped = lfm.fit_context(ltok, context, q)
            m_ctx, m_cropped = ministral.fit_context(mtok, context, q)
            rows.append({
                "item_id": qa["question_id"], "paper_id": pid, "input": q, "answers": refs,
                "lfm3_user": lfm.user_prompt(l_ctx, q), "lfm3_cropped": l_cropped,
                "lfm3_tokens": lfm.n_tokens(ltok, lfm.chat_prompt(ltok, lfm.user_prompt(l_ctx, q))),
                "ministral_user": lfm.user_prompt(m_ctx, q), "ministral_cropped": m_cropped,
                "ministral_tokens": ministral.n_tokens(mtok, ministral.chat_prompt(lfm.user_prompt(m_ctx, q))),
            })
        print(f"{pid}: {len(rows)} questions so far", flush=True)
    if len({r["item_id"] for r in rows}) != len(rows):
        raise SystemExit("Repeated question ids")
    lfm.write_jsonl(PROMPTS, rows)
    record = {
        "dev_json_sha256": lfm.sha256(lfm.RAW / "qasper-dev-v0.3.json"),
        "dev_papers": len(dev), "longbench_papers": len(used),
        "largest_paragraph_share_of_an_unused_paper": max(share[pid] for pid in papers),
        "papers": len(papers), "questions": len(rows),
        "questions_without_reference": skipped,
        "unanswerable_only": sum(r["answers"] == ["unanswerable"] for r in rows),
        "any_unanswerable_reference": sum("unanswerable" in r["answers"] for r in rows),
        "references_per_question": followups.stats([len(r["answers"]) for r in rows]),
        "cropped": {f: sum(r[f"{f}_cropped"] for r in rows) for f in ("lfm3", "ministral")},
        "prompt_tokens": {f: followups.stats([r[f"{f}_tokens"] for r in rows]) for f in ("lfm3", "ministral")},
        "paper_ids": papers, "prompts_sha256": lfm.sha256(PROMPTS),
    }
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    refs = {r["item_id"]: {"paper_id": r["paper_id"], "answers": r["answers"]} for r in rows}
    RECORD.with_name("references.json").write_bytes((json.dumps(refs, ensure_ascii=False, indent=0) + "\n").encode("utf-8"))
    print(json.dumps({k: v for k, v in record.items() if k != "paper_ids"}, indent=2))


if __name__ == "__main__":
    main()
