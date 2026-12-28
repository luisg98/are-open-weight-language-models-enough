"""Shared paths and helpers for the Qasper LFM3-1.7B retrieval / fine-tuning study (protocol.json)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))

CACHE = Path(os.environ.get("QASPER_FT_CACHE", str(Path.home() / ".cache/qasper-ft"))).resolve()
RAW = ROOT / "data/external"  # download_data.py
WORK = CACHE / "work"
RQ1_CACHE = Path.home() / ".cache/rq1-suite"
EVAL_ITEMS = RQ1_CACHE / "datasets/longbench_qasper/test.jsonl"
LB_PROMPTS = RQ1_CACHE / "upstream/longbench/LongBench/config/dataset2prompt.json"
HF_BASE = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/1da06bec6a819da10b54c67e5c90972b46d81871"
LLAMA_CPP = CACHE / "llama.cpp"

REPORTS = ROOT / "results/finetuning_qasper"
STUDY = "qasper_lfm3_rag_ft_20261201"

OLLAMA = "http://127.0.0.1:11434"
NUM_CTX, NUM_PREDICT, CROP_MARGIN = 8192, 2048, 32
BUDGET = NUM_CTX - NUM_PREDICT - CROP_MARGIN
CHUNK_WORDS, TOP_K = 200, 7
EMBEDDER = "embeddinggemma"
Q_PREFIX = "task: question answering | query: "
D_PREFIX = "title: none | text: "


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def post(path: str, payload: dict, timeout: float = 900.0) -> dict:
    req = Request(OLLAMA + path, data=json.dumps(payload).encode("utf-8"),
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # deterministic Ollama errors come back as HTTP errors with a JSON body
        body = getattr(e, "read", lambda: b"")()
        try:
            return json.loads(body.decode("utf-8"))
        except Exception:
            return {"error": repr(e)}


def lb_template() -> str:
    return json.loads(LB_PROMPTS.read_text(encoding="utf-8"))["qasper"]


def user_prompt(context: str, question: str) -> str:
    return lb_template().format(context=context, input=question)


def render_paper(p: dict) -> str:
    parts = [p["title"].strip(), p["abstract"].strip()]
    for sec in p["full_text"]:
        name = (sec.get("section_name") or "").strip()
        paras = [x.strip() for x in sec.get("paragraphs", []) if x and x.strip()]
        if name:
            parts.append(name)
        parts.extend(paras)
    return "\n\n".join(x for x in parts if x)


def target_answer(qa: dict) -> str | None:
    for ann in qa["answers"]:
        a = ann["answer"]
        if a["unanswerable"]:
            return "unanswerable"
        if a["yes_no"] is not None:
            return "yes" if a["yes_no"] else "no"
        spans = [s.strip() for s in a["extractive_spans"] if s and s.strip()]
        if spans:
            return ", ".join(spans)
        if a["free_form_answer"] and a["free_form_answer"].strip():
            return a["free_form_answer"].strip()
    return None


def chunks(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)]


def embed(texts: list[str]) -> list[list[float]]:
    out = []
    for i in range(0, len(texts), 64):
        r = post("/api/embed", {"model": EMBEDDER, "input": texts[i:i + 64], "truncate": True})
        if "embeddings" not in r:
            raise RuntimeError(f"embed failed: {r}")
        out.extend(r["embeddings"])
    return out


def retrieve(context: str, question: str, cache: dict) -> tuple[str, list[int]]:
    """Top-k 200-word chunks by cosine similarity, returned in document order."""
    import numpy as np
    cs = chunks(context)
    key = hashlib.sha256(context.encode("utf-8")).hexdigest()
    if key not in cache:
        m = np.asarray(embed([D_PREFIX + c for c in cs]), dtype=np.float32)
        cache[key] = m / np.linalg.norm(m, axis=1, keepdims=True)
    m = cache[key]
    q = np.asarray(embed([Q_PREFIX + question])[0], dtype=np.float32)
    q /= np.linalg.norm(q)
    order = np.argsort(-(m @ q), kind="stable")[:TOP_K]
    keep = sorted(int(i) for i in order)
    return "\n\n".join(cs[i] for i in keep), keep


def chat_prompt(tok, user_text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def n_tokens(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def fit_context(tok, context: str, question: str) -> tuple[str, bool]:
    """Crop context head+tail so the chat-rendered prompt fits BUDGET tokens (RQ1 runtime rule)."""
    if n_tokens(tok, chat_prompt(tok, user_prompt(context, question))) <= BUDGET:
        return context, False
    low, high, best = 0, len(context), ""
    while low <= high:
        keep = (low + high) // 2
        left, right = (keep + 1) // 2, keep // 2
        crop = context[:left] + (context[-right:] if right else "")
        if n_tokens(tok, chat_prompt(tok, user_prompt(crop, question))) <= BUDGET:
            best, low = crop, keep + 1
        else:
            high = keep - 1
    return best, True


def read_jsonl(path: Path) -> list[dict]:
    # Split on "\n" only: str.splitlines also breaks at U+2028 and similar characters, which
    # json.dumps(ensure_ascii=False) leaves unescaped inside generated text.
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
