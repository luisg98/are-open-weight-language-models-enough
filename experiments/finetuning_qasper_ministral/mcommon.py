"""Shared paths and helpers for the Ministral 3 3B repetition of the Qasper fine-tuning study (protocol.json).

The data, settings and scorers come from the LFM3-1.7B study in experiments/finetuning_qasper, whose helpers
are imported unchanged; only the model, its chat format and the working folder differ.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PARENT = ROOT / "experiments/finetuning_qasper"
sys.path.insert(0, str(PARENT))
import common as lfm  # noqa: E402  (the LFM3 study's module)
from common import (BUDGET, CACHE, EVAL_ITEMS, NUM_CTX, NUM_PREDICT, RAW, chunks, post,  # noqa: E402,F401
                    read_jsonl, render_paper, sha256, target_answer, user_prompt, write_jsonl)

# Amendment of 2026-12-13 (protocol.json): replay generation and the battery run on a private Ollama server
# (QASPER_OLLAMA, e.g. http://127.0.0.1:11435) that serves four requests at once; common.post reads this value.
if os.environ.get("QASPER_OLLAMA"):
    lfm.OLLAMA = os.environ["QASPER_OLLAMA"].rstrip("/")
OLLAMA = lfm.OLLAMA
PARALLEL = int(os.environ.get("QASPER_PARALLEL", "1"))

PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
STUDY = PROTOCOL["study_id"]
HF_BASE = (Path.home() / ".cache/huggingface/hub/models--mistralai--Ministral-3-3B-Instruct-2512-BF16/snapshots"
           / PROTOCOL["base_weights"]["revision"])
LFM_WORK = lfm.WORK
WORK = CACHE / "work_ministral"
LLAMA_CPP = lfm.LLAMA_CPP
REPORTS = ROOT / "results/finetuning_qasper_ministral"
TAGS = {"own_base": "ministral3-qasper-own-base:f16", "ft": "ministral3-qasper-ft:f16",
        "ft_replay": "ministral3-qasper-ft-replay:f16"}
EOS = "</s>"
LFM_EOS = "<|im_end|>"


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(HF_BASE), fix_mistral_regex=True)


def chat_prompt(user_text: str, system: str | None = None) -> str:
    """The repository template's rendering after its system block; no default system message."""
    block = f"[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]" if system else ""
    return f"<s>{block}[INST]{user_text}[/INST]"


def check_template(tok) -> None:
    """The manual rendering must equal the repository template whenever a system message is given."""
    full = tok.apply_chat_template([{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"},
                                    {"role": "assistant", "content": "ANSWER"}], tokenize=False)
    assert full == chat_prompt("USER", "SYS") + "ANSWER" + EOS, full
    gen = tok.apply_chat_template([{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}],
                                  tokenize=False, add_generation_prompt=True)
    assert gen == chat_prompt("USER", "SYS"), gen


def raw_prompt(user_text: str, system: str | None = None) -> str:
    """The training prompt without its BOS token, which Ollama adds when it tokenizes a raw prompt."""
    return chat_prompt(user_text, system).removeprefix("<s>")


def generate(model: str, user_text: str, options: dict, system: str | None = None, stop=None) -> tuple[dict, float]:
    """One raw /api/generate request (Ollama adds Ministral's default system message
    to templated requests, so every request carries the prompt rendered exactly as in training)."""
    import time
    opts = dict(options)
    if stop:
        opts["stop"] = stop
    t0 = time.monotonic()
    r = post("/api/generate", {"model": model, "prompt": raw_prompt(user_text, system), "raw": True,
                               "stream": False, "options": opts})
    return r, time.monotonic() - t0


def n_tokens(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def fit_context(tok, context: str, question: str) -> tuple[str, bool]:
    """Head-and-tail crop so that the chat-rendered prompt fits BUDGET tokens (as common.fit_context)."""
    if n_tokens(tok, chat_prompt(user_prompt(context, question))) <= BUDGET:
        return context, False
    low, high, best = 0, len(context), ""
    while low <= high:
        keep = (low + high) // 2
        left, right = (keep + 1) // 2, keep // 2
        crop = context[:left] + (context[-right:] if right else "")
        if n_tokens(tok, chat_prompt(user_prompt(crop, question))) <= BUDGET:
            best, low = crop, keep + 1
        else:
            high = keep - 1
    return best, True
