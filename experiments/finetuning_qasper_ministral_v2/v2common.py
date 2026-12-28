"""Shared paths and helpers for the Ministral 3 3B Qasper fine-tuning v2 study."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V1_DIR = ROOT / "experiments/finetuning_qasper_ministral"
PARENT = ROOT / "experiments/finetuning_qasper"
for p in (str(V1_DIR), str(PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import mcommon as v1  # noqa: E402
from mcommon import (  # noqa: E402,F401
    BUDGET, CACHE, EOS, EVAL_ITEMS, HF_BASE, LFM_EOS, LFM_WORK, LLAMA_CPP, NUM_CTX, NUM_PREDICT,
    RAW, chat_prompt, check_template, fit_context, generate, n_tokens, post, raw_prompt, read_jsonl,
    render_paper, sha256, target_answer, tokenizer, user_prompt, write_jsonl,
)

if os.environ.get("QASPER_OLLAMA"):
    v1.lfm.OLLAMA = os.environ["QASPER_OLLAMA"].rstrip("/")
    v1.OLLAMA = v1.lfm.OLLAMA
OLLAMA = v1.OLLAMA
PARALLEL = int(os.environ.get("QASPER_PARALLEL", "1"))

V1_WORK = v1.WORK
WORK = CACHE / "work_ministral_v2"
REPORTS = ROOT / "results/finetuning_qasper_ministral_v2"
PROTOCOL_PATH = HERE / "protocol_v2.json"
STUDY = "qasper_ministral3_ft_v2_20261215"

TAGS = {
    "own_base": "ministral3-qasper-own-base:f16",
    "ft": "ministral3-qasper-v2-ft-e05:f16",
    "ft_replay": "ministral3-qasper-v2-replay:f16",
}


def load_ministral(base, qlora=False):
    """Load the checkpoint with the same attention backend for training and evaluation."""
    import torch
    from transformers import BitsAndBytesConfig, Mistral3ForConditionalGeneration
    import transformers.integrations.sdpa_attention as sdpa_attention

    # The Windows CUDA build uses the memory-efficient SDPA kernel without native GQA.
    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key, value: False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)

    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if qlora:
        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = Mistral3ForConditionalGeneration.from_pretrained(str(base), **kwargs)
    return model if qlora else model.cuda()


def all_answers(qa: dict) -> list[str]:
    """Every annotator's reference string for Qasper evaluation (same rules as target_answer)."""
    out = []
    for ann in qa["answers"]:
        a = ann["answer"]
        if a["unanswerable"]:
            out.append("unanswerable")
        elif a["yes_no"] is not None:
            out.append("yes" if a["yes_no"] else "no")
        else:
            spans = [s.strip() for s in a["extractive_spans"] if s and s.strip()]
            if spans:
                out.append(", ".join(spans))
            elif a["free_form_answer"] and a["free_form_answer"].strip():
                out.append(a["free_form_answer"].strip())
    return out
