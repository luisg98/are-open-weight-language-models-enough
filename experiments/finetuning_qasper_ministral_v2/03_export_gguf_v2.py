"""Merge a v2 LoRA adapter -> HF -> F16 GGUF -> Ollama tag, then verify prompt token counts.

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral_v2/03_export_gguf_v2.py \
        --adapter <path_to_adapter_dir> --tag ministral3-qasper-v2-ft:f16 --name ft
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from v2common import (
    HF_BASE, LLAMA_CPP, STUDY, V1_WORK, WORK, chat_prompt, generate, n_tokens, post, read_jsonl,
    sha256, tokenizer,
)

MODELFILE_TAIL = '''TEMPLATE """{{ if .System }}[SYSTEM_PROMPT]{{ .System }}[/SYSTEM_PROMPT]{{ end }}{{ if .Prompt }}[INST]{{ .Prompt }}[/INST]{{ end }}{{ .Response }}"""
PARAMETER stop <s>
PARAMETER stop [INST]
'''
EXTRA_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tekken.json",
    "chat_template.jinja", "generation_config.json", "processor_config.json",
)


def prompt_check(tag: str, tok) -> list[dict]:
    prompts = [(None, r["full_user"]) for r in read_jsonl(V1_WORK / "eval_prompts.jsonl")[:3]]
    prompts.append(("Responde apenas com a letra da opção correta.", "Qual é a capital de Portugal?\nA) Lisboa\nB) Porto"))
    out = []
    for system, user in prompts:
        r, _ = generate(tag, user, {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1}, system)
        expected = n_tokens(tok, chat_prompt(user, system))
        out.append({"system": system is not None, "ollama": r.get("prompt_eval_count"),
                    "tokenizer": expected, "error": r.get("error")})
    post("/api/generate", {"model": tag, "keep_alive": 0, "stream": False})
    bad = [x for x in out if x["ollama"] != x["tokenizer"]]
    if bad:
        raise SystemExit(f"Prompt token counts differ between Ollama and the tokenizer: {out}")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="path to saved PEFT adapter directory")
    ap.add_argument("--tag", required=True, help="Ollama model tag to register")
    ap.add_argument("--name", required=True, help="short build name for merged/gguf folders")
    ap.add_argument("--overwrite", action="store_true", help="rebuild GGUF even if it exists")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import Mistral3ForConditionalGeneration

    adapter = Path(args.adapter).resolve()
    merged = WORK / "merged" / args.name
    gguf = WORK / "gguf" / f"{args.name}-f16.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite or not gguf.exists():
        model = Mistral3ForConditionalGeneration.from_pretrained(str(HF_BASE), dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
        model.save_pretrained(str(merged), safe_serialization=True)
        del model
        for extra in EXTRA_FILES:
            src = HF_BASE / extra
            if src.exists():
                (merged / extra).write_bytes(src.read_bytes())
        env = dict(os.environ, PYTHONPATH=str(LLAMA_CPP / "gguf-py"))
        subprocess.run(
            [sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(merged),
             "--outtype", "f16", "--outfile", str(gguf)],
            check=True, env=env,
        )

    mf = WORK / "gguf" / f"Modelfile.{args.name}.f16"
    mf.write_text(f"FROM {gguf.as_posix()}\n" + MODELFILE_TAIL, encoding="utf-8")
    subprocess.run(["ollama", "create", args.tag, "-f", str(mf)], check=True)
    tags = json.loads(subprocess.run(["curl", "-s", "http://127.0.0.1:11434/api/tags"],
                                     capture_output=True, text=True).stdout)
    digest = next(m["digest"] for m in tags["models"] if m["name"] == args.tag)
    check = prompt_check(args.tag, tokenizer())
    rec = {
        "study_id": STUDY, "name": args.name, "adapter": str(adapter), "tag": args.tag,
        "ollama_digest": digest, "gguf_f16_sha256": sha256(gguf), "prompt_check": check,
        "llama_cpp_commit": subprocess.run(["git", "-C", str(LLAMA_CPP), "rev-parse", "HEAD"],
                                           capture_output=True, text=True).stdout.strip(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (WORK / "gguf" / f"export_{args.name}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
