"""Merge (optional) -> save HF -> llama.cpp F16 GGUF -> Ollama build, then check prompt token counts (protocol.json).

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/03_export_gguf.py own_base
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/03_export_gguf.py ft
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/03_export_gguf.py ft_replay

own_base pushes the unmodified base weights through the identical pipeline; ft and ft_replay merge the adapter
selected by validation loss in work_ministral/lora*/train_record.json. The text model alone is converted (no
vision projector file). After registration, Ollama's prompt token count for a raw request must equal the
training tokenizer's on three Qasper prompts and on one prompt with a system message (protocol.json,
"prompt_check" and the amendment on raw requests). With an existing GGUF, only the Ollama step and the check run.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone

from mcommon import (HF_BASE, LLAMA_CPP, STUDY, TAGS, WORK, chat_prompt, generate, n_tokens, post, read_jsonl,
                     sha256, tokenizer)

MODELFILE_TAIL = '''TEMPLATE """{{ if .System }}[SYSTEM_PROMPT]{{ .System }}[/SYSTEM_PROMPT]{{ end }}{{ if .Prompt }}[INST]{{ .Prompt }}[/INST]{{ end }}{{ .Response }}"""
PARAMETER stop <s>
PARAMETER stop [INST]
'''
EXTRA_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tekken.json",
               "chat_template.jinja", "generation_config.json", "processor_config.json")


def prompt_check(tag: str, tok) -> list[dict]:
    prompts = [(None, r["full_user"]) for r in read_jsonl(WORK / "eval_prompts.jsonl")[:3]]
    prompts.append(("Responde apenas com a letra da opção correta.", "Qual é a capital de Portugal?\nA) Lisboa\nB) Porto"))
    out = []
    for system, user in prompts:
        r, _ = generate(tag, user, {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 1}, system)
        expected = n_tokens(tok, chat_prompt(user, system))
        out.append({"system": system is not None, "ollama": r.get("prompt_eval_count"), "tokenizer": expected,
                    "error": r.get("error")})
    post("/api/generate", {"model": tag, "keep_alive": 0, "stream": False})
    bad = [x for x in out if x["ollama"] != x["tokenizer"]]
    if bad:
        raise SystemExit(f"Prompt token counts differ between Ollama and the tokenizer: {out}")
    return out


def main(which: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from transformers import Mistral3ForConditionalGeneration

    merged = WORK / "merged" / which
    gguf = WORK / "gguf" / f"{which}-f16.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)
    adapter = None
    if not gguf.exists():
        model = Mistral3ForConditionalGeneration.from_pretrained(str(HF_BASE), dtype=torch.bfloat16)
        if which.startswith("ft"):
            lora_dir = WORK / ("lora" if which == "ft" else "lora_" + which.split("_", 1)[1])
            adapter = json.loads((lora_dir / "train_record.json").read_text(encoding="utf-8"))["selected"]["adapter"]
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        model.save_pretrained(str(merged), safe_serialization=True)
        del model
        for extra in EXTRA_FILES:
            src = HF_BASE / extra
            if src.exists():
                (merged / extra).write_bytes(src.read_bytes())
        env = dict(os.environ, PYTHONPATH=str(LLAMA_CPP / "gguf-py"))
        subprocess.run([sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(merged),
                        "--outtype", "f16", "--outfile", str(gguf)], check=True, env=env)
    elif which.startswith("ft"):
        lora_dir = WORK / ("lora" if which == "ft" else "lora_" + which.split("_", 1)[1])
        adapter = json.loads((lora_dir / "train_record.json").read_text(encoding="utf-8"))["selected"]["adapter"]

    tag = TAGS[which]
    mf = WORK / "gguf" / f"Modelfile.{which}.f16"
    mf.write_text(f"FROM {gguf.as_posix()}\n" + MODELFILE_TAIL, encoding="utf-8")
    subprocess.run(["ollama", "create", tag, "-f", str(mf)], check=True)
    tags = json.loads(subprocess.run(["curl", "-s", "http://127.0.0.1:11434/api/tags"],
                                     capture_output=True, text=True).stdout)
    digest = next(m["digest"] for m in tags["models"] if m["name"] == tag)
    check = prompt_check(tag, tokenizer())
    rec = {"study_id": STUDY, "which": which, "adapter": adapter, "tag": tag, "ollama_digest": digest,
           "gguf_f16_sha256": sha256(gguf), "prompt_check": check,
           "llama_cpp_commit": subprocess.run(["git", "-C", str(LLAMA_CPP), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
           "created_utc": datetime.now(timezone.utc).isoformat()}
    (WORK / "gguf" / f"export_{which}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
