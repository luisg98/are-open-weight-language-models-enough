"""Merge (optional) -> save HF -> llama.cpp F16 GGUF -> `ollama create --quantize q4_K_M` (protocol.json).

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/03_export_gguf.py own_base
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/03_export_gguf.py ft
own_base pushes the unmodified base weights through the identical pipeline (control arm); ft merges
the adapter selected by validation loss in ~/.cache/qasper-ft/work/lora/train_record.json.
The robustness study (protocol_robustness.json) exports its runs the same way, e.g. ft_s43 merges the
adapter selected in work/lora_s43/ and registers lfm3-qasper-ft-s43:f16.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone

from common import HF_BASE, LLAMA_CPP, PROTOCOL, WORK, sha256

TAGS = {"own_base": "lfm3-qasper-own-base:q4_K_M", "ft": "lfm3-qasper-ft:q4_K_M"}
MODELFILE_TAIL = """TEMPLATE {{ .Prompt }}
RENDERER lfm3
PARSER lfm3
CAPABILITY completion
CAPABILITY tools
CAPABILITY thinking
PARAMETER repeat_last_n -1
PARAMETER repeat_penalty 1.1
PARAMETER temperature 0.1
PARAMETER top_k 50
PARAMETER top_p 1
"""


def main(which: str) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    merged = WORK / "merged" / which
    gguf = WORK / "gguf" / f"{which}-f16.gguf"
    gguf.parent.mkdir(parents=True, exist_ok=True)
    adapter = None
    model = AutoModelForCausalLM.from_pretrained(str(HF_BASE), dtype=torch.bfloat16)
    if which.startswith("ft"):
        lora_dir = WORK / ("lora" if which == "ft" else "lora_" + which.split("_", 1)[1])
        rec = json.loads((lora_dir / "train_record.json").read_text(encoding="utf-8"))
        adapter = rec["selected"]["adapter"]
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(str(merged), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(HF_BASE)).save_pretrained(str(merged))
    for extra in ("chat_template.jinja", "generation_config.json"):
        src = HF_BASE / extra
        if src.exists() and not (merged / extra).exists():
            (merged / extra).write_bytes(src.read_bytes())

    env = dict(os.environ, PYTHONPATH=str(LLAMA_CPP / "gguf-py"))
    subprocess.run([sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(merged),
                    "--outtype", "f16", "--outfile", str(gguf)], check=True, env=env)

    # Ollama 0.40.18 cannot quantize a GGUF import (and quantizes safetensors only to int4/int8/fp4/fp8),
    # so the build is registered from the F16 GGUF; a Q4_K_M build needs llama.cpp's llama-quantize.
    tag = TAGS[which].replace(":q4_K_M", ":f16") if which in TAGS else f"lfm3-qasper-{which.replace('_', '-')}:f16"
    mf = WORK / "gguf" / f"Modelfile.{which}.f16"
    mf.write_text(f"FROM {gguf.as_posix()}\n" + MODELFILE_TAIL, encoding="utf-8")
    subprocess.run(["ollama", "create", tag, "-f", str(mf)], check=True)
    tags = json.loads(subprocess.run(["curl", "-s", "http://127.0.0.1:11434/api/tags"],
                                     capture_output=True, text=True).stdout)
    digest = next(m["digest"] for m in tags["models"] if m["name"] == tag)
    rec = {"study_id": PROTOCOL["study_id"], "which": which, "adapter": adapter, "tag": tag,
           "ollama_digest": digest, "gguf_f16_sha256": sha256(gguf),
           "llama_cpp_commit": subprocess.run(["git", "-C", str(LLAMA_CPP), "rev-parse", "HEAD"],
                                              capture_output=True, text=True).stdout.strip(),
           "created_utc": datetime.now(timezone.utc).isoformat()}
    (WORK / "gguf" / f"export_{which}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
