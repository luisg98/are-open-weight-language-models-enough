"""Serve the LoRA adapter unmerged, applied at run time to the unmodified base.

The Discussion proposes applying the adapter only to the task it was trained for, instead of merging it
into the weights, so the forgetting is not paid elsewhere. This step converts the selected adapter
(epoch 2) to a GGUF LoRA file with llama.cpp's converter (the commit used for the F16 exports) and
registers an Ollama model that loads the base F16 GGUF with that adapter, with the renderer, parser and
parameters of the merged build. CPU only; idempotent.

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/11_build_adapter.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from common import HF_BASE, LLAMA_CPP, REPORTS, WORK, sha256

ADAPTER = WORK / "lora" / "epoch_2"
BASE_GGUF = WORK / "gguf" / "own_base-f16.gguf"
LORA_GGUF = WORK / "gguf" / "ft-lora-f16.gguf"
TAG = "lfm3-qasper-adapter:f16"
RECORD = REPORTS / "qasper_adapter_build.json"

spec = importlib.util.spec_from_file_location("export", Path(__file__).with_name("03_export_gguf.py"))
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if not LORA_GGUF.exists():
        part = LORA_GGUF.with_name(LORA_GGUF.name + ".part")
        part.unlink(missing_ok=True)
        env = dict(os.environ, PYTHONPATH=str(LLAMA_CPP / "gguf-py"))
        subprocess.run([sys.executable, str(LLAMA_CPP / "convert_lora_to_gguf.py"), str(ADAPTER),
                        "--base", str(HF_BASE), "--outtype", "f16", "--outfile", str(part)], check=True, env=env)
        part.rename(LORA_GGUF)
    modelfile = WORK / "gguf" / "Modelfile.adapter.f16"
    modelfile.write_text(f"FROM {BASE_GGUF.as_posix()}\nADAPTER {LORA_GGUF.as_posix()}\n" + export.MODELFILE_TAIL,
                         encoding="utf-8")
    created = subprocess.run(["ollama", "create", TAG, "-f", str(modelfile)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
    version = json.loads(urlopen("http://127.0.0.1:11434/api/version", timeout=30).read()).get("version")
    record = {"adapter_dir": "work/lora/epoch_2", "adapter_sha256": sha256(ADAPTER / "adapter_model.safetensors"),
              "lora_gguf_sha256": sha256(LORA_GGUF), "base_gguf_sha256": sha256(BASE_GGUF),
              "llama_cpp_commit": subprocess.run(["git", "-C", str(LLAMA_CPP), "rev-parse", "HEAD"],
                                                 capture_output=True, text=True).stdout.strip(),
              "tag": TAG, "ollama": version, "created_utc": datetime.now(timezone.utc).isoformat()}
    if created.returncode != 0:
        # Ollama 0.40.19 answers "Error: LoRA adapters are no longer supported".
        record["ollama_create_error"] = (created.stderr or created.stdout).strip().splitlines()[-1]
    else:
        tags = json.loads(urlopen("http://127.0.0.1:11434/api/tags", timeout=30).read())["models"]
        record["ollama_digest"] = next(m["digest"] for m in tags if m["name"] == TAG)
    RECORD.write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
