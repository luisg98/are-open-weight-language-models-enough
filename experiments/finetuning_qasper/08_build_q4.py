"""Quantize the two F16 builds of the Qasper experiment to Q4_K_M and register them in Ollama.

This step uses llama.cpp's
llama-quantize (release b12870, already in the experiment cache) on the archived F16 GGUFs of the
unmodified base and of the merged adapter, so the two 4-bit builds stay matched, and registers them
with the same renderer, parser and parameters as the F16 builds. CPU only; idempotent.

    python experiments/finetuning_qasper/08_build_q4.py
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

from common import CACHE, WORK, sha256

QUANTIZE = CACHE / "llama-bin-b12870" / "llama-quantize.exe"
TAGS = {"own_base": "lfm3-qasper-own-base:q4_K_M", "ft": "lfm3-qasper-ft:q4_K_M"}

spec = importlib.util.spec_from_file_location("export", Path(__file__).with_name("03_export_gguf.py"))
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def digest(tag: str) -> str:
    tags = json.loads(urlopen("http://127.0.0.1:11434/api/tags", timeout=30).read())
    return next(m["digest"] for m in tags["models"] if m["name"] == tag)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    assert QUANTIZE.exists(), QUANTIZE
    for which, tag in TAGS.items():
        src = WORK / "gguf" / f"{which}-f16.gguf"
        dst = WORK / "gguf" / f"{which}-q4_k_m.gguf"
        if not dst.exists():  # quantize to a temporary name, so an interrupted run leaves no partial file
            part = dst.with_name(dst.name + ".part")
            part.unlink(missing_ok=True)
            subprocess.run([str(QUANTIZE), str(src), str(part), "Q4_K_M"], check=True)
            part.rename(dst)
        modelfile = WORK / "gguf" / f"Modelfile.{which}.q4_k_m"
        modelfile.write_text(f"FROM {dst.as_posix()}\n" + export.MODELFILE_TAIL, encoding="utf-8")
        subprocess.run(["ollama", "create", tag, "-f", str(modelfile)], check=True)
        record = {"which": which, "tag": tag, "ollama_digest": digest(tag), "source_f16_sha256": sha256(src),
                  "gguf_q4_k_m_sha256": sha256(dst), "quantizer": str(QUANTIZE),
                  "created_utc": datetime.now(timezone.utc).isoformat()}
        (WORK / "gguf" / f"export_{which}_q4.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
