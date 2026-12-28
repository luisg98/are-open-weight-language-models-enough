"""Build 4-bit and 8-bit Ollama models of AMALIA from its official weights.

Every AMALIA result in the dissertation used a third-party
GGUF conversion (duarteocarmo, Q4_K_M), whose effect was not measured. This step converts the
official Hugging Face checkpoint (amalia-llm/AMALIA-9B-0626-DPO, from the local cache) to an F16
GGUF with the llama.cpp converter used for the fine-tuning experiment, quantizes it to Q4_K_M and
Q8_0 with llama-quantize (release b12870), and registers both in Ollama with the chat template and
stop tokens of the third-party build, so that only the weights' conversion and precision differ.
CPU only; run with the .venv_cuda interpreter (it has the converter's dependencies); idempotent.

    .venv_cuda/Scripts/python.exe experiments/rq2_portuguese/european_ifeval_pt/build_amalia_official.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
HUB = Path.home() / ".cache/huggingface/hub/models--amalia-llm--AMALIA-9B-0626-DPO/snapshots"
LLAMA_CPP = Path.home() / ".cache/qasper-ft/llama.cpp"
QUANTIZE = Path.home() / ".cache/qasper-ft/llama-bin-b12870/llama-quantize.exe"
OUT = Path.home() / ".cache/amalia-official"
THIRD_PARTY = "hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M"
BUILDS = {"Q4_K_M": "amalia-official:q4_K_M", "Q8_0": "amalia-official:q8_0"}
RECORD = ROOT / "results/rq2_portuguese/european_ifeval_pt/amalia_official_build.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def third_party_modelfile_tail() -> str:
    """Template and parameters of the third-party build, without its FROM line or comments."""
    text = subprocess.run(["ollama", "show", "--modelfile", THIRD_PARTY], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout
    lines = [line for line in text.splitlines() if not line.startswith("#") and not line.startswith("FROM ")]
    tail = "\n".join(lines).strip() + "\n"
    assert "TEMPLATE" in tail and "<|im_end|>" in tail, tail
    return tail


def digest(tag: str) -> str:
    tags = json.loads(urlopen("http://127.0.0.1:11434/api/tags", timeout=30).read())
    return next(m["digest"] for m in tags["models"] if m["name"] == tag)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    snapshots = sorted(HUB.iterdir())
    assert len(snapshots) == 1, snapshots
    snap = snapshots[0]
    OUT.mkdir(parents=True, exist_ok=True)
    f16 = OUT / "amalia-9b-0626-dpo-f16.gguf"
    if not f16.exists():  # temporary names throughout, so an interrupted run leaves no partial file
        part = f16.with_name(f16.name + ".part")
        part.unlink(missing_ok=True)
        env = dict(os.environ, PYTHONPATH=str(LLAMA_CPP / "gguf-py"))
        subprocess.run([sys.executable, str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(snap),
                        "--outtype", "f16", "--outfile", str(part)], check=True, env=env)
        part.rename(f16)
    tail = third_party_modelfile_tail()
    record = {"hf_snapshot": snap.name, "llama_cpp_commit": subprocess.run(
                  ["git", "-C", str(LLAMA_CPP), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
              "quantizer": QUANTIZE.parent.name, "template_from": THIRD_PARTY,
              "f16_sha256": sha256(f16), "builds": {}}
    for qtype, tag in BUILDS.items():
        gguf = OUT / f"amalia-9b-0626-dpo-{qtype.lower()}.gguf"
        if not gguf.exists():
            part = gguf.with_name(gguf.name + ".part")
            part.unlink(missing_ok=True)
            subprocess.run([str(QUANTIZE), str(f16), str(part), qtype], check=True)
            part.rename(gguf)
        modelfile = OUT / f"Modelfile.{qtype.lower()}"
        modelfile.write_text(f"FROM {gguf.as_posix()}\n{tail}", encoding="utf-8")
        subprocess.run(["ollama", "create", tag, "-f", str(modelfile)], check=True)
        record["builds"][qtype] = {"tag": tag, "gguf_sha256": sha256(gguf), "ollama_digest": digest(tag)}
        print(f"built {tag}", flush=True)
    record["created_utc"] = datetime.now(timezone.utc).isoformat()
    RECORD.write_bytes((json.dumps(record, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
