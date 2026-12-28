"""Run European IFEval PT on AMALIA built from its official weights, and re-run the third-party build.

Uses the protocol of the published European IFEval PT
runs (extend_full541.py): /api/chat with AMALIA's Hugging Face default system prompt, temperature 0,
seed 42, a 4,096-token context and a 1,024-token output cap, on all 541 Portuguese prompts. Three
configurations: the official weights at Q4_K_M and at Q8_0 (build_amalia_official.py), and the
third-party Q4_K_M build used in the dissertation, re-run to check that the published responses are
reproduced under the current Ollama version. Appends one JSON line per prompt and resumes.

    python experiments/rq2_portuguese/european_ifeval_pt/run_amalia_official.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/european_ifeval_pt/data/pt.jsonl"
OUT = ROOT / "results/rq2_portuguese/european_ifeval_pt/amalia_official_20261203_predictions.jsonl"
RUNS = OUT.with_name("amalia_official_20261203_runs.jsonl")
TEMPLATE = next((Path.home() / ".cache/huggingface/hub/models--amalia-llm--AMALIA-9B-0626-DPO/snapshots")
                .iterdir()) / "chat_template.jinja"
OLLAMA = "http://127.0.0.1:11434"
CONFIGS = [
    ("amalia_official_q4_hf_sys", "amalia-official:q4_K_M"),
    ("amalia_official_q8_hf_sys", "amalia-official:q8_0"),
    ("amalia_thirdparty_q4_hf_sys_rerun", "hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M"),
]
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024, "num_gpu": -1}


def system_prompt() -> str:
    """AMALIA's default system message, read from the official chat template."""
    match = re.search(r"'content': '(.+?)'\}\]", TEMPLATE.read_text(encoding="utf-8"))
    assert match, "default system prompt not found in chat_template.jinja"
    return match.group(1)


def api(path: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request(OLLAMA + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:  # Ollama returns JSON bodies for model errors
        body = getattr(e, "read", lambda: b"")()
        try:
            return json.loads(body.decode("utf-8"))
        except Exception:
            return {"error": repr(e)}


def unload_all() -> None:
    for m in api("/api/ps").get("models", []):
        api("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
    time.sleep(1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    system = system_prompt()
    prompts = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(prompts) == 541
    done = set()
    if OUT.exists():
        done = {(r["config"], r["key"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines()) if r}
    tags = {m["name"]: m["digest"] for m in api("/api/tags").get("models", [])}
    version = api("/api/version").get("version")
    for config, model in CONFIGS:
        if model not in tags:
            print(f"{config}: model {model} is not installed; skipped", flush=True)
            continue
        todo = [p for p in prompts if (config, p["key"]) not in done]
        if not todo:
            continue
        unload_all()
        with RUNS.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"config": config, "model": model, "digest": tags[model], "ollama": version,
                                "options": OPTIONS, "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        for n, p in enumerate(todo, 1):
            t0 = time.monotonic()
            r = api("/api/chat", {"model": model, "stream": False, "options": OPTIONS,
                                  "messages": [{"role": "system", "content": system},
                                               {"role": "user", "content": p["prompt"]}]})
            row = {"config": config, "model": model, "key": p["key"], "latency_s": time.monotonic() - t0,
                   "done_reason": "error" if "error" in r else r.get("done_reason"),
                   "eval_count": r.get("eval_count"), "error": r.get("error"),
                   "response": (r.get("message") or {}).get("content", "")}
            with OUT.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                print(f"[{datetime.now():%H:%M:%S}] {config}: {n}/{len(todo)}", flush=True)
        unload_all()


if __name__ == "__main__":
    main()
