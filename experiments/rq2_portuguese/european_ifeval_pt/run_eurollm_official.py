"""Run European IFEval PT on EuroLLM 9B 2512 built from its official weights, and re-run the third-party build.

Uses the protocol of the published
EuroLLM run (extend_full541.py): /api/chat with an empty system message, temperature 0, seed 42, a
4,096-token context and a 1,024-token output cap, on all 541 Portuguese prompts. Three
configurations: the official weights at Q4_K_M and Q8_0 (build_eurollm_official.py), and the
third-party Q4_K_M build used in the dissertation, re-run under the current Ollama version.
Appends one JSON line per prompt and resumes.

    python experiments/rq2_portuguese/european_ifeval_pt/run_eurollm_official.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_amalia_official as base  # noqa: E402  (api, unload_all, DATA)

OUT = base.ROOT / "results/rq2_portuguese/european_ifeval_pt/eurollm_official_20261204_predictions.jsonl"
RUNS = OUT.with_name("eurollm_official_20261204_runs.jsonl")
CONFIGS = [
    ("eurollm_official_q4", "eurollm-official:q4_K_M"),
    ("eurollm_official_q8", "eurollm-official:q8_0"),
    ("eurollm_thirdparty_q4_rerun", "hf.co/mradermacher/EuroLLM-9B-Instruct-2512-GGUF:Q4_K_M"),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    prompts = [json.loads(line) for line in base.DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(prompts) == 541
    done = set()
    if OUT.exists():
        done = {(r["config"], r["key"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines()) if r}
    tags = {m["name"]: m["digest"] for m in base.api("/api/tags").get("models", [])}
    version = base.api("/api/version").get("version")
    for config, model in CONFIGS:
        if model not in tags:
            print(f"{config}: model {model} is not installed; skipped", flush=True)
            continue
        todo = [p for p in prompts if (config, p["key"]) not in done]
        if not todo:
            continue
        base.unload_all()
        with RUNS.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"config": config, "model": model, "digest": tags[model], "ollama": version,
                                "options": base.OPTIONS, "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        for n, p in enumerate(todo, 1):
            t0 = time.monotonic()
            r = base.api("/api/chat", {"model": model, "stream": False, "options": base.OPTIONS,
                                       "messages": [{"role": "system", "content": ""},
                                                    {"role": "user", "content": p["prompt"]}]})
            row = {"config": config, "model": model, "key": p["key"], "latency_s": time.monotonic() - t0,
                   "done_reason": "error" if "error" in r else r.get("done_reason"),
                   "eval_count": r.get("eval_count"), "error": r.get("error"),
                   "response": (r.get("message") or {}).get("content", "")}
            with OUT.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 50 == 0:
                print(f"[{datetime.now():%H:%M:%S}] {config}: {n}/{len(todo)}", flush=True)
        base.unload_all()


if __name__ == "__main__":
    main()
