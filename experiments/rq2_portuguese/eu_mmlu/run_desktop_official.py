"""EU-MMLU on the desktop: official-weight builds of AMALIA and EuroLLM against the builds used.

The 527 EU-MMLU questions were answered on the laptop by four configurations, two of them third-party
conversions (AMALIA and EuroLLM 9B 2512). To check those conversions on the same machine, this script
answers the same questions on the desktop with the protocol of the archived runs (the Portuguese system
instruction and answer suffix of experiments/rq2_portuguese/eu_mmlu/additional_300/protocol.json,
temperature 0, seed 42, a 4,096-token context and at most 16 generated tokens, through /api/chat), for
the four archived configurations and the four official-weight builds (Q4_K_M and Q8_0 of each). Desktop
and laptop results are not ranked together. Appends one JSON line per answer and resumes.

    python experiments/rq2_portuguese/eu_mmlu/run_desktop_official.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "experiments/rq2_portuguese/eu_mmlu/additional_300/protocol.json"
TASKS = ROOT / "data/eu_mmlu_ptpt/tasks.json"
ARCHIVED = ROOT / "results/rq2_portuguese/eu_mmlu/runs"
OUT = ROOT / "results/rq2_portuguese/eu_mmlu/eu_mmlu_desktop_20261204_predictions.jsonl"
RUNS = OUT.with_name("eu_mmlu_desktop_20261204_runs.jsonl")
CONFIGS = [
    ("llama31_8b", "llama3.1:8b-instruct-q4_K_M"),
    ("qwen25_7b", "qwen2.5:7b-instruct"),
    ("eurollm_thirdparty_q4", "hf.co/mradermacher/EuroLLM-9B-Instruct-2512-GGUF:Q4_K_M"),
    ("amalia_thirdparty_q4", "hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M"),
    ("eurollm_official_q4", "eurollm-official:q4_K_M"),
    ("eurollm_official_q8", "eurollm-official:q8_0"),
    ("amalia_official_q4", "amalia-official:q4_K_M"),
    ("amalia_official_q8", "amalia-official:q8_0"),
]


def api(path: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = Request("http://127.0.0.1:11434" + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:
        body = getattr(e, "read", lambda: b"")()
        try:
            return json.loads(body.decode("utf-8"))
        except Exception:
            return {"error": repr(e)}


def unload_all() -> None:
    for m in api("/api/ps").get("models", []):
        api("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
    time.sleep(1)


def task_ids() -> list[str]:
    ids: list[str] = []
    for run in sorted(ARCHIVED.iterdir()):
        for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line)["task_id"] not in ids:
                ids.append(json.loads(line)["task_id"])
    assert len(ids) == 527, len(ids)
    return ids


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in json.loads(TASKS.read_text(encoding="utf-8"))}
    ids = task_ids()
    done = set()
    if OUT.exists():
        done = {(r["config"], r["task_id"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines()) if r}
    tags = {m["name"]: m["digest"] for m in api("/api/tags").get("models", [])}
    version = api("/api/version").get("version")
    for config, model in CONFIGS:
        if model not in tags:
            print(f"{config}: model {model} is not installed; skipped", flush=True)
            continue
        todo = [i for i in ids if (config, i) not in done]
        if not todo:
            continue
        unload_all()
        with RUNS.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"config": config, "model": model, "digest": tags[model], "ollama": version,
                                "generation": protocol["generation"],
                                "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        for n, i in enumerate(todo, 1):
            t0 = time.monotonic()
            r = api("/api/chat", {"model": model, "stream": False, "options": protocol["generation"],
                                  "messages": [{"role": "system", "content": protocol["system_prompt"]},
                                               {"role": "user", "content": tasks[i]["objective"] + protocol["user_suffix"]}]})
            text = (r.get("message") or {}).get("content", "") if "error" not in r else ""
            row = {"config": config, "model": model, "task_id": i, "expected": tasks[i]["expected"],
                   "correct": text.strip() == tasks[i]["expected"], "latency_s": time.monotonic() - t0,
                   "done_reason": "error" if "error" in r else r.get("done_reason"), "error": r.get("error"),
                   "output_text": text}
            with OUT.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if n % 100 == 0:
                print(f"[{datetime.now():%H:%M:%S}] {config}: {n}/{len(todo)}", flush=True)
        unload_all()


if __name__ == "__main__":
    main()
