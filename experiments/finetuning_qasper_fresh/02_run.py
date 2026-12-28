"""Run the ten builds on the unused Qasper papers (protocol.json); Python with the RQ1 scorers.

Starts a private Ollama server on port 11435 for each model family, with the settings and the concurrency of
the earlier batteries, and stops only that server. Before each build it waits until the normal server has no
model loaded and the GPU is free. Resumes from the recorded responses.

    python experiments/finetuning_qasper_fresh/02_run.py            # every build
    python experiments/finetuning_qasper_fresh/02_run.py lfm3_base  # selected builds
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

os.environ["QASPER_OLLAMA"] = "http://127.0.0.1:11435"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for folder in ("experiments/finetuning_qasper", "experiments/finetuning_qasper_ministral"):
    sys.path.insert(0, str(ROOT / folder))
import common as lfm  # noqa: E402
import mcommon as ministral  # noqa: E402
from parallel_runtime import SERVER_SETTINGS, completed_rows, full_gpu  # noqa: E402

PROTOCOL = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
BUILDS, GEN = PROTOCOL["builds"], PROTOCOL["generation"]["options"]
PROMPTS = lfm.CACHE / "work_fresh/prompts.jsonl"
RESULTS = ROOT / "results/finetuning_qasper_fresh"
OUT, RUNS, SERVER_LOG = RESULTS / "answers.jsonl", RESULTS / "runs.jsonl", lfm.CACHE / "work_fresh/server.log"
NORMAL, PRIVATE = "http://127.0.0.1:11434", "http://127.0.0.1:11435"
WORKERS = {"ministral": 4, "lfm3": 1}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


followups = load("followups", ROOT / "experiments/finetuning_qasper/12_run_followups.py")


def api(server: str, route: str) -> dict:
    with urlopen(server + route, timeout=30) as r:
        return json.loads(r.read())


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def wait_for_gpu() -> None:
    """Leave the GPU to whoever is using it: three clear checks in a row, 20 seconds apart."""
    clear, told = 0, False
    while clear < 3:
        busy = bool(api(NORMAL, "/api/ps").get("models")) or gpu_used_mib() > 3000
        clear = 0 if busy else clear + 1
        if busy and not told:
            print(f"[{datetime.now():%H:%M:%S}] GPU in use, waiting", flush=True)
            told = True
        time.sleep(20)


class Server:
    def __init__(self, parallel: int):
        self.parallel = parallel

    def __enter__(self):
        env = dict(os.environ, **SERVER_SETTINGS, OLLAMA_HOST="127.0.0.1:11435", OLLAMA_NUM_PARALLEL=str(self.parallel))
        self.log = SERVER_LOG.open("a", encoding="utf-8")
        self.proc = subprocess.Popen([shutil.which("ollama"), "serve"], env=env, stdout=self.log,
                                     stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(120):
            if self.proc.poll() is not None:
                raise SystemExit("The private server stopped; is port 11435 in use?")
            try:
                self.version = api(PRIVATE, "/api/version")["version"]
                return self
            except OSError:
                time.sleep(1)
        raise SystemExit("The private server did not become ready")

    def unload(self) -> None:
        for m in api(PRIVATE, "/api/ps").get("models", []):
            lfm.post("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
        for _ in range(60):
            if not api(PRIVATE, "/api/ps").get("models"):
                return
            time.sleep(1)

    def __exit__(self, *exc):
        try:
            self.unload()
        finally:
            subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
            self.log.close()


def run(server: Server, key: str, family: str, prompts: list[dict]) -> None:
    tag, digest = BUILDS[key]["tag"], BUILDS[key]["digest"]
    installed = {m["name"]: m["digest"] for m in api(PRIVATE, "/api/tags")["models"]}
    if installed.get(tag) != digest:
        raise SystemExit(f"{tag}: digest {installed.get(tag)} is not the protocol's {digest}")
    done = {(r["build"], r["item_id"]) for r in lfm.read_jsonl(OUT)} if OUT.exists() else set()
    todo = [p for p in prompts if (key, p["item_id"]) not in done]
    if not todo:
        return
    wait_for_gpu()

    def ask(text: str):
        return ministral.generate(tag, text, GEN) if family == "ministral" else followups.generate(tag, text)

    warm, _ = ask("Reply with only: OK")
    if "error" in warm or not full_gpu(api(PRIVATE, "/api/ps").get("models", []), tag):
        raise SystemExit(f"{tag}: not fully on the GPU, or {warm.get('error')}")
    with RUNS.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"build": key, "tag": tag, "digest": digest, "ollama": server.version,
                            "parallel_requests": server.parallel, "questions": len(todo),
                            "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    print(f"[{datetime.now():%H:%M:%S}] {key}: {tag}, {len(todo)} questions, {server.parallel} at a time", flush=True)

    with OUT.open("a", encoding="utf-8", newline="\n") as f:
        answers = completed_rows(lambda p: (p, *ask(p[f"{family}_user"])), todo, server.parallel)
        for n, (p, r, seconds) in enumerate(answers, 1):
            raw = "" if "error" in r else r.get("response", "")
            f.write(json.dumps({
                "build": key, "item_id": p["item_id"], "paper_id": p["paper_id"],
                "score": followups.score("longbench_qasper", {"answers": p["answers"]}, raw)["score"],
                "prompt_tokens": r.get("prompt_eval_count"), "expected_prompt_tokens": p[f"{family}_tokens"],
                "eval_count": r.get("eval_count"), "done_reason": "error" if "error" in r else r.get("done_reason"),
                "error": r.get("error"), "latency_s": seconds, "response": raw}, ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"[{datetime.now():%H:%M:%S}]   {key} {n}/{len(todo)}", flush=True)
    if not full_gpu(api(PRIVATE, "/api/ps").get("models", []), tag):
        raise SystemExit(f"{tag}: left the GPU during the run")
    server.unload()


def main(wanted: list[str]) -> None:
    if lfm.sha256(PROMPTS) != json.loads((RESULTS / "inputs.json").read_text(encoding="utf-8"))["prompts_sha256"]:
        raise SystemExit("The prompts are not the recorded ones")
    prompts = lfm.read_jsonl(PROMPTS)
    for family, parallel in WORKERS.items():
        keys = [k for k in BUILDS if k.startswith(family) and (not wanted or k in wanted)]
        if keys:
            wait_for_gpu()
            with Server(parallel) as server:
                for key in keys:
                    run(server, key, family, prompts)
    print(f"[{datetime.now():%H:%M:%S}] finished", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
