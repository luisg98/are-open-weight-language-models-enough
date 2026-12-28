"""Private Ollama server and a bounded pilot for the Qasper evaluation battery.

Started when evaluation begins, after all training.
The pilot uses synthetic prompts, never evaluation scores. Parallelism is adopted
only with >=15% throughput gain, full GPU residency and identical pilot responses
to the single-request baseline on both the base and the archived fine-tune.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import common

PLAN_VERSION = "qasper_parallel_pilot_v1"
PILOT_MODELS = ("own_base", "ft_s42")
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 256}
SERVER_SETTINGS = {"OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0",
                   "OLLAMA_FLASH_ATTENTION": "true", "OLLAMA_NOPRUNE": "true"}
CONTEXT = "\n".join(f"Record {i}: station Cedar measured 17 units; station Pine measured 23 units."
                    for i in range(220))
PROMPTS = [
    "Calculate 17 * 23. Return only the integer.",
    "A train travels 180 km in 3 hours. What is its average speed? Return only the number in km/h.",
    "Write exactly three short sentences explaining why leaves are green.",
    "Explica em portugues, em cerca de 80 palavras, como se forma a chuva.",
    'Return only a JSON object with keys "city" and "country" for Lisbon and Portugal.',
    "List the integers from 1 to 20 in ascending order, separated by commas, without commentary.",
    CONTEXT + "\nWhich station measured 23 units? Answer with only the station name.",
    CONTEXT + "\nSummarize the measurements in two short sentences.",
]


def completed_rows(fn, jobs, workers: int):
    """Keep at most workers requests pending; only the caller writes records."""
    if workers == 1:
        for job in jobs:
            yield fn(job)
        return
    queue = iter(jobs)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        running = set()
        for _ in range(workers):
            job = next(queue, None)
            if job is not None:
                running.add(pool.submit(fn, job))
        while running:
            done, running = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                yield future.result()
                job = next(queue, None)
                if job is not None:
                    running.add(pool.submit(fn, job))


def full_gpu(models: list[dict], tag: str) -> bool:
    return any(m["name"] == tag and m.get("size", 0) > 0 and
               m.get("size_vram", 0) >= m["size"] for m in models)


def choose(trials: list[dict]) -> int:
    baseline = next(t for t in trials if t["parallel"] == 1)
    if not baseline["ok"]:
        raise RuntimeError("The serial pilot failed; evaluation cannot start")
    eligible = [t for t in trials if t["parallel"] > 1 and t["ok"] and t["identical"] and
                baseline["seconds"] / t["seconds"] >= 1.15]
    return min(eligible, key=lambda t: t["seconds"])["parallel"] if eligible else 1


class EvaluationRuntime:
    def __init__(self, models: dict, tags: dict, version: str):
        self.models, self.tags, self.version = models, tags, version
        self.freeze = common.REPORTS / "qasper_robustness_execution.json"
        self.pilot = common.REPORTS / "qasper_parallel_pilot_20261210.jsonl"
        self.original_url = common.OLLAMA
        self.url = "http://127.0.0.1:11435"
        self.proc = self.log = None
        self.parallel = 1
        self.signature = {"plan": PLAN_VERSION, "model_digests": tags, "ollama": version,
                          "server_settings": SERVER_SETTINGS,
                          "protocol_sha256": common.sha256(common.HERE / "protocol_robustness.json"),
                          "source_sha256": {name: common.sha256(common.HERE / name) for name in
                                            ("14_run_robustness.py", "parallel_runtime.py", "common.py",
                                             "09_run_controls.py", "12_run_followups.py")}}

    def api(self, route: str) -> dict:
        with urlopen(self.url + route, timeout=15) as response:
            return json.loads(response.read())

    def unload(self) -> None:
        for model in self.api("/api/ps").get("models", []):
            result = common.post("/api/generate", {"model": model["name"], "keep_alive": 0, "stream": False})
            if "error" in result:
                raise RuntimeError(result["error"])

    def require_gpu(self, tag: str) -> None:
        if not full_gpu(self.api("/api/ps").get("models", []), tag):
            raise RuntimeError(f"{tag}: model or cache spilled off the GPU")

    def start(self, parallel: int) -> None:
        self.stop()
        # Refuse to interfere with another service on the private port.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 11435))
        env = dict(os.environ, **SERVER_SETTINGS, OLLAMA_HOST="127.0.0.1:11435",
                   OLLAMA_NUM_PARALLEL=str(parallel))
        executable = shutil.which("ollama")
        if not executable:
            raise RuntimeError("Ollama executable not found")
        self.log = (common.REPORTS / f"qasper_parallel_server_{parallel}.log").open("a", encoding="utf-8")
        self.proc = subprocess.Popen([executable, "serve"], env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        common.OLLAMA = self.url
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Private Ollama server exited: {self.proc.returncode}")
            try:
                if self.api("/api/version").get("version") == self.version:
                    self.parallel = parallel
                    return
            except OSError:
                pass
            time.sleep(1)
        raise RuntimeError("Private Ollama server did not become ready")

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    self.unload()
                except Exception:
                    pass
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
                else:
                    self.proc.terminate()
                self.proc.wait(timeout=30)
            self.proc = None
        if self.log is not None:
            self.log.close()
            self.log = None
        common.OLLAMA = self.original_url

    def trial(self, parallel: int, baseline: dict | None) -> tuple[dict, dict]:
        self.start(parallel)
        outputs, all_ok, seconds = {}, True, 0.0
        for key in PILOT_MODELS:
            tag = self.models[key]
            self.unload()
            warm = common.post("/api/generate", {"model": tag, "prompt": "Reply only: OK", "think": False,
                                               "stream": False, "options": OPTIONS})
            if "error" in warm:
                raise RuntimeError(warm["error"])
            self.require_gpu(tag)

            def answer(job):
                index, prompt = job
                result = common.post("/api/generate", {"model": tag, "prompt": prompt, "think": False,
                                                      "stream": False, "options": OPTIONS})
                return index, result

            started = time.monotonic()
            results = list(completed_rows(answer, enumerate(PROMPTS), parallel))
            seconds += time.monotonic() - started
            self.require_gpu(tag)
            with self.pilot.open("a", encoding="utf-8", newline="\n") as handle:
                for index, result in results:
                    ok = (not result.get("error") and bool(result.get("done")) and
                          bool(result.get("response", "").strip()))
                    all_ok = all_ok and ok
                    outputs[f"{key}:{index}"] = (result.get("response"), result.get("done_reason"),
                                                  result.get("prompt_eval_count"))
                    handle.write(json.dumps({"parallel": parallel, "model_key": key, "pilot_id": index,
                                             "options": OPTIONS, "result": result}, ensure_ascii=False) + "\n")
        same = baseline is None or outputs == baseline
        return {"parallel": parallel, "seconds": seconds, "ok": all_ok, "identical": same}, outputs

    def __enter__(self):
        try:
            if self.freeze.exists():
                frozen = json.loads(self.freeze.read_text(encoding="utf-8"))
                if frozen["signature"] != self.signature:
                    raise RuntimeError("Evaluation identity changed since execution was frozen")
                self.start(frozen["parallel_requests"])
                return self
            battery = common.REPORTS / "qasper_lfm3_robustness_20261210.jsonl"
            if battery.exists() and battery.stat().st_size:
                raise RuntimeError("Existing evaluation responses have no runtime freeze; refusing to mix settings")
            trials, baseline = [], None
            for parallel in (1, 2, 4):
                try:
                    trial, outputs = self.trial(parallel, baseline)
                    if parallel == 1:
                        baseline = outputs
                except Exception as exc:
                    trial = {"parallel": parallel, "ok": False, "identical": False,
                             "seconds": 0, "error": f"{type(exc).__name__}: {exc}"}
                trials.append(trial)
                print("Parallel pilot: " + json.dumps(trial), flush=True)
                if parallel == 1 and not trial["ok"]:
                    raise RuntimeError("Serial pilot failed")
            selected = choose(trials)
            record = {"signature": self.signature, "parallel_requests": selected,
                      "server_parallel": selected, "trials": trials, "pilot_options": OPTIONS,
                      "pilot_prompts_sha256": hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest(),
                      "decision": ">=15% gain, exact pilot response/token-count agreement and full GPU residency; otherwise serial",
                      "created_utc": datetime.now(timezone.utc).isoformat()}
            part = self.freeze.with_suffix(".json.part")
            part.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            part.replace(self.freeze)
            self.start(selected)
            print(f"Evaluation frozen at {selected} concurrent request(s) for every model", flush=True)
            return self
        except BaseException:
            self.stop()
            raise

    def __exit__(self, *exc):
        self.stop()
