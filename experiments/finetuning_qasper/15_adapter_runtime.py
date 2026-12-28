"""Adapter on demand: the unmerged LoRA applied only to Qasper requests (protocol_robustness.json,
"adapter_runtime"). Ollama no longer loads adapters (11_build_adapter.py), so this step uses llama.cpp's
llama-server (release b12870, official Windows CUDA 13.5 build), which loads a LoRA GGUF next to the base
and takes the adapter's scale with each request.

Two steps, because rendering needs the tokenizer (CUDA venv) and scoring needs the RQ1 scorers (system
Python):

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/15_adapter_runtime.py prepare
    python experiments/finetuning_qasper/15_adapter_runtime.py run [arm ...]

`prepare` renders the Qasper-200 (full paper), GSM8K-300 and IFEval-541 prompts with the LFM3 chat template
(enable_thinking=False), as Ollama's renderer does, into work/adapter_runtime_prompts.jsonl. `run` starts
one server at a time with Ollama's models unloaded, measures its GPU memory, runs the arms and appends one
JSON line per request to results/finetuning_qasper/qasper_lfm3_adapter_runtime_20261210.jsonl (resumable);
server records go to ..._servers.jsonl.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from common import CACHE, REPORTS, ROOT, WORK, read_jsonl, sha256, write_jsonl

SERVER = CACHE / "llama-bin-b12870-cuda" / "llama-server.exe"
PORT = 8091
URL = f"http://127.0.0.1:{PORT}"
PROMPTS = WORK / "adapter_runtime_prompts.jsonl"
OUT = REPORTS / "qasper_lfm3_adapter_runtime_20261210.jsonl"
SERVERS = OUT.with_name("qasper_lfm3_adapter_runtime_20261210_servers.jsonl")
GGUF = {"merged": WORK / "gguf/ft-f16.gguf", "base": WORK / "gguf/own_base-f16.gguf", "lora": WORK / "gguf/ft-lora-f16.gguf"}
SAMPLING = {"temperature": 0, "seed": 42, "top_k": 50, "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.1,
            "repeat_last_n": 8192, "n_predict": 2048, "cache_prompt": False}
# repeat_last_n: Ollama's -1 means the whole context; llama-server's request API refuses -1, so the
# context size (8,192) is given instead, which is the same window.


def visible(raw: str) -> str:
    """The answer Ollama's lfm3 parser returns: a leading <think> block is hidden reasoning, and an
    unterminated one (output cap reached while reasoning) leaves no visible answer."""
    text = raw.lstrip()
    if not text.startswith("<think>"):
        return raw
    end = text.find("</think>")
    return "" if end < 0 else text[end + len("</think>"):].lstrip()
# arm -> (server, scale or None, tasks)
ARMS = {
    "merged_qasper": ("merged", None, ["qasper"]),
    "adapter_on_qasper": ("base_plus_adapter", 1.0, ["qasper"]),
    "adapter_off_retention": ("base_plus_adapter", 0.0, ["gsm8k", "ifeval"]),
    "interleaved": ("base_plus_adapter", "alternate", ["qasper", "gsm8k"]),
    "base_retention": ("base", None, ["gsm8k", "ifeval"]),
    "base_qasper": ("base", None, ["qasper"]),
}


# ---------------------------------------------------------------- prepare (CUDA venv)
def prepare() -> None:
    from transformers import AutoTokenizer
    from common import HF_BASE, chat_prompt
    tok = AutoTokenizer.from_pretrained(str(HF_BASE))
    sys.path.insert(0, str(ROOT / "experiments/rq1_local_matrix"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("controls", Path(__file__).with_name("09_run_controls.py"))
    controls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controls)
    from rq1.tasks import load_items, prompt
    rows = []
    for p in read_jsonl(WORK / "eval_prompts.jsonl"):
        rows.append({"task": "qasper", "item_id": p["item_id"], "prompt": chat_prompt(tok, p["full_user"]), "stop": []})
    for item in controls.gsm8k_items():
        fn, ctx, stop = prompt("gsm8k", item)
        rows.append({"task": "gsm8k", "item_id": item["item_id"], "prompt": chat_prompt(tok, fn(ctx)), "stop": stop or []})
    for item in load_items("ifeval"):
        fn, ctx, stop = prompt("ifeval", item)
        rows.append({"task": "ifeval", "item_id": item["item_id"], "prompt": chat_prompt(tok, fn(ctx)), "stop": stop or []})
    write_jsonl(PROMPTS, rows)
    print({t: sum(r["task"] == t for r in rows) for t in ("qasper", "gsm8k", "ifeval")}, sha256(PROMPTS))


# ---------------------------------------------------------------- run (Python)
def http(path: str, payload: dict | None = None, timeout: float = 900.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(URL + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def gpu_used_mib() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.strip().splitlines()[0])


def process_mib(pid: int) -> float | None:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0] == str(pid):
            try:
                return float(parts[1])
            except ValueError:
                return None
    return None


class MemorySampler:
    def __init__(self):
        self.peak, self._stop = 0.0, threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, gpu_used_mib())
            time.sleep(0.5)

    def stop(self) -> float:
        self._stop.set()
        self.t.join()
        return self.peak


def unload_ollama() -> None:
    from common import post
    try:
        for m in json.loads(urlopen("http://127.0.0.1:11434/api/ps", timeout=30).read()).get("models", []):
            post("/api/generate", {"model": m["name"], "keep_alive": 0, "stream": False})
    except Exception:
        pass
    time.sleep(3)


def start(server: str) -> tuple[subprocess.Popen, dict]:
    unload_ollama()
    idle = gpu_used_mib()
    model = GGUF["merged"] if server == "merged" else GGUF["base"]
    args = [str(SERVER), "-m", str(model), "-ngl", "999", "-c", "8192", "-np", "1", "--host", "127.0.0.1",
            "--port", str(PORT), "--no-webui"]
    if server == "base_plus_adapter":
        args += ["--lora", str(GGUF["lora"]), "--lora-init-without-apply"]
    log = (REPORTS / f"llama_server_{server}.log").open("a", encoding="utf-8")
    t0 = time.monotonic()
    proc = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server ({server}) exited with {proc.returncode}")
        try:
            if http("/health", timeout=5).get("status") == "ok":
                break
        except Exception:
            pass
        if time.monotonic() - t0 > 600:
            proc.kill()
            raise SystemExit(f"llama-server ({server}) did not become ready")
        time.sleep(1)
    load_s = time.monotonic() - t0
    warm = {"prompt": "Hello", **SAMPLING, "n_predict": 4}
    if server == "base_plus_adapter":
        warm["lora"] = [{"id": 0, "scale": 0.0}]
    http("/completion", warm)
    time.sleep(2)
    rec = {"server": server, "args": args[1:], "pid": proc.pid, "load_s": load_s, "gpu_idle_mib": idle,
           "gpu_loaded_mib": gpu_used_mib(), "process_mib": process_mib(proc.pid),
           "props": {k: v for k, v in http("/props").items() if k in ("build_info", "model_path", "n_ctx", "total_slots")},
           "lora_adapters": http("/lora-adapters") if server == "base_plus_adapter" else None,
           "started_utc": datetime.now(timezone.utc).isoformat(),
           "sha256": {p.name: sha256(p) for p in [model] + ([GGUF["lora"]] if server == "base_plus_adapter" else [])}}
    return proc, rec


def stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(3)


def complete(row: dict, scale) -> tuple[dict, float]:
    payload = {"prompt": row["prompt"], **SAMPLING, "stop": row["stop"]}
    if scale is not None:
        payload["lora"] = [{"id": 0, "scale": scale}]
    t0 = time.monotonic()
    r = http("/completion", payload)
    return r, time.monotonic() - t0


def run_arm(arm: str, prompts: dict, done: set, score_fn, items: dict) -> int:
    server, scale, tasks = ARMS[arm]
    if scale == "alternate":
        q = [r for r in prompts["qasper"]]
        g = prompts["gsm8k"][:200]
        sequence = [(x, s) for pair in zip(q, g) for x, s in ((pair[0], 1.0), (pair[1], 0.0))]
    else:
        sequence = [(r, scale) for t in tasks for r in prompts[t]]
    todo = [(r, s) for r, s in sequence if (arm, r["task"], r["item_id"]) not in done]
    for n, (row, s) in enumerate(todo, 1):
        r, dt = complete(row, s)
        raw = r.get("content", "")
        answer = visible(raw)
        bench = {"qasper": "longbench_qasper", "gsm8k": "gsm8k", "ifeval": "ifeval"}[row["task"]]
        sc = score_fn(bench, items[row["task"]][row["item_id"]], answer)
        t = r.get("timings", {})
        rec = {"arm": arm, "server": server, "scale": s, "task": row["task"], "item_id": row["item_id"],
               "position": n, "score": sc["score"], "prompt_loose": sc.get("prompt_loose"),
               "prompt_tokens": t.get("prompt_n"), "predicted_tokens": t.get("predicted_n"),
               "prompt_ms": t.get("prompt_ms"), "predicted_ms": t.get("predicted_ms"),
               "prompt_per_second": t.get("prompt_per_second"), "predicted_per_second": t.get("predicted_per_second"),
               "stop_type": r.get("stop_type"), "truncated": r.get("truncated"), "latency_s": dt, "response": answer, "raw": raw}
        with OUT.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if n % 100 == 0:
            print(f"[{datetime.now():%H:%M:%S}]   {arm} {n}/{len(todo)}", flush=True)
    return len(todo)


def run(wanted: list[str]) -> None:
    sys.path.insert(0, str(ROOT / "experiments/rq1_local_matrix"))
    from rq1.tasks import load_items, score
    prompts: dict = {"qasper": [], "gsm8k": [], "ifeval": []}
    for r in read_jsonl(PROMPTS):
        prompts[r["task"]].append(r)
    items = {"qasper": {x["item_id"]: x for x in load_items("longbench_qasper")},
             "gsm8k": {x["item_id"]: x for x in load_items("gsm8k")},
             "ifeval": {x["item_id"]: x for x in load_items("ifeval")}}
    done = {(r["arm"], r["task"], r["item_id"]) for r in read_jsonl(OUT)} if OUT.exists() else set()
    arms = [a for a in ARMS if not wanted or a in wanted]
    for server in ("merged", "base_plus_adapter", "base"):
        mine = [a for a in arms if ARMS[a][0] == server]
        pending = [a for a in mine if any((a, r["task"], r["item_id"]) not in done
                                          for t in ARMS[a][2] for r in prompts[t])]
        if not pending:
            continue
        proc, rec = start(server)
        print(f"[{datetime.now():%H:%M:%S}] {server}: loaded in {rec['load_s']:.1f} s, "
              f"{rec['gpu_loaded_mib'] - rec['gpu_idle_mib']:.0f} MiB over idle", flush=True)
        sampler = MemorySampler()
        try:
            for arm in pending:
                print(f"[{datetime.now():%H:%M:%S}] {arm}", flush=True)
                run_arm(arm, prompts, done, score, items)
        finally:
            rec["gpu_peak_mib"] = sampler.stop()
            rec["gpu_end_mib"] = gpu_used_mib()
            rec["process_end_mib"] = process_mib(proc.pid)
            rec["arms"] = pending
            rec["finished_utc"] = datetime.now(timezone.utc).isoformat()
            with SERVERS.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(rec) + "\n")
            stop(proc)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["prepare"]:
        prepare()
    elif sys.argv[1:2] == ["run"]:
        run(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
