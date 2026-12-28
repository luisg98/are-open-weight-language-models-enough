"""HumanEval+ generation on the desktop (RTX 5060 Ti), the fifth English benchmark of the desktop matrix.

The four configurations are those of run_desktop_matrix.py: same build digest, context window, output cap,
reasoning effort, temperature 0 and seed 42, read from the archived *_configuration.json files. The prompt and the
164 problems are those of the laptop matrix. This script only writes the answers. The generated code never runs here:
score_desktop_humaneval.py scores it inside the network-isolated Docker container of the laptop runs.

    python -B experiments/rq1_local_matrix/desktop_humaneval.py --prepare   # dataset, frozen protocol, no model calls
    python -B experiments/rq1_local_matrix/desktop_humaneval.py --smoke OUT # two problems per model, written to OUT
    python -B experiments/rq1_local_matrix/desktop_humaneval.py --run       # waits for a free card, then all 656 answers
    python -B experiments/rq1_local_matrix/desktop_humaneval.py --run --now # the same without waiting

Each model starts only when the graphics card is almost free (about 870 MiB were in use in the original runs) and nobody
has touched the keyboard or mouse for five minutes, because other programs change the latency. It first repeats ten GSM8K problems of the original run as a control.
The run resumes where it stopped. A file named STOP in the output folder ends it after the current request.
"""
from __future__ import annotations

import argparse
import ctypes
import gzip
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from run_desktop_matrix import append, now, records, resources  # noqa: E402
from rq1.common import CACHE, download, file_hash, read  # noqa: E402
from rq1.prepare import write_items  # noqa: E402
from rq1.tasks import load_items, prompt  # noqa: E402

RESULTS = ROOT / "results/rq1_local_matrix"
ORIGINAL = RESULTS / "rtx_matrix_20261206"
OUT = RESULTS / "rtx_humaneval_20261228"
PARENT = RESULTS / "matrix_parent_v2_protocol.json"
HOST = "http://127.0.0.1:11434"
MODELS = ("gemma4_26b", "gptoss_20b", "qwen4_35b", "eurollm_22b")
BENCH = "humaneval_plus"
URL = "https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz"
MAX_GPU_USED_MIB = 1500
IDLE_SECONDS = 300
WAIT_HOURS = 72
CONTROLS = 10


class Stop(Exception):
    """The STOP file was created, or the waiting time ran out."""


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def call(route: str, payload: dict | None = None, timeout: int = 60) -> dict:
    """One request. Server-side errors come back as {'error': ...}; an unreachable server raises."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    try:
        with urlopen(Request(HOST + route, data=body, headers={"Content-Type": "application/json"}),
                     timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")
        try:
            return {"error": json.loads(text).get("error", text)}
        except ValueError:
            return {"error": f"HTTP {exc.code}: {text[:300]}"}


def ensure_dataset() -> None:
    """Rebuilds the cached problem file when it is missing and checks it against the frozen manifest."""
    manifest = read(CACHE / "datasets.manifest.json")
    entry = manifest["datasets"][BENCH]["test"]
    path = CACHE / entry["path"]
    if not path.exists():
        source = download(URL, CACHE / "downloads/HumanEvalPlus-v0.1.10.jsonl.gz")
        lines = gzip.decompress(source.read_bytes()).decode("utf-8").splitlines()
        items = [json.loads(line) for line in lines if line.strip()]
        write_items(BENCH, "test", [dict(item, item_id=item["task_id"]) for item in items])
    if file_hash(path) != entry["sha256"]:
        raise SystemExit("HumanEval+ differs from the dataset frozen for the laptop matrix")


def configuration(key: str) -> dict:
    return json.loads((ORIGINAL / f"{key}_configuration.json").read_text(encoding="utf-8"))


def texts() -> dict[str, str]:
    result = {}
    for item in load_items(BENCH):
        fn, text, stop = prompt(BENCH, item)
        assert stop is None
        result[item["item_id"]] = fn(text)
    if list(result) != read(PARENT)["items"][BENCH]["ids"]:
        raise SystemExit("Problem list differs from the laptop matrix")
    return result


def prepare() -> dict:
    ensure_dataset()
    path = OUT / "protocol.json"
    prompts = texts()
    tags = {m["name"]: m["digest"] for m in call("/api/tags")["models"]}
    configs = {key: configuration(key) for key in MODELS}
    for key, config in configs.items():
        if tags.get(config["model"]) != config["digest"]:
            raise SystemExit(f"{key}: the installed build differs from the original run")
    protocol = {
        "name": "HumanEval+ on the desktop, fifth benchmark of the desktop matrix",
        "benchmark": BENCH, "items": list(prompts),
        "prompt_sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in prompts.items()},
        "dataset_sha256": read(CACHE / "datasets.manifest.json")["datasets"][BENCH]["test"]["sha256"],
        "models": {key: {k: c[k] for k in ("model", "digest", "num_ctx", "num_predict", "think", "temperature", "seed")}
                   for key, c in configs.items()},
        "order": list(MODELS), "requests_per_item": 1,
        "ollama": call("/api/version")["version"],
        "ollama_environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("OLLAMA_")},
        "max_gpu_used_before_load_mib": MAX_GPU_USED_MIB, "idle_seconds_before_load": IDLE_SECONDS,
        "controls": f"first {CONTROLS} GSM8K problems of the original run, repeated and compared, not scored",
        "failed_requests": "a request that fails twice on the server is kept with an empty answer and scores zero",
        "scoring": "score_desktop_humaneval.py, container of the laptop matrix",
    }
    if path.exists():
        frozen = json.loads(path.read_text(encoding="utf-8"))
        changed = [k for k in protocol if k != "ollama_environment" and frozen.get(k) != protocol[k]]
        if changed:
            raise SystemExit(f"The frozen protocol differs in: {', '.join(changed)}")
        return frozen
    OUT.mkdir(parents=True, exist_ok=True)
    protocol["created_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return protocol


def check_stop() -> None:
    if (OUT / "STOP").exists():
        raise Stop("STOP file found")


class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


def idle_seconds() -> float:
    """Seconds since the last use of the keyboard or mouse."""
    info = LASTINPUTINFO(ctypes.sizeof(LASTINPUTINFO), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        raise OSError("GetLastInputInfo failed")
    return ((ctypes.windll.kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000


def wait_free_card(at_once: bool = False) -> dict:
    """Waits until no model is loaded, the card is almost free and the computer is not in use, for one minute.

    With at_once it waits only for models that other programs have loaded.
    """
    limit, quiet, last = time.monotonic() + WAIT_HOURS * 3600, 0, 0.0
    while time.monotonic() < limit:
        check_stop()
        try:
            state, loaded = resources(), call("/api/ps").get("models")
        except (URLError, OSError) as exc:
            state, loaded = None, exc
        free = state is not None and not loaded and state["gpu_used_mib"] <= MAX_GPU_USED_MIB \
            and state["gpu_util_percent"] <= 15 and idle_seconds() >= IDLE_SECONDS
        quiet = quiet + 1 if free else 0
        if quiet >= 4 or (at_once and state is not None and not loaded):
            return state
        if not free and time.monotonic() - last > 1800:
            used = f"{state['gpu_used_mib']} MiB in use" if state else "state unknown"
            log(f"Waiting for the card: {used} (limit {MAX_GPU_USED_MIB}), models loaded: {loaded or 'none'}, "
                f"idle for {idle_seconds():.0f} s.")
            last = time.monotonic()
        time.sleep(15)
    raise Stop(f"the card was not free within {WAIT_HOURS} hours")


def generate(config: dict, text: str, stop: list[str] | None = None) -> tuple[dict, float]:
    options = {"temperature": 0, "seed": 42, "num_ctx": config["num_ctx"], "num_predict": config["num_predict"]}
    if stop:
        options["stop"] = stop
    payload = {"model": config["model"], "prompt": text, "think": config["think"], "stream": False,
               "truncate": False, "shift": False, "keep_alive": "10m", "options": options}
    failures = 0
    while True:
        started = time.monotonic()
        try:
            data = call("/api/generate", payload, 3600)
        except (URLError, OSError) as exc:
            failures += 1
            if failures > 10:
                raise
            log(f"Server not reachable ({exc}); trying again in 60 s.")
            time.sleep(60)
            continue
        elapsed = time.monotonic() - started
        if data.get("error") and failures == 0:
            log(f"Request failed ({data['error']}); repeating it once.")
            failures += 1
            continue
        return data, elapsed


def row_of(key: str, bench: str, item_id: str, data: dict, elapsed: float, before: dict) -> dict:
    return {"model_key": key, "benchmark": bench, "item_id": item_id, "response": data.get("response") or "",
            "thinking": data.get("thinking") or "", "done_reason": "error" if data.get("error") else data.get("done_reason"),
            "error": data.get("error"), "prompt_tokens": data.get("prompt_eval_count"),
            "generated_tokens": data.get("eval_count"), "latency_s": elapsed,
            "total_duration_ns": data.get("total_duration"), "load_duration_ns": data.get("load_duration"),
            "resources_before": before, "resources_after": resources(), "computer_idle_s": round(idle_seconds()), "at": now()}


def loaded_size(model: str) -> dict:
    entry = next((m for m in call("/api/ps").get("models", []) if m.get("name") == model), {})
    return {k: entry.get(k) for k in ("size", "size_vram", "context_length")}


def original_size(key: str, context: int) -> dict:
    rows = [r for r in records(ORIGINAL / f"{key}_context_probes.jsonl") if r.get("requested") == context]
    return {k: rows[-1].get(k) for k in ("size", "size_vram")} if rows else {}


def controls(key: str, config: dict) -> None:
    """Repeats ten GSM8K problems of the original run, to show that the setup still behaves the same."""
    path = OUT / f"{key}_controls.jsonl"
    done = {r["item_id"] for r in records(path)}
    original = [r for r in records(ORIGINAL / f"{key}_predictions.jsonl") if r["benchmark"] == "gsm8k"][:CONTROLS]
    items = {x["item_id"]: x for x in load_items("gsm8k")}
    for old in original:
        if old["item_id"] in done:
            continue
        check_stop()
        fn, text, stop = prompt("gsm8k", items[old["item_id"]])
        before = resources()
        data, elapsed = generate(config, fn(text), stop)
        row = row_of(key, "gsm8k", old["item_id"], data, elapsed, before)
        row.update(same_text=row["response"] == old["response"], original_latency_s=old["latency_s"])
        append(path, row)
    rows = records(path)
    log(f"{key}: controls, {sum(r['same_text'] for r in rows)}/{len(rows)} identical answers; mean latency "
        f"{sum(r['latency_s'] for r in rows) / len(rows):.1f} s, originally "
        f"{sum(r['original_latency_s'] for r in rows) / len(rows):.1f} s.")


def run_model(key: str, prompts: dict[str, str], at_once: bool) -> None:
    path = OUT / f"{key}_predictions.jsonl"
    done = {r["item_id"] for r in records(path)}
    if len(done) == len(prompts):
        log(f"{key}: already complete.")
        return
    config = configuration(key)
    state = wait_free_card(at_once)
    log(f"{key}: starting with {state['gpu_used_mib']} MiB in use on the card, {len(done)} answers already written.")
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # keep the computer awake while it works
    try:
        data, _ = generate({**config, "num_predict": 8}, "Reply with OK.")
        if data.get("error"):
            raise RuntimeError(f"{key} does not load: {data['error']}")
        size = {"model_key": key, "now": loaded_size(config["model"]), "original": original_size(key, config["num_ctx"]),
                "gpu_used_before_mib": state["gpu_used_mib"], "waited_for_idle": not at_once,
                "ollama": call("/api/version")["version"], "at": now()}
        append(OUT / "loads.jsonl", size)
        log(f"{key}: loaded, {size}")
        controls(key, config)
        for number, (item_id, text) in enumerate(prompts.items(), 1):
            if item_id in done:
                continue
            check_stop()
            before = resources()
            data, elapsed = generate(config, text)
            append(path, row_of(key, BENCH, item_id, data, elapsed, before))
            if number % 20 == 0:
                log(f"{key}: {number}/{len(prompts)}")
        log(f"{key}: complete.")
    finally:
        call("/api/generate", {"model": config["model"], "keep_alive": 0, "stream": False}, 120)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def smoke(folder: Path, keys: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    prompts = texts()
    for key in keys:
        config = configuration(key)
        for item_id in list(prompts)[:2]:
            data, elapsed = generate(config, prompts[item_id])
            row = row_of(key, BENCH, item_id, data, elapsed, resources())
            append(folder / f"{key}_smoke.jsonl", row)
            log(f"{key} {item_id}: {elapsed:.1f} s, {row['generated_tokens']} tokens, {row['done_reason']}")
        log(f"{key}: now {loaded_size(config['model'])}, original {original_size(key, config['num_ctx'])}")
        call("/api/generate", {"model": config["model"], "keep_alive": 0, "stream": False}, 120)


def main() -> None:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--smoke", type=Path, metavar="OUT")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--now", action="store_true", help="do not wait for an idle computer")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = parser.parse_args()
    if args.smoke:
        ensure_dataset()
        smoke(args.smoke, args.models)
        return
    protocol = prepare()
    log(f"Protocol frozen {protocol['created_utc']}: {len(protocol['items'])} problems, {len(protocol['models'])} models.")
    if args.prepare:
        return
    prompts = texts()
    failed = []
    try:
        for key in args.models:
            try:
                run_model(key, prompts, args.now)
            except Stop:
                raise
            except Exception as exc:  # one model must not stop the others
                failed.append(key)
                append(OUT / "errors.jsonl", {"model_key": key, "error": repr(exc), "at": now()})
                log(f"{key}: stopped by an error: {exc!r}; going on with the next model.")
    except Stop as exc:
        log(f"Stopped: {exc}. Start again with --run to go on.")
        return
    log("Finished with errors in: " + ", ".join(failed) if failed else "Finished: all answers written.")


if __name__ == "__main__":
    main()
