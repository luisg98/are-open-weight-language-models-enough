"""Serial Ollama pilot and main campaign with native prompt fitting and journals."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
from urllib.error import HTTPError, URLError

from common import CAP, OUT, ROOT, TASKS, append, atomic, digest, frozen_json, journal, journal_path, now, read_json, score, text_hash
from prepare import load_documents, prompt_parts
from rq1.common import api as request
from rq1.runtime import Runtime
from run_desktop_matrix import resources

HOST = "http://127.0.0.1:11434"
OTHER = "http://127.0.0.1:11435"
MIN_DISK = 15_000_000_000
SERVER_LOG = Path(os.environ["LOCALAPPDATA"]) / "Ollama/server.log"


def log(message):
    print(f"[{now()}] {message}", flush=True)


def api(route, payload=None, timeout=30, host=HOST):
    return request(host + route, payload, timeout=timeout)


def state(**fields):
    value = {"pid": os.getpid(), "updated_utc": now(), **fields}
    # A Windows reader may briefly hold the progress file open while polling.
    for attempt in range(10):
        try:
            atomic(OUT / "state.json", value)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.1)


def disk_check():
    free = shutil.disk_usage(ROOT).free
    if free < MIN_DISK:
        raise RuntimeError(f"Disk below 15 GB: {free / 1e9:.2f} GB free")
    return free


def processes():
    command = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|ollama|llama' } "
               "| Select-Object Name,ProcessId,CommandLine | ConvertTo-Json -Compress")
    result = subprocess.check_output(["powershell", "-NoProfile", "-Command", command],
                                     text=True, encoding="utf-8", errors="replace", timeout=30)
    data = json.loads(result) if result.strip() else []
    return data if isinstance(data, list) else [data]


def active_pulls(procs):
    return [p for p in procs if p["Name"].lower() == "ollama.exe" and
            re.search(r"\bpull\s", p.get("CommandLine") or "", re.I)]


def multiple_servers(procs):
    return sum(p["Name"].lower() == "ollama.exe" and bool(re.search(r"\bserve\b", p.get("CommandLine") or "", re.I))
               for p in procs) > 1


def other_resident():
    try:
        return api("/api/ps", timeout=5, host=OTHER)["models"]
    except URLError as exc:
        if getattr(exc.reason, "winerror", None) == 10061 or isinstance(exc.reason, ConnectionRefusedError):
            return []
        raise


def wait_idle(model=None):
    """Never evict a model or terminate a process owned by another session."""
    while True:
        free = disk_check()
        procs = processes()
        resident = api("/api/ps")["models"]
        other = other_resident()
        gpu = resources()
        allowed = {model["tag"].lower()} if model else set()
        busy = [m for m in resident if m["name"].lower() not in allowed]
        pulls = active_pulls(procs)
        if not (busy or other or pulls or gpu["gpu_util_percent"] > 15):
            return {"disk_free_bytes": free, "resources": gpu, "resident": resident, "other_resident": other,
                    "processes": [{"name": p["Name"], "pid": p["ProcessId"]} for p in procs]}
        state(status="waiting_for_resources", model=model["key"] if model else None,
              resident=[m["name"] for m in busy + other], pulls=[p["ProcessId"] for p in pulls], gpu=gpu)
        log(f"Waiting for idle resources: GPU {gpu['gpu_util_percent']}%, resident {len(busy)+len(other)}, pulls {len(pulls)}")
        time.sleep(30)


def server_environment():
    # The server's startup log reports its effective environment. The client
    # process's environment can differ from the already-running GUI server.
    with SERVER_LOG.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if 'msg="server config"' in line and 'env="map[' in line:
                raw = line.split('env="map[', 1)[1].rsplit(']"', 1)[0]
                matches = list(re.finditer(r"(?:^| )([A-Z][A-Z_0-9]+):", raw))
                return {m.group(1): raw[m.end():matches[i+1].start() if i+1 < len(matches) else len(raw)].strip()
                        for i, m in enumerate(matches) if m.group(1).startswith("OLLAMA_") or
                        m.group(1) in {"CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
                                       "HIP_VISIBLE_DEVICES", "HSA_OVERRIDE_GFX_VERSION", "ROCR_VISIBLE_DEVICES",
                                       "LLAMA_ARG_FIT", "LLAMA_ARG_FIT_TARGET"}}
    raise RuntimeError("Cannot verify effective Ollama server environment from startup log")


def tags():
    return {m["name"].lower(): m for m in api("/api/tags")["models"]}


def ensure_models(specs):
    wait_idle()
    for model in specs:
        name = model["tag"]
        installed = tags().get(name.lower())
        if installed is None:
            wait_idle()
            state(status="downloading", model=model["key"])
            log(f"Pulling missing model {name}")
            start = time.monotonic()
            with (OUT / "download.log").open("a", encoding="utf-8") as handle:
                proc = subprocess.Popen(["ollama", "pull", name], stdout=handle, stderr=subprocess.STDOUT)
                try:
                    while proc.poll() is None:
                        disk_check()
                        time.sleep(5)
                except BaseException:
                    proc.terminate()  # Only this campaign's own pull process.
                    proc.wait(timeout=30)
                    raise
            append(OUT / "downloads.jsonl", {"model": name, "returncode": proc.returncode,
                   "wall_seconds": time.monotonic() - start, "at": now(), "free_bytes": disk_check()})
            if proc.returncode != 0:
                raise RuntimeError(f"ollama pull failed for {name}; see download.log")
            installed = tags().get(name.lower())
        if installed is None:
            raise RuntimeError(f"Model unavailable: {name}")
        if model.get("expected_digest") and installed["digest"] != model["expected_digest"]:
            raise RuntimeError(f"RQ1 digest changed for {name}: expected {model['expected_digest']}, got {installed['digest']}")
        log(f"Verified {model['key']}: {installed['digest']}")
    wait_idle()


def payload(model, prompt):
    result = {"model": model["tag"], "prompt": prompt, "format": "json", "stream": False,
              "truncate": False, "shift": False, "keep_alive": "10m", "options": model["options"]}
    if model.get("think") is not None:
        result["think"] = model["think"]
    if model.get("system_control"):
        result["system"] = model["system_control"]
    return result


def snapshot(model):
    installed = tags()[model["tag"].lower()]
    show = api("/api/show", {"model": model["tag"]})
    identity = {"model": model, "digest": installed["digest"], "ollama_version": api("/api/version")["version"],
                "server_environment": server_environment(), "template_sha256": text_hash(show["template"]),
                "request": {k: v for k, v in payload(model, "").items() if k != "prompt"},
                "inputs_sha256": digest(OUT / "inputs.json")}
    if model.get("expected_digest") and identity["digest"] != model["expected_digest"]:
        raise RuntimeError(f"RQ1 digest mismatch: {model['tag']}")
    frozen_json(OUT / "settings" / f"{model['key']}.json", identity)
    return identity, show


def native_runner(show):
    blob = re.search(r"^FROM\s+(.+)$", show["modelfile"], re.M)
    needle = Path(blob.group(1).strip().strip('"')).name if blob else ""
    matches = [p for p in processes() if needle and needle in (p.get("CommandLine") or "") and
               "--port" in (p.get("CommandLine") or "") and re.search(r"ollama|llama", p["Name"], re.I)]
    if len(matches) != 1:
        raise RuntimeError(f"Native tokenizer runner discovery: {len(matches)} matches for {needle}")
    port = re.search(r"--port(?:=|\s+)(\d+)", matches[0]["CommandLine"])
    if not port:
        raise RuntimeError("Native runner has no port")
    return f"http://127.0.0.1:{port.group(1)}"


class PromptFitter(Runtime):
    """Use the benchmark's fit() verbatim with the actual JSON/system payload."""
    def __init__(self, model, runner):
        self.model = model
        self.context = model["options"]["num_ctx"]
        self.runner = runner
        self.rendered_prompts = {}

    def render(self, prompt):
        result = api("/api/generate", {**payload(self.model, prompt), "_debug_render_only": True}, 240)
        rendered = result["_debug_info"]["rendered_template"]
        self.rendered_prompts[rendered] = prompt
        return rendered

    def fit_item(self, task, item, document):
        self.rendered_prompts.clear()
        prefix, text, suffix = prompt_parts(task, item, document["text"])
        render_prompt = lambda context: prefix + context + suffix
        rendered, tokens, removed = self.fit(render_prompt, text, CAP)
        if rendered is None:
            raise RuntimeError(f"Instructions alone exceed prompt budget: {item['id']}")
        prompt = self.rendered_prompts[rendered]
        cut = []
        if task == "qasper" and removed:
            keep = len(text) - removed
            left, right = (keep + 1) // 2, len(text) - keep // 2
            referenced = {i for ref in item["refs"] for i in ref["evidence"]}
            cut = sorted(i for i in referenced if document["spans"][i][0] < right and document["spans"][i][1] > left)
        return prompt, {"original_prompt_tokens": self.original_prompt_tokens, "fitted_prompt_tokens": tokens,
                        "removed_characters": removed, "reference_evidence_removed": bool(cut),
                        "removed_reference_paragraphs": cut, "fitted_prompt_sha256": text_hash(prompt),
                        "rendered_prompt_sha256": text_hash(rendered)}


def generate(model, prompt):
    started = time.monotonic()
    try:
        result = api("/api/generate", payload(model, prompt), 3600)
    except HTTPError as exc:
        try:
            result = json.loads(exc.read())
        except ValueError:
            result = {"error": f"HTTP {exc.code}"}
        result.setdefault("error", f"HTTP {exc.code}")
    except (OSError, URLError, TimeoutError, ValueError) as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    elapsed = time.monotonic() - started
    error = result.get("error")
    if not result.get("done") and not error:
        error = "Missing terminal Ollama response"
    fields = ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "done_reason")
    row = {k: result.get(k) for k in fields}
    seconds = (row["total_duration"] - row["load_duration"]) / 1e9 if row["total_duration"] is not None and row["load_duration"] is not None else None
    return {**row, "wall_seconds": elapsed, "seconds": seconds, "response": result.get("response") or "",
            "thinking": result.get("thinking") or "", "error": error, "done": bool(result.get("done"))}


def warm(model, show):
    observation = wait_idle()
    request = payload(model, 'Return one JSON object: {}.')
    request["options"] = dict(request["options"], num_predict=1)
    started = time.monotonic()
    response = api("/api/generate", request, 1800)
    if response.get("error") or not response.get("done"):
        raise RuntimeError(f"Warmup failed: {response.get('error', response)}")
    resident = next((r for r in api("/api/ps")["models"] if r["name"].lower() == model["tag"].lower()), {})
    if resident.get("context_length", 0) < model["options"]["num_ctx"]:
        raise RuntimeError(f"Requested context not allocated: {resident}")
    append(OUT / "events.jsonl", {"event": "warmup", "model": model["key"], "at": now(),
           "wall_seconds": time.monotonic() - started, "before": observation, "resident": resident,
           "after": resources(), "request": request})
    return PromptFitter(model, native_runner(show))


def verify_journal(path, items, identity):
    expected = {i["id"]: i["prompt_sha256"] for i in items}
    records = journal(path)
    for row in records:
        if expected.get(row["id"]) != row["prompt_sha256"] or row["model_digest"] != identity["digest"]:
            raise RuntimeError(f"Journal identity mismatch: {path}/{row['id']}")
    return records


def run_model(model, manifest, docs, pilot, identity, show):
    phase = "pilot" if pilot else "main"
    items = {task: [i for i in manifest[task]["items"] if not pilot or i["id"] in manifest["pilot"][task]] for task in TASKS}
    records = {task: verify_journal(journal_path(model, task, pilot), items[task], identity) for task in TASKS}
    if all(len(records[t]) == len(items[t]) for t in TASKS):
        return records
    started = time.monotonic()
    own_model = False
    try:
        state(status="warming", model=model["key"], phase=phase)
        # Set ownership only after the backend was observed empty.
        wait_idle()
        own_model = True
        fitter = warm(model, show)
        for task in TASKS:
            seen = {r["id"] for r in records[task]}
            path = journal_path(model, task, pilot)
            observation = wait_idle(model)
            append(OUT / "events.jsonl", {"event": "task_start", "phase": phase, "model": model["key"], "task": task,
                   "at": now(), "completed": len(seen), "observation": observation})
            for item in items[task]:
                if item["id"] in seen:
                    continue
                cycle_started = time.monotonic()
                disk_check()
                procs = processes()
                resident = api("/api/ps")["models"]
                own_resident = any(r["name"].lower() == model["tag"].lower() for r in resident)
                foreign_resident = any(r["name"].lower() != model["tag"].lower() for r in resident)
                # The alternate backend is explicitly checked at each task
                # start. Poll it between items when a second server exists.
                if active_pulls(procs) or foreign_resident or (multiple_servers(procs) and other_resident()):
                    wait_idle(model)
                    own_resident = any(r["name"].lower() == model["tag"].lower() for r in api("/api/ps")["models"])
                if not own_resident:
                    fitter = warm(model, show)
                if len(seen) % 25 == 0 and api("/api/version")["version"] != identity["ollama_version"]:
                    raise RuntimeError("Ollama version changed during generation")
                state(status="running", phase=phase, model=model["key"], task=task,
                      completed=len(seen), expected=len(items[task]), current_id=item["id"])
                fit_start = time.monotonic()
                prompt, fit = fitter.fit_item(task, item, docs[task][item.get("paper", item["id"])])
                fit_elapsed = time.monotonic() - fit_start
                result = generate(model, prompt)
                row = {"id": item["id"], "prompt_sha256": item["prompt_sha256"], "model_digest": identity["digest"],
                       "at": now(), "fit_wall_seconds": fit_elapsed, **fit, **result,
                       **score(task, item, result["response"], result["done_reason"], result["error"])}
                row["cycle_wall_seconds"] = time.monotonic() - cycle_started
                append(path, row)
                records[task].append(row)
                seen.add(item["id"])
                total = sum(len(r) for r in records.values())
                errors = sum(bool(r["error"]) for rows in records.values() for r in rows)
                if (pilot and errors) or (not pilot and errors / total > .20):
                    raise RuntimeError(f"{phase}: {model['key']} has {errors}/{total} server errors")
                if pilot or len(seen) % 25 == 0 or len(seen) == len(items[task]):
                    log(f"{phase} {model['key']} {task} {len(seen)}/{len(items[task])}, {row['seconds']} s, valid JSON object={row['nonempty_json_object']}")
        return records
    finally:
        if own_model:
            # Only unload the model this campaign loaded (never another tag).
            try:
                api("/api/generate", {"model": model["tag"], "keep_alive": 0, "stream": False}, 120)
            except Exception as exc:
                log(f"Own model release failed: {exc!r}")
        append(OUT / "events.jsonl", {"event": "model_end", "phase": phase, "model": model["key"],
               "at": now(), "wall_seconds": time.monotonic() - started})


def check_pilot(model, records, manifest):
    result = {}
    for task, rows in records.items():
        valid = sum(r["nonempty_json_object"] and not r["error"] and r["done_reason"] != "length" for r in rows)
        thinking = sum(bool(r["thinking"].strip()) for r in rows)
        leaked = sum(bool(re.search(r"<think>|</think>|<\|channel\|>analysis", r["response"], re.I)) for r in rows)
        result[task] = {"n": len(rows), "valid_nonempty": valid, "errors": sum(bool(r["error"]) for r in rows),
                        "thinking_nonempty": thinking, "visible_reasoning_markers": leaked,
                        "mean_seconds": statistics.mean(r["seconds"] for r in rows if r["seconds"] is not None),
                        "estimated_main_wall_seconds": statistics.mean(r["cycle_wall_seconds"] for r in rows) * manifest[task]["item_count"]}
        if len(rows) != 5 or valid < 3 or result[task]["errors"]:
            raise RuntimeError(f"Pilot failed for {model['key']}/{task}: {result[task]}")
        if model.get("think") in ("high", "medium") and (not thinking or leaked):
            raise RuntimeError(f"Pilot reasoning/JSON incompatibility: {model['key']}/{task}: {result[task]}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("pilot", "main"))
    parser.add_argument("--analyze", action="store_true", help="Verify and analyze automatically after main completes")
    args = parser.parse_args()
    if args.analyze and args.phase != "main":
        parser.error("--analyze requires --phase main")
    manifest = read_json(OUT / "inputs.json")
    docs = load_documents(manifest)
    pilot = args.phase == "pilot"
    if not pilot and not (OUT / "pilot/summary.json").exists():
        raise RuntimeError("Complete and pass the pilot before the main campaign")
    if not pilot:
        pilot_summary = read_json(OUT / "pilot/summary.json")
        if set(pilot_summary["models"]) != {m["key"] for m in manifest["models"]}:
            raise RuntimeError("Pilot did not cover all frozen models")
    phase_started = time.monotonic()
    append(OUT / "events.jsonl", {"event": "phase_start", "phase": args.phase, "at": now()})
    ensure_models(manifest["models"])
    snapshots = {m["key"]: snapshot(m) for m in manifest["models"]}
    summary = {}
    for model in manifest["models"]:
        identity, show = snapshot(model)
        if identity != snapshots[model["key"]][0]:
            raise RuntimeError("Model identity or server environment changed")
        records = run_model(model, manifest, docs, pilot, identity, show)
        if pilot:
            summary[model["key"]] = check_pilot(model, records, manifest)
            atomic(OUT / "pilot/progress.json", summary)
    if pilot:
        seconds = sum(t["estimated_main_wall_seconds"] for m in summary.values() for t in m.values())
        frozen_json(OUT / "pilot/summary.json", {"models": summary, "estimated_main_hours": seconds / 3600})
        log(f"Pilot passed; estimated main wall time {seconds/3600:.1f} h (sample mean extrapolation)")
    append(OUT / "events.jsonl", {"event": "phase_end", "phase": args.phase, "at": now(),
           "wall_seconds": time.monotonic() - phase_started})
    state(status="pilot_passed" if pilot else "main_complete", phase=args.phase)
    if args.analyze:
        from analyze import main as analyze_main
        state(status="analyzing", phase=args.phase)
        analyze_main()
        state(status="complete_verified", phase=args.phase)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        state(status="stopped", error=repr(exc))
        log(f"STOPPED: {exc!r}")
        raise
