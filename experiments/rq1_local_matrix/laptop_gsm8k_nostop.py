"""Repeat the 300 GSM8K questions on the laptop for the three builds that the harness stop string cut.

    python experiments/rq1_local_matrix/laptop_gsm8k_nostop.py                                # summary of the stored answers
    python experiments/rq1_local_matrix/laptop_gsm8k_nostop.py --model llama31_8b --limit 3   # answer again (Ollama)

The GSM8K configuration of lm-evaluation-harness ends a generation at "Q:". The prompt is written as "Q: ... A: ...",
so a model that starts by copying a question was cut before any calculation: 75 answers of Llama 3.1 8B, 13 of Gemma 4
E4B and 7 of LFM3-1.7B. No other benchmark of the matrix passes stop strings. In the other builds the string never fired.

Only the stop strings are removed. Builds, prompts, order, context, output cap, temperature and seed are those of the
matrix of 25 November 2026, and each request is the one that rq1/runtime.py sent. The stored answers were given on the
laptop on 29 December 2026. runs.jsonl records the build, the memory that it took and the version of Ollama.

The summary needs no model. With --model, the new answers go to reruns/laptop_gsm8k_nostop/, never over the stored
ones, and are compared with them. The digest of the build and every rendered prompt must match the archive. A run
resumes where it stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsm8k_ai2_audit import ai2_gsm8k  # noqa: E402
from rq1.common import REPORTS, ROOT, api, append, digest, read, rows  # noqa: E402

STORED = REPORTS / "laptop_gsm8k_nostop_20261229"
RERUNS = ROOT / "reruns/laptop_gsm8k_nostop"
ARCHIVE = REPORTS / "rq1_10model_raw_predictions_20261125.tar.gz"
MODELS = ("gemma4_e4b", "lfm3_1_7b", "llama31_8b")
URL = "http://127.0.0.1:11434"
CONTEXT, CAP = 8192, 2048
PASS_THROUGH = '{{ range .Messages }}{{ if eq .Role "user" }}{{ .Content }}{{ end }}{{ end }}'


def archived(model: str) -> dict[str, dict]:
    """The answers of the laptop matrix, which ran with the stop strings."""
    with tarfile.open(ARCHIVE, "r:gz") as tar:
        for member in tar:
            if member.name.endswith(f"/{model}__gsm8k.jsonl"):
                return {r["item_id"]: r for r in (json.loads(line) for line in tar.extractfile(member) if line.strip())}
    raise SystemExit(f"{model}: not in {ARCHIVE.name}")


def was_cut(row: dict) -> bool:
    """The stop string fired: nothing visible, or text that ends exactly where "Q:" would follow."""
    text = row["raw_response"] or ""
    if row["terminal"].get("done_reason") != "stop":
        return False
    return not text.strip() or bool(re.search(r'(\s|"|\(|:|>)$', text)) or (text.endswith("**") and text.count("**") % 2 == 1)


def loaded() -> list[dict]:
    return api(URL + "/api/ps")["models"]


def load(tag: str) -> int:
    """Load the model with the context of the study. Returns the memory that it takes, in bytes."""
    if loaded():
        raise SystemExit("Another model is loaded in Ollama; stop it first")
    api(URL + "/api/generate", {"model": tag, "stream": False, "keep_alive": "30m", "shift": False, "truncate": False,
                                "options": {"num_ctx": CONTEXT}}, timeout=300)
    return next(m["size"] for m in loaded() if m["name"] == tag)


def render(tag: str, text: str) -> str | None:
    """The prompt after Ollama's template, without generating. None if this Ollama version does not offer it."""
    answer = api(URL + "/api/generate", {"model": tag, "prompt": text, "think": False, "_debug_render_only": True,
                                         "stream": False, "keep_alive": "30m", "shift": False, "truncate": False,
                                         "options": {"num_ctx": CONTEXT}}, timeout=60)
    return (answer.get("_debug_info") or {}).get("rendered_template")


def generate(model: str, tag: str, text: str, rendered: str | None) -> dict:
    """The request of rq1/runtime.py without "stop": Llama gets the rendered text, the others the plain prompt."""
    request = {"model": tag, "prompt": text, "stream": True, "think": False, "shift": False, "truncate": False,
               "keep_alive": "30m", "options": {"temperature": 0, "seed": 42, "num_ctx": CONTEXT, "num_predict": CAP}}
    if model == "llama31_8b" and rendered is not None:
        request.update(prompt=rendered, template=PASS_THROUGH)
    visible, hidden, first, terminal = [], [], None, None
    started = time.monotonic()
    http = urllib.request.Request(URL + "/api/generate", data=json.dumps(request).encode(),
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(http, timeout=600) as stream:
        for line in stream:
            frame = json.loads(line)
            if frame.get("error"):
                raise RuntimeError(frame["error"])
            if frame.get("response"):
                first = time.monotonic() - started if first is None else first
                visible.append(frame["response"])
            if frame.get("thinking"):
                hidden.append(frame["thinking"])
            if frame.get("done"):
                terminal = {k: v for k, v in frame.items() if k != "context"}
                break
    if terminal is None:
        raise RuntimeError("The answer ended without a final record")
    return {"raw_response": "".join(visible), "reasoning_if_exposed": "".join(hidden), "generation_status": "ok",
            "error": None, "latency_seconds": time.monotonic() - started, "ttft_seconds": first, "terminal": terminal,
            "telemetry": None}


def saved(path: Path) -> dict[str, dict]:
    """The answers in a file. A last line torn by an interruption is dropped, so that question runs again."""
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    whole = text[:text.rfind("\n") + 1]
    if whole != text:
        path.write_text(whole, encoding="utf-8")
    return {r["item_id"]: r for r in rows(path)}


def installed(study: dict) -> None:
    """Stop unless Ollama has the build of the study."""
    try:
        found = {m["name"]: m["digest"] for m in api(URL + "/api/tags")["models"]}
    except OSError:
        raise SystemExit("Ollama is not running")
    if study["tag"] not in found:
        raise SystemExit(f"{study['tag']} is not installed: ollama pull {study['tag']}")
    if found[study["tag"]] != study["digest"]:
        raise SystemExit(f"{study['tag']}: digest {found[study['tag']]} differs from the build of the study, {study['digest']}")


def run(model: str, prompts: dict[str, str], targets: dict[str, str], limit: int | None) -> None:
    study = next(r for r in rows(STORED / "runs.jsonl") if r["model"] == model)
    installed(study)
    if sys.platform == "darwin":
        if "AC Power" not in subprocess.check_output(["pmset", "-g", "batt"], text=True):
            raise SystemExit("Connect the Mac to the charger first")
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])  # no sleep while this script runs
    old, tag, out = archived(model), study["tag"], RERUNS / f"{model}.jsonl"
    done = saved(out)
    todo = [i for i in list(prompts)[:limit] if i not in done]
    if todo:
        size = load(tag)
        if abs(size / study["loaded_bytes"] - 1) > .02:  # the KV cache setting changes it, and so does the computer
            print(f"Note: {tag} takes {size / 1e9:.2f} GB here and took {study['loaded_bytes'] / 1e9:.2f} GB in the study")
        append(RERUNS / "runs.jsonl", {
            "tag": tag, "digest": study["digest"], "loaded_bytes": size, "model": model, "stop": None,
            "started_utc": datetime.now(timezone.utc).isoformat(), "ollama": api(URL + "/api/version")["version"],
            "num_ctx": CONTEXT, "num_predict": CAP, "questions": len(todo),
            "system": " ".join(os.uname()[i] for i in (0, 2, 4)) if hasattr(os, "uname") else sys.platform})
        try:
            for n, item_id in enumerate(todo, 1):
                rendered = render(tag, prompts[item_id])
                if rendered is not None and digest(rendered) != old[item_id]["rendered_prompt_sha256"]:
                    raise SystemExit(f"{item_id}: this version of Ollama renders a prompt that differs from the archived one")
                result = generate(model, tag, prompts[item_id], rendered)
                tokens = result["terminal"].get("prompt_eval_count")
                if tokens != old[item_id]["input_tokens"]:
                    raise SystemExit(f"{item_id}: {tokens} prompt tokens, {old[item_id]['input_tokens']} in the archive")
                value, number = ai2_gsm8k(result["raw_response"], targets[item_id])
                append(out, dict(result, item_id=item_id, ai2_score=value, ai2_answer=number, input_tokens=tokens,
                                 context_removed_chars=0, rendered_prompt_sha256=old[item_id]["rendered_prompt_sha256"],
                                 max_output_tokens=CAP, stop=None, timestamp=datetime.now(timezone.utc).isoformat()))
                if n % 10 == 0 or n == len(todo):
                    print(f"{tag}: {n}/{len(todo)}", flush=True)
        finally:
            api(URL + "/api/generate", {"model": tag, "keep_alive": 0, "stream": False}, timeout=60)
    new, stored = saved(out), saved(STORED / f"{model}.jsonl")
    right = lambda answers: 100 * statistics.mean(answers[i]["ai2_score"] for i in new)  # noqa: E731
    print(f"{len(new)} questions: new {right(new):.1f}%, stored {right(stored):.1f}%, same text in "
          f"{sum(new[i]['raw_response'] == stored[i]['raw_response'] for i in new)}")


def summary(targets: dict[str, str]) -> None:
    """The stored answers against those of the matrix, all scored again from their text."""
    report = {}
    for model in MODELS:
        old, new = archived(model), saved(STORED / f"{model}.jsonl")
        assert set(new) == set(old) == set(targets), f"{model}: {len(new)} of {len(targets)} answers"
        before = {i: ai2_gsm8k(old[i]["raw_response"] or "", targets[i])[0] for i in targets}
        after = {i: ai2_gsm8k(new[i]["raw_response"], targets[i])[0] for i in targets}
        assert after == {i: new[i]["ai2_score"] for i in targets}, f"{model}: a stored score differs"
        cut = [i for i in targets if was_cut(old[i])]
        kept = [i for i in targets if i not in cut]
        latency = lambda answers: statistics.mean(r["latency_seconds"] for r in answers.values())  # noqa: E731
        report[model] = r = {
            "archived_percent": 100 * statistics.mean(before.values()),
            "rerun_percent": 100 * statistics.mean(after.values()),
            "cut_in_archive": len(cut), "cut_now_right": int(sum(after[i] for i in cut)),
            "not_cut": len(kept), "not_cut_same_text": sum(new[i]["raw_response"] == old[i]["raw_response"] for i in kept),
            "not_cut_same_verdict": sum(after[i] == before[i] for i in kept),
            "at_output_cap": {"archived": sum(r["terminal"].get("done_reason") == "length" for r in old.values()),
                              "rerun": sum(r["terminal"].get("done_reason") == "length" for r in new.values())},
            "mean_latency_seconds": {"archived": latency(old), "rerun": latency(new)}}
        print(f"{model}: {r['archived_percent']:.1f}% -> {r['rerun_percent']:.1f}%. Of the {len(cut)} cut answers, "
              f"{r['cut_now_right']} are now right. Of the other {len(kept)}, {r['not_cut_same_verdict']} got the same verdict.")
    (STORED / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, help="answer again with this model, through Ollama")
    parser.add_argument("--limit", type=int, help="answer only the first questions")
    args = parser.parse_args()
    data = read(STORED / "inputs.json")
    prompts = {x["item_id"]: f"{data['examples']}Q: {x['question']}\nA:" for x in data["items"]}
    targets = {x["item_id"]: x["target"] for x in data["items"]}
    if digest(list(prompts.values())) != data["prompts_sha256"]:
        raise SystemExit("The prompts in inputs.json are not those of the study")
    if args.model:
        run(args.model, prompts, targets, args.limit)
    else:
        summary(targets)


if __name__ == "__main__":
    main()
