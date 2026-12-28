"""Evaluate the Ministral 3 3B builds on the battery of protocol_robustness.json (protocol.json, "evaluation").

System Python with the RQ1 scorers, as experiments/finetuning_qasper/14_run_robustness.py, whose prompts,
options and scoring are reused: the GSM8K, IFEval, MultiNews, European IFEval PT and EU-MMLU jobs come from
09_run_controls.py and 12_run_followups.py unchanged, and the two Qasper tasks use the Ministral renderings
of 01_prepare_data.py. Every request is raw, with the prompt rendered as in training (mcommon.generate), because
Ollama adds Ministral's default system message to templated requests; generation options are those of the LFM3
battery. The model must be fully on the GPU. Requests go to the server named by QASPER_OLLAMA, QASPER_PARALLEL at a
time (a private server with four parallel requests, so latencies are concurrent); scores and
records are written by the main thread only. The MultiNews crop depends only on the tokenizer and the prompt, which
the three builds share, so it is computed once and kept in ~/.cache/qasper-ft/work_ministral/multinews_fit.jsonl.

    python experiments/finetuning_qasper_ministral/05_run_battery.py                 # every installed build
    python experiments/finetuning_qasper_ministral/05_run_battery.py own_base        # one build
    python experiments/finetuning_qasper_ministral/05_run_battery.py ft:qasper200    # one build and task

Appends one JSON line per item to results/finetuning_qasper_ministral/qasper_ministral3_battery_20261213.jsonl
and skips what is already recorded.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from urllib.request import Request, urlopen

from mcommon import (BUDGET, NUM_CTX, NUM_PREDICT, OLLAMA, PARALLEL, PARENT, REPORTS, TAGS, WORK, generate,
                     read_jsonl)

OUT = REPORTS / "qasper_ministral3_battery_20261213.jsonl"
RUNS = OUT.with_name("qasper_ministral3_battery_20261213_runs.jsonl")
FITS = WORK / "multinews_fit.jsonl"
TASKS = ["qasper200", "gsm8k300", "ifeval541", "qasper_test", "multinews200", "euroifeval541", "eummlu527"]


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, PARENT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


controls = load("controls", "09_run_controls.py")
followups = load("followups", "12_run_followups.py")
completed_rows = load("parallel_runtime", "parallel_runtime.py").completed_rows
load_items, prompt, score = followups.load_items, followups.prompt, followups.score
GEN = {"temperature": 0, "seed": 42, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT}


def prompt_tokens(model: str, text: str) -> int | None:
    r, _ = generate(model, text, {**GEN, "num_predict": 1})
    return r.get("prompt_eval_count")


def fit(model: str, template_fn, context: str) -> tuple[str, bool]:
    """12_run_followups.fit with raw requests: head-and-tail crop until Ollama counts at most BUDGET tokens."""
    if (n := prompt_tokens(model, template_fn(context))) is not None and n <= BUDGET:
        return template_fn(context), False
    low, high, best = 0, len(context), template_fn("")
    while low <= high:
        keep = (low + high) // 2
        left, right = (keep + 1) // 2, keep // 2
        candidate = template_fn(context[:left] + (context[-right:] if right else ""))
        n = prompt_tokens(model, candidate)
        if n is not None and n <= BUDGET:
            best, low = candidate, keep + 1
        else:
            high = keep - 1
    return best, True


def jobs(task: str) -> list[dict]:
    if task == "qasper200":
        items = {x["item_id"]: x for x in load_items("longbench_qasper")}
        return [{"benchmark": "longbench_qasper", "item": items[p["item_id"]], "kind": "generate",
                 "text": p["full_user"]} for p in read_jsonl(WORK / "eval_prompts.jsonl")]
    if task == "qasper_test":
        return [{"benchmark": "qasper_test", "item": {"item_id": p["item_id"], "answers": p["answers"]},
                 "paper_id": p["paper_id"], "kind": "generate", "text": p["full_user"]}
                for p in read_jsonl(WORK / "test_prompts.jsonl")]
    if task in ("gsm8k300", "ifeval541"):
        bench = task[:-3]
        items = controls.gsm8k_items() if bench == "gsm8k" else load_items("ifeval")
        out = []
        for item in items:
            fn, ctx, stop = prompt(bench, item)
            out.append({"benchmark": bench, "item": item, "kind": "generate", "text": fn(ctx), "stop": stop})
        return out
    return followups.jobs({"multinews200": "multinews_own_base", "euroifeval541": "euroifeval_own_base",
                           "eummlu527": "eummlu_own_base"}[task])


def unload() -> None:
    """Unload every model on the evaluation server and on the desktop's server, so the GPU holds only the build."""
    for server in sorted({"http://127.0.0.1:11434", OLLAMA}):
        for m in json.loads(urlopen(server + "/api/ps", timeout=30).read()).get("models", []):
            req = Request(server + "/api/generate", headers={"Content-Type": "application/json"},
                          data=json.dumps({"model": m["name"], "keep_alive": 0, "stream": False}).encode("utf-8"))
            urlopen(req, timeout=120).read()


def require_gpu(model: str) -> None:
    for m in json.loads(urlopen(OLLAMA + "/api/ps", timeout=30).read()).get("models", []):
        if m["name"] == model:
            if m.get("size_vram") != m.get("size"):
                raise SystemExit(f"{model} is not fully on the GPU: {m.get('size_vram')} of {m.get('size')} bytes")
            return
    raise SystemExit(f"{model} is not loaded")


def fitted(model: str, j: dict, fits: dict) -> tuple[str, bool, list | None, dict | None]:
    """The cropped MultiNews prompt: reused when the uncropped prompt is the one already fitted, else fitted now."""
    template_fn, context, stop = prompt(j["benchmark"], j["item"])
    digest = hashlib.sha256(template_fn(context).encode("utf-8")).hexdigest()
    hit = fits.get(j["item"]["item_id"])
    if hit and hit["full_sha256"] == digest:
        return hit["text"], hit["cropped"], stop, None
    text, cropped = fit(model, template_fn, context)
    return text, cropped, stop, {"item_id": j["item"]["item_id"], "full_sha256": digest, "text": text,
                                 "cropped": cropped, "fitted_with": model}


def run(key: str, task: str, tags: dict, version: str) -> None:
    model = TAGS[key]
    arm = f"{key}:{task}"
    recorded = read_jsonl(OUT) if OUT.exists() else []
    done = {(r["arm"], r["item_id"]) for r in recorded}
    if len(done) != len(recorded):
        raise RuntimeError("Duplicate response identities in the evaluation file")
    todo = [j for j in jobs(task) if (arm, j["item"]["item_id"]) not in done]
    if not todo:
        return
    fits = {r["item_id"]: r for r in read_jsonl(FITS)} if FITS.exists() else {}
    unload()
    warm, _ = generate(model, "Reply with only: OK", GEN)
    if "error" in warm:
        raise SystemExit(f"{model}: {warm['error']}")
    require_gpu(model)
    with RUNS.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"arm": arm, "model": model, "digest": tags[model], "ollama": version, "server": OLLAMA,
                            "parallel_requests": PARALLEL,
                            "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
    print(f"[{datetime.now():%H:%M:%S}] {arm}: {model}, {len(todo)} items, {PARALLEL} at a time", flush=True)

    def answer(j: dict):
        cropped, new_fit = None, None
        if j["kind"] == "chat":  # an empty system message renders no system block, as in Ollama's templates
            r, dt = generate(model, j["user"], j["options"], j["system"] or None)
        elif j["kind"] == "fit":
            text, cropped, stop, new_fit = fitted(model, j, fits)
            r, dt = generate(model, text, GEN, stop=stop)
        else:
            r, dt = generate(model, j["text"], GEN, stop=j.get("stop"))
        return j, r, dt, cropped, new_fit

    with OUT.open("a", encoding="utf-8", newline="\n") as handle:
        for n, (j, r, dt, cropped, new_fit) in enumerate(completed_rows(answer, todo, PARALLEL), 1):
            if new_fit is not None:
                fits[new_fit["item_id"]] = new_fit
                with FITS.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(new_fit, ensure_ascii=False) + "\n")
            if j["kind"] == "fit" and (r.get("prompt_eval_count") or 0) > BUDGET:
                raise SystemExit(f"{arm} {j['item']['item_id']}: {r['prompt_eval_count']} prompt tokens > {BUDGET}")
            raw = r.get("response", "") if "error" not in r else ""
            sc, loose = None, None
            if j["benchmark"] in ("longbench_qasper", "longbench_multinews", "gsm8k", "ifeval"):
                s = score(j["benchmark"], j["item"], raw)
                sc, loose = s["score"], s.get("prompt_loose")
            elif j["benchmark"] == "qasper_test":
                sc = score("longbench_qasper", j["item"], raw)["score"]
            row = {"arm": arm, "model_key": key, "model": model, "task": task, "benchmark": j["benchmark"],
                   "item_id": j["item"]["item_id"], "paper_id": j.get("paper_id"), "score": sc, "prompt_loose": loose,
                   "cropped": cropped, "prompt_tokens": r.get("prompt_eval_count"), "eval_count": r.get("eval_count"),
                   "done_reason": "error" if "error" in r else r.get("done_reason"), "error": r.get("error"),
                   "latency_s": dt, "prompt_eval_s": (r.get("prompt_eval_duration") or 0) / 1e9,
                   "eval_s": (r.get("eval_duration") or 0) / 1e9, "parallel_requests": PARALLEL, "response": raw}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if n % 100 == 0:
                print(f"[{datetime.now():%H:%M:%S}]   {arm} {n}/{len(todo)}", flush=True)
    require_gpu(model)
    unload()


def main(wanted: list[str]) -> None:
    tags = {m["name"]: m["digest"] for m in json.loads(urlopen(OLLAMA + "/api/tags", timeout=30).read())["models"]}
    version = json.loads(urlopen(OLLAMA + "/api/version", timeout=30).read()).get("version")
    selected = [k for k in TAGS if not wanted or any(w == k or w.startswith(k + ":") or w in TASKS for w in wanted)]
    missing = [TAGS[k] for k in selected if TAGS[k] not in tags]
    if missing:
        raise SystemExit(f"Builds missing; evaluation left incomplete: {missing}")
    for key in selected:
        for task in TASKS:
            if wanted and not any(w in (key, f"{key}:{task}", task) for w in wanted):
                continue
            run(key, task, tags, version)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
