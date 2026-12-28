"""Build the self-generated replay set for Ministral 3 3B (protocol.json, "replay").

The candidates, their order and the keep rules are those of experiments/finetuning_qasper/13_prepare_replay.py,
imported unchanged; the generator is the Ministral base build, asked through raw requests with the training
rendering and no system message, and the kept examples are rendered in the same Ministral chat format.
Run with the CUDA venv while Ollama serves the base build:

    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper_ministral/04_prepare_replay.py

Every generation is appended to ~/.cache/qasper-ft/work_ministral/replay_generations.jsonl, so the step
resumes; the kept examples go to work_ministral/replay.jsonl and the counts and hashes to
results/finetuning_qasper_ministral/ministral_replay_manifest.json.
"""
from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

from mcommon import (EOS, PARALLEL, PARENT, REPORTS, STUDY, TAGS, WORK, chat_prompt, generate, n_tokens, post,
                     read_jsonl, sha256, tokenizer, write_jsonl)

spec = importlib.util.spec_from_file_location("lfm_replay", PARENT / "13_prepare_replay.py")
lfm_replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lfm_replay)

MODEL = TAGS["own_base"]
QUOTA, OPTIONS = lfm_replay.QUOTA, lfm_replay.OPTIONS
GENERATIONS = WORK / "replay_generations.jsonl"
REPLAY = WORK / "replay.jsonl"
MANIFEST = REPORTS / "ministral_replay_manifest.json"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    tok = tokenizer()
    done = {(g["source"], g["id"]): g for g in read_jsonl(GENERATIONS)} if GENERATIONS.exists() else {}
    warm, _ = generate(MODEL, "Reply with only: OK", OPTIONS)
    if "error" in warm:
        raise SystemExit(f"{MODEL}: {warm['error']}")
    def ask(c: dict) -> dict:
        r, dt = generate(MODEL, c["user"], OPTIONS)
        if "error" in r:
            raise SystemExit(f"{c['source']} {c['id']}: {r['error']}")
        return {**c, "response": r.get("response", ""), "done_reason": r.get("done_reason"),
                "eval_count": r.get("eval_count"), "prompt_tokens": r.get("prompt_eval_count"), "latency_s": dt,
                "parallel_requests": PARALLEL}

    kept: list[dict] = []
    tried_ids: dict[str, set] = {}
    for name, cands in (("gsm8k_train", lfm_replay.gsm8k_candidates()), ("no_robots", lfm_replay.no_robots_candidates())):
        n_kept, tried, pos = 0, 0, 0
        tried_ids[name] = set()
        while n_kept < QUOTA and pos < len(cands):
            # Generate the next few candidates concurrently, then decide in the
            # candidates' order, so the kept set is the one a sequential pass would keep.
            chunk = cands[pos:pos + 4 * max(1, PARALLEL)]
            pos += len(chunk)
            missing = [c for c in chunk if (c["source"], c["id"]) not in done]
            if missing:
                with ThreadPoolExecutor(max_workers=max(1, PARALLEL)) as pool:
                    new = list(pool.map(ask, missing))
                with GENERATIONS.open("a", encoding="utf-8", newline="\n") as f:
                    for g in new:
                        f.write(json.dumps(g, ensure_ascii=False) + "\n")
                        done[(g["source"], g["id"])] = g
            for c in chunk:
                if n_kept >= QUOTA:
                    break
                g = done[(c["source"], c["id"])]
                # the decision is recomputed from the stored response, never trusted from the record
                g["kept"], g["reason"] = lfm_replay.keep(c, g["response"], g["done_reason"])
                tried += 1
                tried_ids[name].add(c["id"])
                if g["kept"]:
                    n_kept += 1
                    prompt = chat_prompt(g["user"])
                    kept.append({"source": g["source"], "id": g["id"], "mode": "replay", "prompt": prompt,
                                 "target": g["response"] + EOS, "prompt_tokens": n_tokens(tok, prompt),
                                 "target_tokens": n_tokens(tok, g["response"] + EOS)})
                if tried % 100 == 0:
                    print(f"{name}: {tried} tried, {n_kept} kept", flush=True)
        if n_kept < QUOTA:
            raise SystemExit(f"{name}: only {n_kept} kept out of {tried}")
        print(f"{name}: {n_kept} kept out of {tried}", flush=True)
    post("/api/generate", {"model": MODEL, "keep_alive": 0, "stream": False})
    write_jsonl(REPLAY, kept)

    gens = [g for g in read_jsonl(GENERATIONS) if g["id"] in tried_ids[g["source"]]]
    for g in gens:
        g["kept"], g["reason"] = lfm_replay.keep(g, g["response"], g["done_reason"])
    manifest = {
        "study_id": STUDY, "model": MODEL, "options": OPTIONS, "parallel_requests": PARALLEL,
        "generated_beyond_quota": len(read_jsonl(GENERATIONS)) - len(gens),
        "per_source": {
            s: {"tried": len(tried_ids[s]), "kept": sum(r["source"] == s for r in kept),
                "rejected": {why: sum(g["source"] == s and g["reason"] == why for g in gens)
                             for why in sorted({g["reason"] for g in gens if g["source"] == s and not g["kept"]})},
                "target_tokens": {"mean": statistics.mean(r["target_tokens"] for r in kept if r["source"] == s),
                                  "median": statistics.median(r["target_tokens"] for r in kept if r["source"] == s),
                                  "max": max(r["target_tokens"] for r in kept if r["source"] == s)}}
            for s in ("gsm8k_train", "no_robots")},
        "examples": len(kept),
        "sha256": {"replay.jsonl": sha256(REPLAY), "replay_generations.jsonl": sha256(GENERATIONS)},
    }
    MANIFEST.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
