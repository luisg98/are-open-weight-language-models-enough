"""Build the self-generated replay set of the robustness study (protocol_robustness.json, "replay").

General prompts are answered by the unmodified base build (lfm3-qasper-own-base:f16) through Ollama, so
mixing them into training teaches no new capability. Two sources, 1,147 kept examples each:

- GSM8K train (rq1-suite cache), the question alone as the user turn, kept only if the answer's last
  number equals the reference (the AI2 numerical verifier the dissertation uses,
  rq1_local_matrix/gsm8k_ai2_audit.py);
- HuggingFaceH4/no_robots train (pinned revision), single-turn user/assistant conversations, the user
  turn as the prompt, kept only if the generation stopped before the cap and is not empty.

Run with the CUDA venv (tokenizer, pyarrow) while Ollama serves the base build:
    .venv_cuda/Scripts/python.exe experiments/finetuning_qasper/13_prepare_replay.py
Every generation is appended to ~/.cache/qasper-ft/work/replay_generations.jsonl, so the step resumes;
the kept examples go to work/replay.jsonl and the counts and hashes to
results/finetuning_qasper/qasper_replay_manifest.json.
"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path

import yaml

from common import HF_BASE, RAW, REPORTS, RQ1_CACHE, WORK, chat_prompt, n_tokens, post, read_jsonl, sha256, write_jsonl

ROBUST = json.loads((Path(__file__).with_name("protocol_robustness.json")).read_text(encoding="utf-8"))
MODEL = "lfm3-qasper-own-base:f16"
QUOTA = 1147
NO_ROBOTS_REPO, NO_ROBOTS_REV = "HuggingFaceH4/no_robots", "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b"
NO_ROBOTS = RAW / "no_robots" / "train-00000-of-00001.parquet"
GENERATIONS = WORK / "replay_generations.jsonl"
REPLAY = WORK / "replay.jsonl"
MANIFEST = REPORTS / "qasper_replay_manifest.json"
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024}

spec = importlib.util.spec_from_file_location(
    "gsm8k_ai2_audit", Path(__file__).resolve().parents[1] / "rq1_local_matrix/gsm8k_ai2_audit.py")
ai2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ai2)


def gsm8k_candidates() -> list[dict]:
    cfg = yaml.safe_load((RQ1_CACHE / "upstream/lm_eval/lm_eval/tasks/gsm8k/gsm8k-cot.yaml").read_text(encoding="utf-8"))
    exemplars = {s["question"].strip() for s in cfg["fewshot_config"]["samples"]}
    # split on "\n" only: str.splitlines would also break on separators such as U+2028 inside questions
    text = (RQ1_CACHE / "datasets/gsm8k/train.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(x) for x in text.split("\n") if x.strip()]
    assert len(rows) == 7473
    out = [{"source": "gsm8k_train", "id": r["item_id"], "user": r["question"].strip(),
            "gold": r["answer"].split("####")[-1].strip()} for r in rows if r["question"].strip() not in exemplars]
    # The eight exemplars (Wei et al.'s hand-written problems) are not GSM8K train items, so none is removed.
    assert len(out) == len(rows), len(rows) - len(out)
    random.Random(42).shuffle(out)
    return out


def no_robots_candidates() -> list[dict]:
    if not NO_ROBOTS.exists():
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(NO_ROBOTS_REPO, "data/train-00000-of-00001.parquet", repo_type="dataset",
                               revision=NO_ROBOTS_REV)
        NO_ROBOTS.parent.mkdir(parents=True, exist_ok=True)
        NO_ROBOTS.write_bytes(Path(path).read_bytes())
    import pyarrow.parquet as pq
    table = pq.read_table(NO_ROBOTS).to_pylist()
    out = []
    for r in table:
        msgs = r["messages"]
        if len(msgs) == 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant" and msgs[0]["content"].strip():
            out.append({"source": "no_robots", "id": r["prompt_id"], "user": msgs[0]["content"].strip(),
                        "category": r["category"]})
    out.sort(key=lambda x: x["id"])
    random.Random(42).shuffle(out)
    return out


def keep(c: dict, response: str, done_reason: str | None) -> tuple[bool, str]:
    if not response.strip():
        return False, "empty"
    if done_reason != "stop":
        return False, f"done_reason={done_reason}"
    if c["source"] == "gsm8k_train":
        if ai2.ai2_gsm8k(response, c["gold"])[0] != 1.0:
            return False, "wrong_answer"
    return True, "kept"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if "--manifest-only" in sys.argv:  # after a completed generation pass
        write_manifest(read_jsonl(REPLAY))
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(HF_BASE))
    probe = tok.apply_chat_template([{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
                                    tokenize=False, enable_thinking=False)
    assert probe.startswith(chat_prompt(tok, "Q") + "A<|im_end|>"), probe

    done = {(g["source"], g["id"]): g for g in read_jsonl(GENERATIONS)} if GENERATIONS.exists() else {}
    warm = post("/api/chat", {"model": MODEL, "stream": False, "think": False, "options": OPTIONS,
                              "messages": [{"role": "user", "content": "Reply with only: OK"}]})
    if "error" in warm:
        raise SystemExit(f"{MODEL}: {warm['error']}")
    kept: list[dict] = []
    for name, cands in (("gsm8k_train", gsm8k_candidates()), ("no_robots", no_robots_candidates())):
        n_kept, tried = 0, 0
        for c in cands:
            if n_kept >= QUOTA:
                break
            g = done.get((c["source"], c["id"]))
            if g is None:
                t0 = time.monotonic()
                r = post("/api/chat", {"model": MODEL, "stream": False, "think": False, "options": OPTIONS,
                                       "messages": [{"role": "user", "content": c["user"]}]})
                if "error" in r:
                    raise SystemExit(f"{c['source']} {c['id']}: {r['error']}")
                response = r["message"].get("content", "")
                ok, why = keep(c, response, r.get("done_reason"))
                g = {**c, "response": response, "done_reason": r.get("done_reason"), "eval_count": r.get("eval_count"),
                     "latency_s": time.monotonic() - t0, "kept": ok, "reason": why}
                with GENERATIONS.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(g, ensure_ascii=False) + "\n")
            else:  # the decision is recomputed from the stored response, never trusted from the record
                g["kept"], g["reason"] = keep(c, g["response"], g["done_reason"])
            tried += 1
            if g["kept"]:
                n_kept += 1
                prompt = chat_prompt(tok, g["user"])
                kept.append({"source": g["source"], "id": g["id"], "mode": "replay", "prompt": prompt,
                             "target": g["response"] + "<|im_end|>", "prompt_tokens": n_tokens(tok, prompt),
                             "target_tokens": n_tokens(tok, g["response"] + "<|im_end|>")})
            if tried % 100 == 0:
                print(f"{name}: {tried} tried, {n_kept} kept", flush=True)
        if n_kept < QUOTA:
            raise SystemExit(f"{name}: only {n_kept} kept out of {tried}")
        print(f"{name}: {n_kept} kept out of {tried}", flush=True)
    post("/api/generate", {"model": MODEL, "keep_alive": 0, "stream": False})

    write_jsonl(REPLAY, kept)
    write_manifest(kept)


def write_manifest(kept: list[dict]) -> None:
    """Summarize the stored generations and the replay set; no model call."""
    gens = read_jsonl(GENERATIONS)
    for g in gens:
        g["kept"], g["reason"] = keep(g, g["response"], g["done_reason"])
    manifest = {
        "study_id": ROBUST["study_id"], "model": MODEL, "options": OPTIONS,
        "no_robots": {"repo": NO_ROBOTS_REPO, "revision": NO_ROBOTS_REV, "sha256": sha256(NO_ROBOTS)},
        "per_source": {
            s: {"tried": sum(g["source"] == s for g in gens), "kept": sum(r["source"] == s for r in kept),
                "rejected": {why: sum(g["source"] == s and g["reason"] == why for g in gens)
                             for why in sorted({g["reason"] for g in gens if g["source"] == s and not g["kept"]})},
                "target_tokens": {"mean": statistics.mean(r["target_tokens"] for r in kept if r["source"] == s),
                                  "median": statistics.median(r["target_tokens"] for r in kept if r["source"] == s),
                                  "max": max(r["target_tokens"] for r in kept if r["source"] == s)}}
            for s in ("gsm8k_train", "no_robots")},
        "no_robots_categories": {c: sum(r.get("category") == c for r in (g for g in gens if g["kept"]))
                                 for c in sorted({g.get("category") for g in gens if g["source"] == "no_robots"})},
        "examples": len(kept),
        "sha256": {"replay.jsonl": sha256(REPLAY), "replay_generations.jsonl": sha256(GENERATIONS)},
    }
    MANIFEST.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
