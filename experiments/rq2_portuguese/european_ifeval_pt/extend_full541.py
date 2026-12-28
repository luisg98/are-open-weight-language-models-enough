"""Evaluate open-weight SLMs on the complete 541-prompt European IFEval (PT) set.

Uses the vendored Telefónica European IFEval dataset and instruction checkers under
data/european_ifeval_pt/.

Usage:
    python experiments/rq2_portuguese/european_ifeval_pt/extend_full541.py
    python experiments/rq2_portuguese/european_ifeval_pt/extend_full541.py --only-extra --extra-model "amalia_dpo_hf_sys|AMALIA 9B DPO (+HF Sys)|hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M|<system prompt>"
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import statistics
import sys
import time
from urllib.request import Request, urlopen

import nltk

ROOT = Path(__file__).resolve().parents[3]
VENDOR = ROOT / "data/european_ifeval_pt"
sys.path.insert(0, str(VENDOR))
nltk.data.path.insert(0, str(ROOT / "data/external/nltk_data"))  # download_data.py

from evaluation import evaluation_main, language_detector  # noqa: E402

OLLAMA_URL = "http://127.0.0.1:11434"
REPORT_DIR = ROOT / "results/rq2_portuguese/european_ifeval_pt"
SEED_PRED = REPORT_DIR / "european_ifeval_pt_20261117_predictions.jsonl"
OUT_JSON = REPORT_DIR / "european_ifeval_pt_full541.json"
OUT_PRED = REPORT_DIR / "european_ifeval_pt_full541_predictions.jsonl"

DEFAULT_MODELS = [
    ("llama", "Llama 3.1 8B (Q4_K_M)", "llama3.1:8b-instruct-q4_K_M"),
    ("qwen", "Qwen 2.5 7B (Q4_K_M)", "qwen2.5:7b-instruct"),
    ("eurollm", "EuroLLM 9B (Q4_K_M)", "hf.co/mradermacher/EuroLLM-9B-Instruct-2512-GGUF:Q4_K_M"),
    ("amalia", "AMALIA 9B DPO (Q4_K_M)", "hf.co/duarteocarmo/AMALIA-9B-0626-DPO-GGUF:Q4_K_M"),
]


def setup_language_detector() -> str:
    try:
        import fasttext  # noqa: F401
        return "glotlid_fasttext"
    except ImportError:
        import py3langid

        def _py3langid_detect(value: str):
            if not value or not value.strip():
                raise language_detector.LanguageDetectionError("empty response")
            text = language_detector._build_language_detection_text(value)
            if not text:
                raise language_detector.LanguageDetectionError("empty response after preprocessing")
            lang, _conf = py3langid.classify(text)
            return language_detector.LanguagePrediction(
                repo_code=lang,
                glotlid_label=f"py3langid:{lang}",
                confidence=1.0,
            )

        language_detector.detect = _py3langid_detect
        return "py3langid_0.4.0_fallback"


def api_post(path: str, payload: dict, timeout: float = 240.0) -> dict:
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            req = Request(
                OLLAMA_URL + path,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Ollama {path} failed after 5 attempts: {last_exc}")


def safe_api_post(path: str, payload: dict, timeout: float = 240.0) -> dict:
    try:
        return api_post(path, payload, timeout=timeout)
    except Exception as exc:
        print(f"  [WARN] transient {path} error: {exc}", flush=True)
        return {"_error": str(exc)}


def api_get(path: str) -> dict:
    with urlopen(OLLAMA_URL + path, timeout=15.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def unload_all() -> None:
    for m in api_get("/api/ps").get("models", []):
        name = m.get("name") or m.get("model")
        if name:
            api_post("/api/generate", {"model": name, "keep_alive": 0, "stream": False})
    time.sleep(0.5)


def load_pt_inputs() -> list[evaluation_main.InputExample]:
    rows = []
    for line in (VENDOR / "data/pt.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        rows.append(evaluation_main.InputExample(
            key=ex["key"],
            instruction_id_list=ex["instruction_id_list"],
            prompt=ex["prompt"],
            kwargs=ex["kwargs"],
        ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-model", action="append", default=[],
                        help="Optional key|label|ollama_name[|system_prompt] to append/run.")
    parser.add_argument("--only-extra", action="store_true")
    args = parser.parse_args()

    if not OUT_PRED.exists() and SEED_PRED.exists():
        shutil.copy(SEED_PRED, OUT_PRED)
        print(f"[SEED] copied {SEED_PRED.name} -> {OUT_PRED.name} as cache seed", flush=True)

    detector_backend = setup_language_detector()
    inputs = load_pt_inputs()  # full 541, no stratification

    models = [] if args.only_extra else [(k, lbl, name, "") for k, lbl, name in DEFAULT_MODELS]
    for spec in args.extra_model:
        parts = spec.split("|", 3)
        k, lbl, name = parts[0], parts[1], parts[2]
        sys_p = parts[3] if len(parts) > 3 else ""
        models.append((k, lbl, name, sys_p))

    existing_preds: dict[tuple[str, int], dict] = {}
    if OUT_PRED.exists():
        for line in OUT_PRED.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing_preds[(r["model_key"], r["key"])] = r

    installed = {m["name"] for m in api_get("/api/tags").get("models", [])}

    existing_summaries: list[dict] = []
    if OUT_JSON.exists():
        try:
            existing_summaries = json.loads(OUT_JSON.read_text(encoding="utf-8")).get("models", [])
        except Exception:
            existing_summaries = []
    summary_by_key: dict[str, dict] = {s["model_key"]: s for s in existing_summaries}
    order_keys: list[str] = [s["model_key"] for s in existing_summaries]

    for mkey, mlabel, mname, sys_prompt in models:
        if mname not in installed:
            print(f"[SKIP] {mlabel} ({mname}) not installed yet", flush=True)
            continue
        unload_all()
        safe_api_post("/api/chat", {
            "model": mname,
            "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "Responde OK."}],
            "stream": False,
            "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 8, "num_gpu": -1},
        })

        prompt_to_resp: dict[str, str] = {}
        limit_hits = 0
        latencies = []
        n_cached = 0
        n_generated = 0
        t_start = time.monotonic()

        with OUT_PRED.open("a", encoding="utf-8") as pred_f:
            for idx, ex in enumerate(inputs):
                cached = existing_preds.get((mkey, ex.key))
                if cached is not None:
                    prompt_to_resp[ex.prompt] = cached["response"]
                    if cached.get("done_reason") == "length":
                        limit_hits += 1
                    latencies.append(cached.get("latency_s", 0.0))
                    n_cached += 1
                    continue

                t0 = time.monotonic()
                resp = safe_api_post("/api/chat", {
                    "model": mname,
                    "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": ex.prompt}],
                    "stream": False,
                    "options": {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 1024, "num_gpu": -1},
                })
                dt = time.monotonic() - t0
                content = "" if "_error" in resp else ((resp.get("message") or {}).get("content", "") or "")
                done_reason = "error" if "_error" in resp else resp.get("done_reason")
                if done_reason == "length":
                    limit_hits += 1
                latencies.append(dt)
                prompt_to_resp[ex.prompt] = content
                n_generated += 1

                rec = {
                    "model_key": mkey,
                    "model_label": mlabel,
                    "model_name": mname,
                    "key": ex.key,
                    "done_reason": done_reason,
                    "eval_count": int(resp.get("eval_count") or 0),
                    "latency_s": dt,
                    "response": content,
                }
                pred_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                pred_f.flush()
                existing_preds[(mkey, ex.key)] = rec
                if (idx + 1) % 50 == 0:
                    print(f"  {mlabel}: {idx+1}/{len(inputs)} (cached={n_cached}, generated={n_generated})", flush=True)

        strict_prompts = 0
        loose_prompts = 0
        strict_inst_pass = 0
        loose_inst_pass = 0
        total_inst = 0
        fam_stats = defaultdict(lambda: [0, 0])

        for ex in inputs:
            s_out = evaluation_main.test_instruction_following_strict(ex, prompt_to_resp)
            l_out = evaluation_main.test_instruction_following_loose(ex, prompt_to_resp)
            strict_prompts += int(s_out.follow_all_instructions)
            loose_prompts += int(l_out.follow_all_instructions)
            for inst_id, s_ok, l_ok in zip(ex.instruction_id_list, s_out.follow_instruction_list, l_out.follow_instruction_list):
                total_inst += 1
                strict_inst_pass += int(s_ok)
                loose_inst_pass += int(l_ok)
                fam = inst_id.split(":")[0]
                fam_stats[fam][0] += int(s_ok)
                fam_stats[fam][1] += 1

        rec_sum = {
            "model_key": mkey,
            "model_label": mlabel,
            "model_name": mname,
            "system_prompt_override": bool(sys_prompt),
            "prompt_count": len(inputs),
            "instruction_count": total_inst,
            "strict_prompt_pass": strict_prompts,
            "strict_prompt_rate": strict_prompts / len(inputs),
            "loose_prompt_pass": loose_prompts,
            "loose_prompt_rate": loose_prompts / len(inputs),
            "strict_instruction_pass": strict_inst_pass,
            "strict_instruction_rate": strict_inst_pass / total_inst,
            "loose_instruction_pass": loose_inst_pass,
            "loose_instruction_rate": loose_inst_pass / total_inst,
            "limit_hits": limit_hits,
            "median_latency_s": statistics.median(latencies) if latencies else None,
            "elapsed_s": time.monotonic() - t_start,
            "n_cached_from_135_run": n_cached,
            "n_newly_generated": n_generated,
            "by_family": {k: {"pass": v[0], "total": v[1], "rate": v[0] / v[1]} for k, v in sorted(fam_stats.items())},
        }
        if mkey not in summary_by_key:
            order_keys.append(mkey)
        summary_by_key[mkey] = rec_sum
        print(f"[DONE] {mlabel}: strict={strict_prompts}/{len(inputs)} ({strict_prompts/len(inputs)*100:.1f}%) | "
              f"inst={strict_inst_pass}/{total_inst} ({strict_inst_pass/total_inst*100:.1f}%) | "
              f"loose={loose_prompts}/{len(inputs)} | limit={limit_hits} | "
              f"cached={n_cached} generated={n_generated}", flush=True)

    unload_all()
    summaries = [summary_by_key[k] for k in order_keys if k in summary_by_key]
    payload = {
        "experiment_id": "european_ifeval_pt_full541_20261126",
        "parent_experiment": "european_ifeval_pt_20261117",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "Telefonica-Scientific-Research/european-ifeval/data/pt.jsonl",
        "sample_n_requested": 0,
        "note": "Complete 541-prompt European IFEval (PT) set. The answers to the 135 prompts of the first, stratified run are reused.",
        "language_detector_backend": detector_backend,
        "models": summaries,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
