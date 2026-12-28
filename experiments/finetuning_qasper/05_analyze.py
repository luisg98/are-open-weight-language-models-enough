"""Summarize the Qasper LFM3-1.7B retrieval / fine-tuning study (protocol.json).

    python experiments/finetuning_qasper/05_analyze.py
Reads results/finetuning_qasper/qasper_lfm3_rag_ft_predictions.jsonl plus the training and export
records, and writes ..._summary.json and ..._summary.md next to it.
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys

from common import PROTOCOL, REPORTS, STUDY, WORK, read_jsonl

ARMS = ["lib_base_full", "lib_base_rag", "own_base_full", "own_base_rag", "ft_full", "ft_rag"]
CONTRASTS = [("own_base_rag", "own_base_full"), ("ft_full", "own_base_full"),
             ("ft_rag", "own_base_full"), ("ft_rag", "ft_full")]

# GSM8K final-answer ("robust") extraction
NUM = r'[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
CUE = re.compile(r'(?is)(?:final\s+answer|answer)\s*(?:is|:|=)?[^\n]{0,100}?[*`$ ]*(' + NUM + r')')
BOX = re.compile(r'\\boxed\s*\{\s*(' + NUM + r')\s*\}')
NUMBER = re.compile(NUM)


def norm(s):
    return re.sub(r'[^0-9.-]', '', s).strip('.')


def parse(raw):
    cues, boxes = list(CUE.finditer(raw)), list(BOX.finditer(raw))
    if cues:
        return cues[-1].group(1)
    if boxes:
        return boxes[-1].group(1)
    nums = list(NUMBER.finditer(raw[-240:]))
    return nums[-1].group(0) if nums else None


def perm_test(d, n=10000, seed=42):
    rng = random.Random(seed)
    obs = abs(statistics.mean(d))
    hits = sum(abs(statistics.mean([x if rng.random() < 0.5 else -x for x in d])) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def boot_ci(d, n=10000, seed=42):
    rng = random.Random(seed)
    k = len(d)
    means = sorted(statistics.mean(d[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = read_jsonl(REPORTS / f"{STUDY}.jsonl")
    q = {a: {r["item_id"]: r for r in rows if r["arm"] == a and r["benchmark"] == "longbench_qasper"} for a in ARMS}
    out = {"study_id": STUDY, "arms": {}, "contrasts": [], "retention": {}}
    for a in ARMS:
        rs = list(q[a].values())
        if not rs:
            continue
        dec = [r["eval_count"] / r["eval_s"] for r in rs if r["eval_s"] and r["eval_count"]]
        out["arms"][a] = {
            "n": len(rs), "f1": 100 * statistics.mean(r["score"] for r in rs),
            "mean_output_tokens": statistics.mean(r["eval_count"] for r in rs),
            "median_output_tokens": statistics.median(r["eval_count"] for r in rs),
            "cap_hits": sum(r["done_reason"] == "length" for r in rs),
            "mean_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in rs),
            "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in rs),
            "median_latency_s": statistics.median(r["latency_s"] for r in rs),
            "median_prompt_eval_s": statistics.median(r["prompt_eval_s"] for r in rs),
            "median_decode_tok_s": statistics.median(dec) if dec else None,
            "unanswerable_outputs": sum(r["response"].strip().lower().startswith("unanswerable") for r in rs),
        }
    tests = []
    for a, b in CONTRASTS:
        if not (q.get(a) and q.get(b)):
            continue
        ids = sorted(set(q[a]) & set(q[b]))
        d = [100 * (q[a][i]["score"] - q[b][i]["score"]) for i in ids]
        lo, hi = boot_ci(d)
        tests.append({"contrast": f"{a} - {b}", "n": len(ids), "diff": statistics.mean(d),
                      "ci95": [lo, hi], "p_perm": perm_test(d)})
    for t, p in zip(tests, holm([t["p_perm"] for t in tests])):
        t["p_holm"] = p
    out["contrasts"] = tests

    for key in ("own_base_retention", "ft_retention"):
        rs = [r for r in rows if r["arm"] == key]
        if not rs:
            continue
        gsm = [r for r in rs if r["benchmark"] == "gsm8k"]
        ife = [r for r in rs if r["benchmark"] == "ifeval"]
        gold = {}
        if gsm:
            sys.path.insert(0, str(ROOT / "experiments/rq1_local_matrix"))
            from rq1.tasks import load_items
            gold = {x["item_id"]: x["answer"].split("####")[-1].strip() for x in load_items("gsm8k")}
        robust = [(p := parse(r["response"])) is not None and norm(p) == norm(gold[r["item_id"]]) for r in gsm]
        out["retention"][key] = {
            "gsm8k_n": len(gsm), "gsm8k_strict": 100 * statistics.mean(r["score"] for r in gsm) if gsm else None,
            "gsm8k_robust": 100 * statistics.mean(robust) if gsm else None,
            "ifeval_n": len(ife), "ifeval_prompt_strict": 100 * statistics.mean(r["score"] for r in ife) if ife else None,
            "ifeval_prompt_loose": 100 * statistics.mean(r["prompt_loose"] for r in ife) if ife else None,
        }

    for name in ("train_record.json",):
        p = WORK / "lora" / name
        if p.exists():
            rec = json.loads(p.read_text(encoding="utf-8"))
            out["training"] = {k: rec[k] for k in ("train_time_s", "tokens_per_s", "peak_allocated_vram_gib",
                                                   "idle_gpu_power_w", "mean_gpu_power_w", "gross_gpu_energy_j",
                                                   "net_gpu_energy_j", "trainable_params", "total_params",
                                                   "train_examples", "val_examples", "history", "selected")}
    for w in ("own_base", "ft"):
        p = WORK / "gguf" / f"export_{w}.json"
        if p.exists():
            out.setdefault("exports", {})[w] = json.loads(p.read_text(encoding="utf-8"))
    pm = WORK / "prepare_manifest.json"
    if pm.exists():
        out["data"] = json.loads(pm.read_text(encoding="utf-8"))
    out["protocol"] = PROTOCOL["study_id"]
    (REPORTS / f"{STUDY}_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    lines = [f"# {STUDY}: LFM3-1.7B on LongBench Qasper (RTX 5060 Ti)", "",
             "| Arm | F1 | Mean out tok | Cap hits | Median prompt tok | Median latency (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for a, v in out["arms"].items():
        lines.append(f"| {a} | {v['f1']:.2f} | {v['mean_output_tokens']:.0f} | {v['cap_hits']} | "
                     f"{v['median_prompt_tokens']:.0f} | {v['median_latency_s']:.2f} |")
    lines += ["", "| Contrast | Diff (F1 pts) | 95% CI | p (perm) | p (Holm) |", "|---|---:|---|---:|---:|"]
    for t in tests:
        lines.append(f"| {t['contrast']} | {t['diff']:+.2f} | [{t['ci95'][0]:+.2f}, {t['ci95'][1]:+.2f}] | "
                     f"{t['p_perm']:.4f} | {t['p_holm']:.4f} |")
    if out["retention"]:
        lines += ["", "| Retention | GSM8K strict | GSM8K robust | IFEval strict | IFEval loose |", "|---|---:|---:|---:|---:|"]
        for k, v in out["retention"].items():
            f = lambda x: f"{x:.2f}" if x is not None else "--"
            lines.append(f"| {k} | {f(v['gsm8k_strict'])} | {f(v['gsm8k_robust'])} | "
                         f"{f(v['ifeval_prompt_strict'])} | {f(v['ifeval_prompt_loose'])} |")
    (REPORTS / f"{STUDY}_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
