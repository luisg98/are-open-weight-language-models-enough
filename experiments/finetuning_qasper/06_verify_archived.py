"""Recalculate the document-level Qasper audit from the archived predictions.

Run with Python and NumPy from any directory. The optional --prepare-inputs flag
regenerates the compact item metadata using the original pinned datasets in
~/.cache/rq1-suite and the Hugging Face checkpoint tokenizer (requires tokenizers).
The ordinary verification run is offline and reads only repository files.
"""
import argparse
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from common import EVAL_ITEMS, HF_BASE, REPORTS, ROOT, RQ1_CACHE, read_jsonl, sha256

original = import_module("05_analyze")
PREDICTIONS = REPORTS / "qasper_lfm3_rag_ft_predictions.jsonl"
INPUTS = REPORTS / "qasper_audit_inputs.json"
PAPER_CONTRASTS = REPORTS / "qasper_lfm3_paper_contrasts.json"
BENCH = "longbench_qasper"
TOKENIZER_SHA = "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"


def prepare_inputs(rows):
    import hashlib
    from tokenizers import Tokenizer

    tokenizer_file = HF_BASE / "tokenizer.json"
    manifest = json.loads((ROOT / "results/rq1_local_matrix/datasets.manifest.json").read_text())["datasets"]
    gsm_file = RQ1_CACHE / "datasets/gsm8k/test.jsonl"
    assert sha256(EVAL_ITEMS) == manifest[BENCH]["test"]["sha256"]
    assert sha256(gsm_file) == manifest["gsm8k"]["test"]["sha256"]
    assert sha256(tokenizer_file) == TOKENIZER_SHA
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    items = {}
    for item in read_jsonl(EVAL_ITEMS):
        items[item["item_id"]] = {
            "document": hashlib.sha256(item["context"].encode()).hexdigest(),
            "answers": item["answers"],
            "visible_tokens": {},
        }
    for r in rows:
        if r["benchmark"] == BENCH:
            tokens = tokenizer.encode(r["response"], add_special_tokens=False).ids
            items[r["item_id"]]["visible_tokens"][r["arm"]] = len(tokens)
    gsm_ids = {r["item_id"] for r in rows if r["benchmark"] == "gsm8k"}
    gold = {r["item_id"]: r["answer"].split("####")[-1].strip()
            for r in read_jsonl(gsm_file) if r["item_id"] in gsm_ids}
    data = {"tokenizer_sha256": TOKENIZER_SHA, "prediction_sha256": normalized_hash(PREDICTIONS),
            "items": items, "gsm8k_answers": gold}
    INPUTS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalized_hash(path):
    import hashlib

    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def answer_words(text):
    # LongBench's English QA normalization (THUDM/LongBench, metrics.py).
    import re
    import string
    return re.sub(r"\b(a|an|the)\b", " ", text.lower().translate(
        str.maketrans("", "", string.punctuation))).split()


def answer_f1(prediction, reference):
    from collections import Counter

    ref_words = answer_words(reference)
    shared = sum((Counter(prediction) & Counter(ref_words)).values())
    return 2 * shared / (len(prediction) + len(ref_words)) if shared else 0.


def cluster_interval(first, second, groups, draws, denominators):
    sums = np.array([sum(first[i] - second[i] for i in ids) * 100 for ids in groups])
    resampled = sums[draws].sum(axis=1) / denominators
    return [sums.sum() / len(first), *np.quantile(resampled, [0.025, 0.975])]


def cluster_sign_flip(first, second, groups, signs):
    """Two-sided paper-level permutation p: all questions of a paper keep one shared sign."""
    sums = np.array([sum(first[i] - second[i] for i in ids) for ids in groups])
    observed = abs(sums.sum())
    null = np.abs((signs * sums).sum(axis=1))
    return (1 + np.sum(null >= observed - 1e-12)) / (1 + len(signs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-inputs", action="store_true")
    args = parser.parse_args()
    rows = read_jsonl(PREDICTIONS)
    if args.prepare_inputs:
        prepare_inputs(rows)

    meta = json.loads(INPUTS.read_text(encoding="utf-8"))
    assert normalized_hash(PREDICTIONS) == meta["prediction_sha256"]
    items = meta["items"]
    summary = json.loads((REPORTS / "qasper_lfm3_rag_ft_summary.json").read_text(encoding="utf-8"))
    by_arm = defaultdict(dict)
    for r in rows:
        if r["benchmark"] == BENCH:
            i = r["item_id"]
            words = answer_words(r["response"])
            score = max(answer_f1(words, ref) for ref in items[i]["answers"])
            assert abs(score - r["score"]) < 1e-12
            assert i not in by_arm[r["arm"]]
            by_arm[r["arm"]][i] = r
    print("Qasper arm | F1 | mean generated / visible tokens | empty | median prompt / latency (s)")
    for name in original.ARMS:
        arm = by_arm[name]
        assert arm.keys() == items.keys()
        f1 = 100 * mean(r["score"] for r in arm.values())
        assert abs(f1 - summary["arms"][name]["f1"]) < 1e-10
        generated = mean(r["eval_count"] for r in arm.values())
        visible = mean(items[i]["visible_tokens"][name] for i in arm)
        empty = sum(not r["response"].strip() for r in arm.values())
        prompt = median(r["prompt_tokens"] for r in arm.values())
        latency = median(r["latency_s"] for r in arm.values())
        print(f"{name}: {f1:.2f} | {generated:.2f} / {visible:.2f} | {empty} | {prompt:g} / {latency:.2f}")

    groups = defaultdict(list)
    for i, item in items.items():
        groups[item["document"]].append(i)
    groups = list(groups.values())
    assert len(items) == 200 and len(groups) == 148
    draws = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    denominators = np.array([len(g) for g in groups])[draws].sum(axis=1)
    scores = {name: {i: r["score"] for i, r in arm.items()} for name, arm in by_arm.items()}
    comparisons = list(original.CONTRASTS)

    signs = np.random.default_rng(42).choice([-1.0, 1.0], size=(10000, len(groups)))
    raw = [cluster_sign_flip(scores[a], scores[b], groups, signs) for a, b in comparisons]
    order = sorted(range(len(raw)), key=raw.__getitem__)
    holm, running = [0.0] * len(raw), 0.0
    for rank, idx in enumerate(order):
        running = min(1.0, max(running, (len(raw) - rank) * raw[idx]))
        holm[idx] = running
    print("Pre-specified contrasts | paper-level sign-flip p (10,000 draws) | Holm-adjusted p")
    for (a, b), p, q in zip(comparisons, raw, holm):
        print(f"{a} - {b}: p = {p:.4f}; Holm {q:.4f}")

    # Read by thesis_tables/write_ft_appendix_tables.py. The last contrast, with passages for both models, is not
    # one of the planned tests, so it has no p value.
    saved = {}
    for (a, b), p, q in [*zip(original.CONTRASTS, raw, holm), (("ft_rag", "own_base_rag"), None, None)]:
        saved[f"{a} - {b}"] = {
            "difference": [float(v) for v in cluster_interval(scores[a], scores[b], groups, draws, denominators)],
            "p": None if p is None else float(p), "p_holm": None if q is None else float(q)}
    PAPER_CONTRASTS.write_bytes((json.dumps({
        "description": "LongBench Qasper F1 in points, [difference, low, high] with 10,000 draws of whole papers; Holm over the four planned tests",
        "contrasts": saved}, indent=1) + "\n").encode("utf-8"))

    print("Question-weighted difference | individual 95% bootstrap interval (148 documents)")
    for a, b in comparisons:
        effect, low, high = cluster_interval(scores[a], scores[b], groups, draws, denominators)
        print(f"{a} - {b}: {effect:+.3f} [{low:+.3f}, {high:+.3f}]")

    ids = [i for i in items if "unanswerable" not in {a.lower() for a in items[i]["answers"]}]
    before, after = ([scores[arm][i] for i in ids] for arm in ("own_base_full", "ft_full"))
    changes = np.sign(np.subtract(after, before))
    print(f"Answerable subset ({len(ids)}): {100*mean(before):.2f} -> {100*mean(after):.2f}; "
          f"wins {(changes > 0).sum()}, losses {(changes < 0).sum()}, ties {(changes == 0).sum()}")
    for arm in ("own_base_retention", "ft_retention"):
        gsm = [r for r in rows if r["arm"] == arm and r["benchmark"] == "gsm8k"]
        ifeval = [r for r in rows if r["arm"] == arm and r["benchmark"] == "ifeval"]
        robust = []
        for r in gsm:
            parsed = original.parse(r["response"])
            gold = meta["gsm8k_answers"][r["item_id"]]
            robust.append(parsed is not None and original.norm(parsed) == original.norm(gold))
        assert len(gsm) == 300 and len(ifeval) == 541
        assert abs(100 * mean(robust) - summary["retention"][arm]["gsm8k_robust"]) < 1e-10
        print(f"{arm}: GSM8K robust {100*mean(robust):.2f}; "
              f"IFEval strict {100*mean(r['score'] for r in ifeval):.2f}")


if __name__ == "__main__":
    main()
