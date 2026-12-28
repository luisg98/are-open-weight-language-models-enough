"""Rescore every archived response of the document tasks and compare the models pairwise.

Checks identities, settings, scores and latencies against the archived journals. With the Qasper and XFUND
sources in data/external (download_data.py) it also rebuilds every prompt and checks its hash.

    python experiments/document_tasks/analyze.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
import math
import statistics

import numpy as np

from common import OUT, SEED, TASKS, atomic, digest, journal, journal_path, read_json, score, text_hash
from prepare import QASPER, XFUND, load_documents, prompt_parts

RESAMPLES = 10_000
SUCCESS_METRICS = ("success", "success_30s", "success_10s")


def sources_present():
    return all(path.exists() for path in (QASPER, *XFUND.values()))


def check_prompt(task, item, documents, row):
    """Rebuild the prompt sent to the model, cut included, and compare its hash with the journal."""
    document = documents[item.get("paper", item["id"])]
    prefix, text, suffix = prompt_parts(task, item, document["text"])
    removed = row["removed_characters"]
    if not 0 <= removed <= len(text):
        raise ValueError(f"Invalid removed-character count: {task}/{item['id']}")
    crop, cut = text, []
    if removed:
        keep = len(text) - removed
        left, right = (keep + 1) // 2, len(text) - keep // 2
        crop = text[:left] + text[right:]
        if task == "qasper":
            referenced = {i for ref in item["refs"] for i in ref["evidence"]}
            cut = sorted(i for i in referenced if document["spans"][i][0] < right and document["spans"][i][1] > left)
    if text_hash(prefix + crop + suffix) != row["fitted_prompt_sha256"]:
        raise ValueError(f"Fitted prompt hash mismatch: {task}/{item['id']}")
    if cut != row["removed_reference_paragraphs"] or bool(cut) != row["reference_evidence_removed"]:
        raise ValueError(f"Evidence cut mismatch: {task}/{item['id']}")


def load_runs(manifest):
    result, hashes = {}, {}
    docs = None
    if sources_present():
        docs = load_documents(manifest)
    else:
        print("Raw Qasper and XFUND files not found: prompt hashes not checked (download_data.py).")
    for model in manifest["models"]:
        key = model["key"]
        settings = read_json(OUT / "settings" / f"{key}.json")
        if settings["model"] != model or settings["inputs_sha256"] != digest(OUT / "inputs.json"):
            raise ValueError(f"Frozen settings mismatch: {key}")
        request = settings["request"]
        if (request["model"] != model["tag"] or request["options"] != model["options"] or
            request["format"] != "json" or request["truncate"] or request["shift"] or request["stream"] or
            request.get("think") != model.get("think") or request.get("system") != model.get("system_control")):
            raise ValueError(f"Request settings mismatch: {key}")
        if model.get("expected_digest") and settings["digest"] != model["expected_digest"]:
            raise ValueError(f"Desktop digest mismatch: {key}")
        result[key], hashes[key] = {}, {}
        for task in TASKS:
            path = journal_path(model, task)
            rows = {r["id"]: r for r in journal(path)}
            items = {i["id"]: i for i in manifest[task]["items"]}
            if rows.keys() != items.keys():
                raise ValueError(f"Incomplete paired cohort: {key}/{task}: {len(rows)}/{len(items)}")
            for iid, row in rows.items():
                if row["prompt_sha256"] != items[iid]["prompt_sha256"] or row["model_digest"] != settings["digest"]:
                    raise ValueError(f"Identity mismatch: {key}/{task}/{iid}")
                calculated = score(task, items[iid], row["response"], row["done_reason"], row["error"])
                if any(row[k] != v for k, v in calculated.items()):
                    raise ValueError(f"Score mismatch: {key}/{task}/{iid}")
                if row["fitted_prompt_tokens"] > model["options"]["num_ctx"] - model["options"]["num_predict"] - 32:
                    raise ValueError(f"Prompt exceeds frozen budget: {key}/{task}/{iid}")
                if docs:
                    check_prompt(task, items[iid], docs[task], row)
                if row["seconds"] is not None:
                    expected = (row["total_duration"] - row["load_duration"]) / 1e9
                    if not math.isclose(expected, row["seconds"], abs_tol=1e-12):
                        raise ValueError(f"Latency mismatch: {key}/{task}/{iid}")
                row["success_30s"] = bool(row["success"] and row["seconds"] is not None and row["seconds"] <= 30)
                row["success_10s"] = bool(row["success"] and row["seconds"] is not None and row["seconds"] <= 10)
            result[key][task] = rows
            hashes[key][task] = digest(path)
    return result, hashes


def distribution(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None, "total": 0}
    return {"n": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": float(np.quantile(values, .95)), "max": max(values), "total": sum(values)}


def summarize(task, rows):
    n = len(rows)
    metrics = {m: {"count": sum(r[m] for r in rows), "rate": sum(r[m] for r in rows) / n} for m in SUCCESS_METRICS}
    metrics.update(n=n, valid_json=sum(r["valid_json"] for r in rows), valid_format=sum(r["valid_format"] for r in rows),
                   capped=sum(r["done_reason"] == "length" for r in rows), at_cap=sum((r["eval_count"] or 0) >= 16384 for r in rows),
                   empty=sum(not r["response"].strip() for r in rows), errors=sum(bool(r["error"]) for r in rows),
                   error_messages=dict(Counter(str(r["error"]) for r in rows if r["error"])),
                   cut=sum(r["removed_characters"] > 0 for r in rows), evidence_cut=sum(r["reference_evidence_removed"] for r in rows),
                   prompt_count_mismatch=sum(r["prompt_eval_count"] is not None and r["prompt_eval_count"] != r["fitted_prompt_tokens"] for r in rows),
                   latency_seconds=distribution(r["seconds"] for r in rows), output_tokens=distribution(r["eval_count"] for r in rows),
                   request_wall_seconds=sum(r["wall_seconds"] for r in rows),
                   fit_wall_seconds=sum(r["fit_wall_seconds"] for r in rows),
                   cycle_wall_seconds=sum(r["cycle_wall_seconds"] for r in rows))
    timed = [r for r in rows if r["seconds"] is not None]
    metrics["capped_items"] = [{k: r[k] for k in ("id", "seconds", "eval_count", "valid_json")}
                               for r in rows if r["done_reason"] == "length"]
    if timed:
        longest = max(timed, key=lambda r: r["seconds"])
        metrics["longest_request"] = {k: longest[k] for k in ("id", "seconds", "eval_count", "done_reason", "valid_json")}
    if task == "qasper":
        metrics.update(answer_f1=statistics.mean(r["answer_f1"] for r in rows), answer_exact=sum(r["answer_exact"] for r in rows))
    else:
        fields = sum(r["fields"] for r in rows)
        correct = sum(r["correct_fields"] for r in rows)
        metrics.update(fields=fields, correct_fields=correct, field_accuracy=correct / fields)
    return metrics


def mcnemar(first, second):
    a = sum(bool(x) and not bool(y) for x, y in zip(first, second))
    b = sum(bool(y) and not bool(x) for x, y in zip(first, second))
    n = a + b
    p = min(1.0, (2 * sum(math.comb(n, k) for k in range(min(a, b) + 1))) / 2**n) if n else 1.0
    return {"first_only": a, "second_only": b, "discordant": n, "p": p}


def holm(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    adjusted = [0.0] * len(values)
    maximum = 0.0
    for rank, i in enumerate(order):
        maximum = max(maximum, min(1.0, (len(values) - rank) * values[i]))
        adjusted[i] = maximum
    return adjusted


def comparisons(task, items, runs, keys, pairs):
    grouped = defaultdict(list)
    for item in items:
        grouped[item.get("paper", item["id"])].append(item["id"])
    groups = list(grouped.values())
    rng = np.random.default_rng(SEED)
    sampled = rng.integers(len(groups), size=(RESAMPLES, len(groups)))
    item_counts = np.array([len(g) for g in groups])
    denominators = item_counts[sampled].sum(axis=1)
    metrics = [*SUCCESS_METRICS, "answer_f1" if task == "qasper" else "field_accuracy"]
    if task == "xfund":
        field_counts = np.array([sum(runs[keys[0]][i]["fields"] for i in g) for g in groups])
        field_denominators = field_counts[sampled].sum(axis=1)
    boot, estimates = {}, {}
    for key in keys:
        boot[key], estimates[key] = {}, {}
        for metric in metrics:
            column = "correct_fields" if metric == "field_accuracy" else metric
            cluster_sums = np.array([sum(runs[key][iid][column] for iid in g) for g in groups])
            denom = field_denominators if metric == "field_accuracy" else denominators
            original_denom = field_counts.sum() if metric == "field_accuracy" else len(items)
            boot[key][metric] = cluster_sums[sampled].sum(axis=1) / denom
            estimates[key][metric] = float(cluster_sums.sum() / original_denom)
    contrasts = []
    for first, second in pairs:
        pair = {"first": first, "second": second, "n": len(items), "clusters": len(groups), "metrics": {}}
        for metric in metrics:
            diff = estimates[first][metric] - estimates[second][metric]
            draws = boot[first][metric] - boot[second][metric]
            interval = np.quantile(draws, [.025, .975])
            entry = {"difference_pp": 100 * diff, "interval_95_pp": (100 * interval).tolist()}
            if metric in SUCCESS_METRICS:
                entry.update(mcnemar([runs[first][i["id"]][metric] for i in items], [runs[second][i["id"]][metric] for i in items]))
                entry["test"] = "exact_mcnemar_two_sided"
            else:
                # Center the paired cluster-bootstrap differences at the null;
                # use a Monte Carlo plus-one correction for the two-sided test.
                entry["p"] = float((1 + np.count_nonzero(np.abs(draws - diff) >= abs(diff) - 1e-15)) / (RESAMPLES + 1))
                entry["test"] = "paired_cluster_bootstrap_centered_two_sided"
            pair["metrics"][metric] = entry
        contrasts.append(pair)
    for metric in metrics:
        adjusted = holm([pair["metrics"][metric]["p"] for pair in contrasts])
        for pair, p in zip(contrasts, adjusted):
            pair["metrics"][metric]["p_holm"] = p
    return contrasts


def analyze(manifest, runs):
    groups = {group: [m["key"] for m in manifest["models"] if m["group"] == group] for group in ("A", "B")}
    result = {}
    for task in TASKS:
        items = manifest[task]["items"]
        common_uncut = [i for i in items if all(runs[key][task][i["id"]]["removed_characters"] == 0 for key in runs)]
        subsets = {"all": items, "common_uncut": common_uncut}
        if task == "qasper":
            subsets["answerable"] = [i for i in items if not i["unanswerable"]]
        result[task] = {}
        for subset, selected in subsets.items():
            result[task][subset] = {"n": len(selected), "clusters": len({i.get("paper", i["id"]) for i in selected}),
                                     "item_ids": [i["id"] for i in selected], "groups": {}}
            for group, keys in groups.items():
                pairs = list(combinations(keys, 2)) if group == "A" else [(keys[0], k) for k in keys[1:]]
                records = {key: runs[key][task] for key in keys}
                result[task][subset]["groups"][group] = {
                    "models": {key: summarize(task, [records[key][i["id"]] for i in selected]) for key in keys},
                    "comparisons": comparisons(task, selected, records, keys, pairs)}
    return result


def interrupted_runs(manifest, events):
    """Measure runs that a stop cut short.

    Such a run has no phase_end and is followed by another phase_start (the
    resume). It counts from its phase_start to the last response or event it
    recorded. Its open model session counts from the preceding model_end (or
    the phase_start) to the same point. The request in flight at the stop has
    no record, was generated again after resuming, and is not counted.
    """
    parse = datetime.fromisoformat
    starts = [i for i, e in enumerate(events) if e["event"] == "phase_start"]
    result = []
    for i, nxt in zip(starts, starts[1:]):
        run = events[i:nxt]
        if any(e["event"] == "phase_end" for e in run):
            continue
        phase = events[i]["phase"]
        begin, resumed = parse(events[i]["at"]), parse(events[nxt]["at"])
        recorded = [parse(r["at"]) for model in manifest["models"] for task in TASKS
                    for r in journal(journal_path(model, task, phase == "pilot")) if begin <= parse(r["at"]) < resumed]
        last = max([parse(e["at"]) for e in run] + recorded)
        ends = [k for k, e in enumerate(run) if e["event"] == "model_end"]
        session = run[ends[-1] if ends else 0:]
        opened = [e["model"] for e in session if e["event"] in ("warmup", "task_start")]
        entry = {"phase": phase, "started": events[i]["at"], "last_recorded": last.isoformat(), "resumed": events[nxt]["at"],
                 "wall_seconds": (last - begin).total_seconds(), "responses_recorded": len(recorded), "open_model": None}
        if opened:
            entry["open_model"] = {"model": opened[-1], "started": session[0]["at"],
                                   "wall_seconds": (last - parse(session[0]["at"])).total_seconds()}
        result.append(entry)
    return result


def machine_time(manifest):
    from rq1.common import rows
    events = rows(OUT / "events.jsonl")
    end = [e for e in events if e["event"] == "model_end"]
    by_phase = {phase: sum(e["wall_seconds"] for e in end if e["phase"] == phase) for phase in ("pilot", "main")}
    phase_wall = {phase: sum(e["wall_seconds"] for e in events if e["event"] == "phase_end" and e["phase"] == phase) for phase in ("pilot", "main")}
    interrupted = interrupted_runs(manifest, events)
    for run in interrupted:
        phase_wall[run["phase"]] += run["wall_seconds"]
        if run["open_model"]:
            by_phase[run["phase"]] += run["open_model"]["wall_seconds"]
    timestamps = [datetime.fromisoformat(e["at"]) for e in events]
    return {"model_wall_seconds_by_phase": by_phase, "model_wall_seconds_total": sum(by_phase.values()),
            "calendar_elapsed_seconds_between_events": (max(timestamps) - min(timestamps)).total_seconds(),
            "phase_wall_seconds": phase_wall,
            "warmup_wall_seconds": sum(e["wall_seconds"] for e in events if e["event"] == "warmup"),
            "interrupted_runs": interrupted,
            "interruptions": [e for e in events if e["event"] == "interruption"],
            "resource_observations": [e for e in events if e["event"] == "resource_observation"]}


def main():
    manifest = read_json(OUT / "inputs.json")
    runs, hashes = load_runs(manifest)
    result = {"status": "complete_verified", "inputs_sha256": digest(OUT / "inputs.json"), "journal_sha256": hashes,
              "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "cluster_qasper": "paper", "cluster_xfund": "form",
                            "interval": "paired percentile 95%", "continuous_p": "two-sided centered bootstrap with plus-one correction"},
              "multiplicity": "Holm per group, task, measure and sensitivity subset", "pilot": read_json(OUT / "pilot/summary.json"),
              "tasks": analyze(manifest, runs), "machine_time": machine_time(manifest)}
    atomic(OUT / "analysis.json", result)
    print(f"Verified {sum(len(rows) for m in runs.values() for rows in m.values())} responses and wrote {OUT / 'analysis.json'}")


if __name__ == "__main__":
    main()
