"""Paths, frozen model settings and journal utilities of the document tasks."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/document_tasks"
RQ1 = HERE.parent / "rq1_local_matrix"
TASKS = ("qasper", "xfund")
SEED = 42
CAP = 16384

sys.path.append(str(RQ1))
from document_protocol import RAW, PROTOCOL, digest, exact, frozen_json, output_object, read_json, score_qasper, score_xfund
from rq1.common import append, atomic, rows


def now():
    return datetime.now(timezone.utc).isoformat()


def text_hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def models():
    """The ten configurations, frozen with the items: group A from the desktop run, group B from the exams."""
    return read_json(OUT / "inputs.json")["models"]


def journal_path(model, task, pilot=False):
    directory = OUT / "pilot" if pilot else OUT
    return directory / task / f"{model['key']}.jsonl"


def journal(path):
    if not path.exists():
        return []
    result = rows(path)
    if len({r["id"] for r in result}) != len(result):
        raise ValueError(f"Duplicate IDs in {path}")
    return result


def score(task, item, response, done_reason, error):
    # Preserve the original scorers, but enforce the protocol's failure rule
    # for interrupted/capped requests even if the visible text parses.
    scorer, gold = (score_qasper, item["refs"]) if task == "qasper" else (score_xfund, item["gold"])
    effective = scorer(response, gold)
    if error or done_reason == "length":
        effective["success"] = False
    obj = output_object(response)
    effective["valid_json"] = bool(obj)
    try:
        parsed = json.loads(response)
        # A nonempty object rejected by output_object has duplicate keys.
        if not isinstance(parsed, dict) or not parsed:
            effective["valid_json"] = True
    except ValueError:
        pass
    effective["nonempty_json_object"] = bool(obj)
    return effective
