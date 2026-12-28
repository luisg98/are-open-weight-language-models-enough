"""Paths, item selection rules and scores of the document tasks."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import string
import unicodedata


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL_PATH = HERE / "protocol.json"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
RAW = ROOT / "data/external"  # download_data.py


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_json(path: Path, value) -> None:
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path} differs from the frozen records")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def exact(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def seeded_rank(value):
    return sha256(f"{PROTOCOL['seed']}:{value}".encode()).digest()


def qasper_references(question, paragraphs):
    annotations = [row["answer"] for row in question["answers"]]
    if not annotations:
        return []
    if all(row["unanswerable"] for row in annotations):
        return [{"answer": "unanswerable", "evidence": []}]
    if any(row["unanswerable"] for row in annotations):
        return []
    if len({row["yes_no"] for row in annotations if row["yes_no"] is not None}) > 1:
        return []

    ids_by_text = {}
    for pos, text in enumerate(paragraphs, 1):
        ids_by_text.setdefault(exact(text), pos)
    refs = []
    for ann in annotations:
        evidence = [exact(v) for v in ann["evidence"] if v.strip()]
        if not evidence or any(v not in ids_by_text for v in evidence):
            continue
        if ann["yes_no"] is None:
            answer = ", ".join(v.strip() for v in ann["extractive_spans"] if v.strip())
        else:
            answer = "yes" if ann["yes_no"] else "no"
        ref = {"answer": answer, "evidence": sorted({ids_by_text[v] for v in evidence})}
        if answer and ref not in refs:
            refs.append(ref)
    return refs


def output_object(text: str) -> dict:
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Repeated JSON key")
        return obj

    text = text.strip()
    fence = re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60", text, re.S | re.I)
    try:
        obj = json.loads(fence[1] if fence else text, object_pairs_hook=unique_keys)
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


def answer_f1(prediction: str, reference: str) -> float:
    def words(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", text).split()

    pred, gold = words(prediction), words(reference)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    return 2 * overlap / (len(pred) + len(gold)) if overlap else 0.0


def score_qasper(response: str, references: list[dict]) -> dict:
    obj = output_object(response)
    answer, ids = obj.get("answer"), obj.get("evidence")
    answer = answer if isinstance(answer, str) else ""
    matching = [r for r in references if exact(r["answer"]) == exact(answer)]
    well_formed = (
        obj.keys() == {"answer", "evidence"}
        and isinstance(obj["answer"], str)
        and isinstance(ids, list)
        and all(type(i) is int for i in ids)
        and len(set(ids)) == len(ids)
    )
    cited = set(ids) if well_formed else set()
    return {
        "answer_exact": bool(matching),
        "answer_f1": max(answer_f1(answer, r["answer"]) for r in references),
        "success": well_formed and any(cited == set(r["evidence"]) for r in matching),
        "valid_format": well_formed,
    }


def score_xfund(response: str, gold: dict[str, str]) -> dict:
    obj = output_object(response)
    correct = sum(
        isinstance(obj.get(k), str) and exact(obj[k]) == exact(value)
        for k, value in gold.items()
    )
    return {
        "correct_fields": correct,
        "fields": len(gold),
        "success": correct == len(gold) and obj.keys() == gold.keys(),
        "valid_format": obj.keys() == gold.keys() and all(isinstance(v, str) for v in obj.values()),
    }
