"""Gold answers of the 300 GSM8K questions, and the flexible extraction of lm-evaluation-harness.

The answers are stored with the Qasper study (results/finetuning_qasper/qasper_audit_inputs.json), so the
offline checks need neither the GSM8K download nor the harness.
"""
import json
import re
from pathlib import Path

ANSWERS = Path(__file__).resolve().parents[2] / "results/finetuning_qasper/qasper_audit_inputs.json"
# lm_eval/tasks/gsm8k/gsm8k-cot.yaml at the revision in sources.lock.json: "flexible-extract" takes the last match.
FLEXIBLE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
IGNORED = (r",", r"\$", r"(?s).*#### ", r"\.$")


def gsm8k_items():
    answers = json.loads(ANSWERS.read_text(encoding="utf-8"))["gsm8k_answers"]
    if len(answers) != 300:
        raise ValueError("Expected 300 GSM8K answers")
    return [{"item_id": item, "answer": answer} for item, answer in answers.items()]


def normalize(text):
    for pattern in IGNORED:
        text = re.sub(pattern, "", text)
    return text.lower().strip()


def harness_flexible(response, target):
    matches = FLEXIBLE.findall(response)
    found = next((x for x in matches[-1] if x), None) if matches else None
    return float(found is not None and normalize(found) == normalize(target))
