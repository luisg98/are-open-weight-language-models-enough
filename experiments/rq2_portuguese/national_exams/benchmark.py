"""National Exams PT: items, prompt, scoring and the exam-group bootstrap shared by every exam study.

The questions come from the Hugging Face dataset (download_data.py writes data/external/national_exams_pt/
test.jsonl). data/national_exams_pt/item_settings.jsonl adds what the dataset does not hold: the extra
instruction of 2060 items, the numeric format asked for, the accepted spellings of short answers and the
extraction method of the marking criteria. Every stored answer carries the SHA-256 of the item it belongs
to, so a changed question or key is detected before anything is scored.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Callable

import numpy as np

import choices
from scoring import (canonical_short_text, extract_numeric_answer, extract_short_text_answer,
                     format_parsed_numeric, numeric_format_compliant, parse_exact_numeric)

ROOT = Path(__file__).resolve().parents[3]
QUESTIONS = ROOT / 'data/external/national_exams_pt/test.jsonl'
SETTINGS_FILE = ROOT / 'data/national_exams_pt/item_settings.jsonl'
RESULTS = ROOT / 'results/rq2_portuguese/national_exams'
AREA_MAP = {'matematica': 'maths', 'ciencias_naturais': 'science', 'fisica_quimica': 'science',
            'portugues': 'pt', 'humanidades_sociais': 'humanities_social'}
DRAWS, SEED = 10000, 20261209
IDENTITY = ('candidate_id', 'source_id', 'material_type', 'prompt', 'response_instruction', 'reference_answer',
            'response_format', 'scoring_method', 'accepted_answers', 'points', 'proof_sha256', 'criteria_sha256')


def read(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def write(path: Path, value) -> None:
    Path(path).write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def load_items() -> list:
    if not QUESTIONS.exists():
        raise SystemExit('National Exams PT is not here yet: run  python download_data.py')
    settings = {row['candidate_id']: row for row in rows(SETTINGS_FILE)}
    items = [dict(question, source_id='eduqa_exam_archive', material_type='administered_exam',
                  **{k: v for k, v in settings[question['candidate_id']].items() if k != 'candidate_id'})
             for question in rows(QUESTIONS)]
    if len(items) != len(settings):
        raise SystemExit('The dataset and data/national_exams_pt/item_settings.jsonl hold different items')
    return items


def item_identity(item: dict) -> str:
    return digest(json.dumps({k: item.get(k) for k in IDENTITY}, ensure_ascii=False, sort_keys=True))


def render(item: dict) -> tuple[str, str]:
    """System and user message of an item."""
    system = ('Está a responder a um exercício autêntico de avaliação, redigido em português europeu. '
              'Resolva o enunciado original sem alterar os dados. Devolva somente a resposta final: '
              + ('uma expressão curta, conforme pedido.' if item.get('scoring_method') == 'short_text_exact'
                 else 'a letra da opção ou o valor numérico exato, conforme pedido.'))
    if item.get('response_instruction'):
        system += ' ' + item['response_instruction']
    return system, item['prompt']


# ---- scoring: exact match of the letter, the number or the short text
def parsed(output: str, item: dict, choice: Callable = choices.campaign_choice) -> str | None:
    if item['scoring_method'] == 'choice_exact':
        return choice(output)
    if item['scoring_method'] == 'numeric_exact':
        return format_parsed_numeric(extract_numeric_answer(output))
    return extract_short_text_answer(output)


def score(output: str, item: dict, choice: Callable = choices.campaign_choice) -> bool:
    if item['scoring_method'] == 'choice_exact':
        return choice(output) == item['reference_answer'].upper()
    if item['scoring_method'] == 'numeric_exact':
        actual = extract_numeric_answer(output)
        return actual is not None and actual == parse_exact_numeric(item['reference_answer'])
    actual = extract_short_text_answer(output)
    accepted = item.get('accepted_answers') or [item['reference_answer']]
    return actual is not None and actual in {canonical_short_text(value) for value in accepted}


def strict_format(output: str, item: dict) -> bool:
    """The response holds nothing but an answer in the form asked for."""
    if item['scoring_method'] == 'choice_exact':
        return bool(re.fullmatch(r'\s*\(?[A-D]\)?[.)]?\s*', output.strip(), re.IGNORECASE))
    if item['scoring_method'] == 'numeric_exact':
        return numeric_format_compliant(output, item.get('response_format'))
    return canonical_short_text(output) is not None


def checked_answers(records: list, items: list, choice: Callable = choices.campaign_choice,
                    visible: Callable = str) -> dict:
    """Stored answers by item, after checking the item hash and reproducing answer and score.

    ``visible`` drops a reasoning trace before the answer is read."""
    answers = {record['candidate_id']: record for record in records}
    if len(answers) != len(records) or set(answers) != {item['candidate_id'] for item in items}:
        raise RuntimeError('Missing, repeated or unexpected answers')
    for item in items:
        record = answers[item['candidate_id']]
        if record['item_sha256'] != item_identity(item):
            raise RuntimeError('The question or its key differs from the one answered: ' + item['candidate_id'])
        ok, text = record['status'] == 'ok', visible(record['output_text'])
        if (record['correct'] != (score(text, item, choice) if ok else False)
                or record['parsed_answer'] != (parsed(text, item, choice) if ok else None)):
            raise RuntimeError('Stored score does not reproduce: ' + item['candidate_id'])
    return answers


# ---- accuracy with intervals that resample whole exams within the four areas
def exam_groups(items: list) -> tuple[list, dict, np.ndarray, dict]:
    groups = collections.defaultdict(list)
    for item in items:
        groups[(AREA_MAP[item['reporting_area']], item['group_id'])].append(item['candidate_id'])
    keys = sorted(groups)
    strata = {area: np.array([i for i, key in enumerate(keys) if key[0] == area]) for area in sorted({k[0] for k in keys})}
    return keys, groups, np.array([len(groups[key]) for key in keys]), strata


def bootstrap(answers: dict, items: list) -> tuple[dict, dict]:
    """Correct answers per exam and resampled accuracies, with the same draws for every model."""
    keys, groups, sizes, strata = exam_groups(items)
    rng = np.random.default_rng(SEED)
    sampled = np.concatenate([rng.choice(ix, size=(DRAWS, len(ix)), replace=True) for ix in strata.values()], axis=1)
    denominator = sizes[sampled].sum(axis=1)
    wins = {model: np.array([sum(rows_[cid]['correct'] for cid in groups[key]) for key in keys])
            for model, rows_ in answers.items()}
    return wins, {model: w[sampled].sum(axis=1) / denominator for model, w in wins.items()}


def analyze(answers: dict, items: list) -> dict:
    """Accuracy of each model, by area, and paired differences of the first model from the others."""
    _, groups, sizes, strata = exam_groups(items)
    wins, boot = bootstrap(answers, items)
    models = {}
    for model, rows_ in answers.items():
        latency = [r['latency_seconds'] for r in rows_.values() if r.get('latency_seconds') is not None]
        models[model] = {
            'items': len(items), 'correct': int(wins[model].sum()), 'accuracy': float(wins[model].sum() / len(items)),
            'interval_95': np.quantile(boot[model], [.025, .975]).tolist(),
            'errors': sum(r['status'] != 'ok' for r in rows_.values()),
            'unidentified': sum(r['parsed_answer'] is None for r in rows_.values()),
            'capped': sum(r.get('done_reason') == 'length' for r in rows_.values()),
            'latency_mean_seconds': statistics.mean(latency), 'latency_median_seconds': statistics.median(latency),
            'latency_p95_seconds': float(np.quantile(latency, .95)),
            'areas': {area: {'items': int(sizes[ix].sum()), 'correct': int(wins[model][ix].sum()),
                             'accuracy': int(wins[model][ix].sum()) / int(sizes[ix].sum())} for area, ix in strata.items()}}
    first, *others = answers
    contrasts = {model: {'first': first, 'second': model,
                         'difference_pp': 100 * (models[first]['accuracy'] - models[model]['accuracy']),
                         'paired_group_interval_95_pp': (100 * np.quantile(boot[first] - boot[model], [.025, .975])).tolist()}
                 for model in others}
    return {'items': len(items), 'groups': len(groups), 'models': models, 'contrasts': contrasts}


# ---- tests on paired answers
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar_exact(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)


def holm(p: list) -> list:
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        out[i] = running
    return out
