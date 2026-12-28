"""Re-score archived GSM8K answers using AllenAI open-instruct's GSM8K verifier.

Source: open_instruct/ground_truth_utils.py at commit
ba28fbc343a0318c81697f29f78d2f3e7332fa9b (Apache-2.0). The verifier extracts
the final numeric token, removes comma thousands separators, and compares exact
decimal values. This script records source and input hashes and never mutates
the original predictions. It also retains the lm-eval-harness flexible score and
the last-answer extraction of the matrix as diagnostics where available.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gsm8k_answers import gsm8k_items, harness_flexible  # noqa: E402

ROOT = HERE.parents[1]
REPORTS = ROOT / 'results/rq1_local_matrix'
DESKTOP = REPORTS / 'rtx_matrix_20261206'
ARCHIVE = REPORTS / 'rq1_10model_raw_predictions_20261125.tar.gz'
OUT = REPORTS / 'gsm8k_ai2_verifier_20261208.json'
SOURCE_COMMIT = 'ba28fbc343a0318c81697f29f78d2f3e7332fa9b'
SOURCE_URL = f'https://github.com/allenai/open-instruct/blob/{SOURCE_COMMIT}/open_instruct/ground_truth_utils.py'
SELECTION = REPORTS / 'gptoss_low_matched_20261208/selection.json'


def desktop_path(model):
    if model == 'gptoss_20b' and SELECTION.exists():
        selected = json.loads(SELECTION.read_text(encoding='utf-8'))['selected']
        if selected == 'low':
            return REPORTS / 'gptoss_low_matched_20261208/gptoss_low_predictions.jsonl'
        if selected != 'medium':
            raise ValueError(f'Invalid selected gpt-oss effort: {selected}')
    return DESKTOP / f'{model}_predictions.jsonl'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def exact_number(value):
    try:
        value = Decimal(re.sub(r'(\d),(\d)', r'\1\2', str(value).strip()))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def ai2_gsm8k(prediction, label):
    """Equivalent to GSM8KVerifier in the cited pinned AllenAI source."""
    response = re.sub(r'(\d),(\d)', r'\1\2', prediction)
    numbers = re.findall(r'[-+]?(?:\d*\.\d+|\d+)', response)
    extracted = numbers[-1] if numbers else response
    found, expected = (exact_number(extracted) if numbers else None), exact_number(label)
    if found is not None and expected is not None:
        return float(found == expected), extracted
    return float(str(extracted).lower() == str(label).lower()), extracted


def evaluate(rows, items, *, response_key, baseline_key=None, expected_ids=None):
    seen, results = set(), []
    for r in rows:
        item_id = r['item_id']
        if item_id in seen or item_id not in items:
            raise ValueError(f'duplicate or unknown item: {item_id}')
        seen.add(item_id)
        raw = r.get(response_key) or ''
        label = items[item_id]['answer'].split('####')[-1].strip()
        value, extracted = ai2_gsm8k(raw, label)
        flex = harness_flexible(raw, label)
        results.append({'item_id': item_id, 'ai2_score': value, 'ai2_answer': extracted,
                        'target': label, 'harness_flexible': flex,
                        'previous_robust': r.get(baseline_key) if baseline_key else None})
    if len(results) != 300:
        raise ValueError(f'expected 300 items, got {len(results)}')
    if expected_ids is not None and seen != set(expected_ids):
        raise ValueError('GSM8K item IDs differ from the frozen 300-item subset')
    counts = Counter((r['ai2_score'], r['harness_flexible']) for r in results)
    return {'n': len(results), 'accuracy': sum(r['ai2_score'] for r in results) / len(results),
            'harness_flexible_accuracy': sum(r['harness_flexible'] for r in results) / len(results),
            'discordance_ai2_vs_harness': {f'{int(a)}_{int(b)}': n for (a, b), n in counts.items() if a != b},
            'items': results}


def main():
    items = {x['item_id']: x for x in gsm8k_items()}
    protocol = json.loads((REPORTS / 'matrix_parent_v2_protocol.json').read_text(encoding='utf-8'))
    expected_ids = protocol['items']['gsm8k']['ids']
    report = {'source': SOURCE_URL, 'source_commit': SOURCE_COMMIT,
              'source_file_sha256': 'eeb2178bacffa949b3c310c050c8423ab5a179e06917bf45f415495c1ae59337',
              'method': 'last numeric token, exact Decimal equality; same rule for all models',
              'limitations': 'Numbers after the answer, or nested LaTeX thousands separators, can change extraction.',
              'input_sha256': {'laptop_archive': sha256(ARCHIVE)}, 'laptop': {}, 'desktop': {},
              'additional': {}}
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        for member in tar.getmembers():
            if not member.isfile() or not member.name.endswith('__gsm8k.jsonl'):
                continue
            model = Path(member.name).name.split('__')[0]
            rows = [json.loads(line) for line in tar.extractfile(member) if line.strip()]
            report['laptop'][model] = evaluate(rows, items, response_key='raw_response', expected_ids=expected_ids)
    if len(report['laptop']) != 10:
        raise ValueError('Expected ten laptop models')
    for model in ('gptoss_20b', 'gemma4_26b', 'eurollm_22b', 'qwen4_35b'):
        path = desktop_path(model)
        report['input_sha256'][model] = sha256(path)
        rows = [r for r in (json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip())
                if r.get('benchmark') == 'gsm8k']
        report['desktop'][model] = evaluate(rows, items, response_key='response', baseline_key='robust', expected_ids=expected_ids)
    amalia_archive = REPORTS / 'rq1_amalia_raw_predictions_20261126.tar.gz'
    with tarfile.open(amalia_archive, 'r:gz') as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith('__gsm8k.jsonl')]
        if len(members) != 1:
            raise ValueError('Expected one AMALIA GSM8K journal')
        rows = [json.loads(line) for line in tar.extractfile(members[0]) if line.strip()]
        report['additional']['amalia9b'] = evaluate(rows, items, response_key='raw_response', expected_ids=expected_ids)
    report['input_sha256']['amalia_archive'] = sha256(amalia_archive)
    ft = ROOT / 'results/finetuning_qasper'
    for filename in ('qasper_lfm3_rag_ft_predictions.jsonl', 'qasper_lfm3_controls_20261203.jsonl'):
        path = ft / filename
        report['input_sha256'][filename] = sha256(path)
        rows = [r for r in (json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s)
                if r.get('benchmark') == 'gsm8k']
        for arm in sorted({r['arm'] for r in rows}):
            report['additional'][arm] = evaluate([r for r in rows if r['arm'] == arm], items, response_key='response', expected_ids=expected_ids)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('Saved', OUT)
    for device in ('laptop', 'desktop', 'additional'):
        for model, result in report[device].items():
            print(device, model, round(100 * result['accuracy'], 2),
                  'harness-flexible', round(100 * result['harness_flexible_accuracy'], 2))


if __name__ == '__main__':
    main()
