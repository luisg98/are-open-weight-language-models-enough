"""Combine the 300-question EU-MMLU run with complete blocks of its 227-item complement."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'results/rq2_portuguese/eu_mmlu'
RUN300 = RESULTS / 'runs/eu_mmlu_additional_300_20261107'
RUN227 = RESULTS / 'runs/eu_mmlu_remaining_227_20261107'
OUT = RESULTS / 'eu_mmlu_combined_527'


def sha(data: bytes) -> str:
    return sha256(data.replace(b'\r\n', b'\n')).hexdigest()


def load(run: Path, path: Path, partial: bool = False):
    meta = json.loads((run / 'run.json').read_bytes())
    raw = (run / 'predictions.jsonl').read_bytes()
    snapshot = (run / 'snapshot.json').read_bytes()
    report_raw = path.read_bytes()
    report = json.loads(report_raw)
    if (sha(snapshot) != meta['snapshot_sha256']
            or report['snapshot_sha256'] != meta['snapshot_sha256']
            or report['predictions_file_sha256'] != sha(raw)):
        raise ValueError('Changed run or score report: ' + str(run))
    if partial and (meta['status'] == 'complete' or report['status'] != 'partial_post_hoc'):
        raise ValueError('Unexpected partial state.')
    if not partial and (meta['status'] != 'complete' or sha(raw) != meta['predictions_sha256'] or report['status'] != 'complete'):
        raise ValueError('Full run incomplete or changed.')
    return json.loads(snapshot), report, sha(report_raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Overwrite eu_mmlu_combined_527.{json,md}.')
    args = parser.parse_args()

    p300 = RESULTS / 'eu_mmlu_additional_300.json'
    s300, r300, h300 = load(RUN300, p300)
    status = json.loads((RUN227 / 'run.json').read_bytes())['status']
    partial = status != 'complete'
    p227 = RESULTS / 'eu_mmlu_remaining_227.json'
    s227, r227, h227 = load(RUN227, p227, partial)

    a, b = s300['protocol'], s227['protocol']
    comparable = ('models', 'generation', 'system_prompt', 'user_suffix', 'endpoint', 'scorer_sha256')
    if any(a[k] != b[k] for k in comparable) or s300['selection']['source_hashes'] != s227['selection']['source_hashes']:
        raise ValueError('Generation, scorer, models or source differ.')
    models = [m['model'] for m in a['models']]
    subjects = s300['selection']['subjects']
    n227 = r227['items_per_model']
    ids300 = [t['id'] for t in s300['tasks']]
    ids227 = [t['id'] for t in s227['tasks'][:n227]]
    if len(ids300) != 300 or len(set(ids300)) != 300 or not 0 < n227 <= 227 or len(ids227) != len(set(ids227)) or set(ids300) & set(ids227):
        raise ValueError('Samples overlap or are invalid.')
    expected_subject = {t['id']: t['difficulty'] for t in s300['tasks'] + s227['tasks'][:n227]}
    if [x['model'] for x in r300['reports']] != models or [x['model'] for x in r227['reports']] != models:
        raise ValueError('Model order differs.')

    results = []
    for model, one, two in zip(models, r300['reports'], r227['reports']):
        if [x['task_id'] for x in one['items']] != ids300 or [x['task_id'] for x in two['items']] != ids227:
            raise ValueError('Score item order differs.')
        items = one['items'] + two['items']
        if any(x['subject'] != expected_subject[x['task_id']] for x in items):
            raise ValueError('Score subject differs from snapshot.')
        strict = sum(bool(x['strict_correct']) for x in items)
        valid = sum(bool(x['format_valid']) for x in items)
        if strict != one['strict_correct'] + two['strict_correct'] or valid != one['valid_format'] + two['valid_format']:
            raise ValueError('Score totals differ.')
        per_subject = {}
        for subject in subjects:
            group = [x for x in items if x['subject'] == subject]
            per_subject[subject] = {'count': len(group), 'strict_correct': sum(x['strict_correct'] for x in group)}
        if any(not g['count'] for g in per_subject.values()):
            raise ValueError('Missing subject prevents macro average.')
        macro = sum(g['strict_correct'] / g['count'] for g in per_subject.values()) / len(subjects)
        results.append({
            'model': model, 'count': len(items), 'strict_correct': strict, 'valid_format': valid,
            'macro_subject_accuracy': macro,
            'backend_errors': one['backend_errors'] + two['backend_errors'],
            'generation_limit': one['generation_limit'] + two['generation_limit'],
            'by_subject': per_subject,
        })

    total = 300 + n227
    out = {
        'status': 'partial_remaining' if partial else 'complete_527',
        'first_count': 300, 'remaining_count': n227, 'total_count': total,
        'first_report_sha256': h300, 'remaining_report_sha256': h227, 'results': results,
    }
    if args.write:
        OUT.with_suffix('.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print('Wrote:', OUT.with_suffix('.json'))
    else:
        saved = json.loads(OUT.with_suffix('.json').read_text(encoding='utf-8'))
        if saved != out:
            raise ValueError('Combined 527 report differs from saved eu_mmlu_combined_527.json')
        print(f'[OK] combine_527 verified exact match for {total} items across {len(results)} models')


if __name__ == '__main__':
    main()
