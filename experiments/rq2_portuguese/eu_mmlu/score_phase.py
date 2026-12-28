"""Score an archived EU-MMLU phase (additional_300 or remaining_227) offline."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / 'results/rq2_portuguese/eu_mmlu'
RUNS = RESULTS / 'runs'

PHASES = {
    'additional_300': {
        'dir': HERE / 'additional_300',
        'run': RUNS / 'eu_mmlu_additional_300_20261107',
        'out': RESULTS / 'eu_mmlu_additional_300.json',
        'n': 300,
        'blocks': [60] * 5,
    },
    'remaining_227': {
        'dir': HERE / 'remaining_227',
        'run': RUNS / 'eu_mmlu_remaining_227_20261107',
        'out': RESULTS / 'eu_mmlu_remaining_227.json',
        'n': 227,
        'blocks': None,  # read from snapshot selection['block_sizes']
    },
}


def sha(data: bytes) -> str:
    return sha256(data.replace(b'\r\n', b'\n')).hexdigest()


def verified(path: Path, expected_digest: str) -> bytes:
    data = path.read_bytes()
    if sha(data) != expected_digest:
        raise ValueError('Changed file: ' + str(path))
    return data


def score_response(text: str, expected: str, status: str = 'ok') -> dict:
    """Strict and explicitly limited diagnostic scoring for a four-choice answer."""
    if expected not in ('A', 'B', 'C', 'D'):
        raise ValueError('Expected answer must be A, B, C or D.')
    if status not in ('ok', 'error') or not isinstance(text, str):
        raise ValueError('Invalid response or backend status.')
    raw = text.strip() if status == 'ok' else ''
    strict = raw if raw in ('A', 'B', 'C', 'D') else None
    match = re.fullmatch(r'([ABCD])[.)]?', raw, flags=re.IGNORECASE)
    diagnostic = match.group(1).upper() if match else None
    return {
        'strict_answer': strict,
        'strict_correct': strict == expected,
        'diagnostic_answer': diagnostic,
        'diagnostic_correct': diagnostic == expected,
        'format_valid': strict is not None,
    }


def score_phase(phase: str, *, partial: bool = False, write: bool = False) -> dict:
    cfg = PHASES[phase]
    phase_dir, run, expected_n = cfg['dir'], cfg['run'], cfg['n']
    manifest = json.loads((run / 'run.json').read_bytes())
    if partial and manifest['status'] != 'running':
        raise ValueError('Partial mode requires an incomplete run with completed preflight.')
    if not partial and manifest['status'] != 'complete':
        raise ValueError('Full mode requires a completed run.')

    snap = json.loads(verified(run / 'snapshot.json', manifest['snapshot_sha256']))
    p = snap['protocol']
    verified(phase_dir / 'protocol.json', snap['protocol_sha256'])
    verified(HERE / 'holdout_reference_protocol.json', p['prior_protocol_sha256'])
    if phase == 'remaining_227':
        verified(HERE / 'additional_300/protocol.json', p['additional_protocol_sha256'])
        verified(HERE / 'additional_300/selection.json', p['additional_selection_sha256'])

    checks = [json.loads(x) for x in verified(run / 'render_checks.jsonl', manifest['render_checks_sha256']).splitlines() if x.strip()]
    all_tasks = snap['tasks']
    models = [m['model'] for m in p['models']]
    if (len(all_tasks) != expected_n
            or [(x['model'], x['task_id']) for x in checks] != [(m, t['id']) for m in models for t in all_tasks]
            or not all(x['verified'] is True for x in checks)):
        raise ValueError('Invalid preflight records.')

    raw = (run / 'predictions.jsonl').read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError('Prediction file has an incomplete line.')
    if not partial and sha(raw) != manifest['predictions_sha256']:
        raise ValueError('Predictions changed.')

    rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
    expected = snap['schedule']
    expected_total = expected_n * 4
    if (len(rows) > expected_total
            or [(r['block'], r['model'], r['task_id']) for r in rows] != [(x['block'], x['model'], x['task_id']) for x in expected[:len(rows)]]):
        raise ValueError('Unexpected predictions.')
    if not partial and len(rows) != expected_total:
        raise ValueError('Full run has missing predictions.')

    block_sizes = cfg['blocks'] or snap['selection']['block_sizes']
    blocks, count, used_count = 0, 0, 0
    for size in block_sizes:
        if len(rows) < used_count + 4 * size:
            break
        blocks += 1
        count += size
        used_count += 4 * size
    if not blocks:
        raise ValueError('No complete four-model block.')
    if not partial and (blocks != len(block_sizes) or count != expected_n):
        raise ValueError('Full run missing blocks.')

    tasks = all_tasks[:count]
    used = rows[:used_count]
    preds = {(r['model'], r['task_id']): r for r in used}
    if len(preds) != count * 4 or any((m, t['id']) not in preds for m in models for t in tasks):
        raise ValueError('Blocks are not balanced.')

    reports = []
    for model in models:
        items = []
        for t in tasks:
            row = preds[(model, t['id'])]
            sc = score_response(row['output_text'], t['expected'], row['status'])
            items.append({'task_id': t['id'], 'subject': t['difficulty'], 'status': row['status'], **sc})
        by_subject = {}
        for subject in snap['selection']['subjects']:
            group = [x for x in items if x['subject'] == subject]
            by_subject[subject] = {
                'count': len(group),
                'strict_correct': sum(x['strict_correct'] for x in group),
                'valid_format': sum(x['format_valid'] for x in group),
            }
        model_rows = [preds[(model, t['id'])] for t in tasks]
        reports.append({
            'model': model, 'count': len(items),
            'strict_correct': sum(x['strict_correct'] for x in items),
            'diagnostic_correct': sum(x['diagnostic_correct'] for x in items),
            'valid_format': sum(x['format_valid'] for x in items),
            'backend_errors': sum(x['status'] != 'ok' for x in model_rows),
            'generation_limit': sum(x.get('raw_response', {}).get('done_reason') == 'length' for x in model_rows),
            'by_subject': by_subject, 'items': items,
        })

    pairs = []
    for i, first in enumerate(reports):
        for second in reports[i + 1:]:
            c = Counter(
                ('both_correct' if a['strict_correct'] and b['strict_correct']
                 else 'first_only' if a['strict_correct']
                 else 'second_only' if b['strict_correct']
                 else 'both_incorrect')
                for a, b in zip(first['items'], second['items'])
            )
            pairs.append({'first': first['model'], 'second': second['model'], 'counts': dict(c)})

    result = {
        'experiment': p['id'],
        'status': 'partial_post_hoc' if partial else 'complete',
        'completed_blocks': blocks,
        'items_per_model': count,
        'recorded_rows': len(rows),
        'excluded_incomplete_block_rows': len(rows) - len(used),
        'snapshot_sha256': manifest['snapshot_sha256'],
        'predictions_file_sha256': sha(raw),
        'protocol_sha256': snap['protocol_sha256'],
        'reports': reports,
        'paired_counts': pairs,
        'limitations': p['limitations'],
    }
    out_path = cfg['out']
    if write:
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    elif out_path.exists():
        saved = json.loads(out_path.read_text(encoding='utf-8'))
        if saved != result:
            raise ValueError(f'Recalculated {phase} score differs from {out_path.relative_to(ROOT)}')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=[*sorted(PHASES), 'all'], default='all')
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--write', action='store_true', help='Write rescored JSON back to results/.')
    args = parser.parse_args()
    targets = sorted(PHASES) if args.phase == 'all' else [args.phase]
    for phase in targets:
        res = score_phase(phase, partial=args.partial, write=args.write)
        summary = ', '.join(f"{r['model']}={r['strict_correct']}/{r['count']}" for r in res['reports'])
        print(f'[OK] {phase}: {summary}')


if __name__ == '__main__':
    main()
