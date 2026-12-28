"""Execute a fixed, language-screened EU-MMLU phase (additional_300 or remaining_227)."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / 'data/eu_mmlu_ptpt'
RUNS = ROOT / 'results/rq2_portuguese/eu_mmlu/runs'
URL = 'http://127.0.0.1:11434'

PHASES = {
    'additional_300': {'dir': HERE / 'additional_300', 'run': RUNS / 'eu_mmlu_additional_300_20261107', 'n': 300},
    'remaining_227': {'dir': HERE / 'remaining_227', 'run': RUNS / 'eu_mmlu_remaining_227_20261107', 'n': 227},
}


def sha(data: bytes) -> str:
    return sha256(data.replace(b'\r\n', b'\n')).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def power() -> str:
    return subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True, check=True).stdout


def request(path: str, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = Request(URL + path, data=body, headers={'Content-Type': 'application/json'} if body else {})
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=sorted(PHASES), required=True)
    args = parser.parse_args()

    cfg = PHASES[args.phase]
    phase_dir, dest, expected_n = cfg['dir'], cfg['run'], cfg['n']
    if dest.exists():
        raise FileExistsError('Existing run; refuse to replace or silently resume.')

    raw = (phase_dir / 'protocol.json').read_bytes()
    p = json.loads(raw)
    if p['status'] != 'frozen_before_this_experiment_inference':
        raise ValueError('Protocol not frozen.')

    deadline = datetime.fromisoformat(p['deadline_utc'])

    def check_deadline():
        if datetime.now(timezone.utc) >= deadline:
            raise RuntimeError('18-hour deadline reached; run incomplete.')

    check_deadline()
    selection_raw = (phase_dir / 'selection.json').read_bytes()
    if sha(selection_raw) != p['selection_sha256']:
        raise ValueError('Selection changed.')
    selection = json.loads(selection_raw)

    prior = (HERE / 'holdout_reference_protocol.json').read_bytes()
    if sha(prior) != p['prior_protocol_sha256']:
        raise ValueError('Prior holdout protocol changed.')
    if args.phase == 'additional_300':
        if sha(prior) != selection['prior_protocol_sha256']:
            raise ValueError('Selection prior protocol hash mismatch.')
    else:
        add_proto = (HERE / 'additional_300/protocol.json').read_bytes()
        add_sel = (HERE / 'additional_300/selection.json').read_bytes()
        if (sha(add_proto) != p['additional_protocol_sha256']
                or sha(add_sel) != p['additional_selection_sha256']
                or sha(add_proto) != selection['prior_protocol_sha256']
                or sha(add_sel) != selection['prior_selection_sha256']):
            raise ValueError('Prior additional_300 protocol or selection changed.')

    tasks_raw = (DATA / 'tasks.json').read_bytes()
    de_raw = (DATA / 'de_reference_tasks.json').read_bytes()
    if sha(tasks_raw) != selection['source_hashes']['tasks'] or sha(de_raw) != selection['source_hashes']['de']:
        raise ValueError('Source dataset changed.')

    rows = json.loads(tasks_raw)
    lookup = {t['id']: t for t in rows}
    ids = selection['task_ids']
    if len(lookup) != len(rows) or len(ids) != expected_n or len(set(ids)) != expected_n or not set(ids) <= set(lookup):
        raise ValueError('Invalid selection.')
    tasks = [lookup[k] for k in ids]
    norm = lambda text: re.sub(r'\s+', ' ', text).strip().casefold()
    german = {(x['objective'], x['expected']) for x in json.loads(de_raw)}
    if (len({(t['difficulty'], t['original_mmlu_index']) for t in tasks}) != expected_n
            or len({norm(t['objective']) for t in tasks}) != expected_n
            or any((t['objective'], t['expected']) in german or t['expected'] not in ('A', 'B', 'C', 'D') for t in tasks)
            or dict(Counter(t['difficulty'] for t in tasks)) != selection['subject_counts']):
        raise ValueError('Screen, uniqueness or subject counts failed.')

    models = p['models']
    names = [m['model'] for m in models]
    installed = request('/api/tags')['models']
    version = request('/api/version')['version']
    shows, identities = {}, {}
    if len(names) != 4 or len(set(names)) != 4:
        raise ValueError('Invalid model list.')
    for model in models:
        name = model['model']
        found = [x for x in installed if x['name'] == name]
        show = request('/api/show', {'model': name})
        if (len(found) != 1 or found[0]['digest'] != model['digest']
                or found[0]['details']['quantization_level'] != model['quantization']
                or version != model['runtime_version']
                or 'sha256:' + sha(show['template'].encode()) != model['chat_template']):
            raise ValueError('Model identity or runtime mismatch: ' + name)
        shows[name] = show
        identities[name] = found[0]
    if 'AC Power' not in power():
        raise RuntimeError('Mains power required.')

    block_sizes = selection.get('block_sizes') or [60] * 5
    schedule, offset = [], 0
    for block, size in enumerate(block_sizes):
        shift = block % 4
        for name in names[shift:] + names[:shift]:
            for task in tasks[offset:offset + size]:
                schedule.append({'block': block, 'model': name, 'task_id': task['id']})
        offset += size
    if offset != expected_n:
        raise ValueError('Invalid block sizes.')

    def payload(name, task, debug):
        return {
            'model': name, 'stream': False, 'options': p['generation'], '_debug_render_only': debug,
            'messages': [
                {'role': 'system', 'content': p['system_prompt']},
                {'role': 'user', 'content': task['objective'] + p['user_suffix']},
            ],
        }

    dest.mkdir(parents=True, exist_ok=False)
    snapshot = {
        'protocol': p, 'protocol_sha256': sha(raw), 'selection': selection, 'tasks': tasks,
        'schedule': schedule, 'runtime_version': version, 'model_identity': identities,
        'model_show': shows, 'runner_sha256': sha(Path(__file__).read_bytes()),
        'scorer_sha256': sha((HERE / 'score_phase.py').read_bytes()), 'start_power': power(),
    }
    snap_bytes = (json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n').encode()
    (dest / 'snapshot.json').write_bytes(snap_bytes)
    manifest = {'status': 'preflight', 'created_at': utc(), 'snapshot_sha256': sha(snap_bytes)}

    def save():
        (dest / 'run.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    save()
    with (dest / 'render_checks.jsonl').open('x', encoding='utf-8', buffering=1) as checks:
        for name in names:
            for task in tasks:
                check_deadline()
                rendered = request('/api/chat', payload(name, task, True))['_debug_info']['rendered_template']
                user = task['objective'] + p['user_suffix']
                if not isinstance(rendered, str) or user not in rendered or p['system_prompt'] not in rendered:
                    raise ValueError('System or user prompt missing: ' + name)
                builtin = shows[name].get('system')
                if builtin and builtin in rendered and builtin not in user and builtin not in p['system_prompt']:
                    raise ValueError('Unexpected built-in system: ' + name)
                checks.write(json.dumps({'model': name, 'task_id': task['id'],
                                         'rendered_sha256': sha(rendered.encode()), 'verified': True}) + '\n')
    manifest.update(status='running', render_checks_sha256=sha((dest / 'render_checks.jsonl').read_bytes()))
    save()

    total_rows = expected_n * 4
    with (dest / 'predictions.jsonl').open('x', encoding='utf-8', buffering=1) as out:
        consecutive_errors = 0
        for index, entry in enumerate(schedule):
            check_deadline()
            if index == 0 or entry['block'] != schedule[index - 1]['block'] or entry['model'] != schedule[index - 1]['model']:
                name = entry['model']
                expected = next(m for m in models if m['model'] == name)
                current = [m for m in request('/api/tags')['models'] if m['name'] == name]
                show = request('/api/show', {'model': name})
                if (len(current) != 1 or current[0]['digest'] != expected['digest']
                        or current[0]['details']['quantization_level'] != expected['quantization']
                        or 'sha256:' + sha(show['template'].encode()) != expected['chat_template']
                        or request('/api/version')['version'] != expected['runtime_version']):
                    raise ValueError('Runtime or model changed before block: ' + name)
            if 'AC Power' not in power():
                raise RuntimeError('Mains power lost; run incomplete.')
            if sha((phase_dir / 'protocol.json').read_bytes()) != snapshot['protocol_sha256']:
                raise ValueError('Protocol changed.')
            task = lookup[entry['task_id']]
            start = time.monotonic()
            row = {**entry, 'started_at': utc()}
            try:
                response = request('/api/chat', payload(entry['model'], task, False))
                content = response.get('message', {}).get('content')
                if response.get('done') is not True or not isinstance(content, str):
                    raise ValueError('Invalid response.')
                row.update(status='ok', output_text=content, raw_response=response)
            except Exception as exc:
                row.update(status='error', output_text='', error=type(exc).__name__ + ': ' + str(exc))
            row.update(completed_at=utc(), latency_seconds=time.monotonic() - start)
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            consecutive_errors = consecutive_errors + 1 if row['status'] == 'error' else 0
            if consecutive_errors >= 3:
                raise RuntimeError('Three consecutive backend errors; run incomplete.')
            if (index + 1) % 20 == 0:
                print(f'{index + 1}/{total_rows} respostas concluídas', flush=True)
    manifest.update(status='complete', completed_at=utc(),
                    predictions_sha256=sha((dest / 'predictions.jsonl').read_bytes()), end_power=power())
    save()
    print('Done:', dest, flush=True)


if __name__ == '__main__':
    main()
