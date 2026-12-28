"""Small Ollama client for the exam runs: one streamed request at a time, model fully on the GPU."""
from __future__ import annotations

import json
import os
import time
from urllib.request import Request, urlopen

URL = os.environ.get('OLLAMA_HOST_URL', 'http://127.0.0.1:11434')


def api(path: str, payload: dict | None = None, timeout: float = 240) -> dict:
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    with urlopen(Request(URL + path, data=data, headers={'Content-Type': 'application/json'}), timeout=timeout) as response:
        return json.load(response)


def installed(tag: str, digest: str | None = None) -> str:
    """Digest of an installed model; stops if it is missing or is not the build of the study."""
    found = {m['name']: m['digest'] for m in api('/api/tags')['models']}
    if tag not in found:
        raise SystemExit(f'{tag} is not installed: ollama pull {tag}')
    if digest and found[tag] != digest:
        raise SystemExit(f'{tag}: digest {found[tag]} differs from the build of the study, {digest}')
    return found[tag]


def warm(tag: str, options: dict, think: bool | None = None) -> None:
    if api('/api/ps')['models']:
        raise SystemExit('Another model is loaded in Ollama; stop it first')
    request = {'model': tag, 'prompt': 'OK', 'stream': False, 'keep_alive': '5m', 'options': dict(options, num_predict=1)}
    if think is not None:
        request['think'] = think
    api('/api/generate', request)
    loaded = next((m for m in api('/api/ps')['models'] if m['name'] == tag), {})
    if loaded.get('context_length', 0) < options['num_ctx'] or loaded.get('size_vram', 0) < loaded.get('size', 1):
        release(tag)
        raise SystemExit(f'{tag}: the model and its context do not fit on the GPU')


def release(tag: str) -> None:
    api('/api/generate', {'model': tag, 'stream': False, 'keep_alive': 0})


def rendered_prompt(request: dict) -> str:
    """The text Ollama builds from the system and user messages with the model's template."""
    return api('/api/generate', {**request, 'stream': False, '_debug_render_only': True})['_debug_info']['rendered_template']


def answer(request: dict, keep_repeats: bool = False) -> dict:
    """One streamed response with its timings. Failures are returned as status 'error' and later score as wrong.

    With ``keep_repeats`` the text produced before Ollama's token-repeat abort is kept and scored."""
    started, first, output, thinking, last = time.monotonic(), None, [], [], None
    data = json.dumps({**request, 'stream': True, 'keep_alive': '5m', 'truncate': False, 'shift': False}).encode('utf-8')
    try:
        with urlopen(Request(URL + '/api/generate', data=data, headers={'Content-Type': 'application/json'}), timeout=240) as response:
            for line in response:
                if not line.strip():
                    continue
                frame = json.loads(line)
                if frame.get('error'):
                    if keep_repeats and 'token repeat limit' in frame['error']:
                        last = {'done_reason': 'repeat_limit'}
                        break
                    raise RuntimeError(frame['error'])
                if frame.get('response'):
                    output.append(frame['response'])
                    first = first if first is not None else time.monotonic() - started
                if frame.get('thinking'):
                    thinking.append(frame['thinking'])
                if frame.get('done'):
                    last = frame
        if last is None:
            raise RuntimeError('the response ended without its final frame')
    except Exception as error:  # noqa: BLE001 (recorded with the answer)
        return {'status': 'error', 'error': repr(error), 'output_text': '', 'latency_seconds': time.monotonic() - started}
    return {'status': 'ok', 'output_text': ''.join(output), **({'thinking_text': ''.join(thinking)} if thinking else {}),
            'latency_seconds': time.monotonic() - started, 'first_visible_seconds': first,
            'prompt_tokens': last.get('prompt_eval_count'), 'output_tokens': last.get('eval_count'),
            'eval_duration_ns': last.get('eval_duration'), 'done_reason': last.get('done_reason')}


def run(path, items: list, tag: str, options: dict, request_for, score_row, think: bool | None = None,
        keep_repeats: bool = False, check=None) -> list:
    """Answer the items not yet in ``path`` (JSON lines), one at a time; stops after three errors in a row.

    ``check`` is called once, after the model is loaded and before the first answer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    seen, errors = {r['candidate_id'] for r in done}, 0
    todo = [i for i in items if i['candidate_id'] not in seen]
    if todo:
        warm(tag, options, think)
    try:
        if todo and check:
            check()
        for n, item in enumerate(todo, 1):
            row = score_row(item, answer(request_for(item), keep_repeats))
            with path.open('a', encoding='utf-8', newline='\n') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            done.append(row)
            errors = errors + 1 if row['status'] != 'ok' else 0
            if errors == 3:
                raise SystemExit('Three errors in a row: ' + row['error'])
            if n % 100 == 0 or n == len(todo):
                print(f'{tag}: {n}/{len(todo)}', flush=True)
    finally:
        if todo:
            release(tag)
    return done


def report(new: list, archived: list) -> None:
    """Accuracy of the new answers against the archived ones on the same items."""
    old = {r['candidate_id']: r for r in archived}
    pairs = [(r, old[r['candidate_id']]) for r in new]
    n = len(pairs)
    print(f'{n} items: new {100 * sum(a["correct"] for a, _ in pairs) / n:.1f}%, archived {100 * sum(b["correct"] for _, b in pairs) / n:.1f}%, '
          f'same correctness {100 * sum(a["correct"] == b["correct"] for a, b in pairs) / n:.1f}%, '
          f'same text {100 * sum(a["output_text"] == b["output_text"] for a, b in pairs) / n:.1f}%')
