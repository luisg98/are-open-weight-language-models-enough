"""Desktop benchmark run: context probe, reasoning-effort calibration, then the four frozen item sets.

For each model, probes the largest context that loads with a memory reserve, calibrates the available
reasoning levels on 12 held-out GSM8K questions, and answers the item sets of the laptop matrix.
Calibration is exploratory and does not establish a globally optimal setting. HumanEval+ is run
separately (desktop_humaneval.py). Needs Windows, an NVIDIA GPU, Ollama and the benchmark item sets
(prepare_benchmarks.py). Runs resume from the journals already written.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from rq1.tasks import load_items, prompt, score  # noqa: E402

spec = importlib.util.spec_from_file_location('rq1_matrix', HERE / 'analyze_matrix.py')
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)

OUT = ROOT / 'results/rq1_local_matrix/rtx_matrix_20261206'
ORIGINAL = ROOT / 'results/rq1_local_matrix/matrix_parent_v2_protocol.json'
HOST = 'http://127.0.0.1:11435'
OTHER = 'http://127.0.0.1:11434'
BENCHES = ('gsm8k', 'longbench_qasper', 'longbench_multinews', 'ifeval')
MODELS = (
    ('gptoss_20b', 'gpt-oss:20b', ('low', 'medium', 'high')),
    ('gemma4_26b', 'hf.co/bartowski/google_gemma-4-26B-A4B-it-GGUF:IQ4_XS', (False,)),
    ('eurollm_22b', 'hf.co/bartowski/utter-project_EuroLLM-22B-Instruct-2512-GGUF:Q4_K_M', (False,)),
    ('qwen4_35b', 'qwen4:35b-a3b-q4_K_M', ('low', 'high', 'xhigh')),
)
MIN_FREE_BYTES = 2 * 1024**3
MAX_FREE_FALLBACK = 1024**3


def now():
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(f'[{now()}] {message}', flush=True)


def append(path, value):
    with path.open('a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')
        f.flush()


def records(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def api(host, route, payload=None, timeout=30):
    body = None if payload is None else json.dumps(payload).encode('utf-8')
    request = Request(host + route, data=body, headers={'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        try:
            return json.loads(exc.read().decode('utf-8'))
        except Exception:
            return {'error': f'HTTP {exc.code}'}


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def resources():
    memory = MEMORYSTATUSEX()
    memory.dwLength = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError('GlobalMemoryStatusEx failed')
    result = {'free_ram_bytes': memory.ullAvailPhys, 'total_ram_bytes': memory.ullTotalPhys}
    cmd = ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
           '--format=csv,noheader,nounits']
    values = subprocess.check_output(cmd, text=True, timeout=20).strip().splitlines()[0].split(',')
    result.update(gpu_used_mib=int(values[0].strip()), gpu_total_mib=int(values[1].strip()),
                  gpu_util_percent=int(values[2].strip()))
    return result


def wait_other_idle():
    while True:
        try:
            ps = api(OTHER, '/api/ps')
            if not ps.get('models') and not ps.get('error'):
                return
            log('Other Ollama server has a model loaded; waiting without unloading it.')
        except Exception as exc:
            log(f'Other Ollama server unavailable; waiting: {exc}')
        time.sleep(60)


def release(model):
    api(HOST, '/api/generate', {'model': model, 'keep_alive': 0, 'stream': False}, 120)
    time.sleep(2)


def model_limits(model):
    data = api(HOST, '/api/show', {'model': model}, 30)
    info = data.get('model_info', {})
    lengths = [int(v) for k, v in info.items() if k.endswith('.context_length') and isinstance(v, int)]
    if not lengths:
        raise RuntimeError(f'No model context metadata for {model}')
    return max(lengths)


def context_candidates(native):
    """Double to the model's declared limit; never assume loading proves full-context stability."""
    values = []
    n = min(8192, native)
    while n < native:
        values.append(n)
        n *= 2
    values.append(native)
    return sorted(set(values))


def probe_context(key, model, probe_mode):
    path = OUT / f'{key}_context_probes.jsonl'
    native = model_limits(model)
    selected = None
    for ctx in context_candidates(native):
        wait_other_idle()
        # Reloading avoids treating an older, smaller allocation as the probe result.
        release(model)
        before = resources()
        if before['free_ram_bytes'] < MIN_FREE_BYTES:
            log(f'{key}: stopping context probes; low free RAM before load.')
            break
        try:
            data = api(HOST, '/api/generate', {'model': model, 'prompt': 'Reply with OK.',
                       'think': probe_mode, 'stream': False, 'keep_alive': '10m',
                       'options': {'num_ctx': ctx, 'num_predict': 8, 'temperature': 0}}, 1800)
            after = resources()
            resident = next((x for x in api(HOST, '/api/ps').get('models', [])
                             if x.get('name') == model), {})
            actual = resident.get('context_length')
            ok = not data.get('error') and actual is not None and actual >= ctx
            row = {'model': model, 'requested': ctx, 'actual': actual, 'ok': ok,
                   'error': data.get('error'), 'before': before, 'after': after,
                   'size': resident.get('size'), 'size_vram': resident.get('size_vram'), 'at': now()}
            append(path, row)
            log(f'{key}: context probe requested={ctx}, actual={actual}, ok={ok}, free RAM={after["free_ram_bytes"] / 1024**3:.1f} GiB.')
            if not ok:
                break
            if after['free_ram_bytes'] < MAX_FREE_FALLBACK:
                break
            selected = ctx
            if after['free_ram_bytes'] < MIN_FREE_BYTES:
                break
        except Exception as exc:
            append(path, {'model': model, 'requested': ctx, 'ok': False, 'error': str(exc), 'at': now()})
            log(f'{key}: context probe failed: {exc}')
            break
    release(model)
    if selected is None:
        raise RuntimeError(f'{key}: no context probe met the available-memory guard')
    return selected


def generate(model, text, think, context, cap, stop=None):
    wait_other_idle()
    options = {'temperature': 0, 'seed': 42, 'num_ctx': context, 'num_predict': cap}
    if stop:
        options['stop'] = stop
    started = time.monotonic()
    data = api(HOST, '/api/generate', {'model': model, 'prompt': text, 'think': think,
               'stream': False, 'truncate': False, 'shift': False,
               'keep_alive': '10m', 'options': options}, 3600)
    return data, time.monotonic() - started


def calibrate(key, model, modes, context, cap, chosen):
    if len(modes) == 1:
        return modes[0], []
    items = {x['item_id']: x for x in load_items('gsm8k')}
    pool = sorted(set(items) - set(chosen['gsm8k']))
    sample = sorted(random.Random(20261206).sample(pool, 12))
    path = OUT / f'{key}_calibration.jsonl'
    rows = records(path)
    done = {(str(r['think']), r['item_id']) for r in rows}
    for mode in modes:
        for item_id in sample:
            if (str(mode), item_id) in done:
                continue
            item = items[item_id]
            fn, text, stop = prompt('gsm8k', item)
            data, elapsed = generate(model, fn(text), mode, context, cap, stop)
            if data.get('error'):
                raise RuntimeError(f'{key} calibration failed: {data["error"]}')
            answer, method = analysis.robust_final_answer(data.get('response', ''))
            target = analysis.normalise_number(item['answer'].split('####')[-1].strip())
            row = {'model': model, 'think': mode, 'item_id': item_id, 'response': data.get('response', ''),
                   'thinking': data.get('thinking', ''), 'correct': int(answer is not None and answer == target),
                   'answer_method': method, 'done_reason': data.get('done_reason'), 'elapsed_s': elapsed,
                   'prompt_tokens': data.get('prompt_eval_count'), 'generated_tokens': data.get('eval_count'), 'at': now()}
            append(path, row)
            rows.append(row)
            log(f'{key}: calibration {mode} {sum(r["think"] == mode for r in rows)}/{len(sample)}')
    summary = []
    for mode in modes:
        group = [r for r in rows if r['think'] == mode and r['item_id'] in sample]
        if len(group) != len(sample):
            raise RuntimeError(f'{key}: calibration missing or duplicated records')
        summary.append({'think': mode, 'correct': sum(r['correct'] for r in group),
                        'capped': sum(r['done_reason'] == 'length' for r in group),
                        'mean_seconds': statistics.mean(r['elapsed_s'] for r in group)})
    winner = max(summary, key=lambda x: (x['correct'], -x['capped'], -x['mean_seconds']))
    return winner['think'], summary


def run_model(key, model, modes, frozen_items):
    tags = {x['name']: x['digest'] for x in api(HOST, '/api/tags').get('models', [])}
    if model not in tags:
        raise RuntimeError(f'{model} is missing from Ollama')
    config_path = OUT / f'{key}_configuration.json'
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding='utf-8'))
        if config['digest'] != tags[model]:
            raise RuntimeError(f'{key}: model digest changed')
    else:
        context = probe_context(key, model, modes[0])
        # Actual generation is still bounded by the space left after the prompt.
        cap = min(16384, max(4096, 3 * context // 4))
        think, calibration = calibrate(key, model, modes, context, cap, frozen_items)
        config = {'model_key': key, 'model': model, 'digest': tags[model],
                  'runtime': api(HOST, '/api/version').get('version'), 'num_ctx': context,
                  'num_predict': cap, 'think': think, 'temperature': 0, 'seed': 42,
                  'calibration': calibration, 'calibration_scope': '12 held-out GSM8K items only; not a global optimum',
                  'context_scope': 'largest tested load with memory reserve; full-context stress not established',
                  'original_protocol_sha256': hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(), 'created_utc': now()}
        config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    log(f'{key}: frozen configuration context={config["num_ctx"]}, cap={config["num_predict"]}, think={config["think"]}.')
    path = OUT / f'{key}_predictions.jsonl'
    done = {(r['benchmark'], r['item_id']) for r in records(path)}
    for bench in BENCHES:
        byid = {x['item_id']: x for x in load_items(bench)}
        for item_id in frozen_items[bench]:
            if (bench, item_id) in done:
                continue
            item = byid[item_id]
            fn, text, stop = prompt(bench, item)
            before = resources()
            data, elapsed = generate(model, fn(text), config['think'], config['num_ctx'], config['num_predict'], stop)
            if data.get('error'):
                append(OUT / 'errors.jsonl', {'model_key': key, 'benchmark': bench, 'item_id': item_id,
                                              'error': data['error'], 'at': now()})
                error = str(data['error']).lower()
                if 'context' not in error and 'token' not in error:
                    raise RuntimeError(f'{key}/{bench}/{item_id}: {data["error"]}')
                row = {'model_key': key, 'benchmark': bench, 'item_id': item_id, 'response': '',
                       'thinking': '', 'score': 0.0, 'done_reason': 'error', 'error': data['error'],
                       'latency_s': elapsed, 'resources_before': before, 'resources_after': resources(), 'at': now()}
                if bench == 'gsm8k':
                    row.update(robust=0, robust_method='request_error')
                append(path, row)
                done.add((bench, item_id))
                continue
            response = data.get('response', '') or ''
            metrics = score(bench, item, response)
            row = {'model_key': key, 'benchmark': bench, 'item_id': item_id, 'response': response,
                   'thinking': data.get('thinking', '') or '', 'score': metrics['score'],
                   'done_reason': data.get('done_reason'), 'prompt_tokens': data.get('prompt_eval_count'),
                   'generated_tokens': data.get('eval_count'), 'latency_s': elapsed,
                   'resources_before': before, 'resources_after': resources(), 'at': now()}
            if bench == 'gsm8k':
                final, method = analysis.robust_final_answer(response)
                target = analysis.normalise_number(item['answer'].split('####')[-1].strip())
                row.update(robust=int(final is not None and final == target), robust_method=method)
            append(path, row)
            done.add((bench, item_id))
            if len(done) % 25 == 0:
                log(f'{key}: {len(done)}/1241 records')
    release(model)
    log(f'{key}: all four benchmark cells complete.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    protocol = json.loads(ORIGINAL.read_text(encoding='utf-8'))
    chosen = {b: protocol['items'][b]['ids'] for b in BENCHES}
    if [len(chosen[b]) for b in BENCHES] != [300, 200, 200, 541]:
        raise RuntimeError('Unexpected frozen item counts')
    for bench in BENCHES:
        available = {x['item_id'] for x in load_items(bench)}
        if not set(chosen[bench]) <= available:
            raise RuntimeError(f'{bench}: archived item missing')
    if args.preflight:
        print('Preflight: frozen datasets and item identities verified; no model calls.')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        wait_other_idle()
        for key, model, modes in MODELS:
            try:
                run_model(key, model, modes, chosen)
            except Exception as exc:
                append(OUT / 'errors.jsonl', {'model_key': key, 'error': str(exc), 'at': now()})
                log(f'{key}: stopped due to error: {exc}; continuing with next model.')
                try:
                    release(model)
                except Exception:
                    pass
        log('Campaign finished. Check per-model journals for complete cells and errors before reporting.')
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
