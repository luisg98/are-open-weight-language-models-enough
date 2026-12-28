"""Resumable, single-request RQ1 evaluation against the local Strata API."""
import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import msvcrt
import os
import platform
import random
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import psutil

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rq1_local_matrix/strata_20261218'
INSTALL = Path(os.environ['LOCALAPPDATA']) / 'Strata-rq1-20261218'
REFERENCE = ROOT / 'results/rq1_local_matrix/qwen4_desktop_20261206'
EXPERIMENT = ROOT / 'experiments/rq1_local_matrix'
os.environ.setdefault('RQ1_CACHE', str(INSTALL / 'rq1-cache'))
sys.path.insert(0, str(EXPERIMENT))
import analyze_matrix as analysis
from rq1.common import CACHE, append, atomic, file_hash, read, rows
from rq1.tasks import load_items, prompt, score

API = 'http://127.0.0.1:8080'
SEED = 42


def now():
    return datetime.now(timezone.utc).isoformat()


def request(url, payload=None, timeout=10):
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    req = Request(url, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def gpu_is_free_of_ollama():
    listening = {connection.laddr.port for connection in psutil.net_connections(kind='tcp')
                 if connection.status == psutil.CONN_LISTEN}
    for port in sorted({11434, 11435} & listening):
        try:
            state = request(f'http://127.0.0.1:{port}/api/ps', timeout=2)
        except URLError as error:
            if getattr(error.reason, 'winerror', None) == 10061:
                continue
            raise RuntimeError(f'Could not verify Ollama at port {port}: {error}') from error
        if state['models']:
            raise RuntimeError(f'Ollama model resident at port {port}; stopping before sending another request')


class MemoryInfo(ctypes.Structure):
    _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]


class Monitor:
    """Sample total GPU memory, system RAM and the owned API process tree at 500 ms."""

    def __init__(self):
        self.nvml = ctypes.WinDLL('nvml.dll')
        self.gpu = ctypes.c_void_p()
        if self.nvml.nvmlInit_v2() or self.nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self.gpu)):
            raise RuntimeError('NVML initialization failed')
        self.server = psutil.Process(int((INSTALL / 'server.pid').read_text()))
        self.stop_event = threading.Event()
        self.samples = []

    def sample(self):
        gpu = MemoryInfo()
        gpu_ok = self.nvml.nvmlDeviceGetMemoryInfo(self.gpu, ctypes.byref(gpu)) == 0
        ram = psutil.virtual_memory()
        rss = private = 0
        try:
            processes = [self.server, *self.server.children(recursive=True)]
            for process in processes:
                try:
                    memory = process.memory_info()
                    rss += memory.rss
                    private += memory.private
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except psutil.NoSuchProcess:
            pass
        self.samples.append({'gpu_used': gpu.used if gpu_ok else None, 'ram_available': ram.available,
                             'ram_used': ram.total - ram.available, 'process_rss': rss, 'process_private': private})

    def sample_loop(self):
        while not self.stop_event.wait(0.5):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = threading.Thread(target=self.sample_loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        self.sample()
        self.nvml.nvmlShutdown()

    def summary(self):
        def maximum(field):
            values = [sample[field] for sample in self.samples if sample[field] is not None]
            return max(values) if values else None
        return {'samples': len(self.samples), 'peak_gpu_used_bytes': maximum('gpu_used'),
                'min_system_ram_available_bytes': min(sample['ram_available'] for sample in self.samples),
                'peak_system_ram_used_bytes': maximum('ram_used'), 'peak_server_tree_rss_bytes': maximum('process_rss'),
                'peak_server_tree_private_bytes': maximum('process_private')}


def text_for(record, item):
    build, context, stop = prompt(record['benchmark'], item)
    kept = record['crop_keep_chars']
    if kept is not None:
        left, right = (kept + 1) // 2, kept // 2
        context = context[:left] + (context[-right:] if right else '')
    text = build(context)
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != record['prompt_sha256'] or stop != record['stop']:
        raise RuntimeError(f"Frozen prompt changed: {record['item_id']}")
    return text


def predict(record, item, model):
    gpu_is_free_of_ollama()
    text = text_for(record, item)
    payload = {'model': model, 'messages': [{'role': 'user', 'content': text}], 'temperature': 0,
               'reasoning_effort': 'high', 'max_tokens': 2048, 'stream': False,
               'top_p': 0.95, 'top_k': 20, 'min_p': 0, 'presence_penalty': 0, 'repetition_penalty': 1}
    if record['stop']:
        payload['stop'] = record['stop']
    error = None
    result = {}
    choice = {}
    usage = {}
    started = now()
    with Monitor() as monitor:
        start = time.perf_counter()
        try:
            result = request(API + '/v1/chat/completions', payload, timeout=1800)
            choice = result['choices'][0]
            usage = result['usage']
            if not isinstance(choice['message'], dict):
                raise ValueError('Missing response message')
        except HTTPError as exc:
            error = f'HTTP {exc.code}: {exc.read().decode("utf-8", errors="replace")}'
        except (URLError, TimeoutError, ValueError, KeyError, IndexError) as exc:
            error = f'{type(exc).__name__}: {exc}'
        elapsed = time.perf_counter() - start
    message = choice.get('message', {})
    response = message.get('content') or ''
    reasoning = message.get('reasoning_content') or ''
    benchmark = record['benchmark']
    scoring = score(benchmark, item, response)
    row = {'model': model, 'benchmark': benchmark, 'item_id': record['item_id'], 'score': 0.0 if error else scoring['score'],
           'cropped': record['crop_keep_chars'] is not None, 'prompt_sha256': record['prompt_sha256'],
           'latency_s': elapsed, 'eval_count': usage.get('completion_tokens'), 'prompt_tokens': usage.get('prompt_tokens'),
           'done_reason': 'error' if error else choice.get('finish_reason'), 'error': error, 'response': response,
           'thinking': reasoning, 'usage': usage, 'timings': result.get('timings'), 'memory': monitor.summary(),
           'started_utc': started, 'finished_utc': now(), 'scorer_details': scoring}
    row['effective_max_tokens'] = min(2048, max(0, 8192 - 8 - row['prompt_tokens'])) if row['prompt_tokens'] is not None else None
    if benchmark == 'gsm8k':
        answer, method = analysis.robust_final_answer(response)
        target = analysis.normalise_number(item['answer'].split('####')[-1].strip())
        row.update(robust=float(not error and answer is not None and answer == target), robust_answer=answer, robust_method=method)
    return row


def committed_rows(path):
    if not path.exists():
        return []
    result = []
    with path.open('rb+') as stream:
        while line := stream.readline():
            offset = stream.tell() - len(line)
            try:
                result.append(json.loads(line))
            except json.JSONDecodeError:
                if stream.read(1):
                    raise RuntimeError(f'Corrupt line in {path} at {offset}')
                # Interrupted append: preserve the fragment for inspection and resume this item.
                (INSTALL / f'{path.name}.partial-tail').write_bytes(line)
                stream.truncate(offset)
                break
            if not line.endswith(b'\n'):
                stream.write(b'\n')
                stream.flush()
                break
    return result


def freeze(records, pilot):
    configuration = read(OUT / 'strata_config.json')
    engine = Path(configuration['exe'])
    build = read(engine.parent / 'BUILD.json')
    component = read(engine.parent / 'engine-component.json')
    data_manifest = read(CACHE / 'datasets.manifest.json')
    frozen_reference = read(REFERENCE / 'benchmark_protocol.json')
    model_hash = file_hash(INSTALL / 'reference/Qwen4-35B-A3B-Q4_K_M.gguf')
    if model_hash != 'daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5':
        raise RuntimeError('Model bytes differ from the original Ollama blob')
    server = psutil.Process(int((INSTALL / 'server.pid').read_text()))
    engine_commands = [child.cmdline() for child in server.children(recursive=True) if child.name().lower() == 'strata.exe']
    repeat = random.Random(SEED).sample(range(len(records)), 50)
    paths = ['rq1/tasks.py', 'rq1/common.py', 'analyze_matrix.py', 'paired_tests_paper_level.py',
             'sources.lock.json']
    result = {'created_utc': now(), 'reference': frozen_reference,
              'reference_sha256': {name: file_hash(REFERENCE / name) for name in ['predictions.jsonl', 'benchmark_protocol.json', 'runs.jsonl']},
              'strata': {'release': '0.2.34', 'release_commit': 'eb6613fa60b2cf8ce565bd240950988ff67baf22',
                         'component': component['version'], 'build': build, 'engine_sha256': file_hash(engine), 'config': configuration,
                         'actual_engine_commands': engine_commands},
              'model': {'original_blob': 'sha256-daea797ee6a0390bb39e5326cc8655400d2adaff038a9ef663991723546af1f5',
                        'sha256': model_hash, 'quantization': 'Q4_K_M',
                        'trunk_sha256': file_hash(INSTALL / 'prepared-q4km/trunk40.gguf'),
                        'expert_profile_sha256': file_hash(INSTALL / 'prepared-q4km/expert-profile.bin'),
                        'pack_sha256': {str(path.relative_to(INSTALL / 'prepared-q4km/pack')): file_hash(path)
                                        for path in sorted((INSTALL / 'prepared-q4km/pack').rglob('*')) if path.is_file()}},
              'request': {'temperature': 0, 'max_tokens': 2048, 'reasoning_effort': 'high', 'context': 8192, 'answer_room': False,
                          'seed_api': None, 'deterministic': True, 'top_p': 0.95, 'top_k': 20, 'min_p': 0,
                          'presence_penalty': 0, 'repetition_penalty': 1, 'stream': False, 'parallel': 1},
              'memory_sampling_interval_s': 0.5, 'timeout_s': 1800,
              'item_manifest_sha256': file_hash(OUT / 'prompt_manifest.json'), 'items': frozen_reference['items'],
              'datasets': {bench: data_manifest['datasets'][bench]['test'] for bench in frozen_reference['items']},
              'scorer_sources_sha256': {relative: file_hash(EXPERIMENT / relative) for relative in paths},
              'upstream_scorers': {relative: spec for relative, spec in data_manifest['artifacts'].items()
                                   if relative.startswith(('upstream\\lm_eval\\lm_eval\\tasks\\gsm8k',
                                                           'upstream\\ifeval\\instruction_following_eval',
                                                           'upstream\\longbench\\LongBench\\metrics.py'))},
              'hardware': {'os': platform.platform(), 'cpu': 'Intel Core i7-14700KF', 'physical_cores': psutil.cpu_count(logical=False),
                           'logical_cores': psutil.cpu_count(), 'ram_bytes': psutil.virtual_memory().total,
                           'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                                          '--format=csv,noheader,nounits'], text=True).strip()},
              'python': sys.version, 'packages': {dist.metadata['Name']: dist.version for dist in importlib.metadata.distributions()},
              'run_code_sha256': {path.name: file_hash(path) for path in sorted(Path(__file__).parent.glob('*.py'))},
              'pilot_sha256': file_hash(OUT / 'pilot_predictions.jsonl'), 'pilot_items': [row['item_id'] for row in pilot],
              'repeat_seed': SEED, 'repeat_items': [{'benchmark': records[i]['benchmark'], 'item_id': records[i]['item_id']} for i in repeat]}
    atomic(OUT / 'protocol.json', result)
    return result


def run_collection(records, items, path, model):
    saved = committed_rows(path)
    done = {(row['benchmark'], row['item_id']) for row in saved}
    expected = {(record['benchmark'], record['item_id']) for record in records}
    if len(done) != len(saved) or not done <= expected:
        raise RuntimeError(f'Duplicate or unexpected items in {path}')
    for record in records:
        key = record['benchmark'], record['item_id']
        if key in done:
            continue
        row = predict(record, items[key[0]][key[1]], model)
        append(path, row)
        saved.append(row)
        print(f'{path.name} {len(saved)}/{len(records)} {key[0]} {key[1]} {row["latency_s"]:.2f}s {row["done_reason"]}', flush=True)
        if row['error']:
            state = request(API + '/v1/models', timeout=10)
            if not any(model_info['status']['value'] == 'loaded' for model_info in state['data']):
                raise RuntimeError('Model is no longer loaded after an error; resume after recovering the server')
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot', 'full', 'repeat'])
    args = parser.parse_args()
    records = read(OUT / 'prompt_manifest.json')
    benches = list(dict.fromkeys(row['benchmark'] for row in records))
    items = {bench: {item['item_id']: item for item in load_items(bench)} for bench in benches}
    models = request(API + '/v1/models')['data']
    model = models[0]['id']
    if model != read(OUT / 'strata_config.json')['model_name']:
        raise RuntimeError(f'Unexpected model: {model}')
    gpu_is_free_of_ollama()
    with (INSTALL / 'runner.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        pilot_records = [next(row for row in records if row['benchmark'] == bench) for bench in benches]
        if args.stage == 'pilot':
            run_collection(pilot_records, items, OUT / 'pilot_predictions.jsonl', model)
            return
        pilot = committed_rows(OUT / 'pilot_predictions.jsonl')
        expected_tokens = {(row['benchmark'], row['item_id']): row['prompt_tokens'] for row in pilot_records}
        if len(pilot) != 4 or any(row['error'] or not row['eval_count'] or row['eval_count'] > 2048 or not row['thinking']
                                  or row['prompt_tokens'] != expected_tokens[row['benchmark'], row['item_id']] for row in pilot):
            raise RuntimeError('Pilot validation has not passed')
        protocol_path = OUT / 'protocol.json'
        protocol = read(protocol_path) if protocol_path.exists() else freeze(records, pilot)
        if protocol['item_manifest_sha256'] != file_hash(OUT / 'prompt_manifest.json') or protocol['strata']['config'] != read(OUT / 'strata_config.json'):
            raise RuntimeError('Configuration changed after freeze')
        if args.stage == 'full':
            run_collection(records, items, OUT / 'predictions.jsonl', model)
            return
        if len(committed_rows(OUT / 'predictions.jsonl')) != len(records):
            raise RuntimeError('Main collection is incomplete')
        index = {(row['benchmark'], row['item_id']): row for row in records}
        repeat = [index[row['benchmark'], row['item_id']] for row in protocol['repeat_items']]
        run_collection(repeat, items, OUT / 'repeat_predictions.jsonl', model)


if __name__ == '__main__':
    main()
