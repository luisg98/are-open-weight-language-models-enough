"""Best-effort sampled RSS for a local Ollama listener and its process tree.

RSS is summed across processes: shared pages can be counted more than once.
It excludes separate GPU accounting and is a sampled maximum, not a true peak.
"""
from __future__ import annotations

import os
import math
import subprocess
import threading
import time
from urllib.parse import urlsplit


def find_ollama_pid(base_url: str) -> tuple[int | None, str | None]:
    parsed = urlsplit(base_url)
    if parsed.scheme != 'http' or parsed.hostname not in {'localhost', '127.0.0.1', '::1'}:
        return None, 'RSS collection requires a direct local HTTP Ollama endpoint.'
    try:
        port = parsed.port or 80
        result = subprocess.run(['lsof', '-nP', f'-iTCP:{port}', '-sTCP:LISTEN', '-Fp'],
                                capture_output=True, text=True, timeout=2, check=False)
        pids = {int(line[1:]) for line in result.stdout.splitlines() if line.startswith('p')}
        if len(pids) != 1:
            return None, 'Cannot identify a unique local listener PID.'
        pid = pids.pop()
        process = subprocess.run(['ps', '-p', str(pid), '-o', 'comm='],
                                 capture_output=True, text=True, timeout=2, check=True)
        if os.path.basename(process.stdout.strip()).lower() != 'ollama':
            return None, 'Listener is not identifiable as an Ollama process; proxy RSS is excluded.'
        return pid, None
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return None, type(exc).__name__ + ': local process discovery unavailable.'


def process_tree_rss(table: str, root_pid: int) -> dict:
    processes = {}
    for line in table.splitlines():
        parts = line.split()
        if len(parts) == 3:
            pid, parent, rss_kib = map(int, parts)
            if rss_kib < 0:
                raise ValueError('Negative RSS sample.')
            processes[pid] = (parent, rss_kib * 1024)
    if root_pid not in processes:
        raise ValueError('Ollama listener disappeared during sampling.')
    selected = {root_pid}
    while True:
        children = {pid for pid, (parent, _) in processes.items() if parent in selected}
        expanded = selected | children
        if expanded == selected:
            break
        selected = expanded
    return {'rss_sum_bytes': sum(processes[pid][1] for pid in selected), 'pids': sorted(selected)}


class ProcessTreeSampler:
    def __init__(self, base_url: str, interval_seconds: float = 0.2):
        if not math.isfinite(interval_seconds) or interval_seconds < 0.05:
            raise ValueError('Sampling interval must be at least 0.05 seconds.')
        self.interval = interval_seconds
        self.root_pid, error = find_ollama_pid(base_url)
        self.errors = [error] if error else []
        self.samples = []
        self.started = None
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()

    def _sample(self):
        try:
            result = subprocess.run(['ps', '-axo', 'pid=,ppid=,rss='],
                                    capture_output=True, text=True, timeout=1, check=True)
            sample = process_tree_rss(result.stdout, self.root_pid)
            sample['elapsed_seconds'] = time.perf_counter() - self.started
            with self._lock:
                self.samples.append(sample)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            error = type(exc).__name__ + ': RSS sample unavailable.'
            with self._lock:
                if error not in self.errors:
                    self.errors.append(error)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def start(self):
        self.started = time.perf_counter()
        if self.root_pid is not None:
            self._sample()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
            if self._thread.is_alive():
                self.errors.append('RSS sampler did not stop within two seconds.')
            else:
                self._sample()
        with self._lock:
            samples = list(self.samples)
            errors = list(self.errors)
        return {'method': 'ps_sampled_listener_process_tree_rss_sum',
                'status': 'partial' if samples and errors else 'ok' if samples else 'unavailable',
                'interval_seconds': self.interval, 'root_pid': self.root_pid,
                'sample_count': len(samples),
                'max_observed_sample_gap_seconds': max(
                    (b['elapsed_seconds'] - a['elapsed_seconds'] for a, b in zip(samples, samples[1:])),
                    default=None),
                'baseline_rss_sum_bytes': samples[0]['rss_sum_bytes'] if samples else None,
                'sampled_max_rss_sum_bytes': max(s['rss_sum_bytes'] for s in samples) if samples else None,
                'samples': samples, 'errors': errors}
