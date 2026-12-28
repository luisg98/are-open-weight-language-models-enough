"""Execution cost of the four desktop (RTX 5060 Ti) configurations.

Reads the archived per-item records of the desktop quality run
(results/rq1_local_matrix/rtx_matrix_20261206/, 1241 items) and of the
HumanEval+ run with the same configurations (rtx_humaneval_20261228/, 164
items), and summarizes request latency, generated tokens and memory telemetry,
overall (1405 items) and per benchmark.

The desktop records keep the end-to-end latency of each request and its token
counts, but not the runtime's separate prefill and decode durations, so no
decode rate or time to first token can be derived. "Throughput" below is
generated tokens divided by end-to-end latency, prefill included.

Memory comes from the snapshots taken after each request: GPU memory in use
(nvidia-smi, whole card) and system memory in use (total minus free, all
processes). Both are machine-level readings, not per-process ones.

Writes results/rq1_local_matrix/desktop_execution_cost_20261210.json.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'results/rq1_local_matrix/rtx_matrix_20261206'
HUMANEVAL = ROOT / 'results/rq1_local_matrix/rtx_humaneval_20261228'
OUT = ROOT / 'results/rq1_local_matrix/desktop_execution_cost_20261210.json'
MODELS = ['qwen4_35b', 'gemma4_26b', 'eurollm_22b', 'gptoss_20b']
GIB = 1024 ** 3


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    k = 0.95 * (len(ordered) - 1)
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarize(rows: list[dict]) -> dict:
    lat = [float(r['latency_s']) for r in rows]
    # A failed request (one gpt-oss IFEval item, token-repeat abort) keeps its
    # latency but has no token count; it counts as zero generated tokens.
    gen = [int(r.get('generated_tokens', 0)) for r in rows]
    gpu = [r['resources_after']['gpu_used_mib'] for r in rows if isinstance(r.get('resources_after'), dict)]
    ram = [
        (r['resources_after']['total_ram_bytes'] - r['resources_after']['free_ram_bytes']) / GIB
        for r in rows if isinstance(r.get('resources_after'), dict)
    ]
    return {
        'items': len(rows),
        'failed': sum(1 for r in rows if 'generated_tokens' not in r),
        'latency_median_s': round(statistics.median(lat), 2),
        'latency_mean_s': round(statistics.fmean(lat), 2),
        'latency_p95_s': round(p95(lat), 2),
        'generated_tokens_mean': round(statistics.fmean(gen), 1),
        'throughput_tok_s': round(sum(gen) / sum(lat), 1),
        'gpu_used_peak_gib': round(max(gpu) / 1024, 1) if gpu else None,
        'system_ram_used_peak_gib': round(max(ram), 1) if ram else None,
    }


def main() -> None:
    result = {'source': [str(p.relative_to(ROOT)).replace('\\', '/') for p in (RUN, HUMANEVAL)], 'models': {}}
    for key in MODELS:
        config = json.loads((RUN / f'{key}_configuration.json').read_text(encoding='utf-8'))
        rows = [json.loads(line) for folder in (RUN, HUMANEVAL)
                for line in (folder / f'{key}_predictions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        assert len(rows) == 1405, (key, len(rows))
        entry = {
            'model': config['model'], 'think': config.get('think'), 'num_ctx': config.get('num_ctx'),
            'num_predict': config.get('num_predict'), 'overall': summarize(rows), 'by_benchmark': {},
        }
        for bench in sorted({r['benchmark'] for r in rows}):
            entry['by_benchmark'][bench] = summarize([r for r in rows if r['benchmark'] == bench])
        result['models'][key] = entry
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for key, entry in result['models'].items():
        o = entry['overall']
        print(f"{key:12s} med {o['latency_median_s']:6.2f}  mean {o['latency_mean_s']:6.2f}  p95 {o['latency_p95_s']:7.2f}  "
              f"gen {o['generated_tokens_mean']:7.1f}  tput {o['throughput_tok_s']:5.1f}  gpu {o['gpu_used_peak_gib']}  ram {o['system_ram_used_peak_gib']}")
        for bench, s in entry['by_benchmark'].items():
            print(f"    {bench:10s} med {s['latency_median_s']:6.2f}  mean {s['latency_mean_s']:6.2f}  p95 {s['latency_p95_s']:7.2f}  gen {s['generated_tokens_mean']:7.1f}")


if __name__ == '__main__':
    main()
