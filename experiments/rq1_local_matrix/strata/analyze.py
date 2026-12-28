"""Compare paired responses with the archived RQ1 analysis methods."""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rq1_local_matrix/strata_20261218'
REFERENCE = ROOT / 'results/rq1_local_matrix/qwen4_desktop_20261206'
sys.path.insert(0, str(ROOT / 'experiments/rq1_local_matrix'))  # shared scorers and tests
import analyze_matrix as original
import paired_tests_paper_level as paired


def load(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def indexed(rows):
    data = {(row['benchmark'], row['item_id']): row for row in rows}
    if len(data) != len(rows):
        raise ValueError('Duplicate items')
    return data


def summary(rows, score_key):
    return {'n': len(rows), 'score': 100 * statistics.mean(row[score_key] for row in rows),
            'median_s': statistics.median(row['latency_s'] for row in rows),
            'p95_s': float(np.quantile([row['latency_s'] for row in rows], 0.95)),
            'latency_total_s': sum(row['latency_s'] for row in rows),
            'errors': sum(bool(row['error']) for row in rows),
            'length': sum(row['done_reason'] == 'length' for row in rows),
            'stop_reasons': dict(Counter(row['done_reason'] for row in rows))}


def compare(bench, ids, reference, strata, score_key='score'):
    ref_rows = [reference[bench, item] for item in ids]
    new_rows = [strata[bench, item] for item in ids]
    x = np.array([row[score_key] for row in new_rows])
    y = np.array([row[score_key] for row in ref_rows])
    delta, low, high, p_boot = (paired.paper_boot(x, y, paired.paper_groups(ids)) if bench == 'longbench_qasper'
                                else original.paired_boot(x, y))
    binary = bench in original.BINARY
    p = original.mcnemar(x, y)[2] if binary else p_boot
    discordance = [{'item_id': item, 'ollama': float(y[i]), 'strata': float(x[i]), 'delta': float(x[i] - y[i])}
                   for i, item in enumerate(ids) if x[i] != y[i]]
    return {'ollama': summary(ref_rows, score_key), 'strata': summary(new_rows, score_key),
            'delta_pp': 100 * delta, 'ci95_pp': [100 * low, 100 * high], 'p': p,
            'p_method': 'exact McNemar' if binary else ('paper bootstrap' if bench == 'longbench_qasper' else 'paired bootstrap'),
            'ci_method': 'paper bootstrap' if bench == 'longbench_qasper' else 'paired bootstrap',
            'strata_better': int((x > y).sum()), 'ollama_better': int((x < y).sum()), 'equal': int((x == y).sum()),
            'discordant_items': discordance, 'median_paired_latency_delta_s': statistics.median(
                new['latency_s'] - old['latency_s'] for old, new in zip(ref_rows, new_rows)),
            'prompt_tokens_missing': [item for item, new in zip(ids, new_rows) if new['prompt_tokens'] is None],
            'prompt_tokens_different': [item for item, old, new in zip(ids, ref_rows, new_rows)
                                        if new['prompt_tokens'] is not None and old['prompt_tokens'] != new['prompt_tokens']]}


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    reference = indexed(load(REFERENCE / 'predictions.jsonl'))
    strata = indexed(load(OUT / 'predictions.jsonl'))
    repeat = indexed(load(OUT / 'repeat_predictions.jsonl'))
    expected = {(bench, item) for bench, ids in protocol['items'].items() for item in ids}
    repeated = {(row['benchmark'], row['item_id']) for row in protocol['repeat_items']}
    if set(reference) != expected or set(strata) != expected or set(repeat) != repeated or len(repeat) != 50:
        raise ValueError('Incomplete paired experiment or repetition sample')
    results = {bench: compare(bench, sorted(ids), reference, strata) for bench, ids in protocol['items'].items()}
    results['gsm8k_robust'] = compare('gsm8k', sorted(protocol['items']['gsm8k']), reference, strata, 'robust')
    failures = [{'engine': engine, 'benchmark': key[0], 'item_id': key[1], 'error': row['error'], 'done_reason': row['done_reason']}
                for engine, data in [('Ollama', reference), ('Strata', strata), ('Strata repetition', repeat)]
                for key, row in data.items() if row['error'] or row['done_reason'] == 'length']
    repetitions = [{'benchmark': key[0], 'item_id': key[1],
                    'valid': not repeat[key]['error'] and not strata[key]['error'],
                    'response_equal': repeat[key]['response'] == strata[key]['response'],
                    'thinking_equal': repeat[key]['thinking'] == strata[key]['thinking']}
                   for key in sorted(repeat)]
    # Strata refuses a request that leaves fewer than 1024 tokens for the answer; these count as failures above.
    answered = [key for key in reference if not reference[key]['error'] and not strata[key]['error']]
    seconds = {name: {'ollama': sum(reference[key]['latency_s'] for key in keys), 'strata': sum(strata[key]['latency_s'] for key in keys)}
               for name, keys in (('all_requests', list(reference)), ('answered_by_both', answered))}
    latency = {name: {**total, 'speedup': total['ollama'] / total['strata']} for name, total in seconds.items()}
    latency['answered_by_both']['pairs'] = len(answered)
    report = {'benchmarks': results, 'latency_s': latency, 'failures_and_caps': failures, 'repeat_items': repetitions,
              'repeat_valid': sum(row['valid'] for row in repetitions),
              'repeat_final_equal': sum(row['valid'] and row['response_equal'] for row in repetitions),
              'repeat_complete_equal': sum(row['valid'] and row['response_equal'] and row['thinking_equal'] for row in repetitions)}
    (OUT / 'analysis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for bench, result in results.items():
        low, high = result['ci95_pp']
        print(f"{bench:20} Ollama {result['ollama']['score']:.2f}  Strata {result['strata']['score']:.2f}  "
              f"difference {result['delta_pp']:+.2f} [{low:+.2f}, {high:+.2f}]  p {result['p']:.4g} ({result['p_method']})")
    print(f"Total latency: {latency['all_requests']['speedup']:.2f} times faster with Strata, {latency['answered_by_both']['speedup']:.2f} on the {len(answered)} pairs answered by both")
    print(f"Repeated items: {report['repeat_final_equal']}/50 equal answers")


if __name__ == '__main__':
    main()
