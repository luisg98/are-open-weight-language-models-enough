"""Recompute laptop GSM8K-dependent summaries from the pinned AI2 verifier."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location('matrix_ai2', HERE / 'analyze_matrix.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
import paired_tests_paper_level as paired  # noqa: E402
from gsm8k_ai2_audit import desktop_path  # noqa: E402

ROOT = HERE.parents[1]
REPORTS = ROOT / 'results/rq1_local_matrix'
SCORES = REPORTS / 'gsm8k_ai2_verifier_20261208.json'
OUT = REPORTS / 'gsm8k_ai2_effects_20261208.json'


def main():
    audit = json.loads(SCORES.read_text(encoding='utf-8'))
    cells = a.load_items()
    for model in a.MODELS:
        lookup = {r['item_id']: r['ai2_score'] for r in audit['laptop'][model]['items']}
        for r in cells[(model, 'gsm8k')]:
            r['score'] = lookup[r['item']]
    matrices = np.array([[100 * a.scores(cells, model, bench).mean() for bench in a.BENCHES]
                         for model in a.MODELS])
    z = (matrices - matrices.mean(axis=0)) / matrices.std(axis=0)
    quality = {m: float(z[i].mean()) for i, m in enumerate(a.MODELS)}
    cost = a.cost(cells, quality)
    budgets = {}
    for model in a.MODELS:
        rows = cells[(model, 'gsm8k')]
        budgets[model] = {str(t): 100 * sum(r['score'] for r in rows if r['latency'] is not None and r['latency'] <= t) / len(rows)
                          for t in (5, 10, 30)}
    vectors = {m: a.scores(cells, m, 'gsm8k') for m in a.MODELS}
    laptop_pairwise = paired.pairwise(vectors, 'gsm8k')
    desktop = {}
    data = {m: [json.loads(s) for s in desktop_path(m).read_text(encoding='utf-8').splitlines() if s]
            for m in ('gptoss_20b', 'gemma4_26b', 'eurollm_22b', 'qwen4_35b')}
    for bench in ('gsm8k', 'longbench_qasper', 'longbench_multinews', 'ifeval'):
        ids = sorted(r['item_id'] for r in data['gptoss_20b'] if r['benchmark'] == bench)
        vectors = {}
        for model, rows in data.items():
            if bench == 'gsm8k':
                lookup = {r['item_id']: r['ai2_score'] for r in audit['desktop'][model]['items']}
            else:
                lookup = {r['item_id']: float(r['score']) for r in rows if r['benchmark'] == bench}
            if set(lookup) != set(ids):
                raise ValueError(f'Items differ for {model}/{bench}')
            vectors[model] = np.array([lookup[i] for i in ids])
        desktop[bench] = paired.pairwise(vectors, bench, paired.paper_groups(ids) if bench == 'longbench_qasper' else None)
    qasper_file = ROOT / 'results/finetuning_qasper/qasper_lfm3_rag_ft_predictions.jsonl'
    qasper = [json.loads(s) for s in qasper_file.read_text(encoding='utf-8').splitlines() if s]
    adapted = {r['item_id']: float(r['score']) for r in qasper if r.get('arm') == 'ft_full'}
    ids = sorted(adapted)
    groups = paired.paper_groups(ids)
    adapted_vector = np.array([adapted[i] for i in ids])
    ft_vs_desktop = {}
    for model, rows in data.items():
        lookup = {r['item_id']: float(r['score']) for r in rows if r['benchmark'] == 'longbench_qasper'}
        if set(lookup) != set(ids):
            raise ValueError(f'Qasper items differ for {model}')
        vector = np.array([lookup[i] for i in ids])
        diff, low, high, p = paired.paper_boot(adapted_vector, vector, groups)
        ft_vs_desktop[model] = {'f1': 100 * float(vector.mean()), 'adapted_minus_model': 100 * diff,
                                'ci95': [100 * low, 100 * high], 'p_unadjusted': p}
    ft_tests = {}
    additional = audit['additional']
    for left, right in (('ft_retention_worked', 'ft_retention'),
                        ('own_base_retention_worked', 'own_base_retention'),
                        ('own_base_retention', 'ft_retention'),
                        ('own_base_retention', 'ft_retention_worked'),
                        # Same worked-answer instruction for both builds.
                        ('own_base_retention_worked', 'ft_retention_worked'),
                        ('ft_q4_retention', 'ft_retention')):
        x = {r['item_id']: r['ai2_score'] for r in additional[left]['items']}
        y = {r['item_id']: r['ai2_score'] for r in additional[right]['items']}
        if set(x) != set(y):
            raise ValueError(f'GSM8K items differ for {left}/{right}')
        ids = sorted(x)
        n01, n10, p = a.mcnemar(np.array([x[i] for i in ids]), np.array([y[i] for i in ids]))
        ft_tests[f'{left}__{right}'] = {'delta_pp': 100 * (sum(x.values()) - sum(y.values())) / len(ids),
                                       'discordant_left': n10, 'discordant_right': n01, 'p': p}
    result = {'source': SCORES.relative_to(ROOT).as_posix(), 'laptop_gsm8k': laptop_pairwise,
              'laptop_gsm8k_within_seconds': budgets, 'laptop_scaling': cost['scaling'],
              'laptop_pareto': cost['pareto'], 'laptop_seconds_per_correct': cost['seconds_per_correct'],
              'desktop': desktop, 'fine_tuning_qasper_vs_desktop': ft_vs_desktop,
              'fine_tuning_gsm8k_tests': ft_tests}
    OUT.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('Saved', OUT)
    print('Laptop top GSM8K tier', laptop_pairwise['tiers'][0])
    print('Laptop R2 total/active', cost['scaling']['total']['r2'], cost['scaling']['active']['r2'])
    print('Laptop Pareto', cost['pareto'])
    for b, value in desktop.items():
        print('Desktop', b, value['means'], 'tiers', value['tiers'])


if __name__ == '__main__':
    main()
