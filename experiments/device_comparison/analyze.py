"""Compare the same exam questions across devices, builds and repeated runs.

Each pair answers the 2000 questions of the on-device study. The script checks that every answer belongs to
its item, scores all runs with the reading rule of the phone study, and writes summary.json (paired
differences with exam-group bootstrap intervals, exact McNemar tests, share of identical texts) and the
thesis table DevicePairs2000.tex.

    python experiments/device_comparison/analyze.py
"""
from __future__ import annotations

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rq2_portuguese/national_exams'))
import benchmark as bm  # noqa: E402
import choices  # noqa: E402

RESULTS = bm.ROOT / 'results/device_comparison'
PHONES = bm.ROOT / 'results/rq4_on_device'
DRAWS, SEED = 10_000, 42
PHONE_BUILDS = ['qwen25_15b', 'lfm3_17b', 'lfm25_12b', 'llama32_1b', 'qwen25_3b', 'llama32_3b', 'lfm25_26b']
NAMES = {'qwen25_15b': 'Qwen2.5 1.5B', 'lfm3_17b': 'LFM3-1.7B', 'lfm25_12b': 'LFM2.5 1.2B', 'llama32_1b': 'Llama 3.2 1B',
         'qwen25_3b': 'Qwen2.5 3B', 'llama32_3b': 'Llama 3.2 3B', 'lfm25_26b': 'LFM2.5 2.6B', 'llama31_8b': 'Llama 3.1 8B',
         'qwen25_7b': 'Qwen2.5 7B', 'eurollm9': 'EuroLLM 9B', 'amalia': 'AMALIA 9B'}
LARGE = ['llama31_8b', 'qwen25_7b', 'eurollm9', 'amalia']
Q4, Q8 = '_q4_k_m', '_q8_0'
SMALL_GGUF = ['qwen25_3b' + Q4, 'qwen25_3b' + Q8, 'llama32_3b' + Q4, 'llama32_3b' + Q8]


def name(key: str) -> str:
    for suffix, label in ((Q4, r' Q4\_K\_M'), (Q8, r' Q8\_0')):
        if key.endswith(suffix):
            return NAMES[key.removesuffix(suffix)] + label
    return NAMES[key]


# comparison: [(row label, run A, run B)]; a run is <device>/<build>
COMPARISONS = {
    'iphone_mac_same_mlc_build': [(name(k), f'iphone/{k}', f'mac_mlc/{k}') for k in PHONE_BUILDS],
    'mac_rtx_same_gguf_file': [(name(k), f'mac/{k}', f'rtx/{k}') for k in LARGE + SMALL_GGUF],
    'mlc_gguf_on_the_mac': [(name(k), f'mac_mlc/{k.rsplit("_q", 1)[0]}', f'mac/{k}') for k in SMALL_GGUF],
    'q4_q8_same_computer': [(f'{NAMES[k]}, {label}', f'{device}/{k}{Q4}', f'{device}/{k}{Q8}')
                            for k in ('qwen25_3b', 'llama32_3b') for device, label in (('rtx', 'RTX'), ('mac', 'Mac'))],
    'iphone_mlc_rtx_gguf': [(name(k), f'iphone/{k}', f'rtx/{k}{Q4}') for k in PHONE_BUILDS],
    'rtx_repeat': [(name(k), f'rtx_repeat/{k}', f'rtx/{k}') for k in LARGE],
    'mac_repeat': [(name(k), f'mac_repeat/{k}', f'mac/{k}') for k in LARGE]
                  + [(name(k), f'mac_mlc_repeat/{k}', f'mac_mlc/{k}') for k in PHONE_BUILDS],
}
GROUP_TITLES = {'iphone_mac_same_mlc_build': 'A = IPHONE, B = MAC, SAME MLC BUILD',
                'mac_rtx_same_gguf_file': 'A = MAC, B = RTX, SAME GGUF FILE',
                'mlc_gguf_on_the_mac': 'A = MLC, B = GGUF, BOTH ON THE MAC',
                'q4_q8_same_computer': r'A = Q4\_K\_M, B = Q8\_0, SAME COMPUTER',
                'iphone_mlc_rtx_gguf': 'A = IPHONE (MLC), B = RTX (GGUF)'}


def bootstrap_interval(a: np.ndarray, b: np.ndarray, sample: list) -> list:
    """95% interval of A - B in points, resampling whole exams within the four areas."""
    members, area = {}, {}
    for i, item in enumerate(sample):
        members.setdefault(item['group_id'], []).append(i)
        area[item['group_id']] = bm.AREA_MAP[item['reporting_area']]
    groups = list(members)
    difference = np.array([(a[members[g]] - b[members[g]]).sum() for g in groups])
    size = np.array([len(members[g]) for g in groups])
    strata = {}
    for k, g in enumerate(groups):
        strata.setdefault(area[g], []).append(k)
    rng = np.random.default_rng(SEED)
    total, count = np.zeros(DRAWS), np.zeros(DRAWS)
    for ix in map(np.array, strata.values()):
        pick = ix[rng.integers(0, len(ix), size=(DRAWS, len(ix)))]
        total += difference[pick].sum(axis=1)
        count += size[pick].sum(axis=1)
    return np.percentile(100 * total / count, [2.5, 97.5]).tolist()


def compare(run_a: list, run_b: list, sample: list) -> dict:
    a, b = (np.array([float(r['correct']) for r in run]) for run in (run_a, run_b))
    n, pairs = len(sample), list(zip(run_a, run_b))
    only_a, only_b = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {'n': n, 'accuracy_a': 100 * a.mean(), 'accuracy_b': 100 * b.mean(), 'difference_pp': 100 * (a.mean() - b.mean()),
            'interval_95_pp': bootstrap_interval(a, b, sample), 'only_a_correct': only_a, 'only_b_correct': only_b,
            'mcnemar_p': bm.mcnemar_exact(only_a, only_b), 'same_correctness_pct': 100 * float((a == b).mean()),
            'identical_text_pct': 100 * sum(x['output_text'] == y['output_text'] for x, y in pairs) / n,
            'capped_a': sum(r['done_reason'] == 'length' for r in run_a), 'capped_b': sum(r['done_reason'] == 'length' for r in run_b),
            'errors_a': sum(r['status'] != 'ok' for r in run_a), 'errors_b': sum(r['status'] != 'ok' for r in run_b),
            'visible_reasoning_a': sum('<think>' in r['output_text'] or '</think>' in r['output_text'] for r in run_a),
            'visible_reasoning_b': sum('<think>' in r['output_text'] or '</think>' in r['output_text'] for r in run_b),
            'equal_prompt_tokens': sum(x.get('prompt_tokens') is not None and x.get('prompt_tokens') == y.get('prompt_tokens') for x, y in pairs)}


def fmt(value: float, digits: int, sign: bool = False) -> str:
    rounded = Decimal(repr(round(float(value), 9))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f'{rounded:+}' if sign else str(rounded)


def table(summary: dict) -> str:
    """A longtable, which can break only between two groups (every other row ends in \\*)."""
    lines = [r'\begingroup', r'\singlespacing\footnotesize\setlength{\tabcolsep}{10.67pt}', r'\makeatletter\@intbltrue\makeatother',
             r'\rowcolors{2}{white}{tblzebra}', r'\setlength{\LTpre}{8pt}\setlength{\LTpost}{8pt}',
             r'\begin{longtable}{@{}lrrrrrr@{}}', r'\toprule',
             r'\textbf{Model} & \thsub{A}{(\%)} & \thsub{B}{(\%)} & \thsub{A $-$ B}{pp [95\% CI]} & \thsub{McNemar}{\(p\)} & \thsub{Same}{correctness (\%)} & \thsub{Same}{text (\%)} \\',
             r'\midrule', r'\endhead', r'\bottomrule', r'\endfoot', r'\bottomrule', r'\noalign{\vspace{2pt}}', r'\hiderowcolors',
             r'\multicolumn{7}{@{}p{\linewidth}@{}}{\scriptsize McNemar tests are unadjusted. The four Mac--RTX pairs of 7B to 9B models used an '
             r'8192-token context, the others 4608 tokens. The matched Ollama runs used flash attention and an 8-bit key-value cache on both computers.} \\',
             r'\caption{Paired accuracy on all 2000 exam questions of the phone set.}', r'\label{tab:app-device-pairs}', r'\endlastfoot',
             r'\showrowcolors', r'\noalign{\makeatletter\global\tbl@ncols=7\relax\global\tbl@col\z@\makeatother}']
    for number, (comparison, title) in enumerate(GROUP_TITLES.items()):
        lines += [*([r'\midrule'] if number else []), r'\tblgroup{7}{' + title + r'} \\*']
        for label, a, b in COMPARISONS[comparison]:
            p = summary[comparison][f'{a} - {b}']
            low, high = (fmt(v, 1) for v in p['interval_95_pp'])
            probability = '$<0.001$' if p['mcnemar_p'] < 0.001 else fmt(p['mcnemar_p'], 3)
            lines.append(r'\hspace{0.75em}' + ' & '.join([
                label, fmt(p['accuracy_a'], 1), fmt(p['accuracy_b'], 1),
                f'${fmt(p["difference_pp"], 2, sign=True)}$ $[{low},{high}]$', probability,
                fmt(p['same_correctness_pct'], 1), fmt(p['identical_text_pct'], 1)]) + r' \\*')
    return '\n'.join(lines + [r'\end{longtable}', r'\makeatletter\@intblfalse\makeatother', r'\rowcolors{1}{}{}', r'\endgroup', ''])


def main() -> None:
    by_id = {i['candidate_id']: i for i in bm.load_items()}
    ids = bm.read(PHONES / 'sample.json')['candidate_ids']
    sample = [by_id[c] for c in ids]
    runs = {}

    def load(run: str) -> list:
        if run not in runs:
            device, build = run.split('/')
            path = PHONES / f'runs/{build}.jsonl' if device == 'iphone' else RESULTS / f'runs/{run}.jsonl'
            answers = bm.checked_answers(bm.rows(path), sample, choices.phone_choice, choices.visible_answer)
            runs[run] = [answers[c] for c in ids]
        return runs[run]

    summary = {comparison: {f'{a} - {b}': compare(load(a), load(b), sample) for _, a, b in rows}
               for comparison, rows in COMPARISONS.items()}
    bm.write(RESULTS / 'summary.json', summary)
    (bm.ROOT / 'thesis_tables/DevicePairs2000.tex').write_bytes(table(summary).encode('utf-8'))
    for comparison, pairs in summary.items():
        differences = [p['difference_pp'] for p in pairs.values()]
        print(f'{comparison:26s} {len(pairs):2d} pairs, differences {min(differences):+.2f} to {max(differences):+.2f} points')


if __name__ == '__main__':
    main()
