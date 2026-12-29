"""Score the seven on-device runs (2000 exam questions each) and write their two thesis tables.

The questions are a random sample of National Exams PT stratified by area and subject
(results/rq4_on_device/sample.json lists them in the order asked). Writes analysis.json with accuracy,
speed, memory, deadlines, the nine comparisons between builds on the same phone, the latency by prompt
length, and how well the sample represents the 6643 items; then Mobile2000.tex and Mobile2000Format.tex.

    python experiments/rq4_on_device/analyze.py
"""
from __future__ import annotations

import collections
import itertools
import re
import statistics
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rq2_portuguese/national_exams'))
import benchmark as bm  # noqa: E402
import choices  # noqa: E402

RESULTS = bm.ROOT / 'results/rq4_on_device'
TABLES = bm.ROOT / 'thesis_tables'
DRAWS, SEED = 10_000, 42
AREAS = ('humanities_social', 'maths', 'science', 'pt')
DEADLINES = (10, 30)


def percentile(values: list, q: float) -> float:
    values = sorted(values)
    return values[int(round(q * (len(values) - 1)))]


def run_metrics(records: list, items: dict, group_draws, unit, sizes) -> dict:
    n, k = len(records), sum(r['correct'] for r in records)
    capped = [r for r in records if r['done_reason'] == 'length']
    stopped = [r for r in records if r['done_reason'] != 'length']
    latency = [r['latency_seconds'] for r in records]
    visible = [choices.visible_answer(r['output_text']) for r in records]
    boot = 100 * np.bincount(unit, weights=[float(r['correct']) for r in records],
                             minlength=len(sizes))[group_draws].sum(axis=1) / sizes[group_draws].sum(axis=1)
    return {
        'correct': k, 'accuracy': 100 * k / n, 'wilson95': [100 * x for x in bm.wilson(k, n)],
        'exam_group_bootstrap95': [float(v) for v in np.quantile(boot, [0.025, 0.975])],
        'within_deadline': {f'{s}s': {'correct': (c := sum(r['correct'] and r['latency_seconds'] <= s for r in records)),
                                      'accuracy': 100 * c / n} for s in DEADLINES},
        'areas': {a: [sum(r['correct'] for r in records if bm.AREA_MAP[r['reporting_area']] == a),
                      sum(bm.AREA_MAP[r['reporting_area']] == a for r in records)] for a in AREAS},
        'correct_by_type': {t: [sum(r['correct'] for r in records if items[r['candidate_id']]['scoring_method'] == t),
                                sum(items[r['candidate_id']]['scoring_method'] == t for r in records)]
                            for t in ('choice_exact', 'numeric_exact', 'short_text_exact')},
        'first_token_seconds_median': statistics.median(r['first_visible_seconds'] for r in records if r.get('first_visible_seconds') is not None),
        'latency_seconds_median': statistics.median(latency), 'latency_seconds_p90': percentile(latency, 0.9),
        'latency_seconds_p95': statistics.quantiles(latency, n=20, method='inclusive')[-1],
        'decode_tokens_per_second_median': statistics.median(r['decode_tokens_per_second'] for r in records if r.get('decode_tokens_per_second') is not None),
        'memory_gb_median': statistics.median(r['memory_footprint_bytes'] for r in records) / 1e9,
        'output_tokens_median': statistics.median(r['output_tokens'] for r in records),
        'output_tokens_mean': statistics.fmean(r['output_tokens'] for r in records),
        'capped': len(capped), 'capped_correct': sum(r['correct'] for r in capped),
        'shorter': len(stopped), 'shorter_correct': sum(r['correct'] for r in stopped),
        'unidentified': sum(r['parsed_answer'] in (None, '') for r in records),
        'campaign_reading_correct': sum(bm.score(t, items[r['candidate_id']]) for t, r in zip(visible, records)),
        'format_compliant': sum(bm.strict_format(t, items[r['candidate_id']]) for t, r in zip(visible, records)),
        'inference_minutes': sum(latency) / 60}


def by_prompt_length(records: list) -> list:
    """Four equal groups by prompt tokens; different questions fall in each group."""
    ordered = sorted(records, key=lambda r: (r['prompt_tokens'], r['candidate_id']))
    size = len(ordered) // 4
    report = []
    for start in range(0, len(ordered), size):
        group = ordered[start:start + size]

        def median(name):
            return statistics.median(r[name] for r in group)
        report.append({'n': len(group), 'prompt_tokens_min': group[0]['prompt_tokens'],
                       'prompt_tokens_max': group[-1]['prompt_tokens'], 'prompt_tokens_median': median('prompt_tokens'),
                       'first_token_seconds_median': median('first_visible_seconds'),
                       'latency_seconds_median': median('latency_seconds'), 'output_tokens_median': median('output_tokens'),
                       'correct': sum(r['correct'] for r in group), 'capped': sum(r['done_reason'] == 'length' for r in group)})
    return report


def main() -> None:
    everything = bm.load_items()
    by_id = {i['candidate_id']: i for i in everything}
    ids = bm.read(RESULTS / 'sample.json')['candidate_ids']
    sample = [by_id[c] for c in ids]
    builds = bm.read(RESULTS / 'builds.json')
    runs = {}
    for key in builds:
        answers = bm.checked_answers(bm.rows(RESULTS / f'runs/{key}.jsonl'), sample, choices.phone_choice, choices.visible_answer)
        runs[key] = [answers[c] for c in sorted(ids)]
    ordered = sorted(ids)
    groups = sorted({i['group_id'] for i in sample})
    index = {g: k for k, g in enumerate(groups)}
    unit = np.array([index[by_id[c]['group_id']] for c in ordered])
    sizes = np.bincount(unit, minlength=len(groups))
    draws = np.random.default_rng(SEED).integers(len(groups), size=(DRAWS, len(groups)))
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(DRAWS, len(groups)))
    report = {'items': len(ids), 'exam_groups': len(groups),
              'choice_questions': sum(i['scoring_method'] == 'choice_exact' for i in sample),
              'choice_questions_by_area': {a: sum(i['scoring_method'] == 'choice_exact' and bm.AREA_MAP[i['reporting_area']] == a
                                                  for i in sample) for a in AREAS},
              'runs': {key: {'device': builds[key]['device'], **run_metrics(records, by_id, draws, unit, sizes)}
                       for key, records in runs.items()}}

    # Different models are compared only on the same phone: question by question (McNemar) and by whole
    # exam (sign-flip permutation), each with Holm's correction over the nine pairs.
    correct = {key: np.array([float(r['correct']) for r in records]) for key, records in runs.items()}
    pairs = []
    for a, b in itertools.combinations(runs, 2):
        if builds[a]['device'] != builds[b]['device']:
            continue
        x, y = correct[a], correct[b]
        d = np.bincount(unit, weights=x - y, minlength=len(groups))
        pairs.append({'a': a, 'b': b, 'difference': 100 * float((x - y).mean()),
                      'mcnemar_p': bm.mcnemar_exact(int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())),
                      'exam_group_p': float((1 + np.sum(np.abs(signs @ d) >= abs(d.sum()) - 1e-9)) / (1 + DRAWS))})
    for test in ('mcnemar', 'exam_group'):
        for pair, q in zip(pairs, bm.holm([p[test + '_p'] for p in pairs])):
            pair[test + '_holm'] = q
    report['same_phone_pairs'] = pairs

    # The desktop models answered both the sample and the whole edition: how close the two are, raw and
    # with the subjects of the sample reweighted to their share of the edition.
    share = {s: c / len(everything) for s, c in collections.Counter(i['subject'] for i in everything).items()}

    def reweighted(scores: dict) -> float:
        by_subject = collections.defaultdict(list)
        for c in ids:
            by_subject[by_id[c]['subject']].append(scores[c])
        return 100 * sum(share[s] * statistics.fmean(v) for s, v in by_subject.items())

    desktop = {}
    for model in bm.read(bm.RESULTS / 'campaign.json')['models']:
        records = bm.checked_answers(bm.rows(bm.RESULTS / f'runs/{model}.jsonl'), everything)
        scores = {c: int(r['status'] == 'ok' and bm.score(r['output_text'], by_id[c], choices.phone_choice)) for c, r in records.items()}
        whole, part = 100 * statistics.fmean(scores.values()), 100 * statistics.fmean(scores[c] for c in ids)
        desktop[model] = {'edition': whole, 'sample': part, 'sample_minus_edition': part - whole, 'sample_reweighted': reweighted(scores)}
    phones = {key: reweighted({r['candidate_id']: int(r['correct']) for r in records}) for key, records in runs.items()}
    report['representativeness'] = {
        'desktop': desktop, 'phones_reweighted': phones,
        'same_phone_differences': [{'a': p['a'], 'b': p['b'], 'difference': p['difference'],
                                    'reweighted': phones[p['a']] - phones[p['b']]} for p in pairs]}
    report['prompt_length_quarters'] = {key: by_prompt_length(records) for key, records in runs.items()}
    bm.write(RESULTS / 'analysis.json', report)
    for name, text in (('Mobile2000.tex', main_table(report, builds)), ('Mobile2000Format.tex', format_table(report, builds))):
        (TABLES / name).write_bytes(text.encode('utf-8'))
    for key, r in report['runs'].items():
        print(f'{builds[key]["label"]:14s} {builds[key]["device"]:14s} {fmt(r["accuracy"])}%  {fmt(r["latency_seconds_median"])} s')


def fmt(value) -> str:
    return str(Decimal(str(value)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP))


PHONES = (('iPhone 11 Pro', 4), ('iPhone 14 Pro', 6))  # memory in GB
AREA_LABELS = {'maths': 'Mathematics', 'science': 'Science', 'pt': 'Portuguese', 'humanities_social': 'Hum./Soc.'}


def main_table(report: dict, builds: dict) -> str:
    lines = [r'\begin{table}[!htbp]', r'\centering\singlespacing\small', r'\setlength{\tabcolsep}{3pt}',
             r'\begin{tabular}{@{}l>{\hspace{20pt}}c<{\hspace{20pt}}ccccc@{}}', r'\toprule',
             r'\textbf{Build} & \thsub{Accuracy}{(\%)} & \thsub{Latency}{median (s)} & \thsub{TTFT}{median (s)}'
             r' & \thsub{Decode rate}{median (tok/s)} & \thsub{Output}{mean (tok)} & \thsub{Memory}{median (GB)} \\', r'\midrule']
    for number, (phone, memory) in enumerate(PHONES):
        lines += [*([r'\midrule'] if number else []), r'\tblgroup{7}{' + phone.upper() + f', {memory}' + r' GB} \\']
        for key, r in report['runs'].items():
            if r['device'] != phone:
                continue
            half = (r['wilson95'][1] - r['wilson95'][0]) / 2
            lines.append(r'\hspace{0.75em}' + ' & '.join([
                builds[key]['label'], fmt(r['accuracy']) + r' $\pm$ ' + fmt(half), fmt(r['latency_seconds_median']),
                fmt(r['first_token_seconds_median']), fmt(r['decode_tokens_per_second_median']), fmt(r['output_tokens_mean']),
                fmt(r['memory_gb_median'])]) + r' \\')
    return '\n'.join(lines + [
        r'\midrule', r'\tblgroup{7}{BASELINE} \\',
        r'\hspace{0.75em}Random guess$^\dagger$ & ' + fmt(100 * report['choice_questions'] / 4 / report['items']) + r' & & & & & \\',
        r'\bottomrule', r'\end{tabular}', r'\par\vspace{3pt}', r'\begin{minipage}{\linewidth}',
        r'\footnotesize', r'$^\dagger$Expected accuracy when guessing among A--D and leaving other questions unanswered. Accuracy is shown with the rounded 95\% Wilson half-width.',
        r'\end{minipage}', r'\caption{National Exams PT on two iPhones (2000 questions per build).}',
        r'\label{tab:rq4-ondevice}', r'\end{table}', ''])


def format_table(report: dict, builds: dict) -> str:
    """The two scorers, the deadlines, the areas and the answer format, one column per build."""
    keys = [key for phone, _ in PHONES for key, r in report['runs'].items() if r['device'] == phone]
    runs = [report['runs'][key] for key in keys]
    share = 100 / report['items']
    heads = [r'\thwrap{%s}{%s}' % re.fullmatch(r'(.+?)[ -]([\d.]+B)', builds[key]['label']).groups() for key in keys]

    def row(label: str, cells: list, guess: str = '') -> str:
        return ' & '.join([r'\hspace{0.75em}' + label, *cells, guess]) + r' \\'

    areas = []
    for area, label in AREA_LABELS.items():
        size = runs[0]['areas'][area][1]
        areas.append(row(f'{label} ({size})', [fmt(100 * r['areas'][area][0] / size) for r in runs],
                         fmt(25 * report['choice_questions_by_area'][area] / size)))
    return '\n'.join([
        r'\begin{table}[H]', r'\centering\singlespacing\footnotesize\setlength{\tabcolsep}{2.5pt}',
        r'\begin{tabular}{@{}lcccccccc@{}}', r'\toprule',
        r' & \tblspan{4}{iPhone 11 Pro, 4 GB} & \tblspan{3}{iPhone 14 Pro, 6 GB} & \\', r'\cmidrule(lr){2-5}\cmidrule(lr){6-8}',
        r'\rowcolor{tblhead}\textbf{Measure} & ' + ' & '.join(heads) + r' & \thwrap{Random}{guess} \\', r'\midrule',
        r'\tblgroup{9}{ACCURACY (\%)} \\',
        row('Corrected scorer', [fmt(r['accuracy']) for r in runs], fmt(100 * report['choice_questions'] / 4 / report['items'])),
        row('Frozen scorer', [fmt(share * r['campaign_reading_correct']) for r in runs]),
        *(row(f'Within {s} s', [fmt(r['within_deadline'][f'{s}s']['accuracy']) for r in runs]) for s in DEADLINES),
        r'\midrule', r'\tblgroup{9}{ACCURACY BY AREA (\%)} \\', *areas,
        r'\midrule', r'\tblgroup{9}{ANSWERS} \\',
        row(r'Exact format (\%)', [fmt(share * r['format_compliant']) for r in runs]),
        row('Unidentified (items)', [str(r['unidentified']) for r in runs]),
        row(r'Capped (\%)', [fmt(share * r['capped']) for r in runs]),
        row('Latency, p95 (s)', [fmt(r['latency_seconds_p95']) for r in runs]),
        r'\bottomrule', r'\end{tabular}', r'\par\vspace{2pt}', r'\begin{minipage}{\linewidth}\scriptsize',
        r'The corrected scorer, used for the areas and the deadlines too, also accepts explicitly labelled answers. The number of '
        r'questions follows each area. The runs used no prefix caching, and LFM3-1.7B and LFM2.5 2.6B received an empty '
        r'\texttt{<think></think>} prefix.',
        r'\end{minipage}', r'\caption{Scores, areas and answer format on the 2000 phone questions.}',
        r'\label{tab:app-phone-format}', r'\label{tab:app-phone-areas}', r'\end{table}', ''])


if __name__ == '__main__':
    main()
