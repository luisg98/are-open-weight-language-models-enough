"""Write the four exam tables of the thesis from the checked answers (run analyze.py first).

PTPTCurrent.tex      accuracy by area, and the share of document tasks completed by the same models
PTPTCost.tex         time to first token, latency, output length and generation speed
PTPTOperational.tex  errors, capped and unidentified answers
PTPTDesign.tex       items of the edition by area

    python experiments/rq2_portuguese/national_exams/write_tables.py
"""
from __future__ import annotations

import collections
import statistics

import analyze
import benchmark as bm

TABLES = bm.ROOT / 'thesis_tables'
LABELS = {'amalia_dpo': 'AMALIA 9B DPO', 'eurollm9': 'EuroLLM 9B 2512', 'qwen35_9b': 'Qwen3.5 9B',
          'ministral3_8b': 'Ministral 3 8B', 'nemotron9b': 'Nemotron Nano 9B v2', 'llama31_8b': 'Llama 3.1 8B'}
AREAS = [('maths', 'Mathematics'), ('science', 'Science'), ('pt', 'Portuguese'),
         ('humanities_social', 'Humanities and social sciences')]


def num(n: int) -> str:
    """No separator up to four digits, a thin space from five."""
    return str(n) if n < 10000 else f'{n:,}'.replace(',', r'\,')


def table(columns, header, body, caption, label, colsep=None):
    return '\n'.join([r'\begin{table}[htbp]', r'\centering', r'\singlespacing', r'\small',
                      *([r'\setlength{\tabcolsep}{' + colsep + '}'] if colsep else []),
                      r'\begin{tabular}{@{}' + columns + r'@{}}', r'\toprule', header + r' \\', r'\midrule',
                      *body, r'\bottomrule', r'\end{tabular}', r'\caption{' + caption + '}',
                      r'\label{' + label + '}', r'\end{table}', ''])


def main() -> None:
    items = bm.load_items()
    answers = analyze.load_answers(items)
    models = bm.read(bm.RESULTS / 'analysis.json')['campaign']['models']
    documents = bm.read(bm.ROOT / 'results/document_tasks/analysis.json')['tasks']
    completed = {task: {key: documents[task]['all']['groups']['B']['models'][key]['success']['rate'] for key in LABELS}
                 for task in ('qasper', 'xfund')}
    accuracy, cost, operational = [], [], []
    for key, label in LABELS.items():
        est, rows = models[key], list(answers[key].values())
        if sum(r['correct'] for r in rows) != est['correct']:
            raise SystemExit('analysis.json is older than the answers: run analyze.py first')
        values = [est['accuracy'], *(est['areas'][a]['accuracy'] for a, _ in AREAS), completed['qasper'][key], completed['xfund'][key]]
        accuracy.append(label + ' & ' + ' & '.join(f'{100 * v:.1f}' for v in values) + r' \\')
        operational.append(label + f' & {est["errors"]} & {100 * est["capped"] / len(items):.1f}'
                           f' & {100 * est["unidentified"] / len(items):.1f}' + r' \\')
        # The generation speed divides all output tokens by the summed generation time: a median of
        # per-request rates is too high when answers have two or three tokens.
        finished = [r for r in rows if r.get('eval_duration_ns')]
        ttft = statistics.median(r['first_visible_seconds'] for r in finished if r.get('first_visible_seconds') is not None)
        decode = sum(r['eval_count'] for r in finished) / sum(r['eval_duration_ns'] / 1e9 for r in finished)
        output = statistics.fmean(r['eval_count'] for r in finished)
        cost.append(label + f' & {ttft:.2f} & {est["latency_median_seconds"]:.2f} & {est["latency_p95_seconds"]:.2f}'
                    f' & {output:.1f} & {decode:.1f}' + r' \\')
    design = []
    for area, label in AREAS:
        selected = [i for i in items if bm.AREA_MAP[i['reporting_area']] == area]
        counts = collections.Counter(i['scoring_method'] for i in selected)
        years = f'{min(i["year"] for i in selected)}--{max(i["year"] for i in selected)}'
        design.append(label + f' & {num(len(selected))} & {len({i["group_id"] for i in selected})} & {years} & {num(counts["choice_exact"])}'
                      f' & {num(counts["numeric_exact"])} & {num(counts["short_text_exact"])}' + r' \\')
    products = {
        'PTPTCurrent.tex': table('lccccccc',
            r' & \tblspan{5}{National Exams PT} & \tblspan{2}{Documents} \\' + '\n' + r'\cmidrule(lr){2-6}\cmidrule(l){7-8}' + '\n'
            + r'\rowcolor{tblhead}\textbf{Configuration} &\textbf{Overall} & \textbf{Maths} & \textbf{Science} & \textbf{PT} & \textbf{Hum./Soc.} & \textbf{Qasper} & \textbf{XFUND}',
            accuracy, r'Accuracy (\%) on National Exams PT, each item counting equally, and share (\%) of document tasks completed.',
            'tab:rq2-exams', colsep='4pt'),
        'PTPTCost.tex': table('lccccc',
            r'\textbf{Configuration} & \thsub{TTFT}{median (s)} & \thsub{Latency}{median (s)}'
            r' & \thsub{Latency}{p95 (s)} & \thsub{Output tokens}{mean} & \thsub{Decode rate}{(tok/s)}',
            cost, r'TTFT, end-to-end latency, output length and generation speed on National Exams PT, RTX 5060 Ti.', 'tab:rq2-exam-cost'),
        'PTPTOperational.tex': table('lccc',
            r'\textbf{Configuration} & \textbf{Errors} & \thsub{Capped}{(\%)} & \thsub{Unidentified}{(\%)}',
            operational, r'Operational diagnostics of the six models on National Exams PT.', 'tab:app-ptpt-operational'),
        'PTPTDesign.tex': table('lcccccc',
            r'\textbf{Area} & \textbf{Items} & \thwrap{Exam}{groups} & \textbf{Years} & \thwrap{Multiple}{choice} & \textbf{Numeric} & \thwrap{Short}{answer}',
            design, r'Items of the National Exams PT edition by reporting area.', 'tab:app-exams-design', colsep='5pt')}
    for name, text in products.items():
        (TABLES / name).write_bytes(text.encode('utf-8'))
    print('Wrote', ', '.join(products))


if __name__ == '__main__':
    main()
