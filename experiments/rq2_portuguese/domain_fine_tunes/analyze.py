"""Compare four published fine-tunes with their base models on the exam items of their area.

Pairs: Qwen3-8B and Llama 3.1 8B, each with a science fine-tune (MegaScience) and a mathematics fine-tune
(ODA-Math, OpenMath2). Within a pair only the weights differ. The science pairs ran with 512 output tokens.
The mathematics pairs ran with 512 and with 8192, because 512 cut most responses of ODA-Math; the table
reports 8192. Every stored answer is checked against its item and rescored, then the script writes
summary.json and the thesis tables DomainPairs.tex and DomainCap.tex.

    python experiments/rq2_portuguese/domain_fine_tunes/analyze.py
"""
from __future__ import annotations

import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'national_exams'))
import benchmark as bm  # noqa: E402
import choices  # noqa: E402

RESULTS = bm.ROOT / 'results/rq2_portuguese/domain_fine_tunes'
TABLES = bm.ROOT / 'thesis_tables'
SCIENCE, MATHS = {'ciencias_naturais', 'fisica_quimica'}, {'matematica'}
PAIRS = {  # set/family: (base, fine-tune)
    'science_512/qwen3': ('qwen3_8b_base', 'qwen3_8b_megascience'),
    'science_512/llama31': ('llama31_base', 'llama31_megascience'),
    'maths_512/qwen3': ('qwen3_8b_base', 'qwen3_8b_oda_math'),
    'maths_512/llama31': ('llama31_base', 'openmath2_llama31'),
    'maths_8192/qwen3': ('qwen3_8b_base', 'qwen3_8b_oda_math'),
    'maths_8192/llama31': ('llama31_base', 'openmath2_llama31'),
}
REPORTED = {'science_512/qwen3': 512, 'science_512/llama31': 512, 'maths_8192/qwen3': 8192, 'maths_8192/llama31': 8192}
LABELS = {'qwen3_8b_megascience': 'Qwen3-8B-MegaScience', 'llama31_megascience': 'Llama3.1-8B-MegaScience',
          'qwen3_8b_oda_math': 'Qwen3-8B-ODA-Math', 'openmath2_llama31': 'OpenMath2-Llama3.1-8B'}


def load(folder: str, model: str, items: list) -> dict:
    """Checked answers of one run. The base models answered the science items as part of the whole benchmark,
    with the same rendered prompt as the science fine-tunes."""
    if folder == 'science_512' and model.endswith('_base'):
        folder = 'general'
    wanted = {i['candidate_id'] for i in items}
    records = [r for r in bm.rows(RESULTS / f'runs/{folder}/{model}.jsonl') if r['candidate_id'] in wanted]
    return bm.checked_answers(records, items, choices.domain_choice, choices.final_segment)


def cut(answers: dict, positions: dict, cap: int, by_id: dict) -> dict:
    """The answers of the 8192-token run as they stood after ``cap`` tokens."""
    out = dict(answers)
    for cid, ends in positions.items():
        if str(cap) not in ends:
            continue
        end = ends[str(cap)]
        text = choices.final_segment(end if isinstance(end, str) else answers[cid]['output_text'][:end])
        out[cid] = dict(answers[cid], done_reason='length', correct=bm.score(text, by_id[cid], choices.domain_choice),
                        parsed_answer=bm.parsed(text, by_id[cid], choices.domain_choice))
    return out


def compare(base: dict, tuned: dict, items: list) -> dict:
    """Accuracy of both models and the paired difference, fine-tune minus base."""
    result = bm.analyze({'fine_tune': tuned, 'base': base}, items)
    fields = ('accuracy', 'unidentified', 'capped', 'latency_median_seconds')
    contrast = result['contrasts']['base']
    return {**{m: {f: result['models'][m][f] for f in fields} for m in ('base', 'fine_tune')},
            'difference_pp': contrast['difference_pp'], 'interval_95_pp': contrast['paired_group_interval_95_pp']}


def identified_by_both(base: dict, tuned: dict, items: list) -> dict:
    """The same difference on the items that both models answered identifiably."""
    keep = [i for i in items if base[i['candidate_id']]['parsed_answer'] is not None
            and tuned[i['candidate_id']]['parsed_answer'] is not None]
    groups = sorted({i['group_id'] for i in keep})
    size = np.array([sum(i['group_id'] == g for i in keep) for g in groups])
    a, b = (np.array([sum(r[i['candidate_id']]['correct'] for i in keep if i['group_id'] == g) for g in groups])
            for r in (base, tuned))
    sampled = np.random.default_rng(bm.SEED).integers(0, len(groups), (bm.DRAWS, len(groups)))
    diff = (b[sampled].sum(1) - a[sampled].sum(1)) / size[sampled].sum(1)
    return {'items': len(keep), 'base': float(a.sum() / len(keep)), 'fine_tune': float(b.sum() / len(keep)),
            'difference_pp': float(100 * (b.sum() - a.sum()) / len(keep)),
            'interval_95_pp': (100 * np.quantile(diff, [.025, .975])).tolist()}


def campaign_accuracy(answers: dict, by_id: dict) -> float:
    """Accuracy under the reading rule of the six-model campaign."""
    return sum(r['status'] == 'ok' and bm.score(r['output_text'], by_id[c]) for c, r in answers.items()) / len(answers)


def pp(value: float) -> str:
    return f'{value:+.1f}'.replace('-', '$-$')


def table(columns, header, body, caption, label, tabcolsep='5pt', note=None):
    return '\n'.join([r'\begin{table}[htbp]', r'\centering', r'\singlespacing', r'\footnotesize',
                      r'\setlength{\tabcolsep}{' + tabcolsep + '}',
                      r'\begin{tabular}{@{}' + columns + r'@{}}', r'\toprule', header + r' \\', r'\midrule',
                      *body, r'\bottomrule', r'\end{tabular}',
                      *([r'\par\vspace{2pt}', r'\begin{minipage}{\linewidth}\scriptsize', note, r'\end{minipage}'] if note else []),
                      r'\caption{' + caption + '}', r'\label{' + label + '}', r'\end{table}', ''])


def main() -> None:
    everything = bm.load_items()
    subsets = {'science_512': [i for i in everything if i['reporting_area'] in SCIENCE],
               'maths_512': [i for i in everything if i['reporting_area'] in MATHS]}
    subsets['maths_8192'] = subsets['maths_512']
    by_id = {i['candidate_id']: i for i in everything}
    summary = {'general': {}, 'pairs': {}, 'cap_curve': {}}
    for model in ('qwen3_8b_base', 'llama31_base'):
        est = bm.analyze({model: load('general', model, everything)}, everything)['models'][model]
        summary['general'][model] = {f: est[f] for f in ('accuracy', 'interval_95', 'unidentified', 'capped')}

    runs = {}
    for name, (base, tuned) in PAIRS.items():
        folder = name.split('/')[0]
        items = subsets[folder]
        a, b = runs[name] = load(folder, base, items), load(folder, tuned, items)
        rule = campaign_accuracy(a, by_id), campaign_accuracy(b, by_id)
        summary['pairs'][name] = {**compare(a, b, items), 'both_identified': identified_by_both(a, b, items),
                                  'campaign_reading': {'base': rule[0], 'fine_tune': rule[1],
                                                       'difference_pp': 100 * (rule[1] - rule[0])},
                                  'mean_generated_tokens': {m: statistics.mean(r.get('eval_count') or 0 for r in x.values())
                                                            for m, x in (('base', a), ('fine_tune', b))}}

    body, both = [], []
    for name, cap in REPORTED.items():
        e, items = summary['pairs'][name], subsets[name.split('/')[0]]
        low, high = e['interval_95_pp']
        guess = 100 * sum(i['scoring_method'] == 'choice_exact' for i in items) / 4 / len(items)
        unidentified = ' / '.join(f'{100 * e[m]["unidentified"] / len(items):.1f}' for m in ('base', 'fine_tune'))
        body.append(f'{LABELS[PAIRS[name][1]]} & {cap} & {guess:.1f} & {100 * e["base"]["accuracy"]:.1f} & '
                    f'{100 * e["fine_tune"]["accuracy"]:.1f} & {pp(e["difference_pp"])} ({pp(low)} to {pp(high)}) & '
                    f'{unidentified}' + r' \\')
        both.append(e['both_identified'])
    note = ('Guess: multiple-choice letters guessed, other items blank. The bases are not instruction-tuned, and unidentified '
            'answers count as wrong. Post-hoc gains on the items that both models answered identifiably, by row: '
            + ', '.join(f'${b["difference_pp"]:+.1f}$ ({b["items"]}{" items" if b is both[0] else ""})' for b in both) + '.')
    tables = {'DomainPairs.tex': table('lrccccc',
        r'\textbf{Fine-tune} & \thsub{Output cap}{(tokens)} & \textbf{Guess} & \textbf{Base} & \textbf{Fine-tuned} & \thsub{Difference}{(95\% interval)} & \thsub{Unidentified}{base / tuned (\%)}',
        body, r'Accuracy (\%) of four fine-tunes and their base models on the exam items of their area.',
        'tab:ft-domain-pairs', tabcolsep='3pt', note=note)}

    # ODA-Math and its base by output cap: the 512-token run, the 8192-token run cut at each cap, and the whole run.
    positions = bm.read(RESULTS / 'cut_positions.json')
    base, tuned = PAIRS['maths_8192/qwen3']
    items = subsets['maths_8192']
    a, b = runs['maths_8192/qwen3']
    curve = {512: summary['pairs']['maths_512/qwen3']}
    for cap in (1024, 2048, 4096):
        curve[cap] = compare(cut(a, positions[base], cap, by_id), cut(b, positions[tuned], cap, by_id), items)
    curve[8192] = summary['pairs']['maths_8192/qwen3']
    lines = []
    for cap, e in curve.items():
        low, high = e['interval_95_pp']
        summary['cap_curve'][str(cap)] = {'fine_tune': e['fine_tune']['accuracy'], 'base': e['base']['accuracy'],
                                          'fine_tune_capped': e['fine_tune']['capped'], 'difference_pp': e['difference_pp'],
                                          'interval_95_pp': [low, high]}
        lines.append(f'{cap} & {100 * e["fine_tune"]["accuracy"]:.1f} & {100 * e["base"]["accuracy"]:.1f}'
                     f' & {e["fine_tune"]["capped"]} & {pp(e["difference_pp"])} ({pp(low)} to {pp(high)})' + r' \\')
    check = compare(cut(a, positions[base], 512, by_id), cut(b, positions[tuned], 512, by_id), items)
    summary['cap_curve_check_512'] = {
        'cut_from_8192': {m: check[m]['accuracy'] for m in ('fine_tune', 'base')},
        'separate_run': {m: curve[512][m]['accuracy'] for m in ('fine_tune', 'base')}}
    tables['DomainCap.tex'] = table('rcccc',
        r'\thsub{Output cap}{(tokens)} & \textbf{ODA-Math} & \textbf{Base} & \thsub{Capped answers}{ODA-Math} & \thsub{Difference}{(95\% interval)}',
        lines, f'ODA-Math and its base on the {len(items)} mathematics items by output cap (accuracy, \\%).',
        'tab:ft-domain-cap')
    for name, text in tables.items():
        (TABLES / name).write_bytes(text.encode('utf-8'))
    bm.write(RESULTS / 'summary.json', summary)
    for name in REPORTED:
        e = summary['pairs'][name]
        print(f'{name:20s} base {100 * e["base"]["accuracy"]:.1f}%  fine-tune {100 * e["fine_tune"]["accuracy"]:.1f}%  '
              f'difference {e["difference_pp"]:+.1f} [{e["interval_95_pp"][0]:+.1f}, {e["interval_95_pp"][1]:+.1f}]')


if __name__ == '__main__':
    main()
