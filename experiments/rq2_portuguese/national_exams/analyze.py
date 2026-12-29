"""Score and compare the six 9B-class models on National Exams PT (6643 items).

Checks that every stored answer belongs to the published question and reproduces its score, then writes
analysis.json: accuracy by area, paired differences from AMALIA with exam-group bootstrap intervals and tests, the
sensitivity analyses, the exams of 2026 against the earlier ones, and the effect of accepting explicit
answer labels.

    python experiments/rq2_portuguese/national_exams/analyze.py
"""
from __future__ import annotations

import collections
import json

import numpy as np

import benchmark as bm
import choices


def estimate(subset: list, answers: dict, equal_area: bool = False) -> dict:
    """Accuracies and differences from AMALIA on a subset; equal_area averages the four area accuracies."""
    keys, groups, sizes, strata = bm.exam_groups(subset)
    rng = np.random.default_rng(bm.SEED)
    sampled = [rng.choice(ix, size=(bm.DRAWS, len(ix)), replace=True) for ix in strata.values()]
    wins = {m: np.array([sum(float(a[c]['correct']) for c in groups[g]) for g in keys]) for m, a in answers.items()}
    if equal_area:
        denominators = [sizes[ix].sum(axis=1) for ix in sampled]
        accuracy = {m: 100 * np.mean([w[ix].sum() / sizes[ix].sum() for ix in strata.values()]) for m, w in wins.items()}
        boot = {m: 100 * np.mean([w[ix].sum(axis=1) / d for ix, d in zip(sampled, denominators)], axis=0)
                for m, w in wins.items()}
    else:
        pooled = np.concatenate(sampled, axis=1)
        denominator = sizes[pooled].sum(axis=1)
        accuracy = {m: 100 * w.sum() / sizes.sum() for m, w in wins.items()}
        boot = {m: 100 * w[pooled].sum(axis=1) / denominator for m, w in wins.items()}
    first = 'amalia_dpo'
    return {'items': int(sizes.sum()), 'groups': len(keys),
            'accuracy': {m: round(float(v), 2) for m, v in accuracy.items()},
            'order': sorted(answers, key=lambda m: -accuracy[m]),
            'contrasts_vs_amalia': {m: {'difference_pp': round(float(accuracy[m] - accuracy[first]), 2),
                                        'ci95': [round(float(x), 2) for x in np.quantile(boot[m] - boot[first], [.025, .975])]}
                                    for m in answers if m != first}}


def by_period(answers: dict) -> dict:
    """Exams of 2026, published after the models were trained, against the earlier ones."""
    rng = np.random.default_rng(bm.SEED)
    report = {}
    for model, rows in answers.items():
        periods = {True: collections.defaultdict(list), False: collections.defaultdict(list)}
        for row in rows.values():
            periods[int(row['year']) == 2026][row['group_id']].append(float(row['correct']))
        (sn, nn), (so, no) = [(np.array([sum(v) for v in periods[p].values()]),
                               np.array([len(v) for v in periods[p].values()])) for p in (True, False)]
        dn = rng.integers(len(sn), size=(bm.DRAWS, len(sn)))
        do = rng.integers(len(so), size=(bm.DRAWS, len(so)))
        boot = 100 * (sn[dn].sum(1) / nn[dn].sum(1) - so[do].sum(1) / no[do].sum(1))
        new, old = 100 * sn.sum() / nn.sum(), 100 * so.sum() / no.sum()
        report[model] = {'items_2026': int(nn.sum()), 'groups_2026': len(sn), 'items_earlier': int(no.sum()),
                         'groups_earlier': len(so), 'accuracy_2026': new, 'accuracy_earlier': old, 'difference': new - old,
                         'ci95': [float(v) for v in np.quantile(boot, [0.025, 0.975])],
                         'detectable_drop_80pct_power': float(2.8 * boot.std(ddof=1))}
    return report


def period_contrasts(answers: dict) -> dict:
    """Whether AMALIA's change in 2026 differs from the others', on common exam-group draws."""
    keys = list(answers)
    groups = {True: collections.defaultdict(list), False: collections.defaultdict(list)}
    for cid, row in answers[keys[0]].items():
        groups[int(row['year']) == 2026][row['group_id']].append(cid)

    def totals(period: bool):
        members = list(groups[period].values())
        correct = np.array([[sum(float(answers[k][c]['correct']) for c in cs) for cs in members] for k in keys])
        return correct, np.array([len(cs) for cs in members])

    (cn, nn), (co, no) = totals(True), totals(False)
    rng = np.random.default_rng(bm.SEED)
    dn = rng.integers(len(nn), size=(bm.DRAWS, len(nn)))
    do = rng.integers(len(no), size=(bm.DRAWS, len(no)))
    new = 100 * cn[:, dn].sum(2) / nn[dn].sum(1)
    old = 100 * co[:, do].sum(2) / no[do].sum(1)
    drops = new - old
    point_new, point_old = 100 * cn.sum(1) / nn.sum(), 100 * co.sum(1) / no.sum()
    point = point_new - point_old
    a, e = keys.index('amalia_dpo'), keys.index('eurollm9')

    def q(x, lo, hi):
        return [float(v) for v in np.quantile(x, [lo, hi])]
    return {'drop_bonferroni_6': {k: q(drops[i], 0.05 / 12, 1 - 0.05 / 12) for i, k in enumerate(keys)},
            'amalia_drop_minus_other_drop': {k: {'difference': float(point[a] - point[i]),
                                                 'ci95': q(drops[a] - drops[i], 0.025, 0.975),
                                                 'ci_bonferroni_5': q(drops[a] - drops[i], 0.005, 0.995)}
                                             for i, k in enumerate(keys) if i != a},
            'amalia_minus_eurollm_2026': {'difference': float(point_new[a] - point_new[e]),
                                          'ci95': q(new[a] - new[e], 0.025, 0.975)},
            'amalia_minus_eurollm_earlier': {'difference': float(point_old[a] - point_old[e]),
                                             'ci95': q(old[a] - old[e], 0.025, 0.975)}}


def adjusted_contrasts(answers: dict, items: list, campaign: dict) -> dict:
    """99% intervals of the five differences from AMALIA (Bonferroni for five comparisons)."""
    _, boot = bm.bootstrap(answers, items)
    return {model: {'difference_pp': c['difference_pp'],
                    'interval_bonferroni_5_pp': np.quantile(100 * (boot[c['first']] - boot[model]), [.005, .995]).tolist()}
            for model, c in campaign['contrasts'].items()}


def sign_flip_tests(answers: dict, items: list, campaign: dict, draws: int = 200_000) -> dict:
    """Two-sided sign-flip tests of the five differences from AMALIA over whole exam groups, with Holm's correction.
    Each draw swaps the scores of the two models at random in every group."""
    members = collections.defaultdict(list)
    for item in items:
        members[item['group_id']].append(item['candidate_id'])
    rng = np.random.default_rng(bm.SEED)
    p = {}
    for model, contrast in campaign['contrasts'].items():
        first = answers[contrast['first']]
        sums = np.array([sum(float(first[c]['correct']) - float(answers[model][c]['correct']) for c in cs)
                         for cs in members.values()], dtype=np.float32)
        hits = 0
        for start in range(0, draws, 10_000):
            signs = 2 * rng.integers(0, 2, size=(min(10_000, draws - start), len(sums)), dtype=np.int8) - 1
            hits += int((np.abs(signs.astype(np.float32) @ sums) >= abs(float(sums.sum())) - 1e-3).sum())
        p[model] = (hits + 1) / (draws + 1)
    return {model: {'difference_pp': campaign['contrasts'][model]['difference_pp'], 'p': p[model], 'p_holm': q}
            for model, q in zip(p, bm.holm(list(p.values())))}


def explicit_label(answers: dict, by_id: dict) -> dict:
    """Accuracy (%) when a labelled answer line also counts for the choice items left without a letter."""
    report = {}
    for model, rows in answers.items():
        labelled = 0.0
        for cid, record in rows.items():
            item = by_id[cid]
            if item['scoring_method'] != 'choice_exact' or record['parsed_answer'] is not None:
                labelled += float(record['correct'])
            else:
                labelled += bm.score(record['output_text'], item, choices.phone_choice)
        report[model] = {'main_rule': 100 * sum(float(r['correct']) for r in rows.values()) / len(rows),
                         'explicit_label': 100 * labelled / len(rows)}
    return report


def load_answers(items: list) -> dict:
    return {model: bm.checked_answers(bm.rows(bm.RESULTS / f'runs/{model}.jsonl'), items)
            for model in bm.read(bm.RESULTS / 'campaign.json')['models']}


def main() -> None:
    items = bm.load_items()
    by_id = {i['candidate_id']: i for i in items}
    answers = load_answers(items)
    campaign = bm.analyze(answers, items)
    pdftotext = [i for i in items if i['proof_extraction_method'] == i['criteria_extraction_method'] == 'pdftotext']
    identified = [i for i in items if all(a[i['candidate_id']]['parsed_answer'] is not None for a in answers.values())]
    own = {m: [r for r in a.values() if r['parsed_answer'] is not None] for m, a in answers.items()}
    report = {
        'items': len(items), 'groups': len({i['group_id'] for i in items}), 'campaign': campaign,
        'contrasts_bonferroni_5': adjusted_contrasts(answers, items, campaign),
        'contrasts_holm_5': sign_flip_tests(answers, items, campaign),
        'sensitivity': {
            'all_items': estimate(items, answers),
            'equal_area': estimate(items, answers, equal_area=True),
            'pdftotext_only': estimate(pdftotext, answers),
            'identified_by_all_six': estimate(identified, answers),
            'identified_own_accuracy': {m: round(100 * sum(float(r['correct']) for r in v) / len(v), 2) for m, v in own.items()}},
        'recent_items': by_period(answers), 'recent_contrasts': period_contrasts(answers),
        'explicit_label_rule': explicit_label(answers, by_id),
        'area_share': {period: {area: 100 * sum(bm.AREA_MAP[i['reporting_area']] == area and (i['year'] == 2026) == flag
                                                for i in items) / sum((i['year'] == 2026) == flag for i in items)
                                for area in ('maths', 'science')}
                       for period, flag in (('2026', True), ('earlier', False))}}
    bm.write(bm.RESULTS / 'analysis.json', report)
    print(f"{report['items']} items from {report['groups']} exams")
    for model, est in campaign['models'].items():
        print(f"{model:14s} {100 * est['accuracy']:.1f}%")


if __name__ == '__main__':
    main()
