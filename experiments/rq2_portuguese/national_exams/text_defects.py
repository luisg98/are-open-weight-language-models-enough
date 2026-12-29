"""Accuracy on National Exams PT without the 527 questions whose published text has a defect.

text_defects.json lists those questions by identifier and kind of defect (a missing passage, a damaged formula, a
split word), without exam text. The models answered the published text, so this is a sensitivity check. The script
counts the defects by area and kind, recomputes the accuracies and writes the file again.

    python experiments/rq2_portuguese/national_exams/text_defects.py
"""
from __future__ import annotations

import collections

import analyze
import benchmark as bm

RECORD = bm.RESULTS / 'text_defects.json'


def main() -> None:
    record = bm.read(RECORD)
    items = {i['candidate_id']: i for i in bm.load_items()}
    defects = record['defects']
    if not set(defects) <= set(items):
        raise SystemExit('A question with a defect is not in the dataset')
    for pair in record['questions_that_appear_twice']:
        keys = {bm.parse_exact_numeric(items[c]['reference_answer']) if items[c]['scoring_method'] == 'numeric_exact'
                else items[c]['reference_answer'] for c in pair.values()}
        if len(keys) != 1:
            raise SystemExit(f'Two transcriptions of one question have different keys: {pair}')
    record['items'], record['items_with_defects'] = len(items), len(defects)
    # The stored order of areas and kinds is kept.
    areas = collections.Counter(items[c]['reporting_area'] for c in defects)
    kinds = collections.Counter(kind for found in defects.values() for kind in found)
    record['by_area'] = {area: areas.pop(area, 0) for area in record['by_area']} | areas
    record['by_kind'] = {kind: kinds.pop(kind, 0) for kind in record['by_kind']} | kinds
    accuracy = {}
    for model, answers in analyze.load_answers(list(items.values())).items():
        full, clean = (100 * sum(answers[c]['correct'] for c in ids) / len(ids) for ids in (items, items.keys() - defects.keys()))
        accuracy[model] = {'all_items': round(full, 2), 'without_defects': round(clean, 2), 'change': round(clean - full, 2)}
        print(f'{model:14s} {full:.2f}% on all {len(items)} questions, {clean:.2f}% without the {len(defects)}')
    record['accuracy_percent'] = {model: accuracy.pop(model) for model in record['accuracy_percent']} | accuracy
    bm.write(RECORD, record)


if __name__ == '__main__':
    main()
