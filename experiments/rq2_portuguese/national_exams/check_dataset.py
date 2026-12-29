"""Check the published copy of National Exams PT.

Writes dataset_checks.json: the questions whose text and key are those that the six models answered, how often each
letter is the correct option, the empty fields, and what a search for personal data finds.

    python experiments/rq2_portuguese/national_exams/check_dataset.py
    python experiments/rq2_portuguese/national_exams/check_dataset.py --addresses

--addresses also asks the EduQA archive whether each file with an exam or its marking criteria is still there (1612
addresses, about a minute). Its answer is printed, not stored.
"""
from __future__ import annotations

import argparse
import collections
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import benchmark as bm

PERSONAL = {
    'email_addresses': r'[\w.+-]+@[\w-]+\.\w{2,}',
    'portuguese_phone_numbers': r'(?<![\d.,])(?:\+351 ?)?(?:9[1236]\d ?\d{3} ?\d{3}|2\d{2} \d{3} \d{3})(?![\d.,])',
    'citizen_card_numbers': r'\b\d{8} ?\d ?[A-Z]{2}\d\b',
}


def available(url: str) -> bool:
    try:
        with urlopen(Request(url, method='HEAD', headers={'User-Agent': 'python-urllib'}), timeout=60) as response:
            return response.status == 200 and int(response.headers['Content-Length']) > 0
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--addresses', action='store_true', help='ask the EduQA archive for each exam file')
    args = parser.parse_args()
    questions, items = bm.rows(bm.QUESTIONS), {i['candidate_id']: i for i in bm.load_items()}
    identities = {c: bm.item_identity(i) for c, i in items.items()}
    matching = collections.Counter()
    models = bm.read(bm.RESULTS / 'campaign.json')['models']
    for model in models:
        matching.update(r['candidate_id'] for r in bm.rows(bm.RESULTS / f'runs/{model}.jsonl')
                        if r['item_sha256'] == identities.get(r['candidate_id']))
    choice = collections.Counter(q['reference_answer'] for q in questions if q['scoring_method'] == 'choice_exact')
    addresses = [name for name in questions[0] if name.endswith('_url')]
    found = {name: sorted(q['candidate_id'] for q in questions if re.search(pattern, q['prompt'])) for name, pattern in PERSONAL.items()}
    report = {
        'questions': len(questions), 'identifiers': len(items), 'fields': sorted({len(q) for q in questions}),
        'same_text_and_key_as_answered_by_every_model': sum(matching[c] == len(models) for c in items),
        'multiple_choice': sum(choice.values()),
        'correct_option_percent': {letter: round(100 * n / sum(choice.values()), 1) for letter, n in sorted(choice.items())},
        'empty': {name: sum(not str(q[name] or '').strip() for q in questions) for name in ('prompt', 'reference_answer', *addresses)},
        'exam_files': len({q[name] for q in questions for name in addresses}),
        # Nine-digit values in tables have the form of a phone number.
        'questions_that_match_a_personal_data_pattern': found}
    bm.write(bm.RESULTS / 'dataset_checks.json', report)
    for name, value in report.items():
        print(f'{name}: {value}')
    if args.addresses:
        urls = sorted({q[name] for q in questions for name in addresses})
        with ThreadPoolExecutor(8) as pool:
            print('still in the archive:', sum(pool.map(available, urls)), 'of', len(urls))


if __name__ == '__main__':
    main()
