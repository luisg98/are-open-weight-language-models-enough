"""Answer National Exams PT again with one of the six models, through Ollama.

    python experiments/rq2_portuguese/national_exams/run.py --model amalia_dpo --limit 50

results/rq2_portuguese/national_exams/campaign.json holds the Ollama tag, the digest and the settings. The new
answers go to reruns/national_exams/, never over the archived ones, and a summary compares the two. AMALIA and EuroLLM
were converted from the official weights, so they need a local build under the tag in campaign.json; another
build runs with --tag and --any-build.
"""
from __future__ import annotations

import argparse

import benchmark as bm
import ollama


def main() -> None:
    campaign = bm.read(bm.RESULTS / 'campaign.json')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, choices=list(campaign['models']))
    parser.add_argument('--limit', type=int, help='answer only the first items')
    parser.add_argument('--tag', help='Ollama tag, if it differs from the one in campaign.json')
    parser.add_argument('--any-build', action='store_true', help='accept a digest other than that of the study')
    args = parser.parse_args()
    model, options = campaign['models'][args.model], campaign['generation']
    tag = args.tag or model['tag']
    ollama.installed(tag, None if args.any_build else model['digest'])
    items = bm.load_items()[:args.limit]

    def request(item: dict) -> dict:
        system, prompt = bm.render(item)
        if model.get('system_control'):
            system = model['system_control'] + '\n' + system
        return {'model': tag, 'system': system, 'prompt': prompt, 'options': options,
                **({'think': model['think']} if model['think'] is not None else {})}

    def score(item: dict, row: dict) -> dict:
        ok = row['status'] == 'ok'
        return {'candidate_id': item['candidate_id'], 'item_sha256': bm.item_identity(item), **row,
                'parsed_answer': bm.parsed(row['output_text'], item) if ok else None,
                'correct': ok and bm.score(row['output_text'], item)}

    archived = bm.rows(bm.RESULTS / f'runs/{args.model}.jsonl')
    hashes = {r['candidate_id']: r.get('rendered_prompt_sha256') for r in archived}

    def check_prompt() -> None:
        if bm.digest(ollama.rendered_prompt(request(items[0]))) != hashes[items[0]['candidate_id']]:
            print('Note: this build or Ollama version renders the prompt differently from the archived run')

    out = bm.ROOT / f'reruns/national_exams/{args.model}.jsonl'
    ollama.report(ollama.run(out, items, tag, options, request, score, model['think'], check=check_prompt), archived)


if __name__ == '__main__':
    main()
