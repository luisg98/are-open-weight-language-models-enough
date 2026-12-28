"""Answer the exam items again with one of the six models of the domain study, through Ollama.

    python experiments/rq2_portuguese/domain_fine_tunes/run.py --set maths_8192 --model qwen3_8b_oda_math --tag <tag> --limit 20

results/rq2_portuguese/domain_fine_tunes/models.json gives the Hugging Face revision of each model and how it became a
Q4_K_M GGUF file. Register that file in Ollama with the template {{ .Prompt }}: both models of a pair receive
the same text, rendered here with the chat template of the fine-tune (needs transformers and access to
Hugging Face). Its SHA-256 is compared with the archived prompt before anything runs. The archived runs sent
four requests at a time; this script sends one. New answers go to reruns/domain_fine_tunes/.
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'national_exams'))
import benchmark as bm  # noqa: E402
import choices  # noqa: E402
import ollama  # noqa: E402

RESULTS = bm.ROOT / 'results/rq2_portuguese/domain_fine_tunes'
SCOPES = {'general': None, 'science_512': {'ciencias_naturais', 'fisica_quimica'}, 'maths_512': {'matematica'}, 'maths_8192': {'matematica'}}
BOS = '<|begin_of_text|>'


def main() -> None:
    study = bm.read(RESULTS / 'models.json')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--set', required=True, choices=list(SCOPES))
    parser.add_argument('--model', required=True, choices=list(study['models']))
    parser.add_argument('--tag', required=True, help='Ollama tag of the Q4_K_M build')
    parser.add_argument('--limit', type=int, help='answer only the first items')
    args = parser.parse_args()
    archived = RESULTS / f'runs/{args.set}/{args.model}.jsonl'
    if not archived.exists():
        raise SystemExit(f'{args.model} has no run in {args.set}')
    from transformers import AutoTokenizer  # noqa: PLC0415
    prompts = study['prompts'][f'{args.set.split("_")[0]}/{"llama31" if "llama31" in args.model else "qwen3"}']
    source = study['models'][prompts['chat_template_from']]
    tokenizer = AutoTokenizer.from_pretrained(source['repository'], revision=source['revision'])
    options = dict(study['generation']['8192' if args.set.endswith('8192') else '512'], stop=prompts['stops'])
    items = [i for i in bm.load_items() if SCOPES[args.set] is None or i['reporting_area'] in SCOPES[args.set]][:args.limit]
    old = bm.rows(archived)
    hashes = {r['candidate_id']: r.get('rendered_prompt_sha256') for r in old}
    texts = {}
    for item in items:
        system, prompt = bm.render(item)
        text = tokenizer.apply_chat_template([{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}],
                                             tokenize=False, add_generation_prompt=True)
        if hashes[item['candidate_id']] not in (None, bm.digest(text)):
            raise SystemExit('The rendered prompt differs from the archived one: ' + item['candidate_id'])
        # The GGUF adds Llama's first token itself; the Qwen tokenizer applies NFC, which llama.cpp does not.
        texts[item['candidate_id']] = text.removeprefix(BOS) if 'llama31' in args.model else unicodedata.normalize('NFC', text)
    ollama.installed(args.tag)

    def request(item: dict) -> dict:
        return {'model': args.tag, 'prompt': texts[item['candidate_id']], 'raw': True, 'options': options}

    def score(item: dict, row: dict) -> dict:
        ok, text = row['status'] == 'ok', choices.final_segment(row['output_text'])
        return {'candidate_id': item['candidate_id'], 'item_sha256': bm.item_identity(item), **row,
                'parsed_answer': bm.parsed(text, item, choices.domain_choice) if ok else None,
                'correct': ok and bm.score(text, item, choices.domain_choice)}

    out = bm.ROOT / f'reruns/domain_fine_tunes/{args.set}/{args.model}.jsonl'
    ollama.report(ollama.run(out, items, args.tag, options, request, score, keep_repeats=True), old)


if __name__ == '__main__':
    main()
