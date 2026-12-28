"""Answer the 2000 questions of the device comparison again with one GGUF build, through Ollama.

    python experiments/device_comparison/run_ollama.py --run rtx/qwen25_3b_q4_k_m --limit 50

results/device_comparison/runs.json holds the tag, digest and settings of each run. The server must use the same
numerical settings on every device: OLLAMA_FLASH_ATTENTION=1 and OLLAMA_KV_CACHE_TYPE=q8_0. The new
answers go to reruns/device_comparison/ and a summary compares them with the archived run.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rq2_portuguese/national_exams'))
import benchmark as bm  # noqa: E402
import choices  # noqa: E402
import ollama  # noqa: E402

RESULTS = bm.ROOT / 'results/device_comparison'


def main() -> None:
    runs = {k: v for k, v in bm.read(RESULTS / 'runs.json').items() if 'tag' in v}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', required=True, choices=list(runs), metavar='DEVICE/BUILD', help=', '.join(runs))
    parser.add_argument('--limit', type=int, help='answer only the first questions')
    args = parser.parse_args()
    spec = runs[args.run]
    ollama.installed(spec['tag'], spec['digest'])
    by_id = {i['candidate_id']: i for i in bm.load_items()}
    items = [by_id[c] for c in bm.read(bm.ROOT / 'results/rq4_on_device/sample.json')['candidate_ids']][:args.limit]

    def request(item: dict) -> dict:
        system, prompt = bm.render(item)
        return {'model': spec['tag'], 'system': system, 'prompt': prompt, 'options': spec['settings'],
                **({'think': spec['think']} if spec['think'] is not None else {})}

    def score(item: dict, row: dict) -> dict:
        ok, text = row['status'] == 'ok', choices.visible_answer(row['output_text'])
        return {'candidate_id': item['candidate_id'], 'item_sha256': bm.item_identity(item), **row,
                'parsed_answer': bm.parsed(text, item, choices.phone_choice) if ok else None,
                'correct': ok and bm.score(text, item, choices.phone_choice)}

    out = bm.ROOT / f'reruns/device_comparison/{args.run}.jsonl'
    ollama.report(ollama.run(out, items, spec['tag'], spec['settings'], request, score, spec['think']),
                  bm.rows(RESULTS / f'runs/{args.run}.jsonl'))


if __name__ == '__main__':
    main()
