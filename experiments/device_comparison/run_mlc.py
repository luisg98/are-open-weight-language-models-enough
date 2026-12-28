"""Answer the 2000 questions on a Mac with the MLC build that ran on the iPhone.

    python experiments/device_comparison/run_mlc.py --build qwen25_3b --model-dir <weights> --model-lib <library>

--model-dir holds the Hugging Face revision given in results/device_comparison/runs.json, and --model-lib the
library compiled for Metal with MLC LLM at the commit given there. The engine reproduces the phone's
context, batch, prefill and cache settings. The prompt of every question must have as many tokens as on the
phone, otherwise the run stops. The new answers go to reruns/device_comparison/mac_mlc/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rq2_portuguese/national_exams'))
import benchmark as bm  # noqa: E402
import choices  # noqa: E402
import ollama  # noqa: E402


def main() -> None:
    runs = {k.split('/')[1]: v for k, v in bm.read(bm.ROOT / 'results/device_comparison/runs.json').items() if k.startswith('mac_mlc/')}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--build', required=True, choices=list(runs))
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--model-lib', required=True)
    parser.add_argument('--limit', type=int, help='answer only the first questions')
    args = parser.parse_args()
    from mlc_llm import MLCEngine  # noqa: PLC0415 (installed only where this script runs)
    from mlc_llm.serve.config import EngineConfig  # noqa: PLC0415

    spec = runs[args.build]
    by_id = {i['candidate_id']: i for i in bm.load_items()}
    phone = {r['candidate_id']: r for r in bm.rows(bm.ROOT / f'results/rq4_on_device/runs/{args.build}.jsonl')}
    items = [by_id[c] for c in phone][:args.limit]
    out = bm.ROOT / f'reruns/device_comparison/mac_mlc/{args.build}.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    done = bm.rows(out) if out.exists() else []
    seen = {r['candidate_id'] for r in done}
    engine = MLCEngine(model=args.model_dir, model_lib=args.model_lib, device='metal', mode=spec['engine_config']['mode'],
                       engine_config=EngineConfig(**spec['engine_config']))
    try:
        for item in items:
            if item['candidate_id'] in seen:
                continue
            system, prompt = bm.render(item)
            engine.reset()
            started, text, finish, usage = time.monotonic(), [], None, None
            for chunk in engine.chat.completions.create(
                    messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}],
                    stream=True, temperature=0, top_p=1, seed=42, max_tokens=512, frequency_penalty=0,
                    presence_penalty=0, stream_options={'include_usage': True}, **spec['request_extra']):
                for choice in chunk.choices:
                    text.append(choice.delta.content or '')
                    finish = choice.finish_reason or finish
                usage = chunk.usage or usage
            if usage.prompt_tokens != phone[item['candidate_id']]['prompt_tokens']:
                raise SystemExit(f'{item["candidate_id"]}: {usage.prompt_tokens} prompt tokens, '
                                 f'{phone[item["candidate_id"]]["prompt_tokens"]} on the phone')
            output = ''.join(text)
            visible = choices.visible_answer(output)
            row = {'candidate_id': item['candidate_id'], 'item_sha256': bm.item_identity(item), 'status': 'ok', 'output_text': output,
                   'correct': bm.score(visible, item, choices.phone_choice), 'parsed_answer': bm.parsed(visible, item, choices.phone_choice),
                   'done_reason': finish, 'prompt_tokens': usage.prompt_tokens, 'output_tokens': usage.completion_tokens,
                   'latency_seconds': time.monotonic() - started}
            with out.open('a', encoding='utf-8', newline='\n') as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
            done.append(row)
    finally:
        engine.terminate()
    ollama.report(done, list(phone.values()))


if __name__ == '__main__':
    main()
