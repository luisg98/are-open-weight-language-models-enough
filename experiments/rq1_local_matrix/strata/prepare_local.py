"""Prepare the API configuration and reconstruct the archived prompt lengths."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rq1_local_matrix/strata_20261218'
INSTALL = Path(os.environ['LOCALAPPDATA']) / 'Strata-rq1-20261218'
TERMINAL = INSTALL / 'terminal/current'
PREPARED = INSTALL / 'prepared-q4km'
MODEL = INSTALL / 'reference/Qwen4-35B-A3B-Q4_K_M.gguf'
TOKENIZER = PREPARED / 'pack/tokenizer'
REFERENCE = ROOT / 'results/rq1_local_matrix/qwen4_desktop_20261206'
os.environ.setdefault('RQ1_CACHE', str(INSTALL / 'rq1-cache'))
sys.path[:0] = [str(ROOT / 'experiments/rq1_local_matrix'), str(TERMINAL), str(TERMINAL / 'tools')]
from rq1.common import atomic, read, rows
from rq1.tasks import load_items, prompt
from serve.frontend import ChatTemplate
from strata_control import qwen4_family, shape_engine
from strata_tokenizer import Tokenizer


def sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def load_tokenizer():
    vocab = read(TOKENIZER / 'vocab.json')
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    merges = (TOKENIZER / 'merges.txt').read_text(encoding='utf-8').split('\n')
    config = read(TOKENIZER / 'tokenizer.json')
    return Tokenizer(tokens, merges, read(TOKENIZER / 'token_type.json'), config['pre'],
                     config.get('special_ids') or None, normalizer=config.get('normalizer'))


def reconstruct():
    freeze = read(REFERENCE / 'benchmark_protocol.json')
    existing = rows(REFERENCE / 'predictions.jsonl')
    index = {(row['benchmark'], row['item_id']): row for row in existing}
    tokenizer = load_tokenizer()
    template = ChatTemplate(TOKENIZER / 'chat_template.jinja')

    def rendered(text):
        return template.render([{'role': 'user', 'content': text}], reasoning_effort='high')

    def count(text):
        return len(tokenizer.encode(rendered(text), parse_special=True))

    output = []
    for bench, ids in freeze['items'].items():
        items = {item['item_id']: item for item in load_items(bench)}
        for item_id in ids:
            reference = index[bench, item_id]
            build, context, stop = prompt(bench, items[item_id])
            text = build(context)
            kept = None
            if reference['cropped']:
                # The crop of the reference run: keep the head and the tail within the budget.
                budget = freeze['context'] - freeze['output_cap'] - 32
                low, high = 0, len(context)
                best = None
                while low <= high:
                    keep = (low + high) // 2
                    left, right = (keep + 1) // 2, keep // 2
                    candidate = build(context[:left] + (context[-right:] if right else ''))
                    if count(candidate) <= budget:
                        best, kept = candidate, keep
                        low = keep + 1
                    else:
                        high = keep - 1
                if best is None:
                    raise RuntimeError(f'Cannot reconstruct crop for {item_id}')
                text = best
            output.append({'benchmark': bench, 'item_id': item_id, 'prompt_sha256': sha_text(text),
                           'rendered_sha256': sha_text(rendered(text)), 'crop_keep_chars': kept,
                           'prompt_tokens': count(text), 'reference_prompt_tokens': reference['prompt_tokens'],
                           'stop': stop})
        print(bench, 'prepared', len(ids), flush=True)
    if len(index) != len(output) or len(existing) != len(output):
        raise RuntimeError('Reference item set is inconsistent')
    mismatches = [row for row in output if row['prompt_tokens'] != row['reference_prompt_tokens']]
    atomic(OUT / 'prompt_manifest.json', output)
    print('Token counts differing from archive:', len(mismatches), flush=True)
    for row in mismatches[:20]:
        print(row['benchmark'], row['item_id'], row['prompt_tokens'], row['reference_prompt_tokens'], flush=True)


def configure():
    components = Path(os.environ['LOCALAPPDATA']) / 'Strata/components'
    engine = shape_engine.find(qwen4_family.SHAPE, components, full=False).exe
    profile = PREPARED / 'expert-profile.bin'
    qwen4_family.ensure_gguf_profile(profile, backend='cuda')
    args = qwen4_family.gguf_engine_args(PREPARED / 'trunk40.gguf', MODEL, pack=PREPARED / 'pack',
                                        profile=profile, ctx=8192, kv='fp16', vram_gb=16,
                                        ram_gb=32, backend='cuda')
    args, _ = qwen4_family.raised_default_vram_reserve(args, 16)
    config = {'exe': str(engine), 'args': args, 'cwd': str(TERMINAL), 'tokenizer': str(TOKENIZER),
              'model_name': 'qwen4-35b-a3b-ollama-q4-k-m', 'arch': qwen4_family.ARCH, 'port': 8080,
              'gpu': [0], 'parallel': 1, 'drafting': 'off', 'host': '127.0.0.1',
              'env': {'STRATA_DETERMINISTIC': '1', 'STRATA_ADAPT_FETCH': '0', 'STRATA_RAM_KEEP_GIB': '7'},
              'log': str(INSTALL / 'strata-engine.log'), 'fit_max_tokens': True, 'answer_room': False,
              **qwen4_family.effort_keys('high')}
    atomic(OUT / 'strata_config.json', config)


if __name__ == '__main__':
    configure()
    reconstruct()
