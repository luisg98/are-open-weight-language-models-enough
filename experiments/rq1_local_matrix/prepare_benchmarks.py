"""Download GSM8K, IFEval and the two LongBench sets at the pinned revisions and check their hashes.

Only needed to generate new responses; the offline checks do not use it. HumanEval+ is downloaded by
desktop_humaneval.py. Files go to ~/.cache/rq1-suite (or RQ1_CACHE).
"""
import json
import sys
import zipfile
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
sys.path.insert(0, str(EXPERIMENT))
from rq1.common import CACHE, download, file_hash, read, atomic, rows
from rq1.prepare import write_items


def main():
    frozen = read(ROOT / 'results/rq1_local_matrix/datasets.manifest.json')
    artifacts = {k.replace('\\', '/'): v for k, v in frozen['artifacts'].items()}
    sources = read(EXPERIMENT / 'sources.lock.json')['sources']

    def artifact(relative, url):
        path = CACHE / relative
        spec = artifacts[relative]
        return download(url, path, spec['sha256'])

    def upstream(key, relative):
        source = sources[key]
        url = f"https://raw.githubusercontent.com/{source['repository']}/{source['revision']}/{relative}"
        return artifact(f'upstream/{key}/{relative}', url)

    gsm = upstream('gsm8k', 'grade_school_math/data/test.jsonl')
    upstream('lm_eval', 'lm_eval/tasks/gsm8k/gsm8k-cot.yaml')
    ifeval = upstream('ifeval', 'instruction_following_eval/data/input_data.jsonl')
    for name in ('evaluation_lib.py', 'instructions.py', 'instructions_registry.py', 'instructions_util.py'):
        upstream('ifeval', f'instruction_following_eval/{name}')
    upstream('longbench', 'LongBench/config/dataset2prompt.json')
    upstream('longbench', 'LongBench/metrics.py')
    dataset = sources['longbench']['dataset']
    archive = artifact('downloads/longbench/data.zip', f"https://huggingface.co/datasets/{dataset['id']}/resolve/{dataset['revision']}/data.zip")
    generated = {}
    generated['gsm8k'] = write_items('gsm8k', 'test', [dict(item, item_id=f'test:{i}') for i, item in enumerate(rows(gsm))])
    generated['ifeval'] = write_items('ifeval', 'test', [dict(item, item_id=str(item['key'])) for item in rows(ifeval)])
    with zipfile.ZipFile(archive) as source:
        for subset, bench in [('qasper', 'longbench_qasper'), ('multi_news', 'longbench_multinews')]:
            name, = [name for name in source.namelist() if name.split('/')[-1] == subset + '.jsonl']
            contents = [json.loads(line) for line in source.read(name).decode().splitlines() if line.strip()]
            generated[bench] = write_items(bench, 'test', [dict(item, item_id=str(item.get('_id', i))) for i, item in enumerate(contents)])
    for benchmark, spec in generated.items():
        if spec != frozen['datasets'][benchmark]['test']:
            raise RuntimeError(f'Dataset differs from the archived manifest: {benchmark}')
    for resource in ('punkt', 'punkt_tab'):
        relative = f'nltk_data/tokenizers/{resource}.zip'
        zipped = artifact(relative, f'https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/{resource}.zip')
        with zipfile.ZipFile(zipped) as source:
            for entry in source.infolist():
                path = (zipped.parent / entry.filename).resolve()
                if not path.is_relative_to(zipped.parent.resolve()):
                    raise RuntimeError('Invalid archive path')
                if not entry.is_dir():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(source.read(entry))
    atomic(CACHE / 'datasets.manifest.json', frozen)
    for benchmark, spec in generated.items():
        print(benchmark, spec['count'], spec['sha256'], flush=True)
    archive.unlink()


if __name__ == '__main__':
    main()
