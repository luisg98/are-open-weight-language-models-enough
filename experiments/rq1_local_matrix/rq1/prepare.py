"""Pinned source/data acquisition. Never imports dataset-provided loading scripts."""
import gzip
import io
import json
import zipfile
import tarfile
from .common import CACHE, HERE, REPORTS, read, atomic, download, api, file_hash


def sources():
    lock = read(HERE / 'sources.lock.json')['sources']
    for key, spec in lock.items():
        for path, entry in spec.get('files', {}).items():
            if 'sha256' in entry:
                download(entry['url'], CACHE / 'upstream' / key / path, entry['sha256'])
    # Required source closure; all files derive from a commit already in the source lock.
    for key in ['ifeval', 'longbench', 'ruler', 'evalplus']:
        s = lock[key]
        if key == 'ifeval':
            base = 'instruction_following_eval'
            listing = api(f"https://api.github.com/repos/{s['repository']}/contents/{base}?ref={s['revision']}")
            for x in listing:
                if x['type'] == 'file' and x['name'].endswith(('.py','.txt')):
                    download(f"https://raw.githubusercontent.com/{s['repository']}/{s['revision']}/{x['path']}", CACHE/'upstream'/key/x['path'])
        else:
            archive = download(f"https://codeload.github.com/{s['repository']}/tar.gz/{s['revision']}", CACHE/'archives'/f'{key}-{s["revision"]}.tar.gz')
            with tarfile.open(archive) as tf:
                for member in tf:
                    parts = member.name.split('/')[1:]
                    if not member.isfile() or not parts or '..' in parts:
                        continue
                    path = '/'.join(parts)
                    if member.size > 100*1024**2:
                        raise ValueError('Unexpected source archive member size')
                    dest = CACHE/'upstream'/key/path
                    if dest.exists():
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tf.extractfile(member).read())
    return lock


def write_items(name, split, items):
    dest = CACHE/'datasets'/name/f'{split}.jsonl'
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False)+'\n')
    return {'path':str(dest.relative_to(CACHE)), 'sha256':file_hash(dest), 'count':len(items)}


def prepare():
    import pyarrow.parquet as pq
    from .common import rows
    if (CACHE/'datasets.manifest.json').exists():
        from .runner import verify_artifacts
        return verify_artifacts()
    lock = sources()
    manifest = {'schema_version':1, 'datasets':{}, 'artifacts':{}, 'redistribution':'No dataset texts or model outputs in Git. Local cache only.'}
    def add(name, split, values):
        manifest['datasets'].setdefault(name,{})[split] = write_items(name, split, values)
    s = lock['gsm8k']; rev=s['revision']
    for split in ['train','test']:
        path=f'grade_school_math/data/{split}.jsonl'
        f=download(f"https://raw.githubusercontent.com/{s['repository']}/{rev}/{path}",CACHE/'upstream/gsm8k'/path)
        add('gsm8k',split,[dict(r,item_id=f'{split}:{i}') for i,r in enumerate(rows(f))])
    add('ifeval','test',[dict(r,item_id=str(r['key'])) for r in rows(CACHE/'upstream/ifeval/instruction_following_eval/data/input_data.jsonl')])
    s=lock['mmlu_pro']['dataset']
    for split in ['validation','test']:
        path=f'data/{split}-00000-of-00001.parquet'
        f=download(f"https://huggingface.co/datasets/{s['id']}/resolve/{s['revision']}/{path}",CACHE/'downloads/mmlu_pro'/path)
        add('mmlu_pro',split,[dict(r,item_id=str(r['question_id'])) for r in pq.read_table(f).to_pylist()])
    s=lock['longbench']['dataset']
    f=download(f"https://huggingface.co/datasets/{s['id']}/resolve/{s['revision']}/data.zip",CACHE/'downloads/longbench/data.zip')
    with zipfile.ZipFile(f) as z:
        for subset in ['qasper','multi_news']:
            candidates=[n for n in z.namelist() if n.split('/')[-1]==subset+'.jsonl']
            if len(candidates)!=1:raise ValueError('Ambiguous LongBench subset')
            values=[json.loads(line) for line in z.read(candidates[0]).decode().splitlines() if line.strip()]
            add('longbench_qasper' if subset=='qasper' else 'longbench_multinews','test',[dict(r,item_id=str(r.get('_id',i))) for i,r in enumerate(values)])
    url='https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz'
    f=download(url,CACHE/'downloads/HumanEvalPlus-v0.1.10.jsonl.gz')
    add('humaneval_plus','test',[dict(json.loads(line),item_id=json.loads(line)['task_id']) for line in gzip.decompress(f.read_bytes()).decode().splitlines() if line.strip()])
    for root in ['upstream','downloads','archives']:
        for f in sorted((CACHE/root).rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':manifest['artifacts'][str(f.relative_to(CACHE))]={'sha256':file_hash(f),'bytes':f.stat().st_size}
    # Resources used by the upstream IFEval checker are cached, then hash-locked.
    import nltk
    resource_dir=CACHE/'nltk_data'
    for resource in ['punkt_tab','punkt']:
        if not nltk.download(resource,download_dir=str(resource_dir),quiet=True):raise RuntimeError('NLTK download failed')
    for f in sorted(resource_dir.rglob('*')):
        if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':manifest['artifacts'][str(f.relative_to(CACHE))]={'sha256':file_hash(f),'bytes':f.stat().st_size}
    atomic(CACHE/'datasets.manifest.json',manifest)
    atomic(REPORTS/'datasets.manifest.json',manifest)
    for k,v in manifest['datasets'].items(): print(k,{s:x['count'] for s,x in v.items()})
    return manifest
