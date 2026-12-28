from pathlib import Path
import hashlib
import json
import os
import shutil
import urllib.request

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
CACHE = Path(os.environ.get('RQ1_CACHE', str(Path.home() / '.cache/rq1-suite'))).resolve()
REPORTS = ROOT / 'results/rq1_local_matrix'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def append(path, value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with Path(path).open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')
        f.flush(); os.fsync(f.fileno())


def api(url, data=None, timeout=30):
    req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                 headers={'Content-Type':'application/json', 'User-Agent':'RQ1-suite'})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.load(f)


def disk_check(incoming=0):
    CACHE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(CACHE).free - incoming < 20 * 1024**3:
        raise RuntimeError('Disk guard: need 20 GiB remaining after operation')


def download(url, dest, expected=None):
    dest = Path(dest)
    if dest.exists():
        if expected and file_hash(dest) != expected:
            raise ValueError(f'Cached hash mismatch: {dest}')
        return dest
    disk_check()
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + '.download')
    req = urllib.request.Request(url, headers={'User-Agent':'RQ1-suite'})
    try:
        with urllib.request.urlopen(req, timeout=60) as response, temp.open('wb') as f:
            size = int(response.headers.get('Content-Length', 0))
            if size > 2*1024**3:
                raise RuntimeError('Download exceeds 2 GiB policy')
            disk_check(size)
            received = 0
            while block := response.read(1024*1024):
                received += len(block)
                if received > 2*1024**3:
                    raise RuntimeError('Download exceeds 2 GiB policy')
                disk_check(len(block)); f.write(block)
        if expected and file_hash(temp) != expected:
            raise ValueError(f'Download hash mismatch: {url}')
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)
    return dest


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]
