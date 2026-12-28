"""Dataset verification and prediction-journal recovery helpers for RQ1."""
import json
from .common import CACHE, read, file_hash


def verify_artifacts():
    manifest = read(CACHE / 'datasets.manifest.json')
    for relative, entry in manifest['artifacts'].items():
        if file_hash(CACHE / relative) != entry['sha256']:
            raise ValueError('Artifact changed: ' + relative)
    for splits in manifest['datasets'].values():
        for entry in splits.values():
            if file_hash(CACHE / entry['path']) != entry['sha256']:
                raise ValueError('Dataset changed')
    return manifest


def recover(path):
    """Ignore only a torn final JSONL record; preserve every complete record and reject duplicates."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    result = []
    offset = 0
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            if i != len(lines) - 1 or line.endswith(b'\n'):
                raise ValueError('Corrupt prediction journal')
            path.with_suffix('.torn').write_bytes(line)
            with path.open('r+b') as f:
                f.truncate(offset)
            break
        result.append(row)
        offset += len(line)
    keys = [r['item_id'] for r in result]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate journal item IDs')
    if result and not path.read_bytes().endswith(b'\n'):
        with path.open('ab') as f:
            f.write(b'\n')
    return result
