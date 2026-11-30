"""Fetch an auditable ModelScope model snapshot and the original GSM8K splits."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlencode
from urllib.request import urlopen


MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REPO = f'https://modelscope.cn/api/v1/models/{MODEL}/repo'
GSM8K = 'https://github.com/openai/grade-school-math.git'


def curl(url, path):
    subprocess.run(['curl', '-fL', '--retry', '3', '--connect-timeout', '15',
                    '--max-time', '900', '-sS', url, '-o', str(path)], check=True)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def main(root, lock=None):
    sources, models, data = (root / s for s in ('sources', 'models', 'data'))
    out = models / MODEL.rsplit('/', 1)[1]
    for p in (sources, data, out):
        p.mkdir(parents=True, exist_ok=True)
    if lock:
        snapshot = json.loads(lock.read_text())
        if snapshot['model'] != MODEL:
            raise ValueError('Unexpected model in snapshot lock')
        splits = snapshot['gsm8k']
        selected = snapshot['files']
    else:
        commit = subprocess.check_output(['git', 'ls-remote', GSM8K, 'HEAD'], text=True).split()[0]
        splits = {split: {'url': f'https://raw.githubusercontent.com/openai/grade-school-math/{commit}'
                                  f'/grade_school_math/data/{split}.jsonl'} for split in ('train', 'test')}
        with urlopen(REPO + '/files?Revision=master&Recursive=true', timeout=30) as f:
            entries = json.load(f)['Data']['Files']
        selected = [r for r in entries if re.fullmatch(
            r'(?:[^/]+\.(?:json|safetensors|txt)|README\.md|LICENSE)', r['Path'])]
    for split in ('train', 'test'):
        path = data / f'gsm8k-{split}.jsonl'
        expected = splits[split].get('sha256')
        if not expected or not path.exists() or digest(path) != expected:
            curl(splits[split]['url'], path)
        actual = digest(path)
        if expected and actual != expected:
            raise RuntimeError(f'Checksum mismatch for {path.name}')
        splits[split]['sha256'] = actual
    if not any(r['Path'].endswith('.safetensors') for r in selected):
        raise RuntimeError('No model shards in repository listing')

    def fetch(entry):
        path = out / entry['Path']
        if not path.exists() or path.stat().st_size != entry['Size'] or digest(path) != entry['Sha256']:
            print(f'Downloading {path.name}: {entry["Size"]:,} bytes', flush=True)
            url = REPO + '?' + urlencode({'Revision': entry['Revision'], 'FilePath': entry['Path']})
            curl(url, path)
            if path.stat().st_size != entry['Size'] or digest(path) != entry['Sha256']:
                raise RuntimeError(f'Checksum mismatch for {path.name}')
        return {k: entry[k] for k in ('Path', 'Revision', 'Size', 'Sha256')}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(fetch, selected))
    (sources / 'downloads.json').write_text(json.dumps(
        {'model': MODEL, 'files': files, 'gsm8k': splits}, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('root', type=Path)
    cli.add_argument('--lock', type=Path, help='Download manifest from the original run')
    args = cli.parse_args()
    main(args.root.resolve(), args.lock)
