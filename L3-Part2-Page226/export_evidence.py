"""Export the experiment evidence without the machine-specific project path."""
import argparse
import gzip
from io import BytesIO
from pathlib import Path
import tarfile


FILES = ('data/test-rl.jsonl', 'runs/grpo/completions.jsonl') + tuple(
    f'{folder}/{name}'
    for stage in ('warm', 'sft', 'grpo')
    for folder, name in (('logs', f'{stage}.command'), ('logs', f'{stage}.time'),
                         (f'runs/{stage}', 'args.json'), (f'runs/{stage}', 'logging.jsonl'))
) + tuple(f'runs/eval-test-{stage}/{name}'
          for stage in ('original', 'warm', 'sft', 'grpo') for name in ('summary.json', 'outputs.jsonl'))


def export(root, output, source_root):
    prefix = str(source_root).encode()
    if not source_root.is_absolute() or source_root == Path('/'):
        raise ValueError('Expected the absolute experiment directory')
    with output.open('wb') as dest, gzip.GzipFile(fileobj=dest, mode='wb', filename='', mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode='w') as archive:
            for name in sorted(FILES):
                content = (root / name).read_bytes().replace(prefix, b'${PROJECT_DIR}')
                entry = tarfile.TarInfo(name)
                entry.size = len(content)
                archive.addfile(entry, BytesIO(content))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-root', type=Path, help='Original directory for already copied run records')
    args = parser.parse_args()
    export(args.root, args.output, args.source_root or args.root.resolve())
