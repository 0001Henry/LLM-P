"""Prepare unlabeled review packets and join hand-checked marks after review."""
import argparse
import json
from pathlib import Path
import random


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def prepare():
    items = {r['id']: r for r in read_jsonl(ROOT / 'data.jsonl') if r['split'] == 'test'}
    rows = read_jsonl(RESULTS / 'test' / 'outputs.jsonl')
    options = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))['variants']
    pairs = [(r['variant'], r['id']) for r in rows]
    assert len(set(pairs)) == len(pairs) and set(pairs) == {(arm, item) for arm in options for item in items}
    random.Random(89).shuffle(rows)
    review = []
    key = {}
    for i, row in enumerate(rows, 1):
        code = f'R{i:02d}'
        item = items[row['id']]
        review.append(dict(code=code, id=item['id'], title=item['title'], original=item['input'],
                           checks=item['checks'], translation=row['output']))
        key[code] = (row['id'], row['variant'])
    review.sort(key=lambda r: (r['id'], r['code']))
    write_json(RESULTS / 'anonymous.json', review)
    write_json(RESULTS / 'review-key.json', key)


def summarize():
    meta = json.loads((RESULTS / 'test' / 'metadata.json').read_text(encoding='utf-8'))
    key = json.loads((RESULTS / 'review-key.json').read_text(encoding='utf-8'))
    marks = read_jsonl(RESULTS / 'marks.jsonl')
    assert len(marks) == len(key) and {r['code'] for r in marks} == key.keys()
    by_arm = {k: {} for k in meta['metrics']}
    for mark in marks:
        scores = mark['checks']
        assert len(scores) == 4 and set(scores) <= {0, 1} and type(mark['format']) is bool and mark['note']
        question, arm = key[mark['code']]
        by_arm[arm][question] = mark
    result = {}
    for arm, answers in by_arm.items():
        fixed, broken = [], []
        for question, mark in sorted(answers.items()):
            old = by_arm['direct'][question]['checks']
            for i, (a, b) in enumerate(zip(old, mark['checks'], strict=True), 1):
                if b > a:
                    fixed.append(f'{question}:{i}')
                elif a > b:
                    broken.append(f'{question}:{i}')
        result[arm] = dict(**meta['metrics'][arm], points=sum(sum(x['checks']) for x in answers.values()),
                           format_pass=sum(x['format'] for x in answers.values()), fixed=fixed, broken=broken,
                           per_poem={q: sum(m['checks']) for q, m in sorted(answers.items())})
    write_json(RESULTS / 'summary.json', result)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['prepare', 'summarize'])
    {'prepare': prepare, 'summarize': summarize}[p.parse_args().mode]()
