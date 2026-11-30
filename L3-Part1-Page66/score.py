"""Grade the final line and compare each prompt on matched questions."""
from collections import Counter
from pathlib import Path
import json
import re

from run_model import dump, read_rows


def label(line):
    match = re.fullmatch(r'结论[：:]\s*(允许|不允许|信息不足)[。.]?', line.strip())
    return match[1] if match else None


def main():
    root = Path(__file__).resolve().parent
    items = read_rows(root / 'data.jsonl')
    assert not ({r['family'] for r in items if r['split'] == 'dev'} &
                {r['family'] for r in items if r['split'] == 'test'})
    variants = json.loads((root / 'config.json').read_text(encoding='utf-8'))['variants']
    results = {}
    for split in ('dev', 'test'):
        questions = {r['id']: r for r in items if r['split'] == split}
        folder = root / 'results' / split
        rows = read_rows(folder / 'outputs.jsonl')
        meta = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
        order = [(r['variant'], r['id']) for r in rows]
        assert len(set(order)) == len(order) and set(order) == {(v, q) for v in variants for q in questions}
        by_arm = {v: {} for v in variants}
        for row in rows:
            lines = row['output'].strip().splitlines()
            pred = label(lines[-1]) if lines else None
            labels = {found for line in lines if (found := label(line))}
            readable = next(iter(labels)) if len(labels) == 1 else None
            gold = questions[row['id']]['gold']
            by_arm[row['variant']][row['id']] = dict(gold=gold, predicted=pred, correct=gold == pred,
                                                      diagnostic_label=readable,
                                                      truncated=row['hit_limit'])
        split_result = {}
        for variant, grades in by_arm.items():
            baseline = by_arm['direct']
            counter = Counter(questions[k]['level'] for k, g in grades.items() if g['correct'])
            split_result[variant] = dict(
                **meta['metrics'][variant], correct=sum(g['correct'] for g in grades.values()),
                by_level={k: counter[k] for k in ('simple', 'complex')},
                format_errors=[k for k, g in grades.items() if g['predicted'] is None],
                diagnostic_correct=sum(g['diagnostic_label'] == g['gold'] for g in grades.values()),
                wrong=[k for k, g in grades.items() if not g['correct']],
                fixed=[k for k, g in grades.items() if g['correct'] and not baseline[k]['correct']],
                broken=[k for k, g in grades.items() if not g['correct'] and baseline[k]['correct']],
                items=grades)
        results[split] = split_result
    dump(root / 'results' / 'summary.json', results)


if __name__ == '__main__':
    main()
