"""Fixed GSM8K subsets and exact numeric scoring shared by train and eval."""
from decimal import Decimal
import json
from pathlib import Path
import random
import re
import sys


SYSTEM = 'Solve the math problem. Show your calculation, then end with #### followed by the final number on its own line.'
NUMBER = r'[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?'
FINAL = re.compile(rf'^\s*####[ \t]*({NUMBER})[ \t]*\.?[ \t]*$', re.M)


def final_number(text):
    matches = list(FINAL.finditer(text.rstrip()))
    if len(matches) != 1 or text[matches[0].end():].strip():
        return None
    return Decimal(matches[0][1].replace(',', ''))


def is_correct(text, solution):
    got = final_number(text)
    return got is not None and got == Decimal(solution)


def load(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(folder):
    train = load(folder / 'gsm8k-train.jsonl')
    test = load(folder / 'gsm8k-test.jsonl')
    random.Random(42).shuffle(train)
    random.Random(42).shuffle(test)
    seen = set()
    for label, rows in [('warm', train[:384]), ('branch', train[384:512]),
                        ('dev', train[512:552]), ('test', test[:256])]:
        def transformed(row):
            if row['question'] in seen:
                raise ValueError('Duplicate question across selected examples')
            seen.add(row['question'])
            answer = re.sub(r'<<[^<>]*>>', '', row['answer']).strip()
            number = final_number(answer)
            if number is None:
                raise ValueError(f'Invalid reference: {answer}')
            return {'messages': [{'role': 'system', 'content': SYSTEM},
                                 {'role': 'user', 'content': row['question']}],
                    'solution': str(number), 'answer': answer}
        out = [transformed(row) for row in rows]
        for suffix in ('sft', 'rl') if label in ('warm', 'branch') else ('rl',):
            with (folder / f'{label}-{suffix}.jsonl').open('w', encoding='utf-8') as f:
                for item in out:
                    messages = item['messages'][:]
                    if suffix == 'sft':
                        messages.append({'role': 'assistant', 'content': item['answer']})
                    f.write(json.dumps({'messages': messages, 'solution': item['solution']}, ensure_ascii=False) + '\n')
        print(label, len(out))


if __name__ == '__main__':
    prepare(Path(sys.argv[1]))
