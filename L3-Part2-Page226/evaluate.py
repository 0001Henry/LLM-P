"""Offline checkpoint merge and a held-out evaluation with saved completions."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from math_data import final_number, is_correct, load


def model_at(base, adapter=None):
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True, device_map={'': 0})
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    return model.eval()


def merge(base, adapter, out):
    model_at(base, adapter).merge_and_unload().save_pretrained(out)
    AutoTokenizer.from_pretrained(base, local_files_only=True).save_pretrained(out)


@torch.inference_mode()
def evaluate(args):
    source = args.base
    model = model_at(source, args.adapter)
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side='left', local_files_only=True)
    rows = load(args.dataset)
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = []
    for i in range(0, len(rows), args.batch):
        batch = rows[i:i + args.batch]
        prompts = [tokenizer.apply_chat_template(r['messages'], tokenize=False,
                                                add_generation_prompt=True) for r in batch]
        inputs = tokenizer(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
        generated = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False,
                                   temperature=None, top_p=None, top_k=None)
        generated = generated[:, inputs.input_ids.shape[1]:].tolist()
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos) if isinstance(eos, list) else {eos}
        for ids, row in zip(generated, batch):
            end = next((j for j, token in enumerate(ids) if token in eos_ids), None)
            if end is not None:
                ids = ids[:end + 1]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            number = final_number(text)
            outputs.append({'question': row['messages'][-1]['content'],
                            'solution': row['solution'], 'output': text,
                            'tokens': len(ids), 'hit_limit': end is None and len(ids) == args.max_tokens,
                            'parsed': None if number is None else str(number),
                            'correct': is_correct(text, row['solution'])})
        print(f'{len(outputs)}/{len(rows)}', flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    parsed = sum(r['parsed'] is not None for r in outputs)
    correct = sum(r['correct'] for r in outputs)
    summary = {'n': len(outputs), 'parsed': parsed, 'correct': correct, 'accuracy': correct / len(outputs),
               'accuracy_among_parsed': correct / parsed if parsed else None,
               'hit_limit': sum(r['hit_limit'] for r in outputs),
               'total_output_tokens': sum(r['tokens'] for r in outputs),
               'mean_output_tokens': statistics.mean(r['tokens'] for r in outputs),
               'seconds': elapsed, 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
               'max_new_tokens': args.max_tokens, 'batch': args.batch}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (out / 'outputs.jsonl').open('w', encoding='utf-8') as f:
        for row in outputs:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    m = sub.add_parser('merge')
    m.add_argument('base')
    m.add_argument('adapter')
    m.add_argument('out')
    e = sub.add_parser('eval')
    e.add_argument('--base', required=True)
    e.add_argument('--adapter')
    e.add_argument('--dataset', required=True)
    e.add_argument('--out', required=True)
    e.add_argument('--batch', type=int, default=24)
    e.add_argument('--max-tokens', type=int, default=256)
    e.add_argument('--limit', type=int)
    a = p.parse_args()
    if a.cmd == 'merge':
        merge(a.base, a.adapter, a.out)
    else:
        evaluate(a)


if __name__ == '__main__':
    main()
