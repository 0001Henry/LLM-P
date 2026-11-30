"""Run frozen prompt comparisons with a local Qwen checkpoint."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['dev', 'test'], required=True)
    p.add_argument('--batch', type=int, default=8)
    args = p.parse_args()
    if not args.model.is_dir() or args.batch <= 0:
        p.error('provide a local model and a positive batch size')
    args.out.mkdir(parents=True, exist_ok=False)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    paths = [args.experiment / name for name in ('config.json', 'data.jsonl', 'PROTOCOL.md')]
    hashes = {x.name: sha256(x.read_bytes()).hexdigest() for x in paths}
    config = json.loads(paths[0].read_text(encoding='utf-8'))
    rows = [x for x in read_rows(paths[1]) if x['split'] == args.split]
    assert rows and len({x['id'] for x in rows}) == len(rows)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                               dtype=torch.bfloat16, device_map={'': 0}).eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    limit = config['max_new_tokens']
    settings = dict(do_sample=False, max_new_tokens=limit, temperature=None, top_k=None,
                    top_p=None, repetition_penalty=1.10)
    meta = dict(utc=datetime.now(timezone.utc).isoformat(), split=args.split,
                model=args.model.name, input_sha256=hashes,
                model_config_sha256=sha256((args.model / 'config.json').read_bytes()).hexdigest(),
                runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), dtype='bfloat16', batch=args.batch,
                generation=settings, metrics={})
    dump(args.out / 'metadata.json', meta)
    with (args.out / 'outputs.jsonl').open('x', encoding='utf-8') as f, torch.inference_mode():
        for variant, addition in config['variants'].items():
            records = []
            elapsed = 0.0
            for i in range(0, len(rows), args.batch):
                batch = rows[i:i + args.batch]
                prompts = [[{'role': 'system', 'content': config['system']},
                            {'role': 'user', 'content': config['task'] + addition + '\n\n' + x['input']}]
                           for x in batch]
                rendered = [tokenizer.apply_chat_template(x, tokenize=False, add_generation_prompt=True)
                            for x in prompts]
                inputs = tokenizer(rendered, padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')
                lens = inputs.attention_mask.sum(dim=1).tolist()
                torch.cuda.synchronize()
                start = time.perf_counter()
                output = model.generate(**inputs, **settings)
                torch.cuda.synchronize()
                elapsed += time.perf_counter() - start
                response = output[:, inputs.input_ids.size(1):].tolist()
                for item, length, ids in zip(batch, lens, response, strict=True):
                    end = next((j for j, token in enumerate(ids) if token in eos), None)
                    if end is not None:
                        ids = ids[:end + 1]
                    row = dict(id=item['id'], split=args.split, variant=variant, input_tokens=length,
                               output_tokens=len(ids), hit_limit=end is None and len(ids) == limit,
                               output=tokenizer.decode(ids, skip_special_tokens=True))
                    records.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
            meta['metrics'][variant] = dict(n=len(records), generation_seconds=round(elapsed, 3),
                                            input_tokens=sum(r['input_tokens'] for r in records),
                                            output_tokens=sum(r['output_tokens'] for r in records),
                                            hit_limit=sum(r['hit_limit'] for r in records))
            print(variant, meta['metrics'][variant], flush=True)
    dump(args.out / 'metadata.json', meta)


if __name__ == '__main__':
    main()
