"""Local frozen-model runtime; logs contain prompts, outputs and actual token counts."""
import hashlib
import json
import time
from pathlib import Path


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Runtime:
    def __init__(self, model, out, files):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, padding_side='left')
        self.model = AutoModelForCausalLM.from_pretrained(model, local_files_only=True,
                                                        dtype=torch.bfloat16, device_map={'': 0}).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.calls = []
        self.meta = dict(model=Path(model).name, model_config_sha256=sha(Path(model)/'config.json'),
                         torch=torch.__version__, transformers=transformers.__version__,
                         gpu=torch.cuda.get_device_name(), dtype='bfloat16',
                         files={Path(p).name: sha(p) for p in files},
                         load_seconds=round(time.perf_counter()-start, 3),
                         batch=8, max_new_tokens=384, repetition_penalty=1.05,
                         seed=130135, external_api_charge=0)
        dump(self.out/'metadata.json', self.meta)

    def generate(self, requests, temperature=0):
        self.torch.manual_seed(130135 + len(self.calls))
        results = []
        for i in range(0, len(requests), 8):
            batch = requests[i:i+8]
            messages = [[{'role': 'system', 'content': '你是严谨的中文工作助手。只使用给定材料，遵循输出格式。'},
                         {'role': 'user', 'content': r['prompt']}] for r in batch]
            rendered = [self.tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                        for m in messages]
            inputs = self.tokenizer(rendered, padding=True, return_tensors='pt', add_special_tokens=False).to('cuda')
            self.torch.cuda.synchronize()
            start = time.perf_counter()
            settings = dict(max_new_tokens=384, do_sample=temperature > 0, repetition_penalty=1.05)
            settings.update(dict(temperature=temperature, top_p=0.9, top_k=50) if temperature else
                            dict(temperature=None, top_p=None, top_k=None))
            with self.torch.inference_mode():
                outputs = self.model.generate(**inputs, **settings)
            self.torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            for r, length, ids in zip(batch, inputs.attention_mask.sum(1).tolist(),
                                      outputs[:, inputs.input_ids.shape[1]:].tolist(), strict=True):
                end = next((j for j,t in enumerate(ids) if t in self.eos), None)
                if end is not None:
                    ids = ids[:end+1]
                record = dict(**r, output=self.tokenizer.decode(ids, skip_special_tokens=True),
                              input_tokens=length, output_tokens=len(ids), hit_limit=end is None,
                              temperature=temperature, batch_seconds=seconds, batch_size=len(batch),
                              allocated_seconds=seconds/len(batch))
                results.append(record)
                self.calls.append(record)
                with (self.out/'calls.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(record, ensure_ascii=False)+'\n')
            print(batch[0]['stage'], i+len(batch), '/', len(requests), flush=True)
        return results
