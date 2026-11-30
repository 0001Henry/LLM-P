"""Join evaluations by question and verify the numeric GRPO trace."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from statistics import mean, stdev

from math_data import is_correct, load


def compare(before, after, before_name, after_name):
    assert [(r['question'], r['solution']) for r in before] == [(r['question'], r['solution']) for r in after]
    pairs = list(zip(before, after))
    counts = Counter((a['correct'], b['correct']) for a, b in pairs)
    both_parsed = [(a, b) for a, b in pairs if a['parsed'] is not None and b['parsed'] is not None]
    both_parsed_counts = Counter((a['correct'], b['correct']) for a, b in both_parsed)
    added, lost = counts[False, True], counts[True, False]
    rng = random.Random(42)
    deltas = [int(b['correct']) - int(a['correct']) for a, b in pairs]
    scores = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(5000))
    return {'both_correct': counts[True, True], f'only_{before_name}': lost, f'only_{after_name}': added,
            'both_wrong': counts[False, False], 'delta': mean(deltas),
            'both_parsed': len(both_parsed), f'only_{before_name}_both_parsed': both_parsed_counts[True, False],
            f'only_{after_name}_both_parsed': both_parsed_counts[False, True],
            'paired_bootstrap_95': [scores[125], scores[4874]]}


def trace(path):
    steps = {}
    max_error = 0.0
    for row in load(path):
        if isinstance(row['prompt'], list):
            reward_key = next(k for k in ('GSM8KExact', 'hw_gsm8k_exact') if k in row)
            keys = ['prompt', 'completion', 'advantages', 'step', 'solution', reward_key]
            records = [dict(zip(keys, values)) for values in zip(*(row[k] for k in keys), strict=True)]
            if not records:
                continue
            (step,) = {int(r['step']) for r in records}
            if step in steps and steps[step] != records:
                raise ValueError(f'Inconsistent duplicate rollout at step {step}')
            steps[step] = records
        else:
            steps.setdefault(int(row['step']), []).append(row)
    grouped = [record for step in sorted(steps) for record in steps[step]]
    if len(grouped) % 4 or not grouped:
        raise ValueError('Expected complete groups of four logged responses')
    rewards = []
    example = None
    for i in range(0, len(grouped), 4):
        group = grouped[i:i + 4]
        if len({r['prompt'] for r in group}) != 1 or len({r['step'] for r in group}) != 1:
            raise ValueError(f'Unexpected prompt or step grouping: {i}')
        reward_key = next(k for k in ('GSM8KExact', 'hw_gsm8k_exact') if k in group[0])
        pts = [r[reward_key] for r in group]
        # The Qwen template includes the stop token in the decoded training log, not the reward input.
        rescored = [float(is_correct(r['completion'].rstrip().removesuffix('<|im_end|>'), r['solution']))
                    for r in group]
        if pts != rescored:
            raise ValueError(f'Logged rewards do not match the verifier: {i}')
        adv = [(r - mean(pts)) / (stdev(pts) + 1e-4) for r in pts]
        max_error = max(max_error, *(abs(a - r['advantages']) for a, r in zip(adv, group)))
        rewards.append(sum(pts))
        if example is None and 0 < sum(pts) < 4:
            example = {'step': group[0]['step'], 'prompt': group[0]['prompt'], 'solution': group[0]['solution'], 'samples': [
                {'completion': r['completion'], 'reward': r[reward_key],
                 'logged_advantage': r['advantages'], 'computed_advantage': a} for r, a in zip(group, adv)]}
    if not math.isfinite(max_error) or max_error > 1e-5:
        raise ValueError(f'Trace disagrees with group normalization: {max_error}')
    return {'groups': len(rewards), 'completions': len(grouped), 'mixed_groups': sum(0 < n < 4 for n in rewards),
            'group_correct_counts': dict(sorted(Counter(rewards).items())),
            'mean_reward': sum(rewards) / len(grouped), 'maximum_advantage_error': max_error, 'mixed_example': example}


def training(path):
    logs = load(path)
    rows = [r for r in logs if 'loss' in r]
    (end,) = (r for r in logs if 'train_loss' in r)
    if len(rows) != int(end['global_step/max_steps'].split('/')[0]):
        raise ValueError(f'Missing training steps in {path}')
    result = {'steps': len(rows), 'first_loss': rows[0]['loss'], 'last_loss': rows[-1]['loss'],
              'train_loss': end['train_loss'], 'peak_reserved_gib': max(r['memory(GiB)'] for r in rows),
              'first8_loss': mean(r['loss'] for r in rows[:8]), 'last8_loss': mean(r['loss'] for r in rows[-8:]),
              'max_grad_norm': max(r['grad_norm'] for r in rows),
              'nonzero_grad_steps': sum(r['grad_norm'] > 0 for r in rows)}
    if 'reward' in rows[0]:
        result['rollout_tokens'] = mean(r['completions/mean_length'] for r in rows)
        result['rollout_clipped'] = mean(r['completions/clipped_ratio'] for r in rows)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    runs, logs = a.root / 'runs', a.root / 'logs'
    evals = {k: json.loads((runs / f'eval-test-{k}/summary.json').read_text())
             for k in ('original', 'warm', 'sft', 'grpo')}
    outputs = {k: load(runs / f'eval-test-{k}/outputs.jsonl') for k in evals}
    test = [(r['messages'][-1]['content'], r['solution']) for r in load(a.root / 'data/test-rl.jsonl')]
    for k, rows in outputs.items():
        assert [(r['question'], r['solution']) for r in rows] == test
        assert len(rows) == evals[k]['n'] and sum(r['correct'] for r in rows) == evals[k]['correct']
    timing = {k: json.loads((logs / f'{k}.time').read_text()) for k in ('warm', 'sft', 'grpo')}
    assert all(r['exit_code'] == 0 for r in timing.values())
    result = {'eval': evals, 'timing': timing,
              'training': {k: training(runs / k / 'logging.jsonl') for k in ('warm', 'sft', 'grpo')},
              'paired': compare(outputs['sft'], outputs['grpo'], 'sft', 'grpo'),
              'warm_to_grpo': compare(outputs['warm'], outputs['grpo'], 'warm', 'grpo'),
              'trace': trace(runs / 'grpo/completions.jsonl')}
    assert result['trace']['groups'] == 128 and result['trace']['completions'] == 512
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
