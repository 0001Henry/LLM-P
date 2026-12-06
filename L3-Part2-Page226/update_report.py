"""Populate only the measured result sections from the experiment summary."""
import json
from pathlib import Path
import re
import sys


def update(report, summary):
    text = report.read_text(encoding='utf-8')
    evals, timing, paired, trace, train = (summary[k] for k in ('eval', 'timing', 'paired', 'trace', 'training'))
    from_warm = summary['warm_to_grpo']
    comparisons = ['| 检查点 | 正确 / 测试数 | 正确率 | 可解析数 | 截断数 | 平均输出 token |',
                   '| --- | ---: | ---: | ---: | ---: | ---: |']
    for key, label in [('original', '原 Instruct'), ('warm', '共同 SFT 起点'),
                       ('sft', '继续 SFT'), ('grpo', 'GRPO')]:
        row = evals[key]
        comparisons.append(f"| {label} | {row['correct']} / {row['n']} | {row['accuracy']:.2%} | "
                           f"{row['parsed']} | {row['hit_limit']} | {row['mean_output_tokens']:.1f} |")
    ci = paired['paired_bootstrap_95']
    warm_ci = from_warm['paired_bootstrap_95']
    original, warm = evals['original'], evals['warm']
    t_sft, t_grpo = (timing[k]['wall_seconds'] for k in ('sft', 'grpo'))
    ratio = t_grpo / t_sft
    result = '\n'.join(comparisons) + f'''

原模型只有 {original['parsed']} 条回答能按约定解析，预热后增加到 {warm['parsed']} 条；截断也从 {original['hit_limit']} 条降到 {warm['hit_limit']} 条。因此，表中原模型到预热的差距不能直接解释成数学能力的提升。后续比较以相同的预热检查点为起点。

测试每题只生成一次，上限 {evals['grpo']['max_new_tokens']} 个新 token。与共同起点相比，GRPO 在 {from_warm['only_grpo']} 道题上由错变对，{from_warm['only_warm']} 道由对变错，正确率变化为 {from_warm['delta']*100:+.2f} 个百分点。按题配对重抽样得到的 95% 区间为 [{warm_ci[0]*100:+.2f}, {warm_ci[1]*100:+.2f}] 个百分点。

GRPO 与继续 SFT 的正确率差为 {paired['delta']*100:+.2f} 个百分点，95% 配对区间为 [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] 个百分点。只看两组都能解析的题，{paired['only_grpo_both_parsed']} 道仅 GRPO 答对，{paired['only_sft_both_parsed']} 道仅继续 SFT 答对，说明分差不只是答案格式造成的。

在一张 H20 上，预热 SFT、继续 SFT、GRPO 分别用时 {timing['warm']['wall_seconds']:.1f}、{t_sft:.1f}、{t_grpo:.1f} 秒，GRPO 约为继续 SFT 的 {ratio:.1f} 倍。两个分支峰值显存预留分别为 {train['sft']['peak_reserved_gib']:.2f} 与 {train['grpo']['peak_reserved_gib']:.2f} GiB。墙钟时间包括启动和保存，不含下载与独立评测。

继续 SFT 的前 8／后 8 步平均 token 损失为 {train['sft']['first8_loss']:.4f}／{train['sft']['last8_loss']:.4f}。GRPO 的平均策略损失为 {train['grpo']['train_loss']:.5g}，{train['grpo']['nonzero_grad_steps']}/{train['grpo']['steps']} 步记录到非零梯度。两种损失不能直接比较；在每批采样只做一次更新且组内优势中心化时，GRPO 损失数值近零并不等于没有更新。

GRPO 日志有 {trace['groups']} 组、{trace['completions']} 份回答，其中 {trace['mixed_groups']} 组同时有正确和错误答案，为组内比较提供了非零信号。日志奖励均值 {trace['mean_reward']:.3f} 是训练时随机采样的结果，与上表的独立贪心测试不可直接比较。重算每组优势，与框架日志的最大绝对差为 `{trace['maximum_advantage_error']:.2e}`。
'''
    example = trace['mixed_example']
    if example:
        rs = ', '.join(f"{i['reward']:.0f}" for i in example['samples'])
        advs = ', '.join(f"{i['logged_advantage']:.4f}" for i in example['samples'])
        result += (f'\n例如，第 {example["step"]} 步有一题的四个奖励为 `[{rs}]`，日志优势为 `[{advs}]`。'
                   '完整提示、回答与复算值见 [实测汇总]'
                   '(https://github.com/0001Henry/LLM-P/blob/main/L3-Part2-Page226/results/summary.json)。\n')
    group_counts = {float(k): v for k, v in trace['group_correct_counts'].items()}
    all_right, all_wrong = group_counts.get(4, 0), group_counts.get(0, 0)
    changed = from_warm['only_warm'] + from_warm['only_grpo']
    changed_parsed = from_warm['only_warm_both_parsed'] + from_warm['only_grpo_both_parsed']
    interval = ('正确率差的配对区间包含零，换一批题，未必还会看到同样的变化。'
                if warm_ci[0] <= 0 <= warm_ci[1] else '正确率差的配对区间未跨零。')
    format_check = (f'对错发生变化的 {changed} 道题，前后两次输出都能解析，差别在答案数值。'
                    if changed == changed_parsed else
                    f'对错发生变化的 {changed} 道题中，有 {changed_parsed} 道前后两次输出都能解析。')
    discussion = f'''从预热检查点到 GRPO，正确率在这批题上变化了 {from_warm['delta']*100:+.2f} 个百分点。{interval} {format_check}

训练日志给出了一个线索。{trace['groups']} 道训练题里，有 {all_right} 道采样的四个答案全对，{all_wrong} 道全错。同分时，四个优势都为零；只有 {trace['mixed_groups']} 道题能提供“哪份回答更好”的信号。以四份都错的题为例，继续 SFT 有参考解法可以学习，GRPO 在这批采样中没有找到一份正确解法。两组的学习率也不同，目前还不能把分差归到某一项设置上。
'''
    for field, body in [('RESULTS', result), ('DISCUSSION', discussion)]:
        start, end = f'<!-- BEGIN {field} -->', f'<!-- END {field} -->'
        pattern = re.escape(start) + r'.*?' + re.escape(end)
        text, changed = re.subn(pattern, lambda _: start + '\n' + body.strip() + '\n' + end, text, flags=re.S)
        if changed != 1:
            raise ValueError(f'Expected exactly one section {field}')
    report.write_text(text, encoding='utf-8')


if __name__ == '__main__':
    update(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding='utf-8')))
