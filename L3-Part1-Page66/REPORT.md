# 把条件拆开写，模型就能判得更准吗？

《大语言模型与应用实践》L3 Part 1 第 66 页 · 研究练习

[GitHub 作业目录](https://github.com/0001Henry/LLM-P/tree/main/L3-Part1-Page66) · [运行前协议](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/PROTOCOL.md) · [逐题结果](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/results/summary.json)

## 摘要

开发集有一道题只给了录音间预约规则，没有给当天的占用状态。模型把“没有公布占用”当成“房间空闲”，误判为允许。围绕这类错误，用同一模型比较直接判定、先拆条件和长度相近的抄写对照。在 24 道保留题上，三组按原评分规则分别答对 9、8、15 道。拆条件没改善复杂题，还增加了输出长度；抄写组的主要优势是按要求把结论放在末行。

## 实验设计

使用合成的中文规则，任务是判断申请“允许”“不允许”还是“信息不足”。开发集 6 题，用于观察实际失败和确认流程；测试集 24 题，包含 6 道简单题、18 道涉及否定、例外、期限或未知事实的复杂题。两组按关系模板分开，不把同一模板换个人名后放进测试。标准答案、三组提示和评价判据在首次运行前写入[协议](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/PROTOCOL.md)和[题集](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/data.jsonl)，文件哈希保存在运行元数据里。

三组共用模型、输入材料和最后一行的输出要求。A 直接判定，B 先列条件、未知项和例外，C 只抄材料标题和一句原文。B 和 C 的提示长度接近，C 不指引模型推理。预先约定：B 必须在复杂题上比另外两组各多答对至少两道，且不损害简单题，才支持“分步本身有效”。

2026 年 11 月 30 日在 H20 上运行，使用 Qwen2.5-1.5B-Instruct 原始权重，不使用第 226 页的微调检查点。Transformers 4.57.6，BF16、贪心生成，重复惩罚 1.10，每条最多 192 个新 token，每题每组只运行一次。按最终行的规定格式自动评分，格式出错单独列数。

## 结果与解释

| 提示 | 正确／24 | 简单题／6 | 复杂题／18 | 格式错 | 输入 token | 输出 token | 生成秒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 直接判定 | 9 | 3 | 6 | 11 | 2990 | 599 | 4.885 |
| B 拆条件 | 8 | 2 | 6 | 5 | 3974 | 1698 | 6.965 |
| C 抄写对照 | 15 | 4 | 11 | 0 | 4022 | 452 | 2.671 |

三组均未达到截断上限。B 相对 A 改对 2 道、改错 3 道，未达到预定判据。C 相对 A 改对 6 道、没有改错，但这里的“对”包括格式。事后再做一次诊断：允许从任意行读取唯一、不冲突的 `结论`，除此以外维持原来的判定标准。诊断下 A、B、C 分别答对 15、9、15 道。C 的正式成绩比 A 高，主要因为把结论放对了位置；二者答对的题也不完全相同。抄写可能让模型重新注意到某句事实，C 不能单独量出提示变长的影响。

逐题看，B 有时列出了条件，却没有保持原文事实。T16 明说访客已经出示施工单，负责人也陪同；B 在分析里写成两项俱无，最终答“信息不足”，A 则答“允许”。T10 的规则允许持证或由老师陪同，B 虽提到陪同，最后还是把证件当成唯一条件。开发题 D05 上，B 确实纠正了“未知等于空闲”的判断，但把正确结论写在解释之前，正式评分仍未通过。

就这批材料，没必要保留 B：输出 token 约是 A 的 2.8 倍，复杂题没有多答对。若任务要求交给程序自动读取，优先把标签和解释分开，再测试格式修订。若目标是改善条件推理，下一轮可让模型引用支持每项事实的原句，专门看它能不能少写反事实，而不是要求它写更多步骤。

## 复现

模型输出与成本：[开发集](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/results/dev/outputs.jsonl)、[测试集](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/results/test/outputs.jsonl)、[测试配置](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/results/test/metadata.json)。计时是 GPU 批次生成时间，不含加载和评分；输入 token 不计 padding，输出包含实际终止标记。题集是教学自拟材料，不调用外部 API。

```bash
# 从仓库根目录运行；model 改成机器上实际的权重目录
model=/path/to/models/Qwen2.5-1.5B-Instruct
task=L3-Part1-Page66
for split in dev test; do
  CUDA_VISIBLE_DEVICES=0 python3 "$task/run_model.py" --experiment "$task" \
    --model "$model" --out "$task/replay/$split" --split "$split"
done
# 使用归档的原始输出重算分数，不覆盖推理结果
python3 "$task/score.py"
```
