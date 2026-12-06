# 唐诗宋词英译：明确标准和边界示例各有什么用？

《大语言模型与应用实践》L3 Part 1 第 89–90 页 · 实验报告

[GitHub 作业目录](https://github.com/0001Henry/LLM-P/tree/main/L3-Part1-Page89-90) · [运行前协议](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/PROTOCOL.md) · [逐项评分](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/results/marks.jsonl)

## 摘要

比较直接英译、加入任务标准、只加入自拟边界示例三种提示。先运行两篇开发作品，再用六篇保留作品核对译文。直接版保留 11／24 个语义点，标准版保留 8／24 个，示例版保留 14／24 个。示例版在这批样本保住了更多原意，但只有 1／6 篇分行合规。如果要把译文直接交给排版流程，直接版更省事；如果后面有人复核语义和分行，示例版可作初稿。

## 材料与评价

开发材料是柳宗元《江雪》和辛弃疾《西江月·夜行黄沙道中》。测试用三首唐诗《送元二使安西》《登鹳雀楼》《泊秦淮》和三首宋词《如梦令·昨夜雨疏风骤》《卜算子·咏梅》《清平乐·村居》。[题集](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/data.jsonl)逐篇给出作者、原文来源、实际输入和四个预定语义点。原文按本实验固定的通行用字和分行提供，不把作品标题、参考译本或判分点放到提示里。保留指未参与改提示；这些是公开名篇，模型在预训练中可能已读过。

A 只要求英译；B 加上保留意象、否定、人物关系和分行等标准；C 仅附两个自拟的中英对照，示范“否定误认”和“事情变化后状态仍在”。2026 年 11 月 30 日在 H20 上运行，三组均用 Qwen2.5-1.5B-Instruct 原始权重，BF16、Transformers 4.57.6、贪心生成、重复惩罚 1.10，最多 384 个新 token。每篇每组生成一次，无重试。

先隐藏提示组别，由 AI 助手对照原文逐篇复核[匿名译文](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/results/anonymous.json)。每个语义点按保留或未保留记 1 或 0，同义表达不扣分；分行和附加内容另计。评分衡量这些具体原意是否保留，不评价节奏与文采，也未做评阅者一致性检验。

## 结果与解释

| 提示 | 语义点／24 | 改对 | 改错 | 格式合规／6 | 输入 token | 输出 token | 生成秒数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 直接英译 | 11 | 0 | 0 | 5 | 405 | 334 | 2.140 |
| B 任务标准 | 8 | 1 | 4 | 3 | 711 | 326 | 1.765 |
| C 边界示例 | 14 | 3 | 0 | 1 | 981 | 368 | 1.996 |

改对、改错以 A 的**同诗同项**为参照。三组均未截断。C 比 A 多保留了三项：出阳关之后没有旧友，夜里在秦淮停船靠近酒家，以及熟睡没有消去酒意。比如《送元二使安西》里，A 只说向西行后无友，漏了阳关；C 译为 “beyond Yangguan”，但把四行拆成了六行。B 在《如梦令》中保留了绿叶与红花对照，却在《送元二使安西》漏了客舍和柳，并把“出阳关”译成去阳关的途中。

示例版仍有明显问题。《如梦令》只输出四行，末两句漏译；《卜算子》还留下了未译的“驿站”。共同难点也值得保留在题集中，例如《清平乐》三组都把老翁老妇误写成复数的 `old men`，没有交代吴音。B 明说要保留人物关系，模型并没有因此识别这对人物。

本次试验里，C 的输入 token 是 A 的约 2.4 倍，生成计时却略短。每组只有一个六篇批次，秒数会受输出长度分布和运行波动影响，不能据此说附示例更省算力。选提示时可以先分清用途：作初稿时留住原意更重要，交付固定版式时应优先检查完整度、行数和是否留有未译文字。下一轮适合把 B 拆开，只增加“保留每行的语义和行数”一项，看是否比整套要求更稳定。

## 复现

保留[开发输出](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/results/dev/outputs.jsonl)、[测试原始输出](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/results/test/outputs.jsonl)、[测试运行信息](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/results/test/metadata.json)、[分组密钥](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/results/review-key.json)和[汇总](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page89-90/results/summary.json)。用第 66 页目录的[生成脚本](https://github.com/0001Henry/LLM-P/blob/main/L3-Part1-Page66/run_model.py)运行本目录的配置与题集，只需把 `--experiment` 设成 `L3-Part1-Page89-90`，开发和测试各运行一次。以下命令按保存的输出重算匿名顺序和汇总，不重新调用模型：

```bash
python3 L3-Part1-Page89-90/score.py prepare
python3 L3-Part1-Page89-90/score.py summarize
```
