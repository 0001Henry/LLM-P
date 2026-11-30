# 大语言模型后训练技术的演进

对应 L3 Part 2 第 226 页。实跑采用 ms-swift，比较 GSM8K 数学题上的继续 SFT 与 GRPO。三个开源实现用于源码对照，不把代码阅读说成跑分复现。

- [研究报告（Markdown）](REPORT.md) · [打印版（PDF）](REPORT.pdf)
- [三个开源实现的源码分析](SOURCE_ANALYSIS.md)
- [2022–2026 年技术演进图](timeline.svg)
- [课程项目 GitHub](https://github.com/0001Henry/LLM-P)

## 工作目录

复现时另建一个工作目录。`code/` 放本目录的脚本，`models/` 放原模型和共同 SFT 权重，`data/` 放 GSM8K 数据和固定划分，`sources/` 记录下载来源，`runs/` 保存检查点、评测输出和 GRPO 轨迹，`logs/` 保存命令与耗时。权重、原数据和虚拟环境不加入 Git。

## 复现顺序

从本作业的源码目录开始。可通过 `WORK_DIR` 指定存储空间充足的工作目录。实验使用 Python 3.10、PyTorch 2.7.1 的 CUDA 11.8 wheel 和一张 NVIDIA H20，不需要 vLLM 或 Ray。

```bash
work_dir=${WORK_DIR:-../page226-work}
mkdir -p "$work_dir/code/results"
cp ./*.py ./*.sh requirements.txt "$work_dir/code/"
cp results/downloads.json "$work_dir/code/results/"
cd "$work_dir"
python3 -m venv .venv
mkdir -p cache/pip cache/tmp
export PIP_CACHE_DIR="$PWD/cache/pip" TMPDIR="$PWD/cache/tmp"
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple sympy==1.14.0
.venv/bin/pip install -i https://download.pytorch.org/whl/cu118 torch==2.7.1
.venv/bin/pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r code/requirements.txt
python3 code/fetch.py "$PWD" --lock code/results/downloads.json
python3 code/math_data.py "$PWD/data"
python3 -m unittest discover -s code -v
```

示例使用编号为 0 的 GPU，可通过 `CUDA_VISIBLE_DEVICES` 选择其他可用卡。`warm`、`sft`、`grpo` 的输出目录存在时会拒绝覆盖；需复跑请先将旧结果归档。`smoke` 只跑两步用于兼容性检查，不计入正式结果。

```bash
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
bash code/train.sh "$PWD" warm
bash code/train.sh "$PWD" merge
bash code/train.sh "$PWD" smoke
bash code/train.sh "$PWD" sft
bash code/train.sh "$PWD" grpo
bash code/eval_all.sh "$PWD"
.venv/bin/python code/summarize.py "$PWD" "$PWD/runs/summary.json"
```

`eval_all.sh` 默认评测四个检查点；可追加 `warm sft grpo` 只评测指定组，也可设 `EVAL_SPLIT=dev` 用开发集。已完成的评测会保留；若更换检查点，请先归档对应的评测目录。`summarize.py` 只处理已完成的正式运行，会检查逐题配对、GRPO 奖励和组内优势，不重新训练。

随报告提供 [实测汇总](results/summary.json)、[下载校验值](results/downloads.json) 和 [依赖锁](results/requirements-lock.txt)。实验参照 [ms-swift 的 GSM8K 示例](https://github.com/modelscope/ms-swift/blob/104048e374b954b4df6961f83f77392031f38fb0/examples/train/grpo/internal/qlora.sh) 选择数学任务，实际运行用本目录的 BF16 LoRA、数据划分和数值奖励，并非直接复用其 QLoRA 配置。

[运行记录归档](results/run-evidence.tar.gz) 包含训练命令、配置、逐步损失、GRPO 采样日志和四组逐题评测。归档中的 `${PROJECT_DIR}` 表示运行目录；权重和本机文件所有者信息不打包。回到作业源码目录后，可用标准 Python 重算汇总，无需 GPU：

```bash
scratch=$(mktemp -d)
tar -xzf results/run-evidence.tar.gz -C "$scratch"
python3 summarize.py "$scratch" "$scratch/summary.json"
diff -u results/summary.json "$scratch/summary.json"
```

## 文件

| 文件 | 用途 |
| --- | --- |
| `fetch.py` | 下载 ModelScope 权重和原始 GSM8K，保存版本与 SHA256 |
| `math_data.py` / `reward.py` | 固定切分、数值判分和 ms-swift 奖励插件 |
| `train.sh` / `run_timed.py` | 运行预热、合并和两条训练分支；记录耗时 |
| `evaluate.py` / `eval_all.sh` | 固定解码设定，保存每道题的生成和判分 |
| `summarize.py` | 同题比较、重算优势和输出汇总 |
| `export_evidence.py` | 导出运行记录，用占位符替代工作目录 |
