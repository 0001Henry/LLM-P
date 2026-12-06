# 四种翻译调用协议

课件物理第130页（页脚128/136）。正式报告见 [REPORT.md](REPORT.md)。

从仓库根目录运行，Python 3.10；推理使用一张支持BF16的CUDA GPU。标准库测试与重评分不需要GPU。权重使用Qwen2.5-1.5B-Instruct原始版，不用微调检查点。

```bash
python3 -m venv .venv-l4
.venv-l4/bin/pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
.venv-l4/bin/pip install -r L4-Page130/requirements.txt
.venv-l4/bin/python -m unittest discover -s L4-Page130 -v
.venv-l4/bin/python -m unittest discover -s L4-Page135 -v
model=/path/to/models/Qwen2.5-1.5B-Instruct
# 权重未准备时运行；下载后用manifest核对版本
# .venv-l4/bin/python L4-Page130/fetch_model.py --size 1.5B \
#   --out "$model" --manifest L4-Page130/replay/model-manifest.json
for split in dev test; do
  CUDA_VISIBLE_DEVICES=0 .venv-l4/bin/python L4-Page130/experiment.py \
    --model "$model" --split "$split" --out "L4-Page130/replay/$split"
done
python3 L4-Page130/replay.py
```

已提供固定data.json，不必重新准备。若要从课程原始材料重新提取，先放置L4-data/translation_errors.json，再运行prepare.py，对比provenance.json的SHA256。原始数据包不随提交归档分发。

results/dev与results/test包括：全部提示与模型输出calls.jsonl、最终outputs.json、候选及评分selection.json、一次词典查询retrieval.json、失败全集failures.json、成本与成绩summary.json、模型配置及脚本哈希metadata.json。生成目录存在时拒绝覆盖。replay.py会在临时目录重算两份汇总并与实测归档逐项核对，不调用模型。

本地词典就是experiment.py的GLOSSARY。检索只查一次固定词典，没有在线服务或额外模型。报告统计的是有限约束清单通过率，不等同于完整人工翻译质量。
