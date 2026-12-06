# 可验收的课程申请助手

课件物理第135页（页脚133/136）。正式报告见 [REPORT.md](REPORT.md)，需求与验收阈值见 [PROTOCOL.md](PROTOCOL.md)。

从仓库根目录运行。使用L4-Page130/requirements.txt安装依赖；共享推理适配器为L4-Page130/runtime.py。两份作业一起保留在同一根目录。

```bash
python3 -m unittest discover -s L4-Page135 -v
python3 L4-Page135/replay.py
model=/path/to/models/Qwen2.5-7B-Instruct
# 尚无权重时先下载，随后核对results/model-manifest.json的文件哈希
# python3 L4-Page130/fetch_model.py --size 7B --out "$model" \
#   --manifest L4-Page135/replay/model-manifest.json
for split in dev test; do
  CUDA_VISIBLE_DEVICES=0 python3 L4-Page135/assistant.py evaluate \
    --model "$model" --split "$split" --out "L4-Page135/replay/$split"
done
# 实际输入新请求，不需要gold字段
CUDA_VISIBLE_DEVICES=0 python3 L4-Page135/assistant.py ask \
  --model "$model" --out L4-Page135/replay/request L4-Page135/example-request.json
# 对已有答复执行同一验证门，不调用模型
python3 L4-Page135/assistant.py verify L4-Page135/example-request.json response.json
```

示例请求见本目录example-request.json；最后两条命令的请求路径可改为L4-Page135/example-request.json。ask写入answer.json和完整calls.jsonl；已有目录拒绝覆盖。输入字段、输出与失败出口在协议中定义。仅支持结构化单规则审批任务，不执行真实批准或修改记录。

results/pilot-*与pilot2-*是1.5B的两轮开发失败，原题集另存pilot-data.json。正式dev/test改用7B，测试使用四个新的业务任务，提示和验证规则不变。报告分开记录这些开销；不把模型增大计为验证机制的收益。

最终验证器冻结后另做8条验收样例，见acceptance.json；覆盖三条件、不同任务、旧版与当前规则并存、无规则等情形。已有源码可直接运行：

```bash
python3 L4-Page135/acceptance.py --model "$model"
```

此命令的results/acceptance目录已归档，复跑前请将该目录移动到其他位置；不要覆盖原始证据。无需GPU时仍可运行replay.py，重评分包含这8条。

results保存开发/测试的原始调用、基线与验证后答复、失败全集、模型与输入哈希、资源账本。重评分只用标准库，逐项比较归档分数和失败列表。最终验证器按规则输出规范化结论与补充问题，所有修正保留原答复，不算作模型答对。pilot3保留只检查不修正的版本；postprocess.json记录重用原调用的后处理哈希。复现新生成的秒数不保证逐位相同，归档评分可精确重算。
