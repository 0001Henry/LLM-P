# 带一次规则验证的课程申请助手

《大语言模型与应用实践》L4 第135页，页脚133/136。

[GitHub作业目录](https://github.com/0001Henry/LLM-P/tree/main/L4-Page135) · [需求与验收表](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/PROTOCOL.md) · [留出测试结果](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/test/summary.json)

## 摘要

做了一个命令行课程助理，用给定的规则和记录回答“这项申请现在能不能办”。先让 Qwen2.5-7B-Instruct 直接答，再用一段规则程序核对同一份回答，给出结论和可查的依据。24条测试中，模型直接回答有4条结论和依据都正确，误判为允许9次；加上规则程序后，有24条合格，误批准0次，达到“至少12条自动完成、误批准0次”的验收要求。改正来自程序核对记录，不需要模型再答一次。

## 需求与实现

输入是一份 JSON：写明申请事项、申请人、学期、问题、适用规则和已有记录。输出也是 JSON，包含结论、依据编号和一句答复。规则和记录是为实验编写的，助手只回答问题，不向学校提交申请或修改审批状态。

直接回答组每题调用模型一次。核对组沿用这份回答，只加一段程序：先找适用于该事项和学期的规则，再对照同一申请人、事项和学期的记录。有适用的拒绝记录就答“不允许”；没有拒绝且条件齐全就答“允许”；少了记录或找不到唯一适用的规则，就答“信息不足”，说明要补什么。比如[讨论室预约示例](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/example-request.json)的审批状态是“已收件”，模型答“不允许”，[核对后的答复](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/demo/answer.json)改为“信息不足”，请补本人的批准记录。缺少申请事项等必填字段时，程序指出缺少的字段。具体实现见[课程助理代码](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/assistant.py)，示例的原回答见[示例调用记录](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/demo/calls.jsonl)。

开发用12条借设备和预约讨论室的样例；测试另用24条缓考、延期答辩、退出项目和借实验室的样例。测试换了申请事项，但仍检查六类情况：条件齐全、只收到申请、已有拒绝记录、规则冲突、他人获批、上学期获批。两组用同一份[题集](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/data.json)里的规则和记录，标准答案只用于评分。系统当前处理的是已整理成字段的规则和记录。

## 测试结果

| 方案 | 结论正确 | 结论和依据都正确 | 返回答复 | 转人工或格式失败 | 误批准 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 直接调用 | 8/24 | 4/24 | 24/24 | 0 | 9 |
| 直接调用＋一次验证 | 24/24 | 24/24 | 24/24 | 0 | 0 |

模型直接答时，8条选对了结论，但只有4条也给对了依据。例如开发题 C01 答对了“允许”，也引用了批准和培训记录，却漏了规定这两个条件的规则。C02 则把“已收件”当成“已批准”。合格答复必须把结论和依据都给对；材料确实不足时，说清楚缺哪条记录也算完成。开发集按此标准，直接回答通过2/12条，核对后通过12/12条。见[典型错误](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/AUDIT.md)、[全部失败和修正](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/test/failures.json)及[逐题结果](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/test/outputs.json)。

规则程序最初只把不合格回答转人工，开发仍只通过2/12条，测试仍只通过4/24条。它拦住了误批准，但有20条测试请求需要人工处理。于是改由程序直接用核对过的记录给出结论和依据，原回答和改动原因一并保存。用新程序重查同一批回答后，合格数从4条增到24条，模型输出没有变化。

程序定稿后，再用[8条新样例](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/acceptance.json)验收。例如，有一条同时要求批准、安全测验和设备登记，只给前两项记录时，助手应指出缺少设备登记。另有样例检查能否忽略旧学期的规则和其他事项的批准。直接回答有1/8条合格，核对后有8/8条合格，误批准0次。详见[逐条答复](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/acceptance/outputs.json)和[验收运行记录](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/acceptance/metadata.json)。

## 运行与资源

测试的24次模型调用共用8011个输入 token、579个输出 token，批次生成用时3.249秒。核对程序总共用时0.000079秒，没有增加模型调用。两组共用这24次调用。算上试跑、独立请求和新增验收，共生成117次；见[资源账本](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/cost-ledger.csv)。外部 API 费用为0，GPU 和人工未折算为费用。

开发先试了两轮1.5B。第一轮的输出格式无法读取；第二轮给了 JSON 示例后，开发集仍没有结论和依据都正确的回答。两轮保留在 `pilot` 和 `pilot2`，另附[早期题集](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/pilot-data.json)。正式比较的两组都换用7B，原先只转人工的版本保留在 `pilot3`。[重查记录](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/test/postprocess.json)保存了原回答和程序版本的校验值；另附[生成代码](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/generation-runner.py)和[生成时的实验说明](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/generation-PROTOCOL.md)。

[复现流程](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/README.md)包括运行助理、单独核对一份答复和重算分数的命令。7B 在 H20 上以 BF16 运行，每步取概率最高的词元，每批8条，每条最多384个新 token，所有调用均未截断。附[运行配置](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/test/metadata.json)、[模型权重清单](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/model-manifest.json)、[下载记录](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/results/download-status.json)及[单元测试](https://github.com/0001Henry/LLM-P/blob/main/L4-Page135/test_assistant.py)。

## 下一项改进

下一次让规则程序直接读申请材料，跳过模型，在一批新题上比较完成率和耗时。如果答复一样好，这类结构化申请就可以直接用程序处理。遇到规则只写在通知正文里，或同一规则带有例外条款时，再检验模型能否把条件提取正确。
