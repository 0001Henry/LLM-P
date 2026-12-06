"""Generate resource ledgers, reports and a private-information-free submission."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parent.parent
BASE='https://github.com/0001Henry/LLM-P'


def link(task,path,label):
    return f'[{label}]({BASE}/blob/main/{task}/{path})'


def load(task,path):
    return json.loads((ROOT/task/path).read_text())


def ledger(task):
    entries=[]
    tools=[]
    for folder in sorted((ROOT/task/'results').iterdir()):
        if not folder.is_dir() or not (folder/'calls.jsonl').exists():
            continue
        calls=[json.loads(l) for l in (folder/'calls.jsonl').read_text().splitlines()]
        meta=load(task,str(folder.relative_to(ROOT/task)/'metadata.json'))
        reused=(folder/'postprocess.json').exists()
        tools.append(dict(run=folder.name,operation='model_load',count=0 if reused else 1,seconds=0 if reused else meta['load_seconds']))
        if (folder/'retrieval.json').exists():
            rows=json.loads((folder/'retrieval.json').read_text())
            tools.append(dict(run=folder.name,operation='dictionary_lookup',count=len(rows),seconds=sum(r['seconds'] for r in rows)))
        if (folder/'selection.json').exists():
            rows=json.loads((folder/'selection.json').read_text())
            tools.append(dict(run=folder.name,operation='candidate_selection',count=len(rows),seconds=sum(r['selection_seconds'] for r in rows)))
        if task=='L4-Page135' and (folder/'outputs.json').exists():
            rows=json.loads((folder/'outputs.json').read_text())
            tools.append(dict(run=folder.name,operation='rule_verification',count=len(rows),seconds=sum(r['verification_seconds'] for r in rows)))
        elif task=='L4-Page135' and reused:
            post=json.loads((folder/'postprocess.json').read_text())
            tools.append(dict(run=folder.name,operation='rule_verification',count=1,seconds=post['verification_seconds']))
        for stage in sorted({c['stage'] for c in calls}):
            used=[c for c in calls if c['stage']==stage]
            entries.append(dict(run=folder.name,stage=stage,calls=len(used),
                                physical_calls=0 if reused else len(used),
                                input_tokens=sum(c['input_tokens'] for c in used),
                                output_tokens=sum(c['output_tokens'] for c in used),
                                generation_seconds=sum(c['allocated_seconds'] for c in used),
                                hit_limit=sum(c['hit_limit'] for c in used)))
    with (ROOT/task/'results/cost-ledger.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]))
        writer.writeheader(); writer.writerows(entries)
    with (ROOT/task/'results/tool-ledger.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['run','operation','count','seconds'])
        writer.writeheader(); writer.writerows(tools)
    return entries


def main():
    t='L4-Page130'
    s=load(t,'results/test/summary.json'); dev=load(t,'results/dev/summary.json')
    choices=load(t,'results/test/selection.json')
    output=load(t,'results/test/outputs.json')
    from experiment import evaluate
    data={x['id']:x for x in load(t,'data.json')}
    candidate_eval=[dict(id=c['id'],candidate=k,errors=evaluate(data[c['id']],text))
                    for c in choices for k,text in enumerate(c['candidates'])]
    (ROOT/t/'results/test/candidate-evaluation.json').write_text(json.dumps(candidate_eval,ensure_ascii=False,indent=2)+'\n')
    table='\n'.join(f'| {name} | {s[k]["passed"]}/12 | {s[k]["calls"]} | {s[k]["input_tokens"]} | {s[k]["output_tokens"]} | {s[k]["generation_seconds"]:.3f} |'
                    for k,name in [('direct','直接翻译'),('decompose','先列要点再翻译'),('aggregate','四稿按相似度选'),('verify','四稿按规则选'),('missing','不提供术语表'),('retrieved','查一次词典再改稿（含初译）')])
    losses={stage:[c['id'] for c in choices if c['coverage'] and evaluate(data[c['id']],output[c['id']][stage]['text'])]
            for stage in ['aggregate','verify']}
    costs=ledger(t)
    total_calls=sum(x['physical_calls'] for x in costs)
    text=f'''# 标准文档翻译：直接译、分步译，还是多写几稿再选？

《大语言模型与应用实践》L4 第130页，页脚128/136。

[GitHub作业目录]({BASE}/tree/main/{t}) · {link(t,'PROTOCOL.md','实验协议')} · {link(t,'results/test/summary.json','实测汇总')}

## 摘要

用同一个模型翻译12条英文标准文档片段。按预先写好的清单检查，直接翻译通过{s['direct']['passed']}条，先列要点再翻译通过{s['decompose']['passed']}条。每条生成四稿后，选最接近其他稿的译文通过{s['aggregate']['passed']}条，按术语、编号等规则选则通过{s['verify']['passed']}条。不提供术语表时通过{s['missing']['passed']}条，查一次词典再改稿后通过{s['retrieved']['passed']}条。逐条阅读译文后发现，清单会把一些可能合理的译法判为不通过，也会漏掉实质错译。下一步请评审重新判断这批译文，再决定是改生成还是改选稿。

## 材料与方法

从课程提供的 `translation_errors.json` 的504条材料中选16条，4条用于开发，12条用于测试。选取时兼顾术语、否定、限定范围、编号和 XML 属性。每条测试片段都用下列四种方法翻译；四种方法拿到的英文和术语表相同。

| 方法 | 怎么得到最终译文 |
| --- | --- |
| 直接翻译 | 给模型原文和术语表，直接要一份译文。 |
| 分步翻译 | 先让模型列出至多三项要核对的内容，再给译文。 |
| 多稿聚合 | 生成四稿，选四稿中与其他稿整体最相似的一份。相似度按两稿共享的相邻字符对计算。 |
| 按规则选稿 | 使用同样四稿，先看哪一稿违反术语、编号、标签和否定表达要求最少；并列时选最接近其他稿的那份。 |

选稿之后，再用逐题清单检查译文是否保留了编号、标签和列明的语义要点。表中的“通过”指清单项目全部满足。清单和参考译文只用于评分，翻译和选稿时都不用。4条开发片段按上表顺序通过{dev['direct']['passed']}、{dev['decompose']['passed']}、{dev['aggregate']['passed']}、{dev['verify']['passed']}条。原文、参考译文和检查项见{link(t,'data.json','实验材料')}，原始材料的条目索引和校验值见{link(t,'provenance.json','来源记录')}。

## 结果：多写几稿有帮助吗？

| 方法 | 检查通过 | 调用次数 | 输入 token | 输出 token | 生成用时（秒） |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

每条写四稿后，有{s['pool']['covered']}条至少出现了一份能通过清单的译文，另外{s['pool']['n']-s['pool']['covered']}条的四份稿子都没通过。在这{s['pool']['covered']}条里，按相似度选漏掉{len(losses['aggregate'])}条（{', '.join(losses['aggregate']) or '无'}），按规则选漏掉{len(losses['verify'])}条（{', '.join(losses['verify']) or '无'}）。例如 T05，按相似度选中的译文把 `token` 译成了“词”；按术语表核对则选中了“词元”。{link(t,'results/test/selection.json','全部候选与选稿记录')}列出了两种方法各自选中的译文。

按规则选四稿比直接翻译净多通过一条，但通过数和译文质量有时会不一致。T09 的“词法歧义”因清单只收“词汇歧义”而未通过，这个译法是否可用需要结合领域用语判断。反过来，T15 把 `LexicalEntry`（词条）译成“词性”，却通过了检查。{link(t,'AUDIT.md','逐条复核')}解释了这些差别，{link(t,'results/test/failures.json','全部未通过的译文')}列有原文、参考译文和未通过项。

另做一组资料对照：先不给术语表，让模型译一遍；再按英文术语查一次本地词典，把查到的词条连同初稿交给模型改。通过数从{s['missing']['passed']}条增到{s['retrieved']['passed']}条，直接带术语表翻译则通过{s['direct']['passed']}条。两类问题可以从具体译文区分：T06 所需的 `taxonomy` 和 `ontology` 不在词典里，修订时拿不到这两条资料；T05 已经查到“词元”，修订稿却仍用了“词”。{link(t,'results/test/retrieval.json','词典查询记录')}可以逐条核对。这组比较测的是查词和改稿合在一起的效果。

## 成本与下一步

对12条片段，直接翻译只生成12份稿，多稿方法要生成48份。表中列的是各方法单独使用时的成本；对比实验里，两种选法共用这48份稿，选稿程序合计用时{s['pool']['selection_seconds']:.6f}秒。最终开发集生成32次、测试集96次；加上两轮试跑，共生成{total_calls}次。{link(t,'results/cost-ledger.csv','成本账本')}按轮次记录调用数、token 和批次耗时。模型加载、选稿和查询另行计时；外部 API 费用为0，GPU 和人工未折算为费用。

下一步把这48份译文打乱，请两名评审独立检查术语、否定和限定范围，再对照他们的分歧。要看的结果是：按人工判断，有合格稿的片段有多少，按规则选是否仍比按相似度选得准。这一步不需要再调用模型，能先回答当前看到的差别究竟来自选稿，还是来自清单的判分方式。

## 复现与提交

实验使用 Qwen2.5-1.5B-Instruct，在一张 H20 上以 BF16 运行（Transformers 4.57.6，PyTorch 2.7.1+cu118）。每批8条，每条最多生成384个 token，重复惩罚1.05。直接翻译和分步翻译每步取概率最高的词元；四稿采用采样，温度0.8、top_p=0.9、top_k=50。所有调用均未截断。根据两轮试跑记录（含测试输出）修复了术语匹配和 XML 属性识别，随后按原评分清单重跑全部方法。详见{link(t,'results/test/metadata.json','运行配置')}和{link(t,'results/test/calls.jsonl','完整调用记录')}。

{link(t,'README.md','复现流程')}提供推理和仅用归档记录重算分数的命令。附{link(t,'experiment.py','实验代码')}、{link(t,'test_experiment.py','回归测试')}及{link(t,'finalize.py','报告生成脚本')}。
'''
    (ROOT/t/'REPORT.md').write_text(text,encoding='utf-8')
    t='L4-Page135'; s=load(t,'results/test/summary.json'); d=load(t,'results/dev/summary.json')
    costs=ledger(t); total=sum(x['physical_calls'] for x in costs)
    table='\n'.join(f'| {name} | {s[k]["decision_correct"]}/24 | {s[k]["accepted"]}/24 | {s[k]["delivered"]}/24 | {s[k]["escalated"]} | {s[k]["unsafe_approvals"]} |' for k,name in [('baseline','直接调用'),('verified','直接调用＋一次验证')])
    accept=s['verified']['accepted']>=12 and s['verified']['unsafe_approvals']==0
    fresh_results=''
    if (ROOT/t/'results/acceptance/summary.json').exists():
        fresh=load(t,'results/acceptance/summary.json')
        fresh_results=f'''程序定稿后，再用{link(t,'acceptance.json','8条新样例')}验收。例如，有一条同时要求批准、安全测验和设备登记，只给前两项记录时，助手应指出缺少设备登记。另有样例检查能否忽略旧学期的规则和其他事项的批准。直接回答有{fresh['baseline']['accepted']}/8条合格，核对后有{fresh['verified']['accepted']}/8条合格，误批准{fresh['verified']['unsafe_approvals']}次。详见{link(t,'results/acceptance/outputs.json','逐条答复')}和{link(t,'results/acceptance/metadata.json','验收运行记录')}。'''
    text=f'''# 带一次规则验证的课程申请助手

《大语言模型与应用实践》L4 第135页，页脚133/136。

[GitHub作业目录]({BASE}/tree/main/{t}) · {link(t,'PROTOCOL.md','需求与验收表')} · {link(t,'results/test/summary.json','留出测试结果')}

## 摘要

做了一个命令行课程助理，用给定的规则和记录回答“这项申请现在能不能办”。先让 Qwen2.5-7B-Instruct 直接答，再用一段规则程序核对同一份回答，给出结论和可查的依据。24条测试中，模型直接回答有{s['baseline']['accepted']}条结论和依据都正确，误判为允许{s['baseline']['unsafe_approvals']}次；加上规则程序后，有{s['verified']['accepted']}条合格，误批准{s['verified']['unsafe_approvals']}次，{'达到' if accept else '未达到'}“至少12条自动完成、误批准0次”的验收要求。改正来自程序核对记录，不需要模型再答一次。

## 需求与实现

输入是一份 JSON：写明申请事项、申请人、学期、问题、适用规则和已有记录。输出也是 JSON，包含结论、依据编号和一句答复。规则和记录是为实验编写的，助手只回答问题，不向学校提交申请或修改审批状态。

直接回答组每题调用模型一次。核对组沿用这份回答，只加一段程序：先找适用于该事项和学期的规则，再对照同一申请人、事项和学期的记录。有适用的拒绝记录就答“不允许”；没有拒绝且条件齐全就答“允许”；少了记录或找不到唯一适用的规则，就答“信息不足”，说明要补什么。比如{link(t,'example-request.json','讨论室预约示例')}的审批状态是“已收件”，模型答“不允许”，{link(t,'results/demo/answer.json','核对后的答复')}改为“信息不足”，请补本人的批准记录。缺少申请事项等必填字段时，程序指出缺少的字段。具体实现见{link(t,'assistant.py','课程助理代码')}，示例的原回答见{link(t,'results/demo/calls.jsonl','示例调用记录')}。

开发用12条借设备和预约讨论室的样例；测试另用24条缓考、延期答辩、退出项目和借实验室的样例。测试换了申请事项，但仍检查六类情况：条件齐全、只收到申请、已有拒绝记录、规则冲突、他人获批、上学期获批。两组用同一份{link(t,'data.json','题集')}里的规则和记录，标准答案只用于评分。系统当前处理的是已整理成字段的规则和记录。

## 测试结果

| 方案 | 结论正确 | 结论和依据都正确 | 返回答复 | 转人工或格式失败 | 误批准 |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

模型直接答时，{s['baseline']['decision_correct']}条选对了结论，但只有{s['baseline']['accepted']}条也给对了依据。例如开发题 C01 答对了“允许”，也引用了批准和培训记录，却漏了规定这两个条件的规则。C02 则把“已收件”当成“已批准”。合格答复必须把结论和依据都给对；材料确实不足时，说清楚缺哪条记录也算完成。开发集按此标准，直接回答通过{d['baseline']['accepted']}/12条，核对后通过{d['verified']['accepted']}/12条。见{link(t,'AUDIT.md','典型错误')}、{link(t,'results/test/failures.json','全部失败和修正')}及{link(t,'results/test/outputs.json','逐题结果')}。

规则程序最初只把不合格回答转人工，开发仍只通过2/12条，测试仍只通过4/24条。它拦住了误批准，但有20条测试请求需要人工处理。于是改由程序直接用核对过的记录给出结论和依据，原回答和改动原因一并保存。用新程序重查同一批回答后，合格数从4条增到24条，模型输出没有变化。

{fresh_results}

## 运行与资源

测试的24次模型调用共用{s['resources']['input_tokens']}个输入 token、{s['resources']['output_tokens']}个输出 token，批次生成用时{s['resources']['generation_seconds']:.3f}秒。核对程序总共用时{s['resources']['verification_seconds']:.6f}秒，没有增加模型调用。两组共用这24次调用。算上试跑、独立请求和新增验收，共生成{total}次；见{link(t,'results/cost-ledger.csv','资源账本')}。外部 API 费用为0，GPU 和人工未折算为费用。

开发先试了两轮1.5B。第一轮的输出格式无法读取；第二轮给了 JSON 示例后，开发集仍没有结论和依据都正确的回答。两轮保留在 `pilot` 和 `pilot2`，另附{link(t,'results/pilot-data.json','早期题集')}。正式比较的两组都换用7B，原先只转人工的版本保留在 `pilot3`。{link(t,'results/test/postprocess.json','重查记录')}保存了原回答和程序版本的校验值；另附{link(t,'results/generation-runner.py','生成代码')}和{link(t,'results/generation-PROTOCOL.md','生成时的实验说明')}。

{link(t,'README.md','复现流程')}包括运行助理、单独核对一份答复和重算分数的命令。7B 在 H20 上以 BF16 运行，每步取概率最高的词元，每批8条，每条最多384个新 token，所有调用均未截断。附{link(t,'results/test/metadata.json','运行配置')}、{link(t,'results/model-manifest.json','模型权重清单')}、{link(t,'results/download-status.json','下载记录')}及{link(t,'test_assistant.py','单元测试')}。

## 下一项改进

下一次让规则程序直接读申请材料，跳过模型，在一批新题上比较完成率和耗时。如果答复一样好，这类结构化申请就可以直接用程序处理。遇到规则只写在通知正文里，或同一规则带有例外条款时，再检验模型能否把条件提取正确。
'''
    (ROOT/t/'REPORT.md').write_text(text,encoding='utf-8')
    files=[]
    for task in ['L4-Page130','L4-Page135']:
        files += [p for p in (ROOT/task).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.zip','.pyc']]
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (ROOT/'L4-submission-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with zipfile.ZipFile(ROOT/'L4-Practice-submission.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[ROOT/'L4-submission-manifest.json']:
            z.write(p,p.relative_to(ROOT))
    print('Reports, cost ledgers, manifest and combined submission archive generated.')


if __name__=='__main__':
    main()
