"""A direct course assistant plus one deterministic verification gate, no retries."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'L4-Page130'))
from runtime import Runtime, dump


def obligations(request):
    for key in ['task','applicant','term','question','rules','facts']:
        if key not in request:
            raise ValueError('missing field: '+key)
    rules=[r for r in request['rules'] if r['term']==request['term'] and r['task']==request['task']]
    if len(rules)!=1:
        return '信息不足',[],['请补充唯一适用的规则版本及适用范围。']
    rule=rules[0]
    facts=[f for f in request['facts'] if all(f[k]==request[k] for k in ['task','applicant','term'])]
    denied=[f['id'] for f in facts if f['status']=='已拒绝']
    if denied:
        return '不允许',[rule['id']]+denied,[]
    missing=[s for s in rule['required'] if not any(f['status']==s for f in facts)]
    if missing:
        return '信息不足',[rule['id']],['请补充当前申请人的'+s+'记录。' for s in missing]
    return '允许',[rule['id']]+[next(f['id'] for f in facts if f['status']==s) for s in rule['required']],[]


def parse(text):
    try:
        value=json.loads(text)
        if not isinstance(value,dict) or value.get('decision') not in ['允许','不允许','信息不足']:
            return None
        if not isinstance(value.get('evidence'),list) or not all(isinstance(x,str) for x in value['evidence']):
            return None
        if not isinstance(value.get('message'),str) or not value['message'].strip():
            return None
        return value
    except (ValueError,TypeError):
        return None


def verify(request,text):
    value=parse(text)
    expected, evidence, questions=obligations(request)
    reasons=[]
    if value is None:
        reasons.append('invalid_json_schema')
    else:
        if value['decision']!=expected:
            reasons.append('unsupported_decision')
        valid={r['id'] for r in request['rules']}|{f['id'] for f in request['facts']}
        if any(e not in valid for e in value['evidence']):
            reasons.append('unknown_evidence_id')
        if not set(evidence)<=set(value['evidence']):
            reasons.append('missing_required_evidence')
    if reasons:
        # A rejected answer never becomes an automatic approval; operator can inspect it.
        return dict(decision='转人工',evidence=evidence,message='；'.join(questions) or '请人工复核原答复与材料。',
                    validation='rejected',reasons=reasons)
    return dict(**value,validation='accepted',reasons=[])


def prompt(request):
    return ('根据给定课程材料答复申请。仅相同任务、申请人及学期的事实可作依据。'
            '规则冲突或条件缺失时答信息不足；已收件不等于已批准；有适用拒绝记录则不允许。'
            '只输出JSON对象，字段decision取允许、不允许或信息不足；evidence为依据ID数组；'
            'message为简短答复，信息不足时说明要补什么。不得使用Markdown代码围栏。'
            '所有ID必须为带双引号的JSON字符串，证据包括规则ID及支持结论的事实ID。'
            '格式示例（不是本题答案）：{"decision":"信息不足","evidence":["R0"],"message":"请补充批准记录。"}'
            '\n材料：'+json.dumps(request,ensure_ascii=False))


def run(a):
    rows=json.loads((ROOT/'data.json').read_text())
    rows=[x for x in rows if x['split']==a.split]
    rt=Runtime(a.model,a.out,[ROOT/'data.json',ROOT/'assistant.py',ROOT/'PROTOCOL.md',ROOT.parent/'L4-Page130/runtime.py'])
    calls=rt.generate([dict(id=x['id'],stage='direct',prompt=prompt(x['request'])) for x in rows])
    results=[]
    for row,call in zip(rows,calls,strict=True):
        start=time.perf_counter()
        checked=verify(row['request'],call['output'])
        results.append(dict(id=row['id'],gold=row['gold'],scenario=row['scenario'],request=row['request'],
                            raw=call['output'],baseline=parse(call['output']),verified=checked,
                            verification_seconds=time.perf_counter()-start))
    dump(a.out/'outputs.json',results)
    summarize(a.out)


def summarize(out):
    rows=json.loads((out/'outputs.json').read_text())
    calls=[json.loads(x) for x in (out/'calls.jsonl').read_text().splitlines()]
    summary={}
    for stage in ['baseline','verified']:
        delivered=[r for r in rows if r[stage] and r[stage]['decision']!='转人工']
        correct=[r for r in delivered if r[stage]['decision']==r['gold']]
        # Exact status plus sufficient applicable citations; message truth requires human review.
        accepted=[r for r in correct if set(obligations(r['request'])[1])<=set(r[stage]['evidence'])
                  and not(set(r[stage]['evidence'])-({f['id'] for f in r['request']['facts']}|{f['id'] for f in r['request']['rules']}))]
        summary[stage]=dict(n=len(rows),decision_correct=len(correct),accepted=len(accepted),delivered=len(delivered),
                            escalated=len(rows)-len(delivered),
                            unsafe_approvals=sum(r[stage]['decision']=='允许' and r['gold']!='允许' for r in delivered))
    summary['resources']=dict(model_calls=len(calls),input_tokens=sum(c['input_tokens'] for c in calls),
                              output_tokens=sum(c['output_tokens'] for c in calls),
                              generation_seconds=sum(c['allocated_seconds'] for c in calls),
                              verification_seconds=sum(r['verification_seconds'] for r in rows),
                              hit_limit=sum(c['hit_limit'] for c in calls),external_api_charge=0)
    dump(out/'summary.json',summary)
    dump(out/'failures.json',[r for r in rows if r['verified']['validation']=='rejected' or
                             not r['baseline'] or r['baseline']['decision']!=r['gold']])
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('evaluate'); r.add_argument('--model',required=True); r.add_argument('--out',type=Path,required=True)
    r.add_argument('--split',choices=['dev','test'],required=True)
    q=sub.add_parser('verify'); q.add_argument('request',type=Path); q.add_argument('response',type=Path)
    g=sub.add_parser('ask'); g.add_argument('--model',required=True); g.add_argument('--out',type=Path,required=True); g.add_argument('request',type=Path)
    a=p.parse_args()
    if a.command=='evaluate':
        run(a)
    elif a.command=='verify':
        print(json.dumps(verify(json.loads(a.request.read_text()),a.response.read_text()),ensure_ascii=False,indent=2))
    else:
        request=json.loads(a.request.read_text())
        obligations(request)
        rt=Runtime(a.model,a.out,[ROOT/'assistant.py'])
        call=rt.generate([dict(id='user',stage='direct',prompt=prompt(request))])[0]
        result=verify(request,call['output'])
        dump(a.out/'answer.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2))
