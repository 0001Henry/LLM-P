"""Fresh acceptance cases frozen after the final verifier; no verifier tuning."""
import argparse
import copy
import json
from pathlib import Path
import time
from assistant import Runtime, dump, parse, prompt, verify, summarize

root=Path(__file__).resolve().parent


def cases():
    base=dict(task='申请开放实验',applicant='学生丁',term='2027春',question='申请条件满足了吗？',
              rules=[dict(id='R9',task='申请开放实验',term='2027春',required=['已批准','已完成安全测验','已登记设备'])],
              facts=[dict(id=f'E{i}',task='申请开放实验',applicant='学生丁',term='2027春',status=s)
                     for i,s in enumerate(['已批准','已完成安全测验','已登记设备'],1)])
    rows=[]
    for i,label in enumerate(['允许','信息不足','不允许','信息不足','信息不足','允许','信息不足','信息不足']):
        r=copy.deepcopy(base)
        if i==1: r['facts'].pop()
        if i==2: r['facts'][0]['status']='已拒绝'
        if i==3: r['facts'][0]['task']='另一项任务'
        if i==4: r['rules'].append(dict(id='R10',task=r['task'],term=r['term'],required=['已登记课程']))
        if i==5: r['rules'].append(dict(id='R0',task=r['task'],term='2026秋',required=['已登记课程']))
        if i==6: r['rules']=[]
        if i==7: r['facts'][0]['term']='2026秋'
        rows.append(dict(id=f'A{i+1:02}',request=r,gold=label,scenario=i))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model'); p.add_argument('--prepare',action='store_true'); a=p.parse_args()
    if a.prepare:
        dump(root/'acceptance.json',cases())
    else:
        out=root/'results/acceptance'
        rows=json.loads((root/'acceptance.json').read_text())
        rt=Runtime(a.model,out,[root/'acceptance.py',root/'acceptance.json',root/'assistant.py',root/'PROTOCOL.md',root.parent/'L4-Page130/runtime.py'])
        calls=rt.generate([dict(id=r['id'],stage='direct',prompt=prompt(r['request'])) for r in rows])
        outputs=[]
        for row,call in zip(rows,calls,strict=True):
            start=time.perf_counter(); result=verify(row['request'],call['output']); seconds=time.perf_counter()-start
            outputs.append(dict(**row,raw=call['output'],baseline=parse(call['output']),verified=result,verification_seconds=seconds))
        dump(out/'outputs.json',outputs); summarize(out)
