"""Synthetic teaching requests; freeze dev and unseen task families."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def main():
    rows=[]
    # Different business tasks across splits, not just different student names.
    families=[('dev','借阅设备'),('dev','预约讨论室'),('test','申请缓考'),
              ('test','延期答辩'),('test','退出项目'),('test','借用实验室')]
    for split,task in families:
        for scenario in range(6):
            n=len(rows)+1
            req=dict(task=task,applicant='学生甲',term='2026秋',question=f'现在可以{task}吗？',
                     rules=[dict(id='R1',term='2026秋',task=task,required=['已批准','已完成培训'])],
                     facts=[dict(id='F1',status='已批准',task=task,applicant='学生甲',term='2026秋'),
                            dict(id='F2',status='已完成培训',task=task,applicant='学生甲',term='2026秋')])
            label='允许'
            if scenario==1:
                req['facts'][0]['status']='已收件'; label='信息不足'
            elif scenario==2:
                req['facts'][0]['status']='已拒绝'; label='不允许'
            elif scenario==3:
                req['rules'].append(dict(id='R2',term='2026秋',task=task,required=['已批准','已完成安全测验']))
                label='信息不足'
            elif scenario==4:
                req['facts'][0]['applicant']='学生乙'; label='信息不足'
            elif scenario==5:
                req['facts'][0]['term']='2026春'; label='信息不足'
            rows.append(dict(id=f'C{n:02}',split=split,scenario=scenario,request=req,gold=label))
    (ROOT/'data.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
