"""Compare direct/decomposition/medoid/constraint selection, then one retrieval."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time
from runtime import Runtime, dump

ROOT = Path(__file__).resolve().parent
# Available to generation and selection, but not the test semantic checklist.
GLOSSARY = {'word-form': '词形', 'token': '词元', 'lexical entry': '词条',
            'lexicon': '词库', 'annotation': '标注', 'syntactic': '句法',
            'morphology': '形态', 'semantics': '语义', 'transliteration': '字符转写',
            'general transcription': '一般转写', 'phonetic transcription': '语音转写',
            'normalization': '规范化', 'script variants': '文字体系变体',
            'authorized': '获授权', 'notation': '记法', 'canonical French': '规范法语',
            'turn unit': '话轮单元', 'dialogue act': '对话行为'}


def glossary(row):
    return {k:v for k,v in GLOSSARY.items()
            if re.search(r'\b'+re.escape(k)+r'(?:s|es)?\b',row['source'],re.I)}


def markers(text):
    return set(re.findall(r'<[A-Za-z][A-Za-z0-9_:]*>|@[A-Za-z0-9_:]+|\d+(?:\.\d+)*', text))


def extract(text):
    return text.rsplit('译文：', 1)[-1].strip()


def violations(row, text):
    errors = ['missing:'+x for x in sorted(markers(row['source'])-markers(text))]
    errors += ['term:'+k for k,v in glossary(row).items() if v not in text]
    if re.search(r'\b(without|not|non-contiguous)\b', row['source'], re.I) and not re.search('不|非|无|未', text):
        errors.append('negation')
    return errors


def evaluate(row, text):
    errors = ['marker:'+x for x in sorted(markers(row['source'])-markers(text))]
    errors += ['semantic:'+x for x in row['checklist'] if not re.search(x, text)]
    errors += ['forbidden:'+x for x in row['forbidden'] if re.search(x, text)]
    return errors


def similarity(a, b):
    def grams(x):
        x = re.sub(r'\s+', '', x)
        return set(zip(x, x[1:]))
    a,b = grams(a),grams(b)
    return len(a&b)/max(1,len(a|b))


def prompt(row, extra, material=True):
    return ('把下列标准文档片段译成中文。完整保留条件、否定范围、数字编号、XML标签和属性名；'
            '不得增添承诺。最后以“译文：”给出完整译文。\n' + extra + '\n术语表：' +
            json.dumps(glossary(row) if material else {}, ensure_ascii=False)+'\n英文：'+row['source'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--split', choices=['dev','test'], required=True)
    a=p.parse_args()
    rows=[x for x in json.loads((ROOT/'data.json').read_text()) if x['split']==a.split]
    rt=Runtime(a.model,a.out,[ROOT/'data.json',ROOT/'experiment.py',ROOT/'runtime.py',ROOT/'PROTOCOL.md'])
    byid={x['id']:x for x in rows}
    outputs={x['id']:{} for x in rows}
    for stage,extra in [('direct','只输出译文。'),('decompose','先用至多三条简短核对项列出术语、条件和否定范围，再给译文。')]:
        calls=rt.generate([dict(id=x['id'],stage=stage,prompt=prompt(x,extra)) for x in rows])
        for c in calls:
            outputs[c['id']][stage]=dict(text=extract(c['output']), calls=[len(rt.calls)-len(calls)+calls.index(c)])
    pool=rt.generate([dict(id=x['id'],stage='pool',candidate=k,prompt=prompt(x,'只输出译文。'))
                      for x in rows for k in range(4)],temperature=0.8)
    choices=[]
    for x in rows:
        candidates=[c for c in pool if c['id']==x['id']]
        texts=[extract(c['output']) for c in candidates]
        medoid=[sum(similarity(t,u) for u in texts) for t in texts]
        start=time.perf_counter()
        agg=max(range(4),key=lambda k:medoid[k])
        valid=[violations(x,t) for t in texts]
        best=min(range(4),key=lambda k:(len(valid[k]),-medoid[k],k))
        seconds=time.perf_counter()-start
        for stage,k in [('aggregate',agg),('verify',best)]:
            outputs[x['id']][stage]=dict(text=texts[k],selected=k)
        choices.append(dict(id=x['id'],candidates=texts,violations=valid,medoid=medoid,
                            aggregate=agg,verify=best,selection_seconds=seconds,
                            coverage=any(not evaluate(x,t) for t in texts)))
    # Missing materials -> one local exact-term retrieval -> corrected-material control above.
    missing=rt.generate([dict(id=x['id'],stage='missing',prompt=prompt(x,'只输出译文。',False)) for x in rows])
    retrievals=[]
    feedback=[]
    for x,c in zip(rows,missing,strict=True):
        start=time.perf_counter()
        found=glossary(x)
        retrievals.append(dict(id=x['id'],query=x['source'],returned=found,expected=glossary(x),
                               seconds=time.perf_counter()-start,matched_all=found==glossary(x)))
        outputs[x['id']]['missing']=dict(text=extract(c['output']))
        feedback.append(dict(id=x['id'],stage='retrieved',prompt=prompt(x,'下面是原译文，请根据已补充的术语表修订，只输出完整译文。\n原译文：'+extract(c['output']))))
    for c in rt.generate(feedback):
        outputs[c['id']]['retrieved']=dict(text=extract(c['output']))
    dump(a.out/'outputs.json',outputs)
    dump(a.out/'selection.json',choices)
    dump(a.out/'retrieval.json',retrievals)
    summarize(a.out, rows)


def summarize(out, rows):
    outputs=json.loads((out/'outputs.json').read_text())
    choices=json.loads((out/'selection.json').read_text())
    calls=[json.loads(x) for x in (out/'calls.jsonl').read_text().splitlines()]
    summary={}
    failures=[]
    for stage in ['direct','decompose','aggregate','verify','missing','retrieved']:
        passed=0
        for x in rows:
            text=outputs[x['id']][stage]['text']
            errors=evaluate(x,text)
            passed+=not errors
            if errors:
                failures.append(dict(id=x['id'],stage=stage,source=x['source'],output=text,
                                     reference=x['reference'],errors=errors,known_error=x['known_error']))
        stages={'aggregate':['pool'],'verify':['pool'],'retrieved':['missing','retrieved']}.get(stage,[stage])
        used=[c for c in calls if c['stage'] in stages]
        summary[stage]=dict(n=len(rows),passed=passed,calls=len(used),
                            input_tokens=sum(c['input_tokens'] for c in used),output_tokens=sum(c['output_tokens'] for c in used),
                            generation_seconds=sum(c['allocated_seconds'] for c in used),
                            hit_limit=sum(c['hit_limit'] for c in used))
    summary['pool']=dict(k=4,covered=sum(c['coverage'] for c in choices),n=len(rows),
                         selection_seconds=sum(c['selection_seconds'] for c in choices))
    dump(out/'summary.json',summary)
    dump(out/'failures.json',failures)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
