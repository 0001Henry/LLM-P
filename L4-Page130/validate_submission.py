"""Check final evidence, public-file hygiene, and ZIP hashes without a GPU."""
import hashlib
import json
from pathlib import Path
import re
import zipfile

root=Path(__file__).resolve().parent.parent
private_patterns = (
    r'/(?:Users|home|mnt)/[^\s/]+/',
    r'\b(?:ssh|scp)\s+(?:[\w.-]+@)?[\w.]+',
    r'\b(?:sk-proj-|gh[pousr]_|github_pat_|hf_)[\w-]{20,}',
)
for task,expected in [('L4-Page130',{'dev':32,'test':96}),('L4-Page135',{'dev':12,'test':24,'acceptance':8})]:
    base=root/task
    for split,count in expected.items():
        folder=base/'results'/split
        meta=json.loads((folder/'metadata.json').read_text())
        for name,digest in meta['files'].items():
            source=base/name
            if task=='L4-Page135' and (folder/'postprocess.json').exists() and name in ['assistant.py','PROTOCOL.md']:
                source=base/'results'/('generation-runner.py' if name=='assistant.py' else 'generation-PROTOCOL.md')
            if name=='runtime.py' and task=='L4-Page135':
                source=root/'L4-Page130/runtime.py'
            assert hashlib.sha256(source.read_bytes()).hexdigest()==digest,(task,split,name)
        if task=='L4-Page135' and (folder/'postprocess.json').exists():
            post=json.loads((folder/'postprocess.json').read_text())
            assert post['verifier_sha256']==hashlib.sha256((base/'assistant.py').read_bytes()).hexdigest()
            assert post['protocol_sha256']==hashlib.sha256((base/'PROTOCOL.md').read_bytes()).hexdigest()
        calls=[json.loads(l) for l in (folder/'calls.jsonl').read_text().splitlines()]
        assert len(calls)==count,(task,split,len(calls))
        assert all(c['input_tokens']>0 and c['output_tokens']>0 for c in calls)
    report=(base/'REPORT.md').read_text()
    assert not re.search(r'^\s*(?:#+\s*)?关键词\s*[:：]',report,re.M)
    for target in re.findall(r'\]\(([^)]+)\)',report):
        assert target.startswith('https://'),target
    for p in base.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts:
            continue
        if p.suffix in ['.py','.md','.json','.jsonl','.csv','.txt']:
            content=p.read_text()
            for pattern in private_patterns:
                assert not re.search(pattern,content),(str(p.relative_to(root)),pattern)
manifest=json.loads((root/'L4-submission-manifest.json').read_text())
with zipfile.ZipFile(root/'L4-Practice-submission.zip') as z:
    assert z.testzip() is None
    assert set(z.namelist())==set(manifest)|{'L4-submission-manifest.json'}
    for name,digest in manifest.items():
        assert hashlib.sha256(z.read(name)).hexdigest()==digest,name
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
print('Final source hashes, counts, report links, private-path scan and ZIP checks passed.')
