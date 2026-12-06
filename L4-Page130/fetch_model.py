"""Download the public base models and record file checksums, never machine paths."""
import argparse
import hashlib
import json
from pathlib import Path
import time

p=argparse.ArgumentParser()
p.add_argument('--size',choices=['1.5B','7B'],required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--manifest',type=Path,required=True)
p.add_argument('--existing',action='store_true')
a=p.parse_args()
start=time.perf_counter()
repo=f'Qwen/Qwen2.5-{a.size}-Instruct'
if not a.existing:
    from modelscope import snapshot_download
    snapshot_download(repo,local_dir=str(a.out))
files={}
for f in sorted(a.out.iterdir()):
    if not f.is_file() or f.name.startswith('.'):
        continue
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(chunk)
    files[f.name]=dict(bytes=f.stat().st_size,sha256=h.hexdigest())
a.manifest.parent.mkdir(parents=True,exist_ok=True)
a.manifest.write_text(json.dumps(dict(repo=repo,files=files,operation='checksum' if a.existing else 'download+checksum',
                                     seconds=time.perf_counter()-start),ensure_ascii=False,indent=2)+'\n')
print(repo,'checksummed',len(files),'files')
