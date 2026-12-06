"""Re-use frozen generation; explicitly record a new deterministic verifier version."""
import hashlib
import json
from pathlib import Path
import shutil
import time
from assistant import verify, summarize, dump

root=Path(__file__).resolve().parent
for split in ['dev','test','demo']:
    folder=root/'results'/split
    pilot=root/'results'/('pilot3-'+split)
    if pilot.exists():
        raise FileExistsError(pilot.name)
    shutil.copytree(folder,pilot)
    meta=json.loads((folder/'metadata.json').read_text())
    record=dict(method='deterministic re-verification, no new model calls',
                generation_runner_sha256=meta['files']['assistant.py'],
                verifier_sha256=hashlib.sha256((root/'assistant.py').read_bytes()).hexdigest(),
                protocol_sha256=hashlib.sha256((root/'PROTOCOL.md').read_bytes()).hexdigest(),
                calls_sha256=hashlib.sha256((folder/'calls.jsonl').read_bytes()).hexdigest())
    if split=='demo':
        call=json.loads((folder/'calls.jsonl').read_text())
        request=json.loads((root/'example-request.json').read_text())
        start=time.perf_counter()
        dump(folder/'answer.json',verify(request,call['output']))
        record['verification_seconds']=time.perf_counter()-start
    else:
        rows=json.loads((folder/'outputs.json').read_text())
        for row in rows:
            start=time.perf_counter()
            row['verified']=verify(row['request'],row['raw'])
            row['verification_seconds']=time.perf_counter()-start
        dump(folder/'outputs.json',rows)
        summarize(folder)
    dump(folder/'postprocess.json',record)
