"""Run the final frozen system evaluation and an independent CLI request."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser()
p.add_argument('--model',type=Path,required=True)
p.add_argument('--wait-download',action='store_true')
a=p.parse_args()
root=Path(__file__).resolve().parent
if a.wait_download:
    deadline=time.monotonic()+1800
    while len(list(a.model.glob('model-*-of-*.safetensors')))!=4:
        if time.monotonic()>deadline:
            raise TimeoutError('model download not complete')
        time.sleep(10)
for split in ['dev','test']:
    subprocess.run([sys.executable,str(root/'assistant.py'),'evaluate','--model',str(a.model),
                    '--out',str(root/'results'/split),'--split',split],check=True)
subprocess.run([sys.executable,str(root/'assistant.py'),'ask','--model',str(a.model),
                '--out',str(root/'results/demo'),str(root/'example-request.json')],check=True)
subprocess.run([sys.executable,str(root.parent/'L4-Page130/fetch_model.py'),'--size','7B',
                '--out',str(a.model),'--manifest',str(root/'results/model-manifest.json'),'--existing'],check=True)
