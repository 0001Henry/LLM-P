"""Run both frozen experiments with checked subprocess exit codes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

p=argparse.ArgumentParser()
p.add_argument('--model',required=True)
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
p.add_argument('--task',choices=['L4-Page130','L4-Page135'])
a=p.parse_args()
for task,script in [('L4-Page130','experiment.py'),('L4-Page135','assistant.py')]:
    if a.task and a.task!=task:
        continue
    for split in ['dev','test']:
        cmd=[sys.executable,str(a.root/task/script)]
        if task=='L4-Page135':
            cmd.append('evaluate')
        cmd+=['--model',a.model,'--split',split,'--out',str(a.root/task/'results'/split)]
        env=dict(os.environ,TOKENIZERS_PARALLELISM='false')
        subprocess.run(cmd,check=True,env=env)
