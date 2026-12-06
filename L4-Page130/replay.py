"""Re-score archived evidence in a temporary directory without inference."""
import json
from pathlib import Path
import shutil
import tempfile
from experiment import summarize

root=Path(__file__).resolve().parent
rows=json.loads((root/'data.json').read_text())
for split in ['dev','test']:
    source=root/'results'/split
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        for name in ['outputs.json','selection.json','calls.jsonl']:
            shutil.copyfile(source/name,out/name)
        summarize(out,[r for r in rows if r['split']==split])
        assert json.loads((out/'summary.json').read_text())==json.loads((source/'summary.json').read_text())
        assert json.loads((out/'failures.json').read_text())==json.loads((source/'failures.json').read_text())
print('Archived summaries and complete failure lists match.')
