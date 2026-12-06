import json
from pathlib import Path
import shutil
import tempfile
from assistant import summarize

root=Path(__file__).resolve().parent
for split in ['dev','test','acceptance']:
    source=root/'results'/split
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        for name in ['outputs.json','calls.jsonl']:
            shutil.copyfile(source/name,out/name)
        summarize(out)
        assert json.loads((out/'summary.json').read_text())==json.loads((source/'summary.json').read_text())
        assert json.loads((out/'failures.json').read_text())==json.loads((source/'failures.json').read_text())
print('Archived summaries and complete failure lists match.')
