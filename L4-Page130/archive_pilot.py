"""Preserve initial compatibility run, then allow a clean final run."""
from pathlib import Path
import shutil

root=Path(__file__).resolve().parent.parent
for task in ['L4-Page130','L4-Page135']:
    base=root/task/'results'
    for split in ['dev','test']:
        dest=base/('pilot-'+split)
        if dest.exists():
            raise FileExistsError(dest.name)
        shutil.move(str(base/split),str(dest))
