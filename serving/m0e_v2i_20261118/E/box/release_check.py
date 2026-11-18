"""Validate the proposed queue line in private scratch with the team's own parser."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
from setup import box

root=box.parents[3]
with tempfile.TemporaryDirectory(dir=os.environ['DEV_JOB_SCRATCH']) as tmp:
    h=Path(tmp)/'h200'
    q=h/'next_window/queue.txt'
    q.parent.mkdir(parents=True)
    shutil.copy2(root/'h200/release_batch.sh',h)
    (h/'HOLD_START').touch()
    q.write_bytes((root/'h200/next_window/queue.txt').read_bytes().rstrip()+b'\n'+(box/'queue.txt').read_bytes())
    subprocess.run(['bash',h/'release_batch.sh',box/'request.spec','--check'],cwd=h.parent,check=True)
