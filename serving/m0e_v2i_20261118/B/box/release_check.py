"""Run the shipped queue parser in a private copy of the current queue plus the proposed held line."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import spec

with tempfile.TemporaryDirectory(dir=os.environ.get("DEV_JOB_SCRATCH") or spec.BOX) as d:
    root = Path(d)
    h = root / "h200"
    q = h / "next_window/queue.txt"
    q.parent.mkdir(parents=True)
    src = spec.REPO / "h200"
    shutil.copy2(src / "release_batch.sh", h)
    if (src / "HOLD_START").exists():
        (h / "HOLD_START").touch()
    contents = (src / "next_window/queue.txt").read_bytes()
    q.write_bytes(contents.rstrip(b"\n") + b"\n" + (spec.BOX / "queue.txt").read_bytes())
    subprocess.run(["bash",str(h / "release_batch.sh"),str(spec.BOX / "request.spec"),"--check"],cwd=root,check=True)
    print("RELEASE_CHECK_OK private queue; production queue is T3-owned")

