"""Keep timing receipts compact. Full Chrome traces belong in job scratch."""
import gzip
import json
import os
from pathlib import Path
import shutil

d = Path(__file__).resolve().parents[1]
ev = d/"evidence"
scratch = Path(os.environ["DEV_JOB_SCRATCH"])/"preliminary-receipts"
scratch.mkdir(exist_ok=True)
# Previous mechanisms remain auditable via the checksummed per-case summaries.
# Store the repetitive exploratory run arrays in managed scratch.
for name in ("mq-paired", "mq-size", "mq-smoke3"):
    folder = ev/name
    dest = scratch/name
    dest.mkdir(exist_ok=True)
    for path in folder.glob("world-*"):
        shutil.move(path, dest/path.name)
# Release timing retains every rank's raw samples (including controls), every
# CPU interval, and the per-rank maximum used by the summary.
for path in (ev/"mq-final").glob("world-*"):
    if path.suffix not in (".json", ".jsonl"):
        continue
    with path.open("rb") as src, path.with_suffix(path.suffix+".gz").open("wb") as f:
        with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=f, mtime=0) as gz:
            shutil.copyfileobj(src, gz)
    with gzip.open(path.with_suffix(path.suffix+".gz"), "rb") as f:
        assert f.read() == path.read_bytes()
    shutil.move(path, scratch/("final-"+path.name))
