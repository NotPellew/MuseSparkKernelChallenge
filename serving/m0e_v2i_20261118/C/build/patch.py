"""Export changed package files from the applied C tree while preserving every other frozen B hunk."""
import difflib
import hashlib
import os
from pathlib import Path

packet = Path(__file__).resolve().parents[1]
tree = Path(os.environ["DEV_JOB_SCRATCH"]) / "cand"
parent = (packet.parent / "B/patch.diff").read_bytes()
assert hashlib.md5(parent).hexdigest() == "8f97133774f5acf97cd6e2a034392291"
parts = parent.decode().split("diff --git ")[1:]
blocks = {p.split(" ", 1)[0][2:]: "diff --git " + p for p in parts}
pkg = "python/sglang/srt/layers/moe/muse_spark_wgs/"
for filename in ["runner.py", "csrc/wgs_api.h", "csrc/wgs_pipeline.cuh", "csrc/wgs_grouped.cu"]:
    path = pkg + filename
    body = (tree / path).read_bytes()
    blob = "blob %d\0" % len(body)
    sha = hashlib.sha1(blob.encode() + body).hexdigest()[:7]
    hdr = f"diff --git a/{path} b/{path}\nnew file mode 100644\nindex 0000000..{sha}\n"
    blocks[path] = hdr + "".join(difflib.unified_diff([], body.decode().splitlines(True), "/dev/null", "b/" + path))
(packet / "patch.diff").write_text("".join(blocks[path] for path in sorted(blocks)))
with (packet / "evidence/tree.md5").open("w") as f:
    for path in sorted(blocks):
        print(hashlib.md5((tree / path).read_bytes()).hexdigest(), " " + path, file=f)
