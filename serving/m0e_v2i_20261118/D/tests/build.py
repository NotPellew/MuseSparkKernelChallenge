"""Reproduce D from frozen B and checked-in transformations of the pinned base."""
import difflib
import hashlib
import os
import argparse
from pathlib import Path

from draft_edit import transform as draft
from sample_edit import transform as sample
from poll_edit import EDITS as poll_edits

packet = Path(__file__).resolve().parents[1]
scratch = Path(os.environ["DEV_JOB_SCRATCH"])
parent = (packet.parent / "B/patch.diff").read_bytes()
assert hashlib.md5(parent).hexdigest() == "8f97133774f5acf97cd6e2a034392291"
result = bytearray(parent)
edits = {
    **poll_edits,
    "python/sglang/srt/speculative/dflash_info_v2.py": draft,
    "python/sglang/srt/speculative/dflash_utils.py": sample,
}


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()[:7]


for path, edit in edits.items():
    old = (scratch / "base" / path).read_bytes()
    new = edit(old.decode()).encode()
    assert new != old and f"diff --git a/{path} ".encode() not in parent
    result.extend(f"diff --git a/{path} b/{path}\nindex {blob(old)}..{blob(new)} 100644\n".encode())
    result.extend(b"".join(difflib.diff_bytes(difflib.unified_diff,
                    old.splitlines(True), new.splitlines(True),
                    f"a/{path}".encode(), f"b/{path}".encode())))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="verify the sealed bytes without writing")
if parser.parse_args().check:
    assert result == (packet / "patch.diff").read_bytes()
else:
    (packet / "patch.diff").write_bytes(result)
print("Candidate D", len(result), hashlib.md5(result).hexdigest())
