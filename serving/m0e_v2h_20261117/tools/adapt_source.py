#!/usr/bin/env python3
"""Replace only git archive/rev-parse source acquisition in PRIVATE make_tree copies.

The caller has verified each original packet's manifest. The downloaded pinned
source tarball is hash-checked here. All patch file lists and strict apply checks
remain intact. This avoids creating or writing Git metadata, even in scratch.
"""
import hashlib
import os
import sys
from pathlib import Path

archive = Path(os.environ["SGL_ARCHIVE"])
assert hashlib.sha256(archive.read_bytes()).hexdigest() == "585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591"
repo = Path(sys.argv[1])
count = 0
for name in ["m0e_v2h_20261117", "m0e_v2e_20261114", "m0e_v2d_20261113", "m0e_rebase_297e54fd_20261110"]:
    p = repo / "serving" / name / "tests/make_tree.sh"
    text = p.read_text()
    assert "BASE=297e54fd105e974cdf401e5b4d20253a22c16f90" in text, p
    lines = text.splitlines(keepends=True)
    checks = [i for i, ln in enumerate(lines) if 'git -C "$SGL_REPO" rev-parse' in ln]
    archives = [i for i, ln in enumerate(lines) if 'git -C "$SGL_REPO" archive "$BASE"' in ln]
    assert len(checks) == len(archives) == 1, p
    lines[checks[0]] = ': "${SGL_ARCHIVE:?set SGL_ARCHIVE to the verified 297e54fd archive}"\n'
    lines[archives[0]] = 'tar -xzf "$SGL_ARCHIVE" --strip-components=1 -C "$OUT"\n'
    p.write_text("".join(lines))
    count += 1
print(f"SOURCE_ADAPTER {count}/4 pinned archive materializers; apply/file-list checks unchanged")
