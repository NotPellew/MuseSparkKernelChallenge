#!/usr/bin/env python3
"""A1 audit: the stamped copy minus every stamp line / block must equal hard3 minus the four replaced originals.

  python3 a1_audit.py [a1_hard3_stamps.py]

Stamp lines end with `// A1STAMP` (C++) or `# A1STAMP` (the one python line, the extension name); blocks sit between
`// A1STAMP-BEGIN` and `// A1STAMP-END`. Everything else must be byte-identical to hard3 (md5 8c222e43), in order.
Also prints the statement forms of the inserted lines: only DBG(k) / A1STP(k) / A1STPD(k, expr) calls (single statements,
write-only into p.dbg) are allowed; any other inserted statement fails the audit.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_a1 as G  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "a1_hard3_stamps.py")
a1 = open(path).read().split("\n")
raw = open(G.HARD3, "rb").read()
assert hashlib.md5(raw).hexdigest() == G.HARD3_MD5, "hard3 md5"
h3 = raw.decode()
for orig, _ in G.REPLACED:
    assert h3.count(orig) == 1, "replaced original not unique"
    h3 = h3.replace(orig, "")
kept, inblk, stamp_lines, blocks = [], False, [], 0
for ln in a1:
    if ln.strip() == "// A1STAMP-BEGIN":
        assert not inblk
        inblk, blocks = True, blocks + 1
        continue
    if ln.strip() == "// A1STAMP-END":
        assert inblk
        inblk = False
        continue
    if inblk:
        continue
    if ln.rstrip().endswith("// A1STAMP") or ln.rstrip().endswith("# A1STAMP"):
        stamp_lines.append(ln)
        continue
    kept.append(ln)
assert not inblk
ok = "\n".join(kept) == h3.rstrip("\n") or "\n".join(kept).rstrip("\n") == h3.rstrip("\n")
allowed = re.compile(r"^\s*(if \((i == 0|p0 == 0|rbase == r_lo)\) )?(DBG\(\d+\)|A1STP\([^;]*\)|A1STPD\(\d+, [^;]*\));\s*// A1STAMP$")
bad = [l for l in stamp_lines if not allowed.match(l) and 'name=f"okc_attn_a1stamps' not in l]
print(f"stamp lines {len(stamp_lines)}, macro/replacement blocks {blocks}, stripped copy == hard3 minus replaced originals: {ok}")
print("disallowed inserted lines:", len(bad))
for b in bad:
    print("   ", b)
sys.exit(0 if ok and not bad else 1)
