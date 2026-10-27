"""Build a cz7 candidate: the board lead (dev/r5/cand_r3f1_frozen.py) + lskc.py + an optional tail.
usage: python mk_cz7.py <out.py> [--tail 'PY CODE'] [--tail-file f.py]"""
import argparse
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tail", default="")
ap.add_argument("--tail-file", default="")
a = ap.parse_args()
lead = open(os.path.join(ROOT, "dev/r5/cand_r3f1_frozen.py")).read()
assert hashlib.md5(lead.encode()).hexdigest().startswith("47529d92"), "lead file changed"
src = lead.rstrip("\n") + "\n" + open(os.path.join(HERE, "lskc.py")).read()
tail = a.tail
if a.tail_file:
    tail += "\n" + open(a.tail_file).read()
if tail.strip():
    src = src.rstrip("\n") + "\n\n\n# ======== appended: cz7 tail\n" + tail.strip("\n") + "\n"
open(a.out, "w").write(src)
print(a.out, hashlib.md5(src.encode()).hexdigest()[:8], len(src.splitlines()), "lines")
