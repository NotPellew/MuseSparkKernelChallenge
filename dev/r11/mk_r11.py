"""Build cand_r11_*.py = cand_r10_d.py (the board file, unchanged) + the r11 routing tail (route_tail.py), optionally + the
lab tail (lab_tail.py, lab checks only).

usage: python3 dev/r11/mk_r11.py <out.py> [--ours "<dict literal>"] [--lab]
  --ours  R11_OURS: {layer: ((lo, hi), ...)}  m ranges (besides SCORED_M) where the r10_d route is kept; default = R11_OURS_DEFAULT
"""
import argparse
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.path.join(ROOT, "dev/r10/cand_r10_d.py")
BASE_MD5 = "f74a4c3d1d069750dafb74bcd6de4be0"  # = scored run d3d1b9aaa7cd4073 (content_hash MATCH)

# FROZEN from H200 lab check cd106b07778741e2 (dev/r11/NOTES.md): ranges where every sampled m (all m <= 64) measured >= F.linear,
# all but o m=20 by >= 2%; the scored m (1, 8, 16, 32, 128, 256) are always the tuned route; everything else is F.linear.
R11_OURS_DEFAULT = {
    "qkv_gate": ((1, 16),),
    "o": ((1, 32), (48, 64)),
    "pooler": ((1, 64),),
    "unpooler": ((1, 32), (64, 64)),
    "router": ((1, 256),),
}

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--ours", default="")
ap.add_argument("--lab", action="store_true")
ap.add_argument("--lab-final", action="store_true", help="lab tail timing the r11 kernel_fn (every m 1..256) instead of the r10 route")
a = ap.parse_args()
ours = ast.literal_eval(a.ours) if a.ours else R11_OURS_DEFAULT
for layer, rs in ours.items():
    assert layer in ("qkv_gate", "o", "pooler", "unpooler", "router"), layer
    for lo, hi in rs:
        assert 1 <= lo <= hi <= 256, (layer, lo, hi)
base = open(BASE).read()
assert hashlib.md5(base.encode()).hexdigest() == BASE_MD5, "board file changed"
lit = "{\n" + "".join(f"    {l!r}: {tuple(tuple(r) for r in rs)!r},\n" for l, rs in sorted(ours.items())) + "}"
tail = open(os.path.join(HERE, "route_tail.py")).read().replace("__R11_OURS__", lit)
src = base.rstrip("\n") + "\n" + tail.rstrip("\n") + "\n"
if a.lab or a.lab_final:
    lab = open(os.path.join(HERE, "lab_tail.py")).read()
    if a.lab_final:
        lab = lab.replace("__LAB_FN__", "kernel_fn").replace("__LAB_GRID__", "list(range(1, 257)) + [300, 512]")
    else:
        lab = lab.replace("__LAB_FN__", "_kernel_fn_r10").replace("__LAB_GRID__",
                                                                  "list(range(1, 65)) + list(range(68, 257, 4)) + [300, 512]")
    src += lab.rstrip("\n") + "\n"
out = os.path.abspath(a.out)
open(out, "w").write(src)
ast.parse(src)
print(out, hashlib.md5(src.encode()).hexdigest()[:8], len(src.splitlines()), "lines", "LAB" if (a.lab or a.lab_final) else "final")
