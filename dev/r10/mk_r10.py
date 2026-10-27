"""Build an r10 frozen candidate: r3f1 frozen (board lead of r5) + lskc (dev/cz7, + window guard) + lzk core/int
(dev/r9, lean) + frozen LZK_TABLE / LSKC_TABLE tails.

Order matters: lskc is appended BEFORE lzk so its post-prepare (which prunes plain lsk packs no 'lsk' entry uses) runs
before lzk replaces lsk entries; lzk's fallback path (its incumbent, often an lsk config) keeps its plain pack.

usage: python3 dev/r10/mk_r10.py <out.py> --lzk '{...}' --lskc '{...}' [--note '...'] [--extra-tail file.py]
"""
import argparse
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--lzk", default="{}")
ap.add_argument("--lskc", default="{}")
ap.add_argument("--note", default="")
ap.add_argument("--extra", default="", help="extra python appended after the tables")
a = ap.parse_args()
base = open(os.path.join(ROOT, "dev/r5/cand_r3f1_frozen.py")).read()
assert hashlib.md5(base.encode()).hexdigest().startswith("47529d92"), "lead file changed"
anchor = "  * lsk (CUDA via load_inline, m <= 32):"
assert anchor in base
base = base.replace(anchor, (
    "  * lzk / lskc (CUDA via load_inline, m <= 32; sections 'lskc.py' and 'lzk_core.py' below): lsk on LOSSLESSLY\n"
    "    compressed BF16 weights, 12 bits/weight (exact low byte + 4-bit sign/exponent code in a per-matrix window,\n"
    "    out-of-window weights listed with their own BF16 bits and patched exactly), decoded in registers to the original\n"
    "    BF16 bits before the MMA; verified bit for bit in prepare(), a layer that does not compress keeps plain BF16.\n"
    "    lzk patches exceptions from x gathered in the prologue (or in-loop), lskc in the epilogue. Frozen tables at the\n"
    "    end of the file.\n" + anchor), 1)
lskc = open(os.path.join(HERE, "lskc_r10.py")).read()
core = open(os.path.join(HERE, "lzk_core_final.py")).read()
integ = open(os.path.join(HERE, "lzk_int_final.py")).read()
lzk = ast.literal_eval(a.lzk)
lsk = ast.literal_eval(a.lskc)
rz = "\n".join(f"    {k!r}: {v!r}," for k, v in sorted(lzk.items()))
rc = "\n".join(f"    {k!r}: {v!r}," for k, v in sorted(lsk.items()))
tail = (f"\n\n# ======== appended: r10 FROZEN tables{(' (' + a.note + ')') if a.note else ''}\n"
        f"LSKC_TUNE = False\nLSKC_TABLE = {{\n{rc}\n}}\nLZK_TABLE = {{\n{rz}\n}}\n")
if a.extra:
    tail += "\n" + open(a.extra).read()
src = base.rstrip("\n") + "\n" + lskc.rstrip("\n") + "\n" + core + integ + tail
out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
open(out, "w").write(src)
print(out, hashlib.md5(src.encode()).hexdigest()[:8], len(src.splitlines()), "lines", len(lzk), "lzk", len(lsk), "lskc")
