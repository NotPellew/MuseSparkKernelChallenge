"""Build an r9 candidate: cand_r9_a.py (frozen, md5 958026bc) + lzx_core.py + r9_int.py + a tail.
usage: python3 dev/r9/mk_r9.py <out.py> [--tune] [--lzx-table '{...}'] [--note '...'] [--base cand_r9_a.py]
       [--int r9_int_final.py]  (lean frozen: no sweep code; then omit --tune)"""
import argparse
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--tune", action="store_true")
ap.add_argument("--lzx-table", default="{}")
ap.add_argument("--note", default="")
ap.add_argument("--base", default="cand_r9_a.py")
ap.add_argument("--extra-tail", default="")
ap.add_argument("--int", dest="intf", default="r9_int.py", help="r9_int_final.py for a lean frozen file")
a = ap.parse_args()
base = open(os.path.join(HERE, a.base)).read()
if a.base == "cand_r9_a.py":
    assert hashlib.md5(base.encode()).hexdigest().startswith("958026bc"), "cand_r9_a.py changed"
anchor = "  * lsk (CUDA via load_inline, m <= 32):"
assert anchor in base
base = base.replace(anchor, (
    "  * lzx (CUDA via load_inline, m <= 32; section 'lzx_core.py' below): the same lossless 12-bit planes as lzk, but\n"
    "    the warps of a CTA own different row blocks and share one K range whose x slice is copied once into smem;\n"
    "    split-K over a thread-block cluster, partials reduce-scattered over DSMEM; exceptions patched exactly per rank.\n"
    + anchor), 1)
table = ast.literal_eval(a.lzx_table)
rows = "\n".join(f"    {k!r}: {v!r}," for k, v in sorted(table.items()))
tail = (f"\n\n# ======== appended: r9 lzx table{(' (' + a.note + ')') if a.note else ''}\n"
        + (f"R9_TUNE = True\n" if a.tune else "") + f"LZX_TABLE = {{\n{rows}\n}}\n" + a.extra_tail)
src = base + open(os.path.join(HERE, "lzx_core.py")).read() + open(os.path.join(HERE, a.intf)).read() + tail
open(os.path.join(HERE, a.out) if not os.path.isabs(a.out) else a.out, "w").write(src)
print(a.out, hashlib.md5(src.encode()).hexdigest()[:8], len(src.splitlines()), "lines")
