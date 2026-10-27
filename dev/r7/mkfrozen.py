"""Build a frozen candidate: r3f1 frozen + lzk core + lzk int + a frozen LZK_TABLE.

usage: python3 dev/r7/mkfrozen.py <out.py> <table-dict-literal or @log-with-[lzk-table]-line> [--core lzk_core.py]
       [--int lzk_int.py] [--drop layer:m,...] [--note "..."]
"""
import argparse
import ast
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("table")
    ap.add_argument("--core", default="lzk_core.py")
    ap.add_argument("--int", dest="intf", default="lzk_int.py")
    ap.add_argument("--drop", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--lean", action="store_true", help="integration module without sweep flags")
    a = ap.parse_args()
    if a.table.startswith("@"):
        line = next(l for l in open(a.table[1:]) if l.startswith("[lzk-table] "))
        table = ast.literal_eval(line[len("[lzk-table] "):].strip())
    else:
        table = ast.literal_eval(a.table)
    for d in filter(None, a.drop.split(",")):
        l, m = d.split(":")
        table.pop((l, int(m)), None)
    base = open(os.path.join(HERE, "..", "r5", "cand_r3f1_frozen.py")).read()
    anchor = "  * lsk (CUDA via load_inline, m <= 32):"
    assert anchor in base
    base = base.replace(anchor, (
        "  * lzk (CUDA via load_inline, m <= 32; section 'lzk_core.py' below): lsk on LOSSLESSLY compressed BF16 weights,\n"
        "    12 bits/weight (exact low byte + 4-bit sign/exponent code in a per-matrix window, out-of-window weights patched\n"
        "    exactly), decoded in registers to the original BF16 bits before the MMA; verified bit for bit in prepare(), a\n"
        "    layer that does not compress keeps plain BF16. Frozen table at the end of the file.\n" + anchor), 1)
    core = open(os.path.join(HERE, a.core)).read()
    integ = open(os.path.join(HERE, a.intf)).read()
    rows = "\n".join(f"    {k!r}: {v!r}," for k, v in sorted(table.items()))
    tail = (f"\n\n# ======== appended: r7 FROZEN lzk table{(' (' + a.note + ')') if a.note else ''}\n"
            + ("" if a.lean else "LZK_TUNE = False\nLZK_LAB = False\n") + f"LZK_TABLE = {{\n{rows}\n}}\n")
    open(a.out, "w").write(base + core + integ + tail)
    print(f"wrote {a.out}: {len(table)} lzk entries")


if __name__ == "__main__":
    main()
