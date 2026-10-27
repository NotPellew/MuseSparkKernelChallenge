"""r18: freeze a candidate from the board file cand_r17_fe.py by replacing DEFAULTS entries (same CUDA source, same
driver; DEFAULTS_BOARD stays the per-bucket DF-off fallback) and adding the kernel shapes the new entries need.
usage: python r18/freeze_r18.py <board.py> <out.py> <bucket>=<python tuple (k1, c1, k2, c2, pdl)> [...] [--doc "text"]
(from problems/moe_w4a16)"""
import ast
import re
import sys

board, out = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
doc = None
if "--doc" in args:
    i = args.index("--doc")
    doc = args[i + 1]
    args = args[:i] + args[i + 2:]
ent = {}
for a in args:
    k, v = a.split("=", 1)
    ent[int(k)] = ast.literal_eval(v)
s = open(board).read()

a = s.index("DEFAULTS = {\n")
b = s.index("}\n", a) + 2
body = s[a:b]
d = ast.literal_eval(body.split("=", 1)[1].strip())
for k, v in ent.items():
    assert len(v) == 5 and len(v[0]) == 7 and len(v[2]) == 7, v
    d[k] = tuple(v)
new = "DEFAULTS = {\n" + "".join(f"    {k}: {d[k]!r},\n" for k in sorted(d)) + "}\n"
s = s[:a] + new + s[b:]


def shapes(name):
    i = s.index(f"_{name}_SHAPES = (")
    j = s.index("\n)\n", i) + 3
    return i, j


for name, gi in (("K1", 0), ("K2", 2)):
    i, j = shapes(name)
    blk = s[i:j]
    have = set(ast.literal_eval(blk.split("=", 1)[1].split("#")[0] if False else "(" + blk.split("(", 1)[1].rsplit(")", 1)[0] + ")"))
    add = []
    for v in d.values():
        nw, ks, rb, nt8, dss, ad, minb = v[gi]
        t = (nw, ks, rb, nt8, dss, minb, ad)
        if t not in have and t not in add:
            add.append(t)
    if add:
        blk2 = blk[:-3] + "".join(f"\n    {t!r}," for t in add) + "\n)\n"
        s = s[:i] + blk2 + s[j:]
        print(name, "added", add)
if doc:
    k = s.index('for the next call."""')
    s = s[:k] + 'for the next call.\n\n' + doc + '"""' + s[k + len('for the next call."""'):]
open(out, "w").write(s)
print("wrote", out)
