"""Frozen r5 candidate: base_r3f1.py + wg.py (only the variants the table uses) + wg_sweep.py with WG_TUNE = False and
WG_TABLE = the given entries.
usage: python mkfinal_r5.py <out.py> "<python dict literal of {(layer, bucket): ('wg', cfg)}>"
   or: python mkfinal_r5.py <out.py> --log <check log>   (takes the last '[wg-table] {...}' line)
   optional: --drop "layer:bucket,..."  (leave these entries out)"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
if sys.argv[2] == "--log":
    line = [l for l in open(sys.argv[3]) if l.startswith("[wg-table] ")][-1]
    table = ast.literal_eval(line[len("[wg-table] "):].strip())
else:
    table = ast.literal_eval(sys.argv[2])
if "--drop" in sys.argv:
    for item in sys.argv[sys.argv.index("--drop") + 1].split(","):
        l, b = item.split(":")
        table.pop((l, int(b)), None)
for k, c in table.items():
    assert c[0] == "wg", (k, c)
src = open(os.path.join(HERE, "base_r3f1.py")).read()
wg = open(os.path.join(HERE, "wg.py")).read()
used = sorted({c[1][0] for c in table.values()})
j0 = wg.index("WG_VARS = {")
j1 = wg.index("}", j0) + 1
ns = {}
exec(wg[j0:j1], ns)
wg = wg[:j0] + "WG_VARS = " + repr({k: v for k, v in ns["WG_VARS"].items() if k in used}) + wg[j1:]
sw = open(os.path.join(HERE, "wg_sweep.py")).read()
assert sw.count("\nWG_TUNE = True\n") == 1
sw = sw.replace("\nWG_TUNE = True\n", "\nWG_TUNE = False  # frozen: no sweep\n")
tab = "WG_TABLE = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(table.items())) + "}\n"
src += ("\n\n# ======== appended: wg.py (only the variants the frozen table uses)\n" + wg
        + "\n\n# ======== appended: wg_sweep.py (WG_TUNE off)\n" + sw
        + "\n\n# ======== appended: r5 FROZEN table (wg winners of the r5 in-prepare sweeps)\n" + tab)
open(out, "w").write(src)
print(f"wrote {out}: {len(src.splitlines())} lines, variants {used}\n{tab}")
