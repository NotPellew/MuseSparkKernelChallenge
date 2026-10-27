"""Frozen r3 candidate: base_r2g.py + rk.py + rk_sweep.py with RK_TUNE = False and RK_TABLE = the given entries.
usage: python mkfinal_r3.py <out.py> "<python dict literal of {(layer, bucket): choice}>"
   or: python mkfinal_r3.py <out.py> --log <check log>   (takes the last '[rk-table] {...}' line)"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
if sys.argv[2] == "--log":
    line = [l for l in open(sys.argv[3]) if l.startswith("[rk-table] ")][-1]
    table = ast.literal_eval(line[len("[rk-table] "):].strip())
else:
    table = ast.literal_eval(sys.argv[2])
for k, c in table.items():
    assert c[0] in ("rk", "tmap"), (k, c)
src = open(os.path.join(HERE, "base_r2g.py")).read()
rk_src = open(os.path.join(HERE, "rk.py")).read()
used_vars = sorted({c[1][0] for c in table.values() if c[0] == "rk"})
# lean CUDA module: only the variants the table uses (+ rk_zero for tmap); RK_VARS keeps their geometry
i0 = rk_src.index("#define RK_VARIANTS(X)")
i1 = rk_src.index("\n\nint64_t rk_launch(", i0)
import re as _re
entries = _re.findall(r"X\((\d+)((?:, \d+){7})\)", rk_src[i0:i1])
keep = [f"X({v}{rest})" for v, rest in entries if int(v) in used_vars]
rk_src = rk_src[:i0] + "#define RK_VARIANTS(X) " + " ".join(keep) + rk_src[i1:]
j0 = rk_src.index("RK_VARS = {")
j1 = rk_src.index("}", j0) + 1
ns = {}
exec(rk_src[j0:j1].split("#")[0], ns)
rk_src = rk_src[:j0] + "RK_VARS = " + repr({k: v for k, v in ns["RK_VARS"].items() if k in used_vars}) + rk_src[j1:]
sw = open(os.path.join(HERE, "rk_sweep.py")).read()
assert sw.count("\nRK_TUNE = True\n") == 1
sw = sw.replace("\nRK_TUNE = True\n", "\nRK_TUNE = False  # frozen: no sweep\n")
tab = "RK_TABLE = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(table.items())) + "}\n"
src += ("\n\n# ======== appended: rk.py (only the variants the frozen table uses)\n" + rk_src
        + "\n\n# ======== appended: rk_sweep.py (RK_TUNE off)\n" + sw
        + "\n\n# ======== appended: r3 FROZEN table (rk / tmap winners of the r3 in-prepare sweeps)\n" + tab)
open(out, "w").write(src)
print(f"wrote {out}: {len(src.splitlines())} lines\n{tab}")
