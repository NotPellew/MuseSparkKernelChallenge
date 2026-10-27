"""Build an r7c candidate: base_r3f1.py (lead, byte-identical) + clsk.py.
usage: python mk_r7c.py <out.py> --tune                 (in-prepare A/B sweep, CLSK_TUNE = True)
       python mk_r7.py <out.py> --table "<dict>"       (frozen CLSK_TABLE, no sweep)
       python mk_r7.py <out.py> --log <check log>      (frozen from the last '[clsk-table] {...}' line)
       optional --shapes "layer:m,..." (sweep order/subset), --vars "0,1,..." (only these clsk variants)"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
src = open(os.path.join(HERE, "base_r3f1.py")).read()
mod = open(os.path.join(HERE, "clsk.py")).read()
table = None
if "--table" in sys.argv:
    table = ast.literal_eval(sys.argv[sys.argv.index("--table") + 1])
if "--log" in sys.argv:
    line = [l for l in open(sys.argv[sys.argv.index("--log") + 1]) if l.startswith("[clsk-table] ")][-1]
    table = ast.literal_eval(line[len("[clsk-table] "):].strip())
if "--shapes" in sys.argv:
    sh = [(a, int(b)) for a, b in (s.split(":") for s in sys.argv[sys.argv.index("--shapes") + 1].split(","))]
    j0 = mod.index("CLSK_SHAPES = [")
    j1 = mod.index("]\n", j0) + 2
    mod = mod[:j0] + f"CLSK_SHAPES = {sh!r}\n" + mod[j1:]
if table is not None:
    used = sorted({c[1][0] for c in table.values()})
    j0 = mod.index("CLSK_VARS = {")
    j1 = mod.index("}\n", j0) + 2
    ns = {}
    exec(mod[j0:j1], ns)
    mod = mod[:j0] + "CLSK_VARS = " + repr({k: v for k, v in ns["CLSK_VARS"].items() if k in used}) + "\n" + mod[j1:]
    tab = "CLSK_TABLE = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(table.items())) + "}\n"
    assert mod.count("\nCLSK_TABLE: dict = {}") == 1
    mod = mod.replace("\nCLSK_TABLE: dict = {}  # frozen winners: (layer, bucket) -> (\"clsk\", (var, S, evict, minsmem))\n",
                      "\n" + tab)
    assert "CLSK_TABLE = {" in mod
elif "--vars" in sys.argv:
    keep = {int(v) for v in sys.argv[sys.argv.index("--vars") + 1].split(",")}
    j0 = mod.index("CLSK_VARS = {")
    j1 = mod.index("}\n", j0) + 2
    ns = {}
    exec(mod[j0:j1], ns)
    mod = mod[:j0] + "CLSK_VARS = " + repr({k: v for k, v in ns["CLSK_VARS"].items() if k in keep}) + "\n" + mod[j1:]
if "--tune" in sys.argv:
    assert mod.count("\nCLSK_TUNE = False\n") == 1
    mod = mod.replace("\nCLSK_TUNE = False\n", "\nCLSK_TUNE = True\n")
src += "\n\n# ======== appended: clsk.py (r7: lossless 12-bit BF16 weights)" + mod
open(out, "w").write(src)
print(f"wrote {out}: {len(src.splitlines())} lines" + (f", table {table}" if table is not None else ""))
