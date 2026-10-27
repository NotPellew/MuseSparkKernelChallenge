"""For one kernel pair whose SASS is NOT identical: how different is it? Opcode histogram of both versions (only the opcodes
whose counts differ), instruction counts, and the register / stack / smem usage from `cuobjdump -res-usage`.

usage: python sass_opcode_diff.py --board SRC.cu... --clean SRC.cu... [--clean-include DIR] --board-name NAME --clean-name NAME
(the sources are built like tools/sass_compare.py builds them; builds are cached in --workdir)
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sass_compare as sc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--board", nargs="+", required=True)
ap.add_argument("--clean", nargs="+", required=True)
ap.add_argument("--clean-include", nargs="*", default=[])
ap.add_argument("--board-name", required=True)
ap.add_argument("--clean-name", required=True)
ap.add_argument("--workdir", default="/tmp/sass_opcode_diff")
a = ap.parse_args()
os.makedirs(a.workdir, exist_ok=True)
fl = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
res = {}
for side, files, name, inc in (("board", a.board, a.board_name, []), ("clean", a.clean, a.clean_name, a.clean_include)):
    so = sc.build(side, "\n".join(open(f).read() for f in files), fl, a.workdir, inc)
    funcs = sc.dump_sass(so)
    dm = sc.demangle(list(funcs))
    mangled = {dm[k]: k for k in funcs}
    ins = [x[0] for x in funcs[mangled[name]]]
    ops = collections.Counter(re.sub(r"^@!?U?P\w+\s+", "", t).split()[0] for t in ins if t and not t.endswith(":"))
    usage = subprocess.run([sc.CUOBJDUMP, "-res-usage", so], capture_output=True, text=True).stdout
    m = re.search(re.escape(mangled[name]) + r":\s*\n\s*(REG:\d+ STACK:\d+ SHARED:\d+ LOCAL:\d+)", usage)
    res[side] = (len(ins), ops, m.group(1) if m else "?")
(nb, ob, ub), (nc, oc, uc) = res["board"], res["clean"]
print(f"board: {nb} SASS lines, {ub}\nclean: {nc} SASS lines, {uc}")
print("opcodes whose count differs (board -> clean):")
for o in sorted(set(ob) | set(oc)):
    if ob[o] != oc[o]:
        print(f"  {o:28s} {ob[o]:4d} -> {oc[o]:4d}")
same = [o for o in sorted(set(ob) | set(oc)) if ob[o] == oc[o] and re.match(r"(FADD|FFMA|FMUL|MUFU\.EX2|LDG\.E\.STRONG|LDG\.E\.128\.STRONG|STG|LDS|STS|BAR|ACQBULK|PREEXIT|F2F|FSEL)", o)]
print("floating-point / memory / barrier / PDL opcodes with identical counts:", ", ".join(f"{o} x{ob[o]}" for o in same))
