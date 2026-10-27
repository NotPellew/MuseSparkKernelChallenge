"""H200 dev-session driver for an r12 lab file: runs it as the judge would import it (the lab runs at import on sm_90), with
the prepare-time deadlines raised (the dev box has no 300 s prepare limit, cold builds would otherwise skip shapes).
The copy lives beside the original (Triton @jit needs a real source file). usage: python3 r12/h200_run_lab.py <lab.py> [deadline_s]"""
import os
import runpy
import sys

src, dl = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1500.0
s = open(src).read()
n = 0
for name in ("_L12_DEADLINE", "_L12B_DEADLINE", "_L5_DEADLINE", "_L8_DEADLINE", "_W2_DEADLINE", "_RD_DEADLINE"):
    old = f"{name} = 262.0"
    n += s.count(old)
    s = s.replace(old, f"{name} = {dl}")
assert n >= 1, "no deadline constant found"
dst = os.path.join(os.path.dirname(os.path.abspath(src)), "_h200_" + os.path.basename(src))
open(dst, "w").write(s)
print(f"h200_run_lab: {src} -> {dst} (deadlines {dl:.0f} s, {n} patched)", flush=True)
runpy.run_path(dst, run_name="lab")
print("h200_run_lab: done", flush=True)
