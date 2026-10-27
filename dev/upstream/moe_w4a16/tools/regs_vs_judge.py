"""Registers / stack of the package's sm_90 kernels vs the line the judge printed when it built the board file ("[regs] ..." in
problems/moe_w4a16/profiles/cand_r18_fb.388ba81ab5f941aa.log). The board's kernel tags (_fmt_v) are re-derived from the pairs table.
usage: python regs_vs_judge.py evidence/res_usage_sm90.txt [judge.log]"""
import os
import re
import sys

here = os.path.dirname(os.path.abspath(__file__))
res = open(sys.argv[1]).read()
log = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "..", "..", "..", "problems", "moe_w4a16", "profiles", "cand_r18_fb.388ba81ab5f941aa.log")
regs_line = next(l for l in open(log) if l.startswith("[regs]"))
judge = {m.group(1): (int(m.group(2)), int(m.group(3)), int(m.group(4)))
         for m in re.finditer(r"(K[12]\S*?):(\d+)r(\d+)L(\d+)o", regs_line)}


def fmt_v(t):   # the board's _fmt_v
    nw, ks, rb, nt8, dss, gt, minb, sfgen, ad = t
    xs = {1: 'x2', 2: 'x4', 3: 'x1'}.get((dss // 64) % 4, '') + {1: 'cg', 2: 'ca'}.get((dss // 256) % 4, '') + {1: 'xr', 2: 'xs', 3: 'xs3'}.get((dss // 1024) % 4, '')
    d = dss % 64
    return f"{'w4' if nw == 4 else ''}k{ks}r{rb}{'a' if ad else 'n'}{nt8}{'d' if d < 16 else 's'}{d % 16}m{minb}{xs}"


ours = {}
for m in re.finditer(r"REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:\d+\s+(.*)", res):
    ours[m.group(3).strip()] = (int(m.group(1)), int(m.group(2)))
bad = n = 0
for line in open(os.path.join(here, "pairs_moe.txt")):
    line = line.split("#", 1)[0].strip()
    if "=>" not in line or "moe_gemm" not in line:
        continue
    b, c = (x.strip() for x in line.split("=>"))
    t = tuple(int(x) if x.isdigit() else x == "true" for x in re.search(r"moe_gemm<(.*?)>", b).group(1).split(", "))
    tag = ("K1" if t[5] else "K2") + fmt_v(t) + ("g" if t[7] else "")
    j, o = judge.get(tag), ours.get(c)
    ok = j is not None and o is not None and (j[0], j[1]) == o
    n += 1
    bad += not ok
    print(f"{'ok  ' if ok else 'DIFF'} {tag:28s} judge REG {j[0] if j else '?':>3} STACK {j[1] if j else '?':>2} | ours REG {o[0] if o else '?':>3} STACK {o[1] if o else '?':>2}  {c[:70]}")
print(f"{n - bad}/{n} gemm kernels have the judge's register and stack counts")
sys.exit(1 if bad else 0)
