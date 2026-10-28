#!/usr/bin/env python3
"""NEWCUDA_6: normalise kernel names (anonymous-namespace mangling depends on the .cu filename) and compare two
np6_sass.py JSONs, or print one as a table. usage: np6_cmp.py A.json [B.json] [--top N] [--match SUBSTR]"""
import json, re, sys
NORM = re.compile(r"_GLOBAL__N__[0-9a-f]+_\d+_[A-Za-z0-9_]*?_cu_[0-9a-f]+")
def norm(n): return NORM.sub("_GLOBAL__N__X", n)
def load(p):
    d = json.load(open(p)); return {norm(k): v for k, v in d["kernels"].items()}, d
def row(v): return f"{v.get('regs','?'):>4} {v.get('n_inst','?'):>6} {v.get('spill_st',0):>4}/{v.get('spill_ld',0):<4}"
a = sys.argv[1]; files = [a] + [x for x in sys.argv[2:] if x.endswith(".json")]
top = 14; m = re.search(r"--top (\d+)", " ".join(sys.argv)); top = int(m.group(1)) if m else top
mm = re.search(r"--match (\S+)", " ".join(sys.argv)); match = mm.group(1) if mm else ""
docs = [load(f) for f in files]
keys = sorted(set().union(*[set(d[0]) for d in docs]), key=lambda k: -(docs[0][0].get(k, {}).get("n_inst") or 0))
print(f"{'kernel':<58}" + "".join(f"{f.split('/')[-1][:-5][-14:]:>18}" for f in files))
print(f"{'':58}" + "".join(f"{'regs  inst  spl':>18}" for f in files))
for k in keys[:top]:
    if match and match not in k: continue
    print(f"{k[:57]:<58}" + "".join(f"{row(d[0][k]) if k in d[0] else '-':>18}" for d in docs))
