#!/usr/bin/env python3
"""Per-pass reading of h200/results/floors_b/smi.csv (NOT a pre-registered P4 verdict: P4 judges the whole log; KernelLab has not ruled on a per-pass
reading). Pass boundaries = file mtimes of the pass outputs (bw_probe.json -> bw pass end, graphfloor/graph_floor.json -> graphfloor end,
gemm_rate.json -> gemm end); mtimes are filesystem times of the fetched copies (read as UTC; the smi log is UTC),
boundaries approximate to ~0.3 s (the log tail after gemm_rate.json is assigned to the gemm pass). Same busy/ bits definitions as tools/p4_validity.py (busy = util > 0)."""
import os, sys, datetime as dt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
F = ROOT / "h200/results/floors_b"
sys.path.insert(0, str(ROOT / "dev/research/timing_table/tools"))
import p4_validity as P
def mt(p):
    return dt.datetime.fromtimestamp(os.path.getmtime(p), dt.timezone.utc).replace(tzinfo=None)
b = [("bw", mt(F / "bw_probe.json")), ("graphfloor", mt(F / "graphfloor/graph_floor.json")), ("gemm", mt(F / "gemm_rate.json"))]
rows = []
for l in open(F / "smi.csv"):
    p = [x.strip() for x in l.split(",")]
    try:
        t = dt.datetime.strptime(p[0], "%Y/%m/%d %H:%M:%S.%f")
    except ValueError:
        continue
    mhz = [x for x in p if x.endswith("MHz")]; hx = [x for x in p if x.lower().startswith("0x")]; pc = [x for x in p if x.endswith("%")]
    if len(mhz) < 2 or not hx or not pc: continue
    rows.append((t, float(mhz[0].split()[0]), int(hx[0], 16), float(pc[0].split()[0])))
print("pass mtimes (UTC):", [(n, str(t)) for n, t in b])
lo = dt.datetime.min
out = []
b[-1] = (b[-1][0], dt.datetime.max)
for n, hi in b:
    sel = [r for r in rows if lo < r[0] <= hi and r[3] > 0]
    capped = [r for r in sel if r[2] & sum(P.SLOW)]
    out.append(f"{n}: busy {len(sel)}, SM {min(r[1] for r in sel):g}-{max(r[1] for r in sel):g} MHz, slowdown-bit samples {len(capped)}")
    lo = hi
print("\n".join(out))
(ROOT / "dev/research/windowB_results_2026-10-31/floors_pass_split.txt").write_text("\n".join(out) + "\n")
