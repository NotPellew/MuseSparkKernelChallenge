#!/usr/bin/env python3
"""Summarise h200/results/c7_ncu_clock: ncu node/graph csvs, nvidia-smi clock logs, nsys, event timing."""
import csv, statistics as st, sys, re
from pathlib import Path
out = Path(sys.argv[1]); iters = int(sys.argv[sys.argv.index("--iters")+1]) if "--iters" in sys.argv else 3
def num(x):
    try: return float(str(x).replace(",", ""))
    except ValueError: return None
def load(p):
    if not p.exists(): return None
    rows = [r for r in csv.reader(open(p, errors="replace")) if r]
    h = next((i for i, r in enumerate(rows) if r[0] == "ID"), None)
    if h is None: return None
    head = rows[h]
    return [dict(zip(head, r)) for r in rows[h+1:] if r[0].isdigit()]
def clk(n):
    p = out / f"clk_{n}.csv"
    if not p.exists(): return "no log"
    v = []
    for l in open(p, errors="replace"):
        f = [x.strip() for x in l.split(",")]
        if len(f) >= 5 and f[4].startswith(("1","2","3","4","5","6","7","8","9")):
            m = re.match(r"(\d+) MHz", f[1])
            if m and f[-1] != "0 %": v.append(int(m.group(1)))   # only samples with util > 0
    return f"n={len(v)} median={st.median(v):.0f} min={min(v)} max={max(v)} MHz (util>0 samples)" if v else "no busy samples"
print("== stamp"); print((out/"stamp.txt").read_text() if (out/"stamp.txt").exists() else "missing")
print("== event timing (judge-like, no profiler)")
for l in (out/"time.log").read_text().splitlines() if (out/"time.log").exists() else []:
    if "C7_TIME" in l or "Traceback" in l: print(l)
print("nvidia-smi SM clock during timing:", clk("time"))
print("\n== ncu results (per mode)")
tab = {}
for n in ["node_base", "node_none", "graph_none", "graph_base", "graph_nvtx"]:
    rows = load(out / f"{n}.csv")
    print(f"\n-- {n}: {'NO RESULT (see ' + n + '.log)' if not rows else str(len(rows)) + ' results'}; nvidia-smi: {clk(n)}")
    if not rows: 
        lg = out / f"{n}.log"
        if lg.exists():
            e = [l for l in lg.read_text(errors='replace').splitlines() if "ERR" in l or "rror" in l or "ailed" in l]
            print("   log errors:", " | ".join(e[:4])[:400])
        continue
    tab[n] = rows
    print(f"{'#':>3} {'dur_us':>8} {'MHz(cyc/s)':>10} {'MHz(cyc/dur)':>12} {'active%':>7} {'dramR_MB':>9}  name")
    for i, r in enumerate(rows):
        d = num(r.get("gpu__time_duration.sum")); f = num(r.get("sm__cycles_elapsed.avg.per_second"))
        c = num(r.get("sm__cycles_elapsed.avg")); a = num(r.get("sm__cycles_active.avg")); b = num(r.get("dram__bytes_read.sum"))
        g = lambda v, s=1: "   -" if v is None else f"{v/s:.2f}"
        print(f"{i:>3} {g(d,1e3):>8} {g(f,1e6):>10} {('-' if not (c and d) else f'{c/d*1e3:.0f}'):>12} "
              f"{('-' if not (a and c) else f'{100*a/c:.0f}'):>7} {g(b,2**20):>9}  {r.get('Kernel Name','')[:60]}")
    # per replay sum (node): results split into `iters` equal groups
    if n.startswith("node") and len(rows) % iters == 0 and len(rows) >= iters:
        k = len(rows)//iters
        sums = [sum(num(r.get("gpu__time_duration.sum")) or 0 for r in rows[j*k:(j+1)*k])/1e3 for j in range(iters)]
        print(f"   {k} kernels/replay; sum of node durations per replay (us): {[round(s,1) for s in sums]}")
print("\n== node base vs none (median over replays, same kernel index)")
if "node_base" in tab and "node_none" in tab and len(tab["node_base"]) == len(tab["node_none"]):
    k = len(tab["node_base"])//iters
    def med(rows, key): return [st.median([num(rows[j*k+i].get(key)) or float('nan') for j in range(iters)]) for i in range(k)]
    db, dn = med(tab["node_base"], "gpu__time_duration.sum"), med(tab["node_none"], "gpu__time_duration.sum")
    fb, fn = med(tab["node_base"], "sm__cycles_elapsed.avg.per_second"), med(tab["node_none"], "sm__cycles_elapsed.avg.per_second")
    print(f"{'#':>3} {'base_us':>8} {'none_us':>8} {'base/none':>9} {'baseMHz':>8} {'noneMHz':>8}")
    for i in range(k): print(f"{i:>3} {db[i]/1e3:>8.2f} {dn[i]/1e3:>8.2f} {db[i]/dn[i]:>9.3f} {fb[i]/1e6:>8.0f} {fn[i]/1e6:>8.0f}")
    print(f"sum base {sum(db)/1e3:.1f} us, none {sum(dn)/1e3:.1f} us, ratio {sum(db)/sum(dn):.3f}")
else: print("not available (a node run is missing or kernel counts differ)")
print("\n== nsys (graph replays, kernel_sum)")
p = out / "c7_nsys_cuda_gpu_kern_sum.csv"
if p.exists():
    rows = [r for r in csv.DictReader(open(p, errors="replace"))]
    tot = 0
    for r in rows:
        nm = r.get("Name", ""); mi = num(r.get("Med (ns)")); ins = num(r.get("Instances"))
        if mi is None: continue
        print(f"  {ins:>5.0f}x med {mi/1e3:8.2f} us  {nm[:70]}")
else: print("no kern_sum csv")
print("nvidia-smi SM clock during nsys:", clk("nsys"))
