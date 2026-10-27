"""Per-shape bottleneck table + what-if scores from a check's profile JSON-free text table.

usage: python dev/bottlenecks.py dev/profiles/<run>.txt  -> prints table, writes dev/bottlenecks.csv
Practical floor = fixed + bytes / BW_CEIL, or FLOPs / TC_EFF, whichever is larger.
"""
import csv
import math
import re
import sys

BW_CEIL = 4.3e12      # H200 read ceiling quoted by SGLang's hopper_bf16_gemv (vs 4.8 TB/s spec)
FIXED_US = 2.3        # launch + first DRAM latency + ramp, measured on our split-free kernels (o, unpooler m16)
TC_EFF = 0.8 * 989e12  # dense BF16 at a realistic 80% of spec
LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
          "router": (256, 8192)}


def shape_stats(layer, m):
    n, k = LAYERS[layer]
    if layer == "unpooler" and m <= 8:
        n = 1024
    wb = 4 if layer == "router" else 2  # router: fp32, or bf16 hi + lo (same bytes)
    bytes_ = n * k * wb + m * k * 2 + m * n * (4 if layer == "router" else 2)
    flops = 2.0 * m * n * k * (2 if layer == "router" else 1)  # hi + lo doubles the MMA work
    mem_us = FIXED_US + bytes_ / BW_CEIL * 1e6
    tc_us = FIXED_US + flops / TC_EFF * 1e6
    return n, k, bytes_, flops, mem_us, tc_us


rows = []
for line in open(sys.argv[1]):
    mt = re.match(r"layer=(\w+) load=(\w+ \d+) m=(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x\s+([\d.]+)", line)
    if not mt:
        continue
    layer, load, m, sg, yo, sp, sol = mt.groups()
    m, sg, yo, sol = int(m), float(sg), float(yo), float(sol)
    n, k, b, f, mem_us, tc_us = shape_stats(layer, m)
    floor = max(mem_us, tc_us)
    rows.append(dict(load=load, layer=layer, m=m, n=n, k=k, MB=round(b / 1e6, 2), GFLOP=round(f / 1e9, 2),
                     sglang=sg, ours=yo, speedup=round(sg / yo, 3), judge_sol=sol,
                     practical_floor=round(floor, 2), bound="compute" if tc_us > mem_us else "memory",
                     gap_us=round(yo - floor, 2), eff_TBps=round(b / ((yo - FIXED_US) * 1e-6) / 1e12, 2)))

with open("dev/bottlenecks.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def score(times):
    loads = {}
    for r in rows:
        loads.setdefault(r["load"], [0.0, 0.0])
        loads[r["load"]][0] += r["sglang"]
        loads[r["load"]][1] += times[(r["load"], r["layer"])]
    sp = [s / y for s, y in loads.values()]
    return math.exp(sum(map(math.log, sp)) / len(sp))


cur = {(r["load"], r["layer"]): r["ours"] for r in rows}
print(f"{'load':<10}{'layer':<10}{'m':>4}{'MB':>7}{'sglang':>8}{'ours':>7}{'spd':>7}{'floor':>7}{'gap':>6}{'TB/s':>6}  bound")
for r in rows:
    print(f"{r['load']:<10}{r['layer']:<10}{r['m']:>4}{r['MB']:>7}{r['sglang']:>8}{r['ours']:>7}{r['speedup']:>7}"
          f"{r['practical_floor']:>7}{r['gap_us']:>6}{r['eff_TBps']:>6}  {r['bound']}")
print(f"\ncurrent geo-mean          {score(cur):.3f}")
whatifs = {
    "all shapes at practical floor": lambda r: r["practical_floor"],
    "split-K tail removed (-1.5us on qkv/pooler/unpooler<=8/router, m<=32)":
        lambda r: r["ours"] - (1.5 if r["m"] <= 32 and (r["layer"] in ("qkv_gate", "pooler", "router")
                                                        or (r["layer"] == "unpooler" and r["m"] <= 8)) else 0),
    "m>=128 BF16 GEMMs at practical floor":
        lambda r: r["practical_floor"] if r["m"] >= 128 and r["layer"] != "router" else r["ours"],
    "router at practical floor": lambda r: r["practical_floor"] if r["layer"] == "router" else r["ours"],
    "BF16 weights 25% smaller (lossless, decode free)":
        lambda r: r["ours"] - 0.25 * (r["ours"] - FIXED_US) if r["layer"] != "router" and r["m"] <= 32 else r["ours"],
}
for name, fn in whatifs.items():
    print(f"{name:<75}{score({(r['load'], r['layer']): min(r['ours'], fn(r)) for r in rows}):.3f}")
