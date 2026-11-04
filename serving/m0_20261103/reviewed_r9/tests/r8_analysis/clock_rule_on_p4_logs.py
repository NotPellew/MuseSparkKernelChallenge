#!/usr/bin/env python3
"""Round 8 item 4: the round-7 timing clock rule (0.25 s window, +0.1 s for the 100 ms sampling, 3.5 ms rounds, 1,000 rounds
per serving T) simulated over the H200 P4 logs of the three M0 / M0b / M0c box runs. Run from the repo root (CPU, stdlib)."""
import bisect
import datetime as dt
import random
from pathlib import Path

LOGS = {"r7 soak": "m0qual_20261103T101323Z/03_soak/clk_soak.csv", "r7 numerics": "m0qual_20261103T101323Z/02_numerics/clk_numerics.csv",
        "r7 timing": "m0qual_20261103T101323Z/04_timing/clk_timing.csv", "r7 build": "m0qual_20261103T101323Z/01_build/clk_build.csv",
        "r6 numerics": "m0qual_20261103T065326Z/02_numerics/clk_numerics.csv", "r6 build": "m0qual_20261103T065326Z/01_build/clk_build.csv",
        "r5 build": "m0qual_20261103T051158Z/01_build/clk_build.csv"}
SLOW = 0x4 | 0x8 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400


def parse(p):
    rows = []
    for ln in open(p, errors="replace"):
        f = [x.strip() for x in ln.split(",")]
        try:
            rows.append((dt.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp(), float(f[1].split()[0]), int(f[3], 16),
                         float(f[4].split()[0]), float(f[5].split()[0])))
        except Exception:  # noqa: BLE001
            pass
    return rows


for name, rel in LOGS.items():
    rows = parse(Path("h200/results") / rel)
    busy = [r for r in rows if r[3] > 0]
    off = sorted(r[0] for r in busy if r[1] != 1980 or (r[2] & SLOW))
    eps = []
    for t in off:
        if not eps or t - eps[-1][-1] > 0.15:
            eps.append([t])
        else:
            eps[-1].append(t)

    def clean(t0, dur=0.0035, w=0.35):
        i = bisect.bisect_left(off, t0 - w)
        return not (i < len(off) and off[i] <= t0 + dur + w)
    random.seed(1)
    shares = sorted(sum(clean(b0 + i * 0.0035) for i in range(0, 1000, 10)) / 100
                    for b0 in (random.uniform(busy[0][0], max(busy[0][0], busy[-1][0] - 3.5)) for _ in range(2000)))
    print(f"{name:12} busy {len(busy):4d} | SM seen {sorted({int(r[1]) for r in busy})} | off-clock {len(off)} ({100 * len(off) / len(busy):.1f} %) "
          f"in {len(eps)} episodes of {[round(e[-1] - e[0] + 0.1, 1) for e in eps]} s | power max {max(r[4] for r in busy):.0f} W | serving "
          f"block clean share p10 {shares[200]:.2f} p50 {shares[1000]:.2f}, P(< 50 %) {sum(s < 0.5 for s in shares) / 2000:.3f}")
