#!/usr/bin/env python3
"""sim2: layouts as explicit position sequences. MODELED desk numbers (see sim.py header for the model)."""
import sys, os, bisect, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim import CA, CB, G, jobs_from_counts, routing_counts, stage_cost

def regions_of(jobs):
    reg = {}
    for i, j in enumerate(jobs):
        reg.setdefault(j[0], []).append(i)
    return [reg[e] for e in sorted(reg)]

W_STAGES = 3.0  # alignment tolerance in stage-times
def pick_B(c0, seg, spj):
    """block length (stages, multiple of 16) maximizing the share of stages whose pair offset len*c0 is within
    W_STAGES*c0 of a multiple of seg"""
    best = None
    for B in range(16, spj + 1, 16):
        nrow = spj // B
        lens = [B] * nrow + ([spj - nrow * B] if spj % B else [])
        score = 0.0
        for L in lens:
            O = L * c0
            d = min(O % seg, seg - O % seg) if O >= seg / 2 else O   # nearest multiple of seg (incl. 0)
            if d <= W_STAGES * c0:
                score += L
            else:
                score += L * max(0.0, 1 - (d - W_STAGES * c0) / (4 * c0))
        key = (-score, B)
        if best is None or key < best[0]:
            best = (key, B)
    return best[1]

def build_positions(jobs, pb, mode, kmax=3):
    if mode == "A" and pb == 1: mode = "current"
    spj = 256 if pb else 512
    cost = lambda ji: stage_cost(pb, jobs[ji][2])
    tot = sum(cost(i) * spj for i in range(len(jobs)))
    seg = tot / G
    pos = []
    for r in regions_of(jobs):
        if len(r) == 1 or mode == "current":
            for ji in r:
                pos += [(ji, s) for s in range(spj)]
            continue
        # block interleave: B stages (multiple of 16) per block; pair offset B*c0 ~ k*seg
        c0 = cost(r[0])
        B = pick_B(c0, seg, spj)
        for r0 in range(0, spj, B):
            for ji in r:
                pos += [(ji, s) for s in range(r0, min(spj, r0 + B))]
    return pos, cost

import random
JIT = False
SK = [0.0] * G; RT = [1.0] * G
def set_jitter(on, seed=0, skew=1.5 * 150, sig=0.03):
    global JIT, SK, RT
    JIT = on
    r = random.Random(seed)
    SK = [abs(r.gauss(0, skew)) for _ in range(G)]
    RT = [r.gauss(1.0, sig) for _ in range(G)]

def phase_events_pos(jobs, pb, mode, kmax=3):
    pos, cost = build_positions(jobs, pb, mode, kmax)
    cum = [0]
    for ji, s in pos:
        cum.append(cum[-1] + cost(ji))
    tot = cum[-1]
    ev = []
    n = len(pos)
    for c in range(G):
        a = bisect.bisect_right(cum, tot * c // G) - 1
        b = n if c == G - 1 else bisect.bisect_right(cum, tot * (c + 1) // G) - 1
        seq = list(range(a, b))
        if pb == 0 and (b & 15) != 0 and b > a:
            ue = ((b - 1) >> 4) << 4
            if ue > a:
                seq = list(range(ue, b)) + list(range(a, ue))
        t = SK[c] if JIT else 0.0
        rate = RT[c] if JIT else 1.0
        for g in seq:
            ji, s = pos[g]
            ev.append((t, (jobs[ji][0], s)))
            t += cost(ji) * rate
    return ev

def dram(jobs, mode, cap, kmax=3):
    miss = tot = 0
    uniq = set()
    for pb in (0, 1):
        ev = phase_events_pos(jobs, pb, mode, kmax)
        ev.sort(key=lambda z: z[0])
        lru = {}
        for t, key in ev:
            k = (pb,) + key
            tot += 1
            uniq.add(k)
            if k in lru:
                del lru[k]
            else:
                miss += 1
                if len(lru) >= cap:
                    lru.pop(next(iter(lru)))
            lru[k] = 1
    return miss, len(uniq), tot

if __name__ == "__main__":
    bs = int(sys.argv[1]); ns = int(sys.argv[2]); cap = int(sys.argv[3]) if len(sys.argv) > 3 else 800
    jit = len(sys.argv) > 4 and sys.argv[4] == "jit"
    even = len(sys.argv) > 5 and sys.argv[5] == "even"
    agg = {m: [0, 0] for m in ("current", "A", "T")}
    for seed in range(ns):
        cnt = routing_counts(bs, seed)
        jobs = jobs_from_counts(cnt, even=even)
        ex = len(jobs) - sum(1 for n in cnt if n)
        if ex == 0: continue
        row = [f"seed {seed} jobs {len(jobs)} extra {ex}"]
        set_jitter(jit, seed)
        for m in ("current", "A", "T"):
            mi, un, tot = dram(jobs, m, cap)
            agg[m][0] += mi - un; agg[m][1] += tot - un
            row.append(f"{m}: dram {mi} uniq {un} -> reread kept {(tot - mi) / max(tot - un, 1) * 100:.0f}%")
        print(" | ".join(row))
    for m, (a, b) in agg.items():
        print(m, f"avg reread kept {(1 - a / b) * 100:.1f}%")
