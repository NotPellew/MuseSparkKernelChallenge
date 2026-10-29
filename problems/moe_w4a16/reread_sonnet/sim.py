#!/usr/bin/env python3
"""CPU desk model of the c1b WGS stream-K partition + an L2 LRU, to compare split-chunk layouts (MODELED, not measured).

Model (from cand_push_c1b.py): jobs in sequence (fat jobs in expert order, chunk q consecutive); per phase a job has
SPJ stages (A: 512 = 32 units x 16, B: 256 = 16 x 16) of cost c(nt) (tables WGSA / WGSB, nt = ceil(tokens/8));
CTA c owns the cost interval [tot*c/G, tot*(c+1)/G) (wgs_range); phase A runs the trailing partial unit first
(wgs_split). A CTA walks its stages at a rate proportional to cost (time = cost-so-far). All CTAs start together.
A stage read = one 36 KB piece of (expert, unit, stage); a global LRU of CAP pieces approximates the L2.
Output: DRAM pieces read / pieces of a no-reuse run -> extra-read fraction.
"""
import sys, os, statistics
import numpy as np
CA = [112, 135, 140, 158, 173, 185, 200, 207]
CB = [100, 104, 115, 123, 132, 144, 156, 174]
G = 132


def jobs_from_counts(counts, FT=64, even=False):
    jobs = []  # (expert, chunk q, tokens)
    for e, n in enumerate(counts):
        if n <= 0:
            continue
        m = (n + FT - 1) // FT
        cs = -(-n // m) if even else FT
        for q in range(m):
            jobs.append((e, q, min(cs, n - q * cs)))
    return jobs


def stage_cost(pb, tok):
    return (CB if pb else CA)[(tok + 7) // 8 - 1]


def cta_ranges(order, pb):
    """order: list of jobs in sequence order -> per CTA list of (job index in order, stage) in processing order."""
    spj = 256 if pb else 512
    costs = [stage_cost(pb, j[2]) for j in order]
    pre = [0]
    for c in costs:
        pre.append(pre[-1] + c * spj)
    tot = pre[-1]
    import bisect

    def stage_at(x):
        j = bisect.bisect_right(pre, x) - 1
        j = min(j, len(order) - 1)
        return j * spj + (x - pre[j]) // costs[j]

    res = []
    for c in range(G):
        g0 = stage_at(tot * c // G)
        g1 = len(order) * spj if c == G - 1 else stage_at(tot * (c + 1) // G)
        seq = list(range(g0, g1))
        if pb == 0 and (g1 & 15) != 0 and g1 > g0:
            ue = ((g1 - 1) >> 4) << 4
            if ue > g0:
                seq = list(range(ue, g1)) + list(range(g0, ue))
        res.append(seq)
    return res


def phase_events(order, pb):
    spj = 256 if pb else 512
    ev = []  # (time, key)
    for seq in cta_ranges(order, pb):
        t = 0.0
        for g in seq:
            j = g // spj
            e = order[j][0]
            key = (e, g % spj)  # (expert, stage index within the matrix: unit*16+stage)
            ev.append((t, key))
            t += stage_cost(pb, order[j][2])
    return ev


def dram_pieces(order, cap):
    tot_pieces = 0
    miss = 0
    uniq = set()
    for pb in (0, 1):
        ev = phase_events(order, pb)
        ev.sort(key=lambda z: z[0])
        lru = {}
        tick = 0
        for t, key in ev:
            tot_pieces += 1
            k = (pb,) + key
            uniq.add(k)
            if k in lru:
                del lru[k]
            else:
                miss += 1
                if len(lru) >= cap:
                    lru.pop(next(iter(lru)))
            lru[k] = 1
    return miss, tot_pieces, len(uniq)


def layout_current(jobs):
    return list(jobs)


def routing_counts(bs, seed, dist="normal"):
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import reference
    ids = reference.generate_input(bs, "ep8", seed=seed, dist=dist, device="cpu")["topk_ids"]
    return torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32).tolist()


if __name__ == "__main__":
    bs = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    caps = [400, 800, 1200]
    layouts = {"current": layout_current}
    for seed in range(int(sys.argv[2]) if len(sys.argv) > 2 else 12):
        cnt = routing_counts(bs, seed)
        jobs = jobs_from_counts(cnt)
        ex = len(jobs) - sum(1 for n in cnt if n)
        row = [f"seed {seed} jobs {len(jobs)} extra {ex}"]
        for cap in caps:
            m, t, u = dram_pieces(layout_current(jobs), cap)
            row.append(f"cap{cap}: dram {m} / uniq {u} (+{(m - u) / max(u, 1) * 100:.1f}%, reread kept {(t - m) / max(t - u, 1) * 100 if t > u else 0:.0f}%)")
        print(" | ".join(row))
