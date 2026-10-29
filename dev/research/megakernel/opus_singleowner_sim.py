#!/usr/bin/env python3
"""Tie-break check of Kimi's (b) 'single-owner B' at WGS (T = 32 / 128 / 256), CPU only.
Inputs MEASURED: decode 0415 per-CTA records (problems/decode_layer/moegap/results/phase_exact.json: A_done, B_done, B_us,
packB = phase-B stage counts by n-tiles) + exact routings (exact_{i}.pt). Steps:
1. fit the per-stage phase-B cost c(nt) by least squares: B_us(cta) = sum_nt packB[nt] * c(nt)   (MEASURED fit);
2. today's B end per CTA = MEASURED B_done; makespan_today = max over CTAs;
3. single-owner dynamic schedule: B work = whole units (16 stages of one job, cost 16 * c(nt_job)); a CTA becomes free at its
   MEASURED A_done; units handed out greedily to the earliest-free CTA, largest units first (LPT, the best case for a
   dynamic queue; readiness assumed already met, i.e. free of any wait); makespan_single = max end.
Reports makespan_single - makespan_today per routing (positive = single-owner loses).
  .venv-judge/bin/python dev/research/megakernel/opus_singleowner_sim.py"""
import heapq
import json
import os
import statistics
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "moe_w4a16", "holes"))
import bcut  # noqa: E402  (VERIFIED decode job order + cut math)

MG = os.path.join(ROOT, "problems", "decode_layer", "moegap", "results")
pe = json.load(open(os.path.join(MG, "phase_exact.json")))
for i in sorted({r["i"] for r in pe["records"]}):
    rows = [r for r in pe["records"] if r["i"] == i]
    d = torch.load(os.path.join(MG, f"exact_{i}.pt"), map_location="cpu", weights_only=False)
    jc = bcut.jobs_of(d["ids"])  # expert order (decode build, VERIFIED on packs)
    G = 132
    per = {}
    for c in range(G):
        rr = [r for r in rows if r["cta"] == c]
        per[c] = dict(A=statistics.median(r["A_done_us"] for r in rr), B=statistics.median(r["B_done_us"] for r in rr),
                      Bus=statistics.median(r["B_us"] for r in rr), pk=rr[0]["packB"])
    X = np.array([[(per[c]["pk"] >> (8 * k)) & 255 for k in range(8)] for c in range(G)], float)
    used = [k for k in range(8) if X[:, k].sum() > 0]
    y = np.array([per[c]["Bus"] for c in range(G)])
    coef, *_ = np.linalg.lstsq(X[:, used], y, rcond=None)
    cst = {k + 1: float(v) for k, v in zip(used, coef)}  # us per B stage, by n-tiles
    resid = y - X[:, used] @ coef
    units = []
    for j, cnt in enumerate(jc):
        nt = (cnt + 7) // 8
        units += [16 * cst[nt]] * 16  # 16 units of 16 stages per job
    units.sort(reverse=True)
    free = [(per[c]["A"], c) for c in range(G)]
    heapq.heapify(free)
    for u in units:
        t, c = heapq.heappop(free)
        heapq.heappush(free, (t + u, c))
    single = max(t for t, _ in free)
    today = max(per[c]["B"] for c in range(G))
    mean_end = (sum(per[c]["A"] for c in range(G)) + sum(units)) / G
    print(f"i{i} T{d['ids'].shape[0]:3d} jobs {len(jc):2d} c(nt) us/stage {', '.join(f'{k}:{v:.2f}' for k, v in cst.items())} "
          f"(fit resid sd {resid.std():.2f}) | unit {min(units):.1f}-{max(units):.1f} us | today max B end {today:.1f} | "
          f"single-owner LPT {single:.1f} ({single - today:+.1f}) | perfect-balance bound {mean_end:.1f} ({mean_end - today:+.1f})")
