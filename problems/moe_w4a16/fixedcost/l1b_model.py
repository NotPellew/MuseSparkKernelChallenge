#!/usr/bin/env python3
"""L1b concentration model (desk, no GPU). Inputs: decode 0415 per-CTA phase stamps (problems/decode_layer/moegap/results/
phase_exact.json: A_done / B_done per CTA, 5 reps, WGS = hard5's WGS) and the exact routings of those runs (exact_{i}.pt).
WGS model (hard5 source): jobs = per expert, tot > 8 -> ceil(tot/64) fat chunks, else 1 skinny job; fat first (expert
order), then skinny; B cost per stage = WGS_CB[ntiles-1]; stream-K B ranges by cost; unit = 16 stages; a unit inside one
CTA finishes when that CTA passes its last stage (linear in cost between the CTA's A_done and B_done); a split unit is
finished by the CTA holding stage 0, at that CTA's B end (OKC_WGSDFIN bit 1). Job done = its last unit; token ready = its
last job; last arriver = the CTA finishing that unit.
Tails (us after the latest B end):
  today      = barrier latency + ceil(M/G) x t_comb (CTA c combines tokens c, c+G after the grid barrier)
  pure L1b   = each CTA combines the tokens it last-arrived, serially, after its own B end
  queue L1b  = the last arriver only enqueues; any CTA past its B end pops tokens FIFO (+ q_ovh per token)
python3 l1b_model.py"""
import json
import math
import os
import statistics

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MG = os.path.join(HERE, "..", "..", "decode_layer", "moegap", "results")
CB = [100, 104, 115, 123, 132, 144, 156, 174]
G = 132
BAR, QOVH = 0.5, 0.3


def jobs_of(ids):
    loc = ids.flatten()
    exp_tok = {e: [] for e in range(32)}
    for t in range(ids.shape[0]):
        for s in range(8):
            e = int(ids[t, s])
            if 0 <= e < 32:
                exp_tok[e].append(t)
    fat, skinny = [], []
    for e in range(32):
        toks = exp_tok[e]
        n = len(toks)
        if n > 8:
            for q in range(0, n, 64):
                fat.append(toks[q:q + 64])
        elif n > 0:
            skinny.append(toks)
    return fat + skinny


def model(ids, a_done, b_done, t_comb):
    jobs = jobs_of(ids)
    M = ids.shape[0]
    cost = [CB[(len(j) + 7) // 8 - 1] for j in jobs]
    pre = [0]
    for c in cost:
        pre.append(pre[-1] + c * 256)
    tot = pre[-1]
    rng = [(tot * c // G, tot * (c + 1) // G) for c in range(G)]

    def owner(x):  # CTA whose cost range holds position x
        return min(G - 1, x * G // tot)

    def t_at(c, x):  # time CTA c passes cost position x
        lo, hi = rng[c]
        f = (x - lo) / max(1, hi - lo)
        return a_done[c] + f * (b_done[c] - a_done[c])

    job_done, job_cta = [], []
    for j, cj in enumerate(cost):
        best, bc = -1e9, -1
        for ub in range(16):
            x0 = pre[j] + ub * 16 * cj
            x1 = pre[j] + (ub * 16 + 16) * cj - 1
            c0, c1 = owner(x0), owner(x1)
            if c0 == c1:
                tf, cf = t_at(c0, x1 + 1), c0
            else:
                tf, cf = b_done[c0], c0
            if tf > best:
                best, bc = tf, cf
        job_done.append(best)
        job_cta.append(bc)
    tok_jobs = {}
    for j, toks in enumerate(jobs):
        for t in toks:
            tok_jobs.setdefault(t, []).append(j)
    ready, last = {}, {}
    for t, js in tok_jobs.items():
        jj = max(js, key=lambda j: job_done[j])
        ready[t], last[t] = job_done[jj], job_cta[jj]
    bmax = max(b_done)
    cnt = [0] * G
    for t, c in last.items():
        cnt[c] += 1
    today = BAR + math.ceil(M / G) * t_comb
    pure = max((b_done[c] + cnt[c] * (t_comb + QOVH)) for c in range(G) if cnt[c]) - bmax if last else 0.0
    avail = sorted(b_done)
    import heapq
    h = list(avail)
    heapq.heapify(h)
    end = bmax
    for t in sorted(ready, key=lambda t: ready[t]):
        a = heapq.heappop(h)
        st = max(a, ready[t]) + QOVH
        fin = st + t_comb
        end = max(end, fin)
        heapq.heappush(h, fin)
    queue = end - bmax
    used = [c for c in cnt if c]
    return {"M": M, "jobs": len(jobs), "tokens_routed": len(ready), "max_comb_one_cta": max(cnt),
            "mean_comb_busy": round(statistics.mean(used), 2) if used else 0, "ctas_with_comb": len(used),
            "tail_today": round(today, 2), "tail_pure_l1b": round(pure, 2), "tail_queue_l1b": round(queue, 2),
            "late_cta_last_tokens": max(cnt)}


def main():
    pe = json.load(open(os.path.join(MG, "phase_exact.json")))
    recs = pe["records"]
    out = {}
    for i, T in ((4, 32), (5, 32), (8, 128), (9, 128), (10, 256), (11, 256)):
        d = torch.load(os.path.join(MG, f"exact_{i}.pt"), map_location="cpu", weights_only=False)
        ids = d["ids"]
        rows = []
        for rep in sorted(set(r["rep"] for r in recs if r["i"] == i)):
            rr = sorted((r for r in recs if r["i"] == i and r["rep"] == rep), key=lambda r: r["cta"])
            a = [r["A_done_us"] for r in rr]
            b = [r["B_done_us"] for r in rr]
            for tc in (1.5, 2.5, 3.5):
                m = model(ids, a, b, tc)
                m.update({"rep": rep, "t_comb": tc})
                rows.append(m)
        out[f"i{i}_T{T}"] = rows
        for tc in (1.5, 2.5, 3.5):
            rs = [r for r in rows if r["t_comb"] == tc]
            f = lambda k: statistics.median(r[k] for r in rs)
            print(f"i{i} T{T} t_comb {tc}: jobs {rs[0]['jobs']} routed tokens {rs[0]['tokens_routed']} | max combines on one CTA "
                  f"{f('max_comb_one_cta')} (mean over busy CTAs {f('mean_comb_busy')}, busy CTAs {f('ctas_with_comb')}) | tail us: "
                  f"today {f('tail_today')}  pure L1b {f('tail_pure_l1b')}  queue L1b {f('tail_queue_l1b')}")
    # judge-like bs256: one expert takes all 256 tokens (4 x 64-token chunks), the rest from the T256 capture
    d = torch.load(os.path.join(MG, "exact_10.pt"), map_location="cpu", weights_only=False)
    ids = d["ids"].clone()
    ids[:, 0] = 0
    for t in range(ids.shape[0]):
        for s in range(1, 8):
            if int(ids[t, s]) == 0:
                ids[t, s] = -1
    rr = sorted((r for r in recs if r["i"] == 10 and r["rep"] == 0), key=lambda r: r["cta"])
    a = [r["A_done_us"] for r in rr]
    b = [r["B_done_us"] for r in rr]
    for tc in (1.5, 2.5, 3.5):
        m = model(ids, a, b, tc)
        print(f"judge-like T256 (expert 0 = all 256 tokens) t_comb {tc}: jobs {m['jobs']} | max combines on one CTA {m['max_comb_one_cta']} "
              f"(busy CTAs {m['ctas_with_comb']}) | tail us: today {m['tail_today']}  pure L1b {m['tail_pure_l1b']}  queue L1b {m['tail_queue_l1b']}")
    json.dump(out, open(os.path.join(HERE, "l1b_model.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
