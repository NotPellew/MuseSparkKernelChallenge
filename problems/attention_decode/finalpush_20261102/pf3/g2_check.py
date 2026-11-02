"""CPU check of pf3's int32 key-space guard (B2): admission on meta tensors plus exact Python models of the kernels'
int32 expressions at the admission boundary. H200 modeled: 132 SMs, cc 9.0 (route_check.load patches).
Expressions modeled (cand_hard3_pf3.py, per-request kernel :4398-4415 split code, :4053 cooperative count, segment
issue_idx / ws_patch / tile loop; flat :4505-4527 prefix sums, :4605-4625 T / shares, :4713-4721 virtual map):
  per request: n_keys + n_splits - 1, (chunk + 15), n_keys + 63, ntl << 6 (q * 64), split * chunk, lo + split * chunk,
               start + chunk (before the min clamp), coop n_keys + chunk - 1, tile positions start + y * 64 + 63 with
               y < ntiles + 2 * STAGES (STAGES <= 8)
  flat:        cum[b] (run + incl), T = cum[B] + (B - 1) * SEGK, c * T / G, cum[mid] + mid * SEGK, v - lo_b * SEGK,
               per-segment s1 + lo + 64 * (2 * STAGES + 1)
Usage: python3 g2_check.py <cand_hard3_pf2.py> <cand_hard3_pf3.py>
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pf2"))
from route_check import load  # noqa: E402

I32 = (1 << 31) - 1
SMS = 132


def meta_data(B, L, P, max_pages, window, hkv=2):
    hq = 8 * hkv
    meta = torch.device("meta")
    return {"qkv": torch.empty((B * L, (2 * hq + 2 * hkv) * 64), dtype=torch.bfloat16, device=meta),
            "page_table": torch.empty((B, max_pages), dtype=torch.int32, device=meta),
            "config": {"batch": B, "q_len": L, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": 64, "page_size": P,
                       "window": window, "rope_theta": 5e5 if window else 0.0}}


def admitted(mod, d):
    cfg = d["config"]
    return mod._supported(cfg) and mod._fits(d) and (not hasattr(mod, "_flat_complete") or mod._flat_complete(cfg))


def plan_of(mod, d):
    cfg = d["config"]
    B, L, pairs = cfg["batch"], cfg["q_len"], cfg["num_kv_heads"] // 2
    plan = mod._plan(B, pairs, L, cfg["window"], d["page_table"].shape[1], cfg["page_size"], "cuda:0")
    tuned = mod._TUNED.get((B, L, bool(cfg["window"]), pairs))
    if tuned:
        plan = dict(plan, **tuned)
    n, flat, cs = plan["n_splits"], plan["flat"], plan["cs"]
    coop = plan.get("coop", 0 if (cs > 1 or n < 64) else int(n * B * pairs <= 2 * SMS))
    return n, flat, coop


def per_request_max(seq, L, window, n, coop, stages=8):
    """Largest int32 intermediate the per-request split code forms for this request (all splits)."""
    lo = max(0, seq + 1 - window) if window else 0
    n_keys = seq + L - lo
    vals = [n_keys + n - 1]
    chunk0 = -(-(n_keys + n - 1) // n)
    vals.append(chunk0 + 15)
    vals.append(n_keys + 63)
    ntl = ((n_keys + 63) >> 6) + n - 1
    magic = ((1 << 32) + n - 1) // n if 2 <= n <= 1024 else 0
    q = (ntl * magic) >> 32 if magic else ntl
    chunk = q << 6
    vals.append(chunk)
    for split in range(n):
        start = lo + split * chunk
        vals += [split * chunk, start, start + chunk]
        end = min(seq + L, start + chunk)
        if start < end:
            ntiles = (end - start + 63) // 64
            vals.append(start + (ntiles + 2 * stages) * 64 + 63)
    if coop:
        vals.append(n_keys + chunk - 1)
    return max(vals)


def flat_max(seqs, L, G, segk, stages=8):
    n = [s + L for s in seqs]
    cum = [0]
    for x in n:
        cum.append(cum[-1] + x)
    B = len(seqs)
    T = cum[B] + (B - 1) * segk
    vals = [cum[-1], T, max(cum[b] + b * segk for b in range(B))]
    vals.append(max((c * T) // G for c in range(G + 1)))
    vals.append(max(s for s in seqs) + L + 64 * (2 * stages + 1))
    return max(vals)


def boundary(mod, B, L, P, window):
    lo, hi = 1, (1 << 31) // P + 2
    if not admitted(mod, meta_data(B, L, P, lo, window)):
        return None
    while lo < hi:   # largest admitted max_pages
        mid = (lo + hi + 1) // 2
        if admitted(mod, meta_data(B, L, P, mid, window)):
            lo = mid
        else:
            hi = mid - 1
    return lo


def main():
    pf2, pf3 = load(sys.argv[1], "c_pf2"), load(sys.argv[2], "c_pf3")
    print("Sol's witnesses (meta tensors):")
    for (B, L, P, mp, label) in ((1, 1, 64, 33554431, "B1 q1 page 64, capacity 2^31-64"),
                                 (1, 8, 64, 33554431, "B1 q8 page 64, capacity 2^31-64"),
                                 (1, 1, 1, (1 << 31) - 2, "B1 q1 page 1, capacity 2^31-2")):
        d = meta_data(B, L, P, mp, 0)
        n, flat, coop = plan_of(pf2, d)
        m = per_request_max(mp * P - L, L, 0, n, coop)
        print(f"  {label}: pf2 admits {admitted(pf2, d)} (plan n_splits {n}, coop {coop}; max int32 intermediate "
              f"{m:,} {'OVERFLOW' if m > I32 else 'ok'}); pf3 admits {admitted(pf3, d)}")
    print("pf3 admission boundary (largest admitted max_pages) and the kernels' largest int32 intermediate there:")
    bad = 0
    for B in (1, 2, 16, 32, 64):
        for L in (1, 8):
            for P in (1, 64):
                for window in (0, 2048):
                    mp = boundary(pf3, B, L, P, window)
                    if mp is None:
                        continue
                    d = meta_data(B, L, P, mp, window)
                    n, flat, coop = plan_of(pf3, d)
                    K = mp * P
                    if flat:
                        m = flat_max([K - L] * B, L, n, 600 if L == 8 else 400)
                        m = max(m, per_request_max(K - L, L, 0, 1, 0))
                    else:
                        m = per_request_max(K - L, L, window, n, coop)
                    ok = m <= I32
                    bad += 0 if ok else 1
                    nxt = admitted(pf3, meta_data(B, L, P, mp + 1, window))
                    print(f"  B{B:<3d} q{L} P{P:<3d} {'sliding' if window else 'full   '} max_pages {mp:>13,d} (K {K:>13,d}) "
                          f"plan n {n:>3d} {'flat' if flat else 'req '} coop {coop}: max int32 intermediate {m:>13,d} "
                          f"{'ok' if ok else 'OVERFLOW'}; max_pages+1 admitted {nxt}")
    print(f"G2_CHECK overflow cases {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
