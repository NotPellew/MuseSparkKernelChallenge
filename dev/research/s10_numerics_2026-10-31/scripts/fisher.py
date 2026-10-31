#!/usr/bin/env python3
"""Exact two-sided Fisher tests (no scipy) for the rare-outcome counts cited in REPORT.md, and a chi-square heterogeneity
check of the gate-soak bit-different counts between processes running the SAME code (stack8d def / on / off at T >= 9,
where O1 is not used): overdispersion that a per-call Fisher test would read as a difference."""
from math import comb

def fisher2(a, n1, b, n2):
    """two-sided p for a/n1 vs b/n2 (sum of hypergeometric probabilities <= the observed one)"""
    K, N = a + b, n1 + n2
    def p(x):
        return comb(K, x) * comb(N - K, n1 - x) / comb(N, n1)
    po = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, K - n2), min(K, n1) + 1) if p(x) <= po * (1 + 1e-9)))

tests = [("S9 output one-offs, all calls", 2, 21, 0, 20),
         ("U9 token-8 alternate router row", 2, 21, 0, 20),
         ("S16F token-10 alternate router row", 6, 21, 2, 20),
         ("S16F alternate router row, eager calls only", 4, 15, 2, 20),
         ("S8 output one-offs (stack10 fewer)", 0, 21, 2, 20),
         ("S9+U9 identical-token rows = R1 (token-rows)", 97, 357, 96, 340),
         ("S16+U16 identical-token rows = R1 (token-rows)", 92, 651, 91, 620)]
for name, a, n1, b, n2 in tests:
    print(f"{name:50s} stack10 {a}/{n1} vs old {b}/{n2}: Fisher two-sided p = {fisher2(a, n1, b, n2):.3f}")

print("\nGate-soak bit-different counts, same code in separate processes (stack8d def / on / off), n = 300 each:")
rows = {"batch 16 sliding (T16)": (234, 233, 206), "batch 16 full (T16)": (283, 292, 292),
        "batch 32 sliding (T32)": (77, 150, 74), "batch 32 full (T32)": (210, 198, 211),
        "batch 16 q8 sliding (T128)": (182, 224, 212), "batch 9 ctx 20000 full (T9)": (217, 218, 189)}
for name, ks in rows.items():
    n = 300
    pbar = sum(ks) / (n * len(ks))
    chi = sum((k - n * pbar) ** 2 / (n * pbar * (1 - pbar)) for k in ks)
    print(f"  {name:30s} {ks}: chi2 = {chi:6.1f} on {len(ks) - 1} df (5 % critical 5.99, 0.1 % critical 13.8); "
          f"min pairwise Fisher p = {min(fisher2(ks[i], n, ks[j], n) for i in range(3) for j in range(i + 1, 3)):.2e}")
