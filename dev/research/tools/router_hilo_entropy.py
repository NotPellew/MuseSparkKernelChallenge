#!/usr/bin/env python3
"""router_hilo_entropy.py: how many bits does the sanctioned router pair (hi = bf16(R), lo = bf16(R - hi)) really carry?
CPU only. Uses the decode reference's router generator on CPU (same distribution as the judge, different RNG stream)
and the bf16_proj router (normal, std 1/sqrt(K)). Prints empirical entropies, an achievable lossless size for the
pair, and the hi+lo error vs fp32 (judge: router rel L2 <= 1e-4).

  .venv/bin/python dev/research/tools/router_hilo_entropy.py
"""
import importlib.util, math, sys
import numpy as np, torch

def H(v):
    _, c = np.unique(v, return_counts=True); p = c / c.sum(); return float(-(p * np.log2(p)).sum())

def report(name, R):
    R = R.float()
    hi = R.to(torch.bfloat16); lo = (R - hi.float()).to(torch.bfloat16)
    rec = hi.float() + lo.float()
    err = float((rec - R).norm() / R.norm())
    hb = hi.view(torch.int16).numpy().astype(np.int32) & 0xFFFF; lb = lo.view(torch.int16).numpy().astype(np.int32) & 0xFFFF
    he, le = (hb >> 7) & 0xFF, (lb >> 7) & 0xFF
    delta = np.where(le == 0, -999, he - le)            # lo exponent relative to hi (lo == 0 -> own symbol)
    bits_hi = 1 + H(he) + 7                              # sign, exponent (entropy), mantissa (incompressible)
    bits_lo = 1 + H(delta) + 7
    joint = 2 + H(he * 1000 + (delta + 999)) + 14
    print(f"{name}: {tuple(R.shape)} fp32 {R.numel()*4/2**20:.2f} MiB; hi+lo rel L2 vs fp32 {err:.2e} (tol 1e-4)")
    print(f"  H(hi exponent) {H(he):.2f} bits, H(lo exp - hi exp) {H(delta):.2f} bits, distinct deltas {len(np.unique(delta))}")
    print(f"  pair as stored: 32 bits/weight; entropy-coded pair ~{joint:.1f} bits/weight ({joint/32:.0%});"
          f" a fixed 12-bit hi (4-bit exp index) + 11-bit lo (3-bit delta) = 23 bits ({23/32:.0%})"
          f" if hi uses <= 16 exponents ({len(np.unique(he))}) and delta <= 8 values")
    top = np.unique(delta, return_counts=True); order = np.argsort(-top[1])[:8]
    cov = top[1][order].sum() / delta.size
    print(f"  8 most common deltas {list(top[0][order])} cover {cov:.4%} of weights")

spec = importlib.util.spec_from_file_location("dref", "problems/decode_layer/reference.py"); m = importlib.util.module_from_spec(spec)
sys.path.insert(0, "."); sys.path.insert(0, "problems/decode_layer"); spec.loader.exec_module(m)
gen = torch.Generator().manual_seed(1234)
report("decode router (reference _router, CPU RNG)", m._router(gen, "cpu", None)["router"])
g2 = torch.Generator().manual_seed(1)
report("bf16_proj router (normal / sqrt(8192))", torch.randn((256, 8192), generator=g2) / math.sqrt(8192))
