#!/usr/bin/env python3
"""Where in the 8192 columns does a variant's stream difference sit? Top elements of |d stream| and |d hidden| with
their column indices; how much of the L2 the top-k carry; column-block structure (64 / 128 / 256 / 1024)."""
from pathlib import Path
import torch
PT = Path("h200/results/s10_skew/cases/pt")

def calls(r):
    return dict([("e%d" % i, c) for i, c in enumerate(r["eager"])] + [("g%d" % i, c) for i, c in enumerate(r["graph"])])

def show(case, sa, na, sb, nb, t):
    A = calls(torch.load(PT / f"{sa}__{case}.pt"))[na]; B = calls(torch.load(PT / f"{sb}__{case}.pt"))[nb]
    ds = (B["stream"][t] - A["stream"][t]).double(); dh = (B["hidden"][t].double() - A["hidden"][t].double())
    s = A["stream"][t].double()
    o = ds.abs().argsort(descending=True)
    tot = float(ds.pow(2).sum())
    print(f"=== {case} {sa}.{na} -> {sb}.{nb} token {t}: |ds| {ds.norm():.3e} |s| {s.norm():.3e} rms(s) {s.pow(2).mean().sqrt():.3e}")
    for k in (1, 2, 4, 8, 16, 64, 256):
        print(f"   top-{k:3d} share of |ds|^2: {float(ds[o[:k]].pow(2).sum()) / tot:.4f}")
    print("   top 16 columns:", [(int(i), f"{float(ds[i]):+.3e}", f"s={float(s[i]):+.3e}") for i in o[:16]])
    # relative change of the non-top elements (after removing the top 64): is it a uniform scale (rmsnorm) change?
    rest = o[64:]
    r = ds[rest] / s[rest]
    print(f"   rest (all but top 64): d/s median {float(r.median()):+.3e}, mean {float(r.mean()):+.3e}, std {float(r.std()):.3e}")
    oh = dh.abs().argsort(descending=True)
    print("   hidden: differing", int((dh != 0).sum()), "top:", [(int(i), f"{float(dh[i]):+.3e}") for i in oh[:8]])
    blk = {}
    for bs in (64, 128, 256, 512, 1024):
        e = ds.view(-1, bs).pow(2).sum(1)
        top = e.argsort(descending=True)[:4]
        blk[bs] = [(int(b), f"{float(e[b]) / tot:.3f}") for b in top]
    print("   block energy shares:", blk)

show("S9", "s9on", "e0", "s10on", "e0", 8)
show("S9", "s9on", "e0", "s10off", "g0", 1)
show("U9", "s9on", "e0", "s9on", "e1", 1)
show("U9", "s9on", "e0", "s9on", "e3", 0)
show("S16F", "s9on", "e0", "s9on", "e1", 4)
show("S8", "s9off", "e0", "s8doff", "e1", 0)
