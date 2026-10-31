#!/usr/bin/env python3
"""How big is each variant's difference? Per differing token: number of hidden (bf16) elements that differ and by how
many bf16 ulps, number of stream (fp32) elements that differ, rel L2 of the stream diff vs the stream, and max fp32-ulp
distance. A single-ulp flip in the MoE output m spreads over all 8192 stream elements (rank-1 through the unpooler);
a lost / doubled norm partial changes a whole m row by ~1e-3..1e-2 relative."""
from pathlib import Path
import torch
PT = Path("h200/results/s10_skew/cases/pt")
SIDES = ["s10on", "s10off", "s10def", "s9on", "s9off", "s8d", "s8doff"]

def calls(r):
    return [("e%d" % i, c) for i, c in enumerate(r["eager"])] + [("g%d" % i, c) for i, c in enumerate(r["graph"])]

def ulps_f32(a, b):
    ai = a.contiguous().view(torch.int32).long(); bi = b.contiguous().view(torch.int32).long()
    ai = torch.where(ai < 0, -(ai & 0x7fffffff), ai); bi = torch.where(bi < 0, -(bi & 0x7fffffff), bi)
    return (ai - bi).abs()

def ulps_bf16(a, b):
    ai = a.contiguous().view(torch.int16).long(); bi = b.contiguous().view(torch.int16).long()
    ai = torch.where(ai < 0, -(ai & 0x7fff), ai); bi = torch.where(bi < 0, -(bi & 0x7fff), bi)
    return (ai - bi).abs()

for case, pairs in (("S9", [("s9on", "e0", "s10on", "e0"), ("s9on", "e0", "s10off", "g0")]),
                    ("U9", [("s9on", "e0", "s9on", "e1"), ("s9on", "e0", "s9on", "e3"), ("s9on", "e0", "s10on", "e0"), ("s9on", "e0", "s8d", "e3")]),
                    ("S16", [("s9on", "e0", "s9on", "e1"), ("s9on", "e0", "s10on", "e0")]),
                    ("S16F", [("s9on", "e0", "s9on", "e1"), ("s9on", "e0", "s8d", "e4"), ("s9on", "e0", "s10on", "e3")]),
                    ("S8", [("s9on", "e0", "s9on", "e1"), ("s9off", "e0", "s8doff", "e1"), ("s9on", "e0", "s9off", "e0")])):
    R = {s: torch.load(PT / f"{s}__{case}.pt") for s in SIDES}
    get = lambda s, n: dict(calls(R[s]))[n]
    print(f"=== {case}")
    for sa, na, sb, nb in pairs:
        a, b = get(sa, na), get(sb, nb)
        T = a["hidden"].shape[0]
        print(f"  {sa}.{na} vs {sb}.{nb}:")
        for t in range(T):
            uh = ulps_bf16(a["hidden"][t], b["hidden"][t]); us = ulps_f32(a["stream"][t], b["stream"][t])
            if uh.max() == 0 and us.max() == 0:
                continue
            ds = (a["stream"][t] - b["stream"][t]).float()
            print(f"    tok {t:2d}: hidden elems differ {int((uh > 0).sum()):5d} (max {int(uh.max())} ulp) | stream elems differ "
                  f"{int((us > 0).sum()):5d}/8192 (max {int(us.max())} ulp, median of differing {float(us[us > 0].float().median()) if (us > 0).any() else 0:.0f}) "
                  f"| |dstream|/|stream| {float(ds.norm() / a['stream'][t].float().norm()):.2e} | router row same: "
                  f"{torch.equal(a['rwts'][t], b['rwts'][t])}")
