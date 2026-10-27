"""LOCAL analysis (imports problems/decode_layer/reference.py: local analysis only). decode_layer router hi/lo
compressibility (its router rows have a component along the stream mean, so check it separately).
  dev/gpurun .venv-judge/bin/python dev/compress/router_dl_stats.py
"""
import math
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "problems", "decode_layer"))
import reference as R  # noqa: E402


def ent(c):
    p = c.double() / c.sum()
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def win(h, w):
    best = max(int(h[b:b + w].sum()) for b in range(1, 256 - w))
    return int(h.sum()) - best


r = R._router(torch.Generator(device="cuda").manual_seed(R.WEIGHTS_SEED if hasattr(R, "WEIGHTS_SEED") else 1),
              "cuda", None)["router"].float()
hi = r.to(torch.bfloat16)
lo = (r - hi.float()).to(torch.bfloat16)
n = r.numel()
eh = (hi.view(torch.int16).to(torch.int32) >> 7) & 0xFF
el = (lo.view(torch.int16).to(torch.int32) >> 7) & 0xFF
hh = torch.bincount(eh.flatten(), minlength=256).cpu()
hl = torch.bincount(el.flatten(), minlength=256).cpu()
nz = el > 0
d = (eh - el)[nz]
hd = torch.bincount(d.flatten(), minlength=64).cpu()
print(f"decode_layer router {tuple(r.shape)}: hi exp H={ent(hh):.3f} b, 16-window misses {win(hh, 16)} "
      f"({100 * win(hh, 16) / n:.4f}%); lo exp H={ent(hl):.3f}; lo rel. exp (e_hi - e_lo) H={ent(hd):.3f} b, "
      f"4-bit code d=8..22 misses {int(nz.sum()) - int(hd[8:23].sum())} + {int((~nz).sum())} zero lo")
joint = torch.bincount((eh * 256 + el).flatten(), minlength=65536).cpu()
print(f"  joint (e_hi, e_lo) H={ent(joint):.3f} b -> pair bound {16 + ent(joint):.2f} b/w vs 32 "
      f"({100 * (1 - (16 + ent(joint)) / 32):.1f}% fewer); 12+12 scheme = 24 b/w (25% fewer)")
