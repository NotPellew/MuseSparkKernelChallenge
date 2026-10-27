"""LOCAL analysis (imports reference.py: fine for local analysis only). Router hi/lo compressibility.

  flock /tmp/okc_gpu.lock .venv-judge/bin/python dev/compress/router_stats.py

hi = bf16(W), lo = bf16(W - hi) (the incumbent's split). Reports per plane: exponent entropy, best 15/16-wide
window coverage, lo exponent relative to hi (d = e_hi - e_lo) entropy and coverage, exact zeros, and the resulting
bits/weight for (a) hi 12-bit + lo 12-bit (relative 4-bit code), (b) FP32 exponent-only coding.
"""
import math
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
import reference  # noqa: E402


def ent(counts):
    p = counts.double() / counts.sum()
    p = p[p > 0]
    return float(-(p * p.log2()).sum())


def best_win(hist, width, lo_ok=1):
    best, b0 = -1, 0
    for b in range(lo_ok, 256 - width + 1):
        s = int(hist[b:b + width].sum())
        if s > best:
            best, b0 = s, b
    return b0, best


def main():
    W = reference.generate_weights(reference.WEIGHTS_SEED)
    r = W["router"]
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    assert torch.equal(hi.float() + lo.float(), hi.float() + lo.float())
    exact_rec = (hi.float() + lo.float() == r).float().mean().item()
    n = r.numel()
    hb = hi.view(torch.int16).to(torch.int32)
    lb = lo.view(torch.int16).to(torch.int32)
    eh = (hb >> 7) & 0xFF
    el = (lb >> 7) & 0xFF
    hh = torch.bincount(eh.flatten(), minlength=256).cpu()
    hl = torch.bincount(el.flatten(), minlength=256).cpu()
    print(f"router [256, 8192] fp32; hi+lo reconstructs fp32 exactly for {100 * exact_rec:.4f}% of weights")
    for name, h in (("hi", hh), ("lo", hl)):
        b15, c15 = best_win(h, 15)
        b16, c16 = best_win(h, 16)
        print(f"{name}: exp entropy {ent(h):.3f} b | zeros(exp0) {int(h[0])} | win15 {b15}-{b15 + 14} out "
              f"{n - c15} ({100 * (n - c15) / n:.4f}%) | win16 {b16}-{b16 + 15} out {n - c16} "
              f"({100 * (n - c16) / n:.4f}%) | bits/w (sign+mant 8 + exp entropy) {8 + ent(h):.2f}")
    nz = el > 0
    d = (eh - el)[nz]
    hd = torch.bincount(d.flatten(), minlength=64).cpu()
    cs = hd.cumsum(0)
    print(f"lo exponent relative to hi: d = e_hi - e_lo over {int(nz.sum())} nonzero lo; entropy {ent(hd):.3f} b; "
          f"lo == 0: {int((~nz).sum())}")
    print("  P(d): " + " ".join(f"{k}:{hd[k] / nz.sum().item():.4f}" for k in range(8, 20) if hd[k] > 0))
    for bits in (2, 3, 4):
        w = 2 ** bits - 1  # one code kept for escape (lo -> 0, patched)
        cov = int(hd[8:8 + w].sum())
        print(f"  {bits}-bit relative code (d 8..{8 + w - 1}, 1 escape): exceptions {int(nz.sum()) - cov} "
              f"({100 * (int(nz.sum()) - cov) / n:.4f}%)")
    # joint entropy of (hi exponent, lo exponent) to bound any exponent coding of the pair
    joint = torch.bincount((eh * 256 + el).flatten(), minlength=65536).cpu()
    print(f"joint (e_hi, e_lo) entropy {ent(joint):.3f} b -> pair bound 16 + {ent(joint):.2f} = "
          f"{16 + ent(joint):.2f} b/w vs 32 (hi+lo) ({100 * (1 - (16 + ent(joint)) / 32):.1f}% fewer bytes)")
    print(f"scheme A: hi 12 b (4-bit window code) + lo 12 b (4-bit relative code) = 24 b/w -> 25.0% fewer bytes;"
          f" router 8.39 MB -> 6.29 MB")
    # FP32 direct: exponent-only coding
    fb = r.view(torch.int32)
    ef = (fb >> 23) & 0xFF
    hf = torch.bincount(ef.flatten(), minlength=256).cpu()
    b16, c16 = best_win(hf, 16)
    print(f"fp32 direct: exp entropy {ent(hf):.3f} b -> 1 + 23 + {ent(hf):.2f} = {24 + ent(hf):.2f} b/w "
          f"({100 * (1 - (24 + ent(hf)) / 32):.1f}% fewer); 4-bit window {b16}-{b16 + 15} out {n - c16} -> 28 b/w "
          f"(12.5%)")
    # mantissa entropy check (lo plane low byte, hi mantissa): should be ~7 bits
    mh = torch.bincount((hb & 0x7F).flatten(), minlength=128).cpu()
    ml = torch.bincount((lb & 0x7F).flatten(), minlength=128).cpu()
    print(f"mantissa entropy hi {ent(mh):.3f} lo {ent(ml):.3f} (of 7)")
    # other BF16 layers, for reference
    for layer in ("qkv_gate", "o", "pooler", "unpooler"):
        w = W[layer]
        b = w.view(torch.int16).to(torch.int32)
        h = torch.bincount(((b >> 7) & 0xFF).flatten(), minlength=256).cpu()
        full = torch.bincount((b & 0xFFFF).flatten(), minlength=65536).cpu()
        print(f"{layer}: exp entropy {ent(h):.3f}, full bf16 entropy {ent(full):.3f} b/w")


if __name__ == "__main__":
    main()
