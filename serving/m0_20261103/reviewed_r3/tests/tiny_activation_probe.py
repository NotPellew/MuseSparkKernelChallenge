#!/usr/bin/env python3
"""Round-3 probe for the box's tiny-activation case (R-S B-R2-4): how far stock Marlin is from the M0b oracle, and from
itself, when the expert input is scaled by 2^-20 / 2^-12 / 2^-8 / 1 / 2^6 (judge image, this PC's sm_120 card).

Stock Marlin decodes NVFP4 with a 2^-119 offset (marlin_utils_fp4.py: global scale x 2^(126 - 7)), so its FP32
accumulator and the BF16 rounding of it are subnormal for |acc| < 2^-7. The M0b oracle (and the M0b kernel, 2^-62
offset) round at full precision there. The box gates M0b vs stock per case; this shows whether stock itself can meet
that at each scale. Also: stock A/A (rerun of one prepared copy; a second prepared copy) per scale.
Usage (PC): OKC_MEM=4G dev/gpurun bash serving/m0_20261103/tests/tiny_activation_probe.sh
"""
from __future__ import annotations

import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import image_check_m0 as ic  # noqa: E402  (reuses its stand-in layer, norm and stock Marlin wrapper)

port = ic.port


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    port._ORACLE_DTYPE = torch.float32
    w = ic.layer_weights()
    norm = ic.make_norm(w["post_norm_w"])
    eff = 1.0 + port._kernel_norm_weight(norm).float()
    lo = 96
    layer = ic.StandInLayer(w, lo, 256, norm)
    gs13 = port._stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
    gs2 = port._stock_down_global_scale(layer.down_proj_weight_scale_2)
    stock_a = ic.marlin_stock(w, eff.to(torch.bfloat16), lo, 256)
    stock_b = ic.marlin_stock(w, eff.to(torch.bfloat16), lo, 256)
    x0, ids, tw = port._synthetic(32, 256, lo, 77, ic.DEV)
    rows = []
    for e in (-20, -16, -12, -8, 0, 6):
        x = (x0.float() * 2.0 ** e).to(torch.bfloat16)
        o = port._reference(layer, x, ids, tw, gs13, gs2, eff, lo)
        a1, a2, b = stock_a(x, ids, tw), stock_a(x, ids, tw), stock_b(x, ids, tw)
        # the accumulator scale at this input scale: |acc| of gate/up for the first local route's expert
        le = int(ids[0][(ids[0] >= lo) & (ids[0] < lo + 32)][0]) - lo
        acc = x[:1].double() @ port._dequant(layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le],
                                             torch.ones((), device=ic.DEV)).double().T
        r = {"scale_log2": e, "median_abs_acc_gateup": float(acc.abs().median()),
             "share_acc_below_2^-7": float((acc.abs() < 2.0 ** -7).double().mean()),
             "stock_vs_oracle": ic.rel(a1, o), "stock_row_vs_oracle": float(port._row_rel(a1, o).max()),
             "stock_bit_equal_oracle": float((a1.view(torch.int16) == o.view(torch.int16)).float().mean()),
             "stock_aa_rerun": ic.rel(a2, a1), "stock_aa_copies": ic.rel(b, a1),
             "stock_aa_bit_equal": min(float((a2.view(torch.int16) == a1.view(torch.int16)).float().mean()),
                                       float((b.view(torch.int16) == a1.view(torch.int16)).float().mean())),
             "finite_stock": bool(torch.isfinite(a1.float()).all()), "finite_oracle": bool(torch.isfinite(o.float()).all())}
        rows.append(r)
        print(f"x*2^{e:>3}: median |acc| {r['median_abs_acc_gateup']:.2e} ({100 * r['share_acc_below_2^-7']:.0f}% < 2^-7) | "
              f"stock vs oracle {r['stock_vs_oracle']:.2e} (row {r['stock_row_vs_oracle']:.2e}, bit-equal "
              f"{r['stock_bit_equal_oracle']:.3f}) | stock A/A rerun {r['stock_aa_rerun']:.1e} copies {r['stock_aa_copies']:.1e} "
              f"bit-equal {r['stock_aa_bit_equal']:.4f}", flush=True)
    out = os.path.join("/out" if os.path.isdir("/out") else os.path.join(HERE, "out"), "tiny_activation_probe.json")
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=1)
    print("TINY_PROBE done", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
