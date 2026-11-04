#!/usr/bin/env python3
"""L59.r2 analysis, part 3 (CPU only): the SAME reconstructed inputs and real weights as trace_l59r2.py (which proves
them by a 4096 / 4096 bit-exact reproduction of the retained oracle row), run through the oracle's rounding points with
FP32 ACCUMULATION MODELS instead of FP64. The models are CLAIMED stand-ins for a defect-free FP32 kernel; none is M0d's or
stock's exact order (wgmma / mma.sync internals are not modelled):
  blas32   the module's oracle with _ORACLE_DTYPE = float32 (CPU BLAS order)
  seq_rn   k in order, one FP32 add (round to nearest) per product
  k16_rn   exact 16-wide k chunks added into an FP32 accumulator, round to nearest
  k16_rz   the same, round toward zero (a truncating-adder model)
  k16_rz_g1 / k16_rz_g2   k16_rz in only GEMM1 / only GEMM2 (FP64 in the other): which GEMM moves channel 401
Compared, per model, with the retained M0d / stock / oracle rows of the iso32 row 17.
  OKC_NOLOCK=1 OKC_MEM=8G dev/gpurun .venv/bin/python -I serving/m0_20261104_gate/l59r2/trace_fp32.py --weights /var/tmp/l59r2_w_XXXX"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trace_l59r2 as TL  # noqa: E402  (loads the frozen module by path, md5-checked)
import philox as P  # noqa: E402
M = TL.M


def acc_model(xrow: torch.Tensor, D: torch.Tensor, model: str) -> torch.Tensor:
    """xrow [K] on the BF16 grid (FP64), D [N, K] e2m1 x sf (FP64): every product is exact in FP32."""
    if model == "fp64":
        return D @ xrow
    if model == "blas32":
        return (D.float() @ xrow.float()).double()
    prods = D * xrow[None, :]                       # exact
    K = prods.shape[1]
    if model == "seq_rn":
        acc = torch.zeros(D.shape[0], dtype=torch.float32)
        for k in range(K):
            acc = acc + prods[:, k].float()
        return acc.double()
    chunk = prods.reshape(D.shape[0], K // 16, 16).sum(-1)   # exact enough in FP64
    acc = np.zeros(D.shape[0], dtype=np.float32)
    rz = model == "k16_rz"
    for c in range(K // 16):
        s = acc.astype(np.float64) + chunk[:, c].numpy()
        r = s.astype(np.float32)
        if rz:
            over = np.abs(r.astype(np.float64)) > np.abs(s)
            r = np.where(over, np.nextafter(r, np.float32(0.0)), r)
        acc = r
    return torch.from_numpy(acc.astype(np.float64))


def run(x, tw, W, g1: str, g2: str, act32: bool):
    D13, D2, g13d, g2d, effd = W
    acc1 = acc_model(x.double(), D13, g1)[None]
    h = M._bf16(M._stock_first(acc1) * g13d)
    gate, up = h[:, :TL.I], h[:, TL.I:]
    if act32:
        g32, u32 = gate.float(), up.float()
        av = (g32 / (1.0 + torch.exp(-g32)) * u32).to(torch.bfloat16).double()
    else:
        av = M._bf16(gate / (1.0 + torch.exp(-gate)) * up)
    acc2 = acc_model(av[0], D2, g2)[None]
    y = M._bf16(M._stock_first(acc2) * g2d)
    z = y * effd
    zn = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + M._POST_NORM_EPS)
    o = (zn * float(tw)).to(torch.float32).to(torch.bfloat16)[0]
    return {"h": h, "a": av, "acc2": acc2, "y": y, "o": o}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=str(HERE / "trace_fp32.json"))
    a = ap.parse_args()
    wdir = Path(a.weights)
    rec = json.loads(TL.ITEM.read_text())
    fd = rec["failing_dumps"][0]
    want = {k: torch.tensor(fd[k], dtype=torch.int16) for k in ("oracle", "m0d", "stock")}
    # inputs exactly as trace_l59r2 found them (nearest rounding of every element; it reproduces 4096 / 4096)
    val, err = P.normal(TL.SEED, TL.T * TL.H, 0, idx=np.arange(TL.ROW * TL.H, (TL.ROW + 1) * TL.H))
    x = torch.tensor(val.astype(np.float32)).to(torch.bfloat16)
    sc = torch.tensor(P.uniform(TL.SEED, TL.T * 256, 4).reshape(TL.T, 256))
    sc[:, TL.LO:TL.LO + 32] += 0.35
    top = sc[TL.ROW].topk(8).values.float()
    tw = float(top[0] / top.sum())
    t13, s13 = TL.load(wdir, f"L{TL.L}.e{TL.E}.gate_up_proj")[0], TL.load(wdir, f"L{TL.L}.e{TL.E}.gate_up_proj_weight_scale")[0]
    t2, s2 = TL.load(wdir, f"L{TL.L}.e{TL.E}.down_proj")[0], TL.load(wdir, f"L{TL.L}.e{TL.E}.down_proj_weight_scale")[0]
    g13, g2 = TL.load(wdir, f"L{TL.L}.gate_up_proj_weight_scale_2"), TL.load(wdir, f"L{TL.L}.down_proj_weight_scale_2")
    w = TL.load(wdir, f"L{TL.L}.post_expert_norm.weight")
    eff = (w + 1.0).to(torch.bfloat16).float()
    gs13, gs2 = M._stock_gate_global_scale(g13[TL.E:TL.E + 1])[0], M._stock_down_global_scale(g2[TL.E:TL.E + 1])[0]
    W = (M._dequant(t13, s13, torch.ones(())), M._dequant(t2, s2, torch.ones(())), gs13.double(), gs2.double(), eff.double())
    base = run(x, tw, W, "fp64", "fp64", False)
    assert int((base["o"].view(torch.int16) == want["oracle"]).sum()) == TL.H, "inputs do not reproduce the oracle row"
    j = 401
    D2 = W[1]
    models = [("blas32", "blas32", True), ("seq_rn", "seq_rn", True), ("k16_rn", "k16_rn", True), ("k16_rz", "k16_rz", True),
              ("k16_rz", "fp64", False), ("fp64", "k16_rz", False), ("seq_rn", "fp64", False), ("fp64", "seq_rn", False),
              ("blas32", "fp64", False), ("fp64", "blas32", False)]
    out = {"oracle_reproduced": True, "acc2_401_fp64": float(base["acc2"][0, j]), "boundary": -204.5, "models": []}
    for g1, g2, act32 in models:
        r = run(x, tw, W, g1, g2, act32)
        ob = r["o"].view(torch.int16)
        da = (r["a"][0] - base["a"][0])
        flips = (da != 0).nonzero().flatten()
        contrib = (da * D2[j])
        top_c = contrib.abs().topk(5)
        out["models"].append({
            "gemm1": g1, "gemm2": g2, "silu_fp32": act32,
            "h_elements_differing_from_oracle": int((r["h"] != base["h"]).sum()), "a_elements_differing": int(flips.numel()),
            "acc2_401": float(r["acc2"][0, j]), "acc2_401_shift_from_a_flips": float(contrib.sum()),
            "acc2_401_shift_largest_terms": [[int(k), float(contrib[k])] for k in top_c.indices.tolist()],
            "y401": float(r["y"][0, j]), "y_elements_differing": int((r["y"] != base["y"]).sum()),
            "out401": float(r["o"][j]),
            "equal_to_m0d": int((ob == want["m0d"]).sum()), "equal_to_stock": int((ob == want["stock"]).sum()),
            "equal_to_oracle": int((ob == want["oracle"]).sum()),
            "row_rel_vs_oracle": float((r["o"].double() - base["o"].double()).norm() / base["o"].double().norm())})
        print(json.dumps(out["models"][-1]), flush=True)
    # sensitivity: the spread of acc2[401] under random one-step flips of `a` at the rate the FP32 models show
    a64 = base["a"][0]
    ulp_a = torch.where(a64 != 0, torch.pow(2.0, torch.floor(torch.log2(a64.abs().clamp_min(1e-30))) - 7), torch.zeros_like(a64))
    out["acc2_401_sensitivity"] = {"sum_abs_one_step_a_terms": float((ulp_a * D2[j]).abs().sum()),
                                   "rms_one_step_a_term": float((ulp_a * D2[j]).pow(2).mean().sqrt())}
    Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
