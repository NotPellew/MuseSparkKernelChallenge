#!/usr/bin/env python3
"""DIAGNOSIS ONLY (2026-11-04): does a ROUNDING-AWARE statistic separate legitimate rounding from the qualification's
planted defects on REAL weights? CPU only (no GPU, no sm_90a kernel); reuses emulate_cpu.py's setup.

  OKC_NOLOCK=1 OKC_MEM=10G dev/gpurun .venv/bin/python -I serving/m0_20261104_realprobe/diagnosis/emulate_excused.py \
      --weights /var/tmp/rp_diag_w_XXXX --out serving/m0_20261104_realprobe/diagnosis/emulate_excused.json

Statistic ("excused" rel L2): per element e_j = max(0, |out_j - ref_j| - ulp(ref_j)), i.e. the error BEYOND one BF16 ULP of
the oracle value (a final-rounding disagreement costs nothing, whatever the row's energy concentration); then the usual rel
L2 over a row / an expert block / a batch. Legitimate noise = emu32 (FP32 accumulation, the oracle's rounding points) vs the
FP64 oracle. Planted defects, applied to the ORACLE output and re-rounded to BF16, as in the qualification's fixtures
(serving/m0_20261103/README.md "C"): one row scaled by (1 + 7.8e-3), one isolated expert's rows scaled by (1 + 3.8e-3), plus
a 2x error on one 16-wide output group (a wrong block scale on one row) and one element off by 4 ULP.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("emulate_cpu", HERE / "emulate_cpu.py")
E = importlib.util.module_from_spec(spec)
sys.modules["emulate_cpu"] = E
spec.loader.exec_module(E)
M = E.M


def excused(out, ref):
    o, r = out.double(), ref.double()
    return torch.clamp((o - r).abs() - E.ulp_bf16(ref), min=0.0)


def bias(out, ref):
    """Signed mean error in ULPs, in the direction of the oracle value's sign, over elements >= 2^-8 x the block's max
    (tiny elements, whose ULP is tiny, excluded): rounding disagreements are two-sided, a scale defect is one-sided."""
    o, r = out.double(), ref.double()
    m = r.abs() >= r.abs().max() * 2.0 ** -8
    v = (torch.sign(r) * (o - r) / E.ulp_bf16(ref))[m]
    return float(v.mean()) if v.numel() else 0.0


def rel(num, ref, dim=None):
    r = ref.double()
    if dim is None:
        return float(num.norm() / r.norm().clamp_min(1e-300))
    return num.norm(dim=dim) / r.norm(dim=dim).clamp_min(1e-300)


def run(wdir, L, r, seeds):
    lo = 32 * r
    ld = lambda s: E.load(wdir, s)   # noqa: E731
    layer = types.SimpleNamespace(gate_up_proj=ld(f"L{L}.r{r}.gate_up_proj"), gate_up_proj_weight_scale=ld(f"L{L}.r{r}.gate_up_proj_weight_scale"),
                                  down_proj=ld(f"L{L}.r{r}.down_proj"), down_proj_weight_scale=ld(f"L{L}.r{r}.down_proj_weight_scale"))
    eff = (ld(f"L{L}.post_expert_norm.weight") + 1.0).to(torch.bfloat16).float()
    gs13 = M._stock_gate_global_scale(ld(f"L{L}.gate_up_proj_weight_scale_2")[lo:lo + 32])
    gs2 = M._stock_down_global_scale(ld(f"L{L}.down_proj_weight_scale_2")[lo:lo + 32])
    cases = []
    for k in range(seeds):
        for t in (128, 256, 400):
            cases.append((f"T{t}/s{k}", "std", *M._synthetic(t, 256, lo, 4242 + t + 100_000 * k, "cpu")))
        for t in (32, 128, 1024):   # iso1024: 32 rows per expert (the per-expert aggregate the redesign would need)
            cases.append((f"iso{t}/s{k}", "iso", *M._isolation(t, 256, lo, 7000 + t + 100_000 * k, "cpu")))
    X, I, W = (torch.cat([c[i] for c in cases]) for i in (2, 3, 4))
    outs = {}
    for name, dt in (("ref", torch.float64), ("emu", torch.float32)):
        M._ORACLE_DTYPE = dt
        outs[name] = M._reference(layer, X, I, W, gs13, gs2, eff, lo)
    M._ORACLE_DTYPE = torch.float64
    ref, emu = outs["ref"], outs["emu"]
    res = {"layer": L, "rank": r, "legit": {}, "planted": {}}
    a = 0
    legit_row, legit_row_ex, legit_exp, legit_exp_ex, legit_batch, legit_batch_ex = [], [], [], [], [], []
    legit_row_bias, legit_exp_bias = [], []
    plant = {"row_7.8e-3_bias": [], "expert_3.8e-3_bias": [], "row_7.8e-3": [], "row_7.8e-3_excused": [], "expert_3.8e-3": [], "expert_3.8e-3_excused": [], "group16_x2_row": [],
             "group16_x2_row_excused": [], "one_elem_4ulp_row": [], "one_elem_4ulp_row_excused": []}
    g = torch.Generator().manual_seed(L * 100 + r)
    for name, cls, x, ids, tw in cases:
        b = a + x.shape[0]
        o, rr = emu[a:b], ref[a:b]
        ex = excused(o, rr)
        nz = rr.double().norm(dim=1) > 0
        legit_row += rel((o.double() - rr.double()), rr, 1)[nz].tolist()
        legit_row_ex += rel(ex, rr, 1)[nz].tolist()
        legit_batch.append(rel(o.double() - rr.double(), rr))
        legit_row_bias += [abs(bias(o[i:i + 1], rr[i:i + 1])) for i in range(x.shape[0]) if bool(nz[i])]
        legit_batch_ex.append(rel(ex, rr))
        if cls == "iso":
            blk = x.shape[0] // 32
            for e in range(32):
                s = slice(e * blk, (e + 1) * blk)
                legit_exp.append(rel(o[s].double() - rr[s].double(), rr[s]))
                legit_exp_ex.append(rel(ex[s], rr[s]))
                legit_exp_bias.append(abs(bias(o[s], rr[s])))
            e = int(torch.randint(0, 32, (1,), generator=g))
            s = slice(e * blk, (e + 1) * blk)
            pe = (rr[s].double() * (1 + 3.8e-3)).float().to(torch.bfloat16)
            plant["expert_3.8e-3"].append((name, rel(pe.double() - rr[s].double(), rr[s])))
            plant["expert_3.8e-3_excused"].append((name, rel(excused(pe, rr[s]), rr[s])))
            plant["expert_3.8e-3_bias"].append((name, bias(pe, rr[s])))
        else:
            i = int(torch.randint(0, x.shape[0], (1,), generator=g))
            while not bool(nz[i]):
                i = (i + 1) % x.shape[0]
            pr = (rr[i:i + 1].double() * (1 + 7.8e-3)).float().to(torch.bfloat16)
            plant["row_7.8e-3"].append((name, rel(pr.double() - rr[i:i + 1].double(), rr[i:i + 1])))
            plant["row_7.8e-3_excused"].append((name, rel(excused(pr, rr[i:i + 1]), rr[i:i + 1])))
            plant["row_7.8e-3_bias"].append((name, bias(pr, rr[i:i + 1])))
            q = rr[i:i + 1].clone()
            j0 = int(torch.randint(0, 256, (1,), generator=g)) * 16
            q[0, j0:j0 + 16] = (q[0, j0:j0 + 16].double() * 2).float().to(torch.bfloat16)
            plant["group16_x2_row"].append((name, rel(q.double() - rr[i:i + 1].double(), rr[i:i + 1])))
            plant["group16_x2_row_excused"].append((name, rel(excused(q, rr[i:i + 1]), rr[i:i + 1])))
            q = rr[i:i + 1].clone()
            jm = int(q.double().abs().argmax())
            q[0, jm] = (q[0, jm].double() + 4 * E.ulp_bf16(q[0, jm:jm + 1])[0] * (1 if float(q[0, jm]) >= 0 else -1)).float().to(torch.bfloat16)
            plant["one_elem_4ulp_row"].append((name, rel(q.double() - rr[i:i + 1].double(), rr[i:i + 1])))
            plant["one_elem_4ulp_row_excused"].append((name, rel(excused(q, rr[i:i + 1]), rr[i:i + 1])))
        a = b
    q = lambda v: E.quant(v)   # noqa: E731
    res["legit"] = {"row": q(legit_row), "row_excused": q(legit_row_ex), "expert": q(legit_exp), "expert_excused": q(legit_exp_ex),
                    "batch": q(legit_batch), "batch_excused": q(legit_batch_ex),
                    "row_abs_bias_ulp": q(legit_row_bias), "expert_abs_bias_ulp": q(legit_exp_bias), "rows": len(legit_row), "experts": len(legit_exp)}
    res["planted"] = {k: {"min": min(v for _, v in vals), "max": max(v for _, v in vals), "n": len(vals)} for k, vals in plant.items()}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=4)
    a = ap.parse_args()
    out = [run(Path(a.weights), L, r, a.seeds) for L, r in ((1, 0), (59, 6))]
    Path(a.out).write_text(json.dumps(out, indent=1))
    for x in out:
        print(json.dumps(x, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
