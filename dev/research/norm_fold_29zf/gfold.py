"""GROKBOT 29zf: is folding a norm gain (1+w) into BF16 weights lossless? (CPU)"""
import sys, os, json, math, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../problems/decode_layer"))
import reference as R
BF = torch.bfloat16
res = {}
for seed in range(3):
    g = torch.Generator().manual_seed(2000 + seed)
    P = (torch.randn((R.D_EXPERT, R.HIDDEN), generator=g) / math.sqrt(R.HIDDEN)).to(BF)
    w = (0.1 * torch.randn((R.HIDDEN,), generator=g)).to(BF)
    gp = 1.0 + w.float()
    Pp = (P.float() * gp[None, :]).to(BF)
    exact = P.double() * gp.double()[None, :]
    back = (Pp.float() / gp[None, :]).to(BF)
    ncol = sum(int(torch.unique(Pp[:, j].float()).numel() < torch.unique(P[:, j].float()).numel()) for j in range(512))
    hh = torch.randn(32, R.HIDDEN, generator=g).double()
    ref = (hh * gp.double()) @ P.double().T
    res[seed] = dict(
        not_bit_recoverable_frac=float((back != P).float().mean()),
        rounded_frac=float(((Pp.double() - exact) != 0).float().mean()),
        max_rel_rounding=float(((Pp.double() - exact).abs() / exact.abs().clamp(min=1e-30)).max()),
        cols_with_collisions_of512=ncol,
        p_err_fold=float(((hh @ Pp.double().T) - ref).norm() / ref.norm()),
        p_err_bf16_activation=float(((hh * gp.double()).float().to(BF).double() @ P.double().T - ref).norm() / ref.norm()))
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(__file__), "gfold_result.json"), "w"), indent=1)
