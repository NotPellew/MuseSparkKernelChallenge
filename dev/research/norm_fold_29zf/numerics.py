"""GROKBOT 29zf: CPU-only numerics emulation of RMSNorm deferral / folding in muse_decode_layer.
Run: CUDA_VISIBLE_DEVICES= .venv/bin/python dev/research/norm_fold_29zf/numerics.py
Variants (all vs the fp64 reference chain of reference.ref_front / ref_back):
  BASE  : today's T>8 path: h -> bf16(h) -> pooler/router GEMV (fp32 accumulate)
  O1    : deferred: rows u=bf16((1+w)a1 s), v=bf16((1+w)b1 a), 4 fp32 sums, k1=1/rho(s1), k2=k1/rho(a)
  PRE   : WRONG: route on un-normalized h' = s1*(1+w) (no 1/rho(s1)) -> order test
  XM_A  : today: xm = fp16(p*rstd(p)*(1+w_pe)) -> W13
  XM_D  : deferred: xm' = fp16(p*(1+w_pe)) -> W13, then *rstd(p) in the epilogue
  GFOLD : see gfold.py
"""
import math, sys, os, json, statistics
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../problems/decode_layer"))
import reference as R
torch.set_num_threads(8)
dev = "cpu"
BF, F16 = torch.bfloat16, torch.float16

def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())

def rowmax(a, b):
    d = (a.double() - b.double()).norm(dim=-1) / b.double().norm(dim=-1)
    return float(d.max())

def weights(seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    dense = lambda n, k: (torch.randn((n, k), generator=g) / math.sqrt(k)).to(BF)
    vec = lambda n, s: (s * torch.randn((n,), generator=g)).to(BF)
    w = {"qkv_gate": dense(R.QKV_SIZE, R.HIDDEN), "o": dense(R.HIDDEN, R.Q_SIZE),
         "attn_residual_gate": vec(R.HIDDEN, 0.3), "pre_ffn_norm": vec(R.HIDDEN, 0.1)}
    w.update(R._router(g, dev, w["pre_ffn_norm"]))
    w["pooler"] = dense(R.D_EXPERT, R.HIDDEN)
    w["pre_expert_norm"] = vec(R.D_EXPERT, 0.1)
    w["w13s"] = dense(1024, R.D_EXPERT)  # a W13 row slice (dequantized values: rounding of x is what is tested)
    return w

SHAPES = [("d1", 1, 1), ("v1", 1, 8), ("d16", 16, 1), ("d32", 32, 1), ("v16", 16, 8), ("v32", 32, 8)]
rows = []
for wseed in range(4):
    W = weights(1000 + wseed)
    P64, Rt64 = W["pooler"].double(), W["router"].double()
    Pf, Rf = W["pooler"].float(), W["router"].float()
    g1 = 1.0 + W["pre_ffn_norm"].double(); gpe = 1.0 + W["pre_expert_norm"].double()
    a1, b1 = (t.double() for t in R.residual_coefficients(W["attn_residual_gate"]))
    for name, B, L in SHAPES:
        for iseed in range(5):
            for dist in ("normal", "outliers"):
                d = R.generate_input(B, 64, "sliding", seed=7 * wseed + 100 * iseed + 1, q_len=L, dist=dist, device=dev)
                o, _, _ = R._attention(d, d["attn_input"].float(), W, BF)
                a32 = o @ W["o"].float().T            # the o GEMV's fp32 accumulators
                a, s = a32.double(), d["stream"].double()
                # ---- fp64 reference chain
                ra = torch.sqrt(a.pow(2).mean(-1, keepdim=True) + R.POST_NORM_EPS)
                s1 = a1 * s + b1 * a / ra
                r1 = torch.sqrt(s1.pow(2).mean(-1, keepdim=True) + R.RMS_EPS)
                h = s1 / r1 * g1
                lg_ref = h @ Rt64.T
                biased_ref = torch.sigmoid(lg_ref * R.ROUTER_MULTIPLIER).float() + W["router_bias"].float()
                p_ref = h @ P64.T
                # ---- BASE: bf16(h)
                hb = h.float().to(BF).float()
                lg_b, p_b = (hb @ Rf.T).double(), (hb @ Pf.T).double()
                # ---- O1: two bf16 rows + fp32 sums
                u = ((g1 * a1 * s).float()).to(BF).float(); v = ((g1 * b1 * a).float()).to(BF).float()
                s32, a32f = s.float(), a32
                ssa = (a32f * a32f).sum(-1, keepdim=True)
                ra32 = torch.sqrt(ssa / 8192 + 1e-8)
                A1, B1 = a1.float(), b1.float()
                ss1 = ((A1 * s32) ** 2).sum(-1, keepdim=True) + 2 * (A1 * B1 * s32 * a32f).sum(-1, keepdim=True) / ra32 \
                    + ((B1 * a32f) ** 2).sum(-1, keepdim=True) / (ra32 * ra32)
                k1 = torch.rsqrt(ss1 / 8192 + 1e-5); k2 = k1 / ra32
                lg_o = (k1 * (u @ Rf.T) + k2 * (v @ Rf.T)).double()
                p_o = (k1 * (u @ Pf.T) + k2 * (v @ Pf.T)).double()
                # ---- PRE (wrong): no 1/rho(s1) before the router
                lg_pre = (s1 * g1) @ Rt64.T
                def ids_of(lg):
                    bb = torch.sigmoid(lg * R.ROUTER_MULTIPLIER).float() + W["router_bias"].float()
                    return bb.topk(8, -1).indices.int()
                def route_ok(lg):
                    return R.check_routing(ids_of(lg), biased_ref, 0) is None
                ref_ids = biased_ref.topk(8, -1).indices
                def setdiff(lg):
                    i = ids_of(lg).long()
                    return float(((ref_ids[:, :, None] == i[:, None, :]).any(-1)).logical_not().any(-1).float().mean())
                # ---- rho(p) deferral into W13
                rp = torch.sqrt(p_ref.pow(2).mean(-1, keepdim=True) + R.RMS_EPS)
                xm_ref = p_ref / rp * gpe
                y_ref = xm_ref @ W["w13s"].double().T
                p32 = p_b.float()
                rp32 = torch.rsqrt(p32.pow(2).mean(-1, keepdim=True) + 1e-5)
                xm_a = (p32 * rp32 * gpe.float()).to(F16).float()
                y_a = (xm_a @ W["w13s"].float().T).double()
                xm_d = (p32 * gpe.float()).to(F16).float()
                y_d = ((xm_d @ W["w13s"].float().T) * rp32).double()
                rows.append(dict(shape=name, T=B * L, w=wseed, i=iseed, dist=dist,
                                 p_base=rel(p_b, p_ref), p_o1=rel(p_o, p_ref), p_o1_row=rowmax(p_o, p_ref), p_base_row=rowmax(p_b, p_ref),
                                 lg_base=rel(lg_b, lg_ref), lg_o1=rel(lg_o, lg_ref),
                                 ok_base=route_ok(lg_b), ok_o1=route_ok(lg_o), ok_pre=route_ok(lg_pre),
                                 sd_base=setdiff(lg_b), sd_o1=setdiff(lg_o), sd_pre=setdiff(lg_pre),
                                 r1_min=float(r1.min()), r1_max=float(r1.max()),
                                 y_a=rel(y_a, y_ref), y_d=rel(y_d, y_ref), pmax=float(p32.abs().max() * gpe.max())))
    print("wseed", wseed, "done", flush=True)

def agg(key, f=max, sel=None):
    return {n: f([r[key] for r in rows if r["shape"] == n]) for n, _, _ in SHAPES}
out = {}
for k in ("p_base", "p_o1", "p_base_row", "p_o1_row", "lg_base", "lg_o1", "y_a", "y_d", "pmax", "r1_max"):
    out[k + "_max"] = agg(k)
out["r1_min"] = agg("r1_min", min)
for k in ("ok_base", "ok_o1", "ok_pre"):
    out[k + "_passrate"] = agg(k, lambda xs: sum(xs) / len(xs))
for k in ("sd_base", "sd_o1", "sd_pre"):
    out[k + "_mean"] = agg(k, lambda xs: sum(xs) / len(xs))
out["cases"] = len(rows)

# GFOLD (gain folded into BF16 weights): see gfold.py
json.dump(out, open(os.path.join(os.path.dirname(__file__), "numerics_result.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
