"""Root-cause study of the C1 routing edge: per seed, the router input h and biased scores of
  ref    the BF16-query reference (R.ref_front; the check's target)
  e4     the E4M3-query reference (R.ref_front(..., e4m3): FP32 qkv, q rounded once)
and of emulated attentions (FP64 softmax / PV over the same FP8 cache, then the reference's FP32 tail), each
changing ONE numerics step, all from the BF16 qkv GEMM output the kernels see:
  cr_e4  q = e4m3(rms(correctly rounded bf16 qkv))
  (the bq_* and c1emu variants use the layer's own qkv GEMM output: cuBLAS above T32 is not correctly rounded)
  bq_e4  q = e4m3(rms(bf16 qkv))            -- C1's query
  bq_sg  q = e4m3(bf16(rms(bf16 qkv)))      -- SGLang / FA3's query (FusedQKNorm bf16, then .to(fp8))
  bq_bf  q = bf16(rms(bf16 qkv) * 5.473)    -- a BF16-query kernel
  bq_hl  q = (hi + lo) / 32, hi = e4m3(32 q), lo = e4m3(32 q - hi)   -- the hi/lo E4M3 split
  c1emu  bq_e4 + the k/v bytes C1 stored + P rounded to f16 (l from unrounded p) + BF16 gated output
and of the candidate itself:
  c1a    C1's gated attention output (bf16, dbg hook) -> the reference's FP32 tail  (attention-kernel effect only)
  lay    the layer's own h (dbg hook, bf16 boundary kernel), KEEP with the layer's own ids
Per variant: rel L2 of the gated attention output vs ref's, rel L2 of h, RMS of the biased-score error, the
per-token routing stress D_t = max_{j not in ref top8} d_j - min_{i in ref top8, local} d_i (d = biased - ref
biased; a KEEP failure needs D_t > 0.03), and the KEEP statistic (largest ref margin over the 9th best of a
dropped local ref top-8 expert; the check fails above 0.03).
usage: python route_num.py <cand.py> "<case>" <nseeds> <seed0> <out.npz>
"""
import sys
import time

import numpy as np
import torch

DL = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer"
sys.path.insert(0, DL)
import local_check as lc  # noqa: E402
import reference as R  # noqa: E402

cand, case_s, nseeds, seed0, out_path = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
weights = R.generate_weights(R.WEIGHTS_SEED)
mod = lc.load_module(cand)
if hasattr(mod, "CZ_CORES"):
    mod.CZ_CORES = False
state = mod.prepare({k: v.clone() for k, v in weights.items()})
E4 = torch.float8_e4m3fn
W = {k: v.float() for k, v in weights.items() if k in ("qkv_gate", "o")}
alpha1, beta1 = R.residual_coefficients(weights["attn_residual_gate"])


def rms(x, eps=R.RMS_EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def qround(qn, mode):
    """qn: normalized query [T, 16, 64] (fp32) -> the query the kernel multiplies (incl. qk_scale_factor)."""
    f = R.QK_SCALE_FACTOR
    if mode == "ref":
        return (qn * f).to(torch.bfloat16).float()
    if mode == "e4":
        return qn.to(E4).float() * f
    if mode == "sg":
        return qn.to(torch.bfloat16).to(E4).float() * f
    if mode == "bf":
        return (qn * f).to(torch.bfloat16).float()
    if mode == "hl":
        x = qn * 32.0
        hi = x.to(E4).float()
        lo = (x - hi).to(E4).float()
        return (hi + lo) / 32.0 * f
    raise ValueError(mode)


def emu_attn(data, qkv, qmode, knew=None, vnew=None, p16=False, obf=False, p8=False):
    """Gated attention output [T, 1024] fp32 from qkv [T, 2304] (fp32 values), FP64 softmax / PV."""
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    T = B * L
    q, k, v, gate = qkv.split([R.Q_SIZE, R.KV_SIZE, R.KV_SIZE, R.Q_SIZE], dim=-1)
    pos = (data["seq_lens"].long()[:, None] + torch.arange(L, device=qkv.device)).reshape(-1)
    qn = rms(q.reshape(T, R.HQ, R.HEAD_DIM))
    kn = rms(k.reshape(T, R.HKV, R.HEAD_DIM))
    if cfg["rope_theta"]:
        qn, kn = R._rope(qn, pos, cfg["rope_theta"]), R._rope(kn, pos, cfg["rope_theta"])
    qq = qround(qn, qmode).double().view(B, L, R.HQ, R.HEAD_DIM)
    ks, vs = data["k_scale"].double(), data["v_scale"].double()
    if knew is None:
        knew = R._quant(kn, data["k_scale"])
    if vnew is None:
        vnew = R._quant(v.reshape(T, R.HKV, R.HEAD_DIM), data["v_scale"])
    knew = knew.view(B, L, R.HKV, R.HEAD_DIM)
    vnew = vnew.view(B, L, R.HKV, R.HEAD_DIM)
    kf = data["k_cache"].view(-1, R.HKV, R.HEAD_DIM)
    vf = data["v_cache"].view(-1, R.HKV, R.HEAD_DIM)
    group, window, size = R.HQ // R.HKV, cfg["window"], cfg["page_size"]
    out = torch.empty((B, L, R.HQ, R.HEAD_DIM), dtype=torch.float64, device=qkv.device)
    for b in range(B):
        seq = int(data["seq_lens"][b])
        first = max(0, seq - window + 1) if window else 0
        past = torch.arange(first, seq, device=qkv.device)
        rows = data["page_table"][b].long()[past // size] * size + past % size
        keys = torch.cat([kf[rows].double(), knew[b].double()]) * ks
        vals = torch.cat([vf[rows].double(), vnew[b].double()]) * vs
        n = L
        s = torch.einsum("lkgd,tkd->lkgt", qq[b].reshape(n, R.HKV, group, R.HEAD_DIM), keys) * cfg["sm_scale"]
        assert L == 1
        m = s.max(-1, keepdim=True).values
        p = torch.exp(s - m)
        l = p.sum(-1, keepdim=True)
        pv = p.half().double() if p16 else p
        if p8:  # FA3's FP8 PV: P scaled by 2^8 (Max_offset 8) and cast to E4M3; the row sum from unrounded P
            pv = (p * 256.0).float().to(E4).double() / 256.0
        out[b] = (torch.einsum("lkgt,tkd->lkgd", pv, vals) / l).reshape(n, R.HQ, R.HEAD_DIM)
    o = rms(out.float()).reshape(T, R.Q_SIZE) * torch.sigmoid(gate)
    return o.to(torch.bfloat16).float() if obf else o


def tail(data, o):
    a = o @ W["o"].T
    s1 = alpha1 * data["stream"].float() + beta1 * R._rms(a, R.POST_NORM_EPS)
    h = R._rms(s1) * (1.0 + weights["pre_ffn_norm"].float())
    return h, R.route(h, weights)[1]


def stats(biased, ref_biased, ids, ls):
    """(rms d, D_t [T], KEEP stat)"""
    d = biased - ref_biased
    best = ref_biased.topk(R.TOP_K, dim=-1)
    ninth = ref_biased.topk(R.TOP_K + 1, dim=-1).values[:, -1:]
    in8 = torch.zeros_like(d, dtype=torch.bool).scatter_(1, best.indices, True)
    local = (torch.arange(R.N_EXPERTS, device=d.device) - ls) % R.N_EXPERTS < R.LOCAL_EXPERTS
    dmax_out = d.masked_fill(in8, -1e9).max(-1).values
    dmin_in = d.masked_fill(~(in8 & local[None, :]), 1e9).min(-1).values
    D = (dmax_out - dmin_in).clamp(min=-1.0)
    D = torch.where(dmin_in > 1e8, torch.full_like(D, -1.0), D)
    kept = (best.indices[:, :, None] == ids.long()[:, None, :]).any(-1)
    lost = ((best.indices - ls) % R.N_EXPERTS < R.LOCAL_EXPERTS) & ~kept
    g = best.values - ninth
    keep = float(g[lost].max()) if lost.any() else 0.0
    return float(d.pow(2).mean().sqrt()), D, keep


VARS = ["e4", "cr_e4", "bq_e4", "bq_sg", "fa3emu", "bq_bf", "bq_hl", "c1emu", "c1a", "lay"]
rec = {v: {"herr": [], "oerr": [], "drms": [], "keep": [], "D": []} for v in VARS}
rec["sanity"] = []
routes = []
t0 = time.time()
for si in range(nseeds):
    seed = seed0 + si
    case = lc.parse_case(case_s, seed)
    data = lc.make_data(case, weights)
    T = data["config"]["tokens"]
    plan = mod._plan_for(state, T)
    with torch.no_grad():
        fbf = R.ref_front(data, weights)
        fe4 = R.ref_front(data, weights, E4)
        ls = fbf["local_start"]
        x = data["attn_input"].float()
        qkv32 = x @ W["qkv_gate"].T
        qkvr = qkv32.to(torch.bfloat16).float()  # correctly rounded
        qkvb = mod._gemm(data["attn_input"], state["qkv_gate"], plan["qkv"], state, plan["pdl"]).float()  # the layer's
        o_ref = emu_attn(data, qkv32, "ref")
        h_ref2, b_ref2 = tail(data, o_ref)
        rec["sanity"].append(float((h_ref2 - fbf["h"]).norm() / fbf["h"].norm()))
        # the candidate (writes its new k/v rows into the cache at cache_loc; the reference never reads those)
        attn_c = mod._attn_choice(state, data["config"], data["page_table"].shape, plan)
        routes.append(attn_c[0])
        state["dbg"] = {}
        out = mod._layer(data, state, plan)
        torch.cuda.synchronize()
        dbg = state.pop("dbg")
        attn_c1 = dbg["attn"].float().view(T, R.Q_SIZE)
        h_lay = dbg["h"].float()
        loc = data["cache_loc"]
        knew_c1 = data["k_cache"].view(-1, R.HKV, R.HEAD_DIM)[loc]
        vnew_c1 = data["v_cache"].view(-1, R.HKV, R.HEAD_DIM)[loc]
        res = {}
        for v in VARS:
            if v == "e4":
                h, bb, o = fe4["h"], fe4["biased"], None
            elif v == "c1a":
                o = attn_c1
                h, bb = tail(data, o)
            elif v == "lay":
                h, o = h_lay, None
                bb = R.route(h, weights)[1]
            elif v == "cr_e4":
                o = emu_attn(data, qkvr, "e4")
                h, bb = tail(data, o)
            elif v == "fa3emu":
                o = emu_attn(data, qkvb, "sg", p8=True)
                h, bb = tail(data, o.to(torch.bfloat16).float())
            elif v == "c1emu":
                o = emu_attn(data, qkvb, "hl" if getattr(mod, "C1_QSPLIT", False) else "e4", knew=knew_c1,
                             vnew=vnew_c1, p16=True, obf=True)
                o_emu = o
                h, bb = tail(data, o)
            else:
                o = emu_attn(data, qkvb, v.split("_")[1])
                h, bb = tail(data, o)
            ids = out[2] if v == "lay" else bb.topk(R.TOP_K, dim=-1).indices
            if v == "lay":  # the judge's routing check on the layer's own experts
                rec.setdefault("route_msg", []).append(R.check_routing(out[2], fbf["biased"], ls) or "")
            drms, D, keep = stats(bb, fbf["biased"], ids, ls)
            r = rec[v]
            r["herr"].append(float((h - fbf["h"]).norm() / fbf["h"].norm()))
            r["oerr"].append(float((o - o_ref).norm() / o_ref.norm()) if o is not None else float("nan"))
            r["drms"].append(drms)
            r["keep"].append(keep)
            r["D"].append(D.cpu().numpy())
            res[v] = (r["herr"][-1], keep)
        # C1 vs its own emulation (kernel-internal numerics only)
        rec.setdefault("c1_vs_emu", []).append(float((attn_c1 - o_emu).norm() / o_emu.norm()))
    if max(k for _, k in res.values()) > 0.02 or si % 50 == 0:
        print(f"seed {seed} T{T} {attn_c[0]} [{time.time() - t0:.0f}s] " +
              " ".join(f"{v}:h{res[v][0]:.4f}/k{res[v][1]:.4f}" for v in VARS), flush=True)
    del data, fbf, fe4
if nseeds > 0:
    np.savez(out_path, **{f"{v}_{k}": (np.concatenate(rec[v][k]) if k == "D" else np.array(rec[v][k]))
                          for v in VARS for k in rec[v]}, sanity=np.array(rec["sanity"]), c1_vs_emu=np.array(rec["c1_vs_emu"]), route_msg=np.array(rec["route_msg"]), routes=np.array(routes))
    print(f"[done] {case_s} seeds {seed0}..{seed0 + nseeds - 1} routes {sorted(set(routes))} sanity max "
          f"{max(rec['sanity']):.2e}; C1 vs c1emu attn rel L2 mean {np.mean(rec['c1_vs_emu']):.2e} max "
          f"{max(rec['c1_vs_emu']):.2e} [{time.time() - t0:.0f}s]")
    fails = [(seed0 + i, m) for i, m in enumerate(rec["route_msg"]) if m]
    print(f"  layer check_routing failures: {len(fails)} of {nseeds}" + "".join(f"\n    seed {a}: {m}" for a, m in fails))
    for v in VARS:
        r = rec[v]
        D = np.concatenate(r["D"])
        D = D[D > -1]
        kp = np.array(r["keep"])
        print(f"  {v:6s} oerr {np.nanmean(r['oerr']):.4f} herr {np.mean(r['herr']):.4f} drms {np.mean(r['drms']):.5f} | "
              f"D_t p50 {np.percentile(D, 50):.4f} p99 {np.percentile(D, 99):.4f} p99.9 {np.percentile(D, 99.9):.4f} "
              f"max {D.max():.4f} n>0.02 {(D > 0.02).sum()} n>0.03 {(D > 0.03).sum()} of {D.size} | KEEP>0.015 "
              f"{(kp > 0.015).sum()} >0.02 {(kp > 0.02).sum()} >0.025 {(kp > 0.025).sum()} >0.03 {(kp > 0.03).sum()}"
              f" of {kp.size}")
