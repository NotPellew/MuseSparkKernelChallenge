#!/usr/bin/env python3
"""Item 2 (four-items merged plan 9c29ba0c): does OUR query -> FP8 E4M3 cast lose more accuracy than the spec's?

Local only, run under dev/gpurun:   dev/gpurun .venv/bin/python dev/research/four_items/item2_qcast_emulation.py pin
                                    dev/gpurun .venv/bin/python dev/research/four_items/item2_qcast_emulation.py run [--quick]

`pin`: executes the exact PTX conversions the board kernels use (cvt.rn.satfinite.e4m3x2.f32 / .f16x2) on this GPU through a
       Triton inline-asm kernel and compares them bit-for-bit with torch's float8_e4m3fn cast (RNE) and with the Triton ports.
`run`: emulates only the Q cast and the attention output that depends on it (QK^T, softmax, PV, rmsnorm * sigmoid(gate)),
       K/V = the FP8 cache dequantised in FP32 exactly as the reference does. NOT emulated: ours' P rounding (f16 / e4m3), ex2.approx,
       lazy max, split merge, bf16 output rounding, the qkv / o-proj GEMMs, the residual stream, MoE (see the .md).

Variants (all share qn = RoPE(rmsnorm(q)), the unit-RMS normalised query):
  0 gold          fp32 query, no rounding
  1 ref_bf16      the judge's reference query: bf16(qn * QK_SCALE_FACTOR)
  2 ref_e4m3      the spec's E4M3 reference: e4m3(qn) * QK_SCALE_FACTOR       (reference.py ref_kernel(query_dtype=e4m3))
  3 sgl_like      SGLang baseline: q out of FusedQKNorm in bf16, then .to(float8_e4m3fn)   (baseline.py:112; bf16 dtype CLAIMED)
  4 ours_f16      board kernels, q_len 1: f16(qn * scale_log2) [f16 MMA]                  (cand_vj_hard3.py:2650,2746)
  5 ours_q8_dir   board kernels, q_len 8 QDIRECT: cvt.rn.satfinite.e4m3.f32(qn)           (cand_vj_hard3.py:1271-1286,2650-2660)
  6 ours_q8_dbl   board kernels, q_len 8 staged: cvt.rn.f16(qn) then cvt.rn.satfinite.e4m3x2.f16x2   (:2746, :1307-1313, :2953-2956)
  7 fa3fb_triton  decode_layer FA3 fallback (att_ok false only): Triton _f32_to_e4m3, round-half-up subnormals (stack10:13664)
ours_* get a per-row relative perturbation of +-2^-22 on the RMS factor (rsqrt.approx / rsqrtf error).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "problems" / "attention_decode"))
import reference as AR  # noqa: E402  (attention_decode reference: generate_input, _rms, _rope, _fill_cache, checks)
from checks import query_precision_bound  # noqa: E402

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

QKF = AR.QK_SCALE_FACTOR
SM = AR.SM_SCALE
LOG2E = 1.4426950408889634
SL2 = float(torch.tensor(SM * QKF * LOG2E, dtype=torch.float32))  # (float)scale_log2, kscale = 1 in every scored shape
HQ, HKV, D, GROUP = 16, 2, 64, 8
WINDOW = AR.SLIDING_WINDOW
THETA = AR.ROPE_THETA
VARS = ["gold", "ref_bf16", "ref_e4m3", "sgl_like", "ours_f16", "ours_q8_dir", "ours_q8_dbl", "fa3fb_triton"]
NV = len(VARS)
FP8 = torch.float8_e4m3fn
ULP = 2.0 ** -22


# ----------------------------------------------------------------------------------------------- casts
def e4m3_rn(x):
    """RNE, saturating at +-448 (cvt.rn.satfinite). torch's cast is RNE; the clamp is the satfinite part."""
    return x.clamp(-448.0, 448.0).to(FP8).float()


def f16_rn(x):
    return x.to(torch.float16).float()


def bf16_rn(x):
    return x.to(torch.bfloat16).float()


_DEC = torch.arange(256, dtype=torch.uint8).view(FP8).float()


def tri_f32_to_e4m3(x):
    """Port of stack10 _f32_to_e4m3 (cand_stack10.py:13664): saturating, RNE normals, subnormals rounded half UP."""
    x = x.clamp(-448.0, 448.0)
    bits = x.contiguous().view(torch.int32)
    sign = (bits >> 24) & 0x80
    a = x.abs()
    sub = (a * 512.0 + 0.5).to(torch.int32)
    ab = a.contiguous().view(torch.int32)
    r = (ab + 0x7FFFF + ((ab >> 20) & 1)) & 0x7FF00000
    e = (r >> 23) - 120
    m = (r >> 20) & 7
    nrm = torch.minimum((e << 3) | m, torch.tensor(0x7E, dtype=torch.int32, device=x.device))
    code = torch.where(a < 0.015625, sub, nrm) | sign
    return _DEC.to(x.device)[code.long()]


def tri_prefill_to_e4m3(x):
    """Port of prefill hard2b _to_e4m3 (cand_vj_hard2b.py:279): RNE, saturating at 448 (code <= 126)."""
    a = x.abs()
    u = a.contiguous().view(torch.int32)
    normal = ((u + 0x7FFFF + ((u >> 20) & 1)) >> 20) - 960
    sub = torch.round(a * 512.0).to(torch.int32)  # torch.round = half-to-even like libdevice rint
    code = torch.where(a < 0.015625, sub, normal)
    code = torch.clamp(code, max=126)
    code = torch.where(x < 0, code | 128, code)
    return _DEC.to(x.device)[code.long()]


# ----------------------------------------------------------------------------------------------- pin (hardware)
def pin():
    import triton
    import triton.language as tl

    @triton.jit
    def k_f32(X, Y, N, BLOCK: tl.constexpr):  # cvt.rn.satfinite.e4m3x2.f32 d, hi, lo  (the kernels' e4m3x4f operand order)
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + off, mask=off < N, other=0.0)
        y = tl.inline_asm_elementwise(
            "{ .reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, $2, $1; cvt.u32.u16 $0, t; }",
            "=r,r,r", [x, x], dtype=tl.int32, is_pure=True, pack=1)
        tl.store(Y + off, y, mask=off < N)

    @triton.jit
    def k_f16(X, Y, N, BLOCK: tl.constexpr):  # cvt.rn.f16.f32 then cvt.rn.satfinite.e4m3x2.f16x2  (the staged path)
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + off, mask=off < N, other=0.0)
        y = tl.inline_asm_elementwise(
            "{ .reg .b16 h; .reg .b32 h2; .reg .b16 t; cvt.rn.f16.f32 h, $1; mov.b32 h2, {h, h};"
            " cvt.rn.satfinite.e4m3x2.f16x2 t, h2; cvt.u32.u16 $0, t; }",
            "=r,r", [x], dtype=tl.int32, is_pure=True, pack=1)
        tl.store(Y + off, y, mask=off < N)

    g = torch.Generator(device=dev).manual_seed(1234)
    n = 1 << 22
    mag = torch.exp(torch.empty(n, device=dev).uniform_(math.log(1e-4), math.log(1500.0), generator=g))
    xs = mag * torch.where(torch.rand(n, generator=g, device=dev) < 0.5, -1.0, 1.0)
    # exact midpoints between adjacent e4m3 values (ties) and the values one fp32 ulp either side
    vals = _DEC.to(dev)
    vals = torch.unique(vals[torch.isfinite(vals)])
    mids = (vals[1:] + vals[:-1]) / 2
    ties = torch.cat([mids, mids.nextafter(torch.full_like(mids, 1e9)), mids.nextafter(torch.full_like(mids, -1e9))])
    big = torch.tensor([447.0, 448.0, 449.0, 464.0, 480.0, 500.0, 1e4, 1e30, -449.0, -1e30, 0.0, -0.0], device=dev)
    x = torch.cat([xs, ties, big]).float().contiguous()
    N = x.numel()
    y = torch.empty(N, dtype=torch.int32, device=dev)
    out = {"n_values": N}
    grid = (triton.cdiv(N, 1024),)
    k_f32[grid](x, y, N, BLOCK=1024)
    hw32 = _DEC.to(dev)[(y & 0xFF).long()]
    ref = e4m3_rn(x)
    out["cvt_f32_vs_torch_rne_sat_mismatch"] = int((hw32 != ref).sum())
    k_f16[grid](x, y, N, BLOCK=1024)
    hw16 = _DEC.to(dev)[(y & 0xFF).long()]
    out["cvt_f16_staged_vs_torch_f16_then_rne_mismatch"] = int((hw16 != e4m3_rn(f16_rn(x))).sum())
    out["cvt_f16_staged_vs_direct_mismatch_frac"] = float((hw16 != hw32).float().mean())
    out["cvt_f32_saturates_at_448"] = bool((hw32[-12:][[2, 3, 4, 5, 6, 7]] == 448.0).all())
    out["torch_cast_1e4_unclamped"] = float(torch.tensor([1e4], device=dev).to(FP8).float()[0])  # NaN = torch does not saturate; the clamp in e4m3_rn is the satfinite part
    out["tri_f32_vs_rne_mismatch_total"] = int((tri_f32_to_e4m3(x) != ref).sum())
    sub = x.abs() < 0.015625
    out["tri_f32_vs_rne_mismatch_subnormal_range"] = int(((tri_f32_to_e4m3(x) != ref) & sub).sum())
    out["tri_f32_vs_rne_mismatch_normal_range"] = int(((tri_f32_to_e4m3(x) != ref) & ~sub).sum())
    out["tri_prefill_vs_rne_mismatch"] = int((tri_prefill_to_e4m3(x) != ref).sum())
    print(json.dumps(out, indent=1))
    (HERE / "item2_pin_result.json").write_text(json.dumps(out, indent=1))


# ----------------------------------------------------------------------------------------------- inputs
def raw_rows(shape, dist, gen, rms=2.0):
    """Rows (last dim 64) with the given distribution, rescaled to exactly `rms` per row (generator: 2 * randn)."""
    if dist == "normal":
        x = torch.randn(shape, generator=gen, device=dev)
    elif dist == "uniform":
        x = torch.rand(shape, generator=gen, device=dev) * 2 - 1
    elif dist == "laplace":
        e = -torch.log(torch.rand(shape, generator=gen, device=dev).clamp_min(1e-12))
        x = e * torch.where(torch.rand(shape, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    elif dist == "exponential":  # non-negative, skewed (mean != 0)
        x = -torch.log(torch.rand(shape, generator=gen, device=dev).clamp_min(1e-12))
    elif dist == "lognormal":  # signed, sigma = 1
        x = torch.exp(torch.randn(shape, generator=gen, device=dev)) * torch.where(
            torch.rand(shape, generator=gen, device=dev) < 0.5, -1.0, 1.0)
    else:
        raise ValueError(dist)
    return x * (rms / x.pow(2).mean(-1, keepdim=True).sqrt())


def make_q(shape, setting, gen):
    """setting = (base_dist, k, mult): k outliers per row at mult x the row RMS (2.0) on the base."""
    base, k, mult = setting
    x = raw_rows(shape, base, gen)
    if k:
        rows = x.reshape(-1, D)
        idx = torch.rand(rows.shape, generator=gen, device=dev).topk(k, dim=-1).indices
        sgn = torch.where(torch.rand(idx.shape, generator=gen, device=dev) < 0.5, -1.0, 1.0)
        rows.scatter_(-1, idx, sgn * mult * 2.0)
        x = rows.reshape(shape)
    return x.to(torch.bfloat16)


SETTINGS = [(d, 0, 0) for d in ("normal", "uniform", "laplace", "exponential", "lognormal")]
SETTINGS += [(b, k, m) for b in ("normal", "laplace") for k in (1, 4) for m in (100, 300, 1000)]


def sname(s):
    return s[0] if not s[1] else f"{s[0]}+{s[1]}x{s[2]}"


# ----------------------------------------------------------------------------------------------- variants
def q_variants(q_bf16, pos, rope, gen):
    """q_bf16 [N, 16, 64] (bf16), pos [N] -> list of NV effective queries [N, 16, 64] fp32 (QK_SCALE_FACTOR included),
    and max |qn|."""
    qn = AR._rms(q_bf16)
    if rope:
        qn = AR._rope(qn, pos, THETA)
    pert = 1.0 + (torch.rand(qn.shape[:-1] + (1,), generator=gen, device=dev) * 2 - 1) * ULP
    qk = qn * pert  # kernel-side norm factor error (rsqrtf / rsqrt.approx)
    v = [None] * NV
    v[0] = qn * QKF
    v[1] = bf16_rn(qn * QKF)
    v[2] = e4m3_rn(qn) * QKF
    v[3] = e4m3_rn(bf16_rn(qn)) * QKF
    v[4] = f16_rn(qk * SL2) * (math.log(2.0) / SM)  # q pre-scaled to log2 units in f16; scores then = q16 . k (log2 units)
    v[5] = e4m3_rn(qk) * QKF
    v[6] = e4m3_rn(f16_rn(qk)) * QKF
    v[7] = tri_f32_to_e4m3(qk) * QKF
    return v, float(qn.abs().max())


def attend(Qv, keys, vals, lo, hi, chunk_elems=1.5e8):
    """Qv [V, nq, 16, 64]; keys/vals [S, 2, 64]; lo/hi [nq] inclusive key-index range per query. -> [V, nq, 16, 64]"""
    V, nq = Qv.shape[:2]
    outs = []
    S_all = keys.shape[0]
    per_q = V * HQ * max(1, int((hi.max() - lo.min()).item()) + 1)
    nqc = max(1, int(chunk_elems // per_q))
    for c in range(0, nq, nqc):
        sl = slice(c, min(c + nqc, nq))
        l, h = lo[sl], hi[sl]
        a, b = int(l.min()), int(h.max()) + 1
        Kc = keys[a:b].permute(1, 2, 0).contiguous()  # [2, 64, S]
        Vc = vals[a:b].permute(1, 0, 2).contiguous()  # [2, S, 64]
        n = sl.stop - sl.start
        q = Qv[:, sl].reshape(V, n, HKV, GROUP, D).permute(2, 0, 1, 3, 4).reshape(HKV, V * n * GROUP, D)
        s = torch.bmm(q, Kc).view(HKV, V, n, GROUP, b - a) * SM
        pos = torch.arange(a, b, device=dev)
        vis = (pos[None, :] >= l[:, None]) & (pos[None, :] <= h[:, None])  # [n, S]
        s = s.masked_fill(~vis[None, None, :, None, :], float("-inf")).softmax(-1)
        o = torch.bmm(s.view(HKV, V * n * GROUP, b - a), Vc).view(HKV, V, n, GROUP, D)
        outs.append(o.permute(1, 2, 0, 3, 4).reshape(V, n, HQ, D))
    return torch.cat(outs, 1)


def finish(o, gate):
    """o [V, n, 16, 64], gate [n, 16, 64] -> rmsnorm(o) * sigmoid(gate)"""
    return AR._rms(o) * torch.sigmoid(gate.float())[None]


class Acc:
    """Sum-of-squares accumulators for relative L2 over requests."""
    def __init__(self):
        self.d_gold = torch.zeros(NV, dtype=torch.float64, device=dev)  # |v - gold|^2
        self.d_ref = torch.zeros(NV, dtype=torch.float64, device=dev)  # |v - ref_bf16|^2
        self.n_gold = torch.zeros((), dtype=torch.float64, device=dev)
        self.n_ref = torch.zeros((), dtype=torch.float64, device=dev)
        self.finite = torch.ones(NV, dtype=torch.bool, device=dev)
        self.qmax = 0.0

    def add(self, out):  # out [V, n, 16, 64]
        o = out.double()
        self.finite &= torch.isfinite(out).flatten(1).all(1)
        self.d_gold += (o - o[0:1]).pow(2).flatten(1).sum(1)
        self.d_ref += (o - o[1:2]).pow(2).flatten(1).sum(1)
        self.n_gold += o[0].pow(2).sum()
        self.n_ref += o[1].pow(2).sum()

    def result(self):
        eg = (self.d_gold / self.n_gold).sqrt().tolist()
        er = (self.d_ref / self.n_ref).sqrt().tolist()
        return eg, er, self.finite.tolist()


# ----------------------------------------------------------------------------------------------- shapes
DEC = [(1, 1, "sliding"), (1, 1, "full"), (16, 1, "sliding"), (16, 1, "full"), (32, 1, "sliding"), (32, 1, "full"),
       (1, 8, "sliding"), (1, 8, "full"), (16, 8, "sliding"), (16, 8, "full"), (32, 8, "sliding"), (32, 8, "full")]
PRE = [(1, 753, 80000, "sliding"), (1, 753, 80000, "full"), (4, 753, 80000, "sliding"), (4, 753, 80000, "full"),
       (1, 16384, 0, "full"), (1, 16384, 32768, "sliding"), (1, 16384, 32768, "full"), (1, 16384, 65536, "full")]


def shape_name(b, l, layer, ctx=80000):
    return f"B{b}xL{l}_{layer}" + ("" if ctx == 80000 else f"_ctx{ctx}")


def decode_like_cases(problem, seed, gens):
    """Yield (name, layer, L, per-setting runner) for the 12 scored decode/verify shapes of attention_decode / decode_layer."""
    for (B, L, layer) in DEC:
        spread = "agentic" if B > 1 else "fixed"
        if problem == "attention_decode":
            dist = "soft" if layer == "sliding" else "coherent"
        else:
            dist = "soft"
        data = AR.generate_input(B, 80000, "tp8", layer, seed, q_len=L, spread=spread, dist=dist, page=1)
        yield shape_name(B, L, layer), layer, L, data


def run_decode_like(problem, seed, settings, rows, quick):
    for name, layer, L, data in decode_like_cases(problem, seed, None):
        cfg = data["config"]
        B = cfg["batch"]
        q_in, k_in, v_in, gate = AR.split_qkv(data)
        rope = bool(cfg["rope_theta"])
        seq = data["seq_lens"].long()
        # new keys / values exactly as the reference builds them
        pos = seq[:, None] + torch.arange(L, device=dev)
        kn = AR._rms(k_in)
        if rope:
            kn = AR._rope(kn, pos, THETA)
        k_new = AR._quant(kn, data["k_scale"])
        v_new = AR._quant(v_in, data["v_scale"])
        k_flat = data["k_cache"].view(-1, HKV, D)
        v_flat = data["v_cache"].view(-1, HKV, D)
        # per-request keys (past + new), independent of the query setting
        kv = []
        for b in range(B):
            s0 = int(seq[b])
            first = max(0, s0 - WINDOW + 1) if layer == "sliding" else 0
            past = torch.arange(first, s0, device=dev)
            rws = data["page_table"][b].long()[past] if cfg["page_size"] == 1 else None
            kk = torch.cat([AR._dequant(k_flat[rws], data["k_scale"]), AR._dequant(k_new[b], data["k_scale"])])
            vv = torch.cat([AR._dequant(v_flat[rws], data["v_scale"]), AR._dequant(v_new[b], data["v_scale"])])
            # key index i <-> position first + i; query j at position s0 + j sees [max(first, p-W+1), p]
            p = s0 + torch.arange(L, device=dev)
            lo = (torch.clamp(p - WINDOW + 1, min=first) - first) if layer == "sliding" else torch.zeros_like(p)
            hi = p - first
            kv.append((kk, vv, lo, hi))
        g4 = gate.reshape(B, L, HQ, D)
        for si, st in enumerate(settings):
            gen = torch.Generator(device=dev).manual_seed(seed * 100003 + si * 7919 + B * 31 + L)
            q = make_q((B, L, HQ, D), st, gen)
            acc = Acc()
            for b in range(B):
                vars_, qmax = q_variants(q[b], pos[b], rope, gen)
                acc.qmax = max(acc.qmax, qmax)
                kk, vv, lo, hi = kv[b]
                o = attend(torch.stack(vars_), kk, vv, lo, hi)
                acc.add(finish(o, g4[b]))
            rows.append(summarise(problem, name, L, seed, st, acc))
        del data, kv
        torch.cuda.empty_cache()
        print(f"  [{problem}] {name} seed {seed} done", flush=True)


def run_prefill(seed, settings, rows, nq):
    for (B, L, ctx, layer) in PRE:
        name = shape_name(B, L, layer, ctx)
        rope = layer == "sliding"
        gen0 = torch.Generator(device=dev).manual_seed(seed * 17 + L + ctx)
        spread = "fixed"
        kv, gates, poss = [], [], []
        for b in range(B):
            S = ctx + L
            kc, vc = AR._fill_cache(gen0, (S, 1, HKV, D), dev, 1.0, seed, "soft", layer)
            kk = AR._dequant(kc.view(S, HKV, D), 1.0)
            vv = AR._dequant(vc.view(S, HKV, D), 1.0)
            j = torch.linspace(0, L - 1, nq, device=dev).round().long().unique()
            p = ctx + j
            lo = torch.clamp(p - WINDOW + 1, min=0) if layer == "sliding" else torch.zeros_like(p)
            kv.append((kk, vv, lo, p))
            poss.append(p)
            gates.append(torch.randn((len(j), HQ, D), generator=gen0, device=dev).to(torch.bfloat16))
        for si, st in enumerate(settings):
            gen = torch.Generator(device=dev).manual_seed(seed * 100003 + si * 7919 + B * 31 + L + ctx)
            acc = Acc()
            for b in range(B):
                kk, vv, lo, p = kv[b]
                q = make_q((len(p), HQ, D), st, gen)
                vars_, qmax = q_variants(q, p, rope, gen)
                acc.qmax = max(acc.qmax, qmax)
                o = attend(torch.stack(vars_), kk, vv, lo, p)
                acc.add(finish(o, gates[b]))
            rows.append(summarise("prefill_layer", name, L, seed, st, acc))
        del kv
        torch.cuda.empty_cache()
        print(f"  [prefill_layer] {name} seed {seed} done", flush=True)


def summarise(problem, name, L, seed, st, acc):
    eg, er, fin = acc.result()
    d = {"problem": problem, "shape": name, "q_len": L, "seed": seed, "setting": sname(st), "qmax": acc.qmax}
    for i, v in enumerate(VARS):
        d[f"g_{v}"] = eg[i]  # error vs the FP32 gold
        d[f"j_{v}"] = er[i]  # error vs the judge's bf16-query reference
        d[f"fin_{v}"] = fin[i]
    return d


# ----------------------------------------------------------------------------------------------- gate
def ours_variants(problem, L):
    """Which of our variants the board file can actually take (pinned from the code, see the .md)."""
    if problem == "prefill_layer":
        return ["ours_q8_dir"]
    return ["ours_f16"] if L == 1 else ["ours_q8_dir", "ours_q8_dbl"]


def gate_rows(rows):
    """Adds tol, verdict, ratios. Verdict per (problem, shape, seed, setting), worst ours variant."""
    normal = {(r["problem"], r["shape"], r["seed"]): r for r in rows if r["setting"] == "normal"}
    for r in rows:
        slack = AR.FP8_QUERY_SLACK if r["problem"] == "attention_decode" else 0.0
        tol = query_precision_bound(r["j_ref_e4m3"], AR.FP8_QUERY_FACTOR, AR.FP8_QUERY_FLOOR, AR.REL_L2_TOL, slack)
        r["tol"] = tol
        n0 = normal[(r["problem"], r["shape"], r["seed"])]
        worst = None
        for v in ours_variants(r["problem"], r["q_len"]):
            over = r[f"j_{v}"] > tol
            nonfin = not r[f"fin_{v}"]
            ratio = r[f"g_{v}"] / r["g_ref_e4m3"]
            base_term = r[f"j_{v}"] > max(tol, 2 * r["j_sgl_like"])  # emulated baseline (SGLang not runnable locally)
            fail = nonfin or (over and ratio > 2.0) or base_term
            watch = r[f"g_{v}"] > 4 * n0[f"g_{v}"]
            cell = {"v": v, "ratio": ratio, "over": over, "fail": fail, "watch": watch,
                    "limit": over and not fail, "nonfin": nonfin, "base_term": base_term}
            if worst is None or (cell["fail"], cell["ratio"]) > (worst["fail"], worst["ratio"]):
                worst = cell
        r["worst_variant"] = worst["v"]
        r["ratio_ours_over_ref"] = worst["ratio"]
        r["over_tol"] = worst["over"]
        r["verdict"] = "FAIL" if worst["fail"] else ("SPEC-LIMIT" if worst["limit"] else ("WATCH" if worst["watch"] else "ok"))
        r["watch_own_normal"] = r[f"g_{worst['v']}"] / n0[f"g_{worst['v']}"]
        r["watch_ref_normal"] = r["g_ref_e4m3"] / n0["g_ref_e4m3"]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pin", "run"])
    ap.add_argument("--quick", action="store_true", help="1 seed, 4 settings, 2 shapes per problem (smoke test)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--nq", type=int, default=48, help="prefill query rows sampled per request")
    ap.add_argument("--problems", default="attention_decode,decode_layer,prefill_layer")
    ap.add_argument("--out", default=str(HERE / "item2_qcast_results.csv"))
    a = ap.parse_args()
    if a.cmd == "pin":
        return pin()
    seeds = [int(s) for s in a.seeds.split(",")]
    settings = SETTINGS
    if a.quick:
        seeds = seeds[:1]
        settings = [SETTINGS[0], SETTINGS[2], SETTINGS[5], SETTINGS[-1]]
        global DEC, PRE
        DEC = [DEC[0], DEC[1], DEC[6], DEC[7]]
        PRE = [PRE[0], PRE[1]]
    rows = []
    t0 = time.time()
    for seed in seeds:
        for prob in a.problems.split(","):
            if prob == "prefill_layer":
                run_prefill(seed, settings, rows, a.nq)
            else:
                run_decode_like(prob, seed, settings, rows, a.quick)
        print(f"seed {seed} done, {time.time() - t0:.0f}s", flush=True)
    gate_rows(rows)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
