# okc: problem=muse_attention_decode
"""Fused gated attention decode: one Triton kernel per call (K1).

Per CTA (split s, request b, group g of HPC kv heads):
  q rows of the group (L tokens x 8*HPC heads): RMSNorm, RoPE (sliding), FP8 E4M3 (as FA3 does);
  the split's slice of cached keys: page-table gather of 64*HPC-byte K/V rows, FP8 QK MMA, exp2 online
  softmax, FP16 PV MMA (HPC=2 packs both kv heads into one MMA with a block-diagonal q);
  the last active split also normalizes/ropes/quantizes the block's new keys and values, stores them at
  cache_loc and attends them from registers (the exact FP8 values it stored);
  partial (o, lse) to a workspace, then the last-arriving CTA (self-resetting atomic counter) merges the
  splits and applies RMSNorm x sigmoid(gate), writing bf16.
A hybrid path (fused pre-kernel + FA3 + fused norm-gate post-kernel) is kept for shapes where FA3 wins, and
an hdim-128 hybrid (h128): FA3 over the cache viewed as ONE 128-dim kv head (each row's two 64-dim kv heads
side by side) with a block-diagonal FP8 q, so FA3 gathers each token's 128-byte K and V rows once for all 16
query heads instead of 64 bytes per kv head. Same math: the zero halves of q contribute exact zeros.

TUNE (check runs only): at import, time candidate configs per scored shape on synthetic inputs as the
judge does (CUDA-graph replay, cold L2), print a table and use the winners.
"""
from __future__ import annotations

import math
import time

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as _fa3

    _HAS_FA3 = True
except Exception:  # noqa: BLE001
    _fa3 = None
    _HAS_FA3 = False

TUNE = True
TUNE_BUDGET_S = 200.0
TUNE_REPS = 15
NUM_SMS = 132
N_COUNTERS = 1 << 20
FP8 = torch.float8_e4m3fn
LOG2E = 1.4426950408889634
RMS_EPS = 1e-5


# ----------------------------------------------------------------------------------------------- K1


@triton.jit
def _cos_sin(ang, MODE: tl.constexpr):
    """cos/sin of an fp32 angle. MODE 2 reduces it mod 2*pi in fp64 first: libdevice's fp32 sin/cos take a
    slow Payne-Hanek path with a global-memory table for large arguments (positions reach ~86K here). 2*pi is
    split into two fp32-exact parts so the fp64 reduction is accurate to ~1e-10 rad. MODE 1: plain fp32."""
    if MODE == 2:
        a = ang.to(tl.float64)
        k = libdevice.rint(a * 0.15915494309189535)
        r = a - k * 6.2831854820251465
        r = r - k * -1.7484556000744487e-07
        rf = r.to(tl.float32)
        return libdevice.cos(rf), libdevice.sin(rf)
    else:
        return libdevice.cos(ang), libdevice.sin(ang)


@triton.jit
def _new_tile(q8, m_i, l_i, acc, qkv_ptr, kc_ptr, vc_ptr, loc_ptr, invf_ptr, b, g, seq, stride_tok,
              ksc, vsc, sm_log2k, eps,
              HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, ROPE: tl.constexpr, HPC: tl.constexpr,
              HG: tl.constexpr, M: tl.constexpr, DH: tl.constexpr, NEW_PAD: tl.constexpr):
    """The block's own keys/values: norm (+RoPE) k, quantize k and v, store them, attend them."""
    jn = tl.arange(0, NEW_PAD)[:, None, None]
    kh = tl.arange(0, HPC)[None, :, None]
    dd = tl.arange(0, 64)[None, None, :]
    nmask = (jn < L) & (kh < HPC) & (dd < 64)
    tok = b * L + jn
    kbase = tok * stride_tok + HQ * 64 + (g * HPC + kh) * 64
    xk = tl.load(qkv_ptr + kbase + dd, mask=nmask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(xk * xk, axis=2) / 64 + eps)
    xk = xk * rstd[:, :, None]
    if ROPE:
        xp = tl.load(qkv_ptr + kbase + (dd ^ 1), mask=nmask, other=0.0).to(tl.float32) * rstd[:, :, None]
        ang = (seq + jn).to(tl.float32) * tl.load(invf_ptr + dd // 2)
        cs, sn = _cos_sin(ang, ROPE)
        xk = tl.where((dd % 2) == 0, xk * cs - xp * sn, xp * sn + xk * cs)
    k8 = (xk / ksc).to(tl.float8e4nv)
    xv = tl.load(qkv_ptr + kbase + HKV * 64 + dd, mask=nmask, other=0.0).to(tl.float32)
    v8 = (xv / vsc).to(tl.float8e4nv)
    loc = tl.load(loc_ptr + tok, mask=jn < L, other=0)
    coff = loc * (HKV * 64) + (g * HPC + kh) * 64 + dd
    tl.store(kc_ptr + coff, k8, mask=nmask)
    tl.store(vc_ptr + coff, v8, mask=nmask)
    k2 = tl.reshape(k8, (NEW_PAD, DH))
    v2 = tl.reshape(v8, (NEW_PAD, DH))
    s = tl.dot(q8, tl.trans(k2)) * sm_log2k
    jrow = tl.arange(0, M) // HG
    jcol = tl.arange(0, NEW_PAD)
    vis = (jcol[None, :] <= jrow[:, None]) & (jcol[None, :] < L)
    s = tl.where(vis, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_use)
    p = tl.exp2(s - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = tl.dot(p.to(tl.float16), v2.to(tl.float16), acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit
def _epilogue(o, b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps,
              HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, HG: tl.constexpr, M: tl.constexpr):
    rr = tl.arange(0, M)
    d = tl.arange(0, 64)
    j = rr // HG
    qh = g * HG + rr % HG
    tok = b * L + j
    rmask = (j < L)[:, None] & (d < 64)[None, :]
    o = o * vsc
    rstd = tl.rsqrt(tl.sum(o * o, 1) / 64 + eps)
    gate = tl.load(qkv_ptr + tok[:, None] * stride_tok + (HQ + 2 * HKV) * 64 + qh[:, None] * 64 + d[None, :],
                   mask=rmask, other=0.0).to(tl.float32)
    y = o * rstd[:, None] / (1.0 + tl.exp(-gate))
    tl.store(out_ptr + tok[:, None] * (HQ * 64) + qh[:, None] * 64 + d[None, :], y.to(tl.bfloat16), mask=rmask)


@triton.jit
def _load_tile(pt_row, kc_ptr, vc_ptr, start, s_hi, offs_n, kvcol, PAGE: tl.constexpr, HKV: tl.constexpr):
    kpos = start + offs_n
    valid = kpos < s_hi
    if PAGE == 1:
        row = tl.load(pt_row + kpos, mask=valid, other=0).to(tl.int64)
    else:
        row = tl.load(pt_row + kpos // PAGE, mask=valid, other=0).to(tl.int64) * PAGE + kpos % PAGE
    koff = row[:, None] * (HKV * 64) + kvcol[None, :]
    kt = tl.load(kc_ptr + koff, mask=valid[:, None], other=0.0)
    vt = tl.load(vc_ptr + koff, mask=valid[:, None], other=0.0)
    return kt, vt, kpos, valid


@triton.jit
def _tile(q8, m_i, l_i, acc, kt, vt, kpos, valid, wstart, sm_log2k, WMASK: tl.constexpr, PV_FP8: tl.constexpr):
    s = tl.dot(q8, tl.trans(kt)) * sm_log2k
    if WMASK:
        s = tl.where(valid[None, :] & (kpos[None, :] >= wstart[:, None]), s, float("-inf"))
    else:
        s = tl.where(valid[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2(m_i - m_use)
    p = tl.exp2(s - m_use[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    if PV_FP8:
        acc = tl.dot(p.to(tl.float8e4nv), vt, acc * alpha[:, None])
    else:
        acc = tl.dot(p.to(tl.float16), vt.to(tl.float16), acc * alpha[:, None])
    return m_new, l_i, acc


@triton.jit(do_not_specialize=["nsplit", "chunk_fixed", "MAXG"])
def _k1(qkv_ptr, kc_ptr, vc_ptr, pt_ptr, seq_ptr, loc_ptr, ksc_ptr, vsc_ptr, invf_ptr,
        out_ptr, wso_ptr, wsl_ptr, ws2o_ptr, ws2l_ptr, cnt_ptr,
        stride_tok, stride_pt, nsplit, chunk_fixed, MAXG, sm_log2, eps,
        HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr, PAGE: tl.constexpr, WINDOW: tl.constexpr,
        ROPE: tl.constexpr, HPC: tl.constexpr, BLOCK_N: tl.constexpr, L_PAD: tl.constexpr,
        NEW_PAD: tl.constexpr, CHUNK_MODE: tl.constexpr, STAGES: tl.constexpr,
        PV_FP8: tl.constexpr, NEW_FIRST: tl.constexpr, COMB_CH: tl.constexpr, PEEL: tl.constexpr,
        GATE_PF: tl.constexpr, GS: tl.constexpr):
    G: tl.constexpr = HQ // HKV
    HG: tl.constexpr = HPC * G
    DH: tl.constexpr = HPC * 64
    M: tl.constexpr = L_PAD * HG
    NG: tl.constexpr = HKV // HPC
    WMASK: tl.constexpr = WINDOW > 0 and L > 1
    s_id = tl.program_id(0)
    bg = tl.program_id(1)
    b = bg // NG
    g = bg % NG

    # ---- issue everything that does not depend on seq first: q rows, scales, gate L2 prefetch
    j3 = tl.arange(0, L_PAD)[:, None, None]
    lh3 = tl.arange(0, HG)[None, :, None]
    c3 = tl.arange(0, DH)[None, None, :]
    dd3 = c3 % 64
    qmask = (j3 < L) & ((c3 // 64) == (lh3 // G))
    qbase = (b * L + j3) * stride_tok + (g * HG + lh3) * 64
    xq = tl.load(qkv_ptr + qbase + dd3, mask=qmask, other=0.0).to(tl.float32)
    if ROPE:
        xp = tl.load(qkv_ptr + qbase + (dd3 ^ 1), mask=qmask, other=0.0).to(tl.float32)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    seq = tl.load(seq_ptr + b)
    if GATE_PF:
        if s_id == 0:
            rr0 = tl.arange(0, M)
            jg = tl.minimum(rr0 // HG, L - 1)
            gp = qkv_ptr + (b * L + jg) * stride_tok + (HQ + 2 * HKV) * 64 + (g * HG + rr0 % HG) * 64
            tl.inline_asm_elementwise("prefetch.global.L2 [$1];", "=r,l", [gp], dtype=tl.int32, is_pure=False,
                                      pack=1)

    if WINDOW > 0:
        lo = tl.maximum(seq - (WINDOW - 1), 0)
    else:
        lo = seq * 0
    n = seq - lo
    if CHUNK_MODE:
        chunk = chunk_fixed
        nsp = tl.maximum(tl.cdiv(n, chunk), 1)
    else:
        nsp = nsplit
        chunk = tl.cdiv(tl.cdiv(n, nsplit), BLOCK_N) * BLOCK_N
    if s_id >= nsp:
        return
    s_lo = lo + s_id * chunk
    s_hi = tl.minimum(s_lo + chunk, seq)
    sm_log2k = sm_log2 * ksc

    offs_n = tl.arange(0, BLOCK_N)
    kvcol = g * DH + tl.arange(0, DH)
    pt_row = pt_ptr + b.to(tl.int64) * stride_pt
    if PEEL:
        # first tile's page-table and K/V loads go out before the query math
        kt0, vt0, kpos0, valid0 = _load_tile(pt_row, kc_ptr, vc_ptr, s_lo, s_hi, offs_n, kvcol, PAGE, HKV)

    # ---- queries: [L_PAD, HG, DH] block-diagonal over the CTA's kv heads -> [M, DH] FP8
    rstd = tl.rsqrt(tl.sum(xq * xq, axis=2) / 64 + eps)
    xq = xq * rstd[:, :, None]
    if ROPE:
        xp = xp * rstd[:, :, None]
        ang = (seq + j3).to(tl.float32) * tl.load(invf_ptr + dd3 // 2)
        cs, sn = _cos_sin(ang, ROPE)
        xq = tl.where((dd3 % 2) == 0, xq * cs - xp * sn, xp * sn + xq * cs)
    q8 = tl.reshape(xq, (M, DH)).to(tl.float8e4nv)

    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, DH], tl.float32)
    if WMASK:
        wstart = seq + tl.arange(0, M) // HG - (WINDOW - 1)
    else:
        wstart = tl.zeros([M], tl.int32)
    is_new = s_id == nsp - 1
    if NEW_FIRST:
        if is_new:
            m_i, l_i, acc = _new_tile(q8, m_i, l_i, acc, qkv_ptr, kc_ptr, vc_ptr, loc_ptr, invf_ptr, b, g, seq,
                                      stride_tok, ksc, vsc, sm_log2k, eps, HQ, HKV, L, ROPE, HPC, HG, M, DH,
                                      NEW_PAD)
    loop_lo = s_lo
    if PEEL:
        m_i, l_i, acc = _tile(q8, m_i, l_i, acc, kt0, vt0, kpos0, valid0, wstart, sm_log2k, WMASK, PV_FP8)
        loop_lo = s_lo + BLOCK_N
    for start in tl.range(loop_lo, s_hi, BLOCK_N, num_stages=STAGES):
        kt, vt, kpos, valid = _load_tile(pt_row, kc_ptr, vc_ptr, start, s_hi, offs_n, kvcol, PAGE, HKV)
        m_i, l_i, acc = _tile(q8, m_i, l_i, acc, kt, vt, kpos, valid, wstart, sm_log2k, WMASK, PV_FP8)

    if not NEW_FIRST:
        if is_new:
            m_i, l_i, acc = _new_tile(q8, m_i, l_i, acc, qkv_ptr, kc_ptr, vc_ptr, loc_ptr, invf_ptr, b, g, seq,
                                      stride_tok, ksc, vsc, sm_log2k, eps, HQ, HKV, L, ROPE, HPC, HG, M, DH,
                                      NEW_PAD)

    # ---- the diagonal blocks of acc: [M, 64]
    if HPC == 1:
        o = acc
    else:
        acc3 = tl.reshape(acc, (M, HPC, 64))
        khr = (tl.arange(0, M) % HG) // G
        sel = tl.arange(0, HPC)[None, :, None] == khr[:, None, None]
        o = tl.sum(tl.where(sel, acc3, 0.0), axis=1)

    if nsp == 1:
        _epilogue(o / l_i[:, None], b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps, HQ, HKV, L, HG, M)
    else:
        rr = tl.arange(0, M)
        d64 = tl.arange(0, 64)
        good = l_i > 0
        lse = tl.where(good, m_i + tl.log2(tl.where(good, l_i, 1.0)), float("-inf"))
        o_n = o / tl.where(good, l_i, 1.0)[:, None]
        slot = bg * nsplit + s_id
        tl.store(wso_ptr + (slot * M + rr[:, None]) * 64 + d64[None, :], o_n)
        tl.store(wsl_ptr + slot * M + rr, lse)
        tl.debug_barrier()
        # two-level tree: the last of each group of GS splits merges the group; the last group-merger
        # merges the groups and finishes. Counters reset themselves.
        grp = s_id // GS
        ngrp = tl.cdiv(nsp, GS)
        gsize = tl.minimum(GS, nsp - grp * GS)
        cbase = cnt_ptr + bg * (MAXG + 1)
        c1 = tl.atomic_add(cbase + 1 + grp, 1, sem="acq_rel", scope="gpu")
        if c1 == gsize - 1:
            og, lg = _merge(wso_ptr, wsl_ptr, bg * nsplit + grp * GS, gsize, M, COMB_CH)
            tl.atomic_xchg(cbase + 1 + grp, 0, sem="relaxed", scope="gpu")
            if ngrp == 1:
                _epilogue(og, b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps, HQ, HKV, L, HG, M)
            else:
                slot2 = bg * MAXG + grp
                tl.store(ws2o_ptr + (slot2 * M + rr[:, None]) * 64 + d64[None, :], og)
                tl.store(ws2l_ptr + slot2 * M + rr, lg)
                tl.debug_barrier()
                c2 = tl.atomic_add(cbase, 1, sem="acq_rel", scope="gpu")
                if c2 == ngrp - 1:
                    of, _ = _merge(ws2o_ptr, ws2l_ptr, bg * MAXG, ngrp, M, COMB_CH)
                    _epilogue(of, b, g, qkv_ptr, out_ptr, stride_tok, vsc, eps, HQ, HKV, L, HG, M)
                    tl.atomic_xchg(cbase, 0, sem="relaxed", scope="gpu")


@triton.jit
def _merge(wo_ptr, wl_ptr, slot0, count, M: tl.constexpr, CH: tl.constexpr):
    """Online merge of `count` partials (normalized o [M, 64], lse [M]) at slots slot0.., in fixed order."""
    rr = tl.arange(0, M)
    d64 = tl.arange(0, 64)
    mx = tl.full([M], float("-inf"), tl.float32)
    den = tl.zeros([M], tl.float32)
    tot = tl.zeros([M, 64], tl.float32)
    for c0 in range(0, count, CH):
        cs_ = c0 + tl.arange(0, CH)
        cm = cs_ < count
        wl = tl.load(wl_ptr + (slot0 + cs_[:, None]) * M + rr[None, :], mask=cm[:, None], other=float("-inf"),
                     cache_modifier=".cg")
        ot = tl.load(wo_ptr + ((slot0 + cs_[:, None, None]) * M + rr[None, :, None]) * 64 + d64[None, None, :],
                     mask=cm[:, None, None], other=0.0, cache_modifier=".cg")
        mn = tl.maximum(mx, tl.max(wl, 0))
        mu = tl.where(mn == float("-inf"), 0.0, mn)
        a = tl.exp2(mx - mu)
        w = tl.exp2(wl - mu[None, :])
        den = den * a + tl.sum(w, 0)
        tot = tot * a[:, None] + tl.sum(ot * w[:, :, None], 0)
        mx = mn
    good = den > 0
    o = tot / tl.where(good, den, 1.0)[:, None]
    lse = tl.where(good, mx + tl.log2(tl.where(good, den, 1.0)), float("-inf"))
    return o, lse


# ------------------------------------------------------------------------------------- state / glue

_STATE: dict = {}


# RoPE angle path: 2 = fp64 range reduction then fp32 sin/cos (default), 1 = plain fp32 libdevice sin/cos.
RR = {"mode": 2}


def _rope_mode(cfg):
    return RR["mode"] if cfg["rope_theta"] else 0


def _dev_state(device):
    st = _STATE.get(device)
    if st is None:
        st = _STATE[device] = {"cnt": torch.zeros(N_COUNTERS, dtype=torch.int32, device=device), "invf": {}}
    return st


def _inv_freq(st, theta, device):
    t = st["invf"].get(theta)
    if t is None:
        if theta:
            t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
        else:
            t = torch.zeros(32, dtype=torch.float32, device=device)
        st["invf"][theta] = t
    return t


def _next_p2(x):
    return 1 << max(0, int(x - 1).bit_length())


MAX_SPLITS = 256  # per (request, kv group); longer spans get longer chunks


# K1 config: (HPC, BLOCK_N, chunk|nsplit, CHUNK_MODE, num_warps, STAGES, PV_FP8, NEW_FIRST, PEEL)
def _run_k1(data, kc):
    cfg = data["config"]
    hpc, bn, ns, chunk_mode, nw, stages, pv8, new_first, peel, gs = kc
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    if hkv % hpc:
        hpc = 1
    window = cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    st = _dev_state(dev)
    invf = _inv_freq(st, cfg["rope_theta"], dev)
    pt = data["page_table"]
    max_tok = pt.shape[1] * page
    span = min(max_tok, window) if window else max_tok
    if chunk_mode:
        chunk = max(ns, -(-span // MAX_SPLITS))
        chunk = -(-chunk // bn) * bn
        grid0 = max(1, -(-span // chunk))
    else:
        chunk = 0
        grid0 = max(1, min(ns, MAX_SPLITS))
    hg = hpc * (hq // hkv)
    l_pad = max(_next_p2(length), max(1, 16 // hg))
    m = l_pad * hg
    ng = hkv // hpc
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=dev)
    nslots = batch * ng * grid0
    wso = torch.empty((nslots * m * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslots * m,), dtype=torch.float32, device=dev)
    comb = max(1, (8192 if nw == 4 else 16384) // (m * 64))
    if gs <= 0:
        gs = min(16, max(4, 2 * comb))
    gs = _next_p2(gs)
    maxg = -(-grid0 // gs)
    if maxg > 1:
        ws2o = torch.empty((batch * ng * maxg * m * 64,), dtype=torch.float32, device=dev)
        ws2l = torch.empty((batch * ng * maxg * m,), dtype=torch.float32, device=dev)
    else:
        ws2o, ws2l = wso, wsl
    assert batch * ng * (maxg + 1) <= N_COUNTERS
    _k1[(grid0, batch * ng)](
        qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
        data["v_scale"], invf, out, wso, wsl, ws2o, ws2l, st["cnt"],
        qkv.stride(1), pt.stride(0), grid0, chunk, maxg,
        cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS,
        HQ=hq, HKV=hkv, L=length, PAGE=page, WINDOW=window, ROPE=_rope_mode(cfg), HPC=hpc,
        BLOCK_N=bn, L_PAD=l_pad, NEW_PAD=max(16, _next_p2(length)),
        CHUNK_MODE=bool(chunk_mode), STAGES=stages, PV_FP8=bool(pv8), NEW_FIRST=bool(new_first),
        COMB_CH=comb, PEEL=bool(peel), GATE_PF=True, GS=gs, num_warps=nw,
    )
    return out


# ------------------------------------------------------------------------------------- C1 (CUDA, tp8)

_C1_CU = r'''// C1: fused gated attention decode/verify for Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache.
// One CTA = (split, request); both kv heads per CTA, so every cached token is one 128-byte K row and one
// 128-byte V row, read once (cp.async, swizzled smem).
//   QK : mma.sync m16n8k32 e4m3 (q rounded to E4M3 as FA3 does), K fragments via ldmatrix.
//   PV : mma.sync m16n8k16 f16 (P in f16, V e4m3 -> f16 exactly); V fragments from 4 lds + prmt + cvt per
//        16 tokens x 32 dims, using a column permutation that makes each thread's V bytes contiguous.
//   decode (L=1): each warp streams its own token sub-range with its own online softmax (no CTA barrier in
//        the loop); 16 rows = 16 q heads with a block-diagonal q (rows 0-7 kv head 0, rows 8-15 kv head 1).
//   verify (L<=8): 8 warps share the token tiles; warp w owns 2 tokens x 8 heads of kv head w/4.
//   split 0 also normalizes/ropes/quantizes the block's new keys/values, stores them at cache_loc and
//   attends them from smem (the exact FP8 bytes it stored).
//   splits merge through a workspace: last-arriving CTA per group of GS splits merges the group, the last
//   group merger merges the groups (self-resetting counters), then RMSNorm x sigmoid(gate) -> bf16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

namespace c1 {

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, stride_tok]
  uint8_t* kc;               // [rows, 128] fp8
  uint8_t* vc;
  const int* pt;             // [B, stride_pt]
  const int* seq;            // [B]
  const long long* loc;      // [B*L]
  const float* ksc;
  const float* vsc;
  const float* invf;         // [32]
  __nv_bfloat16* out;        // [B*L, 1024]
  float* wso;                // [B, nsplit, R, 64]
  float* wsl;                // [B, nsplit, R]
  float* ws2o;               // [B, maxg, R, 64]
  float* ws2l;               // [B, maxg, R]
  int* cnt;                  // [B, maxg + 1]
  int stride_tok, stride_pt, page, window, rope, nsplit, chunk, maxg, gs, L;
  float sm_log2, eps;
};

constexpr int TILE_B = 32 * 128;  // one 32-token K (or V) tile

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t cvt_e4m3x2(uint32_t v16) {
  uint32_t r;
  uint16_t h = (uint16_t)v16;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h));
  return r;
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// swizzled byte offset of (token row r, 16-byte chunk c) inside a 32 x 128 tile
DEVI uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
// P8 layout: conflict-free for ldmatrix over the permuted QK token rows and for the 4-row V transposes
DEVI uint32_t swz8(int r, int c) { return (uint32_t)(r * 128 + ((c ^ ((((r >> 2) & 3) << 1) | (r & 1))) << 4)); }
template <bool P8>
DEVI uint32_t swzt(int r, int c) { return P8 ? swz8(r, c) : swz(r, c); }
// P8: QK n-tile nt, column n holds token tokq(nt, n), so each thread's S values are tokens 4t..4t+3 (nt 0,1) and
// 16+4t..16+4t+3 (nt 2,3): exactly the A fragment of the e4m3 m16n8k32 PV mma.
DEVI int tokq(int nt, int n) { return (nt >> 1) * 16 + 4 * (n >> 1) + (nt & 1) * 2 + (n & 1); }
// token held by (thread t, n-tile nt, element e) of the QK accumulator
template <bool P8>
DEVI int tok_of(int nt, int t, int e) { return P8 ? (nt >> 1) * 16 + 4 * t + (nt & 1) * 2 + e : nt * 8 + 2 * t + e; }
// 4x4 byte transpose: out[r] = (w0.byte r, w1.byte r, w2.byte r, w3.byte r)
DEVI void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t (&o)[4]) {
  const uint32_t a = prmt(w0, w1, 0x5140), b = prmt(w0, w1, 0x7362);
  const uint32_t c = prmt(w2, w3, 0x5140), d = prmt(w2, w3, 0x7362);
  o[0] = prmt(a, c, 0x5410);
  o[1] = prmt(a, c, 0x7632);
  o[2] = prmt(b, d, 0x5410);
  o[3] = prmt(b, d, 0x7632);
}
DEVI void mma_fp8s(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                   uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEVI int row_of(const int* ptr, int tok, int hi, int page) {
  if (tok >= hi) return 0;
  if (page == 1) return __ldg(ptr + tok);
  return __ldg(ptr + tok / page) * page + tok % page;
}

// 8 consecutive bf16 -> float
DEVI void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}

// RMSNorm over a 64-dim head held by 8 consecutive lanes (8 values each), then interleaved RoPE.
// sin/cos of an fp32 angle (pos * inv_freq, rounded to fp32 as the reference computes it). The angle is
// reduced mod 2*pi in fp64 first: sincosf's fast path only covers small arguments, and its Payne-Hanek path for
// |a| > ~1e5 / ~5e4 reads a table from global memory (a cold-L2 DRAM trip on the critical path).
DEVI void sincos_rr(float a, float* sn, float* cs) {
  const double ad = (double)a;
  const double k = rint(ad * 0.15915494309189535);
  double r = fma(-k, 6.283185307179586, ad);
  r = fma(-k, 2.4492935982947064e-16, r);
  sincosf((float)r, sn, cs);
}
DEVI void load_invf(const Params& p, int c8, float (&ifr)[4]) {
#pragma unroll
  for (int k = 0; k < 4; k++) ifr[k] = p.rope ? __ldg(p.invf + 4 * c8 + k) : 0.f;
}
DEVI void norm_rope8(float (&x)[8], const float (&ifr)[4], float pos, const Params& p, bool rope) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
  if (rope) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float ang = pos * ifr[k];
      float sn, cs;
      if (p.rope == 2)
        sincos_rr(ang, &sn, &cs);
      else
        sincosf(ang, &sn, &cs);
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * cs - x1 * sn;
      x[2 * k + 1] = x0 * sn + x1 * cs;
    }
  }
}

// One new-token row (token j, which = 0/1 k heads, 2/3 v heads) handled by 8 lanes (c8 = lane & 7):
// k: norm (+RoPE), /k_scale; v: /v_scale; E4M3 -> cache row and the smem new-token tiles.
template <bool P8>
DEVI void new_kv8(const Params& p, int b, int j, int which, int c8, int seq, uint8_t* nk, uint8_t* nv,
                  float ksc, float vsc, bool store = true) {
  const int t = b * p.L + j;
  const int head = which & 1;
  const bool is_k = which < 2;
  const uint4 u = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.stride_tok + 16 * 64 +
                                                   (is_k ? 0 : 128) + head * 64 + 8 * c8);
  const long long row = p.loc[t];
  float ifr[4];
  load_invf(p, c8, ifr);
  float x[8], xn[8];
  bf16x8(u, x);
#pragma unroll
  for (int i = 0; i < 8; i++) xn[i] = x[i];
  norm_rope8(xn, ifr, (float)(seq + j), p, p.rope != 0);  // every lane (shuffles are full-warp); used for k only
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; i++) y[i] = is_k ? xn[i] / ksc : x[i] / vsc;
  uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
  uint8_t* dst = (is_k ? p.kc : p.vc) + row * 128 + head * 64 + 8 * c8;
  if (store) *reinterpret_cast<uint2*>(dst) = w;
  const int col = head * 64 + 8 * c8;  // byte column in the 128-byte row
  uint8_t* tile = is_k ? nk : nv;
  *reinterpret_cast<uint2*>(tile + swzt<P8>(j, col >> 4) + (col & 15)) = w;
}

// Online-softmax update + PV for one 32-token tile already in smem.
// Decode variant: 16 rows (block-diagonal over both kv heads), acc0 = rows g (dims of kv head 0),
// acc1 = rows g+8 (dims of kv head 1), 8 n-tiles each (2 floats per n-tile kept).

// P' = 2^(s*sc - m + POFF): offset so E4M3 P keeps small probabilities (P' <= 2^8 < 448); cancels in o = PV / l.
constexpr float POFF = 8.f;

// Online-softmax update + PV for one 32-token tile already in smem.
// Decode: 16 rows (block-diagonal over both kv heads), acc0 = rows g (dims of kv head 0),
// acc1 = rows g+8 (dims of kv head 1), 8 n-tiles each (2 floats per n-tile kept).
struct DecState {
  float m0, m1, l0, l1;
  float acc0[8][2], acc1[8][2];
};

template <bool P8, bool MASK>
DEVI void dec_tile(DecState& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int nval, float sc, int lane) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = P8 ? tokq(nt, lane & 7) : nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swzt<P8>(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swzt<P8>(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(s[nt], aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(s[nt], aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const bool ok = tok_of<P8>(nt, t, e) < nval;
        s[nt][e] = ok ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = ok ? s[nt][2 + e] : NEG_INF;
      }
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0 * sc), mn1 = fmaxf(S.m1, mx1 * sc);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {  // lazy rescale (exact)
    S.l0 *= al0;
    S.l1 *= al1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S.acc0[j][0] *= al0;
      S.acc0[j][1] *= al0;
      S.acc1[j][0] *= al1;
      S.acc1[j][1] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  float pp[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    pp[nt][0] = ex2(fmaf(s[nt][0], sc, nb0));
    pp[nt][1] = ex2(fmaf(s[nt][1], sc, nb0));
    pp[nt][2] = ex2(fmaf(s[nt][2], sc, nb1));
    pp[nt][3] = ex2(fmaf(s[nt][3], sc, nb1));
    S.l0 += pp[nt][0] + pp[nt][1];
    S.l1 += pp[nt][2] + pp[nt][3];
  }
  if constexpr (P8) {
    // A (16 x 32 tokens, e4m3): a0 row g tok 4t.., a1 row g+8, a2 row g tok 16+4t.., a3 row g+8
    const uint32_t a0 = f4_to_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
    const uint32_t a1 = f4_to_e4m3x4(pp[0][2], pp[0][3], pp[1][2], pp[1][3]);
    const uint32_t a2 = f4_to_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
    const uint32_t a3 = f4_to_e4m3x4(pp[2][2], pp[2][3], pp[3][2], pp[3][3]);
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      const int ch = 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      uint32_t b0[4], b1[4];
      tr4x4(lds32(vb + swz8(4 * t, ch) + wi), lds32(vb + swz8(4 * t + 1, ch) + wi),
            lds32(vb + swz8(4 * t + 2, ch) + wi), lds32(vb + swz8(4 * t + 3, ch) + wi), b0);
      tr4x4(lds32(vb + swz8(16 + 4 * t, ch) + wi), lds32(vb + swz8(17 + 4 * t, ch) + wi),
            lds32(vb + swz8(18 + 4 * t, ch) + wi), lds32(vb + swz8(19 + 4 * t, ch) + wi), b1);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        float d0 = 0.f, d1 = 0.f;
        if (qq < 2) {
          const int j = 4 * qq + r;
          mma_fp8s(S.acc0[j][0], S.acc0[j][1], d0, d1, a0, a1, a2, a3, b0[r], b1[r]);
        } else {
          const int j = 4 * (qq - 2) + r;
          mma_fp8s(d0, d1, S.acc1[j][0], S.acc1[j][1], a0, a1, a2, a3, b0[r], b1[r]);
        }
      }
    }
  } else {
    uint32_t pa[2][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(pp[nt][0], pp[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(pp[nt][2], pp[nt][3]);
    }
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int T0 = 16 * ks + 2 * t;
#pragma unroll
      for (int qq = 0; qq < 4; qq++) {
        const int ch = 2 * qq + (g >> 2);
        const int wi = 4 * (g & 3);
        const uint32_t W0 = lds32(vb + swz(T0, ch) + wi);
        const uint32_t W1 = lds32(vb + swz(T0 + 1, ch) + wi);
        const uint32_t W2 = lds32(vb + swz(T0 + 8, ch) + wi);
        const uint32_t W3 = lds32(vb + swz(T0 + 9, ch) + wi);
        const uint32_t xa = prmt(W0, W1, 0x5140), xb = prmt(W0, W1, 0x7362);
        const uint32_t ya = prmt(W2, W3, 0x5140), yb = prmt(W2, W3, 0x7362);
        const uint32_t bb0[4] = {cvt_e4m3x2(xa), cvt_e4m3x2(xa >> 16), cvt_e4m3x2(xb), cvt_e4m3x2(xb >> 16)};
        const uint32_t bb1[4] = {cvt_e4m3x2(ya), cvt_e4m3x2(ya >> 16), cvt_e4m3x2(yb), cvt_e4m3x2(yb >> 16)};
#pragma unroll
        for (int r = 0; r < 4; r++) {
          float d0 = 0.f, d1 = 0.f;
          if (qq < 2) {
            const int j = 4 * qq + r;
            mma_f16(S.acc0[j][0], S.acc0[j][1], d0, d1, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r], bb1[r]);
          } else {
            const int j = 4 * (qq - 2) + r;
            mma_f16(d0, d1, S.acc1[j][0], S.acc1[j][1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r], bb1[r]);
          }
        }
      }
    }
  }
}

// issue the cp.async copies of one 32-token tile (one warp: lane holds the row of token lane)
template <bool P8>
DEVI void dec_issue(uint32_t kb, uint32_t vb, const uint8_t* kc, const uint8_t* vc, int myrow, int nval, int lane) {
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int tok = 4 * j + (lane >> 3);
    const int row = __shfl_sync(0xffffffffu, myrow, tok);
    const bool ok = tok < nval;
    const int ch = lane & 7;
    const size_t src = (size_t)(ok ? row : 0) * 128 + ch * 16;
    cp_async16(kb + swzt<P8>(tok, ch), kc + src, ok);
    cp_async16(vb + swzt<P8>(tok, ch), vc + src, ok);
  }
}

// Verify: 8 warps; warp w: kv head kh = w >> 2, tokens j0 = 2 * (w & 3) (rows g) and j0 + 1 (rows g + 8).
struct VerState {
  float m0, m1, l0, l1;
  float acc[8][4];
};

template <bool P8, bool MASK>
DEVI void ver_tile(VerState& S, const uint32_t (&aq)[2][4], uint32_t kb, uint32_t vb, int kh, int nval, float sc,
                   int lane, int kpos0, int wsA, int wsB, bool causal, int jA, int jB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = P8 ? tokq(nt, lane & 7) : nt * 8 + (lane & 7);
    uint32_t r0, r1, r2, r3;
    ldsm_x4(kb + swzt<P8>(tok, kh * 4 + (lane >> 3)), r0, r1, r2, r3);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = tok_of<P8>(nt, t, e);
        bool okA, okB;
        if (causal) {
          okA = tk < nval && tk <= jA;
          okB = tk < nval && tk <= jB;
        } else {
          const int kp = kpos0 + tk;
          okA = tk < nval && kp >= wsA;
          okB = tk < nval && kp >= wsB;
        }
        s[nt][e] = okA ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = okB ? s[nt][2 + e] : NEG_INF;
      }
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0 * sc), mn1 = fmaxf(S.m1, mx1 * sc);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
    S.l0 *= al0;
    S.l1 *= al1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S.acc[j][0] *= al0;
      S.acc[j][1] *= al0;
      S.acc[j][2] *= al1;
      S.acc[j][3] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  float pp[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    pp[nt][0] = ex2(fmaf(s[nt][0], sc, nb0));
    pp[nt][1] = ex2(fmaf(s[nt][1], sc, nb0));
    pp[nt][2] = ex2(fmaf(s[nt][2], sc, nb1));
    pp[nt][3] = ex2(fmaf(s[nt][3], sc, nb1));
    S.l0 += pp[nt][0] + pp[nt][1];
    S.l1 += pp[nt][2] + pp[nt][3];
  }
  if constexpr (P8) {
    const uint32_t a0 = f4_to_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
    const uint32_t a1 = f4_to_e4m3x4(pp[0][2], pp[0][3], pp[1][2], pp[1][3]);
    const uint32_t a2 = f4_to_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
    const uint32_t a3 = f4_to_e4m3x4(pp[2][2], pp[2][3], pp[3][2], pp[3][3]);
#pragma unroll
    for (int qq = 0; qq < 2; qq++) {
      const int ch = kh * 4 + 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      uint32_t b0[4], b1[4];
      tr4x4(lds32(vb + swz8(4 * t, ch) + wi), lds32(vb + swz8(4 * t + 1, ch) + wi),
            lds32(vb + swz8(4 * t + 2, ch) + wi), lds32(vb + swz8(4 * t + 3, ch) + wi), b0);
      tr4x4(lds32(vb + swz8(16 + 4 * t, ch) + wi), lds32(vb + swz8(17 + 4 * t, ch) + wi),
            lds32(vb + swz8(18 + 4 * t, ch) + wi), lds32(vb + swz8(19 + 4 * t, ch) + wi), b1);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int j = 4 * qq + r;
        mma_fp8s(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], a0, a1, a2, a3, b0[r], b1[r]);
      }
    }
  } else {
    uint32_t pa[2][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(pp[nt][0], pp[nt][1]);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(pp[nt][2], pp[nt][3]);
    }
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      const int T0 = 16 * ks + 2 * t;
#pragma unroll
      for (int qq = 0; qq < 2; qq++) {
        const int ch = kh * 4 + 2 * qq + (g >> 2);
        const int wi = 4 * (g & 3);
        const uint32_t W0 = lds32(vb + swz(T0, ch) + wi);
        const uint32_t W1 = lds32(vb + swz(T0 + 1, ch) + wi);
        const uint32_t W2 = lds32(vb + swz(T0 + 8, ch) + wi);
        const uint32_t W3 = lds32(vb + swz(T0 + 9, ch) + wi);
        const uint32_t xa = prmt(W0, W1, 0x5140), xb = prmt(W0, W1, 0x7362);
        const uint32_t ya = prmt(W2, W3, 0x5140), yb = prmt(W2, W3, 0x7362);
        const uint32_t bb0[4] = {cvt_e4m3x2(xa), cvt_e4m3x2(xa >> 16), cvt_e4m3x2(xb), cvt_e4m3x2(xb >> 16)};
        const uint32_t bb1[4] = {cvt_e4m3x2(ya), cvt_e4m3x2(ya >> 16), cvt_e4m3x2(yb), cvt_e4m3x2(yb >> 16)};
#pragma unroll
        for (int r = 0; r < 4; r++) {
          const int j = 4 * qq + r;
          mma_f16(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3],
                  bb0[r], bb1[r]);
        }
      }
    }
  }
}

template <int ND, int R>
DEVI void merge_rows(const float* wo, const float* wl, int slot0, int count, int r, int d0, float (&o)[ND],
                     float& lse) {
  // U splits' (lse, o) loads are issued together (one L2 round trip per U splits, not one per split), then
  // folded in with an online max. Slots past `count` re-read slot0 and get weight 0.
  constexpr int U = ND <= 8 ? 8 : (ND <= 16 ? 4 : 2);
  float m = NEG_INF, den = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] = 0.f;
  for (int s0 = 0; s0 < count; s0 += U) {
    float lv[U];
    float4 v[U][ND / 4];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const size_t sl = (size_t)(slot0 + (s0 + u < count ? s0 + u : 0)) * R + r;
      lv[u] = __ldcg(wl + sl);
      const float4* src = reinterpret_cast<const float4*>(wo + sl * 64 + d0);
#pragma unroll
      for (int i = 0; i < ND / 4; i++) v[u][i] = __ldcg(src + i);
    }
#pragma unroll
    for (int u = 0; u < U; u++)
      if (s0 + u >= count) lv[u] = NEG_INF;
    float mn = m;
#pragma unroll
    for (int u = 0; u < U; u++) mn = fmaxf(mn, lv[u]);
    const float mu = mn == NEG_INF ? 0.f : mn;
    const float al = ex2(m - mu);
    den *= al;
#pragma unroll
    for (int i = 0; i < ND; i++) o[i] *= al;
#pragma unroll
    for (int u = 0; u < U; u++) {
      const float w = ex2(lv[u] - mu);
      den += w;
#pragma unroll
      for (int i = 0; i < ND / 4; i++) {
        o[4 * i] += w * v[u][i].x;
        o[4 * i + 1] += w * v[u][i].y;
        o[4 * i + 2] += w * v[u][i].z;
        o[4 * i + 3] += w * v[u][i].w;
      }
    }
    m = mn;
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] *= inv;
  lse = den > 0.f ? (m == NEG_INF ? 0.f : m) + __log2f(den) : NEG_INF;
}

// RMSNorm(o * v_scale) x sigmoid(gate) for row (token tk, q head qh), dims [d0, d0+ND); the row's 64 dims are
// spread over 64/ND lanes adjacent in the warp (xor-reduction over `span` lanes).
template <int ND>
DEVI void epilogue(const Params& p, int tk, int qh, int d0, float (&o)[ND], float vsc, bool store) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) {
    o[i] *= vsc;
    ss += o[i] * o[i];
  }
#pragma unroll
  for (int m = 1; m < 64 / ND; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  if (!store) return;
  const __nv_bfloat16* gp = p.qkv + (size_t)tk * p.stride_tok + 20 * 64 + qh * 64 + d0;
  __nv_bfloat16* op = p.out + (size_t)tk * 1024 + qh * 64 + d0;
#pragma unroll
  for (int i = 0; i < ND / 8; i++) {
    float gt[8];
    bf16x8(*reinterpret_cast<const uint4*>(gp + 8 * i), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = o[8 * i + 2 * k] * rs / (1.f + __expf(-gt[2 * k]));
      const float y1 = o[8 * i + 2 * k + 1] * rs / (1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    *reinterpret_cast<uint4*>(op + 8 * i) = w;
  }
}

// Split merge + epilogue. `fin` [R][64] (normalized o) and `flse` [R] are in smem for this CTA's split.
// NT threads; each thread handles (row, ND dims). Rows: decode r = q head (token 0); verify r = j*16 + qh.
template <int R, int NT>
DEVI void finish(const Params& p, int b, int s_id, int nsp, const float* fin, const float* flse, float vsc,
                 int* sflag) {
  constexpr int ND = R * 64 / NT;
  constexpr int TPR = 64 / ND;  // threads per row
  const int tid = threadIdx.x;
  const int r = tid / TPR, d0 = (tid % TPR) * ND;
  const int tk = b * p.L + r / 16, qh = r % 16;
  const bool live = (r / 16) < p.L;
  float o[ND];
  if (nsp == 1) {
#pragma unroll
    for (int i = 0; i < ND; i++) o[i] = fin[r * 64 + d0 + i];
    epilogue<ND>(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {  // this split's partial -> workspace
    const size_t slot = (size_t)b * p.nsplit + s_id;
    float4* dst = reinterpret_cast<float4*>(p.wso + (slot * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++)
      dst[i] = make_float4(fin[r * 64 + d0 + 4 * i], fin[r * 64 + d0 + 4 * i + 1], fin[r * 64 + d0 + 4 * i + 2],
                           fin[r * 64 + d0 + 4 * i + 3]);
    if (tid % TPR == 0) p.wsl[slot * R + r] = flse[r];
  }
  __threadfence();
  __syncthreads();
  const int gs = p.gs;
  const int grp = s_id / gs, ngrp = (nsp + gs - 1) / gs;
  const int gsize = min(gs, nsp - grp * gs);
  int* cb = p.cnt + (size_t)b * (p.maxg + 1);
  if (tid == 0) *sflag = atomicAdd(cb + 1 + grp, 1);
  __syncthreads();
  if (*sflag != gsize - 1) return;
  __threadfence();
  float lse;
  merge_rows<ND, R>(p.wso, p.wsl, b * p.nsplit + grp * gs, gsize, r, d0, o, lse);
  if (tid == 0) cb[1 + grp] = 0;
  if (ngrp == 1) {
    epilogue<ND>(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {
    const size_t slot2 = (size_t)b * p.maxg + grp;
    float4* dst = reinterpret_cast<float4*>(p.ws2o + (slot2 * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++) dst[i] = make_float4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    if (tid % TPR == 0) p.ws2l[slot2 * R + r] = lse;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) *sflag = atomicAdd(cb, 1);
  __syncthreads();
  if (*sflag != ngrp - 1) return;
  __threadfence();
  merge_rows<ND, R>(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);
  if (tid == 0) cb[0] = 0;
  epilogue<ND>(p, tk, qh, d0, o, vsc, live);
}

// ------------------------------------------------------------------------------------------- decode
// VER: verify block as L decode problems (grid.z = token jq of the block): each CTA attends 16 rows (one token,
// all 16 heads, both kv heads block-diagonal) over its split of token jq's window plus new tokens 0..jq.
// Split 0 of every token rebuilds the block's new K/V rows in smem; only token 0's stores them to the cache.
template <int NW, int ST, bool P8, bool VER = false>
__global__ void __launch_bounds__(NW * 32) dec_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int WARP_B = ST * 2 * TILE_B;
  uint8_t* qs = sm + NW * WARP_B;  // [16][128] fp8, block-diagonal
  uint8_t* nk = qs + 2048;         // new-token tiles
  uint8_t* nv = nk + TILE_B;
  int* sflag = reinterpret_cast<int*>(nv + TILE_B);
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int jq = VER ? (int)blockIdx.z : 0;
  const int bj = b * p.L + jq;  // this token's row in qkv / out
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;

  const int seq = __ldg(p.seq + b);
  float ifr[4];
  load_invf(p, tid & 7, ifr);
  uint4 qraw = make_uint4(0, 0, 0, 0);
  if (tid < 128) qraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)bj * p.stride_tok + (tid >> 3) * 64 + 8 * (tid & 7));
  if (s_id == 0 && tid < 16) {  // L2 prefetch of the gate rows (16 heads x 128 B)
    const char* gp = reinterpret_cast<const char*>(p.qkv + (size_t)bj * p.stride_tok + 20 * 64 + tid * 64);
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(gp));
  }
  const int lo = p.window > 0 ? max(seq + jq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int sub = (((p.chunk + NW - 1) / NW) + 31) & ~31;
  const int w_lo = s_lo + warp * sub, w_hi = min(w_lo + sub, s_hi);
  const int ntiles = w_hi > w_lo ? (w_hi - w_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, w_lo + 32 * k + lane, w_hi, p.page);

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // the first KV tiles go out before the q / new-token work, so their latency overlaps it
  const uint32_t wb = smem_u32(sm + warp * WARP_B);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) dec_issue<P8>(wb + k * 2 * TILE_B, wb + k * 2 * TILE_B + TILE_B, p.kc, p.vc, rr[k],
                              w_hi - (w_lo + 32 * k), lane);
    cp_commit();
  }
  // queries -> block-diagonal E4M3 [16][128]
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, ifr, (float)(seq + jq), p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    *reinterpret_cast<uint2*>(qs + h * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);
  }
  const bool has_new = s_id == 0;
  if (VER && has_new) {
    // rows L..31 of the new-token tiles are zeroed; rows 0..L-1 are written whole by new_kv8, token jj by warp
    // jj % NW (lanes: which = lane >> 3 (k0, k1, v0, v1), c8 = lane & 7). Only token 0's CTA stores the cache.
    const uint4 z = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < 256; i += NW * 32)
      if (i >= p.L * 8) {
        reinterpret_cast<uint4*>(nk)[i] = z;
        reinterpret_cast<uint4*>(nv)[i] = z;
      }
    for (int jj = warp; jj < p.L; jj += NW) new_kv8<P8>(p, b, jj, lane >> 3, lane & 7, seq, nk, nv, ksc, vsc, jq == 0);
  } else if (has_new && warp == NW - 1) {
    // zero the new-token tiles, then write the L (=1) new rows
    uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      reinterpret_cast<uint4*>(nk)[lane * 8 + i] = z;
      reinterpret_cast<uint4*>(nv)[lane * 8 + i] = z;
    }
    __syncwarp();
    // lanes 0..31: which = lane >> 3 (k0, k1, v0, v1), c8 = lane & 7
    new_kv8<P8>(p, b, 0, lane >> 3, lane & 7, seq, nk, nv, ksc, vsc);
  }
  __syncthreads();
  uint32_t aq[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    aq[kk][0] = *reinterpret_cast<const uint32_t*>(qs + g * 128 + 32 * kk + 4 * t);
    aq[kk][1] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * 128 + 32 * kk + 4 * t);
    aq[kk][2] = *reinterpret_cast<const uint32_t*>(qs + g * 128 + 32 * kk + 16 + 4 * t);
    aq[kk][3] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * 128 + 32 * kk + 16 + 4 * t);
  }
  const float sc = p.sm_log2 * ksc;

  DecState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc0[j][0] = S.acc0[j][1] = S.acc1[j][0] = S.acc1[j][1] = 0.f;

  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncwarp();
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles)
        dec_issue<P8>(wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, p.kc, p.vc, r_ahead, w_hi - (w_lo + 32 * ti),
                  lane);
      cp_commit();
      r_ahead = row_of(ptr, w_lo + 32 * (ti + 1) + lane, w_hi, p.page);
    }
    const int stg = i % ST;
    const int nval = w_hi - (w_lo + 32 * i);
    if (nval >= 32)
      dec_tile<P8, false>(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, 32, sc, lane);
    else
      dec_tile<P8, true>(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, nval, sc, lane);
  }
  cp_wait<0>();
  if (has_new && warp == NW - 1) dec_tile<P8, true>(S, aq, smem_u32(nk), smem_u32(nv), VER ? jq + 1 : p.L, sc, lane);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);

  // ---- merge the warps (smem: per warp m/l [16][2] and acc [16][64])
  __syncthreads();
  float* mw = reinterpret_cast<float*>(sm);  // [NW][16][2]
  float* aw = mw + NW * 32;                  // [NW][16][64]
  if (t == 0) {
    mw[(warp * 16 + g) * 2] = S.m0;
    mw[(warp * 16 + g) * 2 + 1] = S.l0;
    mw[(warp * 16 + g + 8) * 2] = S.m1;
    mw[(warp * 16 + g + 8) * 2 + 1] = S.l1;
  }
#pragma unroll
  for (int qq = 0; qq < 2; qq++)
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int d = 32 * qq + 8 * t + 4 * e + r;
        aw[(warp * 16 + g) * 64 + d] = S.acc0[4 * qq + r][e];
        aw[(warp * 16 + g + 8) * 64 + d] = S.acc1[4 * qq + r][e];
      }
  __syncthreads();
  float* fin = aw + NW * 16 * 64;  // [16][64]
  float* flse = fin + 16 * 64;     // [16]
  if (tid < 128) {
    const int r = tid >> 3, d0 = 8 * (tid & 7);
    float M = NEG_INF;
#pragma unroll
    for (int w = 0; w < NW; w++) M = fmaxf(M, mw[(w * 16 + r) * 2]);
    const float mu = M == NEG_INF ? 0.f : M;
    float l = 0.f, o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) {
      const float wt = ex2(mw[(w * 16 + r) * 2] - mu);
      l += wt * mw[(w * 16 + r) * 2 + 1];
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += wt * aw[(w * 16 + r) * 64 + d0 + i];
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) fin[r * 64 + d0 + i] = o[i] * inv;
    if ((tid & 7) == 0) flse[r] = l > 0.f ? mu + __log2f(l) - POFF : NEG_INF;
  }
  __syncthreads();
  static_assert(NW == 4, "decode kernel: 4 warps");
  if constexpr (VER) {
    Params q1 = p;
    q1.L = 1;  // workspace slots, counters and the output row are per (request, token): index bj
    finish<16, 128>(q1, bj, s_id, nsp, fin, flse, vsc, sflag);
  } else {
    finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);
  }
}

// smem: stage ring | q [128][64] | new K tile | new V tile; the final o [128][64] f32 + lse [128] reuse it
__host__ __device__ constexpr int ver_sflag_off(int st) {
  return st * 2 * TILE_B + 128 * 64 + 2 * TILE_B > 128 * 64 * 4 + 128 * 4 ? st * 2 * TILE_B + 128 * 64 + 2 * TILE_B
                                                                          : 128 * 64 * 4 + 128 * 4;
}
__host__ __device__ constexpr int ver_smem(int st) { return ver_sflag_off(st) + 16; }
__host__ __device__ constexpr int dec_smem(int st) { return 4 * st * 2 * TILE_B + 2048 + 2 * TILE_B + 16; }

template <int ST, bool P8>
__global__ void __launch_bounds__(256) ver_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int STG_B = 2 * TILE_B;
  uint8_t* qs = sm + ST * STG_B;  // [128 rows = j*16 + qh][64] fp8
  uint8_t* nk = qs + 128 * 64;
  uint8_t* nv = nk + TILE_B;
  constexpr int SFL = ver_sflag_off(ST);
  int* sflag = reinterpret_cast<int*>(sm + SFL);  // past the final merge buffer too
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = p.L;

  const int seq = __ldg(p.seq + b);
  float ifr[4];
  load_invf(p, tid & 7, ifr);
  uint4 qraw[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;  // (token, head) pair = j*16 + h
    qraw[k] = make_uint4(0, 0, 0, 0);
    if ((pr >> 4) < L)
      qraw[k] = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 +
                                                8 * (tid & 7));
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // thread -> (token tid >> 3, chunk tid & 7) of each tile
  const int mytok = tid >> 3, mych = tid & 7;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, s_lo + 32 * k + mytok, s_hi, p.page);

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;
    float x[8];
    bf16x8(qraw[k], x);
    norm_rope8(x, ifr, (float)(seq + (pr >> 4)), p, p.rope != 0);
    *reinterpret_cast<uint2*>(qs + pr * 64 + 8 * (tid & 7)) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
  }
  const bool has_new = s_id == 0;
  if (has_new) {
    uint4 z = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(nk)[tid] = z;
    reinterpret_cast<uint4*>(nv)[tid] = z;
  }
  __syncthreads();
  if (has_new) {
    const int pr = tid >> 3;  // 0..31: token pr >> 2, which pr & 3
    if ((pr >> 2) < L) new_kv8<P8>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);
  }
  const int kh = warp >> 2, j0 = 2 * (warp & 3);
  uint32_t aq[2][4];
  __syncthreads();
  {
    const uint8_t* rowA = qs + (j0 * 16 + kh * 8 + g) * 64;
    const uint8_t* rowB = qs + ((j0 + 1) * 16 + kh * 8 + g) * 64;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      aq[kk][0] = *reinterpret_cast<const uint32_t*>(rowA + 32 * kk + 4 * t);
      aq[kk][1] = *reinterpret_cast<const uint32_t*>(rowB + 32 * kk + 4 * t);
      aq[kk][2] = *reinterpret_cast<const uint32_t*>(rowA + 32 * kk + 16 + 4 * t);
      aq[kk][3] = *reinterpret_cast<const uint32_t*>(rowB + 32 * kk + 16 + 4 * t);
    }
  }
  const float sc = p.sm_log2 * ksc;
  const int wsA = p.window > 0 ? seq + j0 - (p.window - 1) : -1;
  const int wsB = p.window > 0 ? seq + j0 + 1 - (p.window - 1) : -1;

  VerState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;

  const uint32_t base = smem_u32(sm);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) {
      const bool ok = mytok < s_hi - (s_lo + 32 * k);
      const size_t src = (size_t)(ok ? rr[k] : 0) * 128 + mych * 16;
      cp_async16(base + k * STG_B + swzt<P8>(mytok, mych), p.kc + src, ok);
      cp_async16(base + k * STG_B + TILE_B + swzt<P8>(mytok, mych), p.vc + src, ok);
    }
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncthreads();
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles) {
        const bool ok = mytok < s_hi - (s_lo + 32 * ti);
        const size_t src = (size_t)(ok ? r_ahead : 0) * 128 + mych * 16;
        cp_async16(base + stg * STG_B + swzt<P8>(mytok, mych), p.kc + src, ok);
        cp_async16(base + stg * STG_B + TILE_B + swzt<P8>(mytok, mych), p.vc + src, ok);
      }
      cp_commit();
      r_ahead = row_of(ptr, s_lo + 32 * (ti + 1) + mytok, s_hi, p.page);
    }
    const int stg = i % ST;
    const int kpos0 = s_lo + 32 * i;
    const int nval = s_hi - kpos0;
    if (nval >= 32 && kpos0 >= wsB)  // wsB >= wsA: every key of the tile is visible to every row
      ver_tile<P8, false>(S, aq, base + stg * STG_B, base + stg * STG_B + TILE_B, kh, 32, sc, lane, kpos0, wsA, wsB,
                          false, 0, 0);
    else
      ver_tile<P8, true>(S, aq, base + stg * STG_B, base + stg * STG_B + TILE_B, kh, nval, sc, lane, kpos0, wsA, wsB,
                         false, 0, 0);
  }
  cp_wait<0>();
  if (has_new) ver_tile<P8, true>(S, aq, smem_u32(nk), smem_u32(nv), kh, L, sc, lane, 0, 0, 0, true, j0, j0 + 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  __syncthreads();
  // normalized o of this split -> smem [128 rows = j*16 + qh][64], lse [128]
  float* fin = reinterpret_cast<float*>(sm);
  float* flse = fin + 128 * 64;
  const int rA = j0 * 16 + kh * 8 + g, rB = (j0 + 1) * 16 + kh * 8 + g;
  const float iA = S.l0 > 0.f ? 1.f / S.l0 : 0.f, iB = S.l1 > 0.f ? 1.f / S.l1 : 0.f;
#pragma unroll
  for (int qq = 0; qq < 2; qq++)
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int d = 32 * qq + 8 * t + 4 * e + r;
        fin[rA * 64 + d] = S.acc[4 * qq + r][e] * iA;
        fin[rB * 64 + d] = S.acc[4 * qq + r][2 + e] * iB;
      }
  if (t == 0) {
    flse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
    flse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
  }
  __syncthreads();
  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}


// ------------------------------------------------------------------------- verify, f16 MMAs (Hopper path)
// sm_90 has no native mma.sync e4m3 (ptxas converts both operands to f16 on every call). This kernel converts
// each fp8 tile to f16 once per CTA (all 256 threads), then every warp reads K via ldmatrix and V via
// ldmatrix.trans; q stays f16 (finer than the E4M3 that FA3 uses). Rows/warps as in ver_kernel.
DEVI void lds128(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// f16 tile [32 tokens][128 dims] (256 B rows), 16-byte chunk c (0..15) of row r
DEVI uint32_t swzh(int r, int c) { return (uint32_t)(r * 256 + ((c ^ (r & 7)) << 4)); }

// fp8 tile (swz layout) -> f16 tile (swzh layout); thread -> (token tid >> 3, 16-byte fp8 chunk tid & 7)
DEVI void cvt_tile(uint32_t src, uint32_t dst, int tid) {
  const int r = tid >> 3, c = tid & 7;
  uint32_t w[4];
  lds128(src + swz(r, c), w[0], w[1], w[2], w[3]);
  uint32_t h[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    h[2 * i] = cvt_e4m3x2(w[i]);
    h[2 * i + 1] = cvt_e4m3x2(w[i] >> 16);
  }
  sts128(dst + swzh(r, 2 * c), h[0], h[1], h[2], h[3]);
  sts128(dst + swzh(r, 2 * c + 1), h[4], h[5], h[6], h[7]);
}

template <bool MASK>
DEVI void vf_tile(VerState& S, const uint32_t (&aq)[4][4], uint32_t kh16, uint32_t vh16, int kh, int nval, float sc,
                  int lane, int kpos0, int wsA, int wsB, bool causal, int jA, int jB) {
  const int g = lane >> 2, t = lane & 3;
  const int mi = lane >> 3, ri = lane & 7;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = nt * 8 + ri;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kh16 + swzh(tok, kh * 8 + mi), r0, r1, r2, r3);      // dims kh*64 + 0..31
    ldsm_x4(kh16 + swzh(tok, kh * 8 + 4 + mi), r4, r5, r6, r7);  // dims kh*64 + 32..63
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = nt * 8 + 2 * t + e;
        bool okA, okB;
        if (causal) {
          okA = tk < nval && tk <= jA;
          okB = tk < nval && tk <= jB;
        } else {
          const int kp = kpos0 + tk;
          okA = tk < nval && kp >= wsA;
          okB = tk < nval && kp >= wsB;
        }
        s[nt][e] = okA ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = okB ? s[nt][2 + e] : NEG_INF;
      }
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0 * sc), mn1 = fmaxf(S.m1, mx1 * sc);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
    S.l0 *= al0;
    S.l1 *= al1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S.acc[j][0] *= al0;
      S.acc[j][1] *= al0;
      S.acc[j][2] *= al1;
      S.acc[j][3] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(fmaf(s[nt][0], sc, nb0)), p1 = ex2(fmaf(s[nt][1], sc, nb0));
    const float p2 = ex2(fmaf(s[nt][2], sc, nb1)), p3 = ex2(fmaf(s[nt][3], sc, nb1));
    S.l0 += p0 + p1;
    S.l1 += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
  }
#pragma unroll
  for (int ks = 0; ks < 2; ks++) {
#pragma unroll
    for (int jp = 0; jp < 4; jp++) {  // n-tiles 2jp, 2jp+1 (dims kh*64 + 16jp .. +15)
      uint32_t b00, b01, b10, b11;
      ldsm_x4_t(vh16 + swzh(16 * ks + 8 * (mi & 1) + ri, kh * 8 + 2 * jp + (mi >> 1)), b00, b01, b10, b11);
      mma_f16(S.acc[2 * jp][0], S.acc[2 * jp][1], S.acc[2 * jp][2], S.acc[2 * jp][3], pa[ks][0], pa[ks][1], pa[ks][2],
              pa[ks][3], b00, b01);
      mma_f16(S.acc[2 * jp + 1][0], S.acc[2 * jp + 1][1], S.acc[2 * jp + 1][2], S.acc[2 * jp + 1][3], pa[ks][0],
              pa[ks][1], pa[ks][2], pa[ks][3], b10, b11);
    }
  }
}

// smem: fp8 stage ring | f16 K tile | f16 V tile (8 KB each; q16 [128][64] aliases them in the prologue) |
//       new-token fp8 K, V tiles | sflag; the final o [128][64] f32 + lse [128] reuse the front.
__host__ __device__ constexpr int vf_sflag_off(int st) {
  return st * 2 * TILE_B + 16384 + 2 * TILE_B > 128 * 64 * 4 + 128 * 4 ? st * 2 * TILE_B + 16384 + 2 * TILE_B
                                                                       : 128 * 64 * 4 + 128 * 4;
}
__host__ __device__ constexpr int vf_smem(int st) { return vf_sflag_off(st) + 16; }

template <int ST>
__global__ void __launch_bounds__(256) vf_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int STG_B = 2 * TILE_B;
  uint8_t* k16 = sm + ST * STG_B;
  uint8_t* v16 = k16 + 8192;
  uint8_t* q16 = k16;  // [128 rows = j*16 + qh][64] f16 = 16 KB, prologue only
  uint8_t* nk = k16 + 16384;
  uint8_t* nv = nk + TILE_B;
  constexpr int SFL = vf_sflag_off(ST);
  int* sflag = reinterpret_cast<int*>(sm + SFL);
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = p.L;

  const int seq = __ldg(p.seq + b);
  float ifr[4];
  load_invf(p, tid & 7, ifr);
  uint4 qraw[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;  // (token, head) pair = j*16 + h
    qraw[k] = make_uint4(0, 0, 0, 0);
    if ((pr >> 4) < L)
      qraw[k] = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 +
                                                8 * (tid & 7));
  }
  if (s_id == 0 && tid < 16 * 8) {  // L2 prefetch of the gate rows (L tokens x 2 KB)
    const int j = tid >> 4;
    if (j < L) {
      const char* gp = reinterpret_cast<const char*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 +
                                                     (tid & 15) * 64);
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(gp));
    }
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  const int mytok = tid >> 3, mych = tid & 7;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, s_lo + 32 * k + mytok, s_hi, p.page);

  // the first KV tiles go out before the q / new-token prologue, so their latency overlaps it
  const uint32_t base = smem_u32(sm);
  const uint32_t kh16a = smem_u32(k16), vh16a = smem_u32(v16);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) {
      const bool ok = mytok < s_hi - (s_lo + 32 * k);
      const size_t src = (size_t)(ok ? rr[k] : 0) * 128 + mych * 16;
      cp_async16(base + k * STG_B + swz(mytok, mych), p.kc + src, ok);
      cp_async16(base + k * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
    }
    cp_commit();
  }
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;
    float x[8];
    bf16x8(qraw[k], x);
    norm_rope8(x, ifr, (float)(seq + (pr >> 4)), p, p.rope != 0);
    uint4 h;
    h.x = pack_h2(x[0], x[1]);
    h.y = pack_h2(x[2], x[3]);
    h.z = pack_h2(x[4], x[5]);
    h.w = pack_h2(x[6], x[7]);
    *reinterpret_cast<uint4*>(q16 + pr * 128 + 16 * (tid & 7)) = h;
  }
  const bool has_new = s_id == 0;
  if (has_new) {
    uint4 z = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(nk)[tid] = z;
    reinterpret_cast<uint4*>(nv)[tid] = z;
  }
  __syncthreads();
  if (has_new) {
    const int pr = tid >> 3;  // 0..31: token pr >> 2, which pr & 3
    if ((pr >> 2) < L) new_kv8<false>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);
  }
  const int kh = warp >> 2, j0 = 2 * (warp & 3);
  uint32_t aq[4][4];
  {
    const uint8_t* rowA = q16 + (j0 * 16 + kh * 8 + g) * 128;
    const uint8_t* rowB = q16 + ((j0 + 1) * 16 + kh * 8 + g) * 128;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      aq[ks][0] = *reinterpret_cast<const uint32_t*>(rowA + 2 * (16 * ks + 2 * t));
      aq[ks][1] = *reinterpret_cast<const uint32_t*>(rowB + 2 * (16 * ks + 2 * t));
      aq[ks][2] = *reinterpret_cast<const uint32_t*>(rowA + 2 * (16 * ks + 8 + 2 * t));
      aq[ks][3] = *reinterpret_cast<const uint32_t*>(rowB + 2 * (16 * ks + 8 + 2 * t));
    }
  }
  const float sc = p.sm_log2 * ksc;
  const int wsA = p.window > 0 ? seq + j0 - (p.window - 1) : -1;
  const int wsB = p.window > 0 ? seq + j0 + 1 - (p.window - 1) : -1;

  VerState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;

  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncthreads();  // tile i landed; every warp is done with the f16 tiles and with stage (i-1) % ST
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles) {
        const bool ok = mytok < s_hi - (s_lo + 32 * ti);
        const size_t src = (size_t)(ok ? r_ahead : 0) * 128 + mych * 16;
        cp_async16(base + stg * STG_B + swz(mytok, mych), p.kc + src, ok);
        cp_async16(base + stg * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
      }
      cp_commit();
      r_ahead = row_of(ptr, s_lo + 32 * (ti + 1) + mytok, s_hi, p.page);
    }
    const int stg = i % ST;
    cvt_tile(base + stg * STG_B, kh16a, tid);
    cvt_tile(base + stg * STG_B + TILE_B, vh16a, tid);
    __syncthreads();
    const int kpos0 = s_lo + 32 * i;
    const int nval = s_hi - kpos0;
    if (nval >= 32 && kpos0 >= wsB)
      vf_tile<false>(S, aq, kh16a, vh16a, kh, 32, sc, lane, kpos0, wsA, wsB, false, 0, 0);
    else
      vf_tile<true>(S, aq, kh16a, vh16a, kh, nval, sc, lane, kpos0, wsA, wsB, false, 0, 0);
  }
  cp_wait<0>();
  if (has_new) {
    __syncthreads();
    cvt_tile(smem_u32(nk), kh16a, tid);
    cvt_tile(smem_u32(nv), vh16a, tid);
    __syncthreads();
    vf_tile<true>(S, aq, kh16a, vh16a, kh, L, sc, lane, 0, 0, 0, true, j0, j0 + 1);
  }
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  __syncthreads();
  float* fin = reinterpret_cast<float*>(sm);
  float* flse = fin + 128 * 64;
  const int rA = j0 * 16 + kh * 8 + g, rB = (j0 + 1) * 16 + kh * 8 + g;
  const float iA = S.l0 > 0.f ? 1.f / S.l0 : 0.f, iB = S.l1 > 0.f ? 1.f / S.l1 : 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int d = 8 * j + 2 * t + e;
      fin[rA * 64 + d] = S.acc[j][e] * iA;
      fin[rB * 64 + d] = S.acc[j][2 + e] * iB;
    }
  if (t == 0) {
    flse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
    flse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
  }
  __syncthreads();
  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

}  // namespace c1

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void c1_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, at::Tensor wso, at::Tensor wsl,
               at::Tensor ws2o, at::Tensor ws2l, at::Tensor cnt, int64_t B, int64_t L, int64_t stride_tok,
               int64_t stride_pt, int64_t page, int64_t window, int64_t rope, int64_t nsplit, int64_t chunk,
               int64_t maxg, int64_t gs, double sm_log2, double eps, int64_t st, int64_t kern) {
  c1::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.invf = reinterpret_cast<const float*>(invf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.wso = reinterpret_cast<float*>(wso.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.ws2o = reinterpret_cast<float*>(ws2o.data_ptr());
  p.ws2l = reinterpret_cast<float*>(ws2l.data_ptr());
  p.cnt = reinterpret_cast<int*>(cnt.data_ptr());
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  p.page = (int)page;
  p.window = (int)window;
  p.rope = (int)rope;
  p.nsplit = (int)nsplit;
  p.chunk = (int)chunk;
  p.maxg = (int)maxg;
  p.gs = (int)gs;
  p.L = (int)L;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)nsplit, (unsigned)B);
#define C1_LAUNCH(KERNEL, THREADS, SMEM)                                                           \
  do {                                                                                              \
    static bool once = false;                                                                       \
    if (!once) {                                                                                    \
      cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(SMEM));       \
      once = true;                                                                                  \
    }                                                                                               \
    KERNEL<<<grid, THREADS, SMEM, stream>>>(p);                                                     \
  } while (0)
  if (L == 1) {
    const int smem = c1::dec_smem((int)st);
    if (st == 4) { auto k = c1::dec_kernel<4, 4, false>; C1_LAUNCH(k, 128, smem); }
    else if (st == 2) { auto k = c1::dec_kernel<4, 2, false>; C1_LAUNCH(k, 128, smem); }
    else { auto k = c1::dec_kernel<4, 3, false>; C1_LAUNCH(k, 128, smem); }
  } else if (kern == 2) {
    grid.z = (unsigned)L;
    const int smem = c1::dec_smem((int)st);
    if (st == 2) { auto k = c1::dec_kernel<4, 2, false, true>; C1_LAUNCH(k, 128, smem); }
    else { auto k = c1::dec_kernel<4, 3, false, true>; C1_LAUNCH(k, 128, smem); }
  } else if (kern == 1) {
    const int smem = c1::vf_smem((int)st);
    if (st == 4) { auto k = c1::vf_kernel<4>; C1_LAUNCH(k, 256, smem); }
    else if (st == 2) { auto k = c1::vf_kernel<2>; C1_LAUNCH(k, 256, smem); }
    else if (st == 6) { auto k = c1::vf_kernel<6>; C1_LAUNCH(k, 256, smem); }
    else { auto k = c1::vf_kernel<3>; C1_LAUNCH(k, 256, smem); }
  } else {
    const int smem = c1::ver_smem((int)st);
    if (st == 4) { auto k = c1::ver_kernel<4, false>; C1_LAUNCH(k, 256, smem); }
    else { auto k = c1::ver_kernel<3, false>; C1_LAUNCH(k, 256, smem); }
  }
#undef C1_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
_C1_DECL = "void c1_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, at::Tensor wso, at::Tensor wsl, at::Tensor ws2o, at::Tensor ws2l, at::Tensor cnt, int64_t B, int64_t L, int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t rope, int64_t nsplit, int64_t chunk, int64_t maxg, int64_t gs, double sm_log2, double eps, int64_t st, int64_t kern);"
_C1 = {"mod": None, "err": None}


def _c1_module():
    if _C1["mod"] is None and _C1["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}"
            tag = hashlib.sha1((_C1_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _C1["mod"] = load_inline(
                name=f"ad_c1_{tag}", cpp_sources=_C1_DECL, cuda_sources=_C1_CU, functions=["c1_launch"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                verbose=False)
            print(f"[c1] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _C1["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[c1] build failed: {_C1['err']}", flush=True)
    return _C1["mod"]


def _c1_ok(cfg):
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 1 <= cfg["q_len"] <= 8)


# C1 config: (chunk, stages, group size[, verify kernel: 0 = e4m3-mma ver_kernel, 1 = f16 vf_kernel])
def _run_c1(data, cc):
    chunk, st, gs = cc[:3]
    kern = cc[3] if len(cc) > 3 else 1
    mod = _c1_module()
    cfg = data["config"]
    optin = _dev_state(data["qkv"].device).setdefault(
        "optin", torch.cuda.get_device_properties(data["qkv"].device).shared_memory_per_block_optin)
    if cfg["q_len"] == 1 or kern == 2:
        st = max(2, min(st, (optin - 2048 - 2 * 4096 - 16) // (4 * 2 * 4096)))
        if kern == 2:
            st = 2 if st <= 2 else 3
    else:
        st = max(2, min(st, (optin - 16384 - 2 * 4096 - 16) // (2 * 4096)))
        if kern == 0:
            st = 4 if st >= 4 else 3
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    st_ = _dev_state(dev)
    invf = _inv_freq(st_, cfg["rope_theta"], dev)
    pt = data["page_table"]
    max_tok = pt.shape[1] * page
    span = min(max_tok, window) if window else max_tok
    unit = 32
    chunk = max(chunk, -(-span // MAX_SPLITS))
    chunk = -(-chunk // unit) * unit
    grid0 = max(1, -(-span // chunk))
    tok_par = length > 1 and kern == 2  # verify as L decode problems (dec_kernel<VER>)
    rows = 16 if (length == 1 or tok_par) else 128
    nreq = batch * length if tok_par else batch
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    wso = torch.empty((nreq * grid0 * rows * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nreq * grid0 * rows,), dtype=torch.float32, device=dev)
    gs = _next_p2(gs if gs > 0 else 16)
    maxg = -(-grid0 // gs)
    if maxg > 1:
        ws2o = torch.empty((nreq * maxg * rows * 64,), dtype=torch.float32, device=dev)
        ws2l = torch.empty((nreq * maxg * rows,), dtype=torch.float32, device=dev)
    else:
        ws2o, ws2l = wso, wsl
    assert nreq * (maxg + 1) <= N_COUNTERS
    mod.c1_launch(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
                  data["v_scale"], invf, out, wso, wsl, ws2o, ws2l, st_["cnt"], batch, length, qkv.stride(1),
                  pt.stride(0), page, window, _rope_mode(cfg), grid0, chunk, maxg, gs,
                  cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, st, kern)
    return out


# ------------------------------------------------------------------------------ hybrid: pre + FA3 + post


@triton.jit
def _pre_kernel(qkv_ptr, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, ksc_ptr, vsc_ptr, invf_ptr, stride_tok, eps,
                HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, HP2: tl.constexpr, Q128: tl.constexpr):
    """One token: q/k RMSNorm (+RoPE), q -> FP8 E4M3, k/v -> FP8 cache rows (SGLang's 5 pre-attention launches).
    Q128 (HKV == 2): q goes out as [HQ, 128], block-diagonal over the two kv heads ([q, 0] for heads of kv
    head 0, [0, q] for kv head 1), for FA3 over the cache viewed as one 128-dim kv head."""
    t = tl.program_id(0)
    h = tl.arange(0, HP2)[:, None]
    d = tl.arange(0, 64)[None, :]
    valid = (h < HQ + 2 * HKV) & (d < 64)
    is_q = h < HQ
    is_k = (h >= HQ) & (h < HQ + HKV)
    is_v = (h >= HQ + HKV) & valid
    base = t * stride_tok + h * 64
    x = tl.load(qkv_ptr + base + d, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / 64 + eps)
    xn = x * rstd[:, None]
    if ROPE:
        xp = tl.load(qkv_ptr + base + (d ^ 1), mask=valid, other=0.0).to(tl.float32) * rstd[:, None]
        ang = tl.load(pos_ptr + t).to(tl.float32) * tl.load(invf_ptr + d // 2)
        cs, sn = _cos_sin(ang, ROPE)
        xn = tl.where((d % 2) == 0, xn * cs - xp * sn, xp * sn + xn * cs)
    if Q128:
        grp = h // (HQ // HKV)
        qrow = q8_ptr + t * (HQ * 128) + h * 128
        tl.store(qrow + grp * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
        tl.store(qrow + (1 - grp) * 64 + d, tl.zeros_like(xn).to(tl.float8e4nv), mask=is_q & valid)
    else:
        tl.store(q8_ptr + t * (HQ * 64) + h * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
    loc = tl.load(loc_ptr + t)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    tl.store(kc_ptr + loc * (HKV * 64) + (h - HQ) * 64 + d, (xn / ksc).to(tl.float8e4nv), mask=is_k & valid)
    tl.store(vc_ptr + loc * (HKV * 64) + (h - HQ - HKV) * 64 + d, (x / vsc).to(tl.float8e4nv), mask=is_v)


@triton.jit
def _post_kernel(o_ptr, qkv_ptr, out_ptr, stride_tok, eps, HQ: tl.constexpr, HKV: tl.constexpr,
                 O128: tl.constexpr):
    """One token: per-head RMSNorm(attention) x sigmoid(gate) -> bf16. O128: o is [HQ, 128] (the Q128 layout);
    head h keeps the half of its kv head."""
    t = tl.program_id(0)
    h = tl.arange(0, HQ)[:, None]
    d = tl.arange(0, 64)[None, :]
    if O128:
        o = tl.load(o_ptr + t * (HQ * 128) + h * 128 + (h // (HQ // HKV)) * 64 + d).to(tl.float32)
    else:
        o = tl.load(o_ptr + t * (HQ * 64) + h * 64 + d).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(o * o, 1) / 64 + eps)
    gate = tl.load(qkv_ptr + t * stride_tok + (HQ + 2 * HKV) * 64 + h * 64 + d).to(tl.float32)
    tl.store(out_ptr + t * (HQ * 64) + h * 64 + d, (o * rstd[:, None] / (1.0 + tl.exp(-gate))).to(tl.bfloat16))


def _pre(data, q128=False):
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 128 if q128 else 64), dtype=FP8, device=qkv.device)
    _pre_kernel[(tokens,)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                           data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                           qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=_rope_mode(cfg),
                           HP2=_next_p2(hq + 2 * hkv), Q128=bool(q128), num_warps=4)
    return q8


def _attn_torch(q8, data):
    """Local stand-in for FA3 (no sgl_kernel here): FP8 q, paged FP8 cache, bf16 out [T, Hq, 64]."""
    cfg = data["config"]
    batch, length, hq, hkv, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    kf = data["k_cache"].view(-1, hkv, 64)
    vf = data["v_cache"].view(-1, hkv, 64)
    out = torch.empty((batch * length, hq, 64), dtype=torch.bfloat16, device=q8.device)
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    for b in range(batch):
        total = int(data["cache_seqlens"][b])
        t = torch.arange(total, device=q8.device)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        keys = kf[rows].float() * data["k_scale"]
        vals = vf[rows].float() * data["v_scale"]
        for j in range(length):
            p = total - length + j
            lo = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            qq = q8[b * length + j].float().view(hkv, hq // hkv, 64)
            att = torch.einsum("kgd,tkd->kgt", qq, keys[lo:p + 1]) * scale
            out[b * length + j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, 64)
    return out


# hybrid config: (num_splits, pack_gqa)
def _run_hybrid(data, hc):
    cfg = data["config"]
    batch, length, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    tokens = batch * length
    q8 = _pre(data)
    if _HAS_FA3:
        ns, pack = hc
        window = cfg["window"]
        descale = {}
        if cfg["kv_scale"] != 1.0:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                           v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
        o = _fa3(q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                 cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                 softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                 window_size=(window - 1, 0) if window else (-1, -1),
                 scheduler_metadata=data["scheduler_metadata"] if ns == 0 else None, num_splits=ns,
                 pack_gqa=pack, **descale)
        if isinstance(o, tuple):
            o = o[0]
    else:
        o = _attn_torch(q8, data)
    qkv = data["qkv"]
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    _post_kernel[(tokens,)](o, qkv, out, qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, O128=False, num_warps=4)
    return out


def _h128_ok(cfg):
    return cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64


def _attn_torch128(q8, data, kc, vc):
    """Local stand-in for FA3 on the 128-dim view (one kv head): FP8 q [T, Hq, 128], out bf16 [T, Hq, 128]."""
    cfg = data["config"]
    batch, length, hq, page = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["page_size"]
    kf = kc.view(-1, 128)
    vf = vc.view(-1, 128)
    out = torch.empty((batch * length, hq, 128), dtype=torch.bfloat16, device=q8.device)
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    for b in range(batch):
        total = int(data["cache_seqlens"][b])
        t = torch.arange(total, device=q8.device)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        keys = kf[rows].float() * data["k_scale"]
        vals = vf[rows].float() * data["v_scale"]
        for j in range(length):
            p = total - length + j
            lo = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            att = (q8[b * length + j].float() @ keys[lo:p + 1].T) * scale
            out[b * length + j] = att.softmax(-1) @ vals[lo:p + 1]
    return out


# hdim-128 hybrid config: (num_splits, pack_gqa). The two 64-dim kv heads of a cache row are one 128-dim kv
# head to FA3 and q is block-diagonal (zeros are exact in FP8), so FA3 gathers each token's 128-byte K and V
# rows once for all 16 query heads (and all L tokens) instead of 64 bytes per kv head.
def _run_h128(data, hc):
    cfg = data["config"]
    batch, length, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
    tokens = batch * length
    q8 = _pre(data, q128=True)
    kc = data["k_cache"]
    vc = data["v_cache"]
    kc = kc.view(kc.shape[0], kc.shape[1], 1, 128)
    vc = vc.view(vc.shape[0], vc.shape[1], 1, 128)
    if _HAS_FA3:
        ns, pack = hc
        window = cfg["window"]
        descale = {}
        if cfg["kv_scale"] != 1.0:
            descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, 1),
                           v_descale=data["v_scale"].reshape(1, 1).expand(batch, 1))
        o = _fa3(q=q8, k_cache=kc, v_cache=vc, page_table=data["page_table"],
                 cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                 softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                 window_size=(window - 1, 0) if window else (-1, -1),
                 scheduler_metadata=None, num_splits=ns, pack_gqa=pack, **descale)
        if isinstance(o, tuple):
            o = o[0]
    else:
        o = _attn_torch128(q8, data, kc, vc)
    qkv = data["qkv"]
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=qkv.device)
    _post_kernel[(tokens,)](o, qkv, out, qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, O128=True, num_warps=4)
    return out


# ------------------------------------------------------------------------------------------- dispatch


def _heuristic(cfg, pt_shape):
    """K1 config for shapes outside the tuned table."""
    batch, length = cfg["batch"], cfg["q_len"]
    hkv, page, window = cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    max_tok = pt_shape[1] * page
    span = min(max_tok, window) if window else max_tok
    hpc = 2 if (hkv % 2 == 0 and length == 1) else 1
    ng = hkv // hpc
    bn = 64
    per_req = max(1, (2 * NUM_SMS) // max(1, batch * ng))  # ~2 waves
    chunk = max(bn * 2, -(-span // per_req))
    chunk = -(-chunk // bn) * bn
    return (hpc, bn, chunk, 1, 4, 2 if window else 3, 0, 1, 1 if window else 0, 0)


def _shape_key(cfg):
    return (cfg["window"] > 0, cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"],
            cfg["page_size"])


_TABLE: dict = {}
_RR_TABLE: dict = {}  # RoPE mode per tuned shape (default 2)
FORCE = None  # local testing only: a choice used for every shape


_C1_TRUST = {"ok": True}  # cleared if any C1 config fails the in-sweep self-check


def _heuristic_c1(cfg, pt_shape):
    """C1 config for tp8 shapes outside the tuned table, from check ae957740b3a744d3's sweep.
    Decode, sliding: about one CTA per SM (winners: 128, 256 and 512 tokens at batch 1, 16, 32).
    Decode, full: the fewest waves of 2 CTAs per SM with about 5K-token chunks (winners: 5120 at batch 16 and
    32), sized from the longest length the page table holds so each request's partial last split still fits
    in the wave (a wave that spills a few CTAs cost 13% at batch 32).
    Verify (used only without FA3): about 2 CTAs per SM."""
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    max_tok = pt_shape[1] * page
    span = min(max_tok, window) if window else max_tok
    unit = 128 if length == 1 else 32
    work = batch * span
    if length > 1:
        chunk = max(2 * unit, -(-work // (2 * NUM_SMS)))
    elif window:
        chunk = max(unit, -(-work // NUM_SMS))
    else:
        slots = 2 * NUM_SMS
        waves = max(1, round(work / (slots * 5120)))
        room = waves * slots - batch
        chunk = max(unit, -(-work // room)) if room > 0 else span
    return (-(-chunk // unit) * unit, 3, 16)


# Attended span (page-table capacity, capped at the window) the table was tuned at: the scored contexts are
# 80000 (80001 rows at batch 1, 86001 with the agentic spread); other contexts take the heuristic.
_TUNED_SPAN = {True: 2048, False: 83000}


def _table_choice(cfg, pt_shape):
    c = _TABLE.get(_shape_key(cfg))
    if c is None:
        return None
    window = cfg["window"]
    max_tok = pt_shape[1] * cfg["page_size"]
    span = min(max_tok, window) if window else max_tok
    return c if 0.8 <= span / _TUNED_SPAN[window > 0] <= 1.25 else None


def _choice(cfg, pt_shape):
    c = FORCE if FORCE is not None else _table_choice(cfg, pt_shape)
    if c is None and cfg["q_len"] > 1 and _HAS_FA3:
        # verify outside the table: FA3 between the fused pre/post kernels won every measured verify shape
        # (C1's verify kernel is 1.7x slower than FA3 at batch 32, K1's 1.3x)
        c = ("hyb", (0, None))
    if c is None and _C1_TRUST["ok"] and _c1_ok(cfg) and _c1_module() is not None:
        c = ("c1", _heuristic_c1(cfg, pt_shape))
    if c is not None and c[0] == "h128" and not _h128_ok(cfg):
        c = ("hyb", c[1]) if _HAS_FA3 else None
    if c is None or (c[0] in ("hyb", "h128") and not _HAS_FA3 and FORCE is None) \
            or (c[0] == "c1" and (_c1_module() is None or not _c1_ok(cfg))):
        c = ("k1", _heuristic(cfg, pt_shape))
    return c


def kernel_fn(data):
    cfg = data["config"]
    c = _choice(cfg, data["page_table"].shape)
    RR["mode"] = _RR_TABLE.get(_shape_key(cfg), 2) if _table_choice(cfg, data["page_table"].shape) is not None else 2
    if c[0] == "hyb":
        return _run_hybrid(data, c[1])
    if c[0] == "h128":
        return _run_h128(data, c[1])
    if c[0] == "c1":
        return _run_c1(data, c[1])
    return _run_k1(data, c[1])


# ------------------------------------------------------------------- tuning (check runs only, untimed)


def _synth(batch, length, sliding, dev, seed=0, ctx=80000, page=1):
    """Synthetic inputs shaped like the scored cases (agentic +-7.5% lengths for batch > 1)."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    hq, hkv = 16, 2
    if batch == 1:
        seq = torch.full((1,), ctx, dtype=torch.int64, device=dev)
        longest = ctx
    else:
        u = torch.rand((batch,), generator=gen, device=dev)
        longest = math.ceil(ctx * 1.075)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
    max_pages = (longest + length + page - 1) // page
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    pages_per = ((seq + length + page - 1) // page).tolist()
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
    o = 0
    for b in range(batch):
        page_table[b, :pages_per[b]] = perm[o:o + pages_per[b]]
        o += pages_per[b]
    caches = []
    for _ in range(2):
        c = torch.empty((total, page, hkv, 64), dtype=FP8, device=dev)
        flat = c.view(-1, hkv * 64)
        for at in range(0, flat.shape[0], 1 << 20):
            n = min(1 << 20, flat.shape[0] - at)
            flat[at:at + n] = torch.randn((n, hkv * 64), generator=gen, device=dev).to(FP8)
        caches.append(c)
    qkv = torch.randn((batch, length, (2 * hq + 2 * hkv) * 64), generator=gen, device=dev)
    qkv[..., :hq * 64] *= 2
    qkv[..., hq * 64:(hq + hkv) * 64] *= 2
    qkv = qkv.to(torch.bfloat16)
    pos = seq[:, None] + torch.arange(length, device=dev)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    cache_seqlens = (seq + length).to(torch.int32)
    cu = torch.arange(0, batch * length + 1, length, dtype=torch.int32, device=dev)
    meta = None
    if not sliding and length == 1 and _HAS_FA3:
        try:
            from sgl_kernel.flash_attn import get_scheduler_metadata
            meta = get_scheduler_metadata(batch_size=batch, max_seqlen_q=1, max_seqlen_k=int(cache_seqlens.max()),
                                          num_heads=hq, num_heads_k=hkv, headdim=64, cache_seqlens=cache_seqlens,
                                          qkv_dtype=FP8, cu_seqlens_q=cu, page_size=page, causal=True, num_splits=0)
        except Exception as e:  # noqa: BLE001
            print(f"[tune] scheduler metadata failed: {type(e).__name__}: {str(e)[:80]}")
    one = torch.ones((), dtype=torch.float32, device=dev)
    return {"qkv": qkv, "positions": pos.reshape(-1), "cache_loc": cache_loc, "cache_seqlens": cache_seqlens,
            "cu_seqlens_q": cu, "scheduler_metadata": meta, "k_cache": caches[0], "v_cache": caches[1],
            "k_scale": one, "v_scale": one.clone(), "page_table": page_table, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": length, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": 64,
                       "page_size": page, "window": 2048 if sliding else 0,
                       "rope_theta": 500000.0 if sliding else 0.0, "qk_scale_factor": 5.4730064863875,
                       "sm_scale": 0.125, "kv_scale": 1.0}}


def _rms_t(x):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + RMS_EPS)


def _rope_t(x, pos, theta):
    inv = 1.0 / (theta ** (torch.arange(0, 64, 2, device=x.device).float() / 64))
    ang = pos.float()[..., None] * inv
    cos, sin = ang.cos().unsqueeze(-2), ang.sin().unsqueeze(-2)
    ev, od = x[..., 0::2], x[..., 1::2]
    return torch.stack([ev * cos - od * sin, ev * sin + od * cos], -1).flatten(-2)


def _self_check(data, out, bs, qf8=True):
    """FP32 torch attention with the same FP8-rounded queries, over requests bs, attending the new cache rows
    as the kernel stored them. Returns (output rel L2, new-key rel L2)."""
    cfg = data["config"]
    length, hq, hkv, page = cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    qkf = cfg["qk_scale_factor"]
    kf = data["k_cache"].view(-1, hkv, 64)
    vf = data["v_cache"].view(-1, hkv, 64)
    errs, kerrs = [], []
    for b in bs:
        x = data["qkv"][b]
        q = _rms_t(x[:, :hq * 64].reshape(length, hq, 64))
        k = _rms_t(x[:, hq * 64:(hq + hkv) * 64].reshape(length, hkv, 64))
        seq = int(data["seq_lens"][b])
        pos = seq + torch.arange(length, device=x.device)
        if cfg["rope_theta"]:
            q, k = _rope_t(q, pos, cfg["rope_theta"]), _rope_t(k, pos, cfg["rope_theta"])
        q = (q.to(FP8).float() if qf8 else q.half().float()) * qkf
        loc = data["cache_loc"][b * length:(b + 1) * length]
        k_st = kf[loc].float()
        kerrs.append(float((k_st - k.to(FP8).float()).norm() / k.norm()))
        t = torch.arange(seq + length, device=x.device)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        keys = kf[rows].float()
        vals = vf[rows].float()
        o = torch.empty((length, hq, 64), device=x.device)
        for j in range(length):
            p = seq + j
            lo = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            att = torch.einsum("kgd,tkd->kgt", q[j].view(hkv, hq // hkv, 64), keys[lo:p + 1]) * cfg["sm_scale"]
            o[j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, 64)
        ref = _rms_t(o) * torch.sigmoid(x[:, (hq + 2 * hkv) * 64:].float()).view(length, hq, 64)
        errs.append(float((out[b].float().view(length, hq, 64) - ref).norm() / ref.norm()))
    return max(errs), max(kerrs)


def _graph_time(fn, flush, reps=TUNE_REPS):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.sum()
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2]


@triton.jit(do_not_specialize=["chunk"])
def _gather_kernel(pt_ptr, kc_ptr, vc_ptr, seq_ptr, out_ptr, stride_pt, chunk,
                   ROWB: tl.constexpr, HKV: tl.constexpr, BLOCK_N: tl.constexpr, STAGES: tl.constexpr):
    """Calibration: page-table gather of K and V rows (ROWB bytes each), summed; the full-layer BW ceiling."""
    NG: tl.constexpr = (HKV * 64) // ROWB
    s = tl.program_id(0)
    bg = tl.program_id(1)
    b = bg // NG
    g = bg % NG
    seq = tl.load(seq_ptr + b)
    lo = s * chunk
    hi = tl.minimum(lo + chunk, seq)
    cols = g * ROWB + tl.arange(0, ROWB)
    offs = tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_N, ROWB], tl.float16)
    for start in tl.range(lo, hi, BLOCK_N, num_stages=STAGES):
        kp = start + offs
        ok = kp < hi
        row = tl.load(pt_ptr + b.to(tl.int64) * stride_pt + kp, mask=ok, other=0).to(tl.int64)
        off = row[:, None] * (HKV * 64) + cols[None, :]
        kt = tl.load(kc_ptr + off, mask=ok[:, None], other=0.0)
        vt = tl.load(vc_ptr + off, mask=ok[:, None], other=0.0)
        acc += kt.to(tl.float16) + vt.to(tl.float16)
    tl.store(out_ptr + bg * tl.num_programs(0) + s, tl.sum(tl.sum(acc.to(tl.float32), 1), 0))


def _sgl_replica():
    """SGLang's sequence (baseline.py), for calibration only."""
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
    from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate

    norm = FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=RMS_EPS)
    cache = {}

    def run(data):
        cfg = data["config"]
        batch, length = cfg["batch"], cfg["q_len"]
        hq, hkv, d = 16, 2, 64
        tokens = batch * length
        qkv = data["qkv"].view(tokens, -1)
        if cfg["rope_theta"]:
            cs = cache.get("cs")
            if cs is None:
                inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, d, 2, dtype=torch.float, device=qkv.device) / d))
                fr = torch.einsum("i,j -> ij", torch.arange(1 << 21, dtype=torch.float, device=qkv.device), inv)
                cs = cache["cs"] = torch.cat((fr.cos(), fr.sin()), dim=-1)
            q, k = norm(qkv, data["positions"], cs)
        else:
            q, k = norm(qkv)
        v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
        kc, vc = data["k_cache"], data["v_cache"]
        k = k.reshape(tokens, hkv * d)
        store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                    kc.view(-1, hkv * d).view(torch.uint8), vc.view(-1, hkv * d).view(torch.uint8),
                    data["cache_loc"], reserved_skip_index=-1)
        window = cfg["window"]
        out = _fa3(q=q.view(tokens, hq, d).to(FP8), k_cache=kc, v_cache=vc, page_table=data["page_table"],
                   cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                   softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                   window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"])
        if isinstance(out, tuple):
            out = out[0]
        gate = qkv[:, (hq + 2 * hkv) * d:]
        o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                          has_norm=True)
        return o.view(batch, length, hq * d)

    return run


def _fmt(c):
    if c[0] == "h128":
        return f"h128/ns{c[1][0]}/p{c[1][1]}"
    if c[0] == "c1":
        return f"c1/c{c[1][0]}/st{c[1][1]}/g{c[1][2]}" + (f"/k{c[1][3]}" if len(c[1]) > 3 else "")
    if c[0] == "hyb":
        return f"hyb/ns{c[1][0]}/p{c[1][1]}"
    if c[0] != "k1":
        return c[0]
    hpc, bn, ns, cm, nw, st, pv8, nf, pl, gs = c[1]
    return (f"h{hpc}/b{bn}/{'c' if cm else 's'}{ns}/w{nw}/st{st}{'/pv8' if pv8 else ''}{'/nf' if nf else ''}"
            f"{'/pl' if pl else ''}{f'/g{gs}' if gs else ''}")


def _chunk_for(span, batch, ng, ctas, bn):
    per = max(1, round(ctas / (batch * ng)))
    c = -(-span // per)
    return max(bn, -(-c // bn) * bn)


STAGE1_CHUNKS = {
    # (sliding, L): {batch: chunks}; HPC=2 on decode (one CTA per request and split), HPC=1 on verify (two)
    (True, 1): {1: (32, 64, 128, 256), 16: (128, 256, 512, 1024), 32: (256, 512, 1024, 2048)},
    (True, 8): {1: (64, 128, 256, 512), 16: (256, 512, 1024, 2048), 32: (512, 1024, 2048)},
    (False, 1): {1: (320, 640, 1280, 2560), 16: (2560, 5120, 10240, 20480), 32: (5120, 10240, 20480, 40960)},
    (False, 8): {1: (640, 1280, 2560, 5120), 16: (5120, 10240, 20480), 32: (10240, 20480, 40960)},
}


def _stage1(sliding, batch, length):
    hpc = 2 if length == 1 else 1
    st = 2 if sliding else 3
    nf = 1 if sliding else 0
    pl = 1 if sliding else 0
    chunks = STAGE1_CHUNKS[(sliding, 1 if length == 1 else 8)].get(batch)
    if chunks is None:
        chunks = (_heuristic({"batch": batch, "q_len": length, "num_kv_heads": 2, "page_size": 1,
                              "window": 2048 if sliding else 0}, (batch, 80000 + length))[2],)
    return [("k1", (hpc, 32 if c < 64 else 64, c, 1, 4, st, 0, nf, pl, 0)) for c in chunks]


def _stage2(best, sliding, length):
    hpc, bn, ns, cm, nw, st, pv8, nf, pl, gs = best[1]
    v = []
    for bn2 in (32, 128):
        if bn2 <= ns or not cm:
            v.append((hpc, bn2, max(ns, bn2), cm, nw if bn2 < 128 else 8, st, pv8, nf, pl, gs))
    for st2 in (st - 1, st + 1):
        if 1 <= st2 <= 4:
            v.append((hpc, bn, ns, cm, nw, st2, pv8, nf, pl, gs))
    v.append((hpc, bn, ns, cm, 8 if nw == 4 else 4, st, pv8, nf, pl, gs))
    v.append((hpc, bn, ns, cm, nw, st, pv8, 1 - nf, pl, gs))
    v.append((hpc, bn, ns, cm, nw, st, pv8, nf, 1 - pl, gs))
    v.append((3 - hpc, bn, ns, cm, 8 if (3 - hpc == 2 and length > 1) else 4, st, pv8, nf, pl, gs))
    v.append((hpc, bn, ns, cm, nw, st, pv8, nf, pl, 4))
    v.append((hpc, bn, ns, cm, nw, st, pv8, nf, pl, 64))
    if length > 1 and not sliding:
        v.append((hpc, bn, ns, cm, nw, st, 1, nf, pl, gs))
    return [("k1", x) for x in v]


C1_CHUNKS = {
    # tokens per CTA; decode CTAs run 4 independent warp streams (32-token tiles), verify CTAs share tiles
    (True, 1): {1: (32, 64, 128), 16: (128, 256, 512), 32: (256, 512, 1024)},
    (True, 8): {1: (32, 64, 128, 256, 512), 16: (128, 256, 512, 1024), 32: (256, 512, 1024, 2048)},
    (False, 1): {1: (384, 640, 1280), 16: (2560, 3840, 5120, 7680), 32: (3840, 5120, 7680)},
    (False, 8): {1: (320, 640, 1280, 2560, 5120), 16: (2560, 5120, 10240, 20480), 32: (5120, 10240, 20480, 40960)},
}
# token-parallel verify (C1 kern 2): tokens per CTA
DECV_CHUNKS = {
    (True, 8): {1: (64, 128, 256), 16: (256, 512, 1024), 32: (512, 1024, 2048)},
    (False, 8): {1: (1280, 2560), 16: (10240,), 32: (20480,)},
}
# FA3 num_splits for the hdim-128 view (0 = FA3's own heuristic)
H128_SPLITS = {
    (True, 8): {1: (0, 4, 8, 16), 16: (0, 2, 4), 32: (0, 1, 2)},
    (False, 1): {1: (0, 64, 128), 16: (0, 8, 16), 32: (0, 4, 8)},
    (False, 8): {1: (0, 32, 64, 128), 16: (0, 4, 8, 16), 32: (0, 2, 4, 8)},
}
# check-2 winners (ae957740b3a744d3), kept as baselines
CHECK2 = {
    (True, 1, 1): ("k1", (1, 32, 32, 1, 8, 2, 0, 1, 1, 0)), (False, 1, 1): ("k1", (2, 64, 320, 1, 4, 3, 0, 0, 0, 0)),
    (True, 16, 1): ("k1", (1, 64, 128, 1, 4, 2, 0, 1, 0, 0)), (False, 16, 1): ("c1", (5120, 3, 8)),
    (True, 32, 1): ("c1", (512, 3, 16)), (False, 32, 1): ("c1", (5120, 3, 32)),
    (True, 1, 8): ("hyb", (0, None)), (False, 1, 8): ("hyb", (64, None)), (True, 16, 8): ("hyb", (0, None)),
    (False, 16, 8): ("hyb", (4, None)), (True, 32, 8): ("hyb", (0, None)), (False, 32, 8): ("hyb", (0, None)),
}


def _tune(budget=TUNE_BUDGET_S, shapes=None, verbose=False):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines, bad, table = [], [], {}
    tiny = torch.zeros(1, device=dev)
    cal = [f"empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"]
    c1_ok = _c1_module() is not None
    cal.append(f"c1={'ok' if c1_ok else 'FAIL ' + str(_C1['err'])[:200]} t={time.time() - t0:.0f}s")
    if shapes is None:
        shapes = [(s, b, l) for b in (1, 16, 32) for l in (1, 8) for s in (True, False)]
    for si, (sliding, batch, length) in enumerate(shapes):
        if time.time() - t0 > budget:
            lines.append(f"[skip] {'slide' if sliding else 'full'} B{batch} L{length}: budget")
            continue
        data = _synth(batch, length, sliding, dev, seed=11 + si)
        bs = sorted({0, batch - 1})
        res = []
        info = []
        if not sliding and batch == 32 and length == 1:
            nbytes = 2 * int(data["seq_lens"].sum()) * 128
            try:
                ch = _chunk_for(80000, batch, 1, 528, 64)
                g0 = -(-data["page_table"].shape[1] // ch)
                o = torch.empty(g0 * batch, device=dev)
                fn = (lambda: _gather_kernel[(g0, batch)](
                    data["page_table"], data["k_cache"], data["v_cache"], data["seq_lens"], o,
                    data["page_table"].stride(0), ch, ROWB=128, HKV=2, BLOCK_N=64, STAGES=3, num_warps=4))
                t = _graph_time(fn, flush)
                cal.append(f"gather128B/st3={t:.1f}us({nbytes / t / 1e6:.2f}TB/s)")
            except Exception as e:  # noqa: BLE001
                cal.append(f"gather-fail:{type(e).__name__}:{str(e)[:60]}")

        def trial(c):
            if any(r[1] == c and r[3] == RR["mode"] for r in res):
                return None
            try:
                if c[0] == "hyb":
                    fn = lambda: _run_hybrid(data, c[1])  # noqa: E731
                elif c[0] == "h128":
                    fn = lambda: _run_h128(data, c[1])  # noqa: E731
                elif c[0] == "c1":
                    fn = lambda: _run_c1(data, c[1])  # noqa: E731
                else:
                    fn = lambda: _run_k1(data, c[1])  # noqa: E731
                out = fn()
                torch.cuda.synchronize()
                # C1's f16 verify kernel (vf, kern 1) keeps q in f16: check it against an f16-q reference
                vf = c[0] == "c1" and length > 1 and (c[1][3] if len(c[1]) > 3 else 1) == 1
                err, kerr = _self_check(data, out, bs, qf8=not vf)
                lim = 0.06 if c[0] in ("hyb", "h128") or (c[0] == "k1" and c[1][6]) else 0.03
                if not (err < lim and kerr < 0.1):
                    bad.append(f"BAD {_fmt(c)} B{batch}L{length}{'s' if sliding else 'f'} err={err:.3g}/{kerr:.3g}")
                    if c[0] == "c1":
                        _C1_TRUST["ok"] = False
                    return None
                t = _graph_time(fn, flush)
                res.append((t, c, err, RR["mode"]))
                return t
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR {_fmt(c)} B{batch}L{length}: {type(e).__name__}: {str(e)[:100]}")
                return None

        base = CHECK2.get((sliding, batch, length))
        if base is not None and (base[0] != "hyb" or _HAS_FA3):
            trial(base)
        if _HAS_FA3 and (length > 1 or not sliding):
            for ns in H128_SPLITS[(sliding, 1 if length == 1 else 8)][batch]:
                trial(("h128", (ns, None)))
            if length > 1:
                trial(("hyb", (0, None)))
        if c1_ok:
            kern = 1 if length > 1 else 0
            st0 = 4 if length > 1 else 3
            for ch in C1_CHUNKS[(sliding, 1 if length == 1 else 8)][batch]:
                trial(("c1", (ch, st0, 16, kern)))
            c1s = sorted((r for r in res if r[1][0] == "c1" and len(r[1][1]) > 3), key=lambda r: r[0])
            if c1s and time.time() - t0 < budget:
                ch, st, gs, kern = c1s[0][1][1]
                sts = (2, 4) if length == 1 else (3, 6)
                for v in ((ch, sts[0], gs, kern), (ch, sts[1], gs, kern), (ch, st, 4, kern), (ch, st, 8, kern),
                          (ch, st, 32, kern)):
                    trial(("c1", v))
                c1s = sorted((r for r in res if r[1][0] == "c1" and len(r[1][1]) > 3), key=lambda r: r[0])
                ch, st, gs, kern = c1s[0][1][1]
                for f in (0.75, 1.5):  # a finer chunk step around the winner
                    trial(("c1", (max(32, int(ch * f) // 32 * 32), st, gs, kern)))
        if c1_ok and length > 1 and time.time() - t0 < budget:
            # verify as L decode problems (dec_kernel<VER>), C1 kern 2
            for ch in DECV_CHUNKS[(sliding, 8)][batch]:
                trial(("c1", (ch, 3, 16, 2)))
            dv = sorted((r for r in res if r[1][0] == "c1" and len(r[1][1]) > 3 and r[1][1][3] == 2),
                        key=lambda r: r[0])
            if dv:
                ch = dv[0][1][1][0]
                for v in ((ch, 2, 16, 2), (ch, 3, 4, 2), (ch, 3, 32, 2)):
                    trial(("c1", v))
        res.sort(key=lambda r: r[0])
        rr_note = ""
        if sliding and res and time.time() - t0 < budget:
            # RoPE A/B: the best configs again with plain fp32 sin/cos (mode 1)
            top = []
            for r in res:
                if r[1] not in top:
                    top.append(r[1])
            RR["mode"] = 1
            try:
                for c in top[:3]:
                    trial(c)
            finally:
                RR["mode"] = 2
            res.sort(key=lambda r: r[0])
            rr_note = " rr1:" + ",".join(f"{_fmt(r[1])}={r[0]:.2f}" for r in res if r[3] == 1)
        if res:
            table[(sliding, batch, length, 16, 2, 1)] = res[0][1]
            _RR_TABLE[(sliding, batch, length, 16, 2, 1)] = res[0][3]
        kvb = int(data["seq_lens"].clamp(max=2047 if sliding else 1 << 30).sum()) * 256
        if res:
            info.append(f"bw={kvb / res[0][0] / 1e6:.2f}TB/s")
        bt = next((t for t, c, e, m in res if c == base and m == 2), float("nan"))
        lines.append(f"{'slide' if sliding else 'full '} B{batch:<2} L{length} | check2-choice {bt:.2f} {' '.join(info)}"
                     f" | n={len(res)} | " + " ".join(f"{t:.2f}:{_fmt(c)}{'/rr1' if m == 1 else ''}:{e:.3f}"
                                                      for t, c, e, m in res[:7]) + rr_note)
        del data
        torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"[tune] {time.time() - t0:.1f}s torch {torch.__version__} triton {triton.__version__} fa3={_HAS_FA3} "
          f"{torch.cuda.get_device_name()}", flush=True)
    print("[cal] " + " ".join(cal), flush=True)
    print("\n".join(lines), flush=True)
    print(f"[tune] {len(bad)} rejected: " + " | ".join(bad[:12]) + f" | c1 trusted={_C1_TRUST['ok']}", flush=True)
    if not _C1_TRUST["ok"]:
        table = {k: v for k, v in table.items() if v[0] != "c1"}
    return table


def _init():
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    _inv_freq(_dev_state(dev), 500000.0, dev)
    if torch.cuda.get_device_capability(dev) >= (8, 9):
        _c1_module()  # build (or load) the CUDA kernels now, never inside a timed or captured call
    if TUNE and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _TABLE.update(_tune())
        except Exception as e:  # noqa: BLE001
            print(f"[tune] failed: {type(e).__name__}: {e}", flush=True)
    print("[table] " + "; ".join(f"{'s' if k[0] else 'f'}B{k[1]}L{k[2]}:{_fmt(c)}" for k, c in sorted(_TABLE.items())),
          flush=True)
    print("[rr] " + "; ".join(f"{'s' if k[0] else 'f'}B{k[1]}L{k[2]}:{m}" for k, m in sorted(_RR_TABLE.items())), flush=True)


try:
    _init()
except Exception as _e:  # noqa: BLE001
    print(f"[init] {type(_e).__name__}: {_e}", flush=True)
# ---------------------------------------------------------------------------------- H200 LAB (check only)
# Phase timing of C1's decode and verify kernels: an instrumented copy of the C1 source (thread 0 of each CTA
# writes %globaltimer and clock64 at phase boundaries into a device buffer). Synthetic inputs only; nothing
# here is used by kernel_fn. Appended to a check candidate; never part of a submission.
LAB = True

_PROF_HDR = r'''
__device__ unsigned long long* g_prof = nullptr;
#define PROF(i)                                                                                     \
  do {                                                                                              \
    if (threadIdx.x == 0 && g_prof != nullptr) {                                                    \
      unsigned long long gt_;                                                                       \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt_)::"memory");                             \
      const long long ck_ = clock64();                                                              \
      const size_t o_ = ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 32 + 2 * (i);               \
      g_prof[o_] = gt_;                                                                             \
      g_prof[o_ + 1] = (unsigned long long)ck_;                                                     \
    }                                                                                               \
  } while (0)
'''

_PROF_SUBS = [
    # dec_kernel
    ("  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw = make_uint4(0, 0, 0, 0);",
     "  PROF(0);\n  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw = make_uint4(0, 0, 0, 0);"),
    ("  if (s_id >= nsp) return;\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int sub",
     "  if (s_id >= nsp) return;\n  PROF(1);\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int sub"),
    ("    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);\n  }\n",
     "    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);\n  }\n  PROF(2);\n"),
    ("  __syncthreads();\n  uint32_t aq[4][4];", "  __syncthreads();\n  PROF(3);\n  uint32_t aq[4][4];"),
    ("    cp_wait<ST - 2>();\n    __syncwarp();\n", "    cp_wait<ST - 2>();\n    __syncwarp();\n    if (i == 0) PROF(4);\n"),
    ("  cp_wait<0>();\n  if (has_new && warp == NW - 1) dec_tile",
     "  cp_wait<0>();\n  PROF(5);\n  if (has_new && warp == NW - 1) dec_tile"),
    ("  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);",
     "  PROF(6);\n  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);"),
    # vf_kernel
    ("  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw[4];",
     "  PROF(0);\n  const int seq = __ldg(p.seq + b);\n  float ifr[4];\n  load_invf(p, tid & 7, ifr);\n  uint4 qraw[4];"),
    ("  if (s_id >= nsp) return;\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;\n  const int* ptr = p.pt + (size_t)b * p.stride_pt;\n  const int mytok",
     "  if (s_id >= nsp) return;\n  PROF(1);\n  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);\n  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;\n  const int* ptr = p.pt + (size_t)b * p.stride_pt;\n  const int mytok"),
    ("    *reinterpret_cast<uint4*>(q16 + pr * 128 + 16 * (tid & 7)) = h;\n  }\n",
     "    *reinterpret_cast<uint4*>(q16 + pr * 128 + 16 * (tid & 7)) = h;\n  }\n  PROF(2);\n"),
    ("    if ((pr >> 2) < L) new_kv8<false>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);\n  }\n",
     "    if ((pr >> 2) < L) new_kv8<false>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);\n  }\n  PROF(3);\n"),
    ("    __syncthreads();  // tile i landed; every warp is done with the f16 tiles and with stage (i-1) % ST\n",
     "    __syncthreads();  // tile i landed; every warp is done with the f16 tiles and with stage (i-1) % ST\n    if (i == 0) PROF(4);\n"),
    ("  cp_wait<0>();\n  if (has_new) {\n    __syncthreads();\n    cvt_tile(smem_u32(nk)",
     "  cp_wait<0>();\n  PROF(5);\n  if (has_new) {\n    __syncthreads();\n    cvt_tile(smem_u32(nk)"),
    ("  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);",
     "  PROF(6);\n  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);"),
    # finish (both kernels)
    ("    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    return;\n  }\n  {  // this split's partial",
     "    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    PROF(9);\n    return;\n  }\n  {  // this split's partial"),
    ("  if (tid == 0) *sflag = atomicAdd(cb + 1 + grp, 1);\n  __syncthreads();\n",
     "  if (tid == 0) *sflag = atomicAdd(cb + 1 + grp, 1);\n  __syncthreads();\n  PROF(7);\n"),
    ("  if (tid == 0) cb[1 + grp] = 0;\n  if (ngrp == 1) {\n    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    return;\n  }\n",
     "  PROF(8);\n  if (tid == 0) cb[1 + grp] = 0;\n  if (ngrp == 1) {\n    epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n    PROF(9);\n    return;\n  }\n"),
    ("  if (tid == 0) *sflag = atomicAdd(cb, 1);\n  __syncthreads();\n",
     "  if (tid == 0) *sflag = atomicAdd(cb, 1);\n  __syncthreads();\n  PROF(10);\n"),
    ("  merge_rows<ND, R>(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);\n  if (tid == 0) cb[0] = 0;\n  epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n",
     "  merge_rows<ND, R>(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);\n  PROF(11);\n  if (tid == 0) cb[0] = 0;\n  epilogue<ND>(p, tk, qh, d0, o, vsc, live);\n  PROF(12);\n"),
]

_PROF_SET = r'''
void prof_set(at::Tensor buf) {
  unsigned long long* ptr = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
  cudaMemcpyToSymbol(c1::g_prof, &ptr, sizeof(ptr));
}
'''


def _prof_source():
    src = _C1_CU
    missing = []
    for a, b in _PROF_SUBS:
        if src.count(a) == 0:
            missing.append(a[:50].replace("\n", " "))
            continue
        src = src.replace(a, b)
    ns = "namespace c1 {"
    assert src.count(ns) >= 1, "no namespace"
    src = src.replace(ns, ns + _PROF_HDR, 1)
    return src + _PROF_SET, missing


_PROF_MOD = {"mod": None}


def _prof_module():
    if _PROF_MOD["mod"] is None:
        import hashlib

        from torch.utils.cpp_extension import load_inline

        src, missing = _prof_source()
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}"
        tag = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
        t0 = time.time()
        _PROF_MOD["mod"] = load_inline(
            name=f"ad_c1prof_{tag}", cpp_sources=[_C1_DECL, "void prof_set(at::Tensor buf);"], cuda_sources=src,
            functions=["c1_launch", "prof_set"], extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            verbose=False)
        _PROF_MOD["missing"] = missing
        print(f"LAB prof build {time.time() - t0:.1f}s missing_anchors={len(missing)} {missing[:3]}", flush=True)
    return _PROF_MOD["mod"]


def _prof_run(data, cc, flush, reps=7, clk_ghz=1.98):
    """Run C1 config cc eagerly (cold L2) with the instrumented module; per phase: median and max over CTAs of
    the time since the CTA's own start (clock64), plus CTA start skew and kernel span (globaltimer)."""
    mod = _prof_module()
    real = _C1["mod"]
    cfg = data["config"]
    batch, page, window = cfg["batch"], cfg["page_size"], cfg["window"]
    pt = data["page_table"]
    max_tok = pt.shape[1] * page
    span = min(max_tok, window) if window else max_tok
    chunk = -(-max(cc[0], -(-span // MAX_SPLITS)) // 32) * 32
    grid0 = max(1, -(-span // chunk))
    buf = torch.zeros(grid0 * batch * 32, dtype=torch.int64, device=data["qkv"].device)
    rows = []
    try:
        _C1["mod"] = mod
        for r in range(reps):
            buf.zero_()
            mod.prof_set(buf)
            flush.neg_()
            _run_c1(data, cc)
            torch.cuda.synchronize()
            rows.append(buf.view(grid0 * batch, 16, 2).cpu())
    finally:
        _C1["mod"] = real
        mod.prof_set(torch.empty(0, dtype=torch.int64, device=data["qkv"].device))
        torch.cuda.synchronize()
    out = {}
    import statistics as _st
    per = {i: [] for i in range(1, 13)}
    skew, spans = [], []
    for P in rows[2:]:  # drop warm-up
        gt = P[:, :, 0].double()
        ck = P[:, :, 1].double()
        live = gt[:, 0] > 0
        if not bool(live.any()):
            continue
        g0 = gt[live, 0]
        skew.append(float(g0.max() - g0.min()))
        endv = gt[live].max()
        spans.append(float(endv - g0.min()))
        for i in range(1, 13):
            m = live & (gt[:, i] > 0)
            if m.any():
                d = (ck[m, i] - ck[m, 0]) / clk_ghz
                per[i].append((float(d.median()), float(d.max()), int(m.sum())))
    out["skew"] = _st.median(skew) if skew else float("nan")
    out["span"] = _st.median(spans) if spans else float("nan")
    out["ph"] = {i: (_st.median(x[0] for x in v), _st.median(x[1] for x in v), v[0][2]) for i, v in per.items() if v}
    return out


def _lab_prof(budget=60.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.float32, device=dev)
    try:
        _prof_module()
    except Exception as e:  # noqa: BLE001
        print(f"LAB prof build failed {type(e).__name__}: {str(e)[-300:]}", flush=True)
        return
    names = {1: "seq", 2: "qn", 3: "sync", 4: "kv0", 5: "loop", 6: "wmrg", 7: "atom", 8: "mrg1", 9: "epi1",
             10: "atom2", 11: "mrg2", 12: "epi2"}
    cases = [(True, 1, 1, (32, 3, 16)), (True, 1, 1, (64, 3, 16)), (True, 1, 1, (128, 2, 16)),
             (True, 1, 1, (128, 2, 4)), (True, 16, 1, (256, 2, 16)), (True, 32, 1, (512, 3, 16)),
             (False, 1, 1, (640, 3, 16)), (True, 1, 8, (128, 3, 16, 2)), (True, 16, 8, (512, 3, 16, 2)),
             (True, 1, 8, (64, 4, 16, 1)), (True, 1, 8, (256, 4, 16, 1)),
             (True, 16, 8, (256, 4, 16, 1)), (False, 16, 8, (5120, 4, 16, 1))]
    cur = None
    for sliding, batch, length, cc in cases:
        if time.time() - t0 > budget:
            print("LAB prof budget stop", flush=True)
            break
        try:
            if cur is None or cur[0] != (sliding, batch, length):
                cur = ((sliding, batch, length), _synth(batch, length, sliding, dev, seed=77))
            data = cur[1]
            ev = _graph_time(lambda: _run_c1(data, cc), flush)
            r = _prof_run(data, cc, flush)
            ph = " ".join(f"{names[i]}={v[0] / 1e3:.2f}/{v[1] / 1e3:.2f}" + (f"x{v[2]}" if i >= 7 else "")
                          for i, v in sorted(r["ph"].items()))
            print(f"LAB prof {'s' if sliding else 'f'}B{batch}L{length} {_fmt(('c1', cc))} ev={ev:.2f} "
                  f"skew={r['skew'] / 1e3:.2f} span={r['span'] / 1e3:.2f} | {ph}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"LAB prof ERR {sliding} B{batch} L{length} {cc}: {type(e).__name__}: {str(e)[:150]}", flush=True)
        torch.cuda.synchronize()
    del cur, flush
    torch.cuda.empty_cache()
    print(f"LAB prof done {time.time() - t0:.1f}s", flush=True)


if LAB and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab_prof()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB prof failed {type(_e).__name__}: {_e}", flush=True)
    torch.cuda.synchronize()
