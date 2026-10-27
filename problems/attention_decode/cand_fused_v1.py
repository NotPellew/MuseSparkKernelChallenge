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
A hybrid path (fused pre-kernel + FA3 + fused norm-gate post-kernel) is kept for shapes where FA3 wins.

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
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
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
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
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
        HQ=hq, HKV=hkv, L=length, PAGE=page, WINDOW=window, ROPE=bool(cfg["rope_theta"]), HPC=hpc,
        BLOCK_N=bn, L_PAD=l_pad, NEW_PAD=max(16, _next_p2(length)),
        CHUNK_MODE=bool(chunk_mode), STAGES=stages, PV_FP8=bool(pv8), NEW_FIRST=bool(new_first),
        COMB_CH=comb, PEEL=bool(peel), GATE_PF=True, GS=gs, num_warps=nw,
    )
    return out


# ------------------------------------------------------------------------------ hybrid: pre + FA3 + post


@triton.jit
def _pre_kernel(qkv_ptr, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, ksc_ptr, vsc_ptr, invf_ptr, stride_tok, eps,
                HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, HP2: tl.constexpr):
    """One token: q/k RMSNorm (+RoPE), q -> FP8 E4M3, k/v -> FP8 cache rows (SGLang's 5 pre-attention launches)."""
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
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
        xn = tl.where((d % 2) == 0, xn * cs - xp * sn, xp * sn + xn * cs)
    tl.store(q8_ptr + t * (HQ * 64) + h * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
    loc = tl.load(loc_ptr + t)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    tl.store(kc_ptr + loc * (HKV * 64) + (h - HQ) * 64 + d, (xn / ksc).to(tl.float8e4nv), mask=is_k & valid)
    tl.store(vc_ptr + loc * (HKV * 64) + (h - HQ - HKV) * 64 + d, (x / vsc).to(tl.float8e4nv), mask=is_v)


@triton.jit
def _post_kernel(o_ptr, qkv_ptr, out_ptr, stride_tok, eps, HQ: tl.constexpr, HKV: tl.constexpr):
    """One token: per-head RMSNorm(attention) x sigmoid(gate) -> bf16."""
    t = tl.program_id(0)
    h = tl.arange(0, HQ)[:, None]
    d = tl.arange(0, 64)[None, :]
    o = tl.load(o_ptr + t * (HQ * 64) + h * 64 + d).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(o * o, 1) / 64 + eps)
    gate = tl.load(qkv_ptr + t * stride_tok + (HQ + 2 * HKV) * 64 + h * 64 + d).to(tl.float32)
    tl.store(out_ptr + t * (HQ * 64) + h * 64 + d, (o * rstd[:, None] / (1.0 + tl.exp(-gate))).to(tl.bfloat16))


def _pre(data):
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel[(tokens,)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                           data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                           qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                           HP2=_next_p2(hq + 2 * hkv), num_warps=4)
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
    _post_kernel[(tokens,)](o, qkv, out, qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, num_warps=4)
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
FORCE = None  # local testing only: a choice used for every shape


def _choice(cfg, pt_shape):
    if FORCE is not None:
        return FORCE
    c = _TABLE.get(_shape_key(cfg))
    if c is None or (c[0] == "hyb" and not _HAS_FA3):
        c = ("k1", _heuristic(cfg, pt_shape))
    return c


def kernel_fn(data):
    c = _choice(data["config"], data["page_table"].shape)
    if c[0] == "hyb":
        return _run_hybrid(data, c[1])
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


def _self_check(data, out, bs):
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
        q = q.to(FP8).float() * qkf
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


def _tune(budget=TUNE_BUDGET_S, shapes=None, verbose=False):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    lines, bad, table = [], [], {}
    tiny = torch.zeros(1, device=dev)
    cal = [f"empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"]
    sgl = None
    if _HAS_FA3:
        try:
            sgl = _sgl_replica()
        except Exception as e:  # noqa: BLE001
            cal.append(f"sgl-import-fail:{type(e).__name__}")
    if shapes is None:
        shapes = [(s, b, l) for b in (1, 16, 32) for l in (1, 8) for s in (True, False)]
    for si, (sliding, batch, length) in enumerate(shapes):
        if time.time() - t0 > budget:
            lines.append(f"[skip] {'slide' if sliding else 'full'} B{batch} L{length}: budget")
            continue
        data = _synth(batch, length, sliding, dev, seed=11 + si)
        cfg = data["config"]
        bs = sorted({0, batch - 1})
        res = []
        info = []
        if not sliding and batch == 32 and length == 1:
            # gather ceiling on this pool: K+V rows via the page table, no math
            nbytes = 2 * int(data["seq_lens"].sum()) * 128
            for rowb, stg in ((128, 3), (64, 3), (128, 1)):
                try:
                    ng = 128 // rowb
                    ch = _chunk_for(80000, batch, ng, 528, 64)
                    g0 = -(-data["page_table"].shape[1] // ch)
                    o = torch.empty(g0 * batch * ng, device=dev)
                    fn = (lambda rowb=rowb, stg=stg, ch=ch, g0=g0, o=o, ng=ng: _gather_kernel[(g0, batch * ng)](
                        data["page_table"], data["k_cache"], data["v_cache"], data["seq_lens"], o,
                        data["page_table"].stride(0), ch, ROWB=rowb, HKV=2, BLOCK_N=64, STAGES=stg, num_warps=4))
                    t = _graph_time(fn, flush)
                    cal.append(f"gather{rowb}B/st{stg}={t:.1f}us({nbytes / t / 1e6:.2f}TB/s)")
                except Exception as e:  # noqa: BLE001
                    cal.append(f"gather{rowb}-fail:{type(e).__name__}:{str(e)[:60]}")
        if sgl is not None:
            try:
                info.append(f"sgl={_graph_time(lambda: sgl(data), flush):.2f}")
                q8 = _pre(data)
                win = cfg["window"]
                fa = (lambda: _fa3(q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"],
                                   page_table=data["page_table"], cache_seqlens=data["cache_seqlens"],
                                   cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
                                   softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
                                   window_size=(win - 1, 0) if win else (-1, -1),
                                   scheduler_metadata=data["scheduler_metadata"]))
                info.append(f"fa3={_graph_time(fa, flush):.2f}")
            except Exception as e:  # noqa: BLE001
                info.append(f"sgl-fail:{type(e).__name__}:{str(e)[:60]}")

        def trial(c):
            try:
                fn = (lambda: _run_hybrid(data, c[1])) if c[0] == "hyb" else (lambda: _run_k1(data, c[1]))
                out = fn()
                torch.cuda.synchronize()
                err, kerr = _self_check(data, out, bs)
                lim = 0.06 if (c[0] == "k1" and c[1][6]) else 0.03
                if c[0] == "hyb":
                    lim = 0.06
                if not (err < lim and kerr < 0.1):
                    bad.append(f"BAD {_fmt(c)} B{batch}L{length}{'s' if sliding else 'f'} err={err:.3g}/{kerr:.3g}")
                    return None
                t = _graph_time(fn, flush)
                res.append((t, c, err))
                return t
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR {_fmt(c)} B{batch}L{length}: {type(e).__name__}: {str(e)[:100]}")
                return None

        if _HAS_FA3:
            hy = [(0, None)]
            if not sliding:
                hy += [(n, None) for n in ((16, 64) if batch == 1 else (4, 8))]
            for h in hy:
                trial(("hyb", h))
        for c in _stage1(sliding, batch, length):
            trial(c)
        k1s = sorted((r for r in res if r[1][0] == "k1"), key=lambda r: r[0])
        if k1s and time.time() - t0 < budget:
            best = k1s[0]
            gains = []
            for c in _stage2(best[1], sliding, length):
                if any(r[1] == c for r in res):
                    continue
                t = trial(c)
                if t is not None and t < best[0] * 0.98:
                    gains.append((t, c))
            gains.sort(key=lambda g: g[0])
            if len(gains) >= 2:
                # combine the two best single-knob changes
                a, b = gains[0][1][1], gains[1][1][1]
                base = best[1][1]
                comb = tuple(b[i] if b[i] != base[i] else a[i] for i in range(len(base)))
                if comb not in (a, b):
                    trial(("k1", comb))
        res.sort(key=lambda r: r[0])
        if res:
            table[(sliding, batch, length, 16, 2, 1)] = res[0][1]
        hyb = min((r for r in res if r[1][0] == "hyb"), default=None, key=lambda r: r[0])
        kvb = int(data["seq_lens"].clamp(max=2047 if sliding else 1 << 30).sum()) * 256
        if res:
            info.append(f"bw={kvb / res[0][0] / 1e6:.2f}TB/s")
        lines.append(f"{'slide' if sliding else 'full '} B{batch:<2} L{length} | {' '.join(info)}"
                     f"{f' hyb={hyb[0]:.2f}({_fmt(hyb[1])})' if hyb else ''} | n={len(res)} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}:{e:.3f}" for t, c, e in res[:6]))
        del data
        torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"[tune] {time.time() - t0:.1f}s torch {torch.__version__} triton {triton.__version__} fa3={_HAS_FA3} "
          f"{torch.cuda.get_device_name()}", flush=True)
    print("[cal] " + " ".join(cal), flush=True)
    print("\n".join(lines), flush=True)
    print(f"[tune] {len(bad)} rejected: " + " | ".join(bad[:12]), flush=True)
    return table


def _init():
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    _inv_freq(_dev_state(dev), 500000.0, dev)
    if TUNE and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _TABLE.update(_tune())
        except Exception as e:  # noqa: BLE001
            print(f"[tune] failed: {type(e).__name__}: {e}", flush=True)
    print("[table] " + "; ".join(f"{'s' if k[0] else 'f'}B{k[1]}L{k[2]}:{_fmt(c)}" for k, c in sorted(_TABLE.items())),
          flush=True)


try:
    _init()
except Exception as _e:  # noqa: BLE001
    print(f"[init] {type(_e).__name__}: {_e}", flush=True)
