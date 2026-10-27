# okc: problem=muse_attention_decode
# r12 LAB-4 (R12-3) CHECK FILE (never submit): cand_r12_frozen_b.py + import-time SW (swap-AB decode tile) + PW (PDL pre -> WV9) lab
# r12 frozen (r12/mk_r12frozen.py --push-b1 --pipe f1=2,0,8,66,1,1 over cand_r11_frozen_b.py md5 bdb24acd)
"""Fused gated attention decode: one Triton kernel per call (K1).

Per CTA (split s, request b, group g of HPC kv heads):
  q rows of the group (L tokens x 8*HPC heads): RMSNorm, RoPE (sliding), FP8 E4M3 (as FA3 does);
  the split's slice of cached keys: page-table gather of 64*HPC-byte K/V rows, FP8 QK MMA, exp2 online
  softmax, FP16 PV MMA (HPC=2 packs both kv heads into one MMA with a block-diagonal q);
  the last active split also normalizes/ropes/quantizes the block's new keys and values, stores them at
  cache_loc and attends them from registers (the exact FP8 values it stored);
  partial (o, lse) to a workspace, then the last-arriving CTA (self-resetting atomic counter) merges the
  splits and applies RMSNorm x sigmoid(gate), writing bf16.
r3: sliding-window shapes (tp8) can use SL, a compact one-launch CUDA kernel: a thread-block cluster per
request splits the window, every K/V tile is issued at once, the new tokens are the continuation of the key
sequence, and the split partials merge over DSMEM (no workspace, no atomics); see _SL_CU.
A hybrid path (fused pre-kernel + FA3 + fused norm-gate post-kernel) is kept for shapes where FA3 wins, and
an hdim-128 hybrid (h128): FA3 over the cache viewed as ONE 128-dim kv head (each row's two 64-dim kv heads
side by side) with a block-diagonal FP8 q, so FA3 gathers each token's 128-byte K and V rows once for all 16
query heads instead of 64 bytes per kv head. Same math: the zero halves of q contribute exact zeros.

r10f (o12/make_r10f.py): C1's decode queries as a hi/lo E4M3 pair (hi = e4m3(32 q), lo = e4m3(32 q - hi)) in the A rows
that were the block-diagonal zeros (same mma count, ~8 significant bits instead of E4M3's 4): C1's error was the
reference's own E4M3-query error, which exceeds the bound's 0.15 cap on ~1e-4 of short-context batch-1 inputs. + the C1 decode cp.async prologue issued before the query prep.

r11 (r11/mk_r11frozen.py, labs R11-1 9e77d0a3 / R11-2 e1d4839b / R11-3 1433c34d): WV9 instruction cuts as config VAR bits, (128, 4, 2, 1, 32) -> VAR 15136 (TS+DS+TR+LD+TM), (64, 6, 2, 1, 0) -> VAR 14848 (DS+TR+LD+TM), (128, 4, 2, 0, 0) -> VAR 4864 (TS+DS+LD).
TS = row sum on the tensor core (PV m64n72k32 against V^T + a constant ones row: l = O[:, 64], the sum of the E4M3 P
actually multiplied, rescaled with O); DS = wgmma descriptors from 16-byte unit addresses (identical descriptor bits);
TR = the V^T transposer's per-unit index math hoisted (identical addresses); LD = loader 32-bit row byte offsets
(identical addresses; only when both caches are < 2^31 bytes). Bits 64 / 128 / 1024 (DR / LZ / LZW: vote-based
deferred rescale / lazy max) measured 2-3% slower and are not compiled for any route; TM = tree max per row
(bit-identical, shorter dependency chain). Full-layer verify at 33..64 requests now on WV9 static SYNC +
merge_t (was FA3 h128).

TUNE (check runs only): at import, time candidate configs per scored shape on synthetic inputs as the
judge does (CUDA-graph replay, cold L2), print a table and use the winners.
"""
from __future__ import annotations

import math
import time

_IMPORT_T0 = time.time()  # r10: the prepare-budget clock (see _admit)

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

TUNE = False
TUNE_SL = False  # r3: A/B the sliding shapes at import (check runs only)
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


# ------------------------------------------------------------------------------------- C1 (CUDA, tp8)

_C1_CU = r'''// C1: fused gated attention decode/verify for Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache.
// One CTA = (split, request); both kv heads per CTA, so every cached token is one 128-byte K row and one
// 128-byte V row, read once (cp.async, swizzled smem).
//   QK : mma.sync m16n8k32 e4m3, K fragments via ldmatrix. Decode: q as a hi/lo E4M3 pair (o12:
//        hi = e4m3(32 q), lo = e4m3(32 q - hi), ~8 significant bits) in the 16 A rows (rows r: hi of
//        q heads r / 8+r, rows 8+r: their lo), two accumulators (kv head 0 / 1), s = row g + row g+8.
//        Verify: q rounded to E4M3 as FA3 does.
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
constexpr float Q_SPLIT_SCALE = 32.f;  // decode q hi/lo split: |q| <= 8 after RMSNorm -> |32 q| <= 256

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
DEVI void norm_rope8(float (&x)[8], int c8, float pos, const Params& p, bool rope) {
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
      const float ang = pos * __ldg(p.invf + 4 * c8 + k);
      float sn, cs;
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
                  float ksc, float vsc) {
  const int t = b * p.L + j;
  const int head = which & 1;
  const bool is_k = which < 2;
  const uint4 u = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.stride_tok + 16 * 64 +
                                                   (is_k ? 0 : 128) + head * 64 + 8 * c8);
  float x[8], xn[8];
  bf16x8(u, x);
#pragma unroll
  for (int i = 0; i < 8; i++) xn[i] = x[i];
  norm_rope8(xn, c8, (float)(seq + j), p, p.rope != 0);  // every lane (shuffles are full-warp); used for k only
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; i++) y[i] = is_k ? xn[i] / ksc : x[i] / vsc;
  uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
  const long long row = p.loc[t];
  uint8_t* dst = (is_k ? p.kc : p.vc) + row * 128 + head * 64 + 8 * c8;
  *reinterpret_cast<uint2*>(dst) = w;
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
    // c0: kv head 0 (k-steps 0-1), c1: kv head 1 (k-steps 2-3); rows g = hi, rows g + 8 = lo of the same q head
    float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
    const int tok = P8 ? tokq(nt, lane & 7) : nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swzt<P8>(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swzt<P8>(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(c0, aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(c0, aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(c1, aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(c1, aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
    s[nt][0] = c0[0] + c0[2];  // q head g, tokens 2t / 2t + 1 (P8: the permuted tokens)
    s[nt][1] = c0[1] + c0[3];
    s[nt][2] = c1[0] + c1[2];  // q head 8 + g
    s[nt][3] = c1[1] + c1[3];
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
  float mx = NEG_INF;
  for (int s = 0; s < count; s++) mx = fmaxf(mx, __ldcg(wl + (size_t)(slot0 + s) * R + r));
  const float mu = mx == NEG_INF ? 0.f : mx;
  float den = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] = 0.f;
#pragma unroll 4
  for (int s = 0; s < count; s++) {
    const float w = ex2(__ldcg(wl + (size_t)(slot0 + s) * R + r) - mu);
    den += w;
    const float4* src = reinterpret_cast<const float4*>(wo + ((size_t)(slot0 + s) * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++) {
      const float4 v = __ldcg(src + i);
      o[4 * i] += w * v.x;
      o[4 * i + 1] += w * v.y;
      o[4 * i + 2] += w * v.z;
      o[4 * i + 3] += w * v.w;
    }
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] *= inv;
  lse = den > 0.f ? mu + __log2f(den) : NEG_INF;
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
template <int NW, int ST, bool P8>
__global__ void __launch_bounds__(NW * 32) dec_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int WARP_B = ST * 2 * TILE_B;
  uint8_t* qs = sm + NW * WARP_B;  // [16][128] fp8, block-diagonal
  uint8_t* nk = qs + 2048;         // new-token tiles
  uint8_t* nv = nk + TILE_B;
  int* sflag = reinterpret_cast<int*>(nv + TILE_B);
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;

  const int seq = __ldg(p.seq + b);
  uint4 qraw = make_uint4(0, 0, 0, 0);
  if (tid < 128) qraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)b * p.stride_tok + (tid >> 3) * 64 + 8 * (tid & 7));
  if (s_id == 0 && tid < 16) {  // L2 prefetch of the gate rows (16 heads x 128 B)
    const char* gp = reinterpret_cast<const char*>(p.qkv + (size_t)b * p.stride_tok + 20 * 64 + tid * 64);
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(gp));
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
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
  // cp.async prologue first (o12 variant P): the first ST - 1 tiles load while the queries are prepared
  const uint32_t wb = smem_u32(sm + warp * WARP_B);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) dec_issue<P8>(wb + k * 2 * TILE_B, wb + k * 2 * TILE_B + TILE_B, p.kc, p.vc, rr[k],
                              w_hi - (w_lo + 32 * k), lane);
    cp_commit();
  }
  // queries -> hi/lo E4M3 rows [16][128]: row (h & 7) = hi, row (h & 7) + 8 = lo of q head h, at its kv head's
  // 64 bytes (h >> 3); every byte of qs is written once
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, tid & 7, (float)seq, p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    float lo[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      x[i] *= Q_SPLIT_SCALE;
      const __nv_fp8_e4m3 hi8(x[i]);  // RN, satfinite: the byte f4_to_e4m3x4 stores
      lo[i] = x[i] - static_cast<float>(hi8);  // exact (Sterbenz)
    }
    *reinterpret_cast<uint2*>(qs + (h & 7) * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + ((h & 7) + 8) * 128 + col) =
        make_uint2(f4_to_e4m3x4(lo[0], lo[1], lo[2], lo[3]), f4_to_e4m3x4(lo[4], lo[5], lo[6], lo[7]));
  }
  const bool has_new = s_id == 0;
  if (has_new && warp == NW - 1) {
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
  const float sc = p.sm_log2 * ksc * (1.f / Q_SPLIT_SCALE);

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
  if (has_new && warp == NW - 1) dec_tile<P8, true>(S, aq, smem_u32(nk), smem_u32(nv), p.L, sc, lane);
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
  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);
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
    norm_rope8(x, tid & 7, (float)(seq + (pr >> 4)), p, p.rope != 0);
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

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;
    float x[8];
    bf16x8(qraw[k], x);
    norm_rope8(x, tid & 7, (float)(seq + (pr >> 4)), p, p.rope != 0);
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
C1_QSPLIT = True  # o12: C1 decode q = hi + lo E4M3 (finer than E4M3); + cp.async prologue before the query prep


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
    if cfg["q_len"] == 1:
        st = max(2, min(st, (optin - 2048 - 2 * 4096 - 16) // (4 * 2 * 4096)))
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
    rows = 16 if length == 1 else 128
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    wso = torch.empty((batch * grid0 * rows * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * grid0 * rows,), dtype=torch.float32, device=dev)
    gs = _next_p2(gs if gs > 0 else 16)
    maxg = -(-grid0 // gs)
    if maxg > 1:
        ws2o = torch.empty((batch * maxg * rows * 64,), dtype=torch.float32, device=dev)
        ws2l = torch.empty((batch * maxg * rows,), dtype=torch.float32, device=dev)
    else:
        ws2o, ws2l = wso, wsl
    assert batch * (maxg + 1) <= N_COUNTERS
    mod.c1_launch(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], data["k_scale"],
                  data["v_scale"], invf, out, wso, wsl, ws2o, ws2l, st_["cnt"], batch, length, qkv.stride(1),
                  pt.stride(0), page, window, int(bool(cfg["rope_theta"])), grid0, chunk, maxg, gs,
                  cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, st, kern)
    return out



# ------------------------------------------------------------------- SL (CUDA, tp8 sliding window, r3)

_SL_CU = r"""// SL: compact sliding-window gated attention, decode (L=1) and verify (L<=8), for Hq=16, Hkv=2, head_dim 64,
// FP8 E4M3 paged cache. One launch per call, no global workspace, no atomics.
//   grid (NS, B) with a thread-block cluster of NS CTAs per request. The request's keys (window start of
//   token 0 .. its newest new token) are cut into 32-token tiles; CTA s gets tiles [s*nt/NS, (s+1)*nt/NS).
//   Every K/V tile of the CTA is issued at once (cp.async, 128-byte rows = both kv heads, swizzled smem);
//   the block's new tokens are the continuation of the key sequence: the CTA owning their tile normalizes /
//   ropes / quantizes them, stores them at cache_loc and writes the same FP8 bytes into its smem tile.
//   8 warps: warp w = (kv head w>>2, quarter w&3). Verify: rows = tokens 2q, 2q+1 x the 8 heads of the kv
//   head, every tile. Decode: rows = token 0 x 8 heads, tiles q, q+4, ...; merged in smem.
//   QK: f16 mma.sync m16n8k16 (q in f16, finer than E4M3; K e4m3 -> f16 exactly), PV: f16 mma.sync.
//   Partials (normalized o, lse) stay in smem; after a cluster barrier each CTA merges R/NS rows over the
//   cluster through DSMEM and applies RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

namespace sl {
namespace cg = cooperative_groups;

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, stride_tok]: q | k | v | gate
  uint8_t* kc;               // [rows, 128] fp8
  uint8_t* vc;
  const int* pt;             // [B, stride_pt]
  const int* seq;            // [B]
  const long long* loc;      // [B*L]
  const float* ksc;
  const float* vsc;
  const float* invf;         // [32]
  __nv_bfloat16* out;        // [B*L, 1024]
  int stride_tok, stride_pt, page_lg, window, L, qs_off;  // page size = 1 << page_lg
  float sm_log2, eps;
  float* ws;                 // ncl > 1 (full layers): per-cluster partials [B*ncl][R][64] (normalized o), lse [B*ncl][R]
  float* wsl;
  int ncl;                   // clusters per request (the key range is split over ncl * NS CTAs)
  int push;                  // decode: push partials to the row owners (st.async + mbarrier) instead of barrier + pull
  unsigned long long* prof;  // LAB builds only (SL_PROF): [CTA][16] globaltimer stamps of thread 0
};

#ifdef SL_PROF
#define STAMP(i)                                                                                    \
  do {                                                                                              \
    if (threadIdx.x == 0 && p.prof != nullptr) {                                                    \
      unsigned long long gt_;                                                                       \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt_)::"memory");                             \
      p.prof[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gt_;                       \
    }                                                                                               \
  } while (0)
#else
#define STAMP(i) do {} while (0)
#endif

DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
#ifdef SL_SYNC_LOAD  // r12 protocol-check build (racecheck): synchronous copy, no async proxy
  uint4 v = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  return;
#endif
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma_f16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// both halves of 4 packed e4m3 -> two f16x2 (lo: bytes 0-1, hi: bytes 2-3), no shift for the high half
DEVI void cvt_e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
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
DEVI void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
DEVI uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI float4 ld_dsm4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEVI float ld_dsm(uint32_t a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a));
  return v;
}
DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEVI void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(n) : "memory"); }
DEVI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
DEVI void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
DEVI void st_async4(uint32_t ra, float a, float b, float c, float d, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
               ::"r"(ra), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rmbar) : "memory");
}
DEVI void st_async1(uint32_t ra, float a, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               ::"r"(ra), "r"(__float_as_uint(a)), "r"(rmbar) : "memory");
}
DEVI void cp_async_mbar_arrive(uint32_t a) {
#ifdef SL_SYNC_LOAD
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
#else
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(a) : "memory");
#endif
}
DEVI void mbar_arrive_cta(uint32_t a) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
}
DEVI void mbar_wait_cta0(uint32_t a) {  // phase 0 of a CTA-local barrier (acquire.cta)
  asm volatile("{\n .reg .pred p;\n WAITC_%=:\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0;\n"
               " @!p bra WAITC_%=;\n}\n" ::"r"(a) : "memory");
}
DEVI void mbar_wait0(uint32_t a) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(a) : "memory");
}

// RMSNorm over a 64-dim head held by 8 consecutive lanes (8 values each), then interleaved RoPE at `pos`
// (angle = fp32(pos * inv_freq) as the reference, reduced mod 2*pi in fp64, then the MUFU sin/cos).
DEVI void norm_rope8(float (&x)[8], float4 iv, float pos, float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k] * rs, x1 = x[2 * k + 1] * rs;
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}

constexpr float POFF = 8.f;  // P' = 2^(s - m + POFF); cancels in o = PV / l

struct St {
  float m0, m1, l0, l1;
  float acc[8][4];  // [n-tile j = 4qq + r][row A e0, e1, row B e0, e1]: dim 32qq + 8t + 4e + r
};

// One 32-token tile: rows g = A (lo/hi: valid key range relative to the tile, inclusive), g + 8 = B.
template <bool MASK>
DEVI void tile(St& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int kh, float sc, int lane, int loA,
               int hiA, int loB, int hiB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    uint32_t r[4];
    ldsm_x4(kb + swz(nt * 8 + (lane & 7), kh * 4 + (lane >> 3)), r[0], r[1], r[2], r[3]);
#pragma unroll
    for (int m = 0; m < 4; m++)
    {
      uint32_t b0, b1;
      cvt_e4m3x4(r[m], b0, b1);
      mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[m][0], aq[m][1], aq[m][2], aq[m][3], b0, b1);
    }
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = nt * 8 + 2 * t + e;
        s[nt][e] = (tk >= loA && tk <= hiA) ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = (tk >= loB && tk <= hiB) ? s[nt][2 + e] : NEG_INF;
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
      uint32_t bb0[4], bb1[4];
      cvt_e4m3x4(xa, bb0[0], bb0[1]);
      cvt_e4m3x4(xb, bb0[2], bb0[3]);
      cvt_e4m3x4(ya, bb1[0], bb1[1]);
      cvt_e4m3x4(yb, bb1[2], bb1[3]);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int j = 4 * qq + r;
        mma_f16(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3],
                bb0[r], bb1[r]);
      }
    }
  }
}

// smem: [0, qs_off): K/V tiles (tile k: K at k*8192, V at k*8192 + 4096), later reused for the partials
//       (o [R][64] f32, lse [R]) and the decode warp-merge scratch; [qs_off, +R*128): q in f16 [R][64]
// MINB: min CTAs per SM for the register allocator (decode MINB 3 = 80 regs, 3 CTAs/SM: more clusters co-resident)
template <bool VER, int NW, int MINB, bool PIPE = false>
__global__ void __launch_bounds__(NW * 32, MINB) sl_kernel(const Params p) {
  static_assert(NW == 8 || (VER && NW == 16), "8 warps, or 16 for verify");
  static_assert(!PIPE || (!VER && NW == 8), "r12 PIPE: decode, 8 warps");
  constexpr int NT = NW * 32;
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int R = VER ? 128 : 16;  // partial rows: token j * 16 + q head
  cg::cluster_group cluster = cg::this_cluster();
  const int NS = (int)cluster.num_blocks();  // any size (host: 1..16)
  const int s = (int)cluster.block_rank();
  const int ncl = p.ncl;
  const int b = ncl == 1 ? (int)blockIdx.y : (int)blockIdx.y / ncl;
  const int cl = (int)blockIdx.y - b * ncl;  // cluster index within the request
  if (ncl > 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // merge kernel (PDL) may start
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = VER ? p.L : 1;
  uint8_t* qs = sm + p.qs_off;
  constexpr int PS = 68;                       // partial row stride (floats): conflict-free float4 reads
  float* part = reinterpret_cast<float*>(sm);  // [R][PS]
  float* plse = part + R * PS;                 // [R]

  // ---- loads that depend on nothing
  STAMP(0);
  // push merge (decode): staging [(R + 16) (row, rank) entries][64] + lse [R + 16] + mbarrier, after the q rows
  const bool push = p.push != 0;
  float* pst = reinterpret_cast<float*>(sm + p.qs_off + R * 128);
  const uint32_t pmb = smem_u32(pst + (R + 16) * 65);
  if (push) {
    if (threadIdx.x == 0) {
      const int rl = ((int)cluster.block_rank() * R) / (int)cluster.num_blocks();
      const int rc = (((int)cluster.block_rank() + 1) * R) / (int)cluster.num_blocks() - rl;
      const int nlive = max(0, min(rl + rc, (VER ? p.L : 1) * 16) - rl);  // rows j * 16 + h with j < L get pushed
      mbar_init(pmb, 1);
      fence_mbar_init();
      mbar_expect_tx(pmb, (uint32_t)(nlive * (int)cluster.num_blocks() * 65 * 4));
    }
    cluster_arrive_relaxed();  // phase 1: the barrier is initialized (waited for right before the first push)
  }
  const int seq = __ldg(p.seq + b);
  const int c8 = tid & 7;
  const float4 iv = __ldg(reinterpret_cast<const float4*>(p.invf) + c8);
  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0); thread (row, chunk c8) of each pass
  constexpr int NQ = VER ? R * 8 / NT : 1;
#pragma unroll
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    const bool ok = (pr >> 4) < L;
    if (pr < R)
      cp_async16(qsb + pr * 128 + 16 * c8,
                 p.qkv + (ok ? (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 + 8 * c8 : 0), ok);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  // new keys/values: warp j = token, lane = (which = k0, k1, v0, v1) x 8 lanes
  const int nj = warp, which = lane >> 3;
  uint4 nraw = make_uint4(0, 0, 0, 0);
  long long nloc = 0;
  if (nj < L) {
    nraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 +
                                           (which >> 1) * 128 + (which & 1) * 64 + 8 * c8);
    nloc = p.loc[b * L + nj];
  }
  // this CTA's merge rows: thread (row mr, dims md0..md0+7)
  const int r_lo = (s * R) / NS, rpc = ((s + 1) * R) / NS - r_lo;  // this CTA's merge rows
  const int mr = tid >> 3, md0 = 8 * c8;
  const int grow = r_lo + mr;
  const bool mlive = mr < rpc && (grow >> 4) < L;
  uint2 graw0 = make_uint2(0u, 0u), graw1 = make_uint2(0u, 0u);
  if (mlive && ncl == 1) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + (grow >> 4)) * p.stride_tok + 20 * 64 + (grow & 15) * 64 + 4 * c8;
    graw0 = *reinterpret_cast<const uint2*>(gp);
    graw1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);

  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int NSP = NS * ncl, sp = cl * NS + s;  // split sp of NSP over the request's tiles
  const int t_lo = (sp * ntile) / NSP, nt = ((sp + 1) * ntile) / NSP - t_lo;
  STAMP(1);
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles (group 1); rows past the cached keys are zero-filled (the new-token rows are written after the wait).
  // The page-table loads of a warp's first PTW tiles are all issued before any cp.async (one DRAM round trip, not
  // one per tile); tiles past NW * PTW (large CTAs) take the per-tile loop.
  constexpr int PTW = 3;
  const int pmask = (1 << p.page_lg) - 1;
  int pg[PTW];
#pragma unroll
  for (int u = 0; u < PTW; u++) {
    const int k = warp + NW * u, i0 = (t_lo + k) * 32;
    pg[u] = 0;
    if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));
  }
  // r12 PIPE: tile barriers [nt] + the new-token barrier, after q (and the push staging + its mbarrier)
  const uint32_t tbar = sb + (uint32_t)(p.qs_off + R * 128 + (push ? (R + 16) * 65 * 4 + 16 : 0));
  const uint32_t ntbar = tbar + 8u * (uint32_t)nt;
  if (PIPE) {
    if (tid == 0) {
      for (int k = 0; k < nt; k++) mbar_init(tbar + 8u * k, 32);
      mbar_init(ntbar, 32);
    }
    __syncthreads();  // initialized before any arrive (the page-table loads are already in flight)
  }
#pragma unroll 1
  for (int u = 0; warp + NW * u < nt; u++) {  // one copy of the issue code (small SASS)
    const int k = warp + NW * u, i0 = (t_lo + k) * 32;
    int pgv = u == 0 ? pg[0] : (u == 1 ? pg[1] : pg[2]);
    if (u >= PTW) pgv = i0 + lane < ncached ? __ldg(ptr + ((lo + i0 + lane) >> p.page_lg)) : 0;
    const int row = (pgv << p.page_lg) + ((lo + i0 + lane) & pmask);
    const int nval = ncached - i0;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      const int tk = 4 * jj + (lane >> 3);
      const int r = __shfl_sync(0xffffffffu, row, tk);
      const bool ok = tk < nval;
      const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
      if (!PIPE || tk != nval) {  // PIPE: the new-token row is stored by warp 0 (no zero-fill to race with)
        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
      }
    }
    if (PIPE) cp_async_mbar_arrive(tbar + 8u * k);  // tile k: this thread's copies landed
  }
  asm volatile("cp.async.commit_group;\n" ::);
  STAMP(2);

  // ---- new tokens owned by this CTA: k RMSNorm + RoPE, / scale, E4M3 -> cache row (smem tile after the wait)
  const int ni = ncached + nj;
  const int nk = (ni >> 5) - t_lo;
  const bool nown = nj < L && nk >= 0 && nk < nt;  // warp-uniform
  const bool is_k = which < 2;
  const int ncol = (which & 1) * 64 + 8 * c8;
  uint2 nw = make_uint2(0u, 0u);
  if (nown) {
    float x[8], xn[8];
    bf16x8(nraw, x);
#pragma unroll
    for (int e = 0; e < 8; e++) xn[e] = x[e];
    norm_rope8(xn, iv, (float)(seq + nj), p.eps);
    const float rsc = __frcp_rn(is_k ? ksc : vsc);
    float y[8];
#pragma unroll
    for (int e = 0; e < 8; e++) y[e] = (is_k ? xn[e] : x[e]) * rsc;
    nw = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
    *reinterpret_cast<uint2*>((is_k ? p.kc : p.vc) + nloc * 128 + ncol) = nw;
  }
  STAMP(3);
  // ---- q: RMSNorm, RoPE -> f16, in place (each thread rewrites the 16 bytes it copied)
  asm volatile("cp.async.wait_group 1;\n" ::);
#pragma unroll 1
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    uint4* qp = reinterpret_cast<uint4*>(qs + pr * 128 + 16 * c8);
    float x[8];
    bf16x8(pr < R ? *qp : make_uint4(0, 0, 0, 0), x);
    norm_rope8(x, iv, (float)(seq + (pr >> 4)), p.eps);
    if (pr < R) *qp = make_uint4(pack_h2(x[0], x[1]), pack_h2(x[2], x[3]), pack_h2(x[4], x[5]), pack_h2(x[6], x[7]));
  }
  STAMP(4);
  if (PIPE) {
    __syncthreads();  // q (f16, in place) visible to every warp
    if (nown) {  // warp-uniform: warp 0 of the CTA that owns the new token's tile (L = 1)
      *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;
      mbar_arrive_cta(ntbar);  // release: the row is in smem (no cp.async writes that row in PIPE mode)
    }
  } else {
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();  // cp.async.wait_group is per-thread: all K/V tile writes (incl. zero-fills) must land before the new-token store
  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;
  __syncthreads();
  }
  STAMP(5);

  // ---- attention: warp (kv head kh, quarter wq)
  const int kh = (warp >> 2) & 1, wq = warp & 3, half = warp >> 3;  // half: 16-warp verify
  const int jA = VER ? min(2 * wq, L - 1) : 0, jB = VER ? min(2 * wq + 1, L - 1) : 0;
  uint32_t aq[4][4];
  {
    const uint8_t* qa = qs + (jA * 16 + kh * 8 + g) * 128 + 8 * t;
    const uint8_t* qb = qs + (jB * 16 + kh * 8 + g) * 128 + 8 * t;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const uint2 ua = *reinterpret_cast<const uint2*>(qa + 32 * m);
      const uint2 ub = *reinterpret_cast<const uint2*>(qb + 32 * m);
      aq[m][0] = ua.x;
      aq[m][1] = ub.x;
      aq[m][2] = ua.y;
      aq[m][3] = ub.y;
    }
  }
  const float sc = p.sm_log2 * ksc;
  // valid key indices of token j: [max(seq + j - (W-1), 0) - lo, ncached + j]
  const int loA = max(seq + jA - (p.window - 1), 0) - lo, hiA = ncached + jA;
  const int loB = max(seq + jB - (p.window - 1), 0) - lo, hiB = ncached + jB;
  St S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;
#pragma unroll 1
  for (int k = VER ? half : wq; k < nt; k += VER ? NW / 8 : 4) {
    const int i0 = (t_lo + k) * 32;
    const uint32_t kb = sb + k * 8192;
    if (VER && i0 >= loB && i0 + 31 <= hiA)
      tile<false>(S, aq, kb, kb + 4096, kh, sc, lane, 0, 0, 0, 0);
    else {
      if (PIPE) {
        mbar_wait_cta0(tbar + 8u * k);  // tile k landed (every issuing thread's copies, incl. zero-fills)
        if (k == (ncached >> 5) - t_lo) {  // the new token's tile (k in [0, nt): only in its owner CTA)
          mbar_wait_cta0(ntbar);
        }
      }
      tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);
    }
  }
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  if (PIPE) asm volatile("cp.async.wait_group 0;\n" ::);  // (all landed: every tile barrier completed)
  __syncthreads();  // tiles are dead from here on
  STAMP(6);

  if (VER && NW == 16) {  // the two halves of each (kv head, token pair): half 1 -> smem, half 0 merges
    float* scr = plse + R;  // [8 warps][36][32 lanes]: m0, l0, m1, l1, acc[32]
    float* my = scr + (warp & 7) * 36 * 32 + lane;
    if (half == 1) {
      my[0] = S.m0;
      my[32] = S.l0;
      my[64] = S.m1;
      my[96] = S.l1;
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) my[(4 + 4 * j + e) * 32] = S.acc[j][e];
    }
    __syncthreads();
    if (half == 0) {
      const float om0 = my[0], ol0 = my[32], om1 = my[64], ol1 = my[96];
      const float M0 = fmaxf(S.m0, om0), M1 = fmaxf(S.m1, om1);
      const float u0 = M0 == NEG_INF ? 0.f : M0, u1 = M1 == NEG_INF ? 0.f : M1;
      const float a0 = ex2(S.m0 - u0), b0 = ex2(om0 - u0), a1 = ex2(S.m1 - u1), b1 = ex2(om1 - u1);
      S.m0 = M0;
      S.m1 = M1;
      S.l0 = a0 * S.l0 + b0 * ol0;
      S.l1 = a1 * S.l1 + b1 * ol1;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        S.acc[j][0] = a0 * S.acc[j][0] + b0 * my[(4 + 4 * j) * 32];
        S.acc[j][1] = a0 * S.acc[j][1] + b0 * my[(5 + 4 * j) * 32];
        S.acc[j][2] = a1 * S.acc[j][2] + b1 * my[(6 + 4 * j) * 32];
        S.acc[j][3] = a1 * S.acc[j][3] + b1 * my[(7 + 4 * j) * 32];
      }
    }
  }
  if (push) cluster_wait();  // phase 1: every CTA's mbarrier is initialized (all threads; arrived at kernel start)
  if (VER && half == 0 && push) {  // push this warp's rows (dims 32qq + 8t + 4e + r, r = 0..3 consecutive)
    const int rA = jA * 16 + kh * 8 + g, rB = jB * 16 + kh * 8 + g;
    const float iA = S.l0 > 0.f ? __frcp_rn(S.l0) : 0.f, iB = S.l1 > 0.f ? __frcp_rn(S.l1) : 0.f;
#pragma unroll
    for (int which = 0; which < 2; which++) {
      if (2 * wq + which < L) {
        const int row = which ? rB : rA;
        const float iv = which ? iB : iA;
        const int k = ((row + 1) * NS - 1) / R, slot = (row - (k * R) / NS) * NS + s;
        const uint32_t rb = mapa(smem_u32(pst), k), rmb = mapa(pmb, k);
#pragma unroll
        for (int qq = 0; qq < 2; qq++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 2 * which + e;
            st_async4(rb + (slot * 64 + 32 * qq + 8 * t + 4 * e) * 4, S.acc[4 * qq + 0][c] * iv,
                      S.acc[4 * qq + 1][c] * iv, S.acc[4 * qq + 2][c] * iv, S.acc[4 * qq + 3][c] * iv, rmb);
          }
        if (t == 0) {
          const float ml = which ? S.m1 : S.m0, ll = which ? S.l1 : S.l0;
          st_async1(rb + ((R + 16) * 64 + slot) * 4, ll > 0.f ? ml + __log2f(ll) - POFF : NEG_INF, rmb);
        }
      }
    }
  } else if (VER && half == 0) {
    const int rA = jA * 16 + kh * 8 + g, rB = jB * 16 + kh * 8 + g;
    const float iA = S.l0 > 0.f ? __frcp_rn(S.l0) : 0.f, iB = S.l1 > 0.f ? __frcp_rn(S.l1) : 0.f;
    const bool wA = 2 * wq < L, wB = 2 * wq + 1 < L;
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int d = 32 * qq + 8 * t + 4 * e + r;
          if (wA) part[rA * PS + d] = S.acc[4 * qq + r][e] * iA;
          if (wB) part[rB * PS + d] = S.acc[4 * qq + r][2 + e] * iB;
        }
    if (t == 0) {
      if (wA) plse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
      if (wB) plse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
    }
  } else if (!VER) {
    float* scr = plse + R;  // [8 warps][8 rows][66]: m, l, acc[64]
    float* my = scr + (warp * 8 + g) * 66;
    if (t == 0) {
      my[0] = S.m0;
      my[1] = S.l0;
    }
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) my[2 + 32 * qq + 8 * t + 4 * e + r] = S.acc[4 * qq + r][e];
    __syncthreads();
    if (tid < 128) {  // row h = tid >> 3 = kv head h >> 3, g = h & 7
      const int h = tid >> 3;
      const float* src = scr + ((h >> 3) * 32 + (h & 7)) * 66;  // warp (h >> 3) * 4 + q -> + q * 8 * 66
      float M = NEG_INF;
#pragma unroll
      for (int q = 0; q < 4; q++) M = fmaxf(M, src[q * 528]);
      const float mu = M == NEG_INF ? 0.f : M;
      float l = 0.f, o[8];
#pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float w = ex2(src[q * 528] - mu);
        l += w * src[q * 528 + 1];
#pragma unroll
        for (int e = 0; e < 8; e++) o[e] += w * src[q * 528 + 2 + md0 + e];
      }
      const float inv = l > 0.f ? __frcp_rn(l) : 0.f;
      if (!push) {
#pragma unroll
        for (int e = 0; e < 8; e++) part[h * PS + md0 + e] = o[e] * inv;
        if (c8 == 0) plse[h] = l > 0.f ? mu + __log2f(l) - POFF : NEG_INF;
      } else {
        // row h's owner k (rows [kR/NS, (k+1)R/NS)), entry (h - r_lo(k)) * NS + s of its staging
        const int k = ((h + 1) * NS - 1) / R, slot = (h - (k * R) / NS) * NS + s;
        const uint32_t rb = mapa(smem_u32(pst), k), rmb = mapa(pmb, k);
        st_async4(rb + (slot * 64 + md0) * 4, o[0] * inv, o[1] * inv, o[2] * inv, o[3] * inv, rmb);
        st_async4(rb + (slot * 64 + md0 + 4) * 4, o[4] * inv, o[5] * inv, o[6] * inv, o[7] * inv, rmb);
        if (c8 == 0) st_async1(rb + ((R + 16) * 64 + slot) * 4, l > 0.f ? mu + __log2f(l) - POFF : NEG_INF, rmb);
      }
    }
  }
  STAMP(7);
  if (!push) {
    cluster_arrive();
    cluster_wait();  // every CTA's partial is in its smem
  }
  STAMP(8);

  // ---- gather rows [r_lo, r_lo + rpc) of every CTA of the cluster (DSMEM, one round trip): task
  // (row mr', rank k, chunk c8) -> local staging so[(mr' * NS + k)][64], sl_[mr' * NS + k]
  float* so = push ? pst : plse + R + (VER ? 0 : 8 * 8 * 66);  // past the partials (and the dead decode scratch)
  float* sl_ = so + (R + 16) * 64;  // rpc * NS <= R + NS - 1 staged (row, rank) pairs
  if (push) {
    cluster_arrive_relaxed();  // phase 2 (pushes issued); waited for before exit
    mbar_wait0(pmb);           // every rank's partial of this CTA's rows has landed in the staging
  } else {
    constexpr int NTK = (8 * (R + 15) + NT - 1) / NT;
    float lk[NTK];
    float4 va[NTK], vb[NTK];
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3, k = rk % NS, row = r_lo + rk / NS;
      if (rk < rpc * NS) {
        const uint32_t ra = mapa(smem_u32(part + row * PS + 4 * c8), k);
        lk[u] = ld_dsm(mapa(smem_u32(plse + row), k));
        va[u] = ld_dsm4(ra);
        vb[u] = ld_dsm4(ra + 128);
      }
    }
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3;  // = mr' * NS + k
      if (rk < rpc * NS) {
        if (c8 == 0) sl_[rk] = lk[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 4 * c8) = va[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 32 + 4 * c8) = vb[u];
      }
    }
  }
  STAMP(9);
  if (!push) {
    cluster_arrive_relaxed();  // done reading the other CTAs' smem (values consumed)
    __syncthreads();
  }
  // ---- merge (local smem); thread (row mr, c8) holds dims 4c8..4c8+3 (o[0..3]) and 32+4c8..+3 (o[4..7])
  float o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
  if (mr < rpc) {
    const float* sr = so + mr * NS * 64;
    const float* lr = sl_ + mr * NS;
    // groups of 4 ranks, unrolled with predicates: 4 independent smem loads in flight (compact code)
    float M = NEG_INF;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) M = fmaxf(M, k0 + u < NS ? lr[k0 + u] : NEG_INF);
    }
    const float mu = M == NEG_INF ? 0.f : M;
    float den = 0.f;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = k0 + u;
        if (k < NS) {
          const float w = ex2(lr[k] - mu);
          den += w;
          const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
          const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
          o[0] += w * xa.x;
          o[1] += w * xa.y;
          o[2] += w * xa.z;
          o[3] += w * xa.w;
          o[4] += w * xb.x;
          o[5] += w * xb.y;
          o[6] += w * xb.z;
          o[7] += w * xb.w;
        }
      }
    }
    const float inv = den > 0.f ? (ncl == 1 ? vsc : 1.f) * __frcp_rn(den) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] *= inv;
    if (ncl > 1 && (grow >> 4) < L) {  // this cluster's partial of row grow -> workspace (merged by sl_merge)
      const size_t slot = (size_t)(b * ncl + cl) * R + grow;
      *reinterpret_cast<float4*>(p.ws + slot * 64 + 4 * c8) = make_float4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<float4*>(p.ws + slot * 64 + 32 + 4 * c8) = make_float4(o[4], o[5], o[6], o[7]);
      if (c8 == 0) p.wsl[slot] = den > 0.f ? mu + __log2f(den) : NEG_INF;
    }
  }
  if (ncl > 1) {  // uniform: the merge kernel normalizes and gates
    STAMP(10);
    cluster_wait();
    STAMP(11);
    return;
  }
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss += o[e] * o[e];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (mlive) {
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    float gt[8];
    bf16x8(make_uint4(graw0.x, graw0.y, graw1.x, graw1.y), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(o[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(o[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + (grow >> 4)) * 1024 + (grow & 15) * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
  STAMP(10);
  cluster_wait();  // nobody reads this CTA's smem any more
  STAMP(11);
}

DEVI float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
DEVI float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// Merge of the ncl cluster partials of each row (full layers), then RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
// grid B * L * 16 (one CTA per row j * 16 + h), 256 threads: thread (partial group pg = tid >> 3, c8 = tid & 7)
// loads partials pg, pg + 32, ... (dims 4c8..+3 and 32+4c8..+3) all at once, merges them locally, then the 32 groups
// are merged through smem by warp 0's first 8 lanes. Launched with programmatic stream serialization: the partials
// are read only after griddepcontrol.wait (ld.global.cg, asm volatile).
constexpr int MG_MAXP = 6;  // partials per thread: ncl <= 32 * 6
__global__ void __launch_bounds__(256) sl_merge(const Params p, int R) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h, ncl = p.ncl;
  // inputs of the step (not written by sl_kernel): gate, v scale
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // sl_kernel's partials are complete and visible
  const size_t base = (size_t)b * ncl * R + row;
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = NEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * R;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = NEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == NEG_INF ? 0.f : m;
  float o[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      o[0] += w * xa[u].x;
      o[1] += w * xa[u].y;
      o[2] += w * xa[u].z;
      o[3] += w * xa[u].w;
      o[4] += w * xb[u].x;
      o[5] += w * xb[u].y;
      o[6] += w * xb[u].z;
      o[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = o[e];
  __syncthreads();
  if (tid < 8) {  // warp 0, lanes 0..7 (pg 0): merge the 32 groups
    float M = NEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == NEG_INF ? 0.f : M;
    float dd = 0.f, oo[8];
#pragma unroll
    for (int e = 0; e < 8; e++) oo[e] = 0.f;
#pragma unroll 4
    for (int q = 0; q < 32; q++) {
      const float* r = red[q][c8];
      const float w = ex2(r[0] - mv);
      dd += w * r[1];
#pragma unroll
      for (int e = 0; e < 8; e++) oo[e] += w * r[2 + e];
    }
    const float inv = dd > 0.f ? vsc * __frcp_rn(dd) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      oo[e] *= inv;
      ss += oo[e] * oo[e];
    }
    ss += __shfl_xor_sync(0xffu, ss, 1);
    ss += __shfl_xor_sync(0xffu, ss, 2);
    ss += __shfl_xor_sync(0xffu, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    float gt[8];
    bf16x8(make_uint4(g0.x, g0.y, g1.x, g1.y), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * 1024 + h * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
}

}  // namespace sl

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// kernel attributes only ever grow (one setting serves every smaller launch)
template <bool VER, int NW, int MB, bool PIPE = false>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW, MB, PIPE>;
  cudaError_t e = cudaSuccess;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    smem_set = smem;
  }
  if (ns > 8 && !np_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
    np_set = true;
  }
  return e;
}

static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ns, (unsigned)B, 1);
  cfg.blockDim = dim3(32 * nw, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)ns;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

template <bool VER, int NW, int MB, bool PIPE = false>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW, MB, PIPE>(smem, ns)));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, PIPE>, p));
}

template <bool VER, int NW, int MB>
static int sl_occ(int ns, int smem) {
  int n = 0;
  if (sl_attr<VER, NW, MB>(smem, ns) != cudaSuccess) return 0;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, 1, smem, NW, 0, attr);
  if (cudaOccupancyMaxActiveClusters(&n, sl::sl_kernel<VER, NW, MB>, &cfg) != cudaSuccess) return 0;
  return n;
}

// max co-resident clusters for (L, ns, smem, warps); 0 = cannot launch
int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw) {
  const int n = L == 1 ? (nw == 3 ? sl_occ<false, 8, 3>((int)ns, (int)smem) : sl_occ<false, 8, 0>((int)ns, (int)smem))
                       : (nw == 16 ? sl_occ<true, 16, 1>((int)ns, (int)smem) : sl_occ<true, 8, 0>((int)ns, (int)smem));
  cudaGetLastError();  // clear any error of the attribute calls (e.g. smem above the opt-in limit)
  return n;
}

static unsigned long long* g_sl_prof = nullptr;  // LAB builds only
void sl_prof_set(at::Tensor buf) {
  g_sl_prof = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
}

void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L,
               int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem,
               int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl,
               int64_t push) {
  sl::Params p;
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
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "SL: page size must be a power of two");
  p.page_lg = lg;
  p.window = (int)window;
  p.L = (int)L;
  p.qs_off = (int)qs_off;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = g_sl_prof;
  p.ncl = (int)ncl;
  p.push = (push & 1) ? 1 : 0;
  const bool pipe = ((push >> 1) & 1) != 0;  // r12 PIPE (decode, 8 warps)
  p.ws = ncl > 1 ? reinterpret_cast<float*>(ws.data_ptr()) : nullptr;
  p.wsl = ncl > 1 ? reinterpret_cast<float*>(wsl.data_ptr()) : nullptr;
  const int gy = (int)(B * ncl);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (L == 1 && pipe)  // r12: decode PIPE (per-tile barriers)
    sl_go<false, 8, 0, true>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM
    sl_go<false, 8, 3>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1)
    sl_go<false, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  else if (nw == 16)
    sl_go<true, 16, 1>(p, (int)ns, gy, (int)smem, stream);
  else
    sl_go<true, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  TORCH_CHECK(ncl <= 32 * sl::MG_MAXP, "SL: too many clusters per request for sl_merge");
  if (ncl > 1) {  // merge the clusters' partials (programmatic dependent launch: overlaps sl_kernel's tail)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_merge, p, (int)(L == 1 ? 16 : 128)));
  }
}
"""
_SL_DECL = ("void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, "
            "at::Tensor loc, at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L, "
            "int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem, "
            "int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl, "
            "int64_t push);\n"
            "int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw);")
_SL = {"mod": None, "err": None}
_SL_TRUST = {"ok": True}  # cleared if any SL config fails the in-sweep self-check


def _sl_module():
    if _SL["mod"] is None and _SL["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            if major < 9:
                raise RuntimeError("SL needs thread-block clusters (sm_90+)")
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            tag = hashlib.sha1((_SL_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _SL["mod"] = load_inline(
                name=f"ad_sl_{tag}", cpp_sources=_SL_DECL, cuda_sources=_SL_CU,
                functions=["sl_launch", "sl_clusters"],
                extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
            print(f"[sl] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _SL["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[sl] build failed: {_SL['err']}", flush=True)
    return _SL["mod"]


def _sl_ok(cfg):
    # sliding window <= 4096, or a full layer (window 0; r4: the key range is split over several clusters)
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 1 <= cfg["q_len"] <= 8 and 0 <= cfg["window"] <= 4096
            and cfg["page_size"] >= 1 and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0)


_SL_GEOM: dict = {}
# untuned sliding shapes use SL up to these batch sizes (decode, verify); larger ones keep the r2a_frozen route
_SL_MAXB = {False: 1 << 30, True: 40}


def _sl_geom(dev, length, window, max_tok, ns, pad, nw=8, ncl=1, push=0, pipe=0):
    """(cluster size, dynamic smem, q offset) for the requested cluster size, else the nearest larger one, else
    the nearest smaller one, whose tiles fit in smem and whose cluster can be scheduled (with the pad if it fits);
    None if nothing fits. Shape-derived only."""
    # nw: 8 warps; 16 = 16-warp verify; 3 = 8-warp decode capped at 80 regs (3 CTAs/SM)
    nw = nw if (nw == 16 and length > 1) or (nw == 3 and length == 1) else 8
    ncl = max(1, int(ncl))
    push = int(bool(push))
    pipe = int(bool(pipe) and length == 1 and nw == 8)  # r12 PIPE: decode, 8 warps (per-tile barriers)
    key = (str(dev), length, window, max_tok, ns, pad, nw, ncl, push, pipe)
    if ncl > 192:  # sl_merge holds up to 32 x 6 partials per row
        return None
    if key in _SL_GEOM:
        return _SL_GEOM[key]
    mod = _sl_module()
    gm = None
    if mod is not None:
        ver = length > 1
        r = 128 if ver else 16
        # keys per request: sliding <= window - 1 cached + the L new ones; full <= the page table's tokens
        ntile = -(-(min(window - 1, max_tok) + length) // 32) if window else -(-max_tok // 32)
        optin = _dev_state(dev).setdefault("optin", torch.cuda.get_device_properties(dev).shared_memory_per_block_optin)
        # partials, then the decode warp-merge scratch / 16-warp half-merge scratch / DSMEM staging
        stg = (r + 16) * 65 * 4  # DSMEM staging: up to R + NS - 1 (row, rank) pairs
        if push:  # no pull staging in the tile region (the push staging is a dedicated region after q)
            stg = 0
        part = r * 68 * 4 + r * 4 + (max(8 * 36 * 32 * 4, stg) if nw == 16 else (0 if ver else 8 * 8 * 66 * 4) + stg)
        order = [ns] + [n for n in (1, 2, 4, 8, 16) if n > ns] + [n for n in (8, 4, 2, 1) if n < ns]
        for n in order:
            if ver and n < 4 or n > 16 or n < 1:
                continue
            maxt = -(-ntile // (n * ncl))
            qs_off = -(-max(maxt * 8192, part) // 1024) * 1024
            smem = max(qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0) + (8 * (maxt + 1) if pipe else 0), pad)
            if smem <= optin and mod.sl_clusters(length, n, smem, nw) > 0:
                gm = (n, smem, qs_off, nw, ncl, push | (pipe << 1))  # sl_launch's push: bit 0 push, bit 1 PIPE
                break
    _SL_GEOM[key] = gm
    return gm


def _heuristic_sl(cfg, pt_shape):
    """SL cluster size for sliding shapes outside the tuned table, from checks 2e0dda1dd5fd4c01 / b3dde664e8a7471f
    (decode: n16 at batch 1, n6 at 16, n7 at 32; verify: n16(/w16) at batch 1, n6/w16 at 16, n7 at 32: with 2 CTAs
    per SM only 30 clusters of 8 are co-resident, 32 of 7, 39 of 6)."""
    batch, length = cfg["batch"], cfg["q_len"]
    if batch <= 2:
        return (16, 0)
    if length == 1:
        return (8, 0) if batch <= 8 else ((6, 0) if batch <= 24 else (7, 0))
    if batch <= 8:
        return (16, 0) if batch <= 4 else (8, 0)
    # 16-warp verify runs 1 CTA/SM: 17 co-resident clusters of 6
    return (6, 0, 16) if batch <= 16 else ((6, 0) if batch <= 24 else (7, 0))


# SL config: (cluster size = CTAs per request, smem pad in bytes to cap CTAs per SM[, warps: 8 or 16 (verify),
# 3 = decode at 3 CTAs/SM[, clusters per request (full layers: partials merged by a second, PDL-launched kernel)]])
def _run_sl(data, sc):
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    ns, smem, qs_off, nw, ncl, push = _sl_geom(dev, length, window, pt.shape[1] * page, sc[0], sc[1],
                                               sc[2] if len(sc) > 2 else 8, sc[3] if len(sc) > 3 else 1,
                                               sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0)
    invf = _inv_freq(_dev_state(dev), cfg["rope_theta"], dev)  # zeros without RoPE: rotation by 0 is exact
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    if ncl > 1:
        rows = 16 if length == 1 else 128
        ws = torch.empty((batch * ncl * rows * 64,), dtype=torch.float32, device=dev)
        wsl = torch.empty((batch * ncl * rows,), dtype=torch.float32, device=dev)
    else:
        ws = wsl = out
    _sl_module().sl_launch(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                           data["k_scale"], data["v_scale"], invf, out, batch, length, qkv.stride(1), pt.stride(0),
                           page, window if window else 1 << 30, ns, smem, qs_off,
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw, ws, wsl, ncl, push)
    return out


def _sl_usable(cfg, pt_shape, sc):
    return (_SL_TRUST["ok"] and _sl_ok(cfg) and _sl_module() is not None and torch.cuda.is_available()
            and _sl_geom(torch.device("cuda", torch.cuda.current_device()), cfg["q_len"], cfg["window"],
                         pt_shape[1] * cfg["page_size"], sc[0], sc[1], sc[2] if len(sc) > 2 else 8,
                         sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0)
            is not None)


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
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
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
                           qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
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


_TABLE: dict = {
    (False, 1, 1, 16, 2, 1): ('k1', (2, 64, 320, 1, 4, 3, 0, 0, 0, 0)),
    (False, 1, 8, 16, 2, 1): ('hyb', (0, None)),
    (False, 16, 1, 16, 2, 1): ('c1', (5120, 3, 32, 0)),
    (False, 16, 8, 16, 2, 1): ('h128', (16, None)),
    (False, 32, 1, 16, 2, 1): ('c1', (5120, 3, 32, 0)),
    (False, 32, 8, 16, 2, 1): ('h128', (8, None)),
    (True, 1, 1, 16, 2, 1): ('k1', (1, 32, 32, 1, 8, 2, 0, 1, 1, 0)),
    (True, 1, 8, 16, 2, 1): ('hyb', (0, None)),
    (True, 16, 1, 16, 2, 1): ('k1', (1, 64, 128, 1, 4, 2, 0, 1, 0, 0)),
    (True, 16, 8, 16, 2, 1): ('hyb', (0, None)),
    (True, 32, 1, 16, 2, 1): ('c1', (256, 2, 16, 0)),
    (True, 32, 8, 16, 2, 1): ('hyb', (0, None)),
}
_TABLE_OLD = dict(_TABLE)  # r2a_frozen's choices (fallback if SL can't run)
_TABLE.update({(False, 1, 1, 16, 2, 1): ('sl', (2, 0, 8, 132)), (False, 1, 8, 16, 2, 1): ('wv', (132, 1)), (True, 1, 1, 16, 2, 1): ('sl', (16, 0)), (True, 1, 8, 16, 2, 1): ('wv', (33, 3)), (True, 16, 1, 16, 2, 1): ('sl', (6, 0, 8, 1, 1)), (True, 16, 8, 16, 2, 1): ('sl', (6, 0, 16)), (True, 32, 1, 16, 2, 1): ('sl', (7, 0, 8, 1, 1)), (True, 32, 8, 16, 2, 1): ('sl', (7, 0))})  # r3 frozen sliding entries
_TABLE.update({(False, 1, 8, 16, 2, 1): ('wv8', (132, 25089))})  # r8 WV8 entries (full verify)
_TABLE_R8 = dict(_TABLE)  # the r8 board's routes (fallback for WV9 shapes)
_TABLE.update({(False, 16, 8, 16, 2, 1): ('wv9', (8, (128, 4, 2, 0, 0))), (False, 32, 8, 16, 2, 1): ('wv9', (4, (128, 4, 2, 0, 0))), (False, 1, 8, 16, 2, 1): ('wv9', (132, (64, 6, 2, 1, 0)))})  # r9 WV9 entries
_TABLE.update({(False, 16, 8, 16, 2, 1): ('wv9', (132, (128, 4, 2, 1, 32), 't')), (False, 32, 8, 16, 2, 1): ('wv9', (132, (128, 4, 2, 1, 32), 't'))})  # r10: TU OVL + merge_tu
_TABLE.update({(True, 32, 8, 16, 2, 1): ('wv9', (4, (64, 6, 2, 1, 0), 't'))})  # r10: sliding verify B32 on WV9
_TABLE.update({(True, 16, 8, 16, 2, 1): ('wv9', (8, (64, 6, 2, 1, 0), 't'))})  # r10 stage B: sliding verify B16 on WV9
_TABLE.update({(True, 1, 1, 16, 2, 1): ('sl', (16, 0, 8, 1, 1)), (False, 1, 1, 16, 2, 1): ('sl', (2, 0, 8, 132, 1))})  # r12 (r12/mk_r12frozen.py --push-b1): push merge at sliding / full decode B1 (lab R12-1 b713e7fa: x1.056 / x1.024 paired, bitwise identical)
_TABLE_R12A = dict(_TABLE)  # r12: the F-a12 routes (fallback if a PIPE geometry cannot be scheduled)
_TABLE.update({(False, 1, 1, 16, 2, 1): ('sl', (2, 0, 8, 66, 1, 1))})  # r12 --pipe f1=2,0,8,66,1,1: SL decode PIPE (per-tile cp.async mbarriers) entries (lab R12-2 c063e953)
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


def _table_choice(cfg, pt_shape, tab=None):
    c = (_TABLE if tab is None else tab).get(_shape_key(cfg))
    if c is None:
        return None
    window = cfg["window"]
    max_tok = pt_shape[1] * cfg["page_size"]
    span = min(max_tok, window) if window else max_tok
    return c if 0.8 <= span / _TUNED_SPAN[window > 0] <= 1.25 else None


def _choice(cfg, pt_shape):
    c = _choice0(cfg, pt_shape)
    if c[0] == "sl" and len(c[1]) > 5 and c[1][5] and not _sl_usable(cfg, pt_shape, c[1]):
        # r12: PIPE geometry not schedulable -> the F-a12 route of this shape (else the same config without PIPE)
        c = _table_choice(cfg, pt_shape, _TABLE_R12A) or ("sl", c[1][:5])
    if c[0] == "sl" and not _sl_usable(cfg, pt_shape, c[1]):
        c = _choice0(cfg, pt_shape, no_sl=True)
    if c[0] == "wv9" and (not _wv9_ok(cfg, c[1]) or (cfg["window"] and len(c[1]) > 2 and not _mt_ok())):
        c = _table_choice(cfg, pt_shape, _TABLE_R8) or _choice0(cfg, pt_shape)
        if c[0] == "wv9":
            c = ("hyb", (0, None)) if _HAS_FA3 else ("k1", _heuristic(cfg, pt_shape))
        if c[0] == "sl" and not _sl_usable(cfg, pt_shape, c[1]):
            c = _choice0(cfg, pt_shape, no_sl=True)
    if c[0] == "wv8" and not (_wv_ok(cfg) and torch.cuda.is_available() and _wv8_module() is not None):
        c = _table_choice(cfg, pt_shape, _TABLE_OLD)
        if c is None or c[0] in ("wv", "wv8"):
            c = ("hyb", (0, None)) if _HAS_FA3 else ("k1", _heuristic(cfg, pt_shape))
    if c[0] == "wv" and not (_wv_ok(cfg) and torch.cuda.is_available() and _wv_module() is not None):
        c = _table_choice(cfg, pt_shape, _TABLE_OLD)
        if c is None or c[0] == "wv":
            c = ("hyb", (0, None)) if _HAS_FA3 else ("k1", _heuristic(cfg, pt_shape))
    return c


def _choice0(cfg, pt_shape, no_sl=False):
    c = FORCE if FORCE is not None else _table_choice(cfg, pt_shape)
    if no_sl and c is not None and c[0] == "sl":
        c = _table_choice(cfg, pt_shape, _TABLE_OLD) if FORCE is None else None
    if c is None and FORCE is None and cfg["window"] and cfg["q_len"] > 1 and 16 <= cfg["batch"] <= 40:
        # r10: sliding verify at 16..40 requests on WV9 (BN64 OVL, 128 // B splits, merge_t, _pre_kernel_r; labs
        # 41c942ba / ff0698ab: B16 x1.05-1.08 (q_len 4, page 16 + kv, ctx 3K too), B24 x1.38, B32 x1.29, B40 x1.78 vs SL;
        # B8 x1.02 stays on SL); _choice falls back to the SL / r8 routes if WV9 is unusable
        w = ("wv9", (128 // cfg["batch"], (64, 6, 2, 1, 0), "t"))
        if torch.cuda.is_available() and _mt_ok() and _wv9_ok(cfg, w[1]):
            c = w
    if (c is None and not no_sl and cfg["window"] and _sl_ok(cfg) and _SL_TRUST["ok"]
            and cfg["batch"] <= _SL_MAXB[cfg["q_len"] > 1]):
        # sliding shapes outside the table: SL (one launch, cluster/DSMEM merge) in the batch range it won
        c = ("sl", _heuristic_sl(cfg, pt_shape))
    if c is None and FORCE is None and not cfg["window"] and cfg["q_len"] > 1 and torch.cuda.is_available():
        # r10: full-layer verify outside the table on WV9 (labs 41c942ba / 67d1cefb): B1 = the frozen BN64 OVL s132
        # (+ wv_merge; x1.55 / x1.58 vs hyb at ctx 50K / 120K); 2..4 requests = BN128 SYNC, 128 // B static splits
        # (+ wv_merge; x1.49 vs hyb, x1.29 at mixed lengths); 5..32 = TU OVL (132 CTAs share the batch's tiles) +
        # merge_tu (needs M2, else the routes below; x1.33-1.40 vs h128, x1.7-3.9 at mixed lengths)
        b = cfg["batch"]
        w = (("wv9", (132, (64, 6, 2, 1, 0))) if b == 1 else
             ("wv9", (128 // b, (128, 4, 2, 0, 0))) if b <= 4 else
             ("wv9", (132, (128, 4, 2, 1, 32), "t")) if (b <= 32 and _mt_ok()) else
             # r11: 33..64 requests (TU scans <= 32): BN128 SYNC, 132 // B splits + merge_t (labs R11-2 e1d4839b /
             # R11-3 1433c34d vs h128: x1.30 B40 c50K, x1.72 B36 c80K, x1.30 B40 c80K, x1.58 B48 c50K, x1.37 B64 c20K);
             # larger batches keep h128
             ("wv9", (132 // b, (128, 4, 2, 0, 0), "t")) if (b <= 64 and _mt_ok()) else None)
        if w is not None and _wv9_ok(cfg, w[1]):
            c = w
    if c is None and cfg["q_len"] > 1 and _HAS_FA3:
        # verify outside the table: FA3 between the fused pre/post kernels won every measured verify shape
        # (C1's verify kernel is 1.7x slower than FA3 at batch 32, K1's 1.3x)
        # Full layers at batch >= 8 use the hdim-128 view (check b1c44eac8f354d78: 165 vs 203 us at B16, 300 vs
        # 387 at B32, FA3's own split count within 0.5% of the best); batch 1 and sliding layers keep the 64-dim
        # call (h128 lost there: 40.6 vs 35.0 us at full B1, 30.6 vs 24.3 at sliding B1).
        c = ("h128", (0, None)) if (not cfg["window"] and cfg["batch"] >= 8 and _h128_ok(cfg)) else ("hyb", (0, None))
    if c is None and _C1_TRUST["ok"] and _c1_ok(cfg) and _c1_module() is not None:
        c = ("c1", _heuristic_c1(cfg, pt_shape))
    if c is not None and c[0] == "h128" and not _h128_ok(cfg):
        c = ("hyb", c[1]) if _HAS_FA3 else None
    if c is None or (c[0] in ("hyb", "h128") and not _HAS_FA3 and FORCE is None) \
            or (c[0] == "c1" and (_c1_module() is None or not _c1_ok(cfg))):
        c = ("k1", _heuristic(cfg, pt_shape))
    return c


def kernel_fn(data):
    c = _choice(data["config"], data["page_table"].shape)
    if c[0] == "hyb":
        return _run_hybrid(data, c[1])
    if c[0] == "h128":
        return _run_h128(data, c[1])
    if c[0] == "c1":
        return _run_c1(data, c[1])
    if c[0] == "wv":
        return _run_wv(data, c[1])
    if c[0] == "wv8":
        return _run_wv8(data, c[1])
    if c[0] == "wv9":
        return _run_wv9(data, c[1])
    if c[0] == "sl":
        return _run_sl(data, c[1])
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
    if c[0] == "wv9":
        return (f"wv9/s{c[1][0]}/bn{c[1][1][0]}/st{c[1][1][1]}/ld{c[1][1][2]}/"
                f"{'ovl' if c[1][1][3] else 'sync'}{'/f' if c[1][1][4] & 16 else ''}"
                f"{'/mt' if len(c[1]) > 2 and c[1][2] == 't' else ''}")
    if c[0] == "wv8":
        return f"wv8/s{c[1][0]}/v{c[1][1]}"
    if c[0] == "wv":
        return f"wv/s{c[1][0]}" + ("/d" if c[1][1] & 1 else "") + ("/f" if c[1][1] & 2 else "")
    if c[0] == "sl":
        return (f"sl/n{c[1][0]}" + (f"/pad{c[1][1] // 1024}k" if c[1][1] else "")
                + (("/m3" if c[1][2] == 3 else f"/w{c[1][2]}") if len(c[1]) > 2 and c[1][2] != 8 else "")
                + (f"/c{c[1][3]}" if len(c[1]) > 3 and c[1][3] > 1 else "")
                + ("/p" if len(c[1]) > 4 and c[1][4] else "") + ("/q" if len(c[1]) > 5 and c[1][5] else ""))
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
            if any(r[1] == c for r in res):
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
                res.append((t, c, err))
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
        res.sort(key=lambda r: r[0])
        if res:
            table[(sliding, batch, length, 16, 2, 1)] = res[0][1]
        kvb = int(data["seq_lens"].clamp(max=2047 if sliding else 1 << 30).sum()) * 256
        if res:
            info.append(f"bw={kvb / res[0][0] / 1e6:.2f}TB/s")
        bt = next((t for t, c, e in res if c == base), float("nan"))
        lines.append(f"{'slide' if sliding else 'full '} B{batch:<2} L{length} | check2-choice {bt:.2f} {' '.join(info)}"
                     f" | n={len(res)} | " + " ".join(f"{t:.2f}:{_fmt(c)}:{e:.3f}" for t, c, e in res[:7]))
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



def _tune_sl(budget=150.0):
    """Sliding scored shapes: the r2a_frozen choice vs SL configs, judge-like timing (graph replay, cold L2).
    Each config is self-checked against an FP32 torch reference first (SL keeps q in f16)."""
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    lines, bad, table = [f"[sl-cal] empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"], [], {}
    sl_ok = _sl_module() is not None
    pad1 = 120 * 1024  # > half the SM's smem: one CTA per SM
    if sl_ok:  # max co-resident clusters (L, cluster size, smem)
        occ = [(l_, n_, sm_, w_, _sl_module().sl_clusters(l_, n_, sm_, w_)) for l_, n_, sm_, w_ in
               ((1, 16, 34816, 8), (1, 16, pad1, 8), (1, 8, 67584, 8), (1, 8, 67584, 3), (1, 16, 34816, 3),
                (1, 4, 133120, 8), (8, 16, 57344, 8), (8, 8, 90112, 8), (8, 4, 155648, 8), (8, 8, 90112, 16),
                (8, 4, 155648, 16), (8, 6, 90112, 8), (8, 7, 90112, 8), (1, 6, 90112, 8))]
        lines.append("[sl-occ] " + " ".join(f"L{a}/n{b}/{c // 1024}k/w{w}:{d}" for a, b, c, w, d in occ))
    cfgs = {
        (1, 1): [(16, 0), (8, 0), (16, pad1), (4, 0), (12, 0), (16, 0, 8, 1, 1), (8, 0, 8, 1, 1), (12, 0, 8, 1, 1)],
        (16, 1): [(8, 0), (16, 0), (4, 0), (6, 0), (6, 0, 8, 1, 1), (8, 0, 8, 1, 1), (5, 0)],
        (32, 1): [(8, 0), (6, 0), (7, 0), (5, 0), (6, 0, 8, 1, 1), (7, 0, 8, 1, 1), (8, 0, 3)],
        (1, 8): [(16, 0), (8, 0), (16, pad1), (4, 0), (16, 0, 16), (8, 0, 16), (12, 0), (16, 0, 8, 2), (8, 0, 8, 4),
                 (16, 0, 16, 2)],
        (16, 8): [(8, 0), (16, 0), (4, 0), (8, 0, 16), (16, 0, 16), (6, 0), (5, 0), (6, 0, 16)],
        (32, 8): [(8, 0), (4, 0), (16, 0), (4, 0, 16), (8, 0, 16), (6, 0), (7, 0), (5, 0), (6, 0, 16)],
        # full layers, batch 1 (r4): (cluster, pad, warps, clusters per request)
        ("f", 1, 1): [(2, 0, 8, 132), (8, 0, 8, 30), (16, 0, 8, 14), (2, 0, 8, 132, 1), (8, 0, 8, 30, 1),
                      (4, 0, 8, 66, 1), (4, 0, 3, 90)],
        ("f", 1, 8): [(4, 0, 16, 30), (8, 0, 8, 30), (16, 0, 8, 14), (4, 0, 16, 33), (6, 0, 16, 22)],
    }
    for si, (sliding, batch, length) in enumerate(((True, 1, 1), (True, 1, 8), (True, 16, 1), (True, 16, 8),
                                                   (True, 32, 1), (True, 32, 8), (False, 1, 1), (False, 1, 8))):
        if time.time() - t0 > budget:
            lines.append(f"[skip] {'slide' if sliding else 'full'} B{batch} L{length}: budget")
            continue
        key = (sliding, batch, length, 16, 2, 1)
        data = _synth(batch, length, sliding, dev, seed=101 + si)
        win = data["config"]["window"]
        bs = sorted({0, batch - 1})
        res = []
        occs = []

        def trial(c, rr=False):
            try:
                if c[0] == "sl":
                    if not _sl_usable(data["config"], data["page_table"].shape, c[1]):
                        bad.append(f"NOFIT {_fmt(c)} B{batch}L{length}")
                        return None
                    gm = _sl_geom(dev, length, win, data["page_table"].shape[1], *c[1])
                    if gm[0] != c[1][0]:  # the geometry moved to another cluster size: record what runs
                        c = ("sl", (gm[0],) + tuple(c[1][1:]))
                        if not rr and any(r[1] == c for r in res):
                            return None
                    if not rr:
                        occs.append(f"{_fmt(c)}:{gm[1] // 1024}k:{_sl_module().sl_clusters(length, gm[0], gm[1], gm[3])}")
                    fn = lambda: _run_sl(data, c[1])  # noqa: E731
                elif c[0] == "hyb":
                    fn = lambda: _run_hybrid(data, c[1])  # noqa: E731
                elif c[0] == "c1":
                    fn = lambda: _run_c1(data, c[1])  # noqa: E731
                else:
                    fn = lambda: _run_k1(data, c[1])  # noqa: E731
                if not rr:
                    out = fn()
                    torch.cuda.synchronize()
                    err, kerr = _self_check(data, out, bs, qf8=c[0] != "sl")
                    lim = 0.06 if c[0] == "hyb" else 0.03
                    if not (err < lim and kerr < 0.1):
                        bad.append(f"BAD {_fmt(c)} B{batch}L{length} err={err:.3g}/{kerr:.3g}")
                        if c[0] == "sl":
                            _SL_TRUST["ok"] = False
                        return None
                t = _graph_time(fn, flush)
                res.append((t, c, rr))
                return t
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR {_fmt(c)} B{batch}L{length}: {type(e).__name__}: {str(e)[:120]}")
                return None

        base = _TABLE_OLD.get(key)
        if base is not None and (base[0] != "hyb" or _HAS_FA3):
            trial(base)
        if sl_ok:
            for sc in cfgs[(batch, length) if sliding else ("f", batch, length)]:
                trial(("sl", sc))
        first = sorted((r for r in res if not r[2]), key=lambda r: r[0])
        # re-time the incumbent and the two best SL configs (alternating) to reduce noise
        sls = [r[1] for r in first if r[1][0] == "sl"][:2]
        for _ in range(2):
            for c in ([base] if base is not None and any(r[1] == base for r in first) else []) + sls:
                trial(c, rr=True)
        agg = {}
        for t, c, _ in res:
            agg.setdefault(c, []).append(t)
        ranked = sorted(((sorted(v)[len(v) // 2], c, len(v)) for c, v in agg.items()), key=lambda x: x[0])
        if ranked:
            table[key] = ranked[0][1]
        bt = next((t for t, c, n in ranked if c == base), float("nan"))
        lines.append(f"{'slide' if sliding else 'full'} B{batch:<2} L{length} | old {_fmt(base) if base else '-'} {bt:.2f} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}(x{n})" for t, c, n in ranked[:12]))
        lines.append(f"[sl-occ] B{batch} L{length} " + " ".join(occs))
        del data
        torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"[tune-sl] {time.time() - t0:.1f}s torch {torch.__version__} fa3={_HAS_FA3} {torch.cuda.get_device_name()}",
          flush=True)
    print("\n".join(lines), flush=True)
    print(f"[tune-sl] {len(bad)} rejected: " + " | ".join(bad[:12]) + f" | sl trusted={_SL_TRUST['ok']}", flush=True)
    if not _SL_TRUST["ok"]:
        table = {k: v for k, v in table.items() if v[0] != "sl"}
    print(f"[sl-table] {table!r}", flush=True)
    return table


# ------------------------------------------------------------------- WV (lab only, r4): WGMMA full-layer verify
_WV_CU = r'''// WV: full-layer verify (q_len <= 8), Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache, on sm_90a WGMMA.
//   After the hybrid's pre-kernel (q -> FP8 E4M3 [T][16][64], new K/V rows stored in the cache), one CTA per
//   (split, request), 2 warpgroups = the 2 kv heads. Each warpgroup owns M = 64 rows (8 tokens x 8 q heads,
//   row r = token * 8 + head) and runs over 64-key tiles:
//     S = Q K^T     wgmma m64n64k32 e4m3 x 2 (Q and K from swizzled smem, K rows = 128 B = both kv heads)
//     online softmax in registers (FP32), P -> f16 (A operand from registers)
//     O += P V      wgmma m64n64k16 f16 x 4 (V converted per tile to f16 V^T [64 dims][64 keys] in smem)
//   K/V tiles: cp.async 16-byte chunks of 128-byte rows (one page-table lookup per key) into a STAGES ring,
//   128B-swizzled (the layout wgmma reads with SWIZZLE_128B descriptors).
//   Partials (normalized o, lse) -> workspace; wv_merge (PDL) merges the splits and applies
//   RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
// WV_EMU (any sm_80+): the same smem layouts and data flow with mma.sync instead of wgmma (local testing).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv {

struct Params {
  const uint8_t* q8;         // [B*L][16][64] fp8 (pre-kernel: rms(q), E4M3); unused with FUSE
  uint8_t* kc;               // [rows][128] fp8 (FUSE: the new rows are written here)
  uint8_t* vc;
  const long long* loc;      // [B*L] cache rows of the new tokens (FUSE)
  const int* pt;             // [B][stride_pt]
  const int* seq;            // [B] cached tokens (the L new ones follow)
  const __nv_bfloat16* qkv;  // [B*L][stride_tok] (gate for the merge)
  const float* ksc;
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  float* ws;                 // [B*nsplit][128][64]
  float* wsl;                // [B*nsplit][128]
  int L, stride_pt, page_lg, nsplit, stride_tok;
  int window;                // 0 = full layer; else sliding: token j attends [max(seq + j - (window - 1), 0), seq + j]
  const float* invf;         // [32] RoPE inverse frequencies (FUSE, sliding layers), nullptr = no RoPE
  float sm_log2, eps;
};

#ifndef WV_STAGES
#define WV_STAGES 4  // the emulation build (99 KB smem parts) uses 3
#endif
constexpr int STAGES = WV_STAGES;
constexpr int TILE_B = 8192;  // 64 keys x 128 B
constexpr float POFF = 8.f;

WDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
WDEV void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
WDEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
WDEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
WDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
WDEV void bar_wg(int id) { asm volatile("bar.sync %0, 128;\n" ::"r"(id) : "memory"); }
// 128B swizzle: 16-byte chunk c of 128-byte row r (tile base 1024-aligned)
WDEV uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
WDEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
WDEV uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
WDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
WDEV uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
WDEV void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
// interleaved RoPE of 8 dims (4 pairs, inverse frequencies iv) at position pos: fp32 angle as the reference,
// reduced mod 2 pi in fp64, then the MUFU sin/cos
WDEV void rope8(float (&x)[8], const float* invf, int c8, float pos) {
  const float4 iv = __ldg(reinterpret_cast<const float4*>(invf) + c8);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k], x1 = x[2 * k + 1];
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}
// RMSNorm over 64 values held by 8 consecutive lanes (8 each)
WDEV void rms8(float (&x)[8], float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
}
WDEV void cvt_e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
}

#ifndef WV_EMU
// ---------------------------------------------------------------------------------------------- wgmma
// smem matrix descriptor: K-major, SWIZZLE_128B, 8-row groups 1024 B apart (SBO), LBO unused (1)
WDEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
WDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
WDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
WDEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

#define WV_D32(d)                                                                                          \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),   \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),  \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

// D (+)= A[64x32 e4m3] * B[32x64 e4m3]^T (both K-major in smem)
WDEV void wg_qk(float (&d)[32], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : WV_D32(d)
      : "l"(da), "l"(db), "r"(accum));
}
// D += A[64x16 f16, registers] * B[16x64 f16] (B K-major in smem: V^T rows)
WDEV void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : WV_D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// keep the compiler from moving accumulator registers across async wgmma (as cutlass warpgroup_fence_operand)
WDEV void fence_regs(float (&d)[32]) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i])::"memory");
}
#else
// ---------------------------------------------------------------------------------------------- emulation
WDEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
WDEV void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
WDEV void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// rows of this warp: 16 w4 .. +15 of a [64][128 B] swizzled tile; byte column base cb (32-byte k-step)
WDEV void emu_qk(float (&d)[32], uint32_t qb, uint32_t kb, int cb, int w4, int lane, bool accum) {
  if (!accum)
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] = 0.f;
  const int mi = lane >> 3, rr = lane & 7;
  uint32_t a0, a1, a2, a3;
  {
    const int r = 16 * w4 + rr + 8 * (mi & 1);
    ldsm_x4(qb + swz(r, (cb >> 4) + (mi >> 1)), a0, a1, a2, a3);
  }
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(kb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a0, a1, a2, a3, b0, b1);
    mma_e4m3(&d[4 * nt + 4], a0, a1, a2, a3, b2, b3);
  }
}
WDEV void emu_pv(float (&d)[32], const uint32_t (&a)[4], uint32_t vtb, int ks, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, 2 * ks + (mi & 1)), b0, b1, b2, b3);
    mma_f16(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_f16(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
}
#endif

// smem: [0, STAGES*16K): ring of {K tile, V tile} (8 KB each); then V^T f16 [2 heads][64 dims][64 keys] (16 KB);
//       then Q fp8 [64 rows = token*8 + head][128 B = kv head 0 | kv head 1] (8 KB)
// DEFER: V^T double-buffered and the PV wgmma of tile k left in flight until tile k+1's single wait (it overlaps
// the next tile's barrier, load issue, QK issue and V conversion).
// FUSE: no pre-kernel: q RMSNorm -> E4M3 straight into the Q tile; the CTA whose tile holds a new token normalizes /
// quantizes its K and V, stores them at cache_loc and writes the same bytes into the landed smem tile.
template <bool DEFER, bool FUSE>
__global__ void __launch_bounds__(256, 2) wv_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t smraw[];
  // wgmma's 128B swizzle acts on absolute smem address bits: tiles must sit on 1024-byte boundaries
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kh = warp >> 2, w4 = warp & 3;  // warpgroup = kv head; warp's rows 16 w4 .. +15
  const int g = lane >> 2, t = lane & 3;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wv_merge may launch (it waits for us)
  const uint32_t sb = smem_u32(sm);
  const uint32_t vtb0 = sb + STAGES * 2 * TILE_B, qb = vtb0 + (DEFER ? 4 : 2) * TILE_B;
  const int seq = __ldg(p.seq + b);
  const int ntot = seq + L;
  // keys [lo, ntot): sliding layers start at token 0's window
  const int lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  const int ntile = (ntot - lo + 63) >> 6;
  const int t_lo = (sp * ntile) / p.nsplit, nt_ = ((sp + 1) * ntile) / p.nsplit - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  const int pmask = (1 << p.page_lg) - 1;

  // ---- q tile: 512 chunks of 16 B (row r = j*8 + gh, chunk c: kv head c >> 2, dims 16 (c & 3) ..), zero rows j >= L
  if (!FUSE) {
#pragma unroll
    for (int u = 0; u < 2; u++) {
      const int q = tid + 256 * u, r = q >> 3, c = q & 7, j = r >> 3, gh = r & 7;
      const bool ok = j < L;
      cp_async16(qb + swz(r, c), p.q8 + (ok ? ((size_t)(b * L + j) * 16 + (c >> 2) * 8 + gh) * 64 + 16 * (c & 3) : 0), ok);
    }
  } else {  // item (q row qr = j*16 + h, 8 dims 8 c8): bf16 -> RMSNorm -> E4M3 (8 bytes) into the swizzled Q tile
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int qr = (tid >> 3) + 32 * u, c8 = tid & 7, j = qr >> 4, h = qr & 15;
      float x[8];
      bf16x8(j < L ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + h * 64 + 8 * c8)
                   : make_uint4(0u, 0u, 0u, 0u), x);
      rms8(x, p.eps);
      if (p.invf != nullptr) rope8(x, p.invf, c8, (float)(seq + j));
      const uint2 w = j < L ? make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]))
                            : make_uint2(0u, 0u);
      const int r = j * 8 + (h & 7), ch = 4 * (h >> 3) + (c8 >> 1);
      *reinterpret_cast<uint2*>(sm + (qb - sb) + r * 128 + ((ch ^ (r & 7)) << 4) + 8 * (c8 & 1)) = w;
    }
    fence_async_smem();  // Q writes -> async proxy (ordered for the other threads by the first tile's barrier)
  }
  cp_commit();
  // ---- K/V tile issue: thread = (key kr = tid >> 2, chunks 2 (tid & 3), +1)
  const int kr = tid >> 2, kc0 = 2 * (tid & 3);
  // page-table entries are loaded PTD tiles before their cp.async is issued (the load's DRAM latency would
  // otherwise stall every tile's issue); pte(k) = the page of this thread's key in tile k (-1: zero-fill); only the
  // raw load is carried between iterations, the row is formed at issue time
  auto pte = [&](int k) -> int {
    const int i = lo + (t_lo + k) * 64 + kr;
    if (k >= nt_ || i >= (FUSE ? seq : ntot)) return -1;  // FUSE: new-token rows are zero-filled, patched after landing
    return __ldg(ptr + (i >> p.page_lg));
  };
  // all prologue page-table loads first (independent DRAM round trips in flight together), then the issues
  int pt0[STAGES - 1];
#pragma unroll
  for (int k = 0; k < STAGES - 1; k++) pt0[k] = pte(k);
  int pt_a = pte(STAGES - 1), pt_b = pte(STAGES);  // tiles STAGES-1 and STAGES (the loop's first two issues)
  auto issue_row = [&](int k, int prow) {
    if (k < nt_) {
      const bool ok = prow >= 0;
      const size_t row = ok ? ((size_t)prow << p.page_lg) + ((lo + (t_lo + k) * 64 + kr) & pmask) : 0;
      const uint32_t kd = sb + (k % STAGES) * 2 * TILE_B;
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int c = kc0 + cc;
        cp_async16(kd + swz(kr, c), p.kc + row * 128 + 16 * c, ok);
        cp_async16(kd + TILE_B + swz(kr, c), p.vc + row * 128 + 16 * c, ok);
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int k = 0; k < STAGES - 1; k++) issue_row(k, pt0[k]);

  const float sc = p.sm_log2 * __ldg(p.ksc);
  const int j0 = 2 * w4, j1 = 2 * w4 + 1;  // tokens of rows g (j0) and g + 8 (j1)
  const int hi0 = seq + j0, hi1 = seq + j1;  // last visible key index of each row's token
  // first visible key index of each row's token (sliding), and the largest one over the block (mask bound)
  const int lo0 = p.window ? max(seq + j0 - (p.window - 1), 0) : 0, lo1 = p.window ? max(seq + j1 - (p.window - 1), 0) : 0;
  const int lomax = p.window ? max(seq + L - 1 - (p.window - 1), 0) : 0;
  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  const uint32_t vtbh = vtb0 + kh * (DEFER ? 2 : 1) * TILE_B;
  uint32_t pa[4][4];  // P (f16 A fragments); with DEFER read by the in-flight PV until the next wait
#pragma unroll
  for (int i = 0; i < 4; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;

#pragma unroll 1
  for (int k = 0; k < nt_; k++) {
    cp_wait<STAGES - 2>();  // this thread's copies of tile k (and q) landed
    fence_async_smem();     // ... and are visible to the async proxy (wgmma)
    __syncthreads();        // everyone's copies of tile k; everyone is done with tile k - 1 (its slot, V^T)
    issue_row(k + STAGES - 1, pt_a);  // into the slot of tile k - 1
    pt_a = pt_b;
    pt_b = pte(k + STAGES + 1);
    const uint32_t kb = sb + (k % STAGES) * 2 * TILE_B, vb = kb + TILE_B;
    const uint32_t vtb = vtbh + (DEFER ? (k & 1) * TILE_B : 0);
    if (FUSE) {
      const int ti0 = lo + (t_lo + k) * 64;
      if (ti0 + 63 >= seq && ti0 < ntot) {  // uniform: this tile holds new tokens; warp j = token j
        const int j = warp, which = lane >> 3, c8 = lane & 7;  // which: k head 0, k head 1, v head 0, v head 1
        const int i = seq + j;
        if (j < L && i >= ti0 && i < ti0 + 64) {
          float x[8];
          bf16x8(*reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + 16 * 64 +
                                                 (which >> 1) * 128 + (which & 1) * 64 + 8 * c8), x);
          float xn[8];
#pragma unroll
          for (int e = 0; e < 8; e++) xn[e] = x[e];
          rms8(xn, p.eps);  // every lane (converged shuffles); the k groups keep the normalized values
          if (p.invf != nullptr) rope8(xn, p.invf, c8, (float)i);
          const bool is_k = which < 2;
          const float rsc = __frcp_rn(is_k ? __ldg(p.ksc) : __ldg(p.vsc));
          float y[8];
#pragma unroll
          for (int e = 0; e < 8; e++) y[e] = (is_k ? xn[e] : x[e]) * rsc;
          const uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
          const int col = (which & 1) * 64 + 8 * c8;
          *reinterpret_cast<uint2*>((which < 2 ? p.kc : p.vc) + p.loc[b * L + j] * 128 + col) = w;
          const int rr = i - ti0;
          *reinterpret_cast<uint2*>(sm + (kb - sb) + (which < 2 ? 0 : TILE_B) + rr * 128 +
                                    (((col >> 4) ^ (rr & 7)) << 4) + (col & 15)) = w;
        }
        fence_async_smem();
        __syncthreads();
      }
    }
    float s[32];
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    wg_qk(s, desc_sw128(qb + 64 * kh), desc_sw128(kb + 64 * kh), 0);
    wg_qk(s, desc_sw128(qb + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    wg_commit();
    fence_regs(s);
#endif
    // V tile (this kv head) -> f16 V^T [64 dims][64 keys]: thread (key pair kp, dim group dg of 16)
    {
      const int i128 = tid & 127, kp = i128 & 31, dg = i128 >> 5;
      const int ka = 2 * kp, kb2 = 2 * kp + 1;
      const uint4 va = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(ka, 4 * kh + dg));
      const uint4 vv = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(kb2, 4 * kh + dg));
      const uint32_t wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        uint32_t al, ah, bl, bh;  // dims 4q, 4q+1 (lo) and 4q+2, 4q+3 (hi) of keys ka / kb2
        cvt_e4m3x4(wa[q], al, ah);
        cvt_e4m3x4(wb[q], bl, bh);
        const int d = 16 * dg + 4 * q;
        const uint32_t base = (vtb - sb);
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const uint32_t x = e < 2 ? al : ah, y = e < 2 ? bl : bh;
          const uint32_t pr = (e & 1) ? prmt(x, y, 0x7632) : prmt(x, y, 0x5410);
          const int row = d + e;
          *reinterpret_cast<uint32_t*>(sm + base + row * 128 + ((((kp >> 2)) ^ (row & 7)) << 4) + 4 * (kp & 3)) = pr;
        }
      }
    }
    fence_async_smem();  // V^T writes -> async proxy
    bar_wg(1 + kh);      // the warpgroup's V^T is complete
#ifndef WV_EMU
    wg_wait0();  // QK of this tile (and with DEFER the PV of the previous one)
    fence_regs(s);
    if (DEFER) {
      fence_regs(o);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) asm volatile("" : "+r"(pa[i][e])::"memory");
    }
#else
    emu_qk(s, qb, kb, 64 * kh, w4, lane, false);
    emu_qk(s, qb, kb, 64 * kh + 32, w4, lane, true);
#endif
    // ---- mask (tile holds keys past a row's last visible one), online softmax
    const int i0 = lo + (t_lo + k) * 64;
    if (i0 + 63 > seq || i0 < lomax) {
#pragma unroll
      for (int nt = 0; nt < 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int i = i0 + 8 * nt + 2 * t + e;
          if (i > hi0 || i < lo0) s[4 * nt + e] = WNEG_INF;
          if (i > hi1 || i < lo1) s[4 * nt + 2 + e] = WNEG_INF;
        }
    }
    float mx0 = WNEG_INF, mx1 = WNEG_INF;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
    const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
    const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
    m0 = mn0;
    m1 = mn1;
    l0 *= al0;
    l1 *= al1;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      o[4 * nt] *= al0;
      o[4 * nt + 1] *= al0;
      o[4 * nt + 2] *= al1;
      o[4 * nt + 3] *= al1;
    }
    const float nb0 = POFF - mu0, nb1 = POFF - mu1;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const float p0 = ex2(fmaf(s[4 * nt], sc, nb0)), p1 = ex2(fmaf(s[4 * nt + 1], sc, nb0));
      const float p2 = ex2(fmaf(s[4 * nt + 2], sc, nb1)), p3 = ex2(fmaf(s[4 * nt + 3], sc, nb1));
      l0 += p0 + p1;
      l1 += p2 + p3;
      pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
    }
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ks++) wg_pv(o, pa[ks], desc_sw128(vtb + 32 * ks));
    wg_commit();
    if (!DEFER) {
      wg_wait0();
      fence_regs(o);
    }
#else
#pragma unroll
    for (int ks = 0; ks < 4; ks++) emu_pv(o, pa[ks], vtb, ks, lane);
#endif
  }
#ifndef WV_EMU
  if (DEFER) {
    wg_wait0();
    fence_regs(o);
  }
#endif
  cp_wait<0>();
  // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const size_t slot0 = (size_t)(b * p.nsplit + sp) * 128;
  const float i0v = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1v = l1 > 0.f ? __frcp_rn(l1) : 0.f;
  if (j0 < L) {
    const size_t r = slot0 + j0 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt] * i0v, o[4 * nt + 1] * i0v);
    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POFF : WNEG_INF;
  }
  if (j1 < L) {
    const size_t r = slot0 + j1 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) =
          make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF : WNEG_INF;
  }
}

WDEV float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
WDEV float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// split merge + RMSNorm(o * v_scale) x sigmoid(gate) -> bf16; grid B * L * 16 (one CTA per row), 256 threads
constexpr int MG_MAXP = 6;
__global__ void __launch_bounds__(256) wv_merge(const Params p) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h, ncl = p.nsplit;
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const size_t base = (size_t)b * ncl * 128 + row;
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = WNEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * 128;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = WNEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == WNEG_INF ? 0.f : m;
  float ov[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      ov[0] += w * xa[u].x;
      ov[1] += w * xa[u].y;
      ov[2] += w * xa[u].z;
      ov[3] += w * xa[u].w;
      ov[4] += w * xb[u].x;
      ov[5] += w * xb[u].y;
      ov[6] += w * xb[u].z;
      ov[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = ov[e];
  __syncthreads();
  if (tid < 8) {
    float M = WNEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == WNEG_INF ? 0.f : M;
    float dd = 0.f, oo[8];
#pragma unroll
    for (int e = 0; e < 8; e++) oo[e] = 0.f;
#pragma unroll 4
    for (int q = 0; q < 32; q++) {
      const float* r = red[q][c8];
      const float w = ex2(r[0] - mv);
      dd += w * r[1];
#pragma unroll
      for (int e = 0; e < 8; e++) oo[e] += w * r[2 + e];
    }
    const float inv = dd > 0.f ? vsc * __frcp_rn(dd) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      oo[e] *= inv;
      ss += oo[e] * oo[e];
    }
    ss += __shfl_xor_sync(0xffu, ss, 1);
    ss += __shfl_xor_sync(0xffu, ss, 2);
    ss += __shfl_xor_sync(0xffu, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gh2 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    float gt[8];
    {
      float2 f;
      f = __bfloat1622float2(gh[0]); gt[0] = f.x; gt[1] = f.y;
      f = __bfloat1622float2(gh[1]); gt[2] = f.x; gt[3] = f.y;
      f = __bfloat1622float2(gh2[0]); gt[4] = f.x; gt[5] = f.y;
      f = __bfloat1622float2(gh2[1]); gt[6] = f.x; gt[7] = f.y;
    }
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * 1024 + h * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
}

}  // namespace wv

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

constexpr int WV_SMEM0 = wv::STAGES * 2 * wv::TILE_B + 2 * wv::TILE_B + 8192 + 1024;
constexpr int WV_SMEM1 = wv::STAGES * 2 * wv::TILE_B + 4 * wv::TILE_B + 8192 + 1024;

void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, at::Tensor qkv,
               at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, int64_t L,
               int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps,
               int64_t variant, int64_t window, at::Tensor invf, int64_t rope) {
  static bool attr[4] = {false, false, false, false};
  const int vi = (int)(variant & 3);
  if (!attr[vi]) {
    if (vi == 0)
      C10_CUDA_CHECK(cudaFuncSetAttribute(wv::wv_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, WV_SMEM0));
    else if (vi == 1)
      C10_CUDA_CHECK(cudaFuncSetAttribute(wv::wv_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, WV_SMEM1));
    else if (vi == 2)
      C10_CUDA_CHECK(cudaFuncSetAttribute(wv::wv_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, WV_SMEM0));
    else
      C10_CUDA_CHECK(cudaFuncSetAttribute(wv::wv_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, WV_SMEM1));
    attr[vi] = true;
  }
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv::MG_MAXP, "WV: nsplit out of range");
  wv::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = reinterpret_cast<float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.L = (int)L;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "WV: page size must be a power of two");
  p.page_lg = lg;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.window = (int)window;
  p.invf = rope ? reinterpret_cast<const float*>(invf.data_ptr()) : nullptr;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)nsplit, (unsigned)B);
  if (variant == 1)
    wv::wv_kernel<true, false><<<grid, 256, WV_SMEM1, stream>>>(p);
  else if (variant == 2)
    wv::wv_kernel<false, true><<<grid, 256, WV_SMEM0, stream>>>(p);
  else if (variant == 3)
    wv::wv_kernel<true, true><<<grid, 256, WV_SMEM1, stream>>>(p);
  else
    wv::wv_kernel<false, false><<<grid, 256, WV_SMEM0, stream>>>(p);
  C10_CUDA_CHECK(cudaGetLastError());
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv::wv_merge, p));
}
'''
_WV_DECL = ("void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
            "at::Tensor qkv, "
            "at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, int64_t L, "
            "int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, int64_t variant, "
            "int64_t window, at::Tensor invf, int64_t rope);")
_WV = {"mod": None, "err": None}


def _wv_module():
    if _WV["mod"] is None and _WV["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            tag = hashlib.sha1((_WV_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV["mod"] = load_inline(name=f"ad_wv_{tag}", cpp_sources=_WV_DECL, cuda_sources=_WV_CU,
                                     functions=["wv_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"[wv] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv] build failed: {_WV['err']}", flush=True)
    return _WV["mod"]


def _wv_ok(cfg):
    # full layers, and (r4) sliding windows up to 4096 (RoPE in the fused prologue or the pre-kernel)
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 0 <= cfg["window"] <= 4096 and 2 <= cfg["q_len"] <= 8
            and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0)


# WV config: (splits per request, variant: bit 0 = PV deferred one tile with V^T double-buffered, bit 1 = fused
# prologue: q norm/quantize and the new K/V rows in the kernel, no pre-kernel)
def _run_wv(data, wc):
    nsplit, variant = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = qkv if variant & 2 else _pre(data)  # pre-kernel: q -> E4M3 [T][16][64], new K/V -> cache
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv_module().wv_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                           data["k_scale"],
                           data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit, qkv.stride(1),
                           cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant, cfg["window"],
                           _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])))
    return out


# ------------------------------------------------------------------- WV8 (r8): WGMMA full verify, round-8 variants
# r8/wv8.cu = the WV kernel above with variant bits as template parameters: 1 DEFER, 4 LAZY (o/l rescaled only when a
# row max grows by > TAU), 2 FUSE (no pre-kernel), 512 FP8PV (P -> E4M3 as FA3, V^T kept fp8: in-smem byte transpose with keys permuted to the
# wgmma A-fragment order, PV m64n64k32 e4m3), 1024 one more ring stage, 2048/4096 exp2 of 25%/50% of the scores on the
# FMA pipe (degree-3 polynomial, rel err 2e-4). A separate build (ad_wv8_*); only the variants frozen in _TABLE are
# compiled. Used for: fB1L8 -> s132/v25089
_WV8_CU = r'''// WV: full-layer verify (q_len <= 8), Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache, on sm_90a WGMMA.
//   After the hybrid's pre-kernel (q -> FP8 E4M3 [T][16][64], new K/V rows stored in the cache), one CTA per
//   (split, request), 2 warpgroups = the 2 kv heads. Each warpgroup owns M = 64 rows (8 tokens x 8 q heads,
//   row r = token * 8 + head) and runs over 64-key tiles:
//     S = Q K^T     wgmma m64n64k32 e4m3 x 2 (Q and K from swizzled smem, K rows = 128 B = both kv heads)
//     online softmax in registers (FP32), P -> f16 (A operand from registers)
//     O += P V      wgmma m64n64k16 f16 x 4 (V converted per tile to f16 V^T [64 dims][64 keys] in smem)
//   K/V tiles: cp.async 16-byte chunks of 128-byte rows (one page-table lookup per key) into a STAGES ring,
//   128B-swizzled (the layout wgmma reads with SWIZZLE_128B descriptors).
//   Partials (normalized o, lse) -> workspace; wv_merge (PDL) merges the splits and applies
//   RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
// WV_EMU (any sm_80+): the same smem layouts and data flow with mma.sync instead of wgmma (local testing).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv8 {

struct Params {
  const uint8_t* q8;         // [B*L][16][64] fp8 (pre-kernel: rms(q), E4M3); unused with FUSE
  uint8_t* kc;               // [rows][128] fp8 (FUSE: the new rows are written here)
  uint8_t* vc;
  const long long* loc;      // [B*L] cache rows of the new tokens (FUSE)
  const int* pt;             // [B][stride_pt]
  const int* seq;            // [B] cached tokens (the L new ones follow)
  const __nv_bfloat16* qkv;  // [B*L][stride_tok] (gate for the merge)
  const float* ksc;
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  float* ws;                 // [B*nsplit][128][64]
  float* wsl;                // [B*nsplit][128]
  int L, stride_pt, page_lg, nsplit, stride_tok;
  int window;                // 0 = full layer; else sliding: token j attends [max(seq + j - (window - 1), 0), seq + j]
  const float* invf;         // [32] RoPE inverse frequencies (FUSE, sliding layers), nullptr = no RoPE
  float sm_log2, eps;
  long long* prof;           // PROF: [grid][2 warpgroups][8] clock64 phase sums (nullptr otherwise)
};

#ifndef WV_STAGES
#define WV_STAGES 4  // the emulation build (99 KB smem parts) uses 3
#endif
constexpr int STAGES = WV_STAGES;
constexpr int TILE_B = 8192;  // 64 keys x 128 B
constexpr float POFF = 8.f;

WDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
WDEV void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
WDEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
WDEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
WDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
WDEV void bar_wg(int id) { asm volatile("bar.sync %0, 128;\n" ::"r"(id) : "memory"); }
// 128B swizzle: 16-byte chunk c of 128-byte row r (tile base 1024-aligned)
WDEV uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
WDEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// 2^x on the FMA/ALU pipes (no MUFU): round-to-nearest split x = r + f, f in [-0.5, 0.5], degree-3 fit of 2^f
// (max rel err 2e-4, below the f16 / E4M3 rounding of P), exponent added to the bits; x clamped at -126 (masked
// keys: 2^-126 instead of 0, negligible against l >= 1)
WDEV float ex2_poly(float x) {
  x = fmaxf(x, -126.f);
  const float t = x + 12582912.f;
  const float r = t - 12582912.f;
  const float f = x - r;
  float q = fmaf(f, 0.053027354180812836f, 0.24221421778202057f);
  q = fmaf(q, f, 0.6935727000236511f);
  q = fmaf(q, f, 0.9999590516090393f);
  return __int_as_float(__float_as_int(q) + (__float_as_int(t) << 23));
}
WDEV uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
WDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
WDEV uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
WDEV void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
// interleaved RoPE of 8 dims (4 pairs, inverse frequencies iv) at position pos: fp32 angle as the reference,
// reduced mod 2 pi in fp64, then the MUFU sin/cos
WDEV void rope8(float (&x)[8], const float* invf, int c8, float pos) {
  const float4 iv = __ldg(reinterpret_cast<const float4*>(invf) + c8);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k], x1 = x[2 * k + 1];
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}
// RMSNorm over 64 values held by 8 consecutive lanes (8 each)
WDEV void rms8(float (&x)[8], float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
}
WDEV void cvt_e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
}

#ifndef WV_EMU
// ---------------------------------------------------------------------------------------------- wgmma
// smem matrix descriptor: K-major, SWIZZLE_128B, 8-row groups 1024 B apart (SBO), LBO unused (1)
WDEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
WDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
WDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
WDEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

#define WV_D32(d)                                                                                          \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),   \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),  \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

// D (+)= A[64x32 e4m3] * B[32x64 e4m3]^T (both K-major in smem)
WDEV void wg_qk(float (&d)[32], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : WV_D32(d)
      : "l"(da), "l"(db), "r"(accum));
}
// D += A[64x16 f16, registers] * B[16x64 f16] (B K-major in smem: V^T rows)
WDEV void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : WV_D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// D += A[64x32 e4m3, registers] * B[32x64 e4m3] (B K-major in smem: V^T rows, keys permuted, see FP8PV)
WDEV void wg_pv8(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : WV_D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// keep the compiler from moving accumulator registers across async wgmma (as cutlass warpgroup_fence_operand)
WDEV void fence_regs(float (&d)[32]) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i])::"memory");
}
#else
// ---------------------------------------------------------------------------------------------- emulation
WDEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
WDEV void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
WDEV void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// rows of this warp: 16 w4 .. +15 of a [64][128 B] swizzled tile; byte column base cb (32-byte k-step)
WDEV void emu_qk(float (&d)[32], uint32_t qb, uint32_t kb, int cb, int w4, int lane, bool accum) {
  if (!accum)
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] = 0.f;
  const int mi = lane >> 3, rr = lane & 7;
  uint32_t a0, a1, a2, a3;
  {
    const int r = 16 * w4 + rr + 8 * (mi & 1);
    ldsm_x4(qb + swz(r, (cb >> 4) + (mi >> 1)), a0, a1, a2, a3);
  }
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(kb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a0, a1, a2, a3, b0, b1);
    mma_e4m3(&d[4 * nt + 4], a0, a1, a2, a3, b2, b3);
  }
}
// FP8 PV emulation: A = P e4m3 fragments (registers), B = fp8 V^T [64 dims][128 B] rows, byte column base cb
WDEV void emu_pv8(float (&d)[32], const uint32_t (&a)[4], uint32_t vtb, int cb, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_e4m3(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
}
WDEV void emu_pv(float (&d)[32], const uint32_t (&a)[4], uint32_t vtb, int ks, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, 2 * ks + (mi & 1)), b0, b1, b2, b3);
    mma_f16(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_f16(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
}
#endif

// smem: [0, STAGES*16K): ring of {K tile, V tile} (8 KB each); then V^T f16 [2 heads][64 dims][64 keys] (16 KB);
//       then Q fp8 [64 rows = token*8 + head][128 B = kv head 0 | kv head 1] (8 KB)
// DEFER: V^T double-buffered and the PV wgmma of tile k left in flight until tile k+1's single wait (it overlaps
// the next tile's barrier, load issue, QK issue and V conversion).
// FUSE: no pre-kernel: q RMSNorm -> E4M3 straight into the Q tile; the CTA whose tile holds a new token normalizes /
// quantizes its K and V, stores them at cache_loc and writes the same bytes into the landed smem tile.
// r8 VAR bits: 1 DEFER, 2 FUSE, 4 LAZY (rescale o/l only when a row max grows by > TAU), 8 INTV (V e4m3 -> f16 x 2^-8
// by integer ops, no F2FP; o x 256 at the end), 16 D_LOADONLY, 32 D_NOEXP, 64 D_NOVT, 128 D_NOSOFT (16-128 are
// DIAGNOSTICS: wrong results), 256 PROF (clock64 phase sums of warp 0 / 4 lane 0 -> p.prof)
constexpr float TAU = 6.f;
template <int VAR>
__global__ void __launch_bounds__(256, 2) wv_kernel(const Params p) {
  constexpr bool DEFER = VAR & 1, FUSE = VAR & 2, LAZY = VAR & 4, INTV = VAR & 8, D_LO = VAR & 16, D_NOEXP = VAR & 32,
                 D_NOVT = VAR & 64, D_NOSOFT = VAR & 128, PROF = VAR & 256, FP8PV = VAR & 512;
  // FP8PV: P -> E4M3 (as FA3), V^T kept fp8 (byte transpose, keys permuted to the wgmma A-fragment order), PV
  // m64n64k32 e4m3 x 2. P offset: 2^POFF_ <= 448 (with LAZY: 2^(POFF_ + TAU) <= 448)
  constexpr int ST = (VAR & 1024) ? STAGES + 1 : STAGES;
  // XWG (16384): the two warpgroups run the tile's phases in different orders so their MIO-heavy (load issue, V^T)
  // and MUFU-heavy (softmax) work overlap: WG0 issue -> QK -> V^T -> wait -> softmax -> PV, WG1 QK -> wait ->
  // softmax -> issue -> V^T -> PV
  constexpr bool XWG = VAR & 16384;
  constexpr int NEMU = (VAR & 4096) ? 4 : ((VAR & 2048) ? 2 : 0);  // n-tiles (of 8) whose exp2 runs on FMA (2048: 25%, 4096: 50%)  // 1024: one more ring stage (fits 2 CTAs/SM with FP8PV)
  constexpr float TAU_ = FP8PV ? 3.f : TAU;
  constexpr float POFF_ = FP8PV ? (LAZY ? 8.f - TAU_ : 8.f) : POFF;
  long long pr_t = 0, pr_s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define WV8_PT(i)                                      \
  if constexpr (PROF) {                                \
    const long long _c = clock64();                    \
    pr_s[i] += _c - pr_t;                              \
    pr_t = _c;                                         \
  }
  extern __shared__ __align__(1024) uint8_t smraw[];
  // wgmma's 128B swizzle acts on absolute smem address bits: tiles must sit on 1024-byte boundaries
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kh = warp >> 2, w4 = warp & 3;  // warpgroup = kv head; warp's rows 16 w4 .. +15
  const int g = lane >> 2, t = lane & 3;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wv_merge may launch (it waits for us)
  const uint32_t sb = smem_u32(sm);
  const uint32_t vtb0 = sb + ST * 2 * TILE_B, qb = vtb0 + (FP8PV ? (DEFER ? 2 : 1) : (DEFER ? 4 : 2)) * TILE_B;
  const int seq = __ldg(p.seq + b);
  const int ntot = seq + L;
  // keys [lo, ntot): sliding layers start at token 0's window
  const int lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  const int ntile = (ntot - lo + 63) >> 6;
  const int t_lo = (sp * ntile) / p.nsplit, nt_ = ((sp + 1) * ntile) / p.nsplit - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  const int pmask = (1 << p.page_lg) - 1;

  // ---- q tile: 512 chunks of 16 B (row r = j*8 + gh, chunk c: kv head c >> 2, dims 16 (c & 3) ..), zero rows j >= L
  if (!FUSE) {
#pragma unroll
    for (int u = 0; u < 2; u++) {
      const int q = tid + 256 * u, r = q >> 3, c = q & 7, j = r >> 3, gh = r & 7;
      const bool ok = j < L;
      cp_async16(qb + swz(r, c), p.q8 + (ok ? ((size_t)(b * L + j) * 16 + (c >> 2) * 8 + gh) * 64 + 16 * (c & 3) : 0), ok);
    }
  } else {  // item (q row qr = j*16 + h, 8 dims 8 c8): bf16 -> RMSNorm -> E4M3 (8 bytes) into the swizzled Q tile
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int qr = (tid >> 3) + 32 * u, c8 = tid & 7, j = qr >> 4, h = qr & 15;
      float x[8];
      bf16x8(j < L ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + h * 64 + 8 * c8)
                   : make_uint4(0u, 0u, 0u, 0u), x);
      rms8(x, p.eps);
      if (p.invf != nullptr) rope8(x, p.invf, c8, (float)(seq + j));
      const uint2 w = j < L ? make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]))
                            : make_uint2(0u, 0u);
      const int r = j * 8 + (h & 7), ch = 4 * (h >> 3) + (c8 >> 1);
      *reinterpret_cast<uint2*>(sm + (qb - sb) + r * 128 + ((ch ^ (r & 7)) << 4) + 8 * (c8 & 1)) = w;
    }
    fence_async_smem();  // Q writes -> async proxy (ordered for the other threads by the first tile's barrier)
  }
  cp_commit();
  // ---- K/V tile issue: thread = (key kr = tid >> 2, chunks 2 (tid & 3), +1); COAL (8192): keys kr = tid >> 3 and
  // kr + 32, chunk tid & 7 (every LDGSTS of a warp covers 4 whole 128-byte rows instead of half sectors of 8 rows)
  constexpr bool COAL = VAR & 8192;
  constexpr int NK = COAL ? 2 : 1, NC = COAL ? 1 : 2;
  const int kr = COAL ? (tid >> 3) : (tid >> 2), kc0 = COAL ? (tid & 7) : 2 * (tid & 3);
  // page-table entries are loaded PTD tiles before their cp.async is issued (the load's DRAM latency would
  // otherwise stall every tile's issue); pte(k) = the page of this thread's key in tile k (-1: zero-fill); only the
  // raw load is carried between iterations, the row is formed at issue time
  struct PT {
    int v[NK];
  };
  auto pte = [&](int k) -> PT {
    PT r;
#pragma unroll
    for (int h = 0; h < NK; h++) {
      const int i = lo + (t_lo + k) * 64 + kr + 32 * h;
      // FUSE: new-token rows are zero-filled, patched after landing
      r.v[h] = (k >= nt_ || i >= (FUSE ? seq : ntot)) ? -1 : __ldg(ptr + (i >> p.page_lg));
    }
    return r;
  };
  // all prologue page-table loads first (independent DRAM round trips in flight together), then the issues
  PT pt0[ST - 1];
#pragma unroll
  for (int k = 0; k < ST - 1; k++) pt0[k] = pte(k);
  PT pt_a = pte(ST - 1), pt_b = pte(ST);  // tiles STAGES-1 and STAGES (the loop's first two issues)
  auto issue_row = [&](int k, const PT& prow) {
    if (k < nt_) {
      const uint32_t kd = sb + (k % ST) * 2 * TILE_B;
#pragma unroll
      for (int h = 0; h < NK; h++) {
        const bool ok = prow.v[h] >= 0;
        const int key = kr + 32 * h;
        const size_t row = ok ? ((size_t)prow.v[h] << p.page_lg) + ((lo + (t_lo + k) * 64 + key) & pmask) : 0;
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
          const int c = kc0 + cc;
          cp_async16(kd + swz(key, c), p.kc + row * 128 + 16 * c, ok);
          cp_async16(kd + TILE_B + swz(key, c), p.vc + row * 128 + 16 * c, ok);
        }
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int k = 0; k < ST - 1; k++) issue_row(k, pt0[k]);

  const float sc = p.sm_log2 * __ldg(p.ksc);
  const int j0 = 2 * w4, j1 = 2 * w4 + 1;  // tokens of rows g (j0) and g + 8 (j1)
  const int hi0 = seq + j0, hi1 = seq + j1;  // last visible key index of each row's token
  // first visible key index of each row's token (sliding), and the largest one over the block (mask bound)
  const int lo0 = p.window ? max(seq + j0 - (p.window - 1), 0) : 0, lo1 = p.window ? max(seq + j1 - (p.window - 1), 0) : 0;
  const int lomax = p.window ? max(seq + L - 1 - (p.window - 1), 0) : 0;
  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  const uint32_t vtbh = FP8PV ? vtb0 : vtb0 + kh * (DEFER ? 2 : 1) * TILE_B;  // FP8PV: one [64][128 B] V^T, both heads
  // FP8PV transpose job of this thread (its warpgroup's head kh): k-step ks / half h = warp w4, slot quad t = lane >> 3
  // (slots 16h + 4t .. +3 = keys 16h + {2t, 2t+1, 2t+8, 2t+9} of the k-step), dims 8 dq .. +7 (dq = lane & 7);
  // word loads XOR-rotated by dq so that loads and stores are bank-conflict free
  uint32_t f8_ld[8], f8_st[8], f8_sa = 0, f8_sb = 0;
  if constexpr (FP8PV) {
    const int ks = w4 >> 1, hh = w4 & 1, tq = lane >> 3, dq = lane & 7, dh = dq >> 2, dl = dq & 3;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int key = 32 * ks + 16 * hh + 8 * (i >> 1) + 2 * tq + (i & 1);
#pragma unroll
      for (int w = 0; w < 2; w++)
        f8_ld[2 * i + w] = key * 128 + ((((4 * kh + (dq >> 1)) ^ (key & 7))) << 4) + 8 * (dq & 1) + 4 * (w ^ dh);
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
      const int n = 8 * dq + (r ^ dq);
      f8_st[r] = n * 128 + (((4 * kh + 2 * ks + hh) ^ (n & 7)) << 4) + 4 * tq;
    }
    const int x0 = dl, x1 = 1 ^ dl, x2 = 2 ^ dl, x3 = 3 ^ dl;
    f8_sa = (uint32_t)(x0 | ((4 + x0) << 4) | (x1 << 8) | ((4 + x1) << 12));
    f8_sb = (uint32_t)(x2 | ((4 + x2) << 4) | (x3 << 8) | ((4 + x3) << 12));
  }
  uint32_t pa[4][4];  // P (f16 A fragments); with DEFER read by the in-flight PV until the next wait
#pragma unroll
  for (int i = 0; i < 4; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;

  if constexpr (PROF) pr_t = clock64();
#pragma unroll 1
  for (int k = 0; k < nt_; k++) {
    cp_wait<ST - 2>();  // this thread's copies of tile k (and q) landed
    fence_async_smem();     // ... and are visible to the async proxy (wgmma)
    __syncthreads();        // everyone's copies of tile k; everyone is done with tile k - 1 (its slot, V^T)
    WV8_PT(0)
    auto do_issue = [&]() {
      issue_row(k + ST - 1, pt_a);  // into the slot of tile k - 1 (every thread finished it: the barrier above)
      pt_a = pt_b;
      pt_b = pte(k + ST + 1);
    };
    const bool late = XWG && kh == 1;  // warpgroup-uniform
    if (!late) do_issue();
    WV8_PT(1)
    const uint32_t kb = sb + (k % ST) * 2 * TILE_B, vb = kb + TILE_B;
    const uint32_t vtb = vtbh + (DEFER ? (k & 1) * TILE_B : 0);
    if (FUSE) {
      const int ti0 = lo + (t_lo + k) * 64;
      if (ti0 + 63 >= seq && ti0 < ntot) {  // uniform: this tile holds new tokens; warp j = token j
        const int j = warp, which = lane >> 3, c8 = lane & 7;  // which: k head 0, k head 1, v head 0, v head 1
        const int i = seq + j;
        if (j < L && i >= ti0 && i < ti0 + 64) {
          float x[8];
          bf16x8(*reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + 16 * 64 +
                                                 (which >> 1) * 128 + (which & 1) * 64 + 8 * c8), x);
          float xn[8];
#pragma unroll
          for (int e = 0; e < 8; e++) xn[e] = x[e];
          rms8(xn, p.eps);  // every lane (converged shuffles); the k groups keep the normalized values
          if (p.invf != nullptr) rope8(xn, p.invf, c8, (float)i);
          const bool is_k = which < 2;
          const float rsc = __frcp_rn(is_k ? __ldg(p.ksc) : __ldg(p.vsc));
          float y[8];
#pragma unroll
          for (int e = 0; e < 8; e++) y[e] = (is_k ? xn[e] : x[e]) * rsc;
          const uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
          const int col = (which & 1) * 64 + 8 * c8;
          *reinterpret_cast<uint2*>((which < 2 ? p.kc : p.vc) + p.loc[b * L + j] * 128 + col) = w;
          const int rr = i - ti0;
          *reinterpret_cast<uint2*>(sm + (kb - sb) + (which < 2 ? 0 : TILE_B) + rr * 128 +
                                    (((col >> 4) ^ (rr & 7)) << 4) + (col & 15)) = w;
        }
        fence_async_smem();
        __syncthreads();
      }
    }
    if constexpr (D_LO) continue;  // DIAGNOSTIC: the load ring alone
    float s[32];
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    wg_qk(s, desc_sw128(qb + 64 * kh), desc_sw128(kb + 64 * kh), 0);
    wg_qk(s, desc_sw128(qb + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    wg_commit();
    fence_regs(s);
#endif
    // V tile (this kv head) -> f16 V^T [64 dims][64 keys]: thread (key pair kp, dim group dg of 16)
    auto do_vt = [&]() {
    if constexpr (FP8PV && !D_NOVT) {
      uint32_t sw[4][2];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int w = 0; w < 2; w++) sw[i][w] = *reinterpret_cast<const uint32_t*>(sm + (vb - sb) + f8_ld[2 * i + w]);
#pragma unroll
      for (int rh = 0; rh < 2; rh++) {
        const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
        const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
        uint8_t* vt = sm + (vtb - sb);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 0]) = prmt(a01, a23, 0x5410);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 1]) = prmt(a01, a23, 0x7632);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 2]) = prmt(b01, b23, 0x5410);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 3]) = prmt(b01, b23, 0x7632);
      }
    } else if constexpr (!D_NOVT) {
      const int i128 = tid & 127, kp = i128 & 31, dg = i128 >> 5;
      const int ka = 2 * kp, kb2 = 2 * kp + 1;
      const uint4 va = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(ka, 4 * kh + dg));
      const uint4 vv = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(kb2, 4 * kh + dg));
      const uint32_t wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int d = 16 * dg + 4 * q;
        const uint32_t base = (vtb - sb);
        if constexpr (INTV) {
          // e4m3 byte -> f16 bits ((b & 0x7f) << 7) | ((b & 0x80) << 8) = value x 2^-8 (exact, subnormals too):
          // byte e of key ka -> low half, of key kb2 -> high half
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const uint32_t pe = prmt(wa[q], wb[q], (uint32_t)(((4 + e) << 12) | ((4 + e) << 8) | (e << 4) | e));
            const uint32_t mm = (pe >> 1) & 0x7f807f80u;
            const uint32_t pr = mm + (mm & 0x40004000u);
            const int row = d + e;
            *reinterpret_cast<uint32_t*>(sm + base + row * 128 + ((((kp >> 2)) ^ (row & 7)) << 4) + 4 * (kp & 3)) = pr;
          }
        } else {
          uint32_t al, ah, bl, bh;  // dims 4q, 4q+1 (lo) and 4q+2, 4q+3 (hi) of keys ka / kb2
          cvt_e4m3x4(wa[q], al, ah);
          cvt_e4m3x4(wb[q], bl, bh);
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const uint32_t x = e < 2 ? al : ah, y = e < 2 ? bl : bh;
            const uint32_t pr = (e & 1) ? prmt(x, y, 0x7632) : prmt(x, y, 0x5410);
            const int row = d + e;
            *reinterpret_cast<uint32_t*>(sm + base + row * 128 + ((((kp >> 2)) ^ (row & 7)) << 4) + 4 * (kp & 3)) = pr;
          }
        }
      }
    }
    fence_async_smem();  // V^T writes -> async proxy
    bar_wg(1 + kh);      // the warpgroup's V^T is complete
    };
    auto do_wait = [&]() {
#ifndef WV_EMU
    wg_wait0();  // QK of this tile (and with DEFER the PV of the previous one)
    fence_regs(s);
    if (DEFER) {
      fence_regs(o);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) asm volatile("" : "+r"(pa[i][e])::"memory");
    }
#else
    emu_qk(s, qb, kb, 64 * kh, w4, lane, false);
    emu_qk(s, qb, kb, 64 * kh + 32, w4, lane, true);
#endif
    };
    auto do_soft = [&]() {
    if constexpr (D_NOSOFT) {  // DIAGNOSTIC: P = S
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(s[4 * nt], s[4 * nt + 1]);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(s[4 * nt + 2], s[4 * nt + 3]);
      }
    } else {
      // ---- mask (tile holds keys past a row's last visible one), online softmax
      const int i0 = lo + (t_lo + k) * 64;
      if (i0 + 63 > seq || i0 < lomax) {
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int i = i0 + 8 * nt + 2 * t + e;
            if (i > hi0 || i < lo0) s[4 * nt + e] = WNEG_INF;
            if (i > hi1 || i < lo1) s[4 * nt + 2 + e] = WNEG_INF;
          }
      }
      float mx0 = WNEG_INF, mx1 = WNEG_INF;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      if constexpr (LAZY) {
        // keep the running max unless a row's tile max exceeds it by > TAU (log2 units): P <= 2^(POFF + TAU) = 2^14
        // stays inside f16; o / l are rescaled only in the (rare, warp-uniform) update branch
        const float xs0 = mx0 * sc, xs1 = mx1 * sc;
        const bool n0 = xs0 > m0 + TAU_, n1 = xs1 > m1 + TAU_;
        if (__any_sync(0xffffffffu, n0 || n1)) {
          const float mn0 = n0 ? xs0 : m0, mn1 = n1 ? xs1 : m1;
          const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
          const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
          m0 = mn0;
          m1 = mn1;
          l0 *= al0;
          l1 *= al1;
#pragma unroll
          for (int nt = 0; nt < 8; nt++) {
            o[4 * nt] *= al0;
            o[4 * nt + 1] *= al0;
            o[4 * nt + 2] *= al1;
            o[4 * nt + 3] *= al1;
          }
        }
      } else {
        const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
        const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
        const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        l0 *= al0;
        l1 *= al1;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
          o[4 * nt] *= al0;
          o[4 * nt + 1] *= al0;
          o[4 * nt + 2] *= al1;
          o[4 * nt + 3] *= al1;
        }
      }
      const float nb0 = POFF_ - (m0 == WNEG_INF ? 0.f : m0), nb1 = POFF_ - (m1 == WNEG_INF ? 0.f : m1);
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        float p0, p1, p2, p3;
        if constexpr (D_NOEXP) {  // DIAGNOSTIC: no MUFU
          p0 = fmaf(s[4 * nt], sc, nb0), p1 = fmaf(s[4 * nt + 1], sc, nb0);
          p2 = fmaf(s[4 * nt + 2], sc, nb1), p3 = fmaf(s[4 * nt + 3], sc, nb1);
        } else if (nt < NEMU) {
          p0 = ex2_poly(fmaf(s[4 * nt], sc, nb0)), p1 = ex2_poly(fmaf(s[4 * nt + 1], sc, nb0));
          p2 = ex2_poly(fmaf(s[4 * nt + 2], sc, nb1)), p3 = ex2_poly(fmaf(s[4 * nt + 3], sc, nb1));
        } else {
          p0 = ex2(fmaf(s[4 * nt], sc, nb0)), p1 = ex2(fmaf(s[4 * nt + 1], sc, nb0));
          p2 = ex2(fmaf(s[4 * nt + 2], sc, nb1)), p3 = ex2(fmaf(s[4 * nt + 3], sc, nb1));
        }
        l0 += p0 + p1;
        l1 += p2 + p3;
        if constexpr (FP8PV) {  // A fragment of k-step nt >> 2: reg 2 ((nt >> 1) & 1) + {0: row g, 1: row g + 8},
          // bytes 2 (nt & 1) .. +1 (slots 4t + 2 (nt & 1) .. = keys 8 nt + 2t, +1)
          const uint32_t r0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p0, p1), __NV_SATFINITE, __NV_E4M3);
          const uint32_t r1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p2, p3), __NV_SATFINITE, __NV_E4M3);
          uint32_t& x0 = pa[nt >> 2][2 * ((nt >> 1) & 1)];
          uint32_t& x1 = pa[nt >> 2][2 * ((nt >> 1) & 1) + 1];
          if (nt & 1) {
            x0 |= r0 << 16;
            x1 |= r1 << 16;
          } else {
            x0 = r0;
            x1 = r1;
          }
        } else {
          pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
          pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
        }
      }
    }
    };
    if (late) {
      do_wait();
      WV8_PT(3)
      do_soft();
      WV8_PT(4)
      do_issue();
      do_vt();
      WV8_PT(2)
    } else {
      do_vt();
      WV8_PT(2)
      do_wait();
      WV8_PT(3)
      do_soft();
      WV8_PT(4)
    }
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
    if constexpr (FP8PV) {
#pragma unroll
      for (int ks = 0; ks < 2; ks++) wg_pv8(o, pa[ks], desc_sw128(vtb + 64 * kh + 32 * ks));
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ks++) wg_pv(o, pa[ks], desc_sw128(vtb + 32 * ks));
    }
    wg_commit();
    if (!DEFER) {
      wg_wait0();
      fence_regs(o);
    }
#else
    if constexpr (FP8PV) {
#pragma unroll
      for (int ks = 0; ks < 2; ks++) emu_pv8(o, pa[ks], vtb, 64 * kh + 32 * ks, lane);
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ks++) emu_pv(o, pa[ks], vtb, ks, lane);
    }
#endif
    WV8_PT(5)
  }
#ifndef WV_EMU
  if (DEFER) {
    wg_wait0();
    fence_regs(o);
  }
#endif
  cp_wait<0>();
  // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const size_t slot0 = (size_t)(b * p.nsplit + sp) * 128;
  constexpr float VS8 = INTV ? 256.f : 1.f;  // INTV: V^T holds V x 2^-8
  const float i0v = l0 > 0.f ? VS8 * __frcp_rn(l0) : 0.f, i1v = l1 > 0.f ? VS8 * __frcp_rn(l1) : 0.f;
  if constexpr (PROF) {
    if (lane == 0 && w4 == 0) {
      long long* pp = p.prof + ((size_t)(b * p.nsplit + sp) * 2 + kh) * 8;
#pragma unroll
      for (int i = 0; i < 6; i++) pp[i] = pr_s[i];
      pp[6] = nt_;
      pp[7] = clock64();
    }
  }
  if (j0 < L) {
    const size_t r = slot0 + j0 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt] * i0v, o[4 * nt + 1] * i0v);
    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POFF_ : WNEG_INF;
  }
  if (j1 < L) {
    const size_t r = slot0 + j1 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) =
          make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF_ : WNEG_INF;
  }
}

WDEV float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
WDEV float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// split merge + RMSNorm(o * v_scale) x sigmoid(gate) -> bf16; grid B * L * 16 (one CTA per row), 256 threads
constexpr int MG_MAXP = 6;
__global__ void __launch_bounds__(256) wv_merge(const Params p) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h, ncl = p.nsplit;
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const size_t base = (size_t)b * ncl * 128 + row;
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = WNEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * 128;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = WNEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == WNEG_INF ? 0.f : m;
  float ov[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      ov[0] += w * xa[u].x;
      ov[1] += w * xa[u].y;
      ov[2] += w * xa[u].z;
      ov[3] += w * xa[u].w;
      ov[4] += w * xb[u].x;
      ov[5] += w * xb[u].y;
      ov[6] += w * xb[u].z;
      ov[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = ov[e];
  __syncthreads();
  if (tid < 8) {
    float M = WNEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == WNEG_INF ? 0.f : M;
    float dd = 0.f, oo[8];
#pragma unroll
    for (int e = 0; e < 8; e++) oo[e] = 0.f;
#pragma unroll 4
    for (int q = 0; q < 32; q++) {
      const float* r = red[q][c8];
      const float w = ex2(r[0] - mv);
      dd += w * r[1];
#pragma unroll
      for (int e = 0; e < 8; e++) oo[e] += w * r[2 + e];
    }
    const float inv = dd > 0.f ? vsc * __frcp_rn(dd) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      oo[e] *= inv;
      ss += oo[e] * oo[e];
    }
    ss += __shfl_xor_sync(0xffu, ss, 1);
    ss += __shfl_xor_sync(0xffu, ss, 2);
    ss += __shfl_xor_sync(0xffu, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gh2 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    float gt[8];
    {
      float2 f;
      f = __bfloat1622float2(gh[0]); gt[0] = f.x; gt[1] = f.y;
      f = __bfloat1622float2(gh[1]); gt[2] = f.x; gt[3] = f.y;
      f = __bfloat1622float2(gh2[0]); gt[4] = f.x; gt[5] = f.y;
      f = __bfloat1622float2(gh2[1]); gt[6] = f.x; gt[7] = f.y;
    }
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * 1024 + h * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
}

}  // namespace wv8

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>


template <int VAR>
static void wv8_go(const wv8::Params& p, dim3 grid, cudaStream_t stream) {
  constexpr int ST = (VAR & 1024) ? wv8::STAGES + 1 : wv8::STAGES;
  constexpr int VT = (VAR & 512) ? ((VAR & 1) ? 2 : 1) : ((VAR & 1) ? 4 : 2);
  constexpr int SM = ST * 2 * wv8::TILE_B + VT * wv8::TILE_B + 8192 + 1024;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(wv8::wv_kernel<VAR>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  wv8::wv_kernel<VAR><<<grid, 256, SM, stream>>>(p);
}

void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, at::Tensor qkv,
               at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, int64_t L,
               int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps,
               int64_t variant, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof) {
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv8::MG_MAXP, "WV8: nsplit out of range");
  wv8::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = reinterpret_cast<float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.L = (int)L;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "WV8: page size must be a power of two");
  p.page_lg = lg;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.window = (int)window;
  p.invf = rope ? reinterpret_cast<const float*>(invf.data_ptr()) : nullptr;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = (variant & 256) ? reinterpret_cast<long long*>(prof.data_ptr()) : nullptr;
  if (variant & 256) TORCH_CHECK(prof.numel() >= B * nsplit * 16, "WV8: prof too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)nsplit, (unsigned)B);
  switch ((int)variant) {
#define WV8_CASE(v) \
  case v:           \
    wv8_go<v>(p, grid, stream); \
    break;
    WV8_CASE(25089)
#undef WV8_CASE
    default:
      TORCH_CHECK(false, "WV8: variant not compiled: ", variant);
  }
  C10_CUDA_CHECK(cudaGetLastError());
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv8::wv_merge, p));
}
'''
_WV8_DECL = ("void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t variant, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof);")
_WV8 = {"mod": None, "err": None}


def _wv8_module():
    if _WV8["mod"] is None and _WV8["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])
            tag = hashlib.sha1((_WV8_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV8["mod"] = load_inline(name=f"ad_wv8_{tag}", cpp_sources=_WV8_DECL, cuda_sources=_WV8_CU,
                                      functions=["wv_launch"], extra_cuda_cflags=flags, verbose=False)
            print(f"[wv8] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV8["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv8] build failed: {_WV8['err']}", flush=True)
    return _WV8["mod"]


def _run_wv8(data, wc):
    nsplit, variant = wc
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    q8 = qkv if variant & 2 else _pre(data)  # FUSE (2): q norm/RoPE/E4M3 and the new K/V rows in the kernel
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((batch * nsplit * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((batch * nsplit * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv8_module().wv_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                            data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, nsplit,
                            qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, variant,
                            cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                            int(bool(cfg["rope_theta"])), ws)
    return out


# ------------------------------------------------------------------- WV9 (r9): warp-specialized FP8 verify kernel
# r9/wv9.cu: one CTA per (split, request), 384 threads, 1 CTA/SM. A loader warp gathers K/V rows (page-table entries
# loaded two tiles ahead, cp.async 16 B, 4 whole 128-byte rows per warp-instruction, cp.async.mbarrier arrive), two
# warps byte-transpose V to fp8 V^T (wv8's FP8PV transpose), two consumer warpgroups (one per kv head, M = 64 rows)
# run QK (wgmma e4m3 SS), the online softmax and PV (wgmma e4m3 RS, P = E4M3 x 2^8 as FA3) over BN-key tiles in an
# mbarrier ring; partials merged by wv_merge (PDL, = wv8's). After the board's hybrid pre-kernel (q -> E4M3, new K/V
# rows into the cache). A separate build (ad_wv9_*); only the frozen configs are compiled. Used for: fB1L8 -> s132/(64, 6, 2, 1, 0), fB16L8 -> s8/(128, 4, 2, 0, 0), fB32L8 -> s4/(128, 4, 2, 0, 0)
_WV9_CU = r'''// WV9 (round 9, L1): warp-specialized FP8 GQA verify kernel, Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache.
//   After the board's hybrid pre-kernel (q -> E4M3 [T][16][64], new K/V rows already stored in the cache).
//   One CTA per (split, request), 384 threads, 1 CTA/SM, roles:
//     WG0 warp 0 (+ warp 3 with NLD=2, all 4 warps with NLD=4 = LOADONLY diagnostic only): LOADER. Page-table
//       entries of tile k+2 are loaded (LDG, coalesced) while tile k is issued; per row one SHFL broadcast; K and V
//       128-byte rows by cp.async 16 B (each warp-instruction covers 4 whole rows), zero-filled past the request's
//       end; cp.async.mbarrier.arrive.noinc landed[s].
//     WG0 warps 1-2: TRANSPOSER. wait landed[s]; V raw [BN keys][128 B] -> fp8 V^T per kv head [64 dims][keys]
//       (wv8's judge-proven FP8PV byte transpose, keys permuted to the wgmma A-fragment order); fence.proxy.async;
//       arrive full[s] and empty[s] (per thread).
//     WG1, WG2: CONSUMERS, kv head kh = wg - 1, M = 64 rows (row = token * 8 + q head of the group).
//       S = Q K^T: wgmma m64nBNk32 e4m3 SS x 2; online softmax (FP32, exp2), P -> E4M3 (x 2^8, as FA3/wv8);
//       O += P V: wgmma m64n64k32 e4m3 RS x BN/32 (P from registers, V^T from smem).
//       MODE 0 SYNC: QK -> wait -> softmax -> PV -> wait -> release.  MODE 1 OVL (FA3 IntraWGOverlap):
//       QK(k) and PV(k-1) in flight together; wait<1>; softmax(k); wait<0>; release k-1; rescale O; pack P(k).
//   One barrier triple per stage (landed / full / empty). Partials (normalized o, log2-lse) in wv8's ws/wsl layout;
//   wv_merge (= wv8's, judge-proven, PDL) merges splits and applies RMSNorm(o v_scale) x sigmoid(gate) -> bf16.
// WV_EMU (sm_80+, local testing): the same roles, mbarriers, smem layouts; mma.sync instead of wgmma, no setmaxnreg.
// VAR bits: 1 D_LOADONLY (transposer and consumers only wait/release: the ring alone), 2 D_LOADVT (the transposer
// runs, consumers only wait/release), 4 NOFC (no consumer-side fence.proxy.async after the full wait), 8 PROF
// (clock64 phase sums per role -> p.prof), 16 FUSE (no pre-kernel: WG0 warps 1-3 RMSNorm(+RoPE) q -> E4M3 into the
// Q tile (qfull barrier); the CTA whose segment holds the new tokens has them zero-filled by the loader, and the
// transposer warps normalize/rope/quantize the new K/V rows, store them at cache_loc and into the landed smem tile
// before the transpose). 1 and 2 are DIAGNOSTICS (wrong results by design).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv9 {

struct Params {
  const uint8_t* q8;         // [B*L][16][64] fp8 (pre-kernel)
  uint8_t* kc;               // [rows][128] fp8 (FUSE: the new rows are written here)
  uint8_t* vc;
  const long long* loc;      // [B*L] cache rows of the new tokens (FUSE)
  const float* invf;         // [32] RoPE inverse frequencies (FUSE, sliding layers), nullptr = no RoPE
  const int* pt;             // [B][stride_pt]
  const int* seq;            // [B] cached tokens (the L new ones follow)
  const __nv_bfloat16* qkv;  // [B*L][stride_tok] (gate for the merge)
  const float* ksc;
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  float* ws;                 // [B*nsplit][128][64]
  float* wsl;                // [B*nsplit][128]
  int L, stride_pt, page_lg, nsplit, stride_tok;
  int window;                // 0 = full layer; else token j attends [max(seq + j - (window - 1), 0), seq + j]
  int B;                     // requests
  int tu_bn;                 // TU (token-uniform split): the main kernel's BN (the merge recomputes the split); 0 = static
  float sm_log2, eps;
  long long* prof;           // PROF: [grid][16]
};

constexpr float POFF = 8.f;  // P = 2^(x - m + 8) <= 256 (E4M3 max 448)

WDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#ifndef WV9_SYNC_LOAD
WDEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
WDEV void cp_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
#else
// local racecheck build only: synchronous 16-byte copies + a plain (release) mbarrier arrive, so the sanitizer sees the
// producer -> consumer ordering through ordinary mbarrier semantics (it does not follow cp.async.mbarrier.arrive
// completion across threads)
WDEV void cp16(uint32_t dst, const void* src, bool valid) {
  uint4 v = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
WDEV void cp_arrive_noinc(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
#endif
WDEV void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
WDEV void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
WDEV void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred q;\n WV9_W:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n @!q bra WV9_W;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
WDEV void mb_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
WDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// 128B swizzle: 16-byte chunk c of 128-byte row r (tile base 1024-aligned)
WDEV uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
WDEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
WDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
WDEV uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
WDEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory"); }
WDEV uint32_t e4m3x2(float lo, float hi) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
WDEV uint32_t f4_to_e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
WDEV void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
// interleaved RoPE of 8 dims (4 pairs) at position pos: fp32 angle as the reference, reduced mod 2 pi in fp64, then
// the MUFU sin/cos (wv8's, judge-proven in WV /f)
WDEV void rope8(float (&x)[8], const float* invf, int c8, float pos) {
  const float4 iv = __ldg(reinterpret_cast<const float4*>(invf) + c8);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k], x1 = x[2 * k + 1];
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}
// RMSNorm over 64 values held by 8 consecutive lanes (8 each); every lane of the warp must call it
WDEV void rms8(float (&x)[8], float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
}
template <int N>
WDEV void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
template <int W>
WDEV void tree_max_step(float* a) {
#pragma unroll
  for (int i = 0; i < W; i++) a[i] = fmaxf(a[i], a[i + W]);
}
template <int N>
WDEV void tree_max(float (&a)[N]) {  // a[0] = max of a[0..N), N a power of two
  if constexpr (N >= 32) tree_max_step<16>(a);
  if constexpr (N >= 16) tree_max_step<8>(a);
  if constexpr (N >= 8) tree_max_step<4>(a);
  if constexpr (N >= 4) tree_max_step<2>(a);
  if constexpr (N >= 2) tree_max_step<1>(a);
}
template <int N>
WDEV void fence_pa(uint32_t (&a)[N][4]) {  // P fragments stay live (in their registers) until the PV wgmma completed
#pragma unroll
  for (int i = 0; i < N; i++)
#pragma unroll
    for (int e = 0; e < 4; e++) asm volatile("" : "+r"(a[i][e])::"memory");
}

#ifndef WV_EMU
WDEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
WDEV uint64_t desc_a16(uint32_t a16) {  // r11 DS: = desc_sw128(a16 << 4) for a16 < 2^14
  return (uint64_t)(a16 + (1u << 16)) | ((uint64_t)((1024 >> 4) | (1u << 30)) << 32);
}
WDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
WDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
WDEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
#define W9R8(d, o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
// S[64 x 64] (+)= Q[64 x 32] K[64 x 32]^T, e4m3, SS
WDEV void wg_qk64(float (&d)[32], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24)
      : "l"(da), "l"(db), "r"(accum));
}
// S[64 x 128] (+)= Q[64 x 32] K[128 x 32]^T, e4m3, SS
WDEV void wg_qk128(float (&d)[64], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
      "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,"
      "%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24), W9R8(d, 32), W9R8(d, 40), W9R8(d, 48), W9R8(d, 56)
      : "l"(da), "l"(db), "r"(accum));
}
// O[64 x 64] += P[64 x 32 e4m3, registers] Vt[64 x 32]^T (B K-major in smem: V^T rows, keys permuted)
WDEV void wg_pv8(float (&d)[32], const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// r11 TS: O[64 x 72] += P[64 x 32] Vt[72 x 32]^T (rows 64..71 = ones / zeros: O[:, 64] = row sum of P)
WDEV void wg_pv9(float (&d)[36], const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#else
WDEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
WDEV void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// S for 64 keys (rows of kb), this warp's 16 rows 16 w4.., k-step at byte column cb (32 B)
WDEV void emu_qk(float* d, uint32_t qb, uint32_t kb, int cb, int w4, int lane, bool accum) {
  if (!accum)
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] = 0.f;
  const int mi = lane >> 3, rr = lane & 7;
  uint32_t a0, a1, a2, a3;
  {
    const int r = 16 * w4 + rr + 8 * (mi & 1);
    ldsm_x4(qb + swz(r, (cb >> 4) + (mi >> 1)), a0, a1, a2, a3);
  }
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(kb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a0, a1, a2, a3, b0, b1);
    mma_e4m3(&d[4 * nt + 4], a0, a1, a2, a3, b2, b3);
  }
}
template <int N>
WDEV void emu_pvn(float (&d)[N], const uint32_t* a, uint32_t vtb, int cb, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_e4m3(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
  if constexpr (N == 36) {  // r11 TS: the 9th n-tile (rows 64..71)
    uint32_t b0, b1, b2, b3;
    ldsm_x4(vtb + swz(64 + rr, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[32], a[0], a[1], a[2], a[3], b0, b1);
  }
}
WDEV void emu_pv8(float (&d)[32], const uint32_t* a, uint32_t vtb, int cb, int lane) { emu_pvn<32>(d, a, vtb, cb, lane); }
#endif

// TU (token-uniform split, B <= 32): the requests' BN-key tiles concatenated (T in total) are cut into G equal
// ranges, CTA c takes [c T / G, (c + 1) T / G) -- possibly parts of several requests (segments). Computed from the
// fresh lengths by one warp (lane = request): tile prefix, and the partial slots: request b's partials are the CTAs
// cof(first tile) .. cof(last tile), stored at off_b + (c - cof(first)) (off = prefix of the per-request counts).
struct TuLane {
  int T, excl, incl, cf, nb, off, seq;
};
WDEV int tu_cof(int x, int G, int T) { return (int)(((long long)(x + 1) * G + T - 1) / T) - 1; }  // CTA of tile x
WDEV TuLane tu_scan(const Params& p, int G, int bn, int lane) {
  TuLane r;
  const bool ok = lane < p.B;
  r.seq = ok ? __ldg(p.seq + lane) : 0;
  const int lo = p.window ? max(r.seq - (p.window - 1), 0) : 0;
  const int nt = ok ? (r.seq + p.L - lo + bn - 1) / bn : 0;
  int x = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  r.incl = x;
  r.excl = x - nt;
  r.T = __shfl_sync(0xffffffffu, x, 31);
  r.cf = ok ? tu_cof(r.excl, G, r.T) : 0;
  r.nb = ok ? tu_cof(r.incl - 1, G, r.T) - r.cf + 1 : 0;
  x = r.nb;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  r.off = x - r.nb;
  return r;
}
constexpr int TU_MAXSEG = 32;

template <int BN, int ST, bool TU, bool TS = false>
struct Lay {
  static constexpr int TB = BN * 128;                    // one [BN][128 B] tile
  // r11 TS: each V^T head block gets 8 more rows (n = 64 ones, 65..71 zeros); BN128: 2 head blocks of 9 KB
  static constexpr int VTH = (TS && BN == 128) ? 9216 : 8192;  // V^T head block stride (BN128)
  static constexpr int VTB = TS ? (BN == 128 ? 2 * 9216 : TB + 1024) : TB;
  static constexpr int SB = 2 * TB + VTB;                // K, V raw, V^T
  static constexpr int QOFF = ST * SB;                   // Q [64][128 B] (TU: 2 slots)
  static constexpr int BOFF = QOFF + (TU ? 16384 : 8192);  // barriers: landed[ST], full[ST], empty[ST], qfull, qempty[2]
  static constexpr int SOFF = BOFF + 24 * ST + 24;       // TU segment table: [TU_MAXSEG][5] ints + count
  static constexpr int BYTES = SOFF + (TU ? 4 * (5 * TU_MAXSEG + 4) : 0) + 1024;  // + alignment slack
};

// PROF slots (per CTA, 16 x int64): 0 cons wait-full, 1 cons QK (issue+wait), 2 cons softmax+pack, 3 cons PV
// (issue + wait), 4 loader wait-empty, 5 loader issue, 6 transposer wait-landed, 7 transposer work, 8 tiles,
// 9 cons total, 10 loader total, 11 transposer total, 12 CTA start (globaltimer ns), 13 cons end (globaltimer)
template <int BN, int ST, int NLD, int MODE, int VAR>
__global__ void __launch_bounds__(384, 1) wv9_kernel(const Params p) {
  constexpr bool D_LO = VAR & 1, D_LVT = VAR & 2, NOFC = VAR & 4, PROF = VAR & 8, FUSE = VAR & 16, TU = VAR & 32;
  constexpr bool DR = VAR & 64, LZ = VAR & 128, TS = VAR & 256, DS = VAR & 512, LZW = VAR & 1024;  // r11 consumer variants
  constexpr bool TR = VAR & 2048, LD = VAR & 4096;  // r11 transposer / loader variants
  constexpr bool TM = VAR & 8192;  // r11 tree max
  static_assert(!LZW || LZ, "LZW widens LZ");
  static_assert(!(DR && LZ), "DR is LZ with TAU = DELTA = 0");
  constexpr int NTR = NLD == 4 ? 0 : 2;  // transposer warps
  static_assert(NTR > 0 || D_LO, "NLD=4 is a LOADONLY diagnostic");
  static_assert(BN == 64 || BN == 128, "BN");
  static_assert(MODE == 0 || ST >= 2, "OVL holds two stages (PV of k-1 and QK of k): needs ST >= 2");
  static_assert(!FUSE || NLD == 1, "FUSE uses WG0 warps 1-3 for the q prologue");
  static_assert(!(FUSE && TU), "TU segments need per-segment q tiles: pre-kernel q only");
  using LY = Lay<BN, ST, TU, TS>;
  constexpr int TB = LY::TB, SB = LY::SB;
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const uint32_t sb = smem_u32(sm);
  const uint32_t qb = sb + LY::QOFF, bar = sb + LY::BOFF;
  auto landed = [&](int s) { return bar + 8 * s; };
  auto fullb = [&](int s) { return bar + 8 * (ST + s); };
  auto emptyb = [&](int s) { return bar + 8 * (2 * ST + s); };
  const uint32_t qfull = bar + 24 * ST;
  auto qemptyb = [&](int i) { return bar + 24 * ST + 8 + 8 * i; };
  int* segt = reinterpret_cast<int*>(sm + LY::SOFF);  // TU: [TU_MAXSEG][5] = b, t_lo, nt, seq, slot; [5 TU_MAXSEG] = count
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  if (tid == 0) {
    for (int s = 0; s < ST; s++) {
      mb_init(landed(s), 32 * NLD);
      mb_init(fullb(s), NTR > 0 ? 32 * NTR : 1);
      mb_init(emptyb(s), 256 + 32 * NTR);  // per-thread arrivals (as CUTLASS PipelineAsync): consumers + transposers
    }
    mb_init(qfull, 96);
    mb_init(qemptyb(0), 256);
    mb_init(qemptyb(1), 256);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (TS) {  // r11 TS: V^T rows 64..71 of every stage / head block (nothing else writes them): row 64 = E4M3
    // 1.0 (0x38) for every key, rows 65..71 = 0; uniform rows, so the 128B swizzle does not matter
    constexpr int NB = BN == 128 ? 2 : 1;
    for (int i = tid; i < ST * NB * 64; i += 384) {
      const int blk = i >> 6, r = (i >> 3) & 7, c = i & 7, s_ = blk / NB, h_ = blk - s_ * NB;
      const uint32_t a = sb + s_ * SB + 2 * TB + h_ * LY::VTH + 8192 + r * 128 + c * 16, v = r == 0 ? 0x38383838u : 0u;
      asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"r"(a), "r"(v) : "memory");
    }
    fence_async_smem();  // generic-proxy writes -> async proxy (wgmma B operand), before the __syncthreads below
  }
  if (TU && warp == 0) {  // segment table of this CTA
    const int G = p.nsplit, c = blockIdx.x;
    const TuLane r = tu_scan(p, G, BN, lane);
    const int start = (int)(((long long)c * r.T) / G), end = (int)(((long long)(c + 1) * r.T) / G);
    // an empty CTA (T < G) strictly inside a request's CTA range still owns a partial slot: it writes an empty one
    // (a segment with nt = 0 -> l = 0, lse = -inf)
    const bool has = lane < p.B && ((start < end && r.excl < end && r.incl > start) ||
                                    (start == end && r.excl < start && start < r.incl));
    const unsigned msk = __ballot_sync(0xffffffffu, has);
    if (has) {
      const int i = __popc(msk & ((1u << lane) - 1u)), a = max(start, r.excl);
      int* e = segt + 5 * i;
      e[0] = lane;
      e[1] = a - r.excl;
      e[2] = max(min(end, r.incl) - a, 0);
      e[3] = r.seq;
      e[4] = r.off + (c - r.cf);
    }
    if (lane == 0) segt[5 * TU_MAXSEG] = __popc(msk);
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wv_merge may launch (it waits for us)
  long long* pr = PROF ? p.prof + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 16 : nullptr;
  // segments (b, t_lo, nt, seq, slot): static split = one segment (request blockIdx.y, split blockIdx.x); TU = the
  // table above. Computed after setmaxnreg in each role (values live across it get spilled).
  struct Seg {
    int b, t_lo, nt, seq, slot;
  };
  auto seg_of = [&](int i) -> Seg {
    Seg g;
    if constexpr (TU) {
      const int* e = segt + 5 * i;
      g.b = e[0];
      g.t_lo = e[1];
      g.nt = e[2];
      g.seq = e[3];
      g.slot = e[4];
    } else {
      g.b = b;
      g.seq = __ldg(p.seq + b);
      const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
      const int ntile = (g.seq + L - lo_ + BN - 1) / BN;
      g.t_lo = (sp * ntile) / p.nsplit;
      g.nt = ((sp + 1) * ntile) / p.nsplit - g.t_lo;
      g.slot = b * p.nsplit + sp;
    }
    return g;
  };
#define WV9_GEOM                                                              \
  const int nseg = TU ? segt[5 * TU_MAXSEG] : 1;                              \
  const Seg sg0 = seg_of(0);                                                  \
  int ntall = nseg > 0 ? sg0.nt : 0;                                          \
  for (int i = 1; i < nseg; i++) ntall += seg_of(i).nt;

  if (wg == 0) {
#ifndef WV_EMU
    // producer / consumer register split from the 168 at launch: 128 (168 - P) >= 256 (C - 168)
    if constexpr (TU)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    else
      asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
#endif
    WV9_GEOM
    const int lw = NLD == 1 ? (warp == 0 ? 0 : -1) : (NLD == 2 ? (warp == 0 ? 0 : (warp == 3 ? 1 : -1)) : warp);
    if (FUSE && warp >= 1) {
      // q prologue (warps 1-3): item = (q row qr = j*16 + h, 8 dims 8 c8): bf16 -> RMSNorm (-> RoPE) -> E4M3 into the
      // swizzled Q tile (row r = j*8 + (h & 7), kv head h >> 3); zero rows for j >= L
      const int t96 = tid - 32;
#pragma unroll 1
      for (int u = 0; u < 11; u++) {
        const int it = t96 + 96 * u, qr = it >> 3, c8 = it & 7, j = qr >> 4, h = qr & 15;
        const bool ok = it < 1024 && j < L;
        float x[8];
        bf16x8(ok ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + h * 64 + 8 * c8)
                  : make_uint4(0u, 0u, 0u, 0u), x);
        rms8(x, p.eps);
        if (p.invf != nullptr) rope8(x, p.invf, c8, (float)(sg0.seq + j));
        if (it < 1024) {
          const uint2 w = ok ? make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]))
                             : make_uint2(0u, 0u);
          const int r = j * 8 + (h & 7), ch = 4 * (h >> 3) + (c8 >> 1);
          *reinterpret_cast<uint2*>(sm + LY::QOFF + r * 128 + ((ch ^ (r & 7)) << 4) + 8 * (c8 & 1)) = w;
        }
      }
      fence_async_smem();  // Q writes -> async proxy (wgmma)
      mb_arrive(qfull);
    }
    if (lw >= 0) {
      // ------------------------------------------------------------------------------------------ loader
      constexpr int RPW = BN / NLD;           // rows of a tile this warp issues
      constexpr int NE = (RPW + 31) / 32;     // page-table entries per lane
      constexpr int NR = RPW / 4;             // issue steps (4 whole rows per warp-instruction)
      const int lg = p.page_lg, pmask = (1 << lg) - 1;
      // warp-local key e -> tile row
      auto erow = [&](int e) { return 4 * ((e >> 2) * NLD + lw) + (e & 3); };
      // cursors (segment, local tile): ci/ct the tile being issued, ai/at the page-table lookahead (2 tiles on)
      auto advance = [&](int& si, int& tl) {
        if (++tl >= (TU ? (si < nseg ? seg_of(si).nt : 1) : sg0.nt)) {
          if (TU) {
            si++;
            tl = 0;
          }
        }
      };
      auto ptload = [&](int si, int tl, int (&v)[NE]) {
        const Seg g = TU ? seg_of(max(0, min(si, nseg - 1))) : sg0;
        const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
        const int* ptr = p.pt + (size_t)g.b * p.stride_pt;
        const bool tv = TU ? si < nseg : tl < g.nt;
#pragma unroll
        for (int j = 0; j < NE; j++) {
          const int e = 32 * j + lane;
          const int idx = lo_ + (g.t_lo + tl) * BN + erow(e);
          v[j] = (tv && e < RPW && idx < (FUSE ? g.seq : g.seq + L)) ? __ldg(ptr + (idx >> lg)) : -1;
        }
      };
      // q tile of request qbq into slot qs (tracked by the next landed arrive): 512 chunks (row r = j*8 + gh,
      // chunk c: kv head c >> 2, dims 16 (c & 3) ..)
      auto issue_q = [&](int qbq, int qs) {
#pragma unroll 1
        for (int u = 0; u < 16 / NLD; u++) {  // not unrolled: hoisted addresses would be spilled (TU issues in the loop)
          const int q = (u * NLD + lw) * 32 + lane, r = q >> 3, c = q & 7, j = r >> 3, gh = r & 7;
          const bool ok = j < L;
          cp16(qb + 8192 * qs + swz(r, c), p.q8 + (ok ? ((size_t)(qbq * L + j) * 16 + (c >> 2) * 8 + gh) * 64 + 16 * (c & 3) : 0), ok);
        }
      };
      if (!FUSE && !TU) issue_q(b, 0);
      int va[NE], vb[NE], vc[NE];
      int ci = 0, ct = 0, ai = 0, at = 0;
      ptload(ai, at, va);
      advance(ai, at);
      ptload(ai, at, vb);
      advance(ai, at);
      long long t0 = PROF ? clock64() : 0, tw = 0, ti = 0;
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        ptload(ai, at, vc);
        advance(ai, at);
        const int s = k % ST;
        long long ta = PROF ? clock64() : 0;
        if (k >= ST) mb_wait(emptyb(s), ((k / ST) - 1) & 1);
        long long tb = PROF ? clock64() : 0;
        const int sgi = ci, tl = ct;
        advance(ci, ct);
        const Seg g = TU ? seg_of(sgi) : sg0;
        if (TU && tl == 0) {  // a new segment: its q tile into slot sgi & 1 (free once segment sgi - 2 finished)
          if (sgi >= 2) mb_wait(qemptyb(sgi & 1), ((sgi >> 1) - 1) & 1);
          issue_q(g.b, sgi & 1);
        }
        const uint32_t kt = sb + s * SB;
        const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
        const int base = lo_ + (g.t_lo + tl) * BN;
        const int q4 = lane >> 3, c = lane & 7;
        // row r = 4 g4 + q4 with g4 = i NLD + lw: smem kt + 128 r + ((c ^ (r & 7)) << 4), r & 7 = 4 (g4 & 1) + q4
        const uint32_t d0 = kt + 512 * lw + 128 * q4;
        const uint32_t x0 = (uint32_t)((c ^ q4) << 4), x1 = (uint32_t)((c ^ (4 + q4)) << 4);
        const uint32_t xl = (lw & 1) ? x1 : x0;
        const int rb = base + 4 * lw + q4;
        if constexpr (LD) {  // r11 LD: 32-bit byte offsets (the host routes LD only when both caches are < 2^31 bytes)
          const uint8_t* kc16 = p.kc + 16 * c;
          const uint8_t* vc16 = p.vc + 16 * c;
#pragma unroll
          for (int jj = 0; jj < NE; jj++)
#pragma unroll
            for (int u = 0; u < 8; u++) {
              const int i = 8 * jj + u;
              if (i < NR) {
                const int pv = __shfl_sync(0xffffffffu, va[jj], 4 * u + q4);
                const bool ok = pv >= 0;
                const uint32_t off = ok ? (((uint32_t)pv << (lg + 7)) + ((uint32_t)((rb + 4 * NLD * i) & pmask) << 7)) : 0u;
                const uint32_t dst = d0 + 512 * NLD * i + (NLD == 1 ? ((i & 1) ? x1 : x0) : xl);
                cp16(dst, kc16 + off, ok);
                cp16(dst + TB, vc16 + off, ok);
              }
            }
        } else
#pragma unroll
        for (int jj = 0; jj < NE; jj++) {
#pragma unroll
          for (int u = 0; u < 8; u++) {
            const int i = 8 * jj + u;  // rows e = 4 i + q4: page entry in lane (4 u + q4) of register jj
            if (i < NR) {
              const int pv = __shfl_sync(0xffffffffu, va[jj], 4 * u + q4);
              const bool ok = pv >= 0;
              const size_t row = ok ? ((size_t)(unsigned)pv << lg) + ((rb + 4 * NLD * i) & pmask) : 0;
              const uint32_t dst = d0 + 512 * NLD * i + (NLD == 1 ? ((i & 1) ? x1 : x0) : xl);
              cp16(dst, p.kc + row * 128 + 16 * c, ok);
              cp16(dst + TB, p.vc + row * 128 + 16 * c, ok);
            }
          }
        }
        cp_arrive_noinc(landed(s));
#pragma unroll
        for (int j = 0; j < NE; j++) {
          va[j] = vb[j];
          vb[j] = vc[j];
        }
        if (PROF) {
          const long long tc = clock64();
          tw += tb - ta;
          ti += tc - tb;
        }
      }
      cp_wait_all();
      if (PROF && lw == 0 && lane == 0) {
        pr[4] = tw;
        pr[5] = ti;
        pr[10] = clock64() - t0;
      }
    } else if (NTR > 0 && (warp == 1 || warp == 2)) {
      // ------------------------------------------------------------------------------------------ transposer
      const int tw_ = warp - 1;  // 0 .. NTR-1 (warps 1, 2)
      const int tq = lane >> 3, dq = lane & 7, dh = dq >> 2, dl = dq & 3;
      uint32_t ld0[8], st0[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = 8 * (i >> 1) + 2 * tq + (i & 1);
#pragma unroll
        for (int w = 0; w < 2; w++) ld0[2 * i + w] = key * 128 + ((((dq >> 1)) ^ (key & 7)) << 4) + 8 * (dq & 1) + 4 * (w ^ dh);
      }
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int n = 8 * dq + (r ^ dq);
        st0[r] = n * 128 + ((n & 7) << 4) + 4 * tq;
      }
      const int x0 = dl, x1 = 1 ^ dl, x2 = 2 ^ dl, x3 = 3 ^ dl;
      const uint32_t f8_sa = (uint32_t)(x0 | ((4 + x0) << 4) | (x1 << 8) | ((4 + x1) << 12));
      const uint32_t f8_sb = (uint32_t)(x2 | ((4 + x2) << 4) | (x3 << 8) | ((4 + x3) << 12));
      // r11 TR: this warp's units are (kh, ks) with hh = tw_: fold hh's 16 keys (2048 B) and its chunk bit (tw_ << 4)
      uint32_t la[TR ? 8 : 1], sa[TR ? 8 : 1];
      if constexpr (TR) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          la[j] = ld0[j] + 2048u * (uint32_t)tw_;
          sa[j] = st0[j] ^ ((uint32_t)tw_ << 4);
        }
      }
      constexpr int NU = BN / 8;   // units: 2 heads x BN/32 k-steps x 2 halves (16 keys x 64 dims each)
      long long t0 = PROF ? clock64() : 0, tw = 0, tx = 0;
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        const int s = k % ST;
        long long ta = PROF ? clock64() : 0;
        mb_wait(landed(s), (k / ST) & 1);
        long long tb = PROF ? clock64() : 0;
        if constexpr (FUSE) {
          const int seq = sg0.seq, b_ = sg0.b;
          const int base = (p.window ? max(seq - (p.window - 1), 0) : 0) + (sg0.t_lo + k) * BN;
          if (base + BN > seq) {  // uniform: this tile holds new tokens (zero-filled by the loader)
            // item (token j, which: k head 0, k head 1, v head 0, v head 1, 8 dims 8 c8); 256 items on 64 threads
            const int t64 = tid - 32;
#pragma unroll 1
            for (int u = 0; u < 4; u++) {
              const int it = t64 + 64 * u, c8 = it & 7, which = (it >> 3) & 3, j = it >> 5, i = seq + j;
              const bool ok = j < L && i >= base && i < base + BN;  // uniform over the 8 lanes of a row
              float x[8];
              bf16x8(j < L ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b_ * L + j) * p.stride_tok + (16 + which) * 64 + 8 * c8)
                           : make_uint4(0u, 0u, 0u, 0u), x);
              float xn[8];
#pragma unroll
              for (int e = 0; e < 8; e++) xn[e] = x[e];
              rms8(xn, p.eps);  // every lane (converged shuffles); the k items keep the normalized values
              if (p.invf != nullptr) rope8(xn, p.invf, c8, (float)i);
              const bool is_k = which < 2;
              const float scl = is_k ? __ldg(p.ksc) : __ldg(p.vsc);
              float y[8];
#pragma unroll
              for (int e = 0; e < 8; e++) y[e] = __fdiv_rn(is_k ? xn[e] : x[e], scl);
              if (ok) {
                const uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
                const int col = (which & 1) * 64 + 8 * c8, rr = i - base;
                *reinterpret_cast<uint2*>((is_k ? p.kc : p.vc) + p.loc[b_ * L + j] * 128 + col) = w;
                *reinterpret_cast<uint2*>(sm + s * SB + (is_k ? 0 : TB) + rr * 128 + (((col >> 4) ^ (rr & 7)) << 4) + (col & 15)) = w;
              }
            }
            asm volatile("bar.sync 1, 64;\n" ::: "memory");  // both transposer warps: the new V rows are in V raw
          }
        }
        if constexpr (!D_LO) {
          const uint32_t vr = sb + s * SB + TB, vtt = vr + TB;
          if constexpr (TR) {
            static_assert(NTR == 2, "TR: units (kh, ks) with hh = transposer warp");
            uint32_t lv[8], sv[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
              lv[j] = vr + la[j];   // vr: a multiple of 1024
              sv[j] = vtt + sa[j];  // vtt: a multiple of 1024
            }
#pragma unroll
            for (int kh = 0; kh < 2; kh++)
#pragma unroll
              for (int ks = 0; ks < BN / 32; ks++) {
                uint32_t sw[4][2];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                  for (int w = 0; w < 2; w++) sw[i][w] = lds32((lv[2 * i + w] ^ ((uint32_t)kh << 6)) + 4096u * ks);
                const uint32_t cc = (uint32_t)(((BN == 128 ? 0 : 4 * kh) + 2 * ks) << 4);  // cu ^ tw_ (even), << 4
                const uint32_t ho = BN == 128 ? (uint32_t)(kh * LY::VTH) : 0u;
#pragma unroll
                for (int rh = 0; rh < 2; rh++) {
                  const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
                  const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
                  sts32((sv[4 * rh + 0] ^ cc) + ho, prmt(a01, a23, 0x5410));
                  sts32((sv[4 * rh + 1] ^ cc) + ho, prmt(a01, a23, 0x7632));
                  sts32((sv[4 * rh + 2] ^ cc) + ho, prmt(b01, b23, 0x5410));
                  sts32((sv[4 * rh + 3] ^ cc) + ho, prmt(b01, b23, 0x7632));
                }
              }
          } else
#pragma unroll 1
          for (int uu = 0; uu < NU / NTR; uu++) {  // not unrolled: the per-unit XOR offsets would be hoisted and spilled
            const int u = uu * NTR + tw_;
            const int kh = u / (BN / 16), rem = u % (BN / 16), ks = rem >> 1, hh = rem & 1;
            const int kb0 = 32 * ks + 16 * hh;
            const uint32_t lb = vr + kb0 * 128;
            const uint32_t khx = (uint32_t)kh << 6;
            uint32_t sw[4][2];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
              for (int w = 0; w < 2; w++) sw[i][w] = lds32(lb + (ld0[2 * i + w] ^ khx));
            const int cu = BN == 128 ? 2 * ks + hh : 4 * kh + 2 * ks + hh;
            const uint32_t vth = vtt + (BN == 128 ? kh * LY::VTH : 0);
            const uint32_t cux = (uint32_t)cu << 4;
#pragma unroll
            for (int rh = 0; rh < 2; rh++) {
              const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
              const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
              sts32(vth + (st0[4 * rh + 0] ^ cux), prmt(a01, a23, 0x5410));
              sts32(vth + (st0[4 * rh + 1] ^ cux), prmt(a01, a23, 0x7632));
              sts32(vth + (st0[4 * rh + 2] ^ cux), prmt(b01, b23, 0x5410));
              sts32(vth + (st0[4 * rh + 3] ^ cux), prmt(b01, b23, 0x7632));
            }
          }
          fence_async_smem();  // V^T writes -> async proxy (wgmma)
        }
        mb_arrive(fullb(s));
        mb_arrive(emptyb(s));  // this thread's reads of V raw [s] are done
        if (PROF) {
          const long long tc = clock64();
          tw += tb - ta;
          tx += tc - tb;
        }
      }
      if (PROF && tw_ == 0 && lane == 0) {
        pr[6] = tw;
        pr[7] = tx;
        pr[11] = clock64() - t0;
      }
    }
    return;
  }
  // -------------------------------------------------------------------------------------------- consumers
#ifndef WV_EMU
  if constexpr (TU)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 216;\n" ::: "memory");
  else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
#endif
  WV9_GEOM
#undef WV9_GEOM
  const int kh = DS ? __shfl_sync(0xffffffffu, wg - 1, 0) : wg - 1, w4 = warp & 3, g = lane >> 2, t = lane & 3;
  long long pc0 = 0, pcs[4] = {0, 0, 0, 0}, pct = 0;
  unsigned long long gt0 = 0;
  if (PROF) {
    pct = clock64();
    pc0 = pct;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
  }
#define WV9_PT(i)                         \
  if constexpr (PROF) {                   \
    const long long _c = clock64();       \
    pcs[i] += _c - pct;                   \
    pct = _c;                             \
  }
  const float sc = p.sm_log2 * __ldg(p.ksc);
  const int j0 = 2 * w4, j1 = 2 * w4 + 1;
  // per-segment geometry (set at each segment start)
  int seq = 0, lo = 0, t_lo = 0, hi0 = 0, hi1 = 0, lo0 = 0, lo1 = 0, lomax = 0, kf0 = 0;
  uint32_t qbs = qb;
  constexpr int NS = BN / 2;   // S floats per thread
  constexpr int NKS = BN / 32; // PV k-steps
  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  constexpr int NO = TS ? 36 : 32;  // r11 TS: + O[:, 64..71] (column 64 = the row sum)
  // r11 DR / LZ: nb = POFF - (m finite ? m : 0) and the fast-path bound mt = m + TAU, kept across tiles
  // LZ: P <= 2^(8 + 0.75) = 430 (E4M3 max 448); LZW: offset 7, P <= 2^(7 + 1.75) = 430; a slow tile re-anchors 1.0 above
  // its exact max (so its top key is an exact power of two, 2^(POF - 1))
  constexpr float TAU = LZ ? (LZW ? 1.75f : 0.75f) : 0.f, DELTA = LZ ? 1.f : 0.f;  // integer DELTA: a slow tile's top key is exact (2^(POF - 1))
  constexpr float POF = LZW ? 7.f : POFF;  // P = 2^(x - m + POF)
  float nb0 = POF, nb1 = POF, mt0 = WNEG_INF, mt1 = WNEG_INF;
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; i++) o[i] = 0.f;
  uint32_t pa[NKS][4];
#pragma unroll
  for (int i = 0; i < NKS; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;
  float s[NS];

  if (FUSE) mb_wait(qfull, 0);  // the q tile (warps 1-3)
  // k: the segment's local tile; kf0 + k: the flat tile (ring stage / phase)
  auto stg = [&](int k) -> int { return DS ? (int)((unsigned)(kf0 + k) % (unsigned)ST) : (kf0 + k) % ST; };
  auto wait_full = [&](int k) {
    k += kf0;
    if constexpr (DS) {
      const unsigned uk = (unsigned)k;
      const int st_ = (int)(uk % (unsigned)ST);
      if (NTR > 0)
        mb_wait(fullb(st_), (uk / (unsigned)ST) & 1u);
      else
        mb_wait(landed(st_), (uk / (unsigned)ST) & 1u);
    } else {
    const int st_ = k % ST;
    if (NTR > 0)
      mb_wait(fullb(st_), (k / ST) & 1);
    else
      mb_wait(landed(st_), (k / ST) & 1);
    }
    if (!NOFC) fence_async_smem();
  };
  auto release = [&](int k) { mb_arrive(emptyb(stg(k))); };  // per thread, after its reads of stage k
  auto qk_issue = [&](int k) {
    const uint32_t kb = sb + stg(k) * SB;
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < NS; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    if constexpr (DS) {  // descriptors from 16-byte unit addresses: + 4 kh (64 B), + 2 (32 B)
      const uint32_t q16 = (qbs >> 4) + 4 * kh, k16 = (kb >> 4) + 4 * kh;
      if constexpr (BN == 128) {
        wg_qk128(s, desc_a16(q16), desc_a16(k16), 0);
        wg_qk128(s, desc_a16(q16 + 2), desc_a16(k16 + 2), 1);
      } else {
        wg_qk64(s, desc_a16(q16), desc_a16(k16), 0);
        wg_qk64(s, desc_a16(q16 + 2), desc_a16(k16 + 2), 1);
      }
    } else if constexpr (BN == 128) {
      wg_qk128(s, desc_sw128(qbs + 64 * kh), desc_sw128(kb + 64 * kh), 0);
      wg_qk128(s, desc_sw128(qbs + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    } else {
      wg_qk64(s, desc_sw128(qbs + 64 * kh), desc_sw128(kb + 64 * kh), 0);
      wg_qk64(s, desc_sw128(qbs + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    }
    wg_commit();
#else
#pragma unroll
    for (int h = 0; h < BN / 64; h++) {
      emu_qk(s + 32 * h, qbs, kb + h * 8192, 64 * kh, w4, lane, false);
      emu_qk(s + 32 * h, qbs, kb + h * 8192, 64 * kh + 32, w4, lane, true);
    }
#endif
  };
  auto pv_issue = [&](int k) {
    const uint32_t vth = sb + stg(k) * SB + 2 * TB + (BN == 128 ? kh * LY::VTH : 0);
    const int cb0 = BN == 128 ? 0 : 64 * kh;
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
    if constexpr (TS) {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++)
        wg_pv9(o, pa[ks], DS ? desc_a16(((vth + cb0) >> 4) + 2 * ks) : desc_sw128(vth + cb0 + 32 * ks));
    } else if constexpr (DS) {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_a16(((vth + cb0) >> 4) + 2 * ks));
    } else {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_sw128(vth + cb0 + 32 * ks));
    }
    wg_commit();
#else
#pragma unroll
    for (int ks = 0; ks < NKS; ks++) emu_pvn<NO>(o, pa[ks], vth, cb0 + 32 * ks, lane);
#endif
  };
  // mask + online softmax of tile k (S in s), returns the row rescale factors; P (fp32) left in s
  auto softmax = [&](int k, float& al0, float& al1) -> bool {
    const int i0 = lo + (t_lo + k) * BN;
    if (i0 + BN - 1 > seq || i0 < lomax) {
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int i = i0 + 8 * nt + 2 * t + e;
          if (i > hi0 || i < lo0) s[4 * nt + e] = WNEG_INF;
          if (i > hi1 || i < lo1) s[4 * nt + 2 + e] = WNEG_INF;
        }
    }
    bool up = true;
    if constexpr (DR || LZ) {
      // r11: per-thread tile max by a tree (no -inf seed), scaled; a shuffle-free fast path while every row's max
      // stays <= mt = m + TAU (warp vote); else the exact quad max (+ DELTA headroom) and the usual alpha
      float a0[BN / 8], a1[BN / 8];
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++) {
        a0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]);
        a1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]);
      }
      tree_max<BN / 8>(a0);  // depth log2(BN / 8), constant indices
      tree_max<BN / 8>(a1);
      float x0 = a0[0] * sc, x1 = a1[0] * sc;
      up = __any_sync(0xffffffffu, x0 > mt0 || x1 > mt1);
      if (up) {
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        const float mn0 = fmaxf(m0, x0 + DELTA), mn1 = fmaxf(m1, x1 + DELTA);
        const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
        al0 = ex2(m0 - mu0);
        al1 = ex2(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        nb0 = POF - mu0;
        nb1 = POF - mu1;
        mt0 = m0 + TAU;
        mt1 = m1 + TAU;
      } else {
        al0 = 1.f;
        al1 = 1.f;
      }
    } else {
    float mx0 = WNEG_INF, mx1 = WNEG_INF;
    if constexpr (TM) {
      float a0[BN / 8], a1[BN / 8];
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++) {
        a0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]);
        a1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]);
      }
      tree_max<BN / 8>(a0);
      tree_max<BN / 8>(a1);
      mx0 = a0[0];
      mx1 = a1[0];
    } else {
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
    const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
    al0 = ex2(m0 - mu0);
    al1 = ex2(m1 - mu1);
    m0 = mn0;
    m1 = mn1;
    nb0 = POFF - mu0;
    nb1 = POFF - mu1;
    }
    float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      s[4 * nt] = ex2(fmaf(s[4 * nt], sc, nb0));
      s[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], sc, nb0));
      s[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], sc, nb1));
      s[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], sc, nb1));
      if constexpr (!TS) {
        ls0 += s[4 * nt] + s[4 * nt + 1];
        ls1 += s[4 * nt + 2] + s[4 * nt + 3];
      }
    }
    if constexpr (!TS) {
      l0 = l0 * al0 + ls0;
      l1 = l1 * al1 + ls1;
    }
    return up;
  };
  auto pack = [&]() {  // P (fp32 in s) -> E4M3 A fragments: k-step nt >> 2, reg 2 ((nt >> 1) & 1) + row half
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      const uint32_t r0 = e4m3x2(s[4 * nt], s[4 * nt + 1]);
      const uint32_t r1 = e4m3x2(s[4 * nt + 2], s[4 * nt + 3]);
      uint32_t& x0 = pa[nt >> 2][2 * ((nt >> 1) & 1)];
      uint32_t& x1 = pa[nt >> 2][2 * ((nt >> 1) & 1) + 1];
      if (nt & 1) {
        x0 |= r0 << 16;
        x1 |= r1 << 16;
      } else {
        x0 = r0;
        x1 = r1;
      }
    }
  };
  auto rescale = [&](float al0, float al1) {
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      o[4 * nt] *= al0;
      o[4 * nt + 1] *= al0;
      o[4 * nt + 2] *= al1;
      o[4 * nt + 3] *= al1;
    }
    if constexpr (TS) {
      o[32] *= al0;
      o[34] *= al1;
    }
  };

#pragma unroll 1
  for (int sgi = 0; sgi < nseg; sgi++) {
  const Seg gs = seg_of(sgi);
  const int nt_s = gs.nt;
  seq = gs.seq;
  lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  t_lo = gs.t_lo;
  hi0 = seq + j0;
  hi1 = seq + j1;
  lo0 = p.window ? max(seq + j0 - (p.window - 1), 0) : 0;
  lo1 = p.window ? max(seq + j1 - (p.window - 1), 0) : 0;
  lomax = p.window ? max(seq + L - 1 - (p.window - 1), 0) : 0;
  qbs = qb + (TU ? 8192 * (sgi & 1) : 0);
  m0 = WNEG_INF;
  m1 = WNEG_INF;
  l0 = 0.f;
  l1 = 0.f;
  nb0 = POF;
  nb1 = POF;
  mt0 = WNEG_INF;
  mt1 = WNEG_INF;
#pragma unroll
  for (int i = 0; i < NO; i++) o[i] = 0.f;
  if constexpr (D_LO || D_LVT) {
#pragma unroll 1
    for (int k = 0; k < nt_s; k++) {
      wait_full(k);
      release(k);
    }
  } else if constexpr (MODE == 0) {
#pragma unroll 1
    for (int k = 0; k < nt_s; k++) {
      wait_full(k);
      WV9_PT(0)
      qk_issue(k);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(s);
#endif
      WV9_PT(1)
      float al0, al1;
      const bool up = softmax(k, al0, al1);
      if (!(DR || LZ) || up) rescale(al0, al1);
      pack();
      WV9_PT(2)
      pv_issue(k);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(o);
      fence_pa(pa);
#endif
      release(k);
      WV9_PT(3)
    }
  } else {
    // OVL: FA3 IntraWGOverlap. prologue: tile 0's QK + softmax; loop: QK(k), PV(k-1) in flight, wait<1>,
    // softmax(k), wait<0>, release k-1, rescale O by k's factors, pack P(k); epilogue: PV(n-1)
    if (nt_s > 0) {
      wait_full(0);
      WV9_PT(0)
      qk_issue(0);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(s);
#endif
      WV9_PT(1)
      float al0, al1;
      bool up = softmax(0, al0, al1);
      pack();
      WV9_PT(2)
#pragma unroll 1
      for (int k = 1; k < nt_s; k++) {
        wait_full(k);
        WV9_PT(0)
        qk_issue(k);
        pv_issue(k - 1);
#ifndef WV_EMU
        wg_wait<1>();
        fence_regs(s);
#endif
        WV9_PT(1)
        up = softmax(k, al0, al1);
        WV9_PT(2)
#ifndef WV_EMU
        wg_wait<0>();
        fence_regs(o);
        fence_pa(pa);
#endif
        release(k - 1);
        WV9_PT(3)
        if (!(DR || LZ) || up) rescale(al0, al1);
        pack();
        WV9_PT(2)
      }
      pv_issue(nt_s - 1);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(o);
      fence_pa(pa);
#endif
      release(nt_s - 1);
      WV9_PT(3)
    }
  }
  // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
  if constexpr (TS) {
    l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3);
    l1 = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  } else {
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  }
  const size_t slot0 = (size_t)gs.slot * 128;
  const float i0v = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1v = l1 > 0.f ? __frcp_rn(l1) : 0.f;
  if (j0 < L) {
    const size_t r = slot0 + j0 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt] * i0v, o[4 * nt + 1] * i0v);
    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POF : WNEG_INF;
  }
  if (j1 < L) {
    const size_t r = slot0 + j1 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POF : WNEG_INF;
  }
  if (TU) mb_arrive(qemptyb(sgi & 1));  // the q slot of this segment is free (its last QK completed)
  kf0 += nt_s;
  }  // segments
  if (PROF && kh == 0 && w4 == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 4; i++) pr[i] = pcs[i];
    pr[8] = ntall;
    pr[9] = clock64() - pc0;
    unsigned long long gt1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
    pr[12] = (long long)gt0;
    pr[13] = (long long)gt1;
  }
#undef WV9_PT
}

WDEV float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
WDEV float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// split merge + RMSNorm(o * v_scale) x sigmoid(gate) -> bf16; grid B * L * 16 (one CTA per row), 256 threads
// (identical to wv8's wv_merge, judge-proven: ws/wsl loads only after griddepcontrol.wait, ld.global.cg asm volatile)
constexpr int MG_MAXP = 6;
__global__ void __launch_bounds__(256) wv_merge(const Params p) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h;
  int ncl = p.nsplit;
  size_t base = (size_t)b * ncl * 128 + row;
  if (p.tu_bn) {  // TU: request b's partials are slots off_b .. off_b + n_b - 1 (inputs only: before the wait)
    const TuLane r = tu_scan(p, p.nsplit, p.tu_bn, tid & 31);
    ncl = __shfl_sync(0xffffffffu, r.nb, b);
    base = (size_t)__shfl_sync(0xffffffffu, r.off, b) * 128 + row;
  }
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = WNEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * 128;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = WNEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == WNEG_INF ? 0.f : m;
  float ov[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      ov[0] += w * xa[u].x;
      ov[1] += w * xa[u].y;
      ov[2] += w * xa[u].z;
      ov[3] += w * xa[u].w;
      ov[4] += w * xb[u].x;
      ov[5] += w * xb[u].y;
      ov[6] += w * xb[u].z;
      ov[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = ov[e];
  __syncthreads();
  if (tid < 8) {
    float M = WNEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == WNEG_INF ? 0.f : M;
    float dd = 0.f, oo[8];
#pragma unroll
    for (int e = 0; e < 8; e++) oo[e] = 0.f;
#pragma unroll 4
    for (int q = 0; q < 32; q++) {
      const float* r = red[q][c8];
      const float w = ex2(r[0] - mv);
      dd += w * r[1];
#pragma unroll
      for (int e = 0; e < 8; e++) oo[e] += w * r[2 + e];
    }
    const float inv = dd > 0.f ? vsc * __frcp_rn(dd) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      oo[e] *= inv;
      ss += oo[e] * oo[e];
    }
    ss += __shfl_xor_sync(0xffu, ss, 1);
    ss += __shfl_xor_sync(0xffu, ss, 2);
    ss += __shfl_xor_sync(0xffu, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gh2 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    float gt[8];
    {
      float2 f;
      f = __bfloat1622float2(gh[0]); gt[0] = f.x; gt[1] = f.y;
      f = __bfloat1622float2(gh[1]); gt[2] = f.x; gt[3] = f.y;
      f = __bfloat1622float2(gh2[0]); gt[4] = f.x; gt[5] = f.y;
      f = __bfloat1622float2(gh2[1]); gt[6] = f.x; gt[7] = f.y;
    }
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * 1024 + h * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
}

}  // namespace wv9

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

template <int BN, int ST, int NLD, int MODE, int VAR>
static void wv9_go(const wv9::Params& p, dim3 grid, cudaStream_t stream) {
  constexpr int SM = wv9::Lay<BN, ST, ((VAR & 32) != 0), ((VAR & 256) != 0)>::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(wv9::wv9_kernel<BN, ST, NLD, MODE, VAR>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  wv9::wv9_kernel<BN, ST, NLD, MODE, VAR><<<grid, 384, SM, stream>>>(p);
}

// config id = BN | ST << 8 | NLD << 12 | MODE << 16 | VAR << 20
#define WV9_CFGS(X) \
  X(64, 6, 2, 1, 0) \
  X(128, 4, 2, 0, 0) \
  X(128, 4, 2, 1, 32) \
  X(64, 6, 2, 1, 14848) \
  X(128, 4, 2, 0, 4864) \
  X(128, 4, 2, 1, 15136)

#ifdef WV_EMU
#undef WV9_CFGS
#define WV9_CFGS(X) \
  X(64, 3, 2, 1, 0) \
  X(128, 1, 2, 0, 0) \
  X(64, 3, 2, 1, 32) \
  X(64, 3, 2, 1, 14848) \
  X(128, 1, 2, 0, 4864) \
  X(64, 3, 2, 1, 15136)
#endif

void wv9_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
                at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B,
                int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2,
                double eps, int64_t cfgid, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof,
                int64_t nomerge) {
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv9::MG_MAXP, "WV9: nsplit out of range");
  TORCH_CHECK(L >= 1 && L <= 8, "WV9: q_len 1..8");
  wv9::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.invf = rope ? reinterpret_cast<const float*>(invf.data_ptr()) : nullptr;
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = reinterpret_cast<float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.L = (int)L;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "WV9: page size must be a power of two");
  p.page_lg = lg;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.window = (int)window;
  p.B = (int)B;
  p.tu_bn = ((cfgid >> 20) & 32) ? (int)(cfgid & 255) : 0;
  if (p.tu_bn) TORCH_CHECK(B <= 32, "WV9 TU: batch <= 32");
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = ((cfgid >> 20) & 8) ? reinterpret_cast<long long*>(prof.data_ptr()) : nullptr;
  if ((cfgid >> 20) & 8) TORCH_CHECK(prof.numel() >= B * nsplit * 16, "WV9: prof too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)nsplit, (unsigned)(p.tu_bn ? 1 : B));  // TU: nsplit = CTAs in total
  switch (cfgid) {
#define WV9_CASE(bn, st, nld, mode, var)                     \
  case (int64_t)(bn) | ((int64_t)(st) << 8) | ((int64_t)(nld) << 12) | ((int64_t)(mode) << 16) | ((int64_t)(var) << 20): \
    wv9_go<bn, st, nld, mode, var>(p, grid, stream);         \
    break;
    WV9_CFGS(WV9_CASE)
#undef WV9_CASE
    default:
      TORCH_CHECK(false, "WV9: config not compiled: ", cfgid);
  }
  C10_CUDA_CHECK(cudaGetLastError());
  if (nomerge) return;  // diagnostics: the main kernel alone
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9::wv_merge, p));
}

std::vector<int64_t> wv9_cfgs() {
  std::vector<int64_t> v;
#define WV9_LIST(bn, st, nld, mode, var) v.push_back((int64_t)(bn) | ((int64_t)(st) << 8) | ((int64_t)(nld) << 12) | ((int64_t)(mode) << 16) | ((int64_t)(var) << 20));
  WV9_CFGS(WV9_LIST)
#undef WV9_LIST
  return v;
}
'''
_WV9_DECL = ("void wv9_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, "
             "at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, "
             "int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps, "
             "int64_t cfgid, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof, int64_t nomerge);\n"
             "std::vector<int64_t> wv9_cfgs();")
_WV9 = {"mod": None, "err": None}


def _wv9_module():
    if _WV9["mod"] is None and _WV9["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            major, minor = torch.cuda.get_device_capability()
            arch = f"{major}{minor}" + ("a" if major == 9 else "")
            flags = ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([] if major == 9 else ["-DWV_EMU"])
            tag = hashlib.sha1((_WV9_CU + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _WV9["mod"] = load_inline(name=f"ad_wv9_{tag}", cpp_sources=_WV9_DECL, cuda_sources=_WV9_CU,
                                      functions=["wv9_launch", "wv9_cfgs"], extra_cuda_cflags=flags, verbose=False)
            print(f"[wv9] built in {time.time() - t0:.1f}s ({'wgmma' if major == 9 else 'emulation'})", flush=True)
        except Exception as e:  # noqa: BLE001
            _WV9["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[wv9] build failed: {_WV9['err']}", flush=True)
    return _WV9["mod"]


def _cid9(c):
    bn, st, nld, mode, var = c
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] != 9:
        # local testing (emulation build, 99 KB smem): BN128 SYNC -> 1 stage, BN128 OVL -> BN64 x 3 stages
        if bn == 128:
            bn, st, mode = (128, 1, 0) if mode == 0 else (64, 3, mode)
        else:
            st = min(st, 3)
    return bn | (st << 8) | (nld << 12) | (mode << 16) | (var << 20)


def _wv9_ok(cfg, wc):
    """WV9 bounds: tp8 head layout, q_len 1..8, power-of-two pages, windows up to 4096, a compiled config."""
    if not (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and 0 <= cfg["window"] <= 4096 and 1 <= cfg["q_len"] <= 8
            and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0 and 1 <= wc[0] <= 192
            and (not (wc[1][4] & 32) or cfg["batch"] <= 32)):  # TU: one warp scans the requests
        return False
    mod = _wv9_module() if torch.cuda.is_available() else None
    if mod is None:
        return False
    if "cfgs" not in _WV9:
        _WV9["cfgs"] = set(int(x) for x in mod.wv9_cfgs())
    return _cid9(wc[1]) in _WV9["cfgs"]


# r11 (r11/mk_r11frozen.py): consumer instruction cuts as WV9 VAR bits (r11/mk_wv9src.py), used in place of these
# board configs when compiled (else the board config itself runs: same module, identical SASS for the board configs)
_R11_UP = {(128, 4, 2, 1, 32): (128, 4, 2, 1, 15136), (64, 6, 2, 1, 0): (64, 6, 2, 1, 14848), (128, 4, 2, 0, 0): (128, 4, 2, 0, 4864)}


def _r11_up(c, data):
    u = _R11_UP.get(tuple(c))
    if u is None or _WV9["mod"] is None:
        return c
    if u[4] & 4096 and not (data["k_cache"].numel() < 2**31 and data["v_cache"].numel() < 2**31):
        u = u[:4] + (u[4] & ~4096,)  # LD: 32-bit row offsets need both caches < 2^31 bytes (a shape property)
    if "cfgs" not in _WV9:
        _WV9["cfgs"] = set(int(x) for x in _WV9["mod"].wv9_cfgs())
    return u if _cid9(u) in _WV9["cfgs"] else c


def _run_wv9(data, wc):
    ns, c = wc[0], _r11_up(wc[1], data)
    # r10: "t" = merge_t (warp per row, one wave) after the main kernel instead of wv_merge
    # (static split: <= 16 splits; TU (VAR 32): merge_tu, batch <= 32; its BN is the compiled config's: _cid9 maps
    # BN128 -> BN64 in the local emulation build)
    mt = (len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and data["config"]["batch"] <= 32) or (not (c[4] & 32) and ns <= 16)))
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    qkv = data["qkv"]
    dev = qkv.device
    # FUSE (16): q norm/RoPE/E4M3 and the new K/V rows in the kernel; else the board's hybrid pre-kernel does them
    q8 = qkv if c[4] & 16 else _pre_r(data)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns  # TU (32): ns CTAs in total, at most ns + batch partials
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _wv9_module().wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                             data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                             qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                             cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev),
                             int(bool(cfg["rope_theta"])), ws, int(mt))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out




# ------------------------------------------------------------------- r10: combined builds + WV9 merge_t
# r10/merge_t.cu: WV9 split merge with one warp per row (B*L*2 CTAs = one wave after the main kernel) instead of
# wv_merge's one 256-thread CTA per row (B*L*16 CTAs, 2-4 waves: ~12 / ~22 us of tail at full v16 / v32 in check
# c94d30f8's profile). Same math and the same PDL contract: only inputs (gate, v_scale) before griddepcontrol.wait,
# ws / wsl by ld.global.cg asm volatile after it. Used by wv9 routes whose config carries "t" (static split, <= 16
# splits); built in M2 below.
_MT_CU = r'''// WV9 split merge, warp per row (r10): merges the static-split partials of wv9_kernel (wv8's ws/wsl layout:
// slot = (b * nsplit + c) * 128 + row, row = j * 16 + h; ws[slot][64] normalized o, wsl[slot] log2-lse) and applies
// RMSNorm(o * v_scale) x sigmoid(gate) -> bf16, like wv9::wv_merge. wv_merge runs one 256-thread CTA per row
// (B * L * 16 CTAs: 2,048 at B16, 4,096 at B32 = 2-4 waves after the main kernel ends, ~12 / ~22 us of tail in
// the c94d30f8 profile); here one warp per row (8 rows per CTA, B * L * 2 CTAs: one wave), each lane 2 dims, all
// nsplit partial loads in flight, no shared memory, the row's RMSNorm sum by warp shuffles.
// PDL: launched with programmatic stream serialization right after wv9_kernel (which triggers launch_dependents);
// only inputs (gate row of qkv, v_scale) are read before griddepcontrol.wait; ws / wsl (wv9_kernel's outputs) only
// after it, by ld.global.cg asm volatile (not hoistable above the wait).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace wv9t {

struct MParams {
  const float* ws;           // [B*nsplit][128][64]
  const float* wsl;          // [B*nsplit][128]
  const __nv_bfloat16* qkv;  // [B*L][stride_tok]: gate at 20 * 64
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  int B, L, nsplit, stride_tok;
  float eps;
  // TU (token-uniform split, wv9 VAR 32): nsplit = G CTAs in total share the batch's BN-key tiles; request b's
  // partials are slots off_b .. off_b + n_b - 1, recomputed here from the step's lengths exactly as wv9::tu_scan does
  const int* seq;  // [B] cached tokens (input)
  int window;      // 0 = full layer
  int tu_bn;       // the main kernel's BN; 0 = static split
};

__device__ __forceinline__ float mt_ld1(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float2 mt_ld2(const float* a) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ float mt_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

constexpr int MT_MAXP = 16;  // splits per request handled here (more: wv9::wv_merge)

// MAXP = 4 / 8 / 16 >= nsplit. The partial loads are unconditional (a split index past nsplit re-reads split 0 and
// gets weight 0 below), so all 2 x MAXP loads issue back to back before any use (predicated loads were serialized).
// __launch_bounds__(256, 2): without the min-blocks hint ptxas holds the kernel at 32 registers (full occupancy) and
// defers half of the loads behind the exponentials (2+ dependent L2 trips); with it every load is in flight at once
// (sm_90a: 28 / 48 / 80 registers for MAXP 4 / 8 / 16; the grid B*L*2 still fits one wave).
template <int MAXP>
__global__ void __launch_bounds__(256, 2) merge_t(const MParams p) {
  const int lane = threadIdx.x & 31;
  const int rg = blockIdx.x * 8 + (threadIdx.x >> 5);  // global row (b * L + j) * 16 + h
  const bool act = rg < p.B * p.L * 16;
  const int h = rg & 15, bj = rg >> 4, b = bj / p.L, j = bj - b * p.L;
  const int ncl = p.nsplit;
  __nv_bfloat162 g = __floats2bfloat162_rn(0.f, 0.f);
  if (act) g = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)bj * p.stride_tok + 20 * 64 + h * 64 + 2 * lane);
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // wv9_kernel's partials are complete and visible
  if (!act) return;
  const size_t base = (size_t)b * ncl * 128 + (size_t)(j * 16 + h);
  float lk[MAXP];
  float2 x[MAXP];
#pragma unroll
  for (int c = 0; c < MAXP; c++) {
    const size_t slot = base + (size_t)(c < ncl ? c : 0) * 128;
    lk[c] = mt_ld1(p.wsl + slot);
    x[c] = mt_ld2(p.ws + slot * 64 + 2 * lane);
  }
  float m = -__int_as_float(0x7f800000);
#pragma unroll
  for (int c = 0; c < MAXP; c++) m = fmaxf(m, c < ncl ? lk[c] : -__int_as_float(0x7f800000));
  const float mu = m == -__int_as_float(0x7f800000) ? 0.f : m;
  float den = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll
  for (int c = 0; c < MAXP; c++) {
    const float w = c < ncl ? mt_ex2(lk[c] - mu) : 0.f;
    den += w;
    o0 += w * x[c].x;
    o1 += w * x[c].y;
  }
  const float inv = den > 0.f ? vsc * __frcp_rn(den) : 0.f;
  o0 *= inv;
  o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int k = 16; k >= 1; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  const float2 gf = __bfloat1622float2(g);
  const float y0 = __fdividef(o0 * rs, 1.f + __expf(-gf.x));
  const float y1 = __fdividef(o1 * rs, 1.f + __expf(-gf.y));
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)bj * 1024 + h * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

// TU: request b's slot range (off_b, n_b), = wv9::tu_scan / tu_cof (lane = request; B <= 32); inputs only
__device__ __forceinline__ int mt_cof(int x, int G, int T) { return (int)(((long long)(x + 1) * G + T - 1) / T) - 1; }
__device__ __forceinline__ void mt_tu_slots(const MParams& p, int lane, int b, int& off, int& nb) {
  const bool ok = lane < p.B;
  const int seq = ok ? __ldg(p.seq + lane) : 0;
  const int lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  const int nt = ok ? (seq + p.L - lo + p.tu_bn - 1) / p.tu_bn : 0;
  int x = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  const int incl = x, excl = x - nt, T = __shfl_sync(0xffffffffu, x, 31), G = p.nsplit;
  const int cf = ok ? mt_cof(excl, G, T) : 0;
  const int n = ok ? mt_cof(incl - 1, G, T) - cf + 1 : 0;
  x = n;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  off = __shfl_sync(0xffffffffu, x - n, b);
  nb = __shfl_sync(0xffffffffu, n, b);
}

// TU merge: warp per row as merge_t; a request's n_b partials (1 .. ~G) are merged in chunks of CH (all loads of a
// chunk in flight, unconditional with the index clamped) with a running max (online rescaling between chunks).
template <int CH>
__global__ void __launch_bounds__(256, 2) merge_tu(const MParams p) {
  const int lane = threadIdx.x & 31;
  const int rg = blockIdx.x * 8 + (threadIdx.x >> 5);  // global row (b * L + j) * 16 + h
  const bool act = rg < p.B * p.L * 16;
  const int h = rg & 15, bj = act ? rg >> 4 : 0, b = bj / p.L, j = bj - b * p.L;
  int off, nb;
  mt_tu_slots(p, lane, b, off, nb);  // full warp (inactive warps too: uniform shuffles)
  __nv_bfloat162 g = __floats2bfloat162_rn(0.f, 0.f);
  if (act) g = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)bj * p.stride_tok + 20 * 64 + h * 64 + 2 * lane);
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // wv9_kernel's partials are complete and visible
  if (!act) return;
  const size_t base = (size_t)off * 128 + (size_t)(j * 16 + h);
  const float NINF = -__int_as_float(0x7f800000);
  float m = NINF, den = 0.f, o0 = 0.f, o1 = 0.f;
  for (int c0 = 0; c0 < nb; c0 += CH) {
    float lk[CH];
    float2 x[CH];
#pragma unroll
    for (int i = 0; i < CH; i++) {
      const size_t slot = base + (size_t)(c0 + i < nb ? c0 + i : c0) * 128;
      lk[i] = mt_ld1(p.wsl + slot);
      x[i] = mt_ld2(p.ws + slot * 64 + 2 * lane);
    }
    float mc = NINF;
#pragma unroll
    for (int i = 0; i < CH; i++) mc = fmaxf(mc, c0 + i < nb ? lk[i] : NINF);
    const float mn = fmaxf(m, mc);
    const float mu = mn == NINF ? 0.f : mn;
    const float sc = m == NINF ? 0.f : mt_ex2(m - mu);  // rescale of the running sums (0 while they are empty)
    den *= sc;
    o0 *= sc;
    o1 *= sc;
#pragma unroll
    for (int i = 0; i < CH; i++) {
      const float w = c0 + i < nb ? mt_ex2(lk[i] - mu) : 0.f;
      den += w;
      o0 += w * x[i].x;
      o1 += w * x[i].y;
    }
    m = mn;
  }
  const float inv = den > 0.f ? vsc * __frcp_rn(den) : 0.f;
  o0 *= inv;
  o1 *= inv;
  float ss = o0 * o0 + o1 * o1;
#pragma unroll
  for (int k = 16; k >= 1; k >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, k);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  const float2 gf = __bfloat1622float2(g);
  const float y0 = __fdividef(o0 * rs, 1.f + __expf(-gf.x));
  const float y1 = __fdividef(o1 * rs, 1.f + __expf(-gf.y));
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)bj * 1024 + h * 64 + 2 * lane) = __floats2bfloat162_rn(y0, y1);
}

}  // namespace wv9t

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// launch right after wv9_launch(..., nomerge = 1) on the same stream (PDL: it may start while wv9_kernel runs)
// tu_bn > 0: TU partials (nsplit = G CTAs in total, B <= 32), seq / window as given to wv9_launch
void wv9m_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, int64_t B, int64_t L,
                 int64_t nsplit, int64_t stride_tok, double eps, at::Tensor seq, int64_t window, int64_t tu_bn) {
  TORCH_CHECK(tu_bn > 0 ? (B <= 32 && nsplit >= 1) : (nsplit >= 1 && nsplit <= wv9t::MT_MAXP),
              "WV9 merge_t: static nsplit 1..16, TU batch <= 32");
  TORCH_CHECK(L >= 1 && L <= 8 && B >= 1, "WV9 merge_t: q_len 1..8");
  wv9t::MParams p;
  p.ws = reinterpret_cast<const float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<const float*>(wsl.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.B = (int)B;
  p.L = (int)L;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.eps = (float)eps;
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.window = (int)window;
  p.tu_bn = (int)tu_bn;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((B * L * 16 + 7) / 8), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  if (tu_bn > 0)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_tu<8>, p));
  else if (nsplit <= 4)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_t<4>, p));
  else if (nsplit <= 8)
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_t<8>, p));
  else
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9t::merge_t<16>, p));
}
'''
_MT_DECL = ("void wv9m_launch(at::Tensor ws, at::Tensor wsl, at::Tensor qkv, at::Tensor vsc, at::Tensor out, int64_t B, "
            "int64_t L, int64_t nsplit, int64_t stride_tok, double eps, at::Tensor seq, int64_t window, int64_t tu_bn);")
_M1 = {"mod": None, "err": None}
_M2 = {"mod": None, "err": None}


def _mt_ok():
    """merge_t is available: M2 (WV8 + WV9 + merge_t) built and serving WV9."""
    return _M2["mod"] is not None and _WV9["mod"] is _M2["mod"]


def _m_flags():
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    # locally (no sm_90a): the WV / WV8 / WV9 mma.sync emulation flags of their separate builds (C1 / SL ignore them)
    return arch, ["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + (
        [] if major == 9 else ["-DWV_EMU", "-DWV_STAGES=3"])


def _m1_module():
    """C1 + SL + WV (sources unchanged) as ONE load_inline extension: one torch-header host compile instead of three
    (~37-45 s each on the judge). C1 is built for sm_90a here (its separate build used sm_90). On success the _C1 /
    _SL / _WV slots point at it (their builders return it); on failure the separate builds run as before."""
    if _M1["mod"] is None and _M1["err"] is None and _C1["mod"] is None and _SL["mod"] is None and _WV["mod"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            if torch.cuda.get_device_capability()[0] < 9:
                raise RuntimeError("SL needs thread-block clusters (sm_90+)")
            arch, flags = _m_flags()
            cu = _C1_CU + "\n" + _SL_CU + "\n" + _WV_CU
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"ad_m1_{tag}", cpp_sources=_C1_DECL + "\n" + _SL_DECL + "\n" + _WV_DECL,
                              cuda_sources=cu, functions=["c1_launch", "sl_launch", "sl_clusters", "wv_launch"],
                              extra_cuda_cflags=flags, verbose=False)
            _M1["mod"] = _C1["mod"] = _SL["mod"] = _WV["mod"] = mod
            print(f"[m1] C1 + SL + WV built as one module in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _M1["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[m1] combined build failed ({_M1['err']}); separate builds", flush=True)
    return _M1["mod"]


def _m2_module():
    """WV8 + WV9 + merge_t (WV8 / WV9 sources unchanged) as ONE load_inline extension. On success the _WV8 / _WV9
    slots point at it; on failure WV8 and WV9 build separately as before and merge_t is unavailable (wv9 routes then
    use wv_merge)."""
    if _M2["mod"] is None and _M2["err"] is None and _WV8["mod"] is None and _WV9["mod"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            arch, flags = _m_flags()
            cu = _WV8_CU + "\n" + _WV9_CU + "\n" + _MT_CU
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            mod = load_inline(name=f"ad_m2_{tag}", cpp_sources=_WV8_DECL + "\n" + _WV9_DECL + "\n" + _MT_DECL,
                              cuda_sources=cu, functions=["wv_launch", "wv9_launch", "wv9_cfgs", "wv9m_launch"],
                              extra_cuda_cflags=flags, verbose=False)
            _M2["mod"] = _WV8["mod"] = _WV9["mod"] = mod
            print(f"[m2] WV8 + WV9 + merge_t built as one module in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            _M2["err"] = f"{type(e).__name__}: {str(e)[-300:]}"
            print(f"[m2] combined build failed ({_M2['err']}); separate builds", flush=True)
    return _M2["mod"]


# ------------------------------------------------------------------- r10: _pre_kernel_r (WV9's pre-kernel, one DRAM trip)
# The board's _pre_kernel loads the token's q/k/v rows, then (RoPE) the position and inverse frequencies, then the
# cache row / scales: up to three dependent cold-L2 trips, plus a second (permuted, d ^ 1) load of the rows for the
# RoPE partner. In check c1916ceb's profile it takes 4.8 us at sliding verify B32 (RoPE) vs 1.9 us at full verify
# B32. Here every scalar input is loaded first, together with the rows (one trip), and the RoPE partner comes from the
# loaded rows by a reshape / split into (even, odd) pairs instead of a second load. Same math as _pre_kernel
# (RMSNorm, interleaved GPT-J RoPE pairs (2i, 2i+1) by pos * invf[i], q -> E4M3, k / v -> E4M3 cache rows / scale).
@triton.jit
def _pre_kernel_r(qkv_ptr, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, ksc_ptr, vsc_ptr, invf_ptr, stride_tok, eps,
                  HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, HP2: tl.constexpr):
    t = tl.program_id(0)
    loc = tl.load(loc_ptr + t)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    h = tl.arange(0, HP2)[:, None]
    d = tl.arange(0, 64)[None, :]
    valid = (h < HQ + 2 * HKV) & (d < 64)
    is_q = h < HQ
    is_k = (h >= HQ) & (h < HQ + HKV)
    is_v = (h >= HQ + HKV) & valid
    base = t * stride_tok + h * 64
    if ROPE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ang = pos * tl.load(invf_ptr + tl.arange(0, 32))  # [32]: pair i rotates by pos * invf[i]
    x = tl.load(qkv_ptr + base + d, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / 64 + eps)
    xn = x * rstd[:, None]
    if ROPE:
        cs = libdevice.cos(ang)[None, :]
        sn = libdevice.sin(ang)[None, :]
        xe, xo = tl.split(tl.reshape(xn, [HP2, 32, 2]))
        xn = tl.reshape(tl.join(xe * cs - xo * sn, xe * sn + xo * cs), [HP2, 64])
    tl.store(q8_ptr + t * (HQ * 64) + h * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
    tl.store(kc_ptr + loc * (HKV * 64) + (h - HQ) * 64 + d, (xn / ksc).to(tl.float8e4nv), mask=is_k & valid)
    tl.store(vc_ptr + loc * (HKV * 64) + (h - HQ - HKV) * 64 + d, (x / vsc).to(tl.float8e4nv), mask=is_v)


_PRE_R = {"on": True}


def _pre_r(data):
    """WV9's pre-kernel (q -> E4M3 [T][16][64], new K/V rows -> cache): _pre_kernel_r; _pre_kernel if switched off."""
    if not _PRE_R["on"]:
        return _pre(data)
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel_r[(tokens,)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                             data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                             qkv.stride(1), RMS_EPS, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                             HP2=_next_p2(hq + 2 * hkv), num_warps=4)
    return q8


# r10 --admit: prepare-time admission (orchestrator 05:25 UTC, Kimi's decode o9i blocker): every load_inline build
# starts only if elapsed + 1.35 x its slow-node estimate fits a 270 s deadline (the judge's prepare limit is 300 s on
# the problems that have one; nodes vary +-12-15%); a combined build that fails LATE is charged in full. Mandatory
# first: M1 (C1 + SL + WV) or its separate builds, then M2 (WV8 + WV9 + merges) or its separate builds. A skipped build
# marks its slot as failed (its routes fall back exactly as for a failed build; no lazy build later).
_BUILD_EST = {"m1": 49.0, "c1": 46.0, "sl": 40.0, "wv": 38.0, "m2": 40.0, "wv8": 38.0, "wv9": 40.0}  # s, slow node
_PREP_DEADLINE_S = 270.0


def _admit(name, slot):
    if slot["mod"] is not None or slot["err"] is not None:
        return True  # already built (or the combined build serves it) / already failed: the builder returns at once
    el = time.time() - _IMPORT_T0
    if el + 1.35 * _BUILD_EST[name] <= _PREP_DEADLINE_S:
        return True
    slot["err"] = f"skipped at {el:.0f}s (prepare budget {_PREP_DEADLINE_S:.0f}s)"
    print(f"[prep] {name} build {slot['err']}", flush=True)
    return False


def _init():
    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    _inv_freq(_dev_state(dev), 500000.0, dev)
    _inv_freq(_dev_state(dev), 0.0, dev)  # full layers (no RoPE): SL-full reads these zeros; never create them in a capture
    # build (or load) the CUDA kernels now, never inside a timed or captured call; r10: combined builds, each build
    # admitted against the prepare budget (_admit), mandatory first (M1 or C1 / SL / WV, then M2 or WV8 / WV9)
    cap = torch.cuda.get_device_capability(dev)
    if cap >= (9, 0) and _admit("m1", _M1):
        _m1_module()  # C1 + SL + WV as one build
    if cap >= (8, 9) and _admit("c1", _C1):
        _c1_module()  # separately only if M1 failed (else it returns M1)
    if cap[0] >= 9 and _admit("sl", _SL):
        _sl_module()
    if cap >= (8, 9) and _admit("wv", _WV):
        _wv_module()  # wgmma on sm_90a; elsewhere the mma.sync emulation (local testing)
    if cap >= (8, 9) and _admit("m2", _M2):
        _m2_module()  # WV8 + WV9 + merge_t / merge_tu as one build
    if cap >= (8, 9) and _admit("wv8", _WV8):
        _wv8_module()  # r8 WV8 variants (full verify), same emulation path locally
    if cap >= (8, 9) and _admit("wv9", _WV9):
        _wv9_module()  # r9 WV9 (verify), same emulation path locally
    if TUNE_SL and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _TABLE.update(_tune_sl())
        except Exception as e:  # noqa: BLE001
            print(f"[tune-sl] failed: {type(e).__name__}: {e}", flush=True)
    if globals().get("LAB_SL") and torch.cuda.get_device_capability(dev)[0] == 9:
        _lab_sl(_TABLE)
    if globals().get("_lab_wv") and torch.cuda.get_device_capability(dev)[0] == 9:
        try:
            _lab_wv()
        except Exception as e:  # noqa: BLE001
            print(f"LAB wv failed: {type(e).__name__}: {str(e)[:300]}", flush=True)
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
if torch.cuda.is_available() and _WV9["mod"] is not None:
    _WV9.setdefault("cfgs", set(int(x) for x in _WV9["mod"].wv9_cfgs()))
    print("[r11] WV9 upgrades: " + "; ".join(f"{c} -> {u[4]} {'ok' if _cid9(u) in _WV9['cfgs'] else 'MISSING'}"
                                             for c, u in _R11_UP.items()), flush=True)


# ======== appended (CHECK ONLY, never submit): round-12 attention lab 4 (R12-3) -- swap-AB decode tile (SW) + PDL pre -> WV9 (PW)
# Everything above is cand_r12_frozen_b.py, unchanged. Nothing here is used by kernel_fn. Inert on other GPUs.
import hashlib  # noqa: E402

_SL12_CU = r"""// SL: compact sliding-window gated attention, decode (L=1) and verify (L<=8), for Hq=16, Hkv=2, head_dim 64,
// FP8 E4M3 paged cache. One launch per call, no global workspace, no atomics.
//   grid (NS, B) with a thread-block cluster of NS CTAs per request. The request's keys (window start of
//   token 0 .. its newest new token) are cut into 32-token tiles; CTA s gets tiles [s*nt/NS, (s+1)*nt/NS).
//   Every K/V tile of the CTA is issued at once (cp.async, 128-byte rows = both kv heads, swizzled smem);
//   the block's new tokens are the continuation of the key sequence: the CTA owning their tile normalizes /
//   ropes / quantizes them, stores them at cache_loc and writes the same FP8 bytes into its smem tile.
//   8 warps: warp w = (kv head w>>2, quarter w&3). Verify: rows = tokens 2q, 2q+1 x the 8 heads of the kv
//   head, every tile. Decode: rows = token 0 x 8 heads, tiles q, q+4, ...; merged in smem.
//   QK: f16 mma.sync m16n8k16 (q in f16, finer than E4M3; K e4m3 -> f16 exactly), PV: f16 mma.sync.
//   Partials (normalized o, lse) stay in smem; after a cluster barrier each CTA merges R/NS rows over the
//   cluster through DSMEM and applies RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

namespace sl {
namespace cg = cooperative_groups;

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, stride_tok]: q | k | v | gate
  uint8_t* kc;               // [rows, 128] fp8
  uint8_t* vc;
  const int* pt;             // [B, stride_pt]
  const int* seq;            // [B]
  const long long* loc;      // [B*L]
  const float* ksc;
  const float* vsc;
  const float* invf;         // [32]
  __nv_bfloat16* out;        // [B*L, 1024]
  int stride_tok, stride_pt, page_lg, window, L, qs_off;  // page size = 1 << page_lg
  float sm_log2, eps;
  float* ws;                 // ncl > 1 (full layers): per-cluster partials [B*ncl][R][64] (normalized o), lse [B*ncl][R]
  float* wsl;
  int ncl;                   // clusters per request (the key range is split over ncl * NS CTAs)
  int push;                  // decode: push partials to the row owners (st.async + mbarrier) instead of barrier + pull
  unsigned long long* prof;  // LAB builds only (SL_PROF): [CTA][16] globaltimer stamps of thread 0
};

#ifdef SL_PROF
#define STAMP(i)                                                                                    \
  do {                                                                                              \
    if (threadIdx.x == 0 && p.prof != nullptr) {                                                    \
      unsigned long long gt_;                                                                       \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt_)::"memory");                             \
      p.prof[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gt_;                       \
    }                                                                                               \
  } while (0)
#else
#define STAMP(i) do {} while (0)
#endif

DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
#ifdef SL_SYNC_LOAD  // r12 protocol-check build (racecheck): synchronous copy, no async proxy
  uint4 v = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  return;
#endif
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma_f16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// both halves of 4 packed e4m3 -> two f16x2 (lo: bytes 0-1, hi: bytes 2-3), no shift for the high half
DEVI void cvt_e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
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
DEVI void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
DEVI uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI float4 ld_dsm4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEVI float ld_dsm(uint32_t a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a));
  return v;
}
DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEVI void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(n) : "memory"); }
DEVI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
DEVI void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
DEVI void st_async4(uint32_t ra, float a, float b, float c, float d, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
               ::"r"(ra), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rmbar) : "memory");
}
DEVI void st_async1(uint32_t ra, float a, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               ::"r"(ra), "r"(__float_as_uint(a)), "r"(rmbar) : "memory");
}
DEVI void cp_async_mbar_arrive(uint32_t a) {
#ifdef SL_SYNC_LOAD
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
#else
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(a) : "memory");
#endif
}
DEVI void mbar_arrive_cta(uint32_t a) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
}
DEVI void mbar_wait_cta0(uint32_t a) {  // phase 0 of a CTA-local barrier (acquire.cta)
  asm volatile("{\n .reg .pred p;\n WAITC_%=:\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], 0;\n"
               " @!p bra WAITC_%=;\n}\n" ::"r"(a) : "memory");
}
DEVI void mbar_wait0(uint32_t a) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(a) : "memory");
}

// RMSNorm over a 64-dim head held by 8 consecutive lanes (8 values each), then interleaved RoPE at `pos`
// (angle = fp32(pos * inv_freq) as the reference, reduced mod 2*pi in fp64, then the MUFU sin/cos).
DEVI void norm_rope8(float (&x)[8], float4 iv, float pos, float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k] * rs, x1 = x[2 * k + 1] * rs;
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}

constexpr float POFF = 8.f;  // P' = 2^(s - m + POFF); cancels in o = PV / l

struct St {
  float m0, m1, l0, l1;
  float acc[8][4];  // [n-tile j = 4qq + r][row A e0, e1, row B e0, e1]: dim 32qq + 8t + 4e + r
};

// One 32-token tile: rows g = A (lo/hi: valid key range relative to the tile, inclusive), g + 8 = B.
template <bool MASK>
DEVI void tile(St& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int kh, float sc, int lane, int loA,
               int hiA, int loB, int hiB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    uint32_t r[4];
    ldsm_x4(kb + swz(nt * 8 + (lane & 7), kh * 4 + (lane >> 3)), r[0], r[1], r[2], r[3]);
#pragma unroll
    for (int m = 0; m < 4; m++)
    {
      uint32_t b0, b1;
      cvt_e4m3x4(r[m], b0, b1);
      mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[m][0], aq[m][1], aq[m][2], aq[m][3], b0, b1);
    }
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = nt * 8 + 2 * t + e;
        s[nt][e] = (tk >= loA && tk <= hiA) ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = (tk >= loB && tk <= hiB) ? s[nt][2 + e] : NEG_INF;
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
      uint32_t bb0[4], bb1[4];
      cvt_e4m3x4(xa, bb0[0], bb0[1]);
      cvt_e4m3x4(xb, bb0[2], bb0[3]);
      cvt_e4m3x4(ya, bb1[0], bb1[1]);
      cvt_e4m3x4(yb, bb1[2], bb1[3]);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int j = 4 * qq + r;
        mma_f16(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3],
                bb0[r], bb1[r]);
      }
    }
  }
}

// ---- r13 SW: swap-AB decode tile (see the generator's docstring)
DEVI uint32_t movm_t(uint32_t x) {
  uint32_t r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x));
  return r;
}
struct SwSt {
  float m[2], l[2];  // heads 2t, 2t+1 (replicated over g)
  float oc[4][4];    // [dim m-tile dm]: (dim 4g+dm, head 2t), (4g+dm, 2t+1), (32+4g+dm, 2t), (32+4g+dm, 2t+1)
};
DEVI void tile_sw(SwSt& W, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int kh, float sc, int lane, int lo, int hi) {
  const int g = lane >> 2, t = lane & 3;
  float s[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    s[mt][0] = s[mt][1] = s[mt][2] = s[mt][3] = 0.f;
#pragma unroll
    for (int kp = 0; kp < 2; kp++) {
      uint32_t r[4];  // matrices: (keys 16mt + 0..7, chunk 2kp), (keys + 8..15, 2kp), (0..7, 2kp + 1), (8..15, 2kp + 1)
      ldsm_x4(kb + swz(16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1), kh * 4 + 2 * kp + (lane >> 4)), r[0], r[1], r[2], r[3]);
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint32_t a0, a1, a2, a3;
        cvt_e4m3x4(r[2 * h], a0, a2);      // key g: virtual k 2t, 2t+1 | 2t+8, 2t+9
        cvt_e4m3x4(r[2 * h + 1], a1, a3);  // key g + 8
        mma_f16(s[mt][0], s[mt][1], s[mt][2], s[mt][3], a0, a1, a2, a3, aq[2 * kp + h][0], aq[2 * kp + h][2]);
      }
    }
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
      const int tk = 16 * mt + 8 * hh + g;
      const bool ok = tk >= lo && tk <= hi;
      s[mt][2 * hh] = ok ? s[mt][2 * hh] : NEG_INF;
      s[mt][2 * hh + 1] = ok ? s[mt][2 * hh + 1] : NEG_INF;
      mx0 = fmaxf(mx0, s[mt][2 * hh]);
      mx1 = fmaxf(mx1, s[mt][2 * hh + 1]);
    }
#pragma unroll
  for (int o = 4; o <= 16; o <<= 1) {
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
  }
  const float mn0 = fmaxf(W.m[0], mx0 * sc), mn1 = fmaxf(W.m[1], mx1 * sc);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(W.m[0] - mu0), al1 = ex2(W.m[1] - mu1);
  W.m[0] = mn0;
  W.m[1] = mn1;
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {  // lazy rescale (exact)
    W.l[0] *= al0;
    W.l[1] *= al1;
#pragma unroll
    for (int dm = 0; dm < 4; dm++) {
      W.oc[dm][0] *= al0;
      W.oc[dm][1] *= al1;
      W.oc[dm][2] *= al0;
      W.oc[dm][3] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  uint32_t b0[2], b1[2];
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    const float p0 = ex2(fmaf(s[mt][0], sc, nb0)), p1 = ex2(fmaf(s[mt][1], sc, nb1));
    const float p2 = ex2(fmaf(s[mt][2], sc, nb0)), p3 = ex2(fmaf(s[mt][3], sc, nb1));
    W.l[0] += p0 + p2;
    W.l[1] += p1 + p3;
    b0[mt] = movm_t(pack_h2(p0, p1));  // -> (head g, keys 16mt + 2t, +1)
    b1[mt] = movm_t(pack_h2(p2, p3));  // -> (head g, keys 16mt + 8 + 2t, +1)
  }
  const int c0 = kh * 4 + (g >> 2), wo = 4 * (g & 3);  // dims 4g..4g+3: chunk, byte offset (dims 32 + 4g: chunk + 2)
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
    const int k0 = 16 * mt + 2 * t;
    const uint32_t W0 = lds32(vb + swz(k0, c0) + wo), W1 = lds32(vb + swz(k0 + 1, c0) + wo);
    const uint32_t W2 = lds32(vb + swz(k0, c0 + 2) + wo), W3 = lds32(vb + swz(k0 + 1, c0 + 2) + wo);
    const uint32_t W4 = lds32(vb + swz(k0 + 8, c0) + wo), W5 = lds32(vb + swz(k0 + 9, c0) + wo);
    const uint32_t W6 = lds32(vb + swz(k0 + 8, c0 + 2) + wo), W7 = lds32(vb + swz(k0 + 9, c0 + 2) + wo);
    uint32_t a0[4], a1[4], a2[4], a3[4];
    cvt_e4m3x4(prmt(W0, W1, 0x5140), a0[0], a0[1]);
    cvt_e4m3x4(prmt(W0, W1, 0x7362), a0[2], a0[3]);
    cvt_e4m3x4(prmt(W2, W3, 0x5140), a1[0], a1[1]);
    cvt_e4m3x4(prmt(W2, W3, 0x7362), a1[2], a1[3]);
    cvt_e4m3x4(prmt(W4, W5, 0x5140), a2[0], a2[1]);
    cvt_e4m3x4(prmt(W4, W5, 0x7362), a2[2], a2[3]);
    cvt_e4m3x4(prmt(W6, W7, 0x5140), a3[0], a3[1]);
    cvt_e4m3x4(prmt(W6, W7, 0x7362), a3[2], a3[3]);
#pragma unroll
    for (int dm = 0; dm < 4; dm++)
      mma_f16(W.oc[dm][0], W.oc[dm][1], W.oc[dm][2], W.oc[dm][3], a0[dm], a1[dm], a2[dm], a3[dm], b0[mt], b1[mt]);
  }
}

// smem: [0, qs_off): K/V tiles (tile k: K at k*8192, V at k*8192 + 4096), later reused for the partials
//       (o [R][64] f32, lse [R]) and the decode warp-merge scratch; [qs_off, +R*128): q in f16 [R][64]
// MINB: min CTAs per SM for the register allocator (decode MINB 3 = 80 regs, 3 CTAs/SM: more clusters co-resident)
template <bool VER, int NW, int MINB, bool PIPE = false, bool SW = false>
__global__ void __launch_bounds__(NW * 32, MINB) sl_kernel(const Params p) {
  static_assert(NW == 8 || (VER && NW == 16), "8 warps, or 16 for verify");
  static_assert(!PIPE || (!VER && NW == 8), "r12 PIPE: decode, 8 warps");
  static_assert(!SW || (!VER && NW == 8), "r13 SW: decode, 8 warps");
  constexpr int NT = NW * 32;
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int R = VER ? 128 : 16;  // partial rows: token j * 16 + q head
  cg::cluster_group cluster = cg::this_cluster();
  const int NS = (int)cluster.num_blocks();  // any size (host: 1..16)
  const int s = (int)cluster.block_rank();
  const int ncl = p.ncl;
  const int b = ncl == 1 ? (int)blockIdx.y : (int)blockIdx.y / ncl;
  const int cl = (int)blockIdx.y - b * ncl;  // cluster index within the request
  if (ncl > 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // merge kernel (PDL) may start
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = VER ? p.L : 1;
  uint8_t* qs = sm + p.qs_off;
  constexpr int PS = 68;                       // partial row stride (floats): conflict-free float4 reads
  float* part = reinterpret_cast<float*>(sm);  // [R][PS]
  float* plse = part + R * PS;                 // [R]

  // ---- loads that depend on nothing
  STAMP(0);
  // push merge (decode): staging [(R + 16) (row, rank) entries][64] + lse [R + 16] + mbarrier, after the q rows
  const bool push = p.push != 0;
  float* pst = reinterpret_cast<float*>(sm + p.qs_off + R * 128);
  const uint32_t pmb = smem_u32(pst + (R + 16) * 65);
  if (push) {
    if (threadIdx.x == 0) {
      const int rl = ((int)cluster.block_rank() * R) / (int)cluster.num_blocks();
      const int rc = (((int)cluster.block_rank() + 1) * R) / (int)cluster.num_blocks() - rl;
      const int nlive = max(0, min(rl + rc, (VER ? p.L : 1) * 16) - rl);  // rows j * 16 + h with j < L get pushed
      mbar_init(pmb, 1);
      fence_mbar_init();
      mbar_expect_tx(pmb, (uint32_t)(nlive * (int)cluster.num_blocks() * 65 * 4));
    }
    cluster_arrive_relaxed();  // phase 1: the barrier is initialized (waited for right before the first push)
  }
  const int seq = __ldg(p.seq + b);
  const int c8 = tid & 7;
  const float4 iv = __ldg(reinterpret_cast<const float4*>(p.invf) + c8);
  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0); thread (row, chunk c8) of each pass
  constexpr int NQ = VER ? R * 8 / NT : 1;
#pragma unroll
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    const bool ok = (pr >> 4) < L;
    if (pr < R)
      cp_async16(qsb + pr * 128 + 16 * c8,
                 p.qkv + (ok ? (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 + 8 * c8 : 0), ok);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  // new keys/values: warp j = token, lane = (which = k0, k1, v0, v1) x 8 lanes
  const int nj = warp, which = lane >> 3;
  uint4 nraw = make_uint4(0, 0, 0, 0);
  long long nloc = 0;
  if (nj < L) {
    nraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 +
                                           (which >> 1) * 128 + (which & 1) * 64 + 8 * c8);
    nloc = p.loc[b * L + nj];
  }
  // this CTA's merge rows: thread (row mr, dims md0..md0+7)
  const int r_lo = (s * R) / NS, rpc = ((s + 1) * R) / NS - r_lo;  // this CTA's merge rows
  const int mr = tid >> 3, md0 = 8 * c8;
  const int grow = r_lo + mr;
  const bool mlive = mr < rpc && (grow >> 4) < L;
  uint2 graw0 = make_uint2(0u, 0u), graw1 = make_uint2(0u, 0u);
  if (mlive && ncl == 1) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + (grow >> 4)) * p.stride_tok + 20 * 64 + (grow & 15) * 64 + 4 * c8;
    graw0 = *reinterpret_cast<const uint2*>(gp);
    graw1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);

  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int NSP = NS * ncl, sp = cl * NS + s;  // split sp of NSP over the request's tiles
  const int t_lo = (sp * ntile) / NSP, nt = ((sp + 1) * ntile) / NSP - t_lo;
  STAMP(1);
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles (group 1); rows past the cached keys are zero-filled (the new-token rows are written after the wait).
  // The page-table loads of a warp's first PTW tiles are all issued before any cp.async (one DRAM round trip, not
  // one per tile); tiles past NW * PTW (large CTAs) take the per-tile loop.
  constexpr int PTW = 3;
  const int pmask = (1 << p.page_lg) - 1;
  int pg[PTW];
#pragma unroll
  for (int u = 0; u < PTW; u++) {
    const int k = warp + NW * u, i0 = (t_lo + k) * 32;
    pg[u] = 0;
    if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));
  }
  // r12 PIPE: tile barriers [nt] + the new-token barrier, after q (and the push staging + its mbarrier)
  const uint32_t tbar = sb + (uint32_t)(p.qs_off + R * 128 + (push ? (R + 16) * 65 * 4 + 16 : 0));
  const uint32_t ntbar = tbar + 8u * (uint32_t)nt;
  if (PIPE) {
    if (tid == 0) {
      for (int k = 0; k < nt; k++) mbar_init(tbar + 8u * k, 32);
      mbar_init(ntbar, 32);
    }
    __syncthreads();  // initialized before any arrive (the page-table loads are already in flight)
  }
#pragma unroll 1
  for (int u = 0; warp + NW * u < nt; u++) {  // one copy of the issue code (small SASS)
    const int k = warp + NW * u, i0 = (t_lo + k) * 32;
    int pgv = u == 0 ? pg[0] : (u == 1 ? pg[1] : pg[2]);
    if (u >= PTW) pgv = i0 + lane < ncached ? __ldg(ptr + ((lo + i0 + lane) >> p.page_lg)) : 0;
    const int row = (pgv << p.page_lg) + ((lo + i0 + lane) & pmask);
    const int nval = ncached - i0;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      const int tk = 4 * jj + (lane >> 3);
      const int r = __shfl_sync(0xffffffffu, row, tk);
      const bool ok = tk < nval;
      const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
      if (!PIPE || tk != nval) {  // PIPE: the new-token row is stored by warp 0 (no zero-fill to race with)
        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
      }
    }
    if (PIPE) cp_async_mbar_arrive(tbar + 8u * k);  // tile k: this thread's copies landed
  }
  asm volatile("cp.async.commit_group;\n" ::);
  STAMP(2);

  // ---- new tokens owned by this CTA: k RMSNorm + RoPE, / scale, E4M3 -> cache row (smem tile after the wait)
  const int ni = ncached + nj;
  const int nk = (ni >> 5) - t_lo;
  const bool nown = nj < L && nk >= 0 && nk < nt;  // warp-uniform
  const bool is_k = which < 2;
  const int ncol = (which & 1) * 64 + 8 * c8;
  uint2 nw = make_uint2(0u, 0u);
  if (nown) {
    float x[8], xn[8];
    bf16x8(nraw, x);
#pragma unroll
    for (int e = 0; e < 8; e++) xn[e] = x[e];
    norm_rope8(xn, iv, (float)(seq + nj), p.eps);
    const float rsc = __frcp_rn(is_k ? ksc : vsc);
    float y[8];
#pragma unroll
    for (int e = 0; e < 8; e++) y[e] = (is_k ? xn[e] : x[e]) * rsc;
    nw = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
    *reinterpret_cast<uint2*>((is_k ? p.kc : p.vc) + nloc * 128 + ncol) = nw;
  }
  STAMP(3);
  // ---- q: RMSNorm, RoPE -> f16, in place (each thread rewrites the 16 bytes it copied)
  asm volatile("cp.async.wait_group 1;\n" ::);
#pragma unroll 1
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    uint4* qp = reinterpret_cast<uint4*>(qs + pr * 128 + 16 * c8);
    float x[8];
    bf16x8(pr < R ? *qp : make_uint4(0, 0, 0, 0), x);
    norm_rope8(x, iv, (float)(seq + (pr >> 4)), p.eps);
    if (pr < R) *qp = make_uint4(pack_h2(x[0], x[1]), pack_h2(x[2], x[3]), pack_h2(x[4], x[5]), pack_h2(x[6], x[7]));
  }
  STAMP(4);
  if (PIPE) {
    __syncthreads();  // q (f16, in place) visible to every warp
    if (nown) {  // warp-uniform: warp 0 of the CTA that owns the new token's tile (L = 1)
      *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;
      mbar_arrive_cta(ntbar);  // release: the row is in smem (no cp.async writes that row in PIPE mode)
    }
  } else {
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();  // cp.async.wait_group is per-thread: all K/V tile writes (incl. zero-fills) must land before the new-token store
  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;
  __syncthreads();
  }
  STAMP(5);

  // ---- attention: warp (kv head kh, quarter wq)
  const int kh = (warp >> 2) & 1, wq = warp & 3, half = warp >> 3;  // half: 16-warp verify
  const int jA = VER ? min(2 * wq, L - 1) : 0, jB = VER ? min(2 * wq + 1, L - 1) : 0;
  uint32_t aq[4][4];
  {
    const uint8_t* qa = qs + (jA * 16 + kh * 8 + g) * 128 + 8 * t;
    const uint8_t* qb = qs + (jB * 16 + kh * 8 + g) * 128 + 8 * t;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const uint2 ua = *reinterpret_cast<const uint2*>(qa + 32 * m);
      const uint2 ub = *reinterpret_cast<const uint2*>(qb + 32 * m);
      aq[m][0] = ua.x;
      aq[m][1] = ub.x;
      aq[m][2] = ua.y;
      aq[m][3] = ub.y;
    }
  }
  const float sc = p.sm_log2 * ksc;
  // valid key indices of token j: [max(seq + j - (W-1), 0) - lo, ncached + j]
  const int loA = max(seq + jA - (p.window - 1), 0) - lo, hiA = ncached + jA;
  const int loB = max(seq + jB - (p.window - 1), 0) - lo, hiB = ncached + jB;
  St S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;
  SwSt W;  // r13 SW state (dead unless SW)
  W.m[0] = W.m[1] = NEG_INF;
  W.l[0] = W.l[1] = 0.f;
#pragma unroll
  for (int dm = 0; dm < 4; dm++) W.oc[dm][0] = W.oc[dm][1] = W.oc[dm][2] = W.oc[dm][3] = 0.f;
#pragma unroll 1
  for (int k = VER ? half : wq; k < nt; k += VER ? NW / 8 : 4) {
    const int i0 = (t_lo + k) * 32;
    const uint32_t kb = sb + k * 8192;
    if (VER && i0 >= loB && i0 + 31 <= hiA)
      tile<false>(S, aq, kb, kb + 4096, kh, sc, lane, 0, 0, 0, 0);
    else {
      if (PIPE) {
        mbar_wait_cta0(tbar + 8u * k);  // tile k landed (every issuing thread's copies, incl. zero-fills)
        if (k == (ncached >> 5) - t_lo) {  // the new token's tile (k in [0, nt): only in its owner CTA)
          mbar_wait_cta0(ntbar);
        }
      }
      if constexpr (SW)
        tile_sw(W, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0);
      else
        tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);
    }
  }
  if constexpr (SW) {  // l over the keys = over g
#pragma unroll
    for (int o = 4; o <= 16; o <<= 1) {
      W.l[0] += __shfl_xor_sync(0xffffffffu, W.l[0], o);
      W.l[1] += __shfl_xor_sync(0xffffffffu, W.l[1], o);
    }
  } else {
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  }
  if (PIPE) asm volatile("cp.async.wait_group 0;\n" ::);  // (all landed: every tile barrier completed)
  __syncthreads();  // tiles are dead from here on
  STAMP(6);

  if (VER && NW == 16) {  // the two halves of each (kv head, token pair): half 1 -> smem, half 0 merges
    float* scr = plse + R;  // [8 warps][36][32 lanes]: m0, l0, m1, l1, acc[32]
    float* my = scr + (warp & 7) * 36 * 32 + lane;
    if (half == 1) {
      my[0] = S.m0;
      my[32] = S.l0;
      my[64] = S.m1;
      my[96] = S.l1;
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) my[(4 + 4 * j + e) * 32] = S.acc[j][e];
    }
    __syncthreads();
    if (half == 0) {
      const float om0 = my[0], ol0 = my[32], om1 = my[64], ol1 = my[96];
      const float M0 = fmaxf(S.m0, om0), M1 = fmaxf(S.m1, om1);
      const float u0 = M0 == NEG_INF ? 0.f : M0, u1 = M1 == NEG_INF ? 0.f : M1;
      const float a0 = ex2(S.m0 - u0), b0 = ex2(om0 - u0), a1 = ex2(S.m1 - u1), b1 = ex2(om1 - u1);
      S.m0 = M0;
      S.m1 = M1;
      S.l0 = a0 * S.l0 + b0 * ol0;
      S.l1 = a1 * S.l1 + b1 * ol1;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        S.acc[j][0] = a0 * S.acc[j][0] + b0 * my[(4 + 4 * j) * 32];
        S.acc[j][1] = a0 * S.acc[j][1] + b0 * my[(5 + 4 * j) * 32];
        S.acc[j][2] = a1 * S.acc[j][2] + b1 * my[(6 + 4 * j) * 32];
        S.acc[j][3] = a1 * S.acc[j][3] + b1 * my[(7 + 4 * j) * 32];
      }
    }
  }
  if (push) cluster_wait();  // phase 1: every CTA's mbarrier is initialized (all threads; arrived at kernel start)
  if (VER && half == 0 && push) {  // push this warp's rows (dims 32qq + 8t + 4e + r, r = 0..3 consecutive)
    const int rA = jA * 16 + kh * 8 + g, rB = jB * 16 + kh * 8 + g;
    const float iA = S.l0 > 0.f ? __frcp_rn(S.l0) : 0.f, iB = S.l1 > 0.f ? __frcp_rn(S.l1) : 0.f;
#pragma unroll
    for (int which = 0; which < 2; which++) {
      if (2 * wq + which < L) {
        const int row = which ? rB : rA;
        const float iv = which ? iB : iA;
        const int k = ((row + 1) * NS - 1) / R, slot = (row - (k * R) / NS) * NS + s;
        const uint32_t rb = mapa(smem_u32(pst), k), rmb = mapa(pmb, k);
#pragma unroll
        for (int qq = 0; qq < 2; qq++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 2 * which + e;
            st_async4(rb + (slot * 64 + 32 * qq + 8 * t + 4 * e) * 4, S.acc[4 * qq + 0][c] * iv,
                      S.acc[4 * qq + 1][c] * iv, S.acc[4 * qq + 2][c] * iv, S.acc[4 * qq + 3][c] * iv, rmb);
          }
        if (t == 0) {
          const float ml = which ? S.m1 : S.m0, ll = which ? S.l1 : S.l0;
          st_async1(rb + ((R + 16) * 64 + slot) * 4, ll > 0.f ? ml + __log2f(ll) - POFF : NEG_INF, rmb);
        }
      }
    }
  } else if (VER && half == 0) {
    const int rA = jA * 16 + kh * 8 + g, rB = jB * 16 + kh * 8 + g;
    const float iA = S.l0 > 0.f ? __frcp_rn(S.l0) : 0.f, iB = S.l1 > 0.f ? __frcp_rn(S.l1) : 0.f;
    const bool wA = 2 * wq < L, wB = 2 * wq + 1 < L;
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int d = 32 * qq + 8 * t + 4 * e + r;
          if (wA) part[rA * PS + d] = S.acc[4 * qq + r][e] * iA;
          if (wB) part[rB * PS + d] = S.acc[4 * qq + r][2 + e] * iB;
        }
    if (t == 0) {
      if (wA) plse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
      if (wB) plse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
    }
  } else if (!VER) {
    float* scr = plse + R;  // [8 warps][8 rows][66]: m, l, acc[64]
    if constexpr (SW) {  // lane (g, t): heads 2t, 2t+1 x dims 4g + dm, 32 + 4g + dm -> the same scratch rows
#pragma unroll
      for (int e = 0; e < 2; e++) {
        float* me = scr + (warp * 8 + 2 * t + e) * 66;
        if (g == 0) {
          me[0] = W.m[e];
          me[1] = W.l[e];
        }
#pragma unroll
        for (int dm = 0; dm < 4; dm++) {
          me[2 + 4 * g + dm] = W.oc[dm][e];
          me[2 + 32 + 4 * g + dm] = W.oc[dm][2 + e];
        }
      }
    } else {
    float* my = scr + (warp * 8 + g) * 66;
    if (t == 0) {
      my[0] = S.m0;
      my[1] = S.l0;
    }
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) my[2 + 32 * qq + 8 * t + 4 * e + r] = S.acc[4 * qq + r][e];
    }
    __syncthreads();
    if (tid < 128) {  // row h = tid >> 3 = kv head h >> 3, g = h & 7
      const int h = tid >> 3;
      const float* src = scr + ((h >> 3) * 32 + (h & 7)) * 66;  // warp (h >> 3) * 4 + q -> + q * 8 * 66
      float M = NEG_INF;
#pragma unroll
      for (int q = 0; q < 4; q++) M = fmaxf(M, src[q * 528]);
      const float mu = M == NEG_INF ? 0.f : M;
      float l = 0.f, o[8];
#pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float w = ex2(src[q * 528] - mu);
        l += w * src[q * 528 + 1];
#pragma unroll
        for (int e = 0; e < 8; e++) o[e] += w * src[q * 528 + 2 + md0 + e];
      }
      const float inv = l > 0.f ? __frcp_rn(l) : 0.f;
      if (!push) {
#pragma unroll
        for (int e = 0; e < 8; e++) part[h * PS + md0 + e] = o[e] * inv;
        if (c8 == 0) plse[h] = l > 0.f ? mu + __log2f(l) - POFF : NEG_INF;
      } else {
        // row h's owner k (rows [kR/NS, (k+1)R/NS)), entry (h - r_lo(k)) * NS + s of its staging
        const int k = ((h + 1) * NS - 1) / R, slot = (h - (k * R) / NS) * NS + s;
        const uint32_t rb = mapa(smem_u32(pst), k), rmb = mapa(pmb, k);
        st_async4(rb + (slot * 64 + md0) * 4, o[0] * inv, o[1] * inv, o[2] * inv, o[3] * inv, rmb);
        st_async4(rb + (slot * 64 + md0 + 4) * 4, o[4] * inv, o[5] * inv, o[6] * inv, o[7] * inv, rmb);
        if (c8 == 0) st_async1(rb + ((R + 16) * 64 + slot) * 4, l > 0.f ? mu + __log2f(l) - POFF : NEG_INF, rmb);
      }
    }
  }
  STAMP(7);
  if (!push) {
    cluster_arrive();
    cluster_wait();  // every CTA's partial is in its smem
  }
  STAMP(8);

  // ---- gather rows [r_lo, r_lo + rpc) of every CTA of the cluster (DSMEM, one round trip): task
  // (row mr', rank k, chunk c8) -> local staging so[(mr' * NS + k)][64], sl_[mr' * NS + k]
  float* so = push ? pst : plse + R + (VER ? 0 : 8 * 8 * 66);  // past the partials (and the dead decode scratch)
  float* sl_ = so + (R + 16) * 64;  // rpc * NS <= R + NS - 1 staged (row, rank) pairs
  if (push) {
    cluster_arrive_relaxed();  // phase 2 (pushes issued); waited for before exit
    mbar_wait0(pmb);           // every rank's partial of this CTA's rows has landed in the staging
  } else {
    constexpr int NTK = (8 * (R + 15) + NT - 1) / NT;
    float lk[NTK];
    float4 va[NTK], vb[NTK];
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3, k = rk % NS, row = r_lo + rk / NS;
      if (rk < rpc * NS) {
        const uint32_t ra = mapa(smem_u32(part + row * PS + 4 * c8), k);
        lk[u] = ld_dsm(mapa(smem_u32(plse + row), k));
        va[u] = ld_dsm4(ra);
        vb[u] = ld_dsm4(ra + 128);
      }
    }
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3;  // = mr' * NS + k
      if (rk < rpc * NS) {
        if (c8 == 0) sl_[rk] = lk[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 4 * c8) = va[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 32 + 4 * c8) = vb[u];
      }
    }
  }
  STAMP(9);
  if (!push) {
    cluster_arrive_relaxed();  // done reading the other CTAs' smem (values consumed)
    __syncthreads();
  }
  // ---- merge (local smem); thread (row mr, c8) holds dims 4c8..4c8+3 (o[0..3]) and 32+4c8..+3 (o[4..7])
  float o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
  if (mr < rpc) {
    const float* sr = so + mr * NS * 64;
    const float* lr = sl_ + mr * NS;
    // groups of 4 ranks, unrolled with predicates: 4 independent smem loads in flight (compact code)
    float M = NEG_INF;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) M = fmaxf(M, k0 + u < NS ? lr[k0 + u] : NEG_INF);
    }
    const float mu = M == NEG_INF ? 0.f : M;
    float den = 0.f;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = k0 + u;
        if (k < NS) {
          const float w = ex2(lr[k] - mu);
          den += w;
          const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
          const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
          o[0] += w * xa.x;
          o[1] += w * xa.y;
          o[2] += w * xa.z;
          o[3] += w * xa.w;
          o[4] += w * xb.x;
          o[5] += w * xb.y;
          o[6] += w * xb.z;
          o[7] += w * xb.w;
        }
      }
    }
    const float inv = den > 0.f ? (ncl == 1 ? vsc : 1.f) * __frcp_rn(den) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] *= inv;
    if (ncl > 1 && (grow >> 4) < L) {  // this cluster's partial of row grow -> workspace (merged by sl_merge)
      const size_t slot = (size_t)(b * ncl + cl) * R + grow;
      *reinterpret_cast<float4*>(p.ws + slot * 64 + 4 * c8) = make_float4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<float4*>(p.ws + slot * 64 + 32 + 4 * c8) = make_float4(o[4], o[5], o[6], o[7]);
      if (c8 == 0) p.wsl[slot] = den > 0.f ? mu + __log2f(den) : NEG_INF;
    }
  }
  if (ncl > 1) {  // uniform: the merge kernel normalizes and gates
    STAMP(10);
    cluster_wait();
    STAMP(11);
    return;
  }
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss += o[e] * o[e];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (mlive) {
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    float gt[8];
    bf16x8(make_uint4(graw0.x, graw0.y, graw1.x, graw1.y), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(o[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(o[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + (grow >> 4)) * 1024 + (grow & 15) * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
  STAMP(10);
  cluster_wait();  // nobody reads this CTA's smem any more
  STAMP(11);
}

DEVI float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
DEVI float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// Merge of the ncl cluster partials of each row (full layers), then RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
// grid B * L * 16 (one CTA per row j * 16 + h), 256 threads: thread (partial group pg = tid >> 3, c8 = tid & 7)
// loads partials pg, pg + 32, ... (dims 4c8..+3 and 32+4c8..+3) all at once, merges them locally, then the 32 groups
// are merged through smem by warp 0's first 8 lanes. Launched with programmatic stream serialization: the partials
// are read only after griddepcontrol.wait (ld.global.cg, asm volatile).
constexpr int MG_MAXP = 6;  // partials per thread: ncl <= 32 * 6
__global__ void __launch_bounds__(256) sl_merge(const Params p, int R) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h, ncl = p.ncl;
  // inputs of the step (not written by sl_kernel): gate, v scale
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // sl_kernel's partials are complete and visible
  const size_t base = (size_t)b * ncl * R + row;
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = NEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * R;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = NEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == NEG_INF ? 0.f : m;
  float o[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      o[0] += w * xa[u].x;
      o[1] += w * xa[u].y;
      o[2] += w * xa[u].z;
      o[3] += w * xa[u].w;
      o[4] += w * xb[u].x;
      o[5] += w * xb[u].y;
      o[6] += w * xb[u].z;
      o[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = o[e];
  __syncthreads();
  if (tid < 8) {  // warp 0, lanes 0..7 (pg 0): merge the 32 groups
    float M = NEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == NEG_INF ? 0.f : M;
    float dd = 0.f, oo[8];
#pragma unroll
    for (int e = 0; e < 8; e++) oo[e] = 0.f;
#pragma unroll 4
    for (int q = 0; q < 32; q++) {
      const float* r = red[q][c8];
      const float w = ex2(r[0] - mv);
      dd += w * r[1];
#pragma unroll
      for (int e = 0; e < 8; e++) oo[e] += w * r[2 + e];
    }
    const float inv = dd > 0.f ? vsc * __frcp_rn(dd) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      oo[e] *= inv;
      ss += oo[e] * oo[e];
    }
    ss += __shfl_xor_sync(0xffu, ss, 1);
    ss += __shfl_xor_sync(0xffu, ss, 2);
    ss += __shfl_xor_sync(0xffu, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    float gt[8];
    bf16x8(make_uint4(g0.x, g0.y, g1.x, g1.y), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * 1024 + h * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
}

}  // namespace sl

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// kernel attributes only ever grow (one setting serves every smaller launch)
template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW, MB, PIPE, SW>;
  cudaError_t e = cudaSuccess;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    smem_set = smem;
  }
  if (ns > 8 && !np_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
    np_set = true;
  }
  return e;
}

static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ns, (unsigned)B, 1);
  cfg.blockDim = dim3(32 * nw, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)ns;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}

template <bool VER, int NW, int MB, bool PIPE = false, bool SW = false>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW, MB, PIPE, SW>(smem, ns)));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB, PIPE, SW>, p));
}

template <bool VER, int NW, int MB>
static int sl_occ(int ns, int smem) {
  int n = 0;
  if (sl_attr<VER, NW, MB>(smem, ns) != cudaSuccess) return 0;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, 1, smem, NW, 0, attr);
  if (cudaOccupancyMaxActiveClusters(&n, sl::sl_kernel<VER, NW, MB>, &cfg) != cudaSuccess) return 0;
  return n;
}

// max co-resident clusters for (L, ns, smem, warps); 0 = cannot launch
int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw) {
  const int n = L == 1 ? (nw == 3 ? sl_occ<false, 8, 3>((int)ns, (int)smem) : sl_occ<false, 8, 0>((int)ns, (int)smem))
                       : (nw == 16 ? sl_occ<true, 16, 1>((int)ns, (int)smem) : sl_occ<true, 8, 0>((int)ns, (int)smem));
  cudaGetLastError();  // clear any error of the attribute calls (e.g. smem above the opt-in limit)
  return n;
}

static unsigned long long* g_sl_prof = nullptr;  // LAB builds only
void sl_prof_set(at::Tensor buf) {
  g_sl_prof = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
}

void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L,
               int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem,
               int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl,
               int64_t push) {
  sl::Params p;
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
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "SL: page size must be a power of two");
  p.page_lg = lg;
  p.window = (int)window;
  p.L = (int)L;
  p.qs_off = (int)qs_off;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = g_sl_prof;
  p.ncl = (int)ncl;
  p.push = (push & 1) ? 1 : 0;
  const bool pipe = ((push >> 1) & 1) != 0;  // r12 PIPE (decode, 8 warps)
  const bool sw = ((push >> 2) & 1) != 0;    // r13 SW (swap-AB decode tile, 8 warps)
  p.ws = ncl > 1 ? reinterpret_cast<float*>(ws.data_ptr()) : nullptr;
  p.wsl = ncl > 1 ? reinterpret_cast<float*>(wsl.data_ptr()) : nullptr;
  const int gy = (int)(B * ncl);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (L == 1 && sw && pipe)  // r13: SW + PIPE
    sl_go<false, 8, 0, true, true>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1 && sw)  // r13: SW
    sl_go<false, 8, 0, false, true>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1 && pipe)  // r12: decode PIPE (per-tile barriers)
    sl_go<false, 8, 0, true>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM
    sl_go<false, 8, 3>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1)
    sl_go<false, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  else if (nw == 16)
    sl_go<true, 16, 1>(p, (int)ns, gy, (int)smem, stream);
  else
    sl_go<true, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  TORCH_CHECK(ncl <= 32 * sl::MG_MAXP, "SL: too many clusters per request for sl_merge");
  if (ncl > 1) {  // merge the clusters' partials (programmatic dependent launch: overlaps sl_kernel's tail)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_merge, p, (int)(L == 1 ? 16 : 128)));
  }
}
"""
_WV9PW_CU = r"""// WV9 (round 9, L1): warp-specialized FP8 GQA verify kernel, Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache.
//   After the board's hybrid pre-kernel (q -> E4M3 [T][16][64], new K/V rows already stored in the cache).
//   One CTA per (split, request), 384 threads, 1 CTA/SM, roles:
//     WG0 warp 0 (+ warp 3 with NLD=2, all 4 warps with NLD=4 = LOADONLY diagnostic only): LOADER. Page-table
//       entries of tile k+2 are loaded (LDG, coalesced) while tile k is issued; per row one SHFL broadcast; K and V
//       128-byte rows by cp.async 16 B (each warp-instruction covers 4 whole rows), zero-filled past the request's
//       end; cp.async.mbarrier.arrive.noinc landed[s].
//     WG0 warps 1-2: TRANSPOSER. wait landed[s]; V raw [BN keys][128 B] -> fp8 V^T per kv head [64 dims][keys]
//       (wv8's judge-proven FP8PV byte transpose, keys permuted to the wgmma A-fragment order); fence.proxy.async;
//       arrive full[s] and empty[s] (per thread).
//     WG1, WG2: CONSUMERS, kv head kh = wg - 1, M = 64 rows (row = token * 8 + q head of the group).
//       S = Q K^T: wgmma m64nBNk32 e4m3 SS x 2; online softmax (FP32, exp2), P -> E4M3 (x 2^8, as FA3/wv8);
//       O += P V: wgmma m64n64k32 e4m3 RS x BN/32 (P from registers, V^T from smem).
//       MODE 0 SYNC: QK -> wait -> softmax -> PV -> wait -> release.  MODE 1 OVL (FA3 IntraWGOverlap):
//       QK(k) and PV(k-1) in flight together; wait<1>; softmax(k); wait<0>; release k-1; rescale O; pack P(k).
//   One barrier triple per stage (landed / full / empty). Partials (normalized o, log2-lse) in wv8's ws/wsl layout;
//   wv_merge (= wv8's, judge-proven, PDL) merges splits and applies RMSNorm(o v_scale) x sigmoid(gate) -> bf16.
// WV_EMU (sm_80+, local testing): the same roles, mbarriers, smem layouts; mma.sync instead of wgmma, no setmaxnreg.
// VAR bits: 1 D_LOADONLY (transposer and consumers only wait/release: the ring alone), 2 D_LOADVT (the transposer
// runs, consumers only wait/release), 4 NOFC (no consumer-side fence.proxy.async after the full wait), 8 PROF
// (clock64 phase sums per role -> p.prof), 16 FUSE (no pre-kernel: WG0 warps 1-3 RMSNorm(+RoPE) q -> E4M3 into the
// Q tile (qfull barrier); the CTA whose segment holds the new tokens has them zero-filled by the loader, and the
// transposer warps normalize/rope/quantize the new K/V rows, store them at cache_loc and into the landed smem tile
// before the transpose). 1 and 2 are DIAGNOSTICS (wrong results by design).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv9x {

struct Params {
  const uint8_t* q8;         // [B*L][16][64] fp8 (pre-kernel)
  uint8_t* kc;               // [rows][128] fp8 (FUSE: the new rows are written here)
  uint8_t* vc;
  const long long* loc;      // [B*L] cache rows of the new tokens (FUSE)
  const float* invf;         // [32] RoPE inverse frequencies (FUSE, sliding layers), nullptr = no RoPE
  const int* pt;             // [B][stride_pt]
  const int* seq;            // [B] cached tokens (the L new ones follow)
  const __nv_bfloat16* qkv;  // [B*L][stride_tok] (gate for the merge)
  const float* ksc;
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  float* ws;                 // [B*nsplit][128][64]
  float* wsl;                // [B*nsplit][128]
  int L, stride_pt, page_lg, nsplit, stride_tok;
  int window;                // 0 = full layer; else token j attends [max(seq + j - (window - 1), 0), seq + j]
  int B;                     // requests
  int tu_bn;                 // TU (token-uniform split): the main kernel's BN (the merge recomputes the split); 0 = static
  float sm_log2, eps;
  long long* prof;           // PROF: [grid][16]
};

constexpr float POFF = 8.f;  // P = 2^(x - m + 8) <= 256 (E4M3 max 448)

WDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#ifndef WV9_SYNC_LOAD
WDEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
WDEV void cp_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
#else
// local racecheck build only: synchronous 16-byte copies + a plain (release) mbarrier arrive, so the sanitizer sees the
// producer -> consumer ordering through ordinary mbarrier semantics (it does not follow cp.async.mbarrier.arrive
// completion across threads)
WDEV void cp16(uint32_t dst, const void* src, bool valid) {
  uint4 v = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
WDEV void cp_arrive_noinc(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
#endif
WDEV void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
WDEV void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
WDEV void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred q;\n WV9_W:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n @!q bra WV9_W;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
WDEV void mb_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
WDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
// 128B swizzle: 16-byte chunk c of 128-byte row r (tile base 1024-aligned)
WDEV uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
WDEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
WDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
WDEV uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
WDEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory"); }
WDEV uint32_t e4m3x2(float lo, float hi) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
WDEV uint32_t f4_to_e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
WDEV void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
// interleaved RoPE of 8 dims (4 pairs) at position pos: fp32 angle as the reference, reduced mod 2 pi in fp64, then
// the MUFU sin/cos (wv8's, judge-proven in WV /f)
WDEV void rope8(float (&x)[8], const float* invf, int c8, float pos) {
  const float4 iv = __ldg(reinterpret_cast<const float4*>(invf) + c8);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k], x1 = x[2 * k + 1];
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}
// RMSNorm over 64 values held by 8 consecutive lanes (8 each); every lane of the warp must call it
WDEV void rms8(float (&x)[8], float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
}
template <int N>
WDEV void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
template <int W>
WDEV void tree_max_step(float* a) {
#pragma unroll
  for (int i = 0; i < W; i++) a[i] = fmaxf(a[i], a[i + W]);
}
template <int N>
WDEV void tree_max(float (&a)[N]) {  // a[0] = max of a[0..N), N a power of two
  if constexpr (N >= 32) tree_max_step<16>(a);
  if constexpr (N >= 16) tree_max_step<8>(a);
  if constexpr (N >= 8) tree_max_step<4>(a);
  if constexpr (N >= 4) tree_max_step<2>(a);
  if constexpr (N >= 2) tree_max_step<1>(a);
}
template <int N>
WDEV void fence_pa(uint32_t (&a)[N][4]) {  // P fragments stay live (in their registers) until the PV wgmma completed
#pragma unroll
  for (int i = 0; i < N; i++)
#pragma unroll
    for (int e = 0; e < 4; e++) asm volatile("" : "+r"(a[i][e])::"memory");
}

#ifndef WV_EMU
WDEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
WDEV uint64_t desc_a16(uint32_t a16) {  // r11 DS: = desc_sw128(a16 << 4) for a16 < 2^14
  return (uint64_t)(a16 + (1u << 16)) | ((uint64_t)((1024 >> 4) | (1u << 30)) << 32);
}
WDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
WDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
WDEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
#define W9R8(d, o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
// S[64 x 64] (+)= Q[64 x 32] K[64 x 32]^T, e4m3, SS
WDEV void wg_qk64(float (&d)[32], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24)
      : "l"(da), "l"(db), "r"(accum));
}
// S[64 x 128] (+)= Q[64 x 32] K[128 x 32]^T, e4m3, SS
WDEV void wg_qk128(float (&d)[64], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
      "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,"
      "%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24), W9R8(d, 32), W9R8(d, 40), W9R8(d, 48), W9R8(d, 56)
      : "l"(da), "l"(db), "r"(accum));
}
// O[64 x 64] += P[64 x 32 e4m3, registers] Vt[64 x 32]^T (B K-major in smem: V^T rows, keys permuted)
WDEV void wg_pv8(float (&d)[32], const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
// r11 TS: O[64 x 72] += P[64 x 32] Vt[72 x 32]^T (rows 64..71 = ones / zeros: O[:, 64] = row sum of P)
WDEV void wg_pv9(float (&d)[36], const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31,%32,%33,%34,%35}, {%36,%37,%38,%39}, %40, 1, 1, 1;\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#else
WDEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
WDEV void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// S for 64 keys (rows of kb), this warp's 16 rows 16 w4.., k-step at byte column cb (32 B)
WDEV void emu_qk(float* d, uint32_t qb, uint32_t kb, int cb, int w4, int lane, bool accum) {
  if (!accum)
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] = 0.f;
  const int mi = lane >> 3, rr = lane & 7;
  uint32_t a0, a1, a2, a3;
  {
    const int r = 16 * w4 + rr + 8 * (mi & 1);
    ldsm_x4(qb + swz(r, (cb >> 4) + (mi >> 1)), a0, a1, a2, a3);
  }
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(kb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a0, a1, a2, a3, b0, b1);
    mma_e4m3(&d[4 * nt + 4], a0, a1, a2, a3, b2, b3);
  }
}
template <int N>
WDEV void emu_pvn(float (&d)[N], const uint32_t* a, uint32_t vtb, int cb, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_e4m3(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
  if constexpr (N == 36) {  // r11 TS: the 9th n-tile (rows 64..71)
    uint32_t b0, b1, b2, b3;
    ldsm_x4(vtb + swz(64 + rr, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[32], a[0], a[1], a[2], a[3], b0, b1);
  }
}
WDEV void emu_pv8(float (&d)[32], const uint32_t* a, uint32_t vtb, int cb, int lane) { emu_pvn<32>(d, a, vtb, cb, lane); }
#endif

// TU (token-uniform split, B <= 32): the requests' BN-key tiles concatenated (T in total) are cut into G equal
// ranges, CTA c takes [c T / G, (c + 1) T / G) -- possibly parts of several requests (segments). Computed from the
// fresh lengths by one warp (lane = request): tile prefix, and the partial slots: request b's partials are the CTAs
// cof(first tile) .. cof(last tile), stored at off_b + (c - cof(first)) (off = prefix of the per-request counts).
struct TuLane {
  int T, excl, incl, cf, nb, off, seq;
};
WDEV int tu_cof(int x, int G, int T) { return (int)(((long long)(x + 1) * G + T - 1) / T) - 1; }  // CTA of tile x
WDEV TuLane tu_scan(const Params& p, int G, int bn, int lane) {
  TuLane r;
  const bool ok = lane < p.B;
  r.seq = ok ? __ldg(p.seq + lane) : 0;
  const int lo = p.window ? max(r.seq - (p.window - 1), 0) : 0;
  const int nt = ok ? (r.seq + p.L - lo + bn - 1) / bn : 0;
  int x = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  r.incl = x;
  r.excl = x - nt;
  r.T = __shfl_sync(0xffffffffu, x, 31);
  r.cf = ok ? tu_cof(r.excl, G, r.T) : 0;
  r.nb = ok ? tu_cof(r.incl - 1, G, r.T) - r.cf + 1 : 0;
  x = r.nb;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  r.off = x - r.nb;
  return r;
}
constexpr int TU_MAXSEG = 32;

template <int BN, int ST, bool TU, bool TS = false>
struct Lay {
  static constexpr int TB = BN * 128;                    // one [BN][128 B] tile
  // r11 TS: each V^T head block gets 8 more rows (n = 64 ones, 65..71 zeros); BN128: 2 head blocks of 9 KB
  static constexpr int VTH = (TS && BN == 128) ? 9216 : 8192;  // V^T head block stride (BN128)
  static constexpr int VTB = TS ? (BN == 128 ? 2 * 9216 : TB + 1024) : TB;
  static constexpr int SB = 2 * TB + VTB;                // K, V raw, V^T
  static constexpr int QOFF = ST * SB;                   // Q [64][128 B] (TU: 2 slots)
  static constexpr int BOFF = QOFF + (TU ? 16384 : 8192);  // barriers: landed[ST], full[ST], empty[ST], qfull, qempty[2]
  static constexpr int SOFF = BOFF + 24 * ST + 24;       // TU segment table: [TU_MAXSEG][5] ints + count
  static constexpr int BYTES = SOFF + (TU ? 4 * (5 * TU_MAXSEG + 4) : 0) + 1024;  // + alignment slack
};

// PROF slots (per CTA, 16 x int64): 0 cons wait-full, 1 cons QK (issue+wait), 2 cons softmax+pack, 3 cons PV
// (issue + wait), 4 loader wait-empty, 5 loader issue, 6 transposer wait-landed, 7 transposer work, 8 tiles,
// 9 cons total, 10 loader total, 11 transposer total, 12 CTA start (globaltimer ns), 13 cons end (globaltimer)
template <int BN, int ST, int NLD, int MODE, int VAR>
__global__ void __launch_bounds__(384, 1) wv9_kernel(const Params p) {
  constexpr bool D_LO = VAR & 1, D_LVT = VAR & 2, NOFC = VAR & 4, PROF = VAR & 8, FUSE = VAR & 16, TU = VAR & 32;
  constexpr bool DR = VAR & 64, LZ = VAR & 128, TS = VAR & 256, DS = VAR & 512, LZW = VAR & 1024;  // r11 consumer variants
  constexpr bool TR = VAR & 2048, LD = VAR & 4096;  // r11 transposer / loader variants
  constexpr bool TM = VAR & 8192;  // r11 tree max
  constexpr bool PW = VAR & 16384;  // r12 PW: PDL after the pre-kernel (loaders wait before reading its outputs)
  static_assert(!LZW || LZ, "LZW widens LZ");
  static_assert(!(DR && LZ), "DR is LZ with TAU = DELTA = 0");
  constexpr int NTR = NLD == 4 ? 0 : 2;  // transposer warps
  static_assert(NTR > 0 || D_LO, "NLD=4 is a LOADONLY diagnostic");
  static_assert(BN == 64 || BN == 128, "BN");
  static_assert(MODE == 0 || ST >= 2, "OVL holds two stages (PV of k-1 and QK of k): needs ST >= 2");
  static_assert(!FUSE || NLD == 1, "FUSE uses WG0 warps 1-3 for the q prologue");
  static_assert(!(FUSE && TU), "TU segments need per-segment q tiles: pre-kernel q only");
  using LY = Lay<BN, ST, TU, TS>;
  constexpr int TB = LY::TB, SB = LY::SB;
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const uint32_t sb = smem_u32(sm);
  const uint32_t qb = sb + LY::QOFF, bar = sb + LY::BOFF;
  auto landed = [&](int s) { return bar + 8 * s; };
  auto fullb = [&](int s) { return bar + 8 * (ST + s); };
  auto emptyb = [&](int s) { return bar + 8 * (2 * ST + s); };
  const uint32_t qfull = bar + 24 * ST;
  auto qemptyb = [&](int i) { return bar + 24 * ST + 8 + 8 * i; };
  int* segt = reinterpret_cast<int*>(sm + LY::SOFF);  // TU: [TU_MAXSEG][5] = b, t_lo, nt, seq, slot; [5 TU_MAXSEG] = count
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  if (tid == 0) {
    for (int s = 0; s < ST; s++) {
      mb_init(landed(s), 32 * NLD);
      mb_init(fullb(s), NTR > 0 ? 32 * NTR : 1);
      mb_init(emptyb(s), 256 + 32 * NTR);  // per-thread arrivals (as CUTLASS PipelineAsync): consumers + transposers
    }
    mb_init(qfull, 96);
    mb_init(qemptyb(0), 256);
    mb_init(qemptyb(1), 256);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (TS) {  // r11 TS: V^T rows 64..71 of every stage / head block (nothing else writes them): row 64 = E4M3
    // 1.0 (0x38) for every key, rows 65..71 = 0; uniform rows, so the 128B swizzle does not matter
    constexpr int NB = BN == 128 ? 2 : 1;
    for (int i = tid; i < ST * NB * 64; i += 384) {
      const int blk = i >> 6, r = (i >> 3) & 7, c = i & 7, s_ = blk / NB, h_ = blk - s_ * NB;
      const uint32_t a = sb + s_ * SB + 2 * TB + h_ * LY::VTH + 8192 + r * 128 + c * 16, v = r == 0 ? 0x38383838u : 0u;
      asm volatile("st.shared.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"r"(a), "r"(v) : "memory");
    }
    fence_async_smem();  // generic-proxy writes -> async proxy (wgmma B operand), before the __syncthreads below
  }
  if (TU && warp == 0) {  // segment table of this CTA
    const int G = p.nsplit, c = blockIdx.x;
    const TuLane r = tu_scan(p, G, BN, lane);
    const int start = (int)(((long long)c * r.T) / G), end = (int)(((long long)(c + 1) * r.T) / G);
    // an empty CTA (T < G) strictly inside a request's CTA range still owns a partial slot: it writes an empty one
    // (a segment with nt = 0 -> l = 0, lse = -inf)
    const bool has = lane < p.B && ((start < end && r.excl < end && r.incl > start) ||
                                    (start == end && r.excl < start && start < r.incl));
    const unsigned msk = __ballot_sync(0xffffffffu, has);
    if (has) {
      const int i = __popc(msk & ((1u << lane) - 1u)), a = max(start, r.excl);
      int* e = segt + 5 * i;
      e[0] = lane;
      e[1] = a - r.excl;
      e[2] = max(min(end, r.incl) - a, 0);
      e[3] = r.seq;
      e[4] = r.off + (c - r.cf);
    }
    if (lane == 0) segt[5 * TU_MAXSEG] = __popc(msk);
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wv_merge may launch (it waits for us)
  long long* pr = PROF ? p.prof + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 16 : nullptr;
  // segments (b, t_lo, nt, seq, slot): static split = one segment (request blockIdx.y, split blockIdx.x); TU = the
  // table above. Computed after setmaxnreg in each role (values live across it get spilled).
  struct Seg {
    int b, t_lo, nt, seq, slot;
  };
  auto seg_of = [&](int i) -> Seg {
    Seg g;
    if constexpr (TU) {
      const int* e = segt + 5 * i;
      g.b = e[0];
      g.t_lo = e[1];
      g.nt = e[2];
      g.seq = e[3];
      g.slot = e[4];
    } else {
      g.b = b;
      g.seq = __ldg(p.seq + b);
      const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
      const int ntile = (g.seq + L - lo_ + BN - 1) / BN;
      g.t_lo = (sp * ntile) / p.nsplit;
      g.nt = ((sp + 1) * ntile) / p.nsplit - g.t_lo;
      g.slot = b * p.nsplit + sp;
    }
    return g;
  };
#define WV9_GEOM                                                              \
  const int nseg = TU ? segt[5 * TU_MAXSEG] : 1;                              \
  const Seg sg0 = seg_of(0);                                                  \
  int ntall = nseg > 0 ? sg0.nt : 0;                                          \
  for (int i = 1; i < nseg; i++) ntall += seg_of(i).nt;

  if (wg == 0) {
#ifndef WV_EMU
    // producer / consumer register split from the 168 at launch: 128 (168 - P) >= 256 (C - 168)
    if constexpr (TU)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    else
      asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
#endif
    WV9_GEOM
    const int lw = NLD == 1 ? (warp == 0 ? 0 : -1) : (NLD == 2 ? (warp == 0 ? 0 : (warp == 3 ? 1 : -1)) : warp);
    if (FUSE && warp >= 1) {
      // q prologue (warps 1-3): item = (q row qr = j*16 + h, 8 dims 8 c8): bf16 -> RMSNorm (-> RoPE) -> E4M3 into the
      // swizzled Q tile (row r = j*8 + (h & 7), kv head h >> 3); zero rows for j >= L
      const int t96 = tid - 32;
#pragma unroll 1
      for (int u = 0; u < 11; u++) {
        const int it = t96 + 96 * u, qr = it >> 3, c8 = it & 7, j = qr >> 4, h = qr & 15;
        const bool ok = it < 1024 && j < L;
        float x[8];
        bf16x8(ok ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + h * 64 + 8 * c8)
                  : make_uint4(0u, 0u, 0u, 0u), x);
        rms8(x, p.eps);
        if (p.invf != nullptr) rope8(x, p.invf, c8, (float)(sg0.seq + j));
        if (it < 1024) {
          const uint2 w = ok ? make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]))
                             : make_uint2(0u, 0u);
          const int r = j * 8 + (h & 7), ch = 4 * (h >> 3) + (c8 >> 1);
          *reinterpret_cast<uint2*>(sm + LY::QOFF + r * 128 + ((ch ^ (r & 7)) << 4) + 8 * (c8 & 1)) = w;
        }
      }
      fence_async_smem();  // Q writes -> async proxy (wgmma)
      mb_arrive(qfull);
    }
    if (lw >= 0) {
      // ------------------------------------------------------------------------------------------ loader
      constexpr int RPW = BN / NLD;           // rows of a tile this warp issues
      constexpr int NE = (RPW + 31) / 32;     // page-table entries per lane
      constexpr int NR = RPW / 4;             // issue steps (4 whole rows per warp-instruction)
      const int lg = p.page_lg, pmask = (1 << lg) - 1;
      // warp-local key e -> tile row
      auto erow = [&](int e) { return 4 * ((e >> 2) * NLD + lw) + (e & 3); };
      // cursors (segment, local tile): ci/ct the tile being issued, ai/at the page-table lookahead (2 tiles on)
      auto advance = [&](int& si, int& tl) {
        if (++tl >= (TU ? (si < nseg ? seg_of(si).nt : 1) : sg0.nt)) {
          if (TU) {
            si++;
            tl = 0;
          }
        }
      };
      auto ptload = [&](int si, int tl, int (&v)[NE]) {
        const Seg g = TU ? seg_of(max(0, min(si, nseg - 1))) : sg0;
        const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
        const int* ptr = p.pt + (size_t)g.b * p.stride_pt;
        const bool tv = TU ? si < nseg : tl < g.nt;
#pragma unroll
        for (int j = 0; j < NE; j++) {
          const int e = 32 * j + lane;
          const int idx = lo_ + (g.t_lo + tl) * BN + erow(e);
          v[j] = (tv && e < RPW && idx < (FUSE ? g.seq : g.seq + L)) ? __ldg(ptr + (idx >> lg)) : -1;
        }
      };
      // q tile of request qbq into slot qs (tracked by the next landed arrive): 512 chunks (row r = j*8 + gh,
      // chunk c: kv head c >> 2, dims 16 (c & 3) ..)
      auto issue_q = [&](int qbq, int qs) {
#pragma unroll 1
        for (int u = 0; u < 16 / NLD; u++) {  // not unrolled: hoisted addresses would be spilled (TU issues in the loop)
          const int q = (u * NLD + lw) * 32 + lane, r = q >> 3, c = q & 7, j = r >> 3, gh = r & 7;
          const bool ok = j < L;
          cp16(qb + 8192 * qs + swz(r, c), p.q8 + (ok ? ((size_t)(qbq * L + j) * 16 + (c >> 2) * 8 + gh) * 64 + 16 * (c & 3) : 0), ok);
        }
      };
      if (!FUSE && !TU && !PW) issue_q(b, 0);
      int va[NE], vb[NE], vc[NE];
      int ci = 0, ct = 0, ai = 0, at = 0;
      ptload(ai, at, va);
      advance(ai, at);
      ptload(ai, at, vb);
      advance(ai, at);
      if constexpr (PW) {  // page-table lookahead (inputs) in flight; the pre-kernel's q8 / new cache rows from here on
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        if (!FUSE && !TU) issue_q(b, 0);
      }
      long long t0 = PROF ? clock64() : 0, tw = 0, ti = 0;
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        ptload(ai, at, vc);
        advance(ai, at);
        const int s = k % ST;
        long long ta = PROF ? clock64() : 0;
        if (k >= ST) mb_wait(emptyb(s), ((k / ST) - 1) & 1);
        long long tb = PROF ? clock64() : 0;
        const int sgi = ci, tl = ct;
        advance(ci, ct);
        const Seg g = TU ? seg_of(sgi) : sg0;
        if (TU && tl == 0) {  // a new segment: its q tile into slot sgi & 1 (free once segment sgi - 2 finished)
          if (sgi >= 2) mb_wait(qemptyb(sgi & 1), ((sgi >> 1) - 1) & 1);
          issue_q(g.b, sgi & 1);
        }
        const uint32_t kt = sb + s * SB;
        const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
        const int base = lo_ + (g.t_lo + tl) * BN;
        const int q4 = lane >> 3, c = lane & 7;
        // row r = 4 g4 + q4 with g4 = i NLD + lw: smem kt + 128 r + ((c ^ (r & 7)) << 4), r & 7 = 4 (g4 & 1) + q4
        const uint32_t d0 = kt + 512 * lw + 128 * q4;
        const uint32_t x0 = (uint32_t)((c ^ q4) << 4), x1 = (uint32_t)((c ^ (4 + q4)) << 4);
        const uint32_t xl = (lw & 1) ? x1 : x0;
        const int rb = base + 4 * lw + q4;
        if constexpr (LD) {  // r11 LD: 32-bit byte offsets (the host routes LD only when both caches are < 2^31 bytes)
          const uint8_t* kc16 = p.kc + 16 * c;
          const uint8_t* vc16 = p.vc + 16 * c;
#pragma unroll
          for (int jj = 0; jj < NE; jj++)
#pragma unroll
            for (int u = 0; u < 8; u++) {
              const int i = 8 * jj + u;
              if (i < NR) {
                const int pv = __shfl_sync(0xffffffffu, va[jj], 4 * u + q4);
                const bool ok = pv >= 0;
                const uint32_t off = ok ? (((uint32_t)pv << (lg + 7)) + ((uint32_t)((rb + 4 * NLD * i) & pmask) << 7)) : 0u;
                const uint32_t dst = d0 + 512 * NLD * i + (NLD == 1 ? ((i & 1) ? x1 : x0) : xl);
                cp16(dst, kc16 + off, ok);
                cp16(dst + TB, vc16 + off, ok);
              }
            }
        } else
#pragma unroll
        for (int jj = 0; jj < NE; jj++) {
#pragma unroll
          for (int u = 0; u < 8; u++) {
            const int i = 8 * jj + u;  // rows e = 4 i + q4: page entry in lane (4 u + q4) of register jj
            if (i < NR) {
              const int pv = __shfl_sync(0xffffffffu, va[jj], 4 * u + q4);
              const bool ok = pv >= 0;
              const size_t row = ok ? ((size_t)(unsigned)pv << lg) + ((rb + 4 * NLD * i) & pmask) : 0;
              const uint32_t dst = d0 + 512 * NLD * i + (NLD == 1 ? ((i & 1) ? x1 : x0) : xl);
              cp16(dst, p.kc + row * 128 + 16 * c, ok);
              cp16(dst + TB, p.vc + row * 128 + 16 * c, ok);
            }
          }
        }
        cp_arrive_noinc(landed(s));
#pragma unroll
        for (int j = 0; j < NE; j++) {
          va[j] = vb[j];
          vb[j] = vc[j];
        }
        if (PROF) {
          const long long tc = clock64();
          tw += tb - ta;
          ti += tc - tb;
        }
      }
      cp_wait_all();
      if (PROF && lw == 0 && lane == 0) {
        pr[4] = tw;
        pr[5] = ti;
        pr[10] = clock64() - t0;
      }
    } else if (NTR > 0 && (warp == 1 || warp == 2)) {
      // ------------------------------------------------------------------------------------------ transposer
      const int tw_ = warp - 1;  // 0 .. NTR-1 (warps 1, 2)
      const int tq = lane >> 3, dq = lane & 7, dh = dq >> 2, dl = dq & 3;
      uint32_t ld0[8], st0[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = 8 * (i >> 1) + 2 * tq + (i & 1);
#pragma unroll
        for (int w = 0; w < 2; w++) ld0[2 * i + w] = key * 128 + ((((dq >> 1)) ^ (key & 7)) << 4) + 8 * (dq & 1) + 4 * (w ^ dh);
      }
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int n = 8 * dq + (r ^ dq);
        st0[r] = n * 128 + ((n & 7) << 4) + 4 * tq;
      }
      const int x0 = dl, x1 = 1 ^ dl, x2 = 2 ^ dl, x3 = 3 ^ dl;
      const uint32_t f8_sa = (uint32_t)(x0 | ((4 + x0) << 4) | (x1 << 8) | ((4 + x1) << 12));
      const uint32_t f8_sb = (uint32_t)(x2 | ((4 + x2) << 4) | (x3 << 8) | ((4 + x3) << 12));
      // r11 TR: this warp's units are (kh, ks) with hh = tw_: fold hh's 16 keys (2048 B) and its chunk bit (tw_ << 4)
      uint32_t la[TR ? 8 : 1], sa[TR ? 8 : 1];
      if constexpr (TR) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
          la[j] = ld0[j] + 2048u * (uint32_t)tw_;
          sa[j] = st0[j] ^ ((uint32_t)tw_ << 4);
        }
      }
      constexpr int NU = BN / 8;   // units: 2 heads x BN/32 k-steps x 2 halves (16 keys x 64 dims each)
      long long t0 = PROF ? clock64() : 0, tw = 0, tx = 0;
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        const int s = k % ST;
        long long ta = PROF ? clock64() : 0;
        mb_wait(landed(s), (k / ST) & 1);
        long long tb = PROF ? clock64() : 0;
        if constexpr (FUSE) {
          const int seq = sg0.seq, b_ = sg0.b;
          const int base = (p.window ? max(seq - (p.window - 1), 0) : 0) + (sg0.t_lo + k) * BN;
          if (base + BN > seq) {  // uniform: this tile holds new tokens (zero-filled by the loader)
            // item (token j, which: k head 0, k head 1, v head 0, v head 1, 8 dims 8 c8); 256 items on 64 threads
            const int t64 = tid - 32;
#pragma unroll 1
            for (int u = 0; u < 4; u++) {
              const int it = t64 + 64 * u, c8 = it & 7, which = (it >> 3) & 3, j = it >> 5, i = seq + j;
              const bool ok = j < L && i >= base && i < base + BN;  // uniform over the 8 lanes of a row
              float x[8];
              bf16x8(j < L ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b_ * L + j) * p.stride_tok + (16 + which) * 64 + 8 * c8)
                           : make_uint4(0u, 0u, 0u, 0u), x);
              float xn[8];
#pragma unroll
              for (int e = 0; e < 8; e++) xn[e] = x[e];
              rms8(xn, p.eps);  // every lane (converged shuffles); the k items keep the normalized values
              if (p.invf != nullptr) rope8(xn, p.invf, c8, (float)i);
              const bool is_k = which < 2;
              const float scl = is_k ? __ldg(p.ksc) : __ldg(p.vsc);
              float y[8];
#pragma unroll
              for (int e = 0; e < 8; e++) y[e] = __fdiv_rn(is_k ? xn[e] : x[e], scl);
              if (ok) {
                const uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
                const int col = (which & 1) * 64 + 8 * c8, rr = i - base;
                *reinterpret_cast<uint2*>((is_k ? p.kc : p.vc) + p.loc[b_ * L + j] * 128 + col) = w;
                *reinterpret_cast<uint2*>(sm + s * SB + (is_k ? 0 : TB) + rr * 128 + (((col >> 4) ^ (rr & 7)) << 4) + (col & 15)) = w;
              }
            }
            asm volatile("bar.sync 1, 64;\n" ::: "memory");  // both transposer warps: the new V rows are in V raw
          }
        }
        if constexpr (!D_LO) {
          const uint32_t vr = sb + s * SB + TB, vtt = vr + TB;
          if constexpr (TR) {
            static_assert(NTR == 2, "TR: units (kh, ks) with hh = transposer warp");
            uint32_t lv[8], sv[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
              lv[j] = vr + la[j];   // vr: a multiple of 1024
              sv[j] = vtt + sa[j];  // vtt: a multiple of 1024
            }
#pragma unroll
            for (int kh = 0; kh < 2; kh++)
#pragma unroll
              for (int ks = 0; ks < BN / 32; ks++) {
                uint32_t sw[4][2];
#pragma unroll
                for (int i = 0; i < 4; i++)
#pragma unroll
                  for (int w = 0; w < 2; w++) sw[i][w] = lds32((lv[2 * i + w] ^ ((uint32_t)kh << 6)) + 4096u * ks);
                const uint32_t cc = (uint32_t)(((BN == 128 ? 0 : 4 * kh) + 2 * ks) << 4);  // cu ^ tw_ (even), << 4
                const uint32_t ho = BN == 128 ? (uint32_t)(kh * LY::VTH) : 0u;
#pragma unroll
                for (int rh = 0; rh < 2; rh++) {
                  const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
                  const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
                  sts32((sv[4 * rh + 0] ^ cc) + ho, prmt(a01, a23, 0x5410));
                  sts32((sv[4 * rh + 1] ^ cc) + ho, prmt(a01, a23, 0x7632));
                  sts32((sv[4 * rh + 2] ^ cc) + ho, prmt(b01, b23, 0x5410));
                  sts32((sv[4 * rh + 3] ^ cc) + ho, prmt(b01, b23, 0x7632));
                }
              }
          } else
#pragma unroll 1
          for (int uu = 0; uu < NU / NTR; uu++) {  // not unrolled: the per-unit XOR offsets would be hoisted and spilled
            const int u = uu * NTR + tw_;
            const int kh = u / (BN / 16), rem = u % (BN / 16), ks = rem >> 1, hh = rem & 1;
            const int kb0 = 32 * ks + 16 * hh;
            const uint32_t lb = vr + kb0 * 128;
            const uint32_t khx = (uint32_t)kh << 6;
            uint32_t sw[4][2];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
              for (int w = 0; w < 2; w++) sw[i][w] = lds32(lb + (ld0[2 * i + w] ^ khx));
            const int cu = BN == 128 ? 2 * ks + hh : 4 * kh + 2 * ks + hh;
            const uint32_t vth = vtt + (BN == 128 ? kh * LY::VTH : 0);
            const uint32_t cux = (uint32_t)cu << 4;
#pragma unroll
            for (int rh = 0; rh < 2; rh++) {
              const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
              const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
              sts32(vth + (st0[4 * rh + 0] ^ cux), prmt(a01, a23, 0x5410));
              sts32(vth + (st0[4 * rh + 1] ^ cux), prmt(a01, a23, 0x7632));
              sts32(vth + (st0[4 * rh + 2] ^ cux), prmt(b01, b23, 0x5410));
              sts32(vth + (st0[4 * rh + 3] ^ cux), prmt(b01, b23, 0x7632));
            }
          }
          fence_async_smem();  // V^T writes -> async proxy (wgmma)
        }
        mb_arrive(fullb(s));
        mb_arrive(emptyb(s));  // this thread's reads of V raw [s] are done
        if (PROF) {
          const long long tc = clock64();
          tw += tb - ta;
          tx += tc - tb;
        }
      }
      if (PROF && tw_ == 0 && lane == 0) {
        pr[6] = tw;
        pr[7] = tx;
        pr[11] = clock64() - t0;
      }
    }
    return;
  }
  // -------------------------------------------------------------------------------------------- consumers
#ifndef WV_EMU
  if constexpr (TU)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 216;\n" ::: "memory");
  else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
#endif
  WV9_GEOM
#undef WV9_GEOM
  const int kh = DS ? __shfl_sync(0xffffffffu, wg - 1, 0) : wg - 1, w4 = warp & 3, g = lane >> 2, t = lane & 3;
  long long pc0 = 0, pcs[4] = {0, 0, 0, 0}, pct = 0;
  unsigned long long gt0 = 0;
  if (PROF) {
    pct = clock64();
    pc0 = pct;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
  }
#define WV9_PT(i)                         \
  if constexpr (PROF) {                   \
    const long long _c = clock64();       \
    pcs[i] += _c - pct;                   \
    pct = _c;                             \
  }
  const float sc = p.sm_log2 * __ldg(p.ksc);
  const int j0 = 2 * w4, j1 = 2 * w4 + 1;
  // per-segment geometry (set at each segment start)
  int seq = 0, lo = 0, t_lo = 0, hi0 = 0, hi1 = 0, lo0 = 0, lo1 = 0, lomax = 0, kf0 = 0;
  uint32_t qbs = qb;
  constexpr int NS = BN / 2;   // S floats per thread
  constexpr int NKS = BN / 32; // PV k-steps
  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  constexpr int NO = TS ? 36 : 32;  // r11 TS: + O[:, 64..71] (column 64 = the row sum)
  // r11 DR / LZ: nb = POFF - (m finite ? m : 0) and the fast-path bound mt = m + TAU, kept across tiles
  // LZ: P <= 2^(8 + 0.75) = 430 (E4M3 max 448); LZW: offset 7, P <= 2^(7 + 1.75) = 430; a slow tile re-anchors 1.0 above
  // its exact max (so its top key is an exact power of two, 2^(POF - 1))
  constexpr float TAU = LZ ? (LZW ? 1.75f : 0.75f) : 0.f, DELTA = LZ ? 1.f : 0.f;  // integer DELTA: a slow tile's top key is exact (2^(POF - 1))
  constexpr float POF = LZW ? 7.f : POFF;  // P = 2^(x - m + POF)
  float nb0 = POF, nb1 = POF, mt0 = WNEG_INF, mt1 = WNEG_INF;
  float o[NO];
#pragma unroll
  for (int i = 0; i < NO; i++) o[i] = 0.f;
  uint32_t pa[NKS][4];
#pragma unroll
  for (int i = 0; i < NKS; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;
  float s[NS];

  if (FUSE) mb_wait(qfull, 0);  // the q tile (warps 1-3)
  // k: the segment's local tile; kf0 + k: the flat tile (ring stage / phase)
  auto stg = [&](int k) -> int { return DS ? (int)((unsigned)(kf0 + k) % (unsigned)ST) : (kf0 + k) % ST; };
  auto wait_full = [&](int k) {
    k += kf0;
    if constexpr (DS) {
      const unsigned uk = (unsigned)k;
      const int st_ = (int)(uk % (unsigned)ST);
      if (NTR > 0)
        mb_wait(fullb(st_), (uk / (unsigned)ST) & 1u);
      else
        mb_wait(landed(st_), (uk / (unsigned)ST) & 1u);
    } else {
    const int st_ = k % ST;
    if (NTR > 0)
      mb_wait(fullb(st_), (k / ST) & 1);
    else
      mb_wait(landed(st_), (k / ST) & 1);
    }
    if (!NOFC) fence_async_smem();
  };
  auto release = [&](int k) { mb_arrive(emptyb(stg(k))); };  // per thread, after its reads of stage k
  auto qk_issue = [&](int k) {
    const uint32_t kb = sb + stg(k) * SB;
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < NS; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    if constexpr (DS) {  // descriptors from 16-byte unit addresses: + 4 kh (64 B), + 2 (32 B)
      const uint32_t q16 = (qbs >> 4) + 4 * kh, k16 = (kb >> 4) + 4 * kh;
      if constexpr (BN == 128) {
        wg_qk128(s, desc_a16(q16), desc_a16(k16), 0);
        wg_qk128(s, desc_a16(q16 + 2), desc_a16(k16 + 2), 1);
      } else {
        wg_qk64(s, desc_a16(q16), desc_a16(k16), 0);
        wg_qk64(s, desc_a16(q16 + 2), desc_a16(k16 + 2), 1);
      }
    } else if constexpr (BN == 128) {
      wg_qk128(s, desc_sw128(qbs + 64 * kh), desc_sw128(kb + 64 * kh), 0);
      wg_qk128(s, desc_sw128(qbs + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    } else {
      wg_qk64(s, desc_sw128(qbs + 64 * kh), desc_sw128(kb + 64 * kh), 0);
      wg_qk64(s, desc_sw128(qbs + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    }
    wg_commit();
#else
#pragma unroll
    for (int h = 0; h < BN / 64; h++) {
      emu_qk(s + 32 * h, qbs, kb + h * 8192, 64 * kh, w4, lane, false);
      emu_qk(s + 32 * h, qbs, kb + h * 8192, 64 * kh + 32, w4, lane, true);
    }
#endif
  };
  auto pv_issue = [&](int k) {
    const uint32_t vth = sb + stg(k) * SB + 2 * TB + (BN == 128 ? kh * LY::VTH : 0);
    const int cb0 = BN == 128 ? 0 : 64 * kh;
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
    if constexpr (TS) {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++)
        wg_pv9(o, pa[ks], DS ? desc_a16(((vth + cb0) >> 4) + 2 * ks) : desc_sw128(vth + cb0 + 32 * ks));
    } else if constexpr (DS) {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_a16(((vth + cb0) >> 4) + 2 * ks));
    } else {
#pragma unroll
      for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_sw128(vth + cb0 + 32 * ks));
    }
    wg_commit();
#else
#pragma unroll
    for (int ks = 0; ks < NKS; ks++) emu_pvn<NO>(o, pa[ks], vth, cb0 + 32 * ks, lane);
#endif
  };
  // mask + online softmax of tile k (S in s), returns the row rescale factors; P (fp32) left in s
  auto softmax = [&](int k, float& al0, float& al1) -> bool {
    const int i0 = lo + (t_lo + k) * BN;
    if (i0 + BN - 1 > seq || i0 < lomax) {
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int i = i0 + 8 * nt + 2 * t + e;
          if (i > hi0 || i < lo0) s[4 * nt + e] = WNEG_INF;
          if (i > hi1 || i < lo1) s[4 * nt + 2 + e] = WNEG_INF;
        }
    }
    bool up = true;
    if constexpr (DR || LZ) {
      // r11: per-thread tile max by a tree (no -inf seed), scaled; a shuffle-free fast path while every row's max
      // stays <= mt = m + TAU (warp vote); else the exact quad max (+ DELTA headroom) and the usual alpha
      float a0[BN / 8], a1[BN / 8];
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++) {
        a0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]);
        a1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]);
      }
      tree_max<BN / 8>(a0);  // depth log2(BN / 8), constant indices
      tree_max<BN / 8>(a1);
      float x0 = a0[0] * sc, x1 = a1[0] * sc;
      up = __any_sync(0xffffffffu, x0 > mt0 || x1 > mt1);
      if (up) {
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
        x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
        x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
        const float mn0 = fmaxf(m0, x0 + DELTA), mn1 = fmaxf(m1, x1 + DELTA);
        const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
        al0 = ex2(m0 - mu0);
        al1 = ex2(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        nb0 = POF - mu0;
        nb1 = POF - mu1;
        mt0 = m0 + TAU;
        mt1 = m1 + TAU;
      } else {
        al0 = 1.f;
        al1 = 1.f;
      }
    } else {
    float mx0 = WNEG_INF, mx1 = WNEG_INF;
    if constexpr (TM) {
      float a0[BN / 8], a1[BN / 8];
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++) {
        a0[nt] = fmaxf(s[4 * nt], s[4 * nt + 1]);
        a1[nt] = fmaxf(s[4 * nt + 2], s[4 * nt + 3]);
      }
      tree_max<BN / 8>(a0);
      tree_max<BN / 8>(a1);
      mx0 = a0[0];
      mx1 = a1[0];
    } else {
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
    const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
    al0 = ex2(m0 - mu0);
    al1 = ex2(m1 - mu1);
    m0 = mn0;
    m1 = mn1;
    nb0 = POFF - mu0;
    nb1 = POFF - mu1;
    }
    float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      s[4 * nt] = ex2(fmaf(s[4 * nt], sc, nb0));
      s[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], sc, nb0));
      s[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], sc, nb1));
      s[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], sc, nb1));
      if constexpr (!TS) {
        ls0 += s[4 * nt] + s[4 * nt + 1];
        ls1 += s[4 * nt + 2] + s[4 * nt + 3];
      }
    }
    if constexpr (!TS) {
      l0 = l0 * al0 + ls0;
      l1 = l1 * al1 + ls1;
    }
    return up;
  };
  auto pack = [&]() {  // P (fp32 in s) -> E4M3 A fragments: k-step nt >> 2, reg 2 ((nt >> 1) & 1) + row half
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      const uint32_t r0 = e4m3x2(s[4 * nt], s[4 * nt + 1]);
      const uint32_t r1 = e4m3x2(s[4 * nt + 2], s[4 * nt + 3]);
      uint32_t& x0 = pa[nt >> 2][2 * ((nt >> 1) & 1)];
      uint32_t& x1 = pa[nt >> 2][2 * ((nt >> 1) & 1) + 1];
      if (nt & 1) {
        x0 |= r0 << 16;
        x1 |= r1 << 16;
      } else {
        x0 = r0;
        x1 = r1;
      }
    }
  };
  auto rescale = [&](float al0, float al1) {
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      o[4 * nt] *= al0;
      o[4 * nt + 1] *= al0;
      o[4 * nt + 2] *= al1;
      o[4 * nt + 3] *= al1;
    }
    if constexpr (TS) {
      o[32] *= al0;
      o[34] *= al1;
    }
  };

#pragma unroll 1
  for (int sgi = 0; sgi < nseg; sgi++) {
  const Seg gs = seg_of(sgi);
  const int nt_s = gs.nt;
  seq = gs.seq;
  lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  t_lo = gs.t_lo;
  hi0 = seq + j0;
  hi1 = seq + j1;
  lo0 = p.window ? max(seq + j0 - (p.window - 1), 0) : 0;
  lo1 = p.window ? max(seq + j1 - (p.window - 1), 0) : 0;
  lomax = p.window ? max(seq + L - 1 - (p.window - 1), 0) : 0;
  qbs = qb + (TU ? 8192 * (sgi & 1) : 0);
  m0 = WNEG_INF;
  m1 = WNEG_INF;
  l0 = 0.f;
  l1 = 0.f;
  nb0 = POF;
  nb1 = POF;
  mt0 = WNEG_INF;
  mt1 = WNEG_INF;
#pragma unroll
  for (int i = 0; i < NO; i++) o[i] = 0.f;
  if constexpr (D_LO || D_LVT) {
#pragma unroll 1
    for (int k = 0; k < nt_s; k++) {
      wait_full(k);
      release(k);
    }
  } else if constexpr (MODE == 0) {
#pragma unroll 1
    for (int k = 0; k < nt_s; k++) {
      wait_full(k);
      WV9_PT(0)
      qk_issue(k);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(s);
#endif
      WV9_PT(1)
      float al0, al1;
      const bool up = softmax(k, al0, al1);
      if (!(DR || LZ) || up) rescale(al0, al1);
      pack();
      WV9_PT(2)
      pv_issue(k);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(o);
      fence_pa(pa);
#endif
      release(k);
      WV9_PT(3)
    }
  } else {
    // OVL: FA3 IntraWGOverlap. prologue: tile 0's QK + softmax; loop: QK(k), PV(k-1) in flight, wait<1>,
    // softmax(k), wait<0>, release k-1, rescale O by k's factors, pack P(k); epilogue: PV(n-1)
    if (nt_s > 0) {
      wait_full(0);
      WV9_PT(0)
      qk_issue(0);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(s);
#endif
      WV9_PT(1)
      float al0, al1;
      bool up = softmax(0, al0, al1);
      pack();
      WV9_PT(2)
#pragma unroll 1
      for (int k = 1; k < nt_s; k++) {
        wait_full(k);
        WV9_PT(0)
        qk_issue(k);
        pv_issue(k - 1);
#ifndef WV_EMU
        wg_wait<1>();
        fence_regs(s);
#endif
        WV9_PT(1)
        up = softmax(k, al0, al1);
        WV9_PT(2)
#ifndef WV_EMU
        wg_wait<0>();
        fence_regs(o);
        fence_pa(pa);
#endif
        release(k - 1);
        WV9_PT(3)
        if (!(DR || LZ) || up) rescale(al0, al1);
        pack();
        WV9_PT(2)
      }
      pv_issue(nt_s - 1);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(o);
      fence_pa(pa);
#endif
      release(nt_s - 1);
      WV9_PT(3)
    }
  }
  // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
  if constexpr (TS) {
    l0 = __shfl_sync(0xffffffffu, o[32], lane & ~3);
    l1 = __shfl_sync(0xffffffffu, o[34], lane & ~3);
  } else {
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  }
  const size_t slot0 = (size_t)gs.slot * 128;
  const float i0v = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1v = l1 > 0.f ? __frcp_rn(l1) : 0.f;
  if (j0 < L) {
    const size_t r = slot0 + j0 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt] * i0v, o[4 * nt + 1] * i0v);
    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POF : WNEG_INF;
  }
  if (j1 < L) {
    const size_t r = slot0 + j1 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POF : WNEG_INF;
  }
  if (TU) mb_arrive(qemptyb(sgi & 1));  // the q slot of this segment is free (its last QK completed)
  kf0 += nt_s;
  }  // segments
  if (PROF && kh == 0 && w4 == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 4; i++) pr[i] = pcs[i];
    pr[8] = ntall;
    pr[9] = clock64() - pc0;
    unsigned long long gt1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
    pr[12] = (long long)gt0;
    pr[13] = (long long)gt1;
  }
#undef WV9_PT
}

WDEV float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
WDEV float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// split merge + RMSNorm(o * v_scale) x sigmoid(gate) -> bf16; grid B * L * 16 (one CTA per row), 256 threads
// (identical to wv8's wv_merge, judge-proven: ws/wsl loads only after griddepcontrol.wait, ld.global.cg asm volatile)
constexpr int MG_MAXP = 6;
__global__ void __launch_bounds__(256) wv_merge(const Params p) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h;
  int ncl = p.nsplit;
  size_t base = (size_t)b * ncl * 128 + row;
  if (p.tu_bn) {  // TU: request b's partials are slots off_b .. off_b + n_b - 1 (inputs only: before the wait)
    const TuLane r = tu_scan(p, p.nsplit, p.tu_bn, tid & 31);
    ncl = __shfl_sync(0xffffffffu, r.nb, b);
    base = (size_t)__shfl_sync(0xffffffffu, r.off, b) * 128 + row;
  }
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = WNEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * 128;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = WNEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == WNEG_INF ? 0.f : m;
  float ov[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      ov[0] += w * xa[u].x;
      ov[1] += w * xa[u].y;
      ov[2] += w * xa[u].z;
      ov[3] += w * xa[u].w;
      ov[4] += w * xb[u].x;
      ov[5] += w * xb[u].y;
      ov[6] += w * xb[u].z;
      ov[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = ov[e];
  __syncthreads();
  if (tid < 8) {
    float M = WNEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == WNEG_INF ? 0.f : M;
    float dd = 0.f, oo[8];
#pragma unroll
    for (int e = 0; e < 8; e++) oo[e] = 0.f;
#pragma unroll 4
    for (int q = 0; q < 32; q++) {
      const float* r = red[q][c8];
      const float w = ex2(r[0] - mv);
      dd += w * r[1];
#pragma unroll
      for (int e = 0; e < 8; e++) oo[e] += w * r[2 + e];
    }
    const float inv = dd > 0.f ? vsc * __frcp_rn(dd) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      oo[e] *= inv;
      ss += oo[e] * oo[e];
    }
    ss += __shfl_xor_sync(0xffu, ss, 1);
    ss += __shfl_xor_sync(0xffu, ss, 2);
    ss += __shfl_xor_sync(0xffu, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gh2 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    float gt[8];
    {
      float2 f;
      f = __bfloat1622float2(gh[0]); gt[0] = f.x; gt[1] = f.y;
      f = __bfloat1622float2(gh[1]); gt[2] = f.x; gt[3] = f.y;
      f = __bfloat1622float2(gh2[0]); gt[4] = f.x; gt[5] = f.y;
      f = __bfloat1622float2(gh2[1]); gt[6] = f.x; gt[7] = f.y;
    }
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * 1024 + h * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
}

}  // namespace wv9x

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

template <int BN, int ST, int NLD, int MODE, int VAR>
static void wv9x_go(const wv9x::Params& p, dim3 grid, cudaStream_t stream) {
  constexpr int SM = wv9x::Lay<BN, ST, ((VAR & 32) != 0), ((VAR & 256) != 0)>::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(wv9x::wv9_kernel<BN, ST, NLD, MODE, VAR>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  if constexpr ((VAR & 16384) != 0) {  // r12 PW: programmatic dependent launch (overlaps the pre-kernel)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(384, 1, 1);
    cfg.dynamicSmemBytes = (size_t)SM;
    cfg.stream = stream;
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at_[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at_;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9x::wv9_kernel<BN, ST, NLD, MODE, VAR>, p));
  } else {
    wv9x::wv9_kernel<BN, ST, NLD, MODE, VAR><<<grid, 384, SM, stream>>>(p);
  }
}

// config id = BN | ST << 8 | NLD << 12 | MODE << 16 | VAR << 20
#define WV9_CFGS(X) \
  X(64, 6, 2, 1, 31232) \
  X(128, 4, 2, 1, 31520) \
  X(128, 4, 2, 0, 21248)

#ifdef WV_EMU
#undef WV9_CFGS
#define WV9_CFGS(X) \
  X(64, 3, 2, 1, 31232) \
  X(64, 3, 2, 1, 31520) \
  X(128, 1, 2, 0, 21248)
#endif

void wv9x_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
                at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B,
                int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2,
                double eps, int64_t cfgid, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof,
                int64_t nomerge) {
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv9x::MG_MAXP, "WV9: nsplit out of range");
  TORCH_CHECK(L >= 1 && L <= 8, "WV9: q_len 1..8");
  wv9x::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.invf = rope ? reinterpret_cast<const float*>(invf.data_ptr()) : nullptr;
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = reinterpret_cast<float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.L = (int)L;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "WV9: page size must be a power of two");
  p.page_lg = lg;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.window = (int)window;
  p.B = (int)B;
  p.tu_bn = ((cfgid >> 20) & 32) ? (int)(cfgid & 255) : 0;
  if (p.tu_bn) TORCH_CHECK(B <= 32, "WV9 TU: batch <= 32");
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = ((cfgid >> 20) & 8) ? reinterpret_cast<long long*>(prof.data_ptr()) : nullptr;
  if ((cfgid >> 20) & 8) TORCH_CHECK(prof.numel() >= B * nsplit * 16, "WV9: prof too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)nsplit, (unsigned)(p.tu_bn ? 1 : B));  // TU: nsplit = CTAs in total
  switch (cfgid) {
#define WV9_CASE(bn, st, nld, mode, var)                     \
  case (int64_t)(bn) | ((int64_t)(st) << 8) | ((int64_t)(nld) << 12) | ((int64_t)(mode) << 16) | ((int64_t)(var) << 20): \
    wv9x_go<bn, st, nld, mode, var>(p, grid, stream);         \
    break;
    WV9_CFGS(WV9_CASE)
#undef WV9_CASE
    default:
      TORCH_CHECK(false, "WV9: config not compiled: ", cfgid);
  }
  C10_CUDA_CHECK(cudaGetLastError());
  if (nomerge) return;  // diagnostics: the main kernel alone
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9x::wv_merge, p));
}

std::vector<int64_t> wv9x_cfgs() {
  std::vector<int64_t> v;
#define WV9_LIST(bn, st, nld, mode, var) v.push_back((int64_t)(bn) | ((int64_t)(st) << 8) | ((int64_t)(nld) << 12) | ((int64_t)(mode) << 16) | ((int64_t)(var) << 20));
  WV9_CFGS(WV9_LIST)
#undef WV9_LIST
  return v;
}
"""


def _l12b_sources():
    a = _SL12_CU
    a = (a.replace("namespace sl {", "namespace sl12 {").replace("}  // namespace sl\n", "}  // namespace sl12\n")
         .replace("sl::", "sl12::").replace("void sl_launch(", "void sl12_launch(")
         .replace("int64_t sl_clusters(", "int64_t sl12_clusters(").replace("void sl_prof_set(", "void sl12_prof_set(")
         .replace("g_sl_prof", "g_sl12_prof").replace("sl_attr", "sl12_attr").replace("sl_cfg", "sl12_cfg")
         .replace("sl_go", "sl12_go").replace("sl_occ", "sl12_occ"))
    b = "#define SL_PROF 1\n" + _SL12_CU
    # r12 lab 3: fine stamps 12-15 inside the final merge / epilogue (PROF copy only)
    for o_, n_ in (("    const float mu = M == NEG_INF ? 0.f : M;\n    float den = 0.f;\n",
                    "    const float mu = M == NEG_INF ? 0.f : M;\n    STAMP(12);\n    float den = 0.f;\n"),
                   ("    const float inv = den > 0.f ? (ncl == 1 ? vsc : 1.f) * __frcp_rn(den) : 0.f;\n",
                    "    STAMP(13);\n    const float inv = den > 0.f ? (ncl == 1 ? vsc : 1.f) * __frcp_rn(den) : 0.f;\n"),
                   ("  ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n  if (mlive) {\n",
                    "  ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n  STAMP(14);\n  if (mlive) {\n")):
        assert b.count(o_) == 1, o_
        b = b.replace(o_, n_)
    b = (b.replace("namespace sl {", "namespace sl12p {").replace("}  // namespace sl\n", "}  // namespace sl12p\n")
         .replace("sl::", "sl12p::").replace("void sl_launch(", "void sl12p_launch(")
         .replace("int64_t sl_clusters(", "int64_t sl12p_clusters(").replace("void sl_prof_set(", "void sl12p_prof_set(")
         .replace("g_sl_prof", "g_sl12p_prof").replace("sl_attr", "sl12p_attr").replace("sl_cfg", "sl12p_cfg")
         .replace("sl_go", "sl12p_go").replace("sl_occ", "sl12p_occ"))
    # the second copy redefines the macros of the first (same values): undefine them in between
    b = "#undef DEVI\n#undef NEG_INF\n#undef STAMP\n" + b
    decl = _WV9_DECL.replace("wv9_launch", "wv9x_launch").replace("wv9_cfgs", "wv9x_cfgs") + "\n"
    for pre in ("sl12", "sl12p"):
        decl += (_SL_DECL.replace("void sl_launch(", f"void {pre}_launch(").replace("int64_t sl_clusters(", f"int64_t {pre}_clusters(")
                 + f"\nvoid {pre}_prof_set(at::Tensor buf);\n")
    return _WV9PW_CU + "\n" + a + "\n" + b, decl


_L12B = {"mod": None, "err": None}


def _l12b_module():
    if _L12B["mod"] is None and _L12B["err"] is None:
        try:
            from torch.utils.cpp_extension import load_inline

            cu, decl = _l12b_sources()
            arch, flags = _m_flags()
            tag = hashlib.sha1((cu + arch).encode()).hexdigest()[:12]
            t0 = time.time()
            _L12B["mod"] = load_inline(name=f"ad_l12b_{tag}", cpp_sources=decl, cuda_sources=cu,
                                       functions=["sl12_launch", "sl12_clusters", "sl12_prof_set", "sl12p_launch",
                                                  "sl12p_clusters", "sl12p_prof_set", "wv9x_launch", "wv9x_cfgs"],
                                       extra_cuda_cflags=flags, verbose=False)
            _L12B["cfgs"] = set(int(x) for x in _L12B["mod"].wv9x_cfgs())
            print(f"LAB12B module built in {time.time() - t0:.1f}s (SL SW/PIPE + PROF, WV9 PW x{len(_L12B['cfgs'])})", flush=True)
        except Exception as e:  # noqa: BLE001
            _L12B["err"] = f"{type(e).__name__}: {str(e)[-600:]}"
            print(f"LAB12B module build failed: {_L12B['err']}", flush=True)
    return _L12B["mod"]


def _sl12_geom(dev, length, window, max_tok, ns, pad, nw=8, ncl=1, push=0, pipe=0, sw=0, pre="sl12"):
    """_sl_geom of the base with the PIPE barrier region (8 * (maxt + 1) bytes after q / the push staging)."""
    nw = nw if (nw == 16 and length > 1) or (nw == 3 and length == 1) else 8
    ncl = max(1, int(ncl))
    push = int(bool(push))
    pipe = int(bool(pipe)) and length == 1 and nw == 8
    sw = int(bool(sw)) and length == 1 and nw == 8
    mod = _L12B["mod"]
    if mod is None or ncl > 192:
        return None
    clusters = getattr(mod, f"{pre}_clusters")
    ver = length > 1
    r = 128 if ver else 16
    ntile = -(-(min(window - 1, max_tok) + length) // 32) if window else -(-max_tok // 32)
    optin = _dev_state(dev).setdefault("optin", torch.cuda.get_device_properties(dev).shared_memory_per_block_optin)
    stg = (r + 16) * 65 * 4
    if push:
        stg = 0
    part = r * 68 * 4 + r * 4 + (max(8 * 36 * 32 * 4, stg) if nw == 16 else (0 if ver else 8 * 8 * 66 * 4) + stg)
    order = [ns] + [n for n in (1, 2, 4, 8, 16) if n > ns] + [n for n in (8, 4, 2, 1) if n < ns]
    for n in order:
        if ver and n < 4 or n > 16 or n < 1:
            continue
        maxt = -(-ntile // (n * ncl))
        qs_off = -(-max(maxt * 8192, part) // 1024) * 1024
        smem = qs_off + r * 128 + ((r + 16) * 65 * 4 + 16 if push else 0) + (8 * (maxt + 1) if pipe else 0)
        smem = max(smem, pad)
        if smem <= optin and clusters(length, n, smem, nw) > 0:
            return (n, smem, qs_off, nw, ncl, push, pipe, sw)
    return None


def _run_sl12(data, sc, pre="sl12", prof=None):
    """_run_sl on the lab module; sc = (ns, pad, nw, ncl, push, pipe, sw)."""
    cfg = data["config"]
    batch, length, page, window = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"]
    qkv = data["qkv"]
    dev = qkv.device
    pt = data["page_table"]
    g = _sl12_geom(dev, length, window, pt.shape[1] * page, sc[0], sc[1], sc[2] if len(sc) > 2 else 8,
                   sc[3] if len(sc) > 3 else 1, sc[4] if len(sc) > 4 else 0, sc[5] if len(sc) > 5 else 0,
                   sc[6] if len(sc) > 6 else 0, pre)
    ns, smem, qs_off, nw, ncl, push, pipe, sw = g
    invf = _inv_freq(_dev_state(dev), cfg["rope_theta"], dev)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    if ncl > 1:
        rows = 16 if length == 1 else 128
        ws = torch.empty((batch * ncl * rows * 64,), dtype=torch.float32, device=dev)
        wsl = torch.empty((batch * ncl * rows,), dtype=torch.float32, device=dev)
    else:
        ws = wsl = out
    m = _L12B["mod"]
    if prof is not None:
        getattr(m, f"{pre}_prof_set")(prof)
    getattr(m, f"{pre}_launch")(qkv, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"],
                                data["k_scale"], data["v_scale"], invf, out, batch, length, qkv.stride(1), pt.stride(0),
                                page, window if window else 1 << 30, ns, smem, qs_off,
                                cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, nw, ws, wsl, ncl,
                                push | (pipe << 1) | (sw << 2))
    if prof is not None:
        getattr(m, f"{pre}_prof_set")(torch.empty(0, dtype=torch.int64, device=dev))
    return out


def _run_pw(data, wc, tok):
    """_run_wv9 with the blocked + triggering pre-kernel and a WV9 config of the lab module (PW: PDL-launched)."""
    ns, c = wc[0], wc[1]
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    mt = (len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and batch <= 32) or (not (c[4] & 32) and ns <= 16)))
    qkv = data["qkv"]
    dev = qkv.device
    q8 = _pre_rb(data, tok)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _L12B["mod"].wv9x_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                             data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                             qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                             cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])),
                             ws, int(mt))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out


def _run_rb(data, wc, tok):
    """the board's WV9 route with the blocked pre-kernel only (no PDL): isolates the pre-kernel change."""
    ns, c = wc[0], _r11_up(wc[1], data)
    cfg = data["config"]
    batch, length, page = cfg["batch"], cfg["q_len"], cfg["page_size"]
    mt = (len(wc) > 2 and wc[2] == "t" and _mt_ok()
          and ((c[4] & 32 and batch <= 32) or (not (c[4] & 32) and ns <= 16)))
    qkv = data["qkv"]
    dev = qkv.device
    q8 = _pre_rb(data, tok)
    out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
    nslot = ns + batch if c[4] & 32 else batch * ns
    ws = torch.empty((nslot * 128 * 64,), dtype=torch.float32, device=dev)
    wsl = torch.empty((nslot * 128,), dtype=torch.float32, device=dev)
    pt = data["page_table"]
    _WV9["mod"].wv9_launch(q8, data["k_cache"], data["v_cache"], pt, data["seq_lens"], data["cache_loc"], qkv,
                           data["k_scale"], data["v_scale"], out, ws, wsl, batch, length, pt.stride(0), page, ns,
                           qkv.stride(1), cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, RMS_EPS, _cid9(c),
                           cfg["window"], _inv_freq(_dev_state(dev), cfg["rope_theta"], dev), int(bool(cfg["rope_theta"])),
                           ws, int(mt))
    if mt:
        _M2["mod"].wv9m_launch(ws, wsl, qkv, data["v_scale"], out, batch, length, ns, qkv.stride(1), RMS_EPS,
                               data["seq_lens"], cfg["window"], (_cid9(c) & 255) if c[4] & 32 else 0)
    return out


def _l12_lengths(gen, batch, ctx, spread, dev):
    if spread == "fixed":
        return torch.full((batch,), ctx, dtype=torch.int64, device=dev)
    u = torch.rand((batch,), generator=gen, device=dev)
    return (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))


def _l12_meta(gen, batch, ctx, length, spread, page, dev, max_pages):
    seq = _l12_lengths(gen, batch, ctx, spread, dev)
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    ppr = (seq + length + page - 1) // page
    off = (torch.cumsum(ppr, 0) - ppr)[:, None]
    idx = torch.arange(max_pages, device=dev)[None, :]
    pt = torch.where(idx < ppr[:, None], perm[(off + idx).clamp(max=total - 1)], torch.full_like(perm[:1], -1))
    pos = seq[:, None] + torch.arange(length, device=dev)
    loc = (torch.gather(pt.long(), 1, pos // page) * page + pos % page).reshape(-1)
    qkv = torch.randn((batch, length, 2304), generator=gen, device=dev)  # q 1024 | k 128 | v 128 | gate 1024
    qkv[..., :1152] *= 2
    return seq, pt.to(torch.int32), pos.reshape(-1), loc, (seq + length).to(torch.int32), qkv.to(torch.bfloat16)


def _l12_data(batch, ctx, length, spread, page, kvs, dev, seed, sliding):
    gen = torch.Generator(device=dev).manual_seed(seed)
    longest = ctx if spread == "fixed" else math.ceil(ctx * 1.075)
    max_pages = (longest + length + page - 1) // page
    total = batch * max_pages
    seq, pt, pos, loc, csl, qkv = _l12_meta(gen, batch, ctx, length, spread, page, dev, max_pages)
    u = torch.randn((2, 64), generator=gen, device=dev)
    u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True))
    lo_, hi_ = (0.3, 0.75) if sliding else (0.5, 0.62)
    c2 = lo_ + (hi_ - lo_) * torch.rand((2, 1), generator=gen, device=dev)
    caches = []
    for keys in (True, False):
        c = torch.empty((total, page, 2, 64), dtype=FP8, device=dev)
        flat = c.view(-1, 2, 64)
        for at in range(0, flat.shape[0], 1 << 20):
            n = min(1 << 20, flat.shape[0] - at)
            x = torch.randn((n, 2, 64), generator=gen, device=dev)
            if keys:
                x = c2.sqrt() * u + (1 - c2).sqrt() * x
            flat[at:at + n] = (x / kvs).to(FP8)
        caches.append(c)
    sc = torch.full((), kvs, dtype=torch.float32, device=dev)
    data = {"qkv": qkv, "positions": pos, "cache_loc": loc, "cache_seqlens": csl,
            "cu_seqlens_q": torch.arange(0, batch * length + 1, length, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": caches[0], "v_cache": caches[1], "k_scale": sc,
            "v_scale": sc.clone(), "page_table": pt, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": length, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
                       "page_size": page, "window": 2048 if sliding else 0,
                       "rope_theta": 500000.0 if sliding else 0.0, "qk_scale_factor": 5.4730064863875,
                       "sm_scale": 0.125, "kv_scale": kvs}}
    return data, gen, max_pages


def _l12_refresh(data, gen, ctx, spread, max_pages):
    cfg = data["config"]
    seq, pt, pos, loc, csl, qkv = _l12_meta(gen, cfg["batch"], ctx, cfg["q_len"], spread, cfg["page_size"],
                                            data["qkv"].device, max_pages)
    data["seq_lens"].copy_(seq.to(torch.int32))
    data["page_table"].copy_(pt)
    data["positions"].copy_(pos)
    data["cache_loc"].copy_(loc)
    data["cache_seqlens"].copy_(csl)
    data["qkv"].copy_(qkv)


def _l12_ref(data, bs, qf8=False):
    cfg = data["config"]
    length, hq, hkv, page = cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    ksc, vsc = float(data["k_scale"]), float(data["v_scale"])
    kf = data["k_cache"].view(-1, hkv, 64)
    vf = data["v_cache"].view(-1, hkv, 64)
    refs, kerrs = {}, []
    for b in bs:
        x = data["qkv"][b]
        q = _rms_t(x[:, :hq * 64].reshape(length, hq, 64))
        k = _rms_t(x[:, hq * 64:(hq + hkv) * 64].reshape(length, hkv, 64))
        seq = int(data["seq_lens"][b])
        pos = seq + torch.arange(length, device=x.device)
        if cfg["rope_theta"]:
            q, k = _rope_t(q, pos, cfg["rope_theta"]), _rope_t(k, pos, cfg["rope_theta"])
        q = (q.to(FP8).float() if qf8 else q.float()) * cfg["qk_scale_factor"]  # SL keeps q in f16, WV9 E4M3
        loc = data["cache_loc"][b * length:(b + 1) * length]
        k_st = kf[loc].float() * ksc
        kerrs.append(float((k_st - (k / ksc).to(FP8).float() * ksc).norm() / k.norm()))
        t = torch.arange(seq + length, device=x.device)
        rows = data["page_table"][b].long()[t // page] * page + t % page
        keys = kf[rows].float() * ksc
        vals = vf[rows].float() * vsc
        o = torch.empty((length, hq, 64), device=x.device)
        for j in range(length):
            p = seq + j
            lo = max(0, p - cfg["window"] + 1) if cfg["window"] else 0
            att = torch.einsum("kgd,tkd->kgt", q[j].view(hkv, hq // hkv, 64), keys[lo:p + 1]) * cfg["sm_scale"]
            o[j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, 64)
        refs[b] = _rms_t(o) * torch.sigmoid(x[:, (hq + 2 * hkv) * 64:].float()).view(length, hq, 64)
    return refs, max(kerrs)


def _l12_err(out, refs):
    L = next(iter(refs.values())).shape[0]
    return max(float((out[b].float().view(L, 16, 64) - r).norm() / r.norm()) for b, r in refs.items())


def _l12_capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o = fn()
    torch.cuda.synchronize()
    return g, o


def _l12_slp_read(pb, ncta):
    """min / max over CTAs of each stamp, us relative to the earliest start; None if any CTA did not stamp."""
    v = pb.view(-1, 16)[:ncta, :12].cpu()
    if bool((v[:, 0] == 0).any()) or bool((v[:, 11] == 0).any()):
        return None
    t0 = int(v[:, 0].min())
    d = (v - t0).double() / 1e3
    return [(float(d[:, i].min()), float(d[:, i].max())) for i in range(12)]


def _l12_med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else float("nan")

# r12 PW: _pre_kernel_r with TOK tokens per program ([TOK, HP2, 64] tiles, the same per-element math) and a PDL trigger at
# its start (the PDL-launched WV9 starts its prologue / page-table loads on the SMs this small grid leaves free)
@triton.jit
def _pre_kernel_rb(qkv_ptr, q8_ptr, kc_ptr, vc_ptr, loc_ptr, pos_ptr, ksc_ptr, vsc_ptr, invf_ptr, stride_tok, eps, T,
                   HQ: tl.constexpr, HKV: tl.constexpr, ROPE: tl.constexpr, HP2: tl.constexpr, TOK: tl.constexpr):
    tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0) * TOK + tl.arange(0, TOK)[:, None, None]
    tv = t < T
    loc = tl.load(loc_ptr + t, mask=tv, other=0)
    ksc = tl.load(ksc_ptr)
    vsc = tl.load(vsc_ptr)
    h = tl.arange(0, HP2)[None, :, None]
    d = tl.arange(0, 64)[None, None, :]
    valid = (h < HQ + 2 * HKV) & (d < 64) & tv
    is_q = h < HQ
    is_k = (h >= HQ) & (h < HQ + HKV)
    is_v = (h >= HQ + HKV) & valid
    base = t * stride_tok + h * 64
    if ROPE:
        pos = tl.load(pos_ptr + t, mask=tv, other=0).to(tl.float32)
        ang = pos * tl.load(invf_ptr + tl.arange(0, 32))[None, None, :]
    x = tl.load(qkv_ptr + base + d, mask=valid, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 2) / 64 + eps)
    xn = x * rstd[:, :, None]
    if ROPE:
        cs = libdevice.cos(ang)
        sn = libdevice.sin(ang)
        xe, xo = tl.split(tl.reshape(xn, [TOK, HP2, 32, 2]))
        xn = tl.reshape(tl.join(xe * cs - xo * sn, xe * sn + xo * cs), [TOK, HP2, 64])
    tl.store(q8_ptr + t * (HQ * 64) + h * 64 + d, xn.to(tl.float8e4nv), mask=is_q & valid)
    tl.store(kc_ptr + loc * (HKV * 64) + (h - HQ) * 64 + d, (xn / ksc).to(tl.float8e4nv), mask=is_k & valid)
    tl.store(vc_ptr + loc * (HKV * 64) + (h - HQ - HKV) * 64 + d, (x / vsc).to(tl.float8e4nv), mask=is_v)


def _pre_rb(data, tok=8):
    """_pre_r through _pre_kernel_rb (TOK tokens per program, PDL trigger at the start)."""
    cfg = data["config"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    qkv = data["qkv"]
    tokens = cfg["batch"] * cfg["q_len"]
    st = _dev_state(qkv.device)
    q8 = torch.empty((tokens, hq, 64), dtype=FP8, device=qkv.device)
    _pre_kernel_rb[(-(-tokens // tok),)](qkv, q8, data["k_cache"], data["v_cache"], data["cache_loc"], data["positions"],
                                         data["k_scale"], data["v_scale"], _inv_freq(st, cfg["rope_theta"], qkv.device),
                                         qkv.stride(1), RMS_EPS, tokens, HQ=hq, HKV=hkv, ROPE=bool(cfg["rope_theta"]),
                                         HP2=_next_p2(hq + 2 * hkv), TOK=tok, num_warps=min(32, 2 * tok))
    return q8



def _l12_slp_read16(pb, ncta):
    """min / max over CTAs of stamps 0-14 (us from the earliest start); 12-14 = the fine epilogue stamps (0 = not reached)."""
    v = pb.view(-1, 16)[:ncta, :15].cpu()
    if bool((v[:, 0] == 0).any()) or bool((v[:, 11] == 0).any()):
        return None
    t0 = int(v[:, 0].min())
    d = (v - t0).double() / 1e3
    out = []
    for i in range(15):
        col = d[:, i][v[:, i] != 0]
        out.append((float(col.min()), float(col.max())) if col.numel() else (float("nan"), float("nan")))
    return out


# (tag, batch, ctx, q_len, spread, sliding, reps, variants (name, sc = (ns, pad, nw, ncl, push, pipe), prof?))
_L12B_SHAPES = [
    ("sd1", 1, 80000, 1, "fixed", True, 120,
     [("ctl", (16, 0, 8, 1, 1, 0, 0), False), ("SW", (16, 0, 8, 1, 1, 0, 1), False), ("SWn8", (8, 0, 8, 1, 1, 0, 1), False),
      ("SWQn8", (8, 0, 8, 1, 1, 1, 1), False), ("SWn12", (12, 0, 8, 1, 1, 0, 1), False), ("SWPROF", (16, 0, 8, 1, 1, 0, 1), True),
      ("PROF", (16, 0, 8, 1, 1, 0, 0), True)]),
    ("sv16", 16, 80000, 8, "agentic", True, 100,
     [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("fd1", 1, 80000, 1, "fixed", False, 100,
     [("ctl", (2, 0, 8, 66, 1, 1, 0), False), ("SWQ", (2, 0, 8, 66, 1, 1, 1), False), ("SWQn1c132", (1, 0, 8, 132, 1, 1, 1), False),
      ("SWQn2c132", (2, 0, 8, 132, 1, 1, 1), False), ("SWn2c132", (2, 0, 8, 132, 1, 0, 1), False), ("SWQn2c44", (2, 0, 8, 44, 1, 1, 1), False),
      ("SWQPROF", (2, 0, 8, 66, 1, 1, 1), True)]),
    ("sv32", 32, 80000, 8, "agentic", True, 100,
     [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("sd16", 16, 80000, 1, "agentic", True, 100,
     [("ctl", (6, 0, 8, 1, 1, 0, 0), False), ("SW", (6, 0, 8, 1, 1, 0, 1), False), ("SWQ", (6, 0, 8, 1, 1, 1, 1), False),
      ("SWn4", (4, 0, 8, 1, 1, 0, 1), False), ("SWn8", (8, 0, 8, 1, 1, 0, 1), False), ("SWPROF", (6, 0, 8, 1, 1, 0, 1), True)]),
    ("fv1", 1, 80000, 8, "fixed", False, 80, [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False)]),
    ("sd32", 32, 80000, 1, "agentic", True, 100,
     [("ctl", (7, 0, 8, 1, 1, 0, 0), False), ("SW", (7, 0, 8, 1, 1, 0, 1), False), ("SWQ", (7, 0, 8, 1, 1, 1, 1), False),
      ("SWn6", (6, 0, 8, 1, 1, 0, 1), False), ("SWn8", (8, 0, 8, 1, 1, 0, 1), False), ("SWPROF", (7, 0, 8, 1, 1, 0, 1), True)]),
    ("fv16", 16, 80000, 8, "agentic", False, 40, [("RB8", ("rb", 8), False), ("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("fv32", 32, 80000, 8, "agentic", False, 30, [("PW8", ("pw", 8), False), ("PW4", ("pw", 4), False)]),
    ("sd2", 2, 80000, 1, "agentic", True, 50, [("SW", (16, 0, 8, 1, 0, 0, 1), False), ("SWp", (16, 0, 8, 1, 1, 0, 1), False)]),
    ("fd2", 2, 80000, 1, "agentic", False, 40, [("SWQn2c66", (2, 0, 8, 66, 1, 1, 1), False), ("Qn2c132", (2, 0, 8, 132, 1, 1, 0), False)]),
]
_L12B_DEADLINE = 262.0
_L12_SLP = ["start", "seq", "kvissue", "newkv", "qnorm", "kvland", "tiles", "part", "cbar1", "merge", "store", "exit",
            "e_max", "e_sum", "e_rms"]


def _lab12b(only=None, deadline=_L12B_DEADLINE, reps_scale=1.0):
    t0 = time.time()
    dev = torch.device("cuda", torch.cuda.current_device())
    if _l12b_module() is None:
        return
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    nbad_all = 0
    for si, (tag, batch, ctx, length, spread, sliding, reps, var) in enumerate(_L12B_SHAPES):
        if only is not None and tag not in only:
            continue
        reps = max(4, int(reps * reps_scale))
        if time.time() - _IMPORT_T0 > deadline - 20:
            print(f"LAB12B skip {tag}: prepare budget", flush=True)
            continue
        try:
            data, gen, mp = _l12_data(batch, ctx, length, spread, 1, 1.0, dev, 12700 + si, sliding)
            cfg = data["config"]
            route = _choice(cfg, data["page_table"].shape)
            fns = [("route", lambda: kernel_fn(data), None, None)]
            for name, sc, pf in var:
                if sc[0] in ("pw", "rb"):
                    if route[0] != "wv9":
                        continue
                    wc = (route[1][0], _r11_up(route[1][1], data)) + tuple(route[1][2:])
                    if sc[0] == "pw":
                        c = wc[1][:4] + (wc[1][4] | 16384,)
                        if _cid9(c) not in _L12B["cfgs"]:
                            print(f"LAB12B {tag} {name}: config {c} not compiled", flush=True)
                            continue
                        fns.append((name, (lambda c=c, wc=wc, tk=sc[1]: _run_pw(data, (wc[0], c) + tuple(wc[2:]), tk)), None, None))
                    else:
                        fns.append((name, (lambda wc=route[1], tk=sc[1]: _run_rb(data, wc, tk)), None, None))
                    continue
                g = _sl12_geom(dev, length, cfg["window"] if cfg["window"] else 0, data["page_table"].shape[1], *sc,
                               pre="sl12p" if pf else "sl12")
                if g is None:
                    print(f"LAB12B {tag} {name}: no geometry", flush=True)
                    continue
                pb = torch.zeros((g[0] * batch * g[4] * 16,), dtype=torch.int64, device=dev) if pf else None
                fns.append((name, (lambda sc=sc, pf=pf, pb=pb: _run_sl12(data, sc, "sl12p" if pf else "sl12", pb)), pb, g))
            gs, outs = [], []
            for f in fns:
                g_, o = _l12_capture(f[1])
                gs.append(g_)
                outs.append(o)
            nv = len(fns)
            ts = [[] for _ in range(nv)]
            bad, errs, diff = [0] * nv, [0.0] * nv, [0.0] * nv
            stamps = {i: [] for i in range(nv) if fns[i][2] is not None}
            done = 0
            for r in range(reps):
                if time.time() - _IMPORT_T0 > deadline:
                    break
                if r > 0:
                    _l12_refresh(data, gen, ctx, spread, mp)
                torch.cuda.synchronize()
                ev = []
                for k in range(nv):
                    i = (k + r) % nv
                    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush.sum()
                    a.record()
                    gs[i].replay()
                    e.record()
                    torch.cuda.synchronize()
                    ev.append((i, a, e))
                    if i in stamps:
                        stamps[i].append(fns[i][2].clone())
                for i, a, e in ev:
                    ts[i].append(a.elapsed_time(e) * 1e3)
                sl_ = data["seq_lens"]
                bs = list(range(batch)) if r == 0 else sorted({int(sl_.argmax()), r % batch})
                refs, kerr = _l12_ref(data, bs, route[0] == "wv9")
                for i in range(nv):
                    err = _l12_err(outs[i], refs)
                    errs[i] = max(errs[i], err if err == err else float("inf"))
                    d = float((outs[i].float() - outs[0].float()).abs().max())
                    diff[i] = max(diff[i], d if d == d else float("inf"))
                    if not (err <= 0.03 and kerr <= 0.08) or not bool(torch.isfinite(outs[i]).all()):
                        bad[i] += 1
                done += 1
            med = [_l12_med(t) for t in ts]
            parts = []
            for i in range(nv):
                rat = sorted(ts[0][r] / ts[i][r] for r in range(done))
                geo = "" if fns[i][3] is None else f" [n{fns[i][3][0]} smem{fns[i][3][1] // 1024}k]"
                parts.append(f"{fns[i][0]}{geo} {med[i]:.2f} x{rat[len(rat) // 2]:.3f} b{bad[i]} e{errs[i]:.4f} d{diff[i]:.1e}")
                nbad_all += bad[i]
            print(f"LAB12B {tag} [{_fmt(route)}] n{done} | " + " | ".join(parts), flush=True)
            for i, bufs in stamps.items():
                g = fns[i][3]
                rows = [x for x in (_l12_slp_read16(b, g[0] * batch * g[4]) for b in bufs) if x is not None]
                if rows:
                    s = " ".join(f"{_L12_SLP[k]}={_l12_med([x[k][0] for x in rows]):.2f}/"
                                 f"{_l12_med([x[k][1] for x in rows]):.2f}" for k in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 10, 11))
                    print(f"LAB12B {tag} slprof {fns[i][0]} n{len(rows)} | {s}", flush=True)
            del gs, outs, data, fns
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            import traceback

            print(f"LAB12B {tag} failed: {type(e).__name__}: {str(e)[:300]} | "
                  f"{traceback.format_exc().splitlines()[-3:]}", flush=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    del flush
    torch.cuda.empty_cache()
    print(f"LAB12B done {time.time() - t0:.1f}s (import +{time.time() - _IMPORT_T0:.0f}s), bad replays {nbad_all}",
          flush=True)


if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        _lab12b()
    except Exception as _e:  # noqa: BLE001
        print(f"LAB12B failed: {type(_e).__name__}: {str(_e)[:300]}", flush=True)
