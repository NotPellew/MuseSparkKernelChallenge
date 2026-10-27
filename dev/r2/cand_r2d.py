# okc: problem=muse_bf16_proj
"""Skinny GEMMs for the MuseSpark dense projections: wstream (CUDA, cluster split-K over DSMEM) + the
Triton swap-AB split-K incumbent + cuBLAS, chosen per (layer, m-bucket).

wstream (one launch per call, no workspace, no atomics, no memset):
  * W is prepacked once in prepare() (a lossless permutation) into mma.m16n8k16 A-fragment order
    [row block][k16 block][32 lanes][8 bf16]; the router stores BF16 hi and lo fragments side by side.
  * A CTA = 1 producer warp issuing cp.async.bulk (TMA 1D) copies into an NSTAGE mbarrier ring, plus
    RB*WK consumer warps doing ld.shared/ldmatrix + mma.sync (bf16 in, fp32 accumulate).
  * K is split over a thread-block cluster of S CTAs; partials are reduced through distributed shared
    memory (st.shared::cluster) behind one cluster barrier, summed in rank order, stored once.
The router keeps FP32 accuracy as BF16 hi + lo with FP32 accumulation (allowed by the rules).

TUNE mode (check runs only): prepare() times candidates per (layer, m-bucket) on synthetic inputs as the
judge does (CUDA-graph replay, cold L2), prints a compact table and uses the winners.

Concurrency: the Triton split-K paths reduce through a workspace + self-resetting semaphores. Each
(layer, bucket) owns a disjoint range of them, so different projections may overlap (two streams, forked
graph branches); two overlapping calls of the same (layer, bucket) need separate states (fork_state()).
Precision: non-baseline cuBLAS(Lt) choices are checked per m against F.linear in prepare (see PREC_GUARD).
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    import hpc as _hpc

    _HAS_HPC = True
except Exception:
    _hpc = None
    _HAS_HPC = False


class Weights(TypedDict):
    qkv_gate: torch.Tensor  # bfloat16 [2304, 8192]
    o: torch.Tensor  # bfloat16 [8192, 1024]
    pooler: torch.Tensor  # bfloat16 [4096, 8192]
    unpooler: torch.Tensor  # bfloat16 [8192, 4096]
    router: torch.Tensor  # float32 [256, 8192]


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor  # bfloat16 [m, k]
    config: Config


LAB = False
TUNE = False  # True re-runs the H200 sweep in prepare() (check runs only)
HARVEST = False  # narrow in-prepare sweep (m<=32: wstream LDGSTS/TMA producers, router memset) over the frozen table
TUNE_BUDGET_S = 170.0  # sweep stops adding wstream candidates after this (prepare limit is 300 s)
M_BUCKETS = (1, 8, 16, 32, 64, 128, 256)
WS_BYTES = 64 * 2**20
N_COUNTERS = 1 << 16
HPC_SCALE = 1.0 / 256.0
NUM_SMS = 132
WS_SMEM_MAX = 227 * 1024  # H200 opt-in max per block; replaced by the device's value in prepare()
WS_ONE_PER_SM = 116 * 1024  # dynamic smem request that forces one CTA per SM (H200: 228 KB per SM)


# ================================================================ Triton incumbent (cand_v2_fixed)

@triton.jit
def _skinny_kernel(
    x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr,
    M, N, nkb, split,
    stride_xm, stride_wn, stride_om,
    BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
    EVICT: tl.constexpr, ATOMIC: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    offs_k = tl.arange(0, BLOCK_K)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    k0 = kb0 * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M

    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb0, kb1):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        if EVICT:
            w = tl.load(w_ptrs, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            if EVICT:
                w2 = tl.load(w2_ptrs, eviction_policy="evict_first")
            else:
                w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K

    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    if ATOMIC:
        tl.atomic_add(out_ptrs, acc, mask=m_mask, sem="relaxed", scope="gpu")
    elif split == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
        base = ws_ptr + tile * (split * BLOCK_N * BLOCK_M)
        idx = offs_nl[:, None] * BLOCK_M + offs_ml[None, :]
        tl.store(base + pid_k * (BLOCK_N * BLOCK_M) + idx, acc)
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:
            tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
            for s in range(split):
                tot += tl.load(base + s * (BLOCK_N * BLOCK_M) + idx, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


# cfg = (BLOCK_N, BLOCK_M, BLOCK_K, split, num_warps, num_stages, evict_first, atomic)
def _skinny_ok(m, n, k, cfg, slot=None):
    bn, bm, bk, split, nw, ns, ev, at = cfg
    if n % bn or k % bk or split > k // bk:
        return False
    m_pad = -(-m // bm) * bm
    ws_cap, cnt_cap = (WS_BYTES // 4, N_COUNTERS) if slot is None else (slot[0].numel(), slot[1].numel())
    if split > 1 and not at and n * m_pad * split > ws_cap:
        return False
    return (n // bn) * (m_pad // bm) <= cnt_cap


def _split_slots(state):
    """Disjoint split-K workspace + semaphore ranges per (layer, bucket, choice), so different projections
    never share partials or counters (two streams, forked graph branches). Calls of the SAME (layer, bucket)
    must still not overlap on one state: give each concurrent stream its own fork_state()."""
    entries = [((l, m, c), c) for (l, m), c in state["table"].items()]
    entries += [((l, m, a), a) for (l, m), (_, a) in state["prec_alt"].items()]
    slots, wo, co = {}, 0, 0
    ws, cnt = state["ws"], state["cnt"]
    for key, c in sorted(entries, key=lambda e: repr(e[0])):
        if c[0] not in ("skinny", "skinny_ms"):
            continue
        bn, bm, bk, split, nw, ns, ev, at = c[1]
        if split == 1 or at:
            continue
        n, m_pad = state[key[0]].shape[0], -(-key[1] // bm) * bm  # full N (>= any config n of this layer)
        nws, nct = n * m_pad * split, (n // bn) * (m_pad // bm)
        if wo + nws > ws.numel() or co + nct > cnt.numel():
            continue  # no room: this entry keeps the shared buffers (still correct on one stream)
        slots[key] = (ws[wo:wo + nws], cnt[co:co + nct])
        wo += -(-nws // 64) * 64  # 256-byte aligned views: same Triton specialization as the base buffers
        co += -(-nct // 64) * 64
    return slots


def fork_state(state):
    """A state sharing every weight and table entry but owning fresh split-K workspace and semaphores. kernel_fn
    keeps no other mutable state, so one fork per CUDA stream makes concurrent calls safe."""
    st = dict(state)
    st["ws"] = torch.empty_like(state["ws"])
    st["cnt"] = torch.zeros_like(state["cnt"])
    st["slots"] = _split_slots(st)
    return st


def _skinny(x, w, w2, cfg, state, out_dtype, memset=False, slot=None):
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, split, nw, ns, ev, at = cfg
    ws, cnt = (state["ws"], state["cnt"]) if slot is None else slot
    if at and memset:  # zero the atomic target with a graph memset node instead of a fill kernel
        out = torch.empty((m, n), dtype=torch.float32, device=x.device)
        err = _WS.ws_memset(out.data_ptr(), out.numel() * 4, torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"ws_memset: cuda error {err}")
    elif at:
        out = torch.zeros((m, n), dtype=torch.float32, device=x.device)
    else:
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    _skinny_kernel[(n // bn, split, -(-m // bm))](
        x, w, w if w2 is None else w2, out, ws, cnt,
        m, n, k // bk, split, x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, EVICT=bool(ev), ATOMIC=bool(at),
        num_warps=nw, num_stages=ns,
    )
    return out


# ================================================================ wstream (CUDA via load_inline)
# BEGIN_WS_SRC (synced from dev/tough/ws_kernel.py)
_WS_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace wsk {

__device__ __forceinline__ uint32_t s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint32_t b, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n\t.reg .pred p;\n"
               "WSK_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
               "@!p bra WSK_WAIT_%=;\n}\n" :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_hint(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ void ldm_x4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldm_x2(uint32_t a, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float4 f4add(float4 a, float4 b) {
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <bool F32OUT>
__device__ __forceinline__ void store4(void* out, size_t idx, float4 v) {
  if constexpr (F32OUT) {
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + idx) = v;
  } else {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<uint32_t*>(&lo);
    u.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + idx) = u;
  }
}

// Shared-memory plan; identical on host and device.
struct Plan {
  int XP, WST, STG, PP, XOFF, XSTRIDE, region0, CH, rbytes, bar_off, total;
};
__host__ __device__ inline int chunk_of(int E, int S) { return (((E + S - 1) / S) + 3) & ~3; }
// flags: bit0 = L2 evict_first for W; bit1 = x preloaded once per CTA (bulk copies, one per row);
//        bit3 = per-stage x tile by cp.async (LDGSTS) from the producer warp instead of one bulk copy per row;
//        bit2 = debug stress (slow consumers);
//        bits4-5 = W (and x) by cp.async from NPW = 2/4/8 producer warps instead of TMA from 1 warp
__host__ __device__ inline int npw_of(int flags) { const int c = (flags >> 4) & 3; return c ? (1 << c) : 1; }
__host__ __device__ inline Plan make_plan(int MT, int FRAG, int M, int K, int RB, int WK, int KBS, int NSTAGE, int S,
                                          int flags, int minsmem) {
  Plan p;
  const bool xpre = (flags & 2) != 0 && ((flags >> 4) & 3) == 0;
  p.WST = RB * KBS * FRAG;
  p.PP = RB * 16 + 4;
  int stages;
  if (xpre) {
    const int nkbmax = ((K >> 4) + S - 1) / S;
    p.XP = nkbmax * 32 + 16;  // XP/16 odd -> ldmatrix rows hit distinct 16-B bank groups
    p.STG = p.WST;
    p.XOFF = NSTAGE * p.STG;
    p.XSTRIDE = 0;
    stages = p.XOFF + MT * p.XP;
  } else {
    p.XP = KBS * 32 + 16;
    p.STG = p.WST + MT * p.XP;
    p.XOFF = p.WST;
    p.XSTRIDE = p.STG;
    stages = NSTAGE * p.STG;
  }
  int pb = WK * MT * p.PP * 4;
  p.region0 = ((stages > pb ? stages : pb) + 127) & ~127;
  int mvmax = M < MT ? M : MT;
  p.CH = chunk_of(mvmax * RB * 16, S);
  p.rbytes = S > 1 ? ((S * p.CH * 4 + 127) & ~127) : 0;
  p.bar_off = p.region0 + p.rbytes;
  p.total = p.bar_off + 2 * NSTAGE * 8;
  if (p.total < minsmem) p.total = minsmem;
  return p;
}

template <int MT, bool HILO>
__global__ void __launch_bounds__(MT >= 128 ? 256 : MT >= 64 ? 512 : 1024, 1)
wstream_kernel(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
               int M, int N, int K, int RB, int WK, int KBS, int NSTAGE, int S, int flags) {
  constexpr int NB = MT / 8;
  constexpr int FRAG = HILO ? 1024 : 512;
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nthr = blockDim.x;
  const int NC = RB * WK;
  const int BN = RB * 16;
  const Plan pl = make_plan(MT, FRAG, M, K, RB, WK, KBS, NSTAGE, S, flags, 0);
  const bool xpre = (flags & 2) != 0 && ((flags >> 4) & 3) == 0;
  const bool wlsu = ((flags >> 4) & 3) != 0;
  const int NPW = npw_of(flags);
  const bool xlsu = !xpre && ((flags & 8) != 0 || wlsu);
  uint32_t rank = 0;
  if (S > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int mv = min(M - m0, MT);
  const int NKB = K >> 4;
  const int kb_lo = (int)(((long long)rank * NKB) / S);
  const int kb_hi = (int)(((long long)(rank + 1) * NKB) / S);
  const int nkb = kb_hi - kb_lo;
  const int nst = (nkb + KBS - 1) / KBS;
  float* P = reinterpret_cast<float*>(smem);
  float* R = reinterpret_cast<float*>(smem + pl.region0);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + pl.bar_off);
  const uint32_t sbase = s32(smem);
  const uint32_t full0 = s32(bars), empty0 = s32(bars + NSTAGE);

  if (tid == 0) {
    // full: the producer's arrive.expect_tx (+ one cp.async arrive per producer lane if x goes by LDGSTS)
    for (int s = 0; s < NSTAGE; ++s) { mbar_init(full0 + 8 * s, wlsu ? NPW * 32 : xlsu ? 33 : 1); mbar_init(empty0 + 8 * s, NC); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  {  // zero the x padding rows (mv..MT-1) of every x buffer once; the bulk copies never touch them
    const int padq = (MT - mv) * pl.XP / 16;
    const int nbuf = xpre ? 1 : NSTAGE;
    for (int i = tid; i < padq * nbuf; i += nthr) {
      const int s = i / padq, o = i - s * padq;
      *reinterpret_cast<uint4*>(smem + s * pl.XSTRIDE + pl.XOFF + mv * pl.XP + o * 16) = make_uint4(0, 0, 0, 0);
    }
  }
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  __syncthreads();

  float acc[NB][4];
#pragma unroll
  for (int i = 0; i < NB; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;

  if (warp < NPW && wlsu) {
    // ---------------- producers, LDGSTS path: NPW warps copy each stage in 16-byte units (coalesced 512 B
    // per warp instruction), then every producer thread arrives on the stage's full barrier when its copies land
    uint64_t pol_w;
    if (flags & 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_w));
    const uint8_t* wtile = wp + (size_t)tile * RB * NKB * FRAG;
    const __nv_bfloat16* xrow = x + (size_t)m0 * K;
    const int np = NPW * 32;
    for (int i = 0; i < nst; ++i) {
      const int slot = i % NSTAGE;
      const uint32_t ph = (uint32_t)(i / NSTAGE) & 1u;
      const int kb = kb_lo + i * KBS;
      const int kbs = min(KBS, kb_hi - kb);
      if (i >= NSTAGE) {
        mbar_wait(empty0 + 8 * slot, ph ^ 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      }
      const uint32_t st = sbase + slot * pl.STG;
      const int upr = kbs * (FRAG / 16);  // 16-byte units per row block in this stage
      for (int q = tid; q < RB * upr; q += np) {
        const int c = q / upr, u = q - c * upr;
        cp_async16_hint(st + c * KBS * FRAG + u * 16, wtile + ((size_t)c * NKB + kb) * FRAG + u * 16, pol_w);
      }
      const int cpr = kbs * 2;
      const uint32_t xd = st + pl.WST;
      for (int q = tid; q < mv * cpr; q += np) {
        const int r = q / cpr, ch = q - r * cpr;
        cp_async16(xd + r * pl.XP + ch * 16, xrow + (size_t)r * K + kb * 16 + ch * 8);
      }
      cp_async_arrive_noinc(full0 + 8 * slot);
    }
  } else if (warp == 0) {
    // ---------------- producer
    uint64_t pol_w, pol_x;
    if (flags & 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_w));
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_x));
    const uint8_t* wtile = wp + (size_t)tile * RB * NKB * FRAG;
    const __nv_bfloat16* xrow = x + (size_t)m0 * K;
    for (int i = 0; i < nst; ++i) {
      const int slot = i % NSTAGE;
      const uint32_t ph = (uint32_t)(i / NSTAGE) & 1u;
      const int kb = kb_lo + i * KBS;
      const int kbs = min(KBS, kb_hi - kb);
      const uint32_t wbytes = (uint32_t)kbs * FRAG, xbytes = (uint32_t)kbs * 32;
      const uint32_t fb = full0 + 8 * slot;
      // every issuing lane acquires the slot itself (WAR vs the consumers' reads of the previous use)
      if (i >= NSTAGE) {
        mbar_wait(empty0 + 8 * slot, ph ^ 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads -> async-proxy writes
      }
      const bool xnow = !xlsu && (!xpre || i == 0);
      const uint32_t xb = xpre ? (uint32_t)nkb * 32 : xbytes;
      if (lane == 0) mbar_expect_tx(fb, (uint32_t)RB * wbytes + (xnow ? (uint32_t)mv * xb : 0u));
      __syncwarp();
      const uint32_t st = sbase + slot * pl.STG;
      const int ncopy = RB + (xnow ? mv : 0);
      for (int c = lane; c < ncopy; c += 32) {
        if (c < RB) {
          bulk_g2s(st + c * KBS * FRAG, wtile + ((size_t)c * NKB + kb) * FRAG, wbytes, fb, pol_w);
        } else {
          const int r = c - RB;
          bulk_g2s(sbase + slot * pl.XSTRIDE + pl.XOFF + r * pl.XP, xrow + (size_t)r * K + kb * 16, xb, fb, pol_x);
        }
      }
      if (xlsu) {
        const int cpr = kbs * 2;  // 16-byte chunks per x row in this stage
        const uint32_t xd = sbase + slot * pl.XSTRIDE + pl.XOFF;
        for (int c = lane; c < mv * cpr; c += 32) {
          const int r = c / cpr, ch = c - r * cpr;
          cp_async16(xd + r * pl.XP + ch * 16, xrow + (size_t)r * K + kb * 16 + ch * 8);
        }
        cp_async_arrive_noinc(fb);
      }
      __syncwarp();
    }
  } else if (warp >= NPW) {
    // ---------------- consumers
    const int cw = warp - NPW, rb = cw / WK, kph = cw - rb * WK;
    for (int i = 0; i < nst; ++i) {
      const int slot = i % NSTAGE;
      const uint32_t ph = (uint32_t)(i / NSTAGE) & 1u;
      const int kbs = min(KBS, kb_hi - (kb_lo + i * KBS));
      mbar_wait(full0 + 8 * slot, ph);
      if (flags & 4) {  // debug stress: slow consumers; a producer that refilled early would corrupt results
        if (lane == 0) __nanosleep(1000u + 211u * (uint32_t)cw);
        __syncwarp();
      }
      const uint32_t st = sbase + slot * pl.STG;
      const uint32_t wa = st + rb * KBS * FRAG + lane * 16;
      const uint32_t xs = sbase + slot * pl.XSTRIDE + pl.XOFF + (xpre ? i * KBS * 32 : 0);
      // software-pipelined: fragments of k16 block kb+WK are loaded before the MMAs of block kb
      const uint32_t xl = xs + ((NB == 1) ? (lane & 7) : ((lane >> 4) * 8 + (lane & 7))) * pl.XP + ((lane >> 3) & 1) * 16;
      uint4 a, a2;
      uint32_t b[NB][2];
      auto load = [&](int kb, uint4& ra, uint4& ra2, uint32_t (&rb)[NB][2]) {
        ra = lds128(wa + kb * FRAG);
        if constexpr (HILO) ra2 = lds128(wa + kb * FRAG + 512);
        if constexpr (NB == 1) {
          ldm_x2(xl + kb * 32, rb[0][0], rb[0][1]);
        } else {
#pragma unroll
          for (int p = 0; p < NB / 2; ++p)
            ldm_x4(xl + p * 16 * pl.XP + kb * 32, rb[2 * p][0], rb[2 * p][1], rb[2 * p + 1][0], rb[2 * p + 1][1]);
        }
      };
      if (kph < kbs) load(kph, a, a2, b);
      for (int kb = kph; kb < kbs; kb += WK) {
        uint4 na, na2;
        uint32_t nbf[NB][2];
        const bool more = kb + WK < kbs;
        if (more) load(kb + WK, na, na2, nbf);
#pragma unroll
        for (int j = 0; j < NB; ++j) {
          mma16816(acc[j], a, b[j][0], b[j][1]);
          if constexpr (HILO) mma16816(acc[j], a2, b[j][0], b[j][1]);
        }
        if (more) {
          a = na;
          if constexpr (HILO) a2 = na2;
#pragma unroll
          for (int j = 0; j < NB; ++j) { b[j][0] = nbf[j][0]; b[j][1] = nbf[j][1]; }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
  }

  // ---------------- epilogue
  __syncthreads();  // every stage consumed: P may alias the ring
  if (warp >= NPW) {
    const int cw = warp - NPW, rb = cw / WK, kph = cw - rb * WK;
    const int g = lane >> 2, t = lane & 3;
    float* Pk = P + kph * MT * pl.PP;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int mcol = nb * 8 + t * 2 + (i & 1);
        const int n = rb * 16 + g + ((i >> 1) << 3);
        if (mcol < mv) Pk[mcol * pl.PP + n] = acc[nb][i];
      }
  }
  __syncthreads();
  const int E = mv * BN;
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S == 1) {
    for (int q = tid; q < E / 4; q += nthr) {
      const int e = q * 4, mcol = e / BN, n = e - mcol * BN;
      float4 v = *reinterpret_cast<const float4*>(P + mcol * pl.PP + n);
      for (int k = 1; k < WK; ++k) v = f4add(v, *reinterpret_cast<const float4*>(P + (k * MT + mcol) * pl.PP + n));
      store4<HILO>(out, obase + (size_t)mcol * N + n, v);
    }
  } else {
    const int CH = chunk_of(E, S);
    __syncwarp();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
    for (int q = tid; q < E / 4; q += nthr) {
      const int e = q * 4, mcol = e / BN, n = e - mcol * BN;
      float4 v = *reinterpret_cast<const float4*>(P + mcol * pl.PP + n);
      for (int k = 1; k < WK; ++k) v = f4add(v, *reinterpret_cast<const float4*>(P + (k * MT + mcol) * pl.PP + n));
      const int j = e / CH, sl = e - j * CH;
      uint32_t rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(s32(R + rank * CH + sl)), "r"(j));
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(rem), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                   : "memory");
    }
    __syncwarp();
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    const int e0 = rank * CH;
    const int e1 = min(E, e0 + CH);
    for (int e = e0 + tid * 4; e < e1; e += nthr * 4) {
      float4 v = *reinterpret_cast<const float4*>(R + (e - e0));
      for (int s = 1; s < S; ++s) v = f4add(v, *reinterpret_cast<const float4*>(R + s * CH + (e - e0)));
      const int mcol = e / BN, n = e - mcol * BN;
      store4<HILO>(out, obase + (size_t)mcol * N + n, v);
    }
  }
}

template <int MT, bool HILO>
struct Launcher {
  static int smem_set;
  static int ncl_set;
  static cudaError_t prep(int smem, int S) {
    auto kern = wstream_kernel<MT, HILO>;
    if (smem > smem_set) {
      cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      if (e != cudaSuccess) return e;
      smem_set = smem;
    }
    if (S > 8 && !ncl_set) {
      cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      if (e != cudaSuccess) return e;
      ncl_set = 1;
    }
    return cudaSuccess;
  }
  static void config(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* at, int M, int N, int RB, int WK, int S, int smem,
                     cudaStream_t stream, int flags) {
    const int T = N / (RB * 16);
    cfg = cudaLaunchConfig_t{};
    cfg.gridDim = dim3((unsigned)(T * S), (unsigned)((M + MT - 1) / MT), 1);
    cfg.blockDim = dim3((unsigned)((npw_of(flags) + RB * WK) * 32), 1, 1);
    cfg.dynamicSmemBytes = (size_t)smem;
    cfg.stream = stream;
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = (unsigned)S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = S > 1 ? 1 : 0;
  }
  static int launch(const void* wp, const void* x, void* out, int M, int N, int K, int RB, int WK, int KBS, int NSTAGE,
                    int S, int evict, int minsmem, cudaStream_t stream) {
    const Plan pl = make_plan(MT, HILO ? 1024 : 512, M, K, RB, WK, KBS, NSTAGE, S, evict, minsmem);
    cudaError_t e = prep(pl.total, S);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }  // never leave a stale error for torch
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute at[1];
    config(cfg, at, M, N, RB, WK, S, pl.total, stream, evict);
    e = cudaLaunchKernelEx(&cfg, wstream_kernel<MT, HILO>, (const uint8_t*)wp, (const __nv_bfloat16*)x, out, M, N, K,
                           RB, WK, KBS, NSTAGE, S, evict);
    if (e != cudaSuccess) cudaGetLastError();
    return (int)e;
  }
  static int max_clusters(int M, int N, int K, int RB, int WK, int KBS, int NSTAGE, int S, int flags, int minsmem) {
    const Plan pl = make_plan(MT, HILO ? 1024 : 512, M, K, RB, WK, KBS, NSTAGE, S, flags, minsmem);
    cudaError_t e = prep(pl.total, S);
    if (e != cudaSuccess) { cudaGetLastError(); return -(int)e; }
    cudaLaunchConfig_t cfg;
    cudaLaunchAttribute at[1];
    config(cfg, at, M, N, RB, WK, S, pl.total, 0, flags);
    if (S == 1) {
      int nb = 0;
      e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, wstream_kernel<MT, HILO>, (int)cfg.blockDim.x, pl.total);
      if (e != cudaSuccess) { cudaGetLastError(); return -(int)e; }
      return nb;  // blocks per SM
    }
    cfg.numAttrs = 1;
    int n = 0;
    e = cudaOccupancyMaxActiveClusters(&n, (void*)wstream_kernel<MT, HILO>, &cfg);
    if (e != cudaSuccess) { cudaGetLastError(); return -(int)e; }
    return n;
  }
};
template <int MT, bool HILO> int Launcher<MT, HILO>::smem_set = 0;
template <int MT, bool HILO> int Launcher<MT, HILO>::ncl_set = 0;

}  // namespace wsk

#define WSK_DISPATCH(CALL)                                       \
  switch (mt * 2 + (hilo ? 1 : 0)) {                             \
    case 16: return wsk::Launcher<8, false>::CALL;               \
    case 17: return wsk::Launcher<8, true>::CALL;                \
    case 32: return wsk::Launcher<16, false>::CALL;              \
    case 33: return wsk::Launcher<16, true>::CALL;               \
    case 64: return wsk::Launcher<32, false>::CALL;              \
    case 65: return wsk::Launcher<32, true>::CALL;               \
    case 129: return wsk::Launcher<64, true>::CALL;              \
    case 257: return wsk::Launcher<128, true>::CALL;             \
    default: return -1000;                                       \
  }

int64_t ws_launch(int64_t mt, int64_t hilo, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                  int64_t RB, int64_t WK, int64_t KBS, int64_t NSTAGE, int64_t S, int64_t evict, int64_t minsmem,
                  int64_t stream) {
  WSK_DISPATCH(launch((const void*)wp, (const void*)x, (void*)out, (int)M, (int)N, (int)K, (int)RB, (int)WK, (int)KBS,
                      (int)NSTAGE, (int)S, (int)evict, (int)minsmem, (cudaStream_t)stream))
}

int64_t ws_max_clusters(int64_t mt, int64_t hilo, int64_t M, int64_t N, int64_t K, int64_t RB, int64_t WK, int64_t KBS,
                        int64_t NSTAGE, int64_t S, int64_t flags, int64_t minsmem) {
  WSK_DISPATCH(max_clusters((int)M, (int)N, (int)K, (int)RB, (int)WK, (int)KBS, (int)NSTAGE, (int)S, (int)flags,
                            (int)minsmem))
}

int64_t ws_memset(int64_t ptr, int64_t bytes, int64_t stream) {
  return (int64_t)cudaMemsetAsync((void*)ptr, 0, (size_t)bytes, (cudaStream_t)stream);
}

int64_t ws_smem(int64_t mt, int64_t hilo, int64_t M, int64_t K, int64_t RB, int64_t WK, int64_t KBS, int64_t NSTAGE,
                int64_t S, int64_t flags, int64_t minsmem) {
  return wsk::make_plan((int)mt, hilo ? 1024 : 512, (int)M, (int)K, (int)RB, (int)WK, (int)KBS, (int)NSTAGE, (int)S,
                        (int)flags, (int)minsmem).total;
}
"""
_WS_CPP = """
int64_t ws_memset(int64_t ptr, int64_t bytes, int64_t stream);
int64_t ws_launch(int64_t mt, int64_t hilo, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                  int64_t RB, int64_t WK, int64_t KBS, int64_t NSTAGE, int64_t S, int64_t evict, int64_t minsmem,
                  int64_t stream);
int64_t ws_max_clusters(int64_t mt, int64_t hilo, int64_t M, int64_t N, int64_t K, int64_t RB, int64_t WK, int64_t KBS,
                        int64_t NSTAGE, int64_t S, int64_t flags, int64_t minsmem);
int64_t ws_smem(int64_t mt, int64_t hilo, int64_t M, int64_t K, int64_t RB, int64_t WK, int64_t KBS, int64_t NSTAGE,
                int64_t S, int64_t flags, int64_t minsmem);
"""
# END_WS_SRC

_WS = None
_WS_ERR = ""


def _ws_build():
    """Compile the wstream module once (prepare only). Any failure leaves _WS None -> incumbent paths."""
    global _WS, _WS_ERR
    if _WS is not None or _WS_ERR:
        return _WS
    t0 = time.time()
    try:
        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        import hashlib
        import tempfile

        tag = hashlib.md5((_WS_SRC + _WS_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_wstream_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _WS = load_inline(
            "okc_wstream", _WS_CPP, cuda_sources=_WS_SRC, functions=["ws_launch", "ws_max_clusters", "ws_smem", "ws_memset"] + (["ic_probe"] if LAB else []),
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
            build_directory=bdir, verbose=False)
        print(f"[ws] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _WS = None
        _WS_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[ws] BUILD FAILED after {time.time() - t0:.1f}s: {_WS_ERR}", flush=True)
    return _WS


def _ws_pack(w):
    """[N, K] bf16 -> [N/16, K/16, 256] bf16 in mma.m16n8k16 A-fragment lane order (a permutation)."""
    n, k = w.shape
    v = w.contiguous().view(n // 16, 2, 8, k // 16, 2, 4, 2)  # rb, rh, g, kb, kh, t, p
    return v.permute(0, 3, 2, 5, 4, 1, 6).contiguous().view(n // 16, k // 16, 256)


# ws cfg = (MT, BN, S, KBS, NSTAGE, WK, flags, minsmem); flags bit0 = L2 evict_first for W, bit1 = x preloaded once
def _ws_mt(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 64


def _ws_ok(m, n, k, cfg, hilo):
    mt, bn, s, kbs, nst, wk, ev, mins = cfg
    if _WS is None or n % bn or k % 16 or s > k // 16:
        return False
    if mt != _ws_mt(m) and not (mt in (64, 128) and m > 64):
        return False
    return hilo or mt <= 32


_WS_MAX_CONSUMERS = {64: 15, 128: 7}  # launch bounds 512 / 256 threads (MT<=32: 1024)


def _ws_run(cfg, x, wp, n, hilo):
    mt, bn, s, kbs, nst, wk, ev, mins = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    err = _WS.ws_launch(mt, int(hilo), wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, bn // 16, wk, kbs, nst,
                        s, ev, mins, torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"ws_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


def _ws_smem(cfg, m, k, hilo):
    mt, bn, s, kbs, nst, wk, ev, mins = cfg
    return _WS.ws_smem(mt, int(hilo), m, k, bn // 16, wk, kbs, nst, s, ev, mins)


def _ws_clusters(cfg, m, n, k, hilo):
    """(max co-resident clusters (or CTAs/SM if S=1), clusters (or CTAs) this launch needs)."""
    mt, bn, s, kbs, nst, wk, ev, mins = cfg
    have = _WS.ws_max_clusters(mt, int(hilo), m, n, k, bn // 16, wk, kbs, nst, s, ev, mins)
    need = (n // bn) * -(-m // mt)
    return have, need


WS_ONE_WAVE = True  # require every CTA/cluster co-resident (local tests clear it to exercise all configs)


def _ws_fits(cfg, m, n, k, hilo):
    have, need = _ws_clusters(cfg, m, n, k, hilo)
    if not WS_ONE_WAVE:
        return have >= 1
    s = cfg[2]
    if s == 1:
        return have >= 1 and need <= have * NUM_SMS
    return have >= need


# ================================================================ dispatch

def _n_for(layer, m, n_full):
    return 1024 if layer == "unpooler" and m <= 8 else n_full


def _run(choice, layer, x, n, state, slot=None):
    kind = choice[0]
    if kind == "ws":
        return _ws_run(choice[1], x, state["wp"][layer], n, layer == "router")
    if layer != "router":
        w = state[layer][:n]
        if kind == "skinny":
            return _skinny(x, w, None, choice[1], state, torch.bfloat16, slot=slot)
        if kind == "cublas_t":
            return torch.mm(x, state["wt"][layer][:, :n])
        if kind == "addmm":
            return torch.addmm(state["zb"][:n], x, w.T)
        return x @ w.T
    if kind == "skinny":
        return _skinny(x, state["router_hi"], state["router_lo"], choice[1], state, torch.float32, slot=slot)
    if kind == "skinny_ms":
        return _skinny(x, state["router_hi"], state["router_lo"], choice[1], state, torch.float32, memset=True,
                       slot=slot)
    if kind == "fp32":
        return F.linear(x.float(), state["router"])
    if kind == "hpc":
        return _hpc.gemm_bf16xfp32(x.contiguous(), state["router_w_high"], state["router_w_low"],
                                   state["router_scale"], True, True, state["router_split_flag"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc


def _default_choice(layer, m):
    if layer != "router":
        return ("cublas",)
    if m <= 8:
        return ("fp32",)
    if _HAS_HPC and m <= 128:
        return ("hpc",)
    return ("two_mm",)


# Incumbent: winners of the in-prepare H200 sweep, check 7832c6defd054f50 (cold L2, graph replay).
TUNED_V2: dict = {
    ('o', 1): ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)),
    ('o', 8): ('skinny', (64, 16, 256, 1, 4, 4, 1, 0)),
    ('o', 16): ('skinny', (64, 16, 256, 1, 4, 4, 0, 0)),
    ('o', 32): ('skinny', (64, 32, 128, 1, 4, 4, 0, 0)),
    ('o', 64): ('skinny', (64, 64, 128, 1, 4, 4, 0, 0)),
    ('o', 128): ('cublas',),
    ('o', 256): ('cublas',),
    ('pooler', 1): ('skinny', (64, 16, 256, 2, 4, 4, 1, 0)),
    ('pooler', 8): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('pooler', 16): ('skinny', (64, 16, 128, 4, 4, 3, 0, 0)),
    ('pooler', 32): ('skinny', (64, 32, 256, 2, 4, 4, 1, 0)),
    ('pooler', 64): ('skinny', (64, 64, 128, 2, 4, 4, 1, 0)),
    ('pooler', 128): ('cublas',),
    ('pooler', 256): ('cublas',),
    ('qkv_gate', 1): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('qkv_gate', 8): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('qkv_gate', 16): ('skinny', (64, 16, 256, 2, 4, 4, 0, 0)),
    ('qkv_gate', 32): ('skinny', (64, 32, 256, 2, 4, 4, 1, 0)),
    ('qkv_gate', 64): ('cublas',),
    ('qkv_gate', 128): ('cublas',),
    ('qkv_gate', 256): ('cublas',),
    ('router', 1): ('skinny', (32, 16, 128, 16, 4, 4, 0, 1)),
    ('router', 8): ('skinny', (32, 16, 128, 33, 4, 4, 0, 1)),
    ('router', 16): ('skinny', (32, 16, 128, 32, 4, 4, 1, 1)),
    ('router', 32): ('skinny', (32, 32, 128, 16, 4, 4, 1, 1)),
    ('router', 64): ('skinny', (64, 64, 64, 32, 4, 4, 1, 1)),
    ('router', 128): ('skinny', (64, 128, 64, 33, 4, 4, 1, 1)),
    ('router', 256): ('skinny', (64, 128, 64, 16, 4, 3, 1, 1)),
    ('unpooler', 1): ('skinny', (64, 16, 256, 4, 4, 4, 0, 0)),
    ('unpooler', 8): ('skinny', (64, 16, 256, 8, 4, 4, 0, 0)),
    ('unpooler', 16): ('skinny', (64, 16, 256, 1, 4, 4, 0, 0)),
    ('unpooler', 32): ('skinny', (64, 32, 256, 1, 4, 4, 0, 0)),
    ('unpooler', 64): ('cublas',),
    ('unpooler', 128): ('cublas',),
    ('unpooler', 256): ('cublas',),
}
# Frozen wstream winners (filled after check 1); entries override TUNED_V2 when wstream is available.
TUNED_WS: dict = {
    ('pooler', 64): [('addmm',)],
    ('pooler', 128): [('cublas_t',)],
    ('pooler', 256): [('cublas_t',)],
    ('qkv_gate', 64): [('cublas_t',)],
    ('qkv_gate', 128): [('addmm',), ('cublas_t',)],
    ('unpooler', 64): [('cublas_t',)],
    ('unpooler', 128): [('cublas_t',)],
}

# Precision guard for the non-baseline cuBLAS(Lt) calls (SGLang's own call is F.linear = our "cublas").
# Under torch's default allow_bf16_reduced_precision_reduction (which the baseline runs under too), cuBLAS(Lt)
# may pick a split-K kernel that reduces partial sums in BF16: ~15x the FP32-accumulate error against a
# BF16-rounded FP64 reference (~2.3e-4 -> ~4e-3; sm_120 does this for addmm at every m >= 33). prepare()
# measures every m of the bucket on synthetic inputs and routes the m where the choice is less precise than
# F.linear on this GPU (above max(PREC_FLOOR, PREC_RATIO * F.linear's error)) to the next non-guarded choice.
PREC_GUARD = ("addmm", "cublas_t")
PREC_FLOOR = 5e-4
PREC_RATIO = 1.25


def _prec_bad_ms(choice, layer, bucket, state, weights):
    """(m values of this bucket where `choice` is less precise than F.linear, worst choice err, worst F.linear err)."""
    i = M_BUCKETS.index(bucket)
    lo = M_BUCKETS[i - 1] + 1 if i else 1
    w = weights[layer]
    gen = torch.Generator(device=w.device).manual_seed(4242)
    x = torch.randn((bucket, w.shape[1]), generator=gen, device=w.device).to(torch.bfloat16)
    refs, errs = {}, []
    for m in range(lo, bucket + 1):
        n = _n_for(layer, m, w.shape[0])
        if n not in refs:
            refs[n] = (x.double() @ w[:n].double().T).to(torch.bfloat16).double()
        r = refs[n][:m]
        rn = r.norm()
        errs.append(torch.stack([(_run(choice, layer, x[:m], n, state).double() - r).norm() / rn,
                                 (F.linear(x[:m], w[:n]).double() - r).norm() / rn]))
    errs = torch.stack(errs).cpu().tolist()
    bad = [m for m, (ec, eb) in zip(range(lo, bucket + 1), errs) if ec > max(PREC_FLOOR, PREC_RATIO * eb)]
    return bad, lo, max(e[0] for e in errs), max(e[1] for e in errs)


# ================================================================ tuning (prepare only, untimed)

_CTA_LO, _CTA_HI = 96, NUM_SMS


def _ws_pairs(n, mtiles):
    """(BN, S) pairs whose grid fills 96..132 SMs with one CTA each (+ 2-per-SM variants for S=1)."""
    out = []
    for bn in range(16, 31 * 16 + 1, 16):
        if n % bn:
            continue
        t = n // bn * mtiles
        for s in (1, 2, 3, 4, 5, 6, 7, 8, 16):
            if _CTA_LO <= t * s <= _CTA_HI:
                out.append((bn, s, WS_ONE_PER_SM))
        if 2 * _CTA_LO <= t <= 2 * _CTA_HI:
            out.append((bn, 1, 0))
    return out


def _ws_depth(cfg, m, k, hilo, need, cap):
    """Deepest ring (<= stages per CTA) that fits; None if not even 2 stages fit (when 2+ are needed)."""
    mt, bn, s, kbs, _, wk, fl, mins = cfg
    best, nst = None, 1
    while nst <= need:
        if _ws_smem((mt, bn, s, kbs, nst, wk, fl, mins), m, k, hilo) > cap:
            break
        best = nst
        nst += 1
    if best is None or (best < 2 and need >= 2):
        return None
    return best


def _ws_cands(layer, m, n, k):
    hilo = layer == "router"
    mt0 = _ws_mt(m)
    if mt0 == 64 and not hilo:
        return []
    out = []
    for mt in ((64, 128) if hilo and m > 64 else (mt0,)):
        out += _ws_cands_mt(layer, m, n, k, mt)
    return out


def _ws_cands_mt(layer, m, n, k, mt):
    hilo = layer == "router"
    mtiles = -(-m // mt)
    nkb = k // 16
    maxc = _WS_MAX_CONSUMERS.get(mt, 31)
    out = []
    for bn, s, mins in _ws_pairs(n, mtiles):
        rb = bn // 16
        cap = WS_SMEM_MAX if mins else WS_ONE_PER_SM - 8192
        for kbs in (4, 8):
            need = -(-(-(-nkb // s)) // kbs)  # stages per CTA
            wk0 = max(1, min(8 // rb, kbs, maxc // rb))
            if wk0 * rb > maxc:
                continue
            for wk in (wk0, 2 * wk0):
                if rb * wk > maxc or wk > kbs or (wk != wk0 and kbs != 8):
                    continue
                # flags: 1 evict-first W, 0 normal, 9 = evict-first + x by cp.async, 3 = evict-first + x preloaded
                fls = (1, 0) if m <= 8 else (1, 9, 3, 0)
                for fl in (fls if wk == wk0 else fls[:1] + fls[1:2] * (m > 8)):
                    nst = _ws_depth((mt, bn, s, kbs, 0, wk, fl, mins), m, k, hilo, need, cap)
                    if nst is not None:
                        out.append(("ws", (mt, bn, s, kbs, nst, wk, fl, mins)))
    return out


def _candidates(layer, m, n, k):
    out = [TUNED_V2.get((layer, m), _default_choice(layer, m))]
    if layer == "router":
        out += [("fp32",), ("two_mm",)] + ([("hpc",)] if _HAS_HPC and m > 8 else [])
    else:
        out.append(("cublas",))
        if m >= 64:
            out += [("cublas_t",), ("addmm",)]
    if _WS is not None:
        out += _ws_cands(layer, m, n, k)
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def _graph_time(fn, flush, reps):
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


def _fmt(c):
    if c[0] in ("skinny", "skinny_ms"):
        bn, bm, bk, split, nw, ns, ev, at = c[1]
        return f"T{bn}/{bm}/{bk}/s{split}/st{ns}{'e' if ev else ''}{'a' if at else ''}{'M' if c[0] == 'skinny_ms' else ''}"
    if c[0] == "ws":
        mt, bn, s, kbs, nst, wk, ev, mins = c[1]
        g = f"g{1 << ((ev >> 4) & 3)}" if (ev >> 4) & 3 else ""
        return (f"{'X' if mt == 128 else 'W'}{bn}x{s}k{kbs}n{nst}w{wk}{'e' if ev & 1 else ''}{'p' if ev & 2 else ''}"
                f"{'l' if ev & 8 else ''}{g}{'' if mins else 'd'}")
    return c[0]


def _synthetic_x(m, k, gen, dev):
    x = torch.randn((m, k), generator=gen, device=dev)
    for r in range(0, m, 5):  # probe rows: one power-of-two entry
        x[r].zero_()
        x[r, (r * 7919) % k] = 2.0 ** (3 + r % 5)
    return x.to(torch.bfloat16)


def _diagnostics(weights, flush):
    dev = weights["router"].device
    p = torch.cuda.get_device_properties(dev)
    lines = [f"[dev] {p.name} SMs={p.multi_processor_count} L2={getattr(p, 'L2_cache_size', 0) >> 20}MB "
             f"torch {torch.__version__} triton {triton.__version__} hpc={_HAS_HPC}"]
    probe = []
    for name in ("deep_gemm", "flashinfer", "cutlass", "sgl_kernel"):
        try:
            mod = __import__(name)
            probe.append(f"{name}:{getattr(mod, '__version__', 'ok')}")
        except Exception as e:  # noqa: BLE001
            probe.append(f"{name}:no({type(e).__name__})")
    for name, sub in (("deep_gemm", None), ("flashinfer", "gemm")):
        try:
            mod = __import__(name)
            if sub:
                mod = getattr(mod, sub)
            probe.append(f"{name}{'.' + sub if sub else ''}*bf16*=" + ",".join(
                nm for nm in dir(mod) if "bf16" in nm.lower())[:160])
        except Exception as e:  # noqa: BLE001
            probe.append(f"{name}{'.' + sub if sub else ''}*bf16*:no({type(e).__name__})")
    lines.append("[imports] " + " ".join(probe))
    tiny = torch.zeros(1, device=dev)
    cal = [f"empty={_graph_time(lambda: tiny.add_(1), flush, 15):.2f}"]
    for name, n in (("unpooler", 1024), ("o", 8192), ("qkv_gate", 2304), ("pooler", 4096)):
        w = weights[name][:n]
        cal.append(f"sum({w.numel() * w.element_size() / 1e6:.1f}MB)={_graph_time(lambda: w.sum(), flush, 15):.2f}")
    lines.append("[cal] " + " ".join(cal))
    if _WS is not None:
        occ = []
        for mins in (WS_ONE_PER_SM, 64 * 1024):
            row = []
            for s in (2, 4, 6, 7, 8, 16):
                row.append(f"S{s}:{_WS.ws_max_clusters(16, 1, 16, 16 * 128, 8192, 1, 8, 4, 2, s, 1, mins)}")
            occ.append(f"smem{mins >> 10}K " + " ".join(row))
        lines.append("[occ] max active clusters " + " | ".join(occ))
    print("\n".join(lines), flush=True)


def _tune(state, weights, t_start):
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    _diagnostics(weights, flush)
    table, lines, bad = {}, [], []
    gen = torch.Generator(device=dev).manual_seed(1234)
    for layer in ("router", "qkv_gate", "unpooler", "pooler", "o"):
        n_full, k = weights[layer].shape
        for m in M_BUCKETS:
            n = _n_for(layer, m, n_full)
            x = _synthetic_x(m, k, gen, dev)
            ref = x.double() @ weights[layer][:n].double().T
            tol = 2e-5 if layer == "router" else 5e-3
            inc = TUNED_V2.get((layer, m), _default_choice(layer, m))
            res = []
            for choice in _candidates(layer, m, n, k):
                if choice[0] == "ws" and time.time() - t_start > TUNE_BUDGET_S:
                    bad.append(f"BUDGET {layer} m{m}")
                    break
                try:
                    if choice[0] == "ws" and not _ws_fits(choice[1], m, n, k, layer == "router"):
                        bad.append(f"OCC {layer} m{m} {_fmt(choice)} {_ws_clusters(choice[1], m, n, k, layer == 'router')}")
                        continue
                    out = _run(choice, layer, x, n, state)
                    torch.cuda.synchronize()
                    err = float((out.double() - ref).norm() / ref.norm())
                    if not err < tol or not bool(torch.isfinite(out).all()):
                        bad.append(f"BAD {layer} m{m} {_fmt(choice)} err={err:.1e}")
                        continue
                    res.append([_graph_time(lambda: _run(choice, layer, x, n, state), flush, 7), choice])
                except Exception as e:  # noqa: BLE001
                    bad.append(f"ERR {layer} m{m} {_fmt(choice)} {type(e).__name__}: {str(e)[:50]}")
                    torch.cuda.synchronize()
            res.sort(key=lambda r: r[0])
            pairs = {}
            for t, c in res:
                if c[0] == "ws":
                    key = f"{c[1][1]}x{c[1][2]}"
                    pairs.setdefault(key, (t, c))
            # re-time the leaders and the incumbent with more replays
            top = res[:4] + [r for r in res[4:] if r[1] == inc]
            for r in top:
                r[0] = _graph_time(lambda: _run(r[1], layer, x, n, state), flush, 25)
            top.sort(key=lambda r: r[0])
            t_inc = next((t for t, c in top if c == inc), float("nan"))
            win = top[0][1] if top else inc
            if win != inc and not (top[0][0] < t_inc - 0.1):
                win = inc
            table[(layer, m)] = win
            lines.append(f"{layer} m{m} inc={t_inc:.2f} n={len(res)} | "
                         + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]))
            if pairs:
                lines.append("  pairs " + " ".join(f"{k}:{t:.2f}{_fmt(c)[len(k) + 1:]}" for k, (t, c) in
                                                   sorted(pairs.items(), key=lambda kv: kv[1][0])[:8]))
    del flush
    print(f"[tune] {time.time() - t_start:.1f}s since prepare start")
    print("\n".join(lines), flush=True)
    print(f"[tune] {len(bad)} rejected: " + " | ".join(bad[:12])[:1500], flush=True)
    return table



HARVEST_SHAPES = [(l, m) for l in ("router", "qkv_gate", "unpooler", "pooler", "o") for m in (1, 8, 16, 32)]
HARVEST_MARGIN = 0.15


def _harvest_cands(layer, m, n, k, inc):
    """wstream with 8/4 LDGSTS producer warps or the TMA producer, every (BN,S) pair of one wave; router:
    the incumbent atomic kernel with memset zeroing."""
    hilo = layer == "router"
    out = []
    if inc[0] == "skinny" and inc[1][7] and _WS is not None:
        out.append(("skinny_ms", inc[1]))
    if _WS is None:
        return out
    mt = _ws_mt(m)
    nkb = k // 16
    for bn, s, mins in _ws_pairs(n, 1):
        rb = bn // 16
        cap = WS_SMEM_MAX if mins else WS_ONE_PER_SM - 8192
        for kbs in (4, 8):
            need = -(-(-(-nkb // s)) // kbs)
            wk = max(1, min(8 // rb, kbs))
            fls = [0x31, 0x21] + ([9 if m > 8 else 1] if kbs == 8 else [])
            for fl in fls:
                fl |= 1
                npw = 1 << ((fl >> 4) & 3) if (fl >> 4) & 3 else 1
                if npw + rb * wk > 32:
                    continue
                nst = _ws_depth((mt, bn, s, kbs, 0, wk, fl, mins), m, k, hilo, need, cap)
                if nst is not None:
                    out.append(("ws", (mt, bn, s, kbs, nst, wk, fl, mins)))
    return out


def _harvest(state, weights, table, t_start):
    dev = weights["router"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    _diagnostics(weights, flush)
    gen = torch.Generator(device=dev).manual_seed(4321)
    lines, bad = [], []
    for layer, m in HARVEST_SHAPES:
        if (layer, m) not in table:
            continue
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, dev)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res = []
        for choice in [inc] + _harvest_cands(layer, m, n, k, inc):
            if choice[0] == "ws" and time.time() - t_start > TUNE_BUDGET_S:
                bad.append(f"BUDGET {layer} m{m}")
                break
            try:
                if choice[0] == "ws" and not _ws_fits(choice[1], m, n, k, layer == "router"):
                    bad.append(f"OCC {layer} m{m} {_fmt(choice)}")
                    continue
                out = _run(choice, layer, x, n, state)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
                if not err < tol or not bool(torch.isfinite(out).all()):
                    bad.append(f"BAD {layer} m{m} {_fmt(choice)} err={err:.1e}")
                    continue
                res.append([_graph_time(lambda: _run(choice, layer, x, n, state), flush, 7), choice])
            except Exception as e:  # noqa: BLE001
                bad.append(f"ERR {layer} m{m} {_fmt(choice)} {type(e).__name__}: {str(e)[:50]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        pairs = {}
        for t, c in res:
            if c[0] == "ws":
                pc = (c[1][6] >> 4) & 3
                key = f"{c[1][1]}x{c[1][2]}/{'g%d' % (1 << pc) if pc else 'tma'}"
                pairs.setdefault(key, (t, c))
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda: _run(r[1], layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - HARVEST_MARGIN):
            win = inc
        table[(layer, m)] = win
        lines.append(f"{layer} m{m} inc={t_inc:.2f} n={len(res)} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]))
        if pairs:
            lines.append("  pairs " + " ".join(f"{kk}:{t:.2f}" for kk, (t, c) in
                                               sorted(pairs.items(), key=lambda kv: kv[1][0])[:10]))
    del flush
    print(f"[harvest] {time.time() - t_start:.1f}s since prepare start")
    print("\n".join(lines), flush=True)
    nocc = sum(b.startswith("OCC") for b in bad)
    print(f"[harvest] {len(bad)} rejected (+{nocc} OCC): "
          + " | ".join(b for b in bad if not b.startswith("OCC"))[:600], flush=True)
    return table


# ================================================================ API

def _set_smem_caps():
    global WS_SMEM_MAX, WS_ONE_PER_SM
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    WS_SMEM_MAX = int(getattr(p, "shared_memory_per_block_optin", WS_SMEM_MAX))
    per_sm = int(getattr(p, "shared_memory_per_multiprocessor", 2 * WS_ONE_PER_SM - 8192))
    WS_ONE_PER_SM = min(per_sm // 2 + 4096, WS_SMEM_MAX)


def _try_choice(choice, layer, x, n, state):
    """Run `choice` once at this shape (compiles and warms it). Returns the variant this GPU runs, or None:
    a wstream config needs every cluster co-resident (the die's GPC layout decides) and enough smem;
    a Triton config steps its pipeline down on smaller-smem GPUs."""
    m = x.shape[0]
    while True:
        try:
            if choice[0] == "ws" and not (_ws_ok(m, n, x.shape[1], choice[1], layer == "router")
                                          and _ws_fits(choice[1], m, n, x.shape[1], layer == "router")):
                raise RuntimeError("ws config does not fit this GPU")
            _run(choice, layer, x, n, state)
            torch.cuda.synchronize()
            return choice
        except triton.runtime.errors.OutOfResources:
            if choice[0] == "skinny" and choice[1][5] > 2:
                c = choice[1]
                choice = ("skinny", c[:5] + (c[5] - 1,) + c[6:])
                continue
            return None
        except (RuntimeError, KeyError, AttributeError):
            return None


def prepare(weights):
    t_start = time.time()
    _set_smem_caps()
    state: dict[str, Any] = {name: w.contiguous() for name, w in weights.items()}
    router = weights["router"]
    dev = router.device
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi"] = hi.contiguous()
    state["router_lo"] = lo.contiguous()
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    if _HAS_HPC:
        state["router_w_high"] = hi.contiguous()
        state["router_w_low"] = ((router - hi.float()) / HPC_SCALE).to(torch.bfloat16).contiguous()
        state["router_scale"] = float(HPC_SCALE)
        state["router_split_flag"] = _hpc.get_gemm_bf16xfp32_workspace(router.shape[0])
    state["ws"] = torch.empty(WS_BYTES // 4, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(N_COUNTERS, dtype=torch.int32, device=dev)
    state["zb"] = torch.zeros(8192, dtype=torch.bfloat16, device=dev)
    frozen = {k: (list(v) if isinstance(v, list) else [v]) for k, v in TUNED_WS.items()}
    need_t = {l for (l, _), v in list(TUNED_V2.items()) + [(k, c) for k, vs in frozen.items() for c in vs]
              if v[0] == "cublas_t"}
    names = [l for l in weights if l != "router"] if TUNE else sorted(need_t)
    state["wt"] = {l: weights[l].t().contiguous() for l in names}
    uses_ws = TUNE or HARVEST or any(c[0] in ("ws", "skinny_ms") for vs in frozen.values() for c in vs)
    if uses_ws:  # the CUDA module is only compiled (and W only prepacked) when some table entry can use it
        _ws_build()
    if _WS is not None:
        state["wp"] = {name: _ws_pack(w) for name, w in weights.items() if name != "router"}
        state["wp"]["router"] = torch.stack([_ws_pack(hi), _ws_pack(lo)], dim=2).contiguous()
    if TUNE:
        prefs = {k: [c] for k, c in _tune(state, weights, t_start).items()}
    else:
        prefs = {k: [c] for k, c in TUNED_V2.items()}
        for k, vs in frozen.items():
            prefs[k] = vs + prefs.get(k, [])
    # warm every chosen kernel at every bucket so nothing compiles during capture. Each shape walks its
    # preference list (frozen winner, runners-up, incumbent, default) and keeps the first choice this GPU can
    # run (_try_choice) and that passes the precision guard (_prec_bad_ms) on at least one m of the bucket.
    table, prec_alt, prec_log = {}, {}, []
    for (layer, m), plist in prefs.items():
        x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
        n = _n_for(layer, m, weights[layer].shape[0])
        chain = plist + [TUNED_V2.get((layer, m), _default_choice(layer, m)), _default_choice(layer, m)]
        chosen, bad = None, []
        for i, choice in enumerate(chain):
            c = _try_choice(choice, layer, x, n, state)
            if c is None:
                continue
            if c[0] in PREC_GUARD:
                bad, lo, ec, eb = _prec_bad_ms(c, layer, m, state, weights)
                prec_log.append(f"{layer[:3]}{m}:{c[0]} m{lo}-{m} err<={ec:.1e} (F.linear<={eb:.1e}) bad {len(bad)}")
                if len(bad) == m - lo + 1:
                    bad = []
                    continue
            chosen = c
            break
        table[(layer, m)] = chosen if chosen is not None else _default_choice(layer, m)
        if bad:  # the next non-guarded choice serves the m where this cuBLAS(Lt) path is less precise
            rest = [c for c in chain[i + 1:] if c[0] not in PREC_GUARD]
            alt = next((a for a in (_try_choice(c, layer, x, n, state) for c in rest) if a is not None),
                       _default_choice(layer, m))
            _try_choice(alt, layer, x[:bad[0]], _n_for(layer, bad[0], weights[layer].shape[0]), state)
            prec_alt[(layer, m)] = (frozenset(bad), alt)
            prec_log[-1] += f" -> {_fmt(alt)} at m {bad[0]}..{bad[-1]}"
    if HARVEST and not TUNE:
        table = _harvest(state, weights, table, t_start)
        prec_alt = {k: v for k, v in prec_alt.items() if table[k][0] in PREC_GUARD}
    state["table"] = table
    state["prec_alt"] = prec_alt
    state["slots"] = _split_slots(state)
    keep = {l for (l, _), c in table.items() if c[0] == "cublas_t"}
    state["wt"] = {l: w for l, w in state.get("wt", {}).items() if l in keep}
    torch.cuda.synchronize()
    print("[table] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(table.items())), flush=True)
    print("[prec] " + "; ".join(prec_log), flush=True)
    if "_post_prepare" in globals():
        _post_prepare(state, weights, t_start)
    if LAB and "_lab_main" in globals():
        try:
            _lab_main(state, weights, t_start)
        except Exception as e:  # noqa: BLE001
            print(f"LAB FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
    print(f"[prepare] {time.time() - t_start:.1f}s", flush=True)
    return state


def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer, n = cfg["layer"], cfg["n"]
    m = x.shape[0]
    bucket = next((b for b in M_BUCKETS if m <= b), None)
    choice = state["table"].get((layer, bucket)) if bucket is not None else None
    alt = state["prec_alt"].get((layer, bucket))
    if alt is not None and m in alt[0]:  # this cuBLAS(Lt) path is less precise than F.linear at this m
        choice = alt[1]
    slot = state["slots"].get((layer, bucket, choice))
    if choice is None:
        choice = _default_choice(layer, m)
    elif choice[0] in ("skinny", "skinny_ms") and not _skinny_ok(m, n, x.shape[1], choice[1], slot):
        choice = _default_choice(layer, m)
    elif choice[0] == "ws" and not (x.is_contiguous() and x.data_ptr() % 16 == 0
                                    and _ws_ok(m, n, x.shape[1], choice[1], layer == "router")):
        choice = TUNED_V2.get((layer, bucket), _default_choice(layer, m))
        slot = None
    return _run(choice, layer, x, n, state, slot)


# ======== appended: table_a.py
# ================================================================ r2: router Triton re-tiles adopted in check 126c2749871c45e4 (in-run sweep)
# rou128 T64/64/128/s16 11.87 vs 12.26 (T64/128/64/s33); rou256 T64/64/128/s8 13.70 vs 14.24 (T64/128/64/s16): us ev, same run.
TUNED_V2.update({
    ('router', 128): ('skinny', (64, 64, 128, 16, 4, 4, 1, 1)),
    ('router', 256): ('skinny', (64, 64, 128, 8, 4, 4, 1, 1)),
})


# ======== appended: lsk2.py

# ================================================================ lsk: lean skinny GEMM (CUDA via load_inline)
# out[m, n] = x[m, :] . W[n, :] for m <= 32 (one token tile of MT = 8*NB per CTA row of the grid).
#  * W is prepacked once (a lossless permutation) into mma.m16n8k16 A fragments with K permuted inside every
#    64-wide chunk so that each lane's B fragment (x) is 32 contiguous bytes of x in its natural [m, K] layout:
#    logical k16 block i (0..3), fragment column q = 2t+e (e<2) -> physical k = 16t + 4i + e, q = 2t+8+e -> 16t+4i+2+e.
#    So W fragments AND x fragments go global -> registers directly (ld.global.nc v4): no smem staging, no
#    producer warp, no mbarrier ring. 8 warps per CTA split the CTA's K range (interleaved 64-wide chunks), each
#    keeping D chunks of loads in flight; partial tiles are summed in smem; S > 1 adds a thread-block cluster
#    split-K whose partials are pushed to rank 0 over DSMEM behind one cluster barrier (fixed rank order).
#  * HILO (router): BF16 hi and lo fragments, two MMAs into one FP32 accumulator, FP32 output.
_LSK_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace lsk {

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

constexpr int WK = 8;  // warps per CTA, all splitting K

template <int NB, int RBW, int D, bool HILO, int MINB>
__global__ void __launch_bounds__(WK * 32, MINB)
lsk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
           int M, int N, int K, int S, int evict) {
  constexpr int MT = NB * 8;
  constexpr int FR = HILO ? 2 : 1;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  constexpr int CHU = 4 * FR * 32;  // uint4 per (row block, 64-wide chunk)
  extern __shared__ float smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = blockIdx.x / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  const uint4* wb = wp + (size_t)tile * RBW * NCH * CHU + lane;
  const uint4* xr[NB];
  bool xv[NB];
#pragma unroll
  for (int j = 0; j < NB; ++j) {
    const int row = m0 + 8 * j + g;
    xv[j] = row < M;
    xr[j] = reinterpret_cast<const uint4*>(x + (size_t)(xv[j] ? row : 0) * K + 16 * t);
  }
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;

  uint4 wa[D][RBW][4 * FR];
  uint4 xb[D][NB][2];
  auto load = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 4 * FR; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      if (xv[j]) {
        xb[d][j][0] = ldg_x(xr[j] + c * 8);
        xb[d][j][1] = ldg_x(xr[j] + c * 8 + 1);
      } else {
        xb[d][j][0] = make_uint4(0, 0, 0, 0);
        xb[d][j][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto compute = [&](int d) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < NB; ++j) {
        const uint4& xx = xb[d][j][i >> 1];
        const uint32_t b0 = (i & 1) ? xx.z : xx.x, b1 = (i & 1) ? xx.w : xx.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) {
          mma16816(acc[r][j], wa[d][r][i * FR], b0, b1);
          if constexpr (HILO) mma16816(acc[r][j], wa[d][r][i * FR + 1], b0, b1);
        }
      }
  };
  const int c0 = c_lo + warp;
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) load(d, c0 + d * WK);
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (j0 + d + D < nj) load(d, c0 + (j0 + d + D) * WK);
      }
    }
  }

  // ---- epilogue: per-warp partials -> smem [warp][tok][n], summed over warps (fixed order)
  float* red = smem;
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* p = red + (warp * MT + tk) * BN + na;
      p[0] = acc[r][j][0];
      p[BN] = acc[r][j][1];
      p[8] = acc[r][j][2];
      p[BN + 8] = acc[r][j][3];
    }
  __syncthreads();
  float* rbuf = smem + WK * E;
  const size_t obase = (size_t)m0 * N + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = red[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += red[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if (S == 1) {
      if (m0 + tok < M) {
        if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
        else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
      }
    } else {
      uint32_t loc = (uint32_t)__cvta_generic_to_shared(rbuf + rank * E + q), rem;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(loc), "r"(0));
      asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rem), "f"(v) : "memory");
    }
  }
  if (S > 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (rank == 0) {
      for (int q = threadIdx.x; q < E; q += WK * 32) {
        float v = rbuf[q];
        for (int s = 1; s < S; ++s) v += rbuf[s * E + q];
        const int tok = q / BN, nl = q - tok * BN;
        if (m0 + tok < M) {
          if constexpr (HILO) reinterpret_cast<float*>(out)[obase + (size_t)tok * N + nl] = v;
          else reinterpret_cast<__nv_bfloat16*>(out)[obase + (size_t)tok * N + nl] = __float2bfloat16_rn(v);
        }
      }
    }
  }
}

template <int NB, int RBW, int D, bool HILO, int MINB>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int S, int evict, int minsmem,
           cudaStream_t stream) {
  constexpr int E = NB * 8 * RBW * 16;
  int smem = (WK + (S > 1 ? S : 0)) * E * 4;
  if (smem < minsmem) smem = minsmem;
  auto kern = lsk_kernel<NB, RBW, D, HILO, MINB>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(N / (RBW * 16) * S), (unsigned)((M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = S > 1 ? 1 : 0;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, S, evict);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace lsk

// variant id -> (NB, RBW, D, HILO, MINB: min CTAs per SM in __launch_bounds__, i.e. the register cap)
#define LSK_VARIANTS(X) \
  X(0, 1, 1, 2, false, 2) X(1, 1, 1, 4, false, 2) X(2, 1, 2, 2, false, 2) X(3, 2, 1, 2, false, 2) \
  X(4, 2, 2, 2, false, 2) X(5, 4, 1, 1, false, 2) X(6, 4, 1, 2, false, 2) X(7, 2, 1, 4, false, 2) \
  X(8, 4, 2, 1, false, 2) X(9, 4, 2, 2, false, 1) X(15, 4, 4, 1, false, 1) X(16, 2, 4, 1, false, 2) \
  X(17, 2, 2, 4, false, 1) \
  X(10, 1, 1, 2, true, 2) X(12, 2, 1, 2, true, 2) X(13, 4, 1, 1, true, 2) X(14, 2, 1, 1, true, 2) \
  X(11, 4, 2, 1, true, 1) X(18, 2, 2, 1, true, 2)

int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream) {
#define X(VID, NB_, RBW_, D_, HL_, MB_) \
  if (var == VID) return lsk::launch<NB_, RBW_, D_, HL_, MB_>((const void*)wp, (const void*)x, (void*)out, (int)M, (int)N, \
                                                   (int)K, (int)S, (int)evict, (int)minsmem, (cudaStream_t)stream);
  LSK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra) {
  // CTAs per SM (S == 1) or max co-resident clusters (S > 1) at this variant's smem
#define X(VID, NB_, RBW_, D_, HL_, MB_)                                                              \
  if (var == VID) {                                                                                  \
    constexpr int E = NB_ * 8 * RBW_ * 16;                                                            \
    int smem = (lsk::WK + (S > 1 ? (int)S : 0)) * E * 4;                                            \
    if (smem < smem_extra) smem = (int)smem_extra;                                                  \
    auto kern = lsk::lsk_kernel<NB_, RBW_, D_, HL_, MB_>;                                                    \
    if (smem > 48 * 1024 && cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) { \
      cudaGetLastError(); return -1; }                                                              \
    if (S == 1) {                                                                                   \
      int nb_ = 0;                                                                                  \
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, lsk::WK * 32, smem) != cudaSuccess) { \
        cudaGetLastError(); return -2; }                                                            \
      return nb_;                                                                                   \
    }                                                                                               \
    cudaLaunchConfig_t cfg = {};                                                                    \
    cudaLaunchAttribute at[1];                                                                      \
    cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);                                                   \
    cfg.blockDim = dim3(lsk::WK * 32, 1, 1);                                                        \
    cfg.dynamicSmemBytes = (size_t)smem;                                                            \
    at[0].id = cudaLaunchAttributeClusterDimension;                                                 \
    at[0].val.clusterDim.x = (unsigned)S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;   \
    cfg.attrs = at; cfg.numAttrs = 1;                                                               \
    int n = 0;                                                                                      \
    if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -3; } \
    return n;                                                                                       \
  }
  LSK_VARIANTS(X)
#undef X
  return -1000;
}
"""
_LSK_CPP = """
int64_t lsk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t S,
                   int64_t evict, int64_t minsmem, int64_t stream);
int64_t lsk_occupancy(int64_t var, int64_t S, int64_t smem_extra);
"""
# variant id -> (NB, RBW, D, HILO); keep in sync with LSK_VARIANTS above
LSK_VARS = {0: (1, 1, 2, False), 1: (1, 1, 4, False), 2: (1, 2, 2, False), 3: (2, 1, 2, False), 4: (2, 2, 2, False),
            5: (4, 1, 1, False), 6: (4, 1, 2, False), 7: (2, 1, 4, False),
            8: (4, 2, 1, False), 9: (4, 2, 2, False), 15: (4, 4, 1, False), 16: (2, 4, 1, False), 17: (2, 2, 4, False),
            10: (1, 1, 2, True), 12: (2, 1, 2, True), 13: (4, 1, 1, True), 14: (2, 1, 1, True),
            11: (4, 2, 1, True), 18: (2, 2, 1, True)}
LSK_MAX_ROWS = 2  # CTA rows of MT = 8*NB tokens (grid.y); W is re-read from L2 by the second row
_LSK = None
_LSK_ERR = ""


def _lsk_build():
    global _LSK, _LSK_ERR
    if _LSK is not None or _LSK_ERR:
        return _LSK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_LSK_SRC + _LSK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_lsk_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _LSK = load_inline("okc_lsk", _LSK_CPP, cuda_sources=_LSK_SRC, functions=["lsk_launch", "lsk_occupancy"],
                           extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                           build_directory=bdir, verbose=False)
        print(f"[lsk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _LSK = None
        _LSK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[lsk] BUILD FAILED after {time.time() - t0:.1f}s: {_LSK_ERR}", flush=True)
    return _LSK


def _lsk_pack(w):
    """[N, K] bf16 -> [N/16, K/64, 4, 32, 8] (row block, chunk, k16 block i, lane, a0..a7) with the in-chunk K
    permutation physical k = 16t + 4i + 2p + e for fragment column 2t + 8p + e (a lossless permutation)."""
    n, k = w.shape
    v = w.contiguous().view(n // 16, 2, 8, k // 64, 4, 4, 2, 2)  # rb, h, g, c, t, i, p, e
    return v.permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def _lsk_pack_hilo(hi, lo):
    """router: hi and lo fragments interleaved per (row block, chunk, i): [N/16, K/64, 4, 2, 32, 8]."""
    return torch.stack([_lsk_pack(hi), _lsk_pack(lo)], dim=3).contiguous()


# lsk cfg = (var, S, evict, minsmem)
def _lsk_mt(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _lsk_ok(m, n, k, cfg, hilo):
    var, s, ev, mins = cfg
    if _LSK is None or var not in LSK_VARS:
        return False
    nb, rbw, d, hl = LSK_VARS[var]
    return (hl == hilo and m <= LSK_MAX_ROWS * nb * 8 and n % (rbw * 16) == 0 and k % 64 == 0
            and 1 <= s <= min(8, k // 64))


def _lsk_run(cfg, x, wp, n, hilo):
    var, s, ev, mins = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float32 if hilo else torch.bfloat16, device=x.device)
    err = _LSK.lsk_launch(var, wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, s, ev, mins,
                          torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"lsk_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


# ======== appended: lsk_sweep2.py
# ================================================================ lsk dispatch, frozen table + narrow in-prepare sweep (r2 check C)
LSK_TUNE = False
LSK_MARGIN = 0.15  # an lsk config must beat the incumbent by this much (us, same-run graph replay)
LSK_ONE_PER_SM = 116 * 1024
LSK_BUDGET_S = 120.0
# frozen winners of check 126c2749871c45e4 (in-run sweep, cold L2 graph replay): (layer, bucket) -> ("lsk", (var, S, evict, minsmem))
LSK_TABLE: dict = {
    ('o', 1): ('lsk', (0, 1, 1, 0)),
    ('pooler', 1): ('lsk', (0, 2, 1, 0)),
    ('pooler', 8): ('lsk', (1, 1, 1, 0)),
    ('pooler', 16): ('lsk', (4, 2, 1, 0)),
    ('qkv_gate', 1): ('lsk', (0, 2, 0, 0)),
    ('qkv_gate', 8): ('lsk', (0, 2, 1, 0)),
    ('qkv_gate', 16): ('lsk', (4, 2, 0, 0)),
    ('router', 1): ('lsk', (10, 8, 0, 0)),
    ('router', 8): ('lsk', (10, 8, 1, 0)),
    ('router', 16): ('lsk', (12, 8, 1, 0)),
    ('router', 32): ('lsk', (13, 8, 1, 0)),
    ('unpooler', 1): ('lsk', (0, 4, 0, 0)),
    ('unpooler', 8): ('lsk', (0, 4, 1, 0)),
}
# m=32 / m=16 shapes: new variants (RBW 2/4 at NB=4: more W rows per x fragment) and 2 CTA rows of NB/2
LSK_SHAPES = [("qkv_gate", 32), ("pooler", 32), ("router", 32), ("o", 32), ("unpooler", 32),
              ("qkv_gate", 16), ("pooler", 16), ("router", 16), ("o", 16), ("o", 8), ("unpooler", 16)]


_run_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lsk":
        m, k = x.shape
        if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _lsk_ok(m, n, k, choice[1], layer == "router")):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _lsk_run(choice[1], x, state["lp"][layer], n, layer == "router")
    return _run_base(choice, layer, x, n, state, slot)


def _lsk_fmt(c):
    var, s, ev, mins = c[1]
    nb, rbw, d, hl = LSK_VARS[var]
    return f"L{var}:{rbw * 16}x{s}d{d}{'e' if ev else ''}{'P' if mins else ''}"


_fmt_base = _fmt


def _fmt(c):
    return _lsk_fmt(c) if c[0] == "lsk" else _fmt_base(c)


def _lsk_cands(layer, m, n, k):
    hilo = layer == "router"
    nb_one = 1 if m <= 8 else 2 if m <= 16 else 4
    out = []
    for var, (vnb, rbw, d, hl) in LSK_VARS.items():
        if hl != hilo or vnb not in (nb_one, nb_one // 2):
            continue
        rows = -(-m // (vnb * 8))
        tiles = n // (rbw * 16)
        for s in (1, 2, 4, 8):
            ctas = tiles * s * rows
            if ctas < 60 or ctas > 640 or s > k // 64 // 4:
                continue
            for mins in ((0, LSK_ONE_PER_SM) if ctas <= NUM_SMS else (0,)):
                occ = _LSK.lsk_occupancy(var, s, mins)
                if s > 1 and occ < tiles * rows:
                    continue  # clusters would not all be co-resident on this die
                if s == 1 and occ < 1:
                    continue
                for ev in (1, 0):
                    out.append(("lsk", (var, s, ev, mins)))
    return out


def _lsk_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=weights["router"].device).manual_seed(2468)
    lines, table = [], state["table"]
    for layer, m in LSK_SHAPES:
        if time.time() - t_start > LSK_BUDGET_S:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad = [], 0
        cands = [inc] + [c for c in _lsk_cands(layer, m, n, k) if c != inc]
        for choice in cands:
            try:
                out = _run(choice, layer, x, n, state)
                torch.cuda.synchronize()
                err = float((out.double() - ref).norm() / ref.norm())
                if not err < tol or not bool(torch.isfinite(out).all()):
                    bad += 1
                    continue
                res.append([_graph_time(lambda: _run(choice, layer, x, n, state), flush, 7), choice])
            except Exception as e:  # noqa: BLE001
                bad += 1
                lines.append(f"  ERR {layer} m{m} {_fmt(choice)} {type(e).__name__}: {str(e)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda: _run(r[1], layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - LSK_MARGIN):
            win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # lsk accumulates in FP32 and reduces in FP32
        lines.append(f"LSK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}")
    print("\n".join(lines), flush=True)


def _lsk_post(state, weights, t_start):
    if not (LSK_TUNE or LSK_TABLE):
        return
    _set_smem_caps()
    global LSK_ONE_PER_SM
    LSK_ONE_PER_SM = WS_ONE_PER_SM
    if _lsk_build() is None:
        return
    hi, lo = state["router_hi"], state["router_lo"]
    state["lp"] = {l: _lsk_pack(weights[l]) for l in ("qkv_gate", "o", "pooler", "unpooler")}
    state["lp"]["router"] = _lsk_pack_hilo(hi, lo)
    dev = weights["router"].device
    for key, c in LSK_TABLE.items():  # frozen entries first (each verified to run and co-schedule on this die)
        layer, m = key
        if c[1][3]:  # minsmem flag: pad to one CTA per SM on this GPU
            c = ("lsk", c[1][:3] + (LSK_ONE_PER_SM,))
        n = _n_for(layer, m, weights[layer].shape[0])
        x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
        try:
            if not _lsk_ok(m, n, x.shape[1], c[1], layer == "router"):
                continue
            var, s, ev, mins = c[1]
            rows = -(-m // (LSK_VARS[var][0] * 8))
            if s > 1 and _LSK.lsk_occupancy(var, s, mins) < rows * n // (LSK_VARS[var][1] * 16):
                continue  # this die cannot co-schedule every cluster: keep the incumbent
            _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            state["table"][key] = c
            state["prec_alt"].pop(key, None)
        except Exception:  # noqa: BLE001
            torch.cuda.synchronize()
    if LSK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        _lsk_sweep(state, weights, t_start, flush)
        del flush
    if not any(c[0] == "lsk" for c in state["table"].values()):
        state.pop("lp", None)
    else:  # drop packed copies no table entry uses
        used = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in used}
    torch.cuda.synchronize()


# ======== appended: fold.py
# ================================================================ r2 fold: per-shape library winners
# From the in-prepare battery of check ca88fb481a864e6f (same-run graph replay, cold L2, us incl. empty graph):
#   unpooler-1024 m1/m8: flashinfer tinygemm_bf16 (TRT-LLM tinygemm2: 64 CTAs x 16 rows, 16-stage TMA ring, no
#   split-K) 9.28 vs Triton split-K 10.53 / 10.37; unpooler m16/m32: cuBLAS on W^T 21.63 / 21.82 vs 22.72 / 22.43;
#   pooler m32: addmm (zero bias, cuBLASLt epilogue path) 23.58 vs 24.19. Same BF16 math with FP32 accumulation; every
#   m of each bucket is checked against F.linear in prepare (PREC_GUARD) and falls back where it is less precise.
_TG = None


def _tg_fn():
    global _TG
    if _TG is None:
        try:
            from flashinfer.gemm import tinygemm_bf16 as f

            _TG = f
        except Exception as e:  # noqa: BLE001
            _TG = False
            print(f"[tg] unavailable: {type(e).__name__}: {str(e)[:120]}", flush=True)
    return _TG or None


_run_fold_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tg":
        f = _tg_fn()
        if f is None or layer == "router":
            raise RuntimeError("tinygemm_bf16 unavailable")
        m, k = x.shape
        if not (x.is_contiguous() and k % 64 == 0 and n % 16 == 0 and m <= 8):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_fold_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        try:
            f(x, state[layer][:n], out)
        except Exception as e:  # noqa: BLE001  (prepare's _try_choice then keeps the next choice)
            raise RuntimeError(f"tinygemm_bf16: {type(e).__name__}: {str(e)[:120]}") from e
        return out
    return _run_fold_base(choice, layer, x, n, state, slot)


PREC_GUARD = PREC_GUARD + ("tg",)
TUNED_WS.update({
    ('unpooler', 1): [('tg',)],
    ('unpooler', 8): [('tg',)],
    ('unpooler', 16): [('cublas_t',)],
    ('unpooler', 32): [('cublas_t',)],
    ('pooler', 32): [('addmm',)],
})


# ======== appended: sk.py
# ================================================================ sk: one-kernel split-K / stream-K skinny GEMM (r2)
# Same swap-AB tiles as _skinny_kernel (W rows on the MMA M side, tokens on N, BF16 in, FP32 accumulate), but
#  * 1-D grid of G CTAs; CTA p owns k-block units [p*T/G, (p+1)*T/G) of T = tiles * nkb. G = tiles * SPLIT is plain
#    split-K (each CTA inside one tile); STREAM=True allows any G (stream-K: a CTA may finish one tile and start the
#    next, e.g. exactly 132 CTAs for qkv's 36 tiles).
#  * MODE 0 (split-K only): partial tiles go to a workspace slot per split; the CTA completing the tile's k-block count
#    sums ALL slots with independent loads (static_range, one L2 round trip instead of SPLIT dependent ones), fixed
#    order -> deterministic; no atomics on the output, no memset kernel (the router needs no zero-filled output).
#  * MODE 1: FP32 atomics into a zeroed workspace tile; the completing CTA copies the tile out and re-zeroes it (and its
#    counter), so the workspace is zero again after every call: one kernel, no memset node.
# A CTA that owns a whole tile stores directly. Counters count k-blocks, so stream-K's uneven pieces work unchanged.
# cfg = (BN, BM, BK, G_or_split, nw, ns, evict, mode, stream)  [stream=0: 4th field is SPLIT; 1: it is G]
SK_TUNE = False
SK_MARGIN = 0.15  # us (same-run graph replay, cold L2) an sk config must beat the incumbent by
SK_BUDGET_S = 250.0
SK_TABLE: dict = {}  # frozen winners: (layer, bucket) -> ("sk", cfg)


@triton.jit
def _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
              stride_xm, stride_wn, stride_om,
              BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
              EVICT: tl.constexpr, MODE: tl.constexpr, SPLIT: tl.constexpr):
    tile = u // nkb
    kb_lo = u - tile * nkb
    kb_hi = tl.minimum(u_end - tile * nkb, nkb)
    pid_m = tile // ntn
    pid_n = tile - pid_m * ntn
    offs_nl = tl.arange(0, BLOCK_N)
    offs_ml = tl.arange(0, BLOCK_M)
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + offs_nl
    offs_m = pid_m * BLOCK_M + offs_ml
    k0 = kb_lo * BLOCK_K
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    w2_ptrs = w2_ptr + offs_n[:, None] * stride_wn + (k0 + offs_k)[None, :]
    x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k0 + offs_k)[:, None]
    m_mask = offs_m[None, :] < M
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
    for _ in range(kb_lo, kb_hi):
        xt = tl.load(x_ptrs, mask=m_mask, other=0.0)
        if EVICT:
            w = tl.load(w_ptrs, eviction_policy="evict_first")
        else:
            w = tl.load(w_ptrs)
        acc = tl.dot(w, xt, acc)
        if HILO:
            if EVICT:
                w2 = tl.load(w2_ptrs, eviction_policy="evict_first")
            else:
                w2 = tl.load(w2_ptrs)
            acc = tl.dot(w2, xt, acc)
            w2_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
        x_ptrs += BLOCK_K
    out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
    nmine = kb_hi - kb_lo
    E: tl.constexpr = BLOCK_N * BLOCK_M
    idx = offs_nl[:, None] * BLOCK_M + offs_ml[None, :]
    if nmine == nkb:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)
    else:
        if MODE == 1:
            base = ws_ptr + tile * E
            tl.atomic_add(base + idx, acc, mask=m_mask, sem="relaxed", scope="gpu")
        else:
            base = ws_ptr + tile * (SPLIT * E)
            tl.store(base + (pid - tile * SPLIT) * E + idx, acc, mask=m_mask)
        tl.debug_barrier()
        done = tl.atomic_add(cnt_ptr + tile, nmine, sem="acq_rel", scope="gpu")
        if done + nmine == nkb:
            if MODE == 1:
                tot = tl.load(base + idx, mask=m_mask, other=0.0, cache_modifier=".cg")
                tl.store(base + idx, tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32), mask=m_mask)
            else:
                tot = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
                for s in tl.static_range(SPLIT):
                    tot += tl.load(base + s * E + idx, mask=m_mask, other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=m_mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    return tile * nkb + kb_hi


@triton.jit
def _sk_kernel(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, M, nkb, ntn, T, G,
               stride_xm, stride_wn, stride_om,
               BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, HILO: tl.constexpr,
               EVICT: tl.constexpr, MODE: tl.constexpr, SPLIT: tl.constexpr, STREAM: tl.constexpr):
    pid = tl.program_id(0)
    u = pid * T // G
    u_end = (pid + 1) * T // G
    if STREAM:
        while u < u_end:
            u = _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
                          stride_xm, stride_wn, stride_om, BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT, MODE, SPLIT)
    else:
        _sk_piece(x_ptr, w_ptr, w2_ptr, out_ptr, ws_ptr, cnt_ptr, pid, u, u_end, M, nkb, ntn,
                  stride_xm, stride_wn, stride_om, BLOCK_N, BLOCK_M, BLOCK_K, HILO, EVICT, MODE, SPLIT)


def _sk_geom(m, n, k, cfg):
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    nkb = k // bk
    ntn = n // bn
    tiles = ntn * -(-m // bm)
    g = gs if stream else tiles * gs
    return nkb, ntn, tiles, g


def _sk_ok(m, n, k, cfg, slot=None):
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    if n % bn or k % bk or gs < 1:
        return False
    nkb, ntn, tiles, g = _sk_geom(m, n, k, cfg)
    if stream and (mode != 1 or g > tiles * nkb):
        return False
    if not stream and gs > nkb:
        return False
    need_ws = tiles * bn * bm * (1 if mode == 1 else gs)
    ws_cap, cnt_cap = (0, 0) if slot is None else (slot[0].numel(), slot[1].numel())
    return need_ws <= ws_cap and tiles <= cnt_cap


def _sk(x, w, w2, cfg, slot, out_dtype):
    m, k = x.shape
    n = w.shape[0]
    bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
    nkb, ntn, tiles, g = _sk_geom(m, n, k, cfg)
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    ws, cnt = slot
    _sk_kernel[(g,)](
        x, w, w if w2 is None else w2, out, ws, cnt, m, nkb, ntn, tiles * nkb, g,
        x.stride(0), w.stride(0), out.stride(0),
        BLOCK_N=bn, BLOCK_M=bm, BLOCK_K=bk, HILO=w2 is not None, EVICT=bool(ev), MODE=mode,
        SPLIT=1 if stream else gs, STREAM=bool(stream), num_warps=nw, num_stages=ns)
    return out


def _sk_slot(state, layer, bucket, cfg):
    """Zeroed workspace + counters owned by this (layer, bucket, cfg): MODE 1 relies on them being zero between calls
    (every call leaves them zero again); MODE 0 only on the counters."""
    key = (layer, bucket, cfg)
    sl = state.setdefault("sk_slots", {})
    if key not in sl:
        n = state["router_hi" if layer == "router" else layer].shape[0]
        bn, bm, bk, gs, nw, ns, ev, mode, stream = cfg
        m_pad = -(-bucket // bm) * bm
        tiles = (n // bn) * (m_pad // bm)
        nws = tiles * bn * bm * (1 if mode == 1 else gs)
        sl[key] = (torch.zeros(nws, dtype=torch.float32, device=state["ws"].device),
                   torch.zeros(tiles, dtype=torch.int32, device=state["ws"].device))
    return sl[key]


_run_sk_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "sk":
        m, k = x.shape
        b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
        sl = state.get("sk_slots", {}).get((layer, b, choice[1]))
        if sl is None and not torch.cuda.is_current_stream_capturing():
            sl = _sk_slot(state, layer, b, choice[1])
        if sl is None or not _sk_ok(m, n, k, choice[1], sl):
            return _run_sk_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        if layer == "router":
            return _sk(x, state["router_hi"][:n], state["router_lo"][:n], choice[1], sl, torch.float32)
        return _sk(x, state[layer][:n], None, choice[1], sl, torch.bfloat16)
    return _run_sk_base(choice, layer, x, n, state, slot)


_fmt_sk_base = _fmt


def _fmt(c):
    if c[0] == "sk":
        bn, bm, bk, gs, nw, ns, ev, mode, stream = c[1]
        return f"K{bn}/{bm}/{bk}/{'G' if stream else 's'}{gs}/w{nw}/st{ns}{'e' if ev else ''}{'A' if mode else 'R'}"
    return _fmt_sk_base(c)


_try_choice_sk_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] != "sk":
        return _try_choice_sk_base(choice, layer, x, n, state)
    m, k = x.shape
    b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
    while True:
        try:
            if not _sk_ok(m, n, k, choice[1], _sk_slot(state, layer, b, choice[1])):
                return None
            _run(choice, layer, x, n, state)
            torch.cuda.synchronize()
            return choice
        except triton.runtime.errors.OutOfResources:
            c = choice[1]
            if c[5] <= 2:
                return None
            choice = ("sk", c[:5] + (c[5] - 1,) + c[6:])
        except Exception:  # noqa: BLE001
            torch.cuda.synchronize()
            return None


# ---------------------------------------------------------------- in-prepare H200 sweep (check runs)
SK_SHAPES = [("router", 128), ("router", 256), ("qkv_gate", 32), ("pooler", 32), ("router", 64)]


def _sk_cands(layer, m, n, k, inc):
    """~3-5 configs per shape (Triton compile time dominates the sweep)."""
    hilo = layer == "router"
    bm = 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128
    out = []
    if inc[0] == "skinny":  # the incumbent tile with this kernel's reductions (isolates the memset / reduce cost)
        bn, ibm, bk, split, nw, ns, ev, at = inc[1]
        out.append(("sk", (bn, ibm, bk, split, nw, ns, ev, 1 if (at or split > 8) else 0, 0)))
        if at and split <= 16 and m <= 32:
            out.append(("sk", (bn, ibm, bk, split, nw, ns, ev, 0, 0)))
    if hilo:
        if m <= 32:
            out.append(("sk", (32, bm, 128, 8, 4, 4, 1, 0, 0)))
            out.append(("sk", (32, bm, 128, NUM_SMS, 4, 4, 1, 1, 1)))
        else:
            out.append(("sk", (32, 64, 128, 4, 4, 3, 1, 1, 0)))
            out.append(("sk", (64, 64, 64, 8, 4, 4, 1, 1, 0)))
    elif layer == "qkv_gate":
        for split in (3, 4, 6):
            out.append(("sk", (64, bm, 256, split, 4, 4, 1, 0, 0)))
        out.append(("sk", (64, bm, 256, NUM_SMS, 4, 4, 1, 1, 1)))
    elif layer == "pooler":
        out.append(("sk", (64, bm, 256, 3, 4, 4, 1, 0, 0)))
        out.append(("sk", (64, bm, 256, NUM_SMS, 4, 4, 1, 1, 1)))
    else:  # unpooler-1024 (m <= 8; incumbent tinygemm2)
        out.append(("sk", (64, bm, 256, 8, 4, 4, 0, 0, 0)))
        out.append(("sk", (32, bm, 256, 4, 4, 4, 0, 0, 0)))
        out.append(("sk", (64, bm, 128, NUM_SMS, 4, 4, 0, 1, 1)))
    seen, res = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


def _sk_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(97531)
    lines, table = [], state["table"]
    for layer, m in SK_SHAPES:
        if time.time() - t_start > SK_BUDGET_S - 25:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad, errs = [], 0, []
        for choice in [inc] + _sk_cands(layer, m, n, k, inc):
            if time.time() - t_start > SK_BUDGET_S:
                break
            c = _try_choice(choice, layer, x, n, state) if choice[0] == "sk" else choice
            if c is None:
                bad += 1
                continue
            try:
                out = _run(c, layer, x, n, state)
                out2 = _run(c, layer, x, n, state)  # second call: the self-reset left the workspace clean
                torch.cuda.synchronize()
                err = max(float((o.double() - ref).norm() / ref.norm()) for o in (out, out2))
                if not err < tol or not bool(torch.isfinite(out).all()):
                    bad += 1
                    errs.append(f"{_fmt(c)}:e{err:.1e}")
                    continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as e:  # noqa: BLE001
                bad += 1
                errs.append(f"{_fmt(c)}:{type(e).__name__}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:3] + [r for r in res[3:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - SK_MARGIN):
            win = inc
        if win != inc:  # verify the winner once more after the timing loop (workspace still clean)
            o = _run(win, layer, x, n, state)
            torch.cuda.synchronize()
            if not float((o.double() - ref).norm() / ref.norm()) < tol:
                win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)  # sk accumulates and reduces in FP32
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"SK {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:3]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[3:8]) if len(allr) > 3 else "")
                     + (f" | bad {' '.join(errs[:2])}" if errs else ""))
    print("\n".join(lines), flush=True)


def _sk_post(state, weights, t_start):
    dev = weights["router"].device
    if SK_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
        try:
            _sk_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[sk] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    else:
        for key, c in SK_TABLE.items():
            layer, m = key
            n = _n_for(layer, m, weights[layer].shape[0])
            x = torch.zeros((m, weights[layer].shape[1]), device=dev, dtype=torch.bfloat16)
            if _try_choice(c, layer, x, n, state) == c:
                state["table"][key] = c
                state["prec_alt"].pop(key, None)
    used = {(l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "sk"}
    state["sk_slots"] = {k: v for k, v in state.get("sk_slots", {}).items() if k in used or k[0] == "tma"}
    # warm every sk entry at the smallest m of its bucket too (no compile during capture)
    for (l, m), c in state["table"].items():
        if c[0] == "sk":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            n = _n_for(l, lo, weights[l].shape[0])
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=dev, dtype=torch.bfloat16), n, state)
    torch.cuda.synchronize()
    print("[table+sk] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())
                                    if c[0] == "sk"), flush=True)



# ======== appended: tma2.py
# ================================================================ tma: Triton TMA-descriptor GEMM for m >= 64 (r2)
# out[m, n] = x[m, :] . W[n, :] with x and W tiles loaded by TMA (host TensorDescriptor; OOB rows zero-filled) and
# tl.dot (wgmma on sm_90). Grid (N/BN, split, ceil(M/BM)). split > 1: FP32 partial tiles in the split-K workspace and
# the last-arriving CTA of a tile sums them in fixed order (self-resetting semaphore, as the skinny kernel); router
# (HILO): BF16 hi + lo dots into one FP32 accumulator, FP32 atomics into a zeroed output.
# cfg = (BM, BN, BK, split, num_warps, num_stages, swap, atomic)
from triton.tools.tensor_descriptor import TensorDescriptor as _TDesc


@triton.jit
def _tma_kernel(x_desc, w_desc, w2_desc, out_ptr, ws_ptr, cnt_ptr, M, nkb, split, stride_om,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SWAP: tl.constexpr, HILO: tl.constexpr,
                ATOMIC: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_m = tl.program_id(2)
    kb0 = pid_k * nkb // split
    kb1 = (pid_k + 1) * nkb // split
    m0 = pid_m * BM
    n0 = pid_n * BN
    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
    for kb in range(kb0, kb1):
        k = kb * BK
        a = x_desc.load([m0, k])
        b = w_desc.load([n0, k])
        if SWAP:
            acc = tl.dot(b, a.T, acc)
        else:
            acc = tl.dot(a, b.T, acc)
        if HILO:
            b2 = w2_desc.load([n0, k])
            if SWAP:
                acc = tl.dot(b2, a.T, acc)
            else:
                acc = tl.dot(a, b2.T, acc)
    offs_ml = tl.arange(0, BM)
    offs_nl = tl.arange(0, BN)
    offs_m = m0 + offs_ml
    offs_n = n0 + offs_nl
    if SWAP:
        out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
        mask = offs_m[None, :] < M
        idx = offs_nl[:, None] * BM + offs_ml[None, :]
    else:
        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :]
        mask = offs_m[:, None] < M
        idx = offs_ml[:, None] * BN + offs_nl[None, :]
    if ATOMIC == 1:
        tl.atomic_add(out_ptrs, acc, mask=mask, sem="relaxed", scope="gpu")
    elif ATOMIC == 2:  # FP32 atomics into a zeroed workspace tile; the last CTA copies it out and re-zeroes it
        tile = pid_m * tl.num_programs(0) + pid_n
        base = ws_ptr + tile * (BM * BN)
        tl.atomic_add(base + idx, acc, mask=mask, sem="relaxed", scope="gpu")
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:
            tot = tl.load(base + idx, mask=mask, other=0.0, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=mask)
            tl.store(base + idx, tl.zeros_like(tot), mask=mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")
    elif split == 1:
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
        base = ws_ptr + tile * (split * BM * BN)
        tl.store(base + pid_k * (BM * BN) + idx, acc)
        tl.debug_barrier()
        count = tl.atomic_add(cnt_ptr + tile, 1, sem="acq_rel", scope="gpu")
        if count == split - 1:
            if SWAP:
                tot = tl.zeros((BN, BM), dtype=tl.float32)
            else:
                tot = tl.zeros((BM, BN), dtype=tl.float32)
            for s in range(split):
                tot += tl.load(base + s * (BM * BN) + idx, cache_modifier=".cg")
            tl.store(out_ptrs, tot.to(out_ptr.dtype.element_ty), mask=mask)
            tl.atomic_xchg(cnt_ptr + tile, 0, sem="relaxed", scope="gpu")


def _tma_ok(m, n, k, cfg, slot=None):
    bm, bn, bk, split, nw, ns, sw, at = cfg
    if n % bn or k % bk or split > k // bk or split < 1:
        return False
    m_pad = -(-m // bm) * bm
    if at == 2:
        return slot is not None and n * m_pad <= slot[0].numel() and (n // bn) * (m_pad // bm) <= slot[1].numel()
    ws_cap, cnt_cap = (WS_BYTES // 4, N_COUNTERS) if slot is None else (slot[0].numel(), slot[1].numel())
    if split > 1 and not at and n * m_pad * split > ws_cap:
        return False
    return (n // bn) * (m_pad // bm) <= cnt_cap


def _tma_zslot(state, layer, bucket, cfg):
    """Zeroed workspace + counters owned by an ATOMIC=2 entry (left zero by every call)."""
    key = ("tma", layer, bucket, cfg)
    sl = state.setdefault("sk_slots", {})
    if key not in sl:
        bm, bn, bk, split, nw, ns, sw, at = cfg
        n = state["router_hi" if layer == "router" else layer].shape[0]
        m_pad = -(-bucket // bm) * bm
        sl[key] = (torch.zeros(n * m_pad, dtype=torch.float32, device=state["ws"].device),
                   torch.zeros((n // bn) * (m_pad // bm), dtype=torch.int32, device=state["ws"].device))
    return sl[key]


def _tma_wdesc(state, name, n, bn, bk):
    cache = state.setdefault("tma_wd", {})
    key = (name, n, bn, bk)
    d = cache.get(key)
    if d is None:
        d = cache[key] = _TDesc.from_tensor(state[name][:n], [bn, bk])
    return d


def _tma(x, layer, n, cfg, state, slot=None):
    m, k = x.shape
    bm, bn, bk, split, nw, ns, sw, at = cfg
    hilo = layer == "router"
    ws, cnt = (state["ws"], state["cnt"]) if slot is None else slot
    if hilo:
        wd = _tma_wdesc(state, "router_hi", n, bn, bk)
        wd2 = _tma_wdesc(state, "router_lo", n, bn, bk)
        out = (torch.empty if at == 2 else torch.zeros)((m, n), dtype=torch.float32, device=x.device)
    else:
        wd = wd2 = _tma_wdesc(state, layer, n, bn, bk)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    xd = _TDesc.from_tensor(x, [bm, bk])
    _tma_kernel[(n // bn, split, -(-m // bm))](
        xd, wd, wd2, out, ws, cnt, m, k // bk, split, out.stride(0),
        BM=bm, BN=bn, BK=bk, SWAP=bool(sw), HILO=hilo, ATOMIC=int(at), num_warps=nw, num_stages=ns)
    return out


_run_tma_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "tma":
        m, k = x.shape
        if choice[1][7] == 2:
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            slot = state.get("sk_slots", {}).get(("tma", layer, b, choice[1]))
            if slot is None and not torch.cuda.is_current_stream_capturing():
                slot = _tma_zslot(state, layer, b, choice[1])
        if not (x.is_contiguous() and x.data_ptr() % 16 == 0 and _tma_ok(m, n, k, choice[1], slot)
                and (layer == "router") == bool(choice[1][7])):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_tma_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _tma(x, layer, n, choice[1], state, slot)
    return _run_tma_base(choice, layer, x, n, state, slot)


_fmt_tma_base = _fmt


def _fmt(c):
    if c[0] == "tma":
        bm, bn, bk, split, nw, ns, sw, at = c[1]
        return f"D{bm}/{bn}/{bk}/s{split}/w{nw}/st{ns}{'S' if sw else ''}{'aA'[at - 1] if at else ''}"
    return _fmt_tma_base(c)


_try_choice_tma_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] != "tma":
        return _try_choice_tma_base(choice, layer, x, n, state)
    while True:
        try:
            _run(choice, layer, x, n, state)
            torch.cuda.synchronize()
            return choice
        except triton.runtime.errors.OutOfResources:
            c = choice[1]
            if c[5] <= 2:
                return None
            choice = ("tma", c[:5] + (c[5] - 1,) + c[6:])
        except Exception:  # noqa: BLE001  (compile errors etc.: keep the next choice)
            return None


def _split_slots(state):
    """Disjoint split-K workspace + semaphore ranges per (layer, bucket, choice) (skinny and tma entries)."""
    entries = [((l, m, c), c) for (l, m), c in state["table"].items()]
    entries += [((l, m, a), a) for (l, m), (_, a) in state["prec_alt"].items()]
    slots, wo, co = {}, 0, 0
    ws, cnt = state["ws"], state["cnt"]
    for key, c in sorted(entries, key=lambda e: repr(e[0])):
        if c[0] in ("skinny", "skinny_ms"):
            bn, bm, bk, split, nw, ns, ev, at = c[1]
        elif c[0] == "tma":
            bm, bn, bk, split, nw, ns, sw, at = c[1]
        else:
            continue
        if split == 1 or at:
            continue
        n_full = state["router_hi" if key[0] == "router" else key[0]].shape[0]
        m_pad = -(-key[1] // bm) * bm
        nws, nct = n_full * m_pad * split, (n_full // bn) * (m_pad // bm)
        if wo + nws > ws.numel() or co + nct > cnt.numel():
            continue
        slots[key] = (ws[wo:wo + nws], cnt[co:co + nct])
        wo += -(-nws // 64) * 64
        co += -(-nct // 64) * 64
    return slots




# ======== appended: fin.py
# ================================================================ r2 check D: frozen A/B tables + same-run finalists sweep
# Frozen: lsk winners of 126c2749871c45e4 (LSK_TABLE), Triton TMA winners of 6139a01c36284bd0 (TMA_TABLE). Then, on the
# shapes where A, B and C's candidates are close or untested, every finalist is timed in the same run (cold-L2 graph
# replay, as the judge) and the fastest is adopted if it beats the incumbent by FIN_MARGIN.
FIN_TUNE = True
FIN_MARGIN = 0.15
FIN_BUDGET_S = 240.0
TMA_TABLE: dict = {
    ('o', 8): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 16): ('tma', (16, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 32): ('tma', (32, 64, 256, 1, 4, 4, 1, 0)),
    ('o', 64): ('tma', (64, 64, 128, 1, 4, 4, 0, 0)),
    ('router', 64): ('tma', (64, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 128): ('tma', (128, 64, 64, 33, 4, 4, 0, 1)),
    ('router', 256): ('tma', (128, 64, 64, 16, 4, 4, 0, 1)),
}


def _tma_apply(state, weights, table):
    dev = weights["router"].device
    for key, c in table.items():
        layer, m = key
        n_full, k = weights[layer].shape
        ok = True
        i = M_BUCKETS.index(m)
        for mm in (m, M_BUCKETS[i - 1] + 1 if i else 1):  # both Triton M specializations of the bucket
            cc = _try_choice(c, layer, torch.zeros((mm, k), device=dev, dtype=torch.bfloat16), _n_for(layer, mm, n_full),
                             state)
            ok = ok and cc == c
        if ok:
            state["table"][key] = c
            state["prec_alt"].pop(key, None)  # tma accumulates and reduces in FP32


def _aws(c):
    """The same TMA router config with the self-resetting workspace instead of atomics into a zero-filled output."""
    return ("tma", c[1][:7] + (2,))


def _fin_cands(layer, m, n, k, inc, state):
    out = []
    lc = _lsk_cands(layer, m, n, k) if _LSK is not None else []
    if layer == "router":
        if m <= 32:
            out += lc
            if m == 32:
                tc = ("tma", (32, 64, 128, 16, 4, 5, 1, 1))
                out += [tc, _aws(tc)]
        else:
            if inc[0] == "tma":
                out.append(_aws(inc))
            bm = 64 if m <= 64 else 128
            for split in ((33, 16) if m <= 128 else (16, 8)):
                c = ("tma", (bm, 64, 64, split, 4, 4, 0, 1))
                out += [c, _aws(c)]
            out.append(TUNED_V2[("router", m)])  # Triton skinny re-tile (A)
            out += _sk_cands(layer, m, n, k, TUNED_V2[("router", m)])
    elif layer == "o":
        out += lc
        out.append(TUNED_V2[("o", m)])
    else:
        out += lc
        if m == 32 and layer in ("qkv_gate", "pooler"):
            out += _sk_cands(layer, m, n, k, TUNED_V2[(layer, m)])
            out.append(TUNED_V2[(layer, m)])
            if layer == "pooler":
                out.append(("tma", (32, 64, 256, 2, 4, 4, 1, 0)))
    seen, res = {inc}, []
    for c in out:
        if c not in seen:
            seen.add(c)
            res.append(c)
    return res


FIN_SHAPES = [("router", 256), ("router", 128), ("qkv_gate", 32), ("pooler", 32), ("router", 32), ("o", 32), ("o", 8),
              ("o", 16), ("router", 64), ("qkv_gate", 16), ("pooler", 16), ("unpooler", 32), ("unpooler", 16),
              ("router", 16)]


def _fin_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(13579)
    lines, table = [], state["table"]
    for layer, m in FIN_SHAPES:
        if time.time() - t_start > FIN_BUDGET_S - 20:
            lines.append(f"BUDGET at {layer} m{m}")
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        x = _synthetic_x(m, k, gen, flush.device)
        ref = x.double() @ weights[layer][:n].double().T
        tol = 2e-5 if layer == "router" else 5e-3
        inc = table[(layer, m)]
        res, bad, errs = [], 0, []
        for choice in [inc] + _fin_cands(layer, m, n, k, inc, state):
            if time.time() - t_start > FIN_BUDGET_S:
                break
            c = choice if choice[0] in ("lsk", "cublas", "cublas_t", "addmm", "tg") else _try_choice(choice, layer, x, n, state)
            if c is None:
                bad += 1
                continue
            try:
                outs = [_run(c, layer, x, n, state) for _ in range(2)]  # 2 calls: self-resetting workspaces stay clean
                torch.cuda.synchronize()
                err = max(float((o.double() - ref).norm() / ref.norm()) for o in outs)
                if not err < tol or not bool(torch.isfinite(outs[0]).all()):
                    bad += 1
                    errs.append(f"{_fmt(c)}:e{err:.1e}")
                    continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as e:  # noqa: BLE001
                bad += 1
                errs.append(f"{_fmt(c)}:{type(e).__name__}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - FIN_MARGIN):
            win = inc
        if win != inc:
            o = _run(win, layer, x, n, state)
            torch.cuda.synchronize()
            if not float((o.double() - ref).norm() / ref.norm()) < tol:
                win = inc
        table[(layer, m)] = win
        if win != inc:
            state["prec_alt"].pop((layer, m), None)
        allr = sorted(res, key=lambda r: r[0])
        lines.append(f"FIN {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={bad} | "
                     + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:4]) + f" -> {_fmt(win)}"
                     + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:9]) if len(allr) > 4 else "")
                     + (f" | bad {' '.join(errs[:2])}" if errs else ""))
    print("\n".join(lines), flush=True)


def _post_prepare(state, weights, t_start):
    try:
        _lsk_post(state, weights, t_start)  # LSK_TUNE False: frozen LSK_TABLE only
    except Exception as e:  # noqa: BLE001
        print(f"[lsk] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()
    _tma_apply(state, weights, TMA_TABLE)
    if FIN_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _fin_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[fin] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    _sk_post(state, weights, t_start)  # SK_TUNE False: SK_TABLE only; warms sk entries, drops unused sk slots
    used = {("tma", l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "tma" and c[1][7] == 2}
    used |= {(l, m, c[1]) for (l, m), c in state["table"].items() if c[0] == "sk"}
    state["sk_slots"] = {k: v for k, v in state.get("sk_slots", {}).items() if k in used}
    if "lp" in state:
        lused = {l for (l, _), c in state["table"].items() if c[0] == "lsk"}
        state["lp"] = {l: w for l, w in state["lp"].items() if l in lused}
    for (l, m), c in state["table"].items():  # warm the smallest m of each bucket (second Triton M specialization)
        i = M_BUCKETS.index(m)
        lo = M_BUCKETS[i - 1] + 1 if i else 1
        _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
             _n_for(l, lo, weights[l].shape[0]), state)
    state["slots"] = _split_slots(state)
    torch.cuda.synchronize()
    print("[table+] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())), flush=True)
