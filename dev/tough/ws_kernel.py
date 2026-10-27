"""wstream: weight-streaming skinny GEMM for out[m, n] = x[m, k] @ W[n, k]^T at small m (CUDA, load_inline).

Single source of truth for the CUDA code; the candidates embed a copy (cand files must be one file).

* W is prepacked (prepare, lossless) in mma.m16n8k16 A-fragment order: [row block][k16 block][32 lanes][8 bf16]
  (router: hi and lo fragments interleaved, 1 KB per (row block, k16 block)). The layout does not depend on
  the tile size, so one copy per layer serves every config.
* CTA = 1 producer warp + RB*WK consumer warps. The producer lane(s) issue cp.async.bulk (TMA 1D) copies of
  each stage (RB W chunks + mv x rows) into an NSTAGE ring guarded by full/empty mbarriers.
* Consumer warp (rb, kph) owns row block rb and the k16 blocks kph, kph+WK, ... of each stage; A fragments
  by ld.shared.v4 (conflict-free by construction), B (x^T) by ldmatrix from padded rows, mma.sync bf16->fp32.
* Split-K over a thread-block cluster of S CTAs (contiguous k ranges). Epilogue: in-CTA phase sum through
  smem, then each CTA pushes slices to their owner rank through DSMEM (st.shared::cluster.v4) and one
  cluster barrier; owners sum the S slices in rank order (deterministic) and store bf16/fp32 once.
  One launch, no workspace, no atomics, no memset.
"""

WS_SRC = r"""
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

WS_CPP = """
int64_t ws_memset(int64_t ptr, int64_t bytes, int64_t stream);
int64_t ws_launch(int64_t mt, int64_t hilo, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K,
                  int64_t RB, int64_t WK, int64_t KBS, int64_t NSTAGE, int64_t S, int64_t evict, int64_t minsmem,
                  int64_t stream);
int64_t ws_max_clusters(int64_t mt, int64_t hilo, int64_t M, int64_t N, int64_t K, int64_t RB, int64_t WK, int64_t KBS,
                        int64_t NSTAGE, int64_t S, int64_t flags, int64_t minsmem);
int64_t ws_smem(int64_t mt, int64_t hilo, int64_t M, int64_t K, int64_t RB, int64_t WK, int64_t KBS, int64_t NSTAGE,
                int64_t S, int64_t flags, int64_t minsmem);
"""
