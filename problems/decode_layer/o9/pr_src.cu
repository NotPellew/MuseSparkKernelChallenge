// PR: the pooler GEMV and the router GEMV (hi/lo, FP32) in ONE launch, routing in the router's last-arriving CTA.
// The pooler part is lsk_kernel unchanged (packed BF16 W in mma A-fragment order, split-K over a cluster of S CTAs,
// DSMEM reduce). The router part is lsk_kernel<HILO> with its K split over SR independent CTAs (no cluster): each
// writes its FP32 partial [M][NR] to a workspace slice; the last router CTA to arrive (self-resetting counter) sums the
// SR partials in rank order (the same order as the cluster reduce of the side-stream router: bit-identical logits),
// writes the logits and routes every token (sigmoid(logit * mult) + bias -> top-8, lowest index on ties, weights
// renormalized over the unbiased scores, local ids). Router CTAs come first in the grid, so the routing overlaps the
// pooler's later waves. pdl 1: the first D weight chunks of every CTA go out before griddepcontrol.wait, then the
// dependents are triggered; pdl 2: wait first, trigger after; 0: plain launch.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace pr {

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
// x is written by the previous kernel (PDL): coherent loads issued after griddepcontrol.wait (asm volatile keeps order)
__device__ __forceinline__ uint4 ldg_x(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float ldcg_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

constexpr int WK = 8;  // warps per CTA, all splitting K
constexpr int NE = 256, TOPK = 8, NLOCAL = 32;

struct Params {
  const uint4* wp;          // pooler, packed [NP/16, K/64, 4, 32, 8]
  const uint4* wr;          // router hi/lo, packed [NR/16, K/64, 4, 2, 32, 8]
  const __nv_bfloat16* x;   // [M, K]
  __nv_bfloat16* outp;      // [M, NP]
  float* ws;                // [SR, M, NR] router partials
  float* logits;            // [M, NR]
  const float* bias;        // [NR]
  int* ids;                 // [M, 8]
  float* tw;
  int* lids;
  const int* ls;            // local_start (device scalar)
  int* cnt;                 // arrival counter, 0 between calls (reset by the last router CTA)
  int M, NP, NR, K, S, SR, evict, pdl;
  float mult, reps;
};

// one CTA's K range of rows [tile * RBW * 16, +RBW * 16) x tokens [m0, m0 + NB * 8): per-warp partials -> smem red
template <int NB, int RBW, int D, bool HILO>
__device__ __forceinline__ void gemv_part(const uint4* wp, const __nv_bfloat16* x, int M, int K, int tile, int m0,
                                          int c_lo, int c_hi, uint64_t pol, int pdl, float* red) {
  constexpr int MT = NB * 8;
  constexpr int FR = HILO ? 2 : 1;
  constexpr int BN = RBW * 16;
  constexpr int CHU = 4 * FR * 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int NCH = K >> 6;
  const int nj = c_hi - c_lo > warp ? (c_hi - c_lo - warp + WK - 1) / WK : 0;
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
  auto loadw = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 4 * FR; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
  };
  auto loadx = [&](int d, int c) {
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
  if (pdl >= 2) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (pdl == 2) asm volatile("griddepcontrol.launch_dependents;" :::);
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadw(d, c0 + d * WK);
  if (pdl == 1) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nj) loadx(d, c0 + d * WK);
  for (int j0 = 0; j0 < nj; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      if (j0 + d < nj) {
        compute(d);
        if (j0 + d + D < nj) {
          loadw(d, c0 + (j0 + d + D) * WK);
          loadx(d, c0 + (j0 + d + D) * WK);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = r * 16 + g, tk = j * 8 + 2 * t;
      float* q = red + (warp * MT + tk) * BN + na;
      q[0] = acc[r][j][0];
      q[BN] = acc[r][j][1];
      q[8] = acc[r][j][2];
      q[BN + 8] = acc[r][j][3];
    }
  __syncthreads();
}

// warp-wide (value, index) max: larger value wins, lowest index on ties
__device__ __forceinline__ void warp_argmax(float& v, int& i) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, i, o);
    if (ov > v || (ov == v && oi < i)) {
      v = ov;
      i = oi;
    }
  }
}

template <int NB, int RBW, int D>
__device__ __forceinline__ void router_part(const Params& p, int nrc, float* smem, uint64_t pol) {
  constexpr int MT = NB * 8;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  __shared__ int s_last;
  const int tile = (int)blockIdx.x / p.SR, rank = (int)blockIdx.x - tile * p.SR;
  const int m0 = blockIdx.y * MT;
  const int NCH = p.K >> 6;
  const int c_lo = (rank * NCH) / p.SR, c_hi = ((rank + 1) * NCH) / p.SR;
  gemv_part<NB, RBW, D, true>(p.wr, p.x, p.M, p.K, tile, m0, c_lo, c_hi, pol, p.pdl, smem);
  float* part = p.ws + (size_t)rank * p.M * p.NR;
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = smem[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += smem[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if (m0 + tok < p.M) part[(size_t)(m0 + tok) * p.NR + tile * BN + nl] = v;
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = atomicAdd(p.cnt, 1) == nrc * (int)gridDim.y - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // the last router CTA: logits = sum of the SR partials in rank order, then routing
  const int MN = p.M * p.NR;
  for (int q = threadIdx.x; q < MN; q += WK * 32) {
    float v = ldcg_f(p.ws + q);
    for (int r = 1; r < p.SR; ++r) v += ldcg_f(p.ws + (size_t)r * MN + q);
    p.logits[q] = v;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int ls = __ldg(p.ls);
  for (int tok = warp; tok < p.M; tok += WK) {
    float sc[8], bb[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int c = lane * 8 + e;
      const float lg = p.logits[(size_t)tok * NE + c];
      sc[e] = 1.f / (1.f + expf(-lg * p.mult));
      bb[e] = sc[e] + __ldg(p.bias + c);
    }
    float pk[TOPK];
    int ch[TOPK];
    float psum = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      float bv = bb[0];
      int bi = lane * 8;
#pragma unroll
      for (int e = 1; e < 8; ++e)
        if (bb[e] > bv) {
          bv = bb[e];
          bi = lane * 8 + e;
        }
      warp_argmax(bv, bi);
      float mine = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        if (lane * 8 + e == bi) {
          mine = sc[e];
          bb[e] = -__int_as_float(0x7f800000);
        }
      const float pv = __shfl_sync(0xffffffffu, mine, bi >> 3);
      pk[k] = pv;
      ch[k] = bi;
      psum += pv;
    }
    if (lane < TOPK) {
      float pv = pk[0];
      int c = ch[0];
#pragma unroll
      for (int k = 1; k < TOPK; ++k)
        if (lane == k) {
          pv = pk[k];
          c = ch[k];
        }
      int dd = c - ls;
      if (dd < 0) dd += NE;
      p.ids[tok * TOPK + lane] = c;
      p.tw[tok * TOPK + lane] = pv / (psum + p.reps);
      p.lids[tok * TOPK + lane] = dd < NLOCAL ? dd : -1;
    }
  }
  if (threadIdx.x == 0) *p.cnt = 0;  // every router CTA has arrived: ready for the next call
}

template <int NB, int RBW, int D>
__device__ __forceinline__ void pooler_part(const Params& p, int nrc, float* smem, uint64_t pol) {
  constexpr int MT = NB * 8;
  constexpr int BN = RBW * 16;
  constexpr int E = MT * BN;
  const int S = p.S;
  int rank = 0;
  if (S > 1) {
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int tile = ((int)blockIdx.x - nrc) / S;
  const int m0 = blockIdx.y * MT;
  const int NCH = p.K >> 6;
  const int c_lo = (rank * NCH) / S, c_hi = ((rank + 1) * NCH) / S;
  gemv_part<NB, RBW, D, false>(p.wp, p.x, p.M, p.K, tile, m0, c_lo, c_hi, pol, p.pdl, smem);
  float* rbuf = smem + WK * E;
  const size_t obase = (size_t)m0 * p.NP + (size_t)tile * BN;
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // every CTA of the cluster has started
  for (int q = threadIdx.x; q < E; q += WK * 32) {
    float v = smem[q];
#pragma unroll
    for (int w = 1; w < WK; ++w) v += smem[w * E + q];
    const int tok = q / BN, nl = q - tok * BN;
    if (S == 1) {
      if (m0 + tok < p.M) p.outp[obase + (size_t)tok * p.NP + nl] = __float2bfloat16_rn(v);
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
        if (m0 + tok < p.M) p.outp[obase + (size_t)tok * p.NP + nl] = __float2bfloat16_rn(v);
      }
    }
  }
}

template <int NB, int RBWP, int DP, int RBWR, int DR>
__global__ void __launch_bounds__(WK * 32, 2) pr_kernel(const Params p) {
  extern __shared__ float smem[];
  uint64_t pol;
  if (p.evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  const int nrc = (p.NR / (RBWR * 16)) * p.SR;  // router CTAs per grid row (first), a multiple of S (host)
  if ((int)blockIdx.x < nrc) router_part<NB, RBWR, DR>(p, nrc, smem, pol);
  else pooler_part<NB, RBWP, DP>(p, nrc, smem, pol);
}

template <int NB, int RBWP, int DP, int RBWR, int DR>
int launch(const Params& p, int minsmem, cudaStream_t stream) {
  constexpr int EP = NB * 8 * RBWP * 16, ER = NB * 8 * RBWR * 16;
  int smem = (WK + (p.S > 1 ? p.S : 0)) * EP * 4;
  if (WK * ER * 4 > smem) smem = WK * ER * 4;
  if (smem < minsmem) smem = minsmem;
  auto kern = pr_kernel<NB, RBWP, DP, RBWR, DR>;
  static int smem_set = 48 * 1024;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return (int)e; }
    smem_set = smem;
  }
  const int nrc = (p.NR / (RBWR * 16)) * p.SR;
  if (p.NR % (RBWR * 16) || p.NP % (RBWP * 16) || nrc % p.S || p.NR != NE || p.K % 64) return -1001;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  cfg.gridDim = dim3((unsigned)(nrc + p.NP / (RBWP * 16) * p.S), (unsigned)((p.M + NB * 8 - 1) / (NB * 8)), 1);
  cfg.blockDim = dim3(WK * 32, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  int na = 0;
  if (p.S > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)p.S;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  e = cudaLaunchKernelEx(&cfg, kern, p);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace pr

// variant id -> (NB, pooler RBW, pooler D, router RBW, router D): the layer's T1/T8/T16/T32 lsk pooler x router pairs
#define PR_VARIANTS(X) X(0, 1, 1, 2, 1, 2) X(1, 1, 1, 4, 1, 2) X(2, 2, 2, 2, 1, 2) X(3, 4, 1, 1, 1, 1)

int64_t pr_launch(int64_t var, int64_t wp, int64_t wr, int64_t x, int64_t outp, int64_t ws, int64_t logits,
                  int64_t bias, int64_t ids, int64_t tw, int64_t lids, int64_t ls, int64_t cnt, int64_t M, int64_t NP,
                  int64_t NR, int64_t K, int64_t S, int64_t SR, int64_t evict, int64_t minsmem, int64_t pdl,
                  double mult, double reps, int64_t stream) {
  pr::Params p;
  p.wp = (const uint4*)wp;
  p.wr = (const uint4*)wr;
  p.x = (const __nv_bfloat16*)x;
  p.outp = (__nv_bfloat16*)outp;
  p.ws = (float*)ws;
  p.logits = (float*)logits;
  p.bias = (const float*)bias;
  p.ids = (int*)ids;
  p.tw = (float*)tw;
  p.lids = (int*)lids;
  p.ls = (const int*)ls;
  p.cnt = (int*)cnt;
  p.M = (int)M;
  p.NP = (int)NP;
  p.NR = (int)NR;
  p.K = (int)K;
  p.S = (int)S;
  p.SR = (int)SR;
  p.evict = (int)evict;
  p.pdl = (int)pdl;
  p.mult = (float)mult;
  p.reps = (float)reps;
#define X(VID, NB_, RP_, DP_, RR_, DR_) \
  if (var == VID) return pr::launch<NB_, RP_, DP_, RR_, DR_>(p, (int)minsmem, (cudaStream_t)stream);
  PR_VARIANTS(X)
#undef X
  return -1000;
}
