#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rk {

constexpr int NT = 256;  // 8 warps

__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N_>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N_) : "memory"); }

__global__ void __launch_bounds__(256) rk_zero(float4* __restrict__ p, int n4) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)
    p[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

// WN warps along N (RBW row blocks of 16 W rows each), 8/WN warps along M (NB n8 token blocks each).
// FR = 2: router (hi + lo fragments, FP32 out, SA >= 1); FR = 1: BF16 weights, BF16 out (SA == 1 only).
template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
__global__ void __launch_bounds__(NT, MB)
rk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
          int M, int N, int K, int SC, int SA, int evict) {
  constexpr int WM = 8 / WN;
  constexpr int TN = WN * RBW * 16;
  constexpr int MT = WM * NB * 8;
  constexpr int STG = MT * 8;  // uint4 per x stage (MT rows x 128 B)
  constexpr int E4 = MT * TN / 4;
  extern __shared__ uint4 sm[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int wn = warp % WN, wm = warp / WN;
  int rank = 0;
  if (SC > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const int grp = blockIdx.x / SC;  // nt * SA + sa
  const int nt = grp / SA, sa = grp - nt * SA;
  const int mbase = blockIdx.y * MT;
  const int NCH = K >> 6;
  const int ST = SC * SA, s = sa * SC + rank;
  const int c_lo = (s * NCH) / ST, nc = ((s + 1) * NCH) / ST - c_lo;
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));

  constexpr int CHU = 128 * FR;  // uint4 per (row block, 64-wide chunk)
  const uint4* wb = wp + (size_t)(nt * (TN / 16) + wn * RBW) * NCH * CHU + lane;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sm);

  auto loadx = [&](int st, int c) {
#pragma unroll
    for (int u0 = 0; u0 < STG; u0 += NT) {
      const int u = u0 + tid;
      if (STG % NT == 0 || u < STG) {
        const int row = u >> 3, q = u & 7;
        const int grow = mbase + row;
        const bool ok = grow < M;
        const __nv_bfloat16* src = x + (size_t)(ok ? grow : 0) * K + c * 64 + q * 8;
        cp16(sbase + (uint32_t)((st * STG + row * 8 + (q ^ (row & 7))) * 16), src, ok ? 16 : 0);
      }
    }
  };
  float acc[RBW][NB][4];
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) acc[r][j][0] = acc[r][j][1] = acc[r][j][2] = acc[r][j][3] = 0.f;
  uint4 wa[D][RBW][4 * FR];
  auto loadw = [&](int d, int c) {
#pragma unroll
    for (int r = 0; r < RBW; ++r)
#pragma unroll
      for (int q = 0; q < 4 * FR; ++q) wa[d][r][q] = ldg_w(wb + ((size_t)r * NCH + c) * CHU + q * 32, pol);
  };
  auto compute = [&](int d, int st) {
    const uint4* xs = sm + st * STG;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int row = wm * NB * 8 + j * 8 + g;  // row & 7 == g
      const uint4 b01 = xs[row * 8 + ((2 * t) ^ g)];
      const uint4 b23 = xs[row * 8 + ((2 * t + 1) ^ g)];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4& bb = (i < 2) ? b01 : b23;
        const uint32_t b0 = (i & 1) ? bb.z : bb.x, b1 = (i & 1) ? bb.w : bb.y;
#pragma unroll
        for (int r = 0; r < RBW; ++r) {
          mma16816(acc[r][j], wa[d][r][i * FR], b0, b1);
          if constexpr (FR == 2) mma16816(acc[r][j], wa[d][r][i * 2 + 1], b0, b1);
        }
      }
    }
  };

  if constexpr (NSTG == 0) {
    // XALL: the CTA's whole x range resident in smem (nc stages), issued up front in 4 cp.async groups;
    // one wait + barrier per group instead of one per 64-k chunk.
#pragma unroll
    for (int gq = 0; gq < 4; ++gq) {
      for (int c = (gq * nc) >> 2; c < ((gq + 1) * nc) >> 2; ++c) loadx(c, c_lo + c);
      cp_commit();
    }
#pragma unroll
    for (int d = 0; d < D; ++d)
      if (d < nc) loadw(d, c_lo + d);
    int gnext = 0;  // first group not yet waited for
    for (int j0 = 0; j0 < nc; j0 += D) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        const int j = j0 + d;
        if (j < nc) {
          if (gnext < 4 && j >= ((gnext * nc) >> 2)) {
            int gg = gnext;
            while (gg < 3 && j >= (((gg + 1) * nc) >> 2)) ++gg;  // group containing chunk j
            if (gg == 0) cp_wait<3>();
            else if (gg == 1) cp_wait<2>();
            else if (gg == 2) cp_wait<1>();
            else cp_wait<0>();
            __syncthreads();
            gnext = gg + 1;
          }
          compute(d, j);
          if (j + D < nc) loadw(d, c_lo + j + D);
        }
      }
    }
    cp_wait<0>();
    __syncthreads();
  } else {
#pragma unroll
  for (int p = 0; p < NSTG - 1; ++p) {
    if (p < nc) loadx(p, c_lo + p);
    cp_commit();
  }
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nc) loadw(d, c_lo + d);
  for (int j0 = 0; j0 < nc; j0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int j = j0 + d;
      if (j < nc) {
        cp_wait<(NSTG >= 2 ? NSTG - 2 : 0)>();
        __syncthreads();
        if (j + NSTG - 1 < nc) loadx((j + NSTG - 1) % NSTG, c_lo + j + NSTG - 1);
        cp_commit();
        compute(d, j % NSTG);
        if (j + D < nc) loadw(d, c_lo + j + D);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  }

  // ---- partial tile [MT][TN] (token-major) in smem
  float* tile = reinterpret_cast<float*>(sm);
#pragma unroll
  for (int r = 0; r < RBW; ++r)
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      const int na = (wn * RBW + r) * 16 + g, tk = wm * NB * 8 + j * 8 + 2 * t;
      tile[tk * TN + na] = acc[r][j][0];
      tile[(tk + 1) * TN + na] = acc[r][j][1];
      tile[tk * TN + na + 8] = acc[r][j][2];
      tile[(tk + 1) * TN + na + 8] = acc[r][j][3];
    }
  if (SC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  else __syncthreads();
  if (SA > 1) asm volatile("griddepcontrol.wait;" ::: "memory");  // the zero fill (no-op without PDL)
  const int per = (E4 + SC - 1) / SC;
  const int q0 = rank * per, q1 = min(E4, q0 + per);
  const uint32_t tbase = (uint32_t)__cvta_generic_to_shared(tile);
  for (int q = q0 + tid; q < q1; q += NT) {
    float4 v;
    if (SC == 1) {
      v = reinterpret_cast<const float4*>(tile)[q];
    } else {
      // all SC remote loads in flight first (groups of 8), then the fixed-order sum
      v = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int r0 = 0; r0 < SC; r0 += 8) {
        float4 w[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (r0 + u < SC) {
            uint32_t rem;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rem) : "r"(tbase + (uint32_t)q * 16), "r"(r0 + u));
            asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(w[u].x), "=f"(w[u].y), "=f"(w[u].z), "=f"(w[u].w) : "r"(rem) : "memory");
          }
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          if (r0 + u < SC) { v.x += w[u].x; v.y += w[u].y; v.z += w[u].z; v.w += w[u].w; }
        }
      }
    }
    const int e = q * 4;
    const int tok = e / TN, nl = e - tok * TN;
    const int grow = mbase + tok;
    if (grow < M) {
      if constexpr (FR == 2) {
        float4* dst = reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)grow * N + nt * TN + nl);
        if (SA == 1) *dst = v;
        else atomicAdd(dst, v);
      } else {
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
        uint2 pk;
        pk.x = *reinterpret_cast<uint32_t*>(&lo2);
        pk.y = *reinterpret_cast<uint32_t*>(&hi2);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)grow * N + nt * TN + nl) = pk;
      }
    }
  }
  if (SC > 1) asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

// max dynamic smem attribute set so far per instantiation (monotonic: launch() and clusters() share it)
template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
int& smem_attr() {
  static int v = 48 * 1024;
  return v;
}

template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
int launch(const void* wp, const void* x, void* out, int M, int N, int K, int SC, int SA, int evict, int pdl,
           int minsmem, cudaStream_t stream) {
  constexpr int WM = 8 / WN, TN = WN * RBW * 16, MT = WM * NB * 8;
  const int ncmax = (K / 64 + SC * SA - 1) / (SC * SA);
  int smem = (NSTG ? NSTG : ncmax) * MT * 128;
  if (MT * TN * 4 > smem) smem = MT * TN * 4;
  if (minsmem > smem) smem = minsmem;
  auto kern = rk_kernel<WN, RBW, NB, NSTG, D, FR, MB>;
  int& smem_set = smem_attr<WN, RBW, NB, NSTG, D, FR, MB>();
  static bool np_set = false;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return 2000 + (int)e; }
    smem_set = smem;
  }
  if (SC > 8 && !np_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) { cudaGetLastError(); return 3000 + (int)e; }
    np_set = true;
  }
  if (SA > 1) {
    const int n4 = M * N / 4;
    int nb = (n4 + 255) / 256;
    if (nb > 132) nb = 132;
    rk_zero<<<nb, 256, 0, stream>>>((float4*)out, n4);
    e = cudaGetLastError();
    if (e != cudaSuccess) return 4000 + (int)e;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[2];
  int na = 0;
  cfg.gridDim = dim3((unsigned)(N / TN * SA * SC), (unsigned)((M + MT - 1) / MT), 1);
  cfg.blockDim = dim3(NT, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  if (SC > 1) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = (unsigned)SC;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (SA > 1 && pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  e = cudaLaunchKernelEx(&cfg, kern, (const uint4*)wp, (const __nv_bfloat16*)x, out, M, N, K, SC, SA, evict);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

template <int WN, int RBW, int NB, int NSTG, int D, int FR, int MB>
int clusters(int SC, int minsmem) {
  constexpr int WM = 8 / WN, TN = WN * RBW * 16, MT = WM * NB * 8;
  int smem = (NSTG ? NSTG : 16) * MT * 128;  // XALL: occupancy at 16 chunks (the launch uses the real count)
  if (MT * TN * 4 > smem) smem = MT * TN * 4;
  if (minsmem > smem) smem = minsmem;
  auto kern = rk_kernel<WN, RBW, NB, NSTG, D, FR, MB>;
  int& smem_set = smem_attr<WN, RBW, NB, NSTG, D, FR, MB>();
  if (smem > smem_set) {
    if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) { cudaGetLastError(); return -1; }
    smem_set = smem;
  }
  if (SC > 8 && cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) { cudaGetLastError(); return -2; }
  if (SC == 1) {
    int nb_ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb_, kern, NT, smem) != cudaSuccess) { cudaGetLastError(); return -3; }
    return nb_;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(16 * SC), 1, 1);
  cfg.blockDim = dim3(NT, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)SC; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) { cudaGetLastError(); return -4; }
  return n;
}

}  // namespace rk

// variant id -> (WN, RBW, NB, NSTG, D, FR): TN = 16*WN*RBW W rows, MT = 8*(8/WN)*NB tokens per CTA; FR 2 = router hi/lo
#define RK_VARIANTS(X) 

int64_t rk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t SC, int64_t SA,
                  int64_t evict, int64_t pdl, int64_t minsmem, int64_t stream) {
#define X(VID, WN_, RBW_, NB_, NS_, D_, FR_, MB_) \
  if (var == VID) return rk::launch<WN_, RBW_, NB_, NS_, D_, FR_, MB_>((const void*)wp, (const void*)x, (void*)out, (int)M, (int)N, \
                          (int)K, (int)SC, (int)SA, (int)evict, (int)pdl, (int)minsmem, (cudaStream_t)stream);
  RK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t rk_clusters(int64_t var, int64_t SC, int64_t minsmem) {
#define X(VID, WN_, RBW_, NB_, NS_, D_, FR_, MB_) \
  if (var == VID) return rk::clusters<WN_, RBW_, NB_, NS_, D_, FR_, MB_>((int)SC, (int)minsmem);
  RK_VARIANTS(X)
#undef X
  return -1000;
}

int64_t rk_zero_launch(int64_t out, int64_t n4, int64_t stream) {
  int nb = (int)((n4 + 255) / 256);
  if (nb > 132) nb = 132;
  rk::rk_zero<<<nb, 256, 0, (cudaStream_t)stream>>>((float4*)out, (int)n4);
  return (int64_t)cudaGetLastError();
}
