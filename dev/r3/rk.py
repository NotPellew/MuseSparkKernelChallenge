
# ================================================================ r3: rk -- router GEMM with cluster split-K (CUDA via load_inline)
# out[m, 256] (FP32) = x[m, 8192] (BF16) . (W_hi + W_lo)[256, 8192]^T for m >= 32.
#  * W hi/lo in the lsk fragment pack (a lossless permutation of the BF16 hi/lo split): every warp loads its own
#    mma.m16n8k16 A fragments global -> registers (D chunks of 64 k in flight).
#  * x: one 64-wide K chunk of all MT tokens of the CTA per stage, cp.async into an NSTG-deep smem ring (16-byte
#    columns XOR-swizzled by row -> conflict-free lds.128), shared by the WN warps that split the CTA's TN W rows.
#  * hi and lo MMAs accumulate into one FP32 accumulator (as SGLang's hi+lo router GEMM).
#  * split-K: SC CTAs of a thread-block cluster (consecutive K ranges) put their partial tiles in smem; after one
#    cluster barrier every rank sums 1/SC of the tile over DSMEM in fixed rank order. SA > 1 clusters per tile add
#    their sums with float4 red.add into an output zeroed by a tiny kernel that triggers programmatic dependent
#    launch at its start; the GEMM (launched with PDL) waits for it (griddepcontrol.wait) only before its atomics.
#    SA == 1: no atomics, no fill kernel, deterministic.
_RK_SRC = r"""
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
#define RK_VARIANTS(X) \
  X(0, 4, 1, 2, 4, 2, 2, 2) X(1, 4, 1, 4, 4, 2, 2, 2) X(2, 4, 1, 8, 4, 2, 2, 2) X(3, 4, 1, 16, 3, 1, 2, 2) \
  X(4, 2, 1, 4, 4, 2, 2, 2) X(5, 2, 1, 8, 4, 2, 2, 2) X(6, 2, 2, 4, 4, 1, 2, 2) X(7, 8, 1, 4, 4, 2, 2, 2) X(8, 4, 1, 8, 3, 1, 2, 2) \
  X(20, 8, 1, 2, 8, 4, 1, 2) X(21, 8, 2, 2, 8, 2, 1, 2) X(22, 8, 1, 4, 8, 4, 1, 2) X(23, 8, 2, 4, 8, 2, 1, 2) X(24, 8, 1, 2, 8, 6, 1, 2) \
  X(25, 8, 1, 4, 6, 3, 1, 2) X(26, 8, 1, 1, 8, 4, 1, 2) X(27, 8, 1, 1, 8, 6, 1, 2) X(28, 8, 2, 1, 8, 3, 1, 2) \
  X(29, 8, 1, 16, 4, 3, 1, 1) X(30, 8, 1, 16, 4, 4, 1, 1) X(31, 8, 1, 16, 3, 2, 1, 1) \
  X(40, 8, 1, 2, 0, 4, 1, 2) X(41, 8, 1, 4, 0, 4, 1, 2) X(42, 8, 1, 1, 0, 4, 1, 2) X(43, 8, 1, 2, 0, 6, 1, 2) \
  X(44, 8, 2, 2, 0, 2, 1, 2) X(45, 8, 1, 4, 0, 3, 1, 2) \
  X(50, 8, 1, 2, 0, 8, 1, 1) X(51, 8, 1, 4, 0, 8, 1, 1) X(52, 8, 1, 1, 0, 8, 1, 1) X(53, 8, 2, 2, 0, 4, 1, 1) \
  X(54, 8, 2, 4, 0, 4, 1, 1) X(56, 4, 1, 8, 4, 4, 2, 1) X(57, 4, 1, 2, 4, 4, 2, 1) X(58, 4, 1, 16, 3, 4, 2, 1)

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
"""
_RK_CPP = """
int64_t rk_launch(int64_t var, int64_t wp, int64_t x, int64_t out, int64_t M, int64_t N, int64_t K, int64_t SC, int64_t SA,
                  int64_t evict, int64_t pdl, int64_t minsmem, int64_t stream);
int64_t rk_clusters(int64_t var, int64_t SC, int64_t minsmem);
int64_t rk_zero_launch(int64_t out, int64_t n4, int64_t stream);
"""
# variant id -> (WN, RBW, NB, NSTG, D, FR); keep in sync with RK_VARIANTS (FR 2: router hi/lo, FR 1: BF16)
RK_VARS = {0: (4, 1, 2, 4, 2, 2), 1: (4, 1, 4, 4, 2, 2), 2: (4, 1, 8, 4, 2, 2), 3: (4, 1, 16, 3, 1, 2),
           4: (2, 1, 4, 4, 2, 2), 5: (2, 1, 8, 4, 2, 2), 6: (2, 2, 4, 4, 1, 2), 7: (8, 1, 4, 4, 2, 2), 8: (4, 1, 8, 3, 1, 2),
           20: (8, 1, 2, 8, 4, 1), 21: (8, 2, 2, 8, 2, 1), 22: (8, 1, 4, 8, 4, 1), 23: (8, 2, 4, 8, 2, 1),
           24: (8, 1, 2, 8, 6, 1), 25: (8, 1, 4, 6, 3, 1), 26: (8, 1, 1, 8, 4, 1), 27: (8, 1, 1, 8, 6, 1),
           28: (8, 2, 1, 8, 3, 1), 29: (8, 1, 16, 4, 3, 1), 30: (8, 1, 16, 4, 4, 1), 31: (8, 1, 16, 3, 2, 1),
           40: (8, 1, 2, 0, 4, 1), 41: (8, 1, 4, 0, 4, 1), 42: (8, 1, 1, 0, 4, 1), 43: (8, 1, 2, 0, 6, 1),
           44: (8, 2, 2, 0, 2, 1), 45: (8, 1, 4, 0, 3, 1),
           50: (8, 1, 2, 0, 8, 1), 51: (8, 1, 4, 0, 8, 1), 52: (8, 1, 1, 0, 8, 1), 53: (8, 2, 2, 0, 4, 1),
           54: (8, 2, 4, 0, 4, 1), 56: (4, 1, 8, 4, 4, 2), 57: (4, 1, 2, 4, 4, 2), 58: (4, 1, 16, 3, 4, 2)}  # NSTG 0 = XALL
_RK = None
_RK_ERR = ""


def _rk_geom(var):
    wn, rbw, nb, ns, d, fr = RK_VARS[var]
    return wn * rbw * 16, (8 // wn) * nb * 8  # TN, MT


def _rk_build():
    global _RK, _RK_ERR
    if _RK is not None or _RK_ERR:
        return _RK
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_RK_SRC + _RK_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_rk_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _RK = load_inline("okc_rk", _RK_CPP, cuda_sources=_RK_SRC, functions=["rk_launch", "rk_clusters", "rk_zero_launch"],
                          extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                          build_directory=bdir, verbose=False)
        print(f"[rk] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _RK = None
        _RK_ERR = f"{type(e).__name__}: {str(e)[-300:]}"
        print(f"[rk] BUILD FAILED after {time.time() - t0:.1f}s: {_RK_ERR}", flush=True)
    return _RK


# rk cfg = (var, SC, SA, evict, pdl, minsmem)
def _rk_ok(m, n, k, cfg, hilo=True):
    var, sc, sa, ev, pdl, mins = cfg
    if _RK is None or var not in RK_VARS or not 1 <= sc <= 16 or sa < 1 or (RK_VARS[var][5] == 2) != hilo:
        return False
    if not hilo and sa != 1:
        return False
    tn, mt = _rk_geom(var)
    return n % tn == 0 and k % 64 == 0 and sc * sa <= k // 64 and m >= 1


def _rk_run(cfg, x, wp, n):
    var, sc, sa, ev, pdl, mins = cfg
    m, k = x.shape
    out = torch.empty((m, n), dtype=torch.float32 if RK_VARS[var][5] == 2 else torch.bfloat16, device=x.device)
    err = _RK.rk_launch(var, wp.data_ptr(), x.data_ptr(), out.data_ptr(), m, n, k, sc, sa, ev, pdl, mins,
                        torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"rk_launch {cfg} m={m} n={n}: cuda error {err}")
    return out


_run_rk_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "rk":
        m, k = x.shape
        hilo = layer == "router"
        wp = state.get("rkp") if hilo else state.get("rkb", {}).get(layer)
        if not (wp is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 and _rk_ok(m, n, k, choice[1], hilo)):
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            return _run_rk_base(TUNED_V2.get((layer, b), _default_choice(layer, m)), layer, x, n, state)
        return _rk_run(choice[1], x, wp, n)
    return _run_rk_base(choice, layer, x, n, state, slot)


_fmt_rk_base = _fmt


def _fmt(c):
    if c[0] == "rk":
        var, sc, sa, ev, pdl, mins = c[1]
        tn, mt = _rk_geom(var)
        return f"R{var}:{tn}x{mt}c{sc}a{sa}{'e' if ev else ''}{'' if pdl or sa == 1 else 'N'}{'P' if mins else ''}"
    return _fmt_rk_base(c)
