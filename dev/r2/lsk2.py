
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
