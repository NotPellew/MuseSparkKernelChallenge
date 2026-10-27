

# ======== appended: zg.py (dev/r10)
# ================================================================ zg: swap-AB wgmma GEMM on LOSSLESSLY compressed BF16 weights (m 65..128)
# out[m, N] = x[m, K] @ W[N, K]^T with W rows on the wgmma M side (64 rows per consumer warpgroup) and all m tokens on
# the N side (NT = 128), so every weight byte is read from DRAM once. The weights are the same lossless 12-bit planes as
# lzk (exact low byte + 4-bit sign/exponent code in a per-matrix window, out-of-window weights listed with their own
# BF16 bits), but laid out in the natural m16n8k16 / wgmma A-fragment order: every consumer warp streams its 16 rows'
# planes global -> registers (D chunks in flight, as lsk / lzk), decodes them in registers to the original BF16 bits
# and feeds them to wgmma as the register A operand. x arrives by TMA (128B swizzle) in an mbarrier ring driven by one
# producer thread and is the shared-memory B operand. Split-K over a thread-block cluster of S CTAs, reduced over DSMEM
# in fixed rank order. Exceptions (weights outside the window, decoded as Wa = 2^(2Q-127)): while a chunk's x tile is
# in smem the consumers copy x at the CTA's exception columns of that chunk into a small smem buffer; after the main loop
# each rank adds x * (-Wa) and then x * W (both exact FP32 products) to its own FP32 partial, so a one-hot probe row is
# exactly its weight column. Off Hopper (the local test GPU) the MMA runs as mma.sync + ldmatrix on the same smem
# tiles, register fragments and accumulator layout. Every mbarrier wait is bounded (error flag instead of a hang).
def _zg_gen_mma():
    src = []
    for n in (64, 128, 256):
        nr = n // 2
        regs = ", ".join("%" + str(i) for i in range(nr))
        cons = ", ".join('"+f"(d[' + str(i) + '])' for i in range(nr))
        src.append(
            "__device__ __forceinline__ void wgmma_rs_n" + str(n)
            + "(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %' + str(nr + 5) + ', 0;\\n"\n'
            '               "wgmma.mma_async.sync.aligned.m64n' + str(n) + 'k16.f32.bf16.bf16 {' + regs + '}, {%'
            + str(nr) + ', %' + str(nr + 1) + ', %' + str(nr + 2) + ', %' + str(nr + 3) + '}, %' + str(nr + 4)
            + ', p, 1, 1, 0;\\n}\\n"\n'
            "               : " + cons + '\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db), "r"(1));\n}\n')
    return "\n".join(src)


_ZG_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace zg {

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define ZG_HOPPER 1
#else
#define ZG_HOPPER 0
#endif

constexpr int MAXST = 8;
constexpr int CHU = 96;  // uint4 per (16-row block, 64-k chunk): 2 x 32 low-byte words + 32 code words
constexpr long long TIMEOUT = 1ll << 29;  // cycles (~0.27 s)

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mb_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t ph, int* err, bool& dead) {
  if (dead || mb_try(bar, ph)) return;
  const long long t0 = clock64();
  while (!mb_try(bar, ph)) {
    if (clock64() - t0 > TIMEOUT) { dead = true; atomicOr(err, 1); return; }
  }
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa_rank(uint32_t addr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ float4 ld_dsmem4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr)
               : "memory");
  return v;
}
__device__ __forceinline__ void bar_consumers(int n) { asm volatile("bar.sync 1, %0;" :: "r"(n) : "memory"); }
__device__ __forceinline__ uint4 ldg_w(const uint4* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
// 8 weights of one k16 block of a lane: low bytes sw0 (elements 0..3), sw1 (4..7); codes in c (lo nibbles 0..3, hi
// 4..7) -> the A-fragment registers a0..a3 holding the original BF16 bits (Wa at exceptions)
__device__ __forceinline__ void dec8(uint32_t sw0, uint32_t sw1, uint32_t c, uint32_t q4, uint32_t (&a)[4]) {
  const uint32_t ra = ((c << 4) & 0x80808080u) | ((c & 0x07070707u) + q4);
  const uint32_t rb = (c & 0x80808080u) | (((c >> 4) & 0x07070707u) + q4);
  a[0] = prmt(sw0, ra, 0x5140);
  a[1] = prmt(sw0, ra, 0x7362);
  a[2] = prmt(sw1, rb, 0x5140);
  a[3] = prmt(sw1, rb, 0x7362);
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }

#if ZG_HOPPER
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
__device__ __forceinline__ void reg_fence_u(uint32_t& r) { asm volatile("" : "+r"(r) :: "memory"); }
// K-major operand tile in smem, 128B swizzle, rows of 128 B, 8-row groups 1024 B apart (SBO), tile 1024-B aligned
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
@@WGMMA@@
template <int NT>
__device__ __forceinline__ void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t db) {
  if constexpr (NT == 64) wgmma_rs_n64(d, a[0], a[1], a[2], a[3], db);
  else if constexpr (NT == 128) wgmma_rs_n128(d, a[0], a[1], a[2], a[3], db);
  else wgmma_rs_n256(d, a[0], a[1], a[2], a[3], db);
}
#else
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
// byte address of element (row, col) of a 128B-swizzled [rows x 64] bf16 tile whose base is 1024-B aligned (TMA)
__device__ __forceinline__ uint32_t swz(uint32_t base, int row, int ch) {
  return base + row * 128 + ((ch ^ (row & 7)) << 4);
}

// exception list of one (row tile, K split) group, int32 words at ex + group * stride:
//  [0] slots ns, [1] patch rows np, [2 .. 2 + nch] gather CSR over the rank's local chunks (slot = column order),
//  then gcol[cap] (column % 64 of slot e), prow[cap] (tile row of patch row p), pptr[cap + 1] (CSR of patch row p
//  into the two lists below), pslot[cap] (slot of each entry, column order within a row), pbits[cap] (its BF16 bits)
template <int NT, int RW, int NCW, int D>
__global__ void __launch_bounds__(128 * (NCW + 1), 1)
zg_kernel(const __grid_constant__ CUtensorMap tmX, const uint4* __restrict__ wz, const int* __restrict__ ex,
          __nv_bfloat16* __restrict__ out, int* err, int M, int N, int nkb, int S, int stages, int cap, int stride,
          int chmax, uint32_t q4, float neg_wa, int evict) {
  constexpr int BM = 64 * RW * NCW, XB = NT * 128, T = 128 * NCW;
  extern __shared__ uint8_t zg_smem_raw[];
  __shared__ __align__(8) uint64_t bars[2 * MAXST];
  const uint32_t sbase = (su32(zg_smem_raw) + 1023u) & ~1023u;
  uint8_t* sgen = zg_smem_raw + (sbase - su32(zg_smem_raw));
  const int ring = stages * XB > NT * BM * 4 ? stages * XB : NT * BM * 4;
  __nv_bfloat16* xe = reinterpret_cast<__nv_bfloat16*>(sgen + ring);  // [cap][NT]
  int* sg = reinterpret_cast<int*>(sgen + ring + cap * NT * 2);        // gather CSR [chmax + 1], gcol [cap]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / S, rank = blockIdx.x - tile * S;
  const int kb0 = (int)((long long)rank * nkb / S), kb1 = (int)((long long)(rank + 1) * nkb / S);
  const int nk = kb1 - kb0;
  const int n0 = tile * BM;
  const int* exg = ex + (size_t)(tile * S + rank) * stride;
  const uint32_t full0 = su32(&bars[0]), empty0 = su32(&bars[MAXST]);
  bool dead = false;
  if (tid == 0) {
    for (int i = 0; i < stages; ++i) {
      mb_init(full0 + 8 * i, 1);
      mb_init(empty0 + 8 * i, T);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {  // producer warpgroup: one thread drives the x TMA ring
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmX)) : "memory");
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < nk; ++i) {
        mb_wait(empty0 + 8 * s, ph ^ 1u, err, dead);
        const uint32_t fb = full0 + 8 * s;
        mb_expect(fb, XB);
        tma2d(sbase + s * XB, &tmX, fb, (kb0 + i) * 64, 0);
        if (++s == stages) { s = 0; ph ^= 1u; }
      }
    }
    if (S > 1) {  // every thread of every CTA takes part in both cluster barriers
      cluster_sync_all();
      cluster_sync_all();
    }
    return;
  }
  // ---- consumer warpgroups
  const int cw = warp - 4, c = cw >> 2, w4 = cw & 3, ctid = tid - 128;
  const int g = lane >> 2, q = lane & 3;
  const int ns = exg[0], np = exg[1];
  // gather CSR (local chunks) + gather columns into smem
  for (int i = ctid; i <= nk; i += T) sg[i] = exg[2 + i];
  for (int e = ctid; e < ns; e += T) sg[chmax + 1 + e] = exg[2 + chmax + 1 + e];
  uint64_t pol;
  if (evict) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  const uint4* wb[RW];
#pragma unroll
  for (int r = 0; r < RW; ++r)
    wb[r] = wz + ((size_t)((n0 + (c * RW + r) * 64 + 16 * w4) >> 4) * nkb + kb0) * CHU + lane;
  float acc[RW][NT / 2];
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int e = 0; e < NT / 2; ++e) acc[r][e] = 0.f;
  uint4 wa[D][RW][3];
  auto load = [&](int d, int i) {
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
      for (int u = 0; u < 3; ++u) wa[d][r][u] = ldg_w(wb[r] + (size_t)i * CHU + u * 32, pol);
  };
#pragma unroll
  for (int d = 0; d < D; ++d)
    if (d < nk) load(d, d);
  bar_consumers(T);  // sg[] visible
  int s = 0, prev = -1;
  uint32_t ph = 0;
  for (int i0 = 0; i0 < nk; i0 += D) {
#pragma unroll
    for (int d = 0; d < D; ++d) {
      const int i = i0 + d;
      if (i < nk) {
        uint32_t a[RW][4][4];
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            const uint4& sv = wa[d][r][kk >> 1];
            const uint4& cv = wa[d][r][2];
            const uint32_t cw32 = kk == 0 ? cv.x : kk == 1 ? cv.y : kk == 2 ? cv.z : cv.w;
            dec8((kk & 1) ? sv.z : sv.x, (kk & 1) ? sv.w : sv.y, cw32, q4, a[r][kk]);
          }
        if (i + D < nk) load(d, i + D);
        mb_wait(full0 + 8 * s, ph, err, dead);
        const uint32_t sx = sbase + s * XB;
        // x at this chunk's exception columns -> xe[slot][token] (before this stage can be released)
        const int e_lo = sg[i], e_hi = sg[i + 1];
        for (int e = e_lo; e < e_hi; ++e) {
          const int col = sg[chmax + 1 + e];
          for (int t = ctid; t < NT; t += T)
            xe[e * NT + t] = *reinterpret_cast<const __nv_bfloat16*>(
                sgen + (swz(sx, t, col >> 3) - sbase) + 2 * (col & 7));
        }
#if ZG_HOPPER
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint64_t db = wg_desc(sx + kk * 32);
#pragma unroll
          for (int r = 0; r < RW; ++r) wgmma_rs<NT>(acc[r], a[r][kk], db);
        }
        wg_commit();
        wg_wait<1>();
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int z = 0; z < 4; ++z) reg_fence_u(a[r][kk][z]);
#else
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
          for (int j = 0; j < NT / 8; j += 2) {
            uint32_t b0, b1, b2, b3;
            const int rb = 8 * (j + (lane >> 4)) + (lane & 7);
            ldsm_x4(swz(sx, rb, 2 * kk + ((lane >> 3) & 1)), b0, b1, b2, b3);
#pragma unroll
            for (int r = 0; r < RW; ++r) {
              mma16816(&acc[r][4 * j], a[r][kk], b0, b1);
              mma16816(&acc[r][4 * j + 4], a[r][kk], b2, b3);
            }
          }
        }
        __syncwarp();
#endif
        if (prev >= 0) mb_arrive(empty0 + 8 * prev);
        prev = s;
        if (++s == stages) { s = 0; ph ^= 1u; }
      }
    }
  }
#if ZG_HOPPER
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int e = 0; e < NT / 2; ++e) reg_fence(acc[r][e]);
#endif
  if (prev >= 0) mb_arrive(empty0 + 8 * prev);
  // ---- epilogue: FP32 partial tile part[t][row] (over the ring), exact exception patch, then store / cluster reduce
  float* part = reinterpret_cast<float*>(sgen);
  bar_consumers(T);  // every consumer is done reading the ring
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int row = (c * RW + r) * 64 + 16 * w4 + g;
#pragma unroll
    for (int j = 0; j < NT / 8; ++j) {
      const int t = 8 * j + 2 * q;
      if (t < M) {
        part[t * BM + row] = acc[r][4 * j];
        part[t * BM + row + 8] = acc[r][4 * j + 2];
      }
      if (t + 1 < M) {
        part[(t + 1) * BM + row] = acc[r][4 * j + 1];
        part[(t + 1) * BM + row + 8] = acc[r][4 * j + 3];
      }
    }
  }
  bar_consumers(T);
  if (np > 0) {
    const int* prow = exg + 2 + chmax + 1 + cap;
    const int* pptr = prow + cap;
    const int* pslot = pptr + cap + 1;
    const int* pbits = pslot + cap;
    for (int it = ctid; it < np * M; it += T) {
      const int p = it / M, t = it - p * M;
      const int row = prow[p];
      float v = part[t * BM + row];
      const int j1 = pptr[p + 1];
      for (int j = pptr[p]; j < j1; ++j) {
        const float xv = __bfloat162float(xe[pslot[j] * NT + t]);
        v = __fadd_rn(v, __fmul_rn(xv, neg_wa));                     // removes x * Wa (the decoded placeholder)
        v = __fadd_rn(v, __fmul_rn(xv, bf2f((uint16_t)pbits[j])));   // adds x * W (exact product)
      }
      part[t * BM + row] = v;
    }
    bar_consumers(T);
  }
  constexpr int R4 = BM / 4;
  const int e4 = M * R4;
  if (S == 1) {
    for (int e = ctid; e < e4; e += T) {
      const float4 a = reinterpret_cast<const float4*>(part)[e];
      const int t = e / R4, row = (e - t * R4) * 4;
      __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
      uint2 v2;
      v2.x = *reinterpret_cast<uint32_t*>(&lo);
      v2.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(out + (size_t)t * N + n0 + row) = v2;
    }
    return;
  }
  cluster_sync_all();  // all partial tiles of the cluster written and patched
  constexpr int SMAX = 8;
  uint32_t pb[SMAX];
#pragma unroll
  for (int z = 0; z < SMAX; ++z) pb[z] = z < S ? mapa_rank(sbase, z) : 0u;
  const int f0 = (int)((long long)rank * e4 / S), f1 = (int)((long long)(rank + 1) * e4 / S);
  for (int e = f0 + ctid; e < f1; e += T) {
    float4 v[SMAX];
#pragma unroll
    for (int z = 0; z < SMAX; ++z)
      if (z < S) v[z] = ld_dsmem4(pb[z] + (uint32_t)e * 16u);
    float4 a = v[0];
#pragma unroll
    for (int z = 1; z < SMAX; ++z)
      if (z < S) { a.x += v[z].x; a.y += v[z].y; a.z += v[z].z; a.w += v[z].w; }
    const int t = e / R4, row = (e - t * R4) * 4;
    __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
    uint2 v2;
    v2.x = *reinterpret_cast<uint32_t*>(&lo);
    v2.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(out + (size_t)t * N + n0 + row) = v2;
  }
  cluster_sync_all();  // no CTA leaves (and frees its smem) while a peer may still read it
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult qr;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &qr) == cudaSuccess &&
        qr == cudaDriverEntryPointSuccess)
      fn = (EncodeFn)p;
    else
      cudaGetLastError();
  }
  return fn;
}

template <int NT, int RW, int NCW, int D>
int smem_bytes(int stages, int cap, int chmax) {
  constexpr int BM = 64 * RW * NCW, XB = NT * 128;
  const int ring = stages * XB > NT * BM * 4 ? stages * XB : NT * BM * 4;
  return 1024 + ring + cap * NT * 2 + (chmax + 1 + cap) * 4;
}

template <int NT, int RW, int NCW, int D>
int ensure_smem(int smem) {
  static int smem_set = 48 * 1024;
  if (smem > smem_set) {
    cudaError_t e = cudaFuncSetAttribute(zg_kernel<NT, RW, NCW, D>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return 2000 + (int)e; }
    smem_set = smem;
  }
  return 0;
}

template <int NT, int RW, int NCW, int D>
int launch(const void* wz, const void* ex, const void* x, void* out, int* err, int M, int N, int K, int S, int stages,
           int cap, int stride, int chmax, uint32_t q4, float neg_wa, int evict, cudaStream_t st) {
  constexpr int BM = 64 * RW * NCW;
  if (M < 1 || M > NT || N % BM || K % 64 || S < 1 || S > 8 || S > K / 64 || stages < 2 || stages > MAXST) return -1;
  if (chmax < (K / 64 + S - 1) / S) return -7;
  if (((uintptr_t)x | (uintptr_t)wz | (uintptr_t)out) & 15) return -3;
  EncodeFn enc = get_encode();
  if (!enc) return -2;
  CUtensorMap mx;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)M};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64u, (cuuint32_t)NT};
    cuuint32_t es[2] = {1u, 1u};
    int r = (int)enc(&mx, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(x), dims, strides, box, es,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r) return 1000 + r;
  }
  const int smem = smem_bytes<NT, RW, NCW, D>(stages, cap, chmax);
  int e2 = ensure_smem<NT, RW, NCW, D>(smem);
  if (e2) return e2;
  auto kern = zg_kernel<NT, RW, NCW, D>;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(N / BM * S), 1, 1);
  cfg.blockDim = dim3((unsigned)(128 * (NCW + 1)), 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  cfg.attrs = at;
  cfg.numAttrs = 0;
  if (S > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = (unsigned)S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.numAttrs = 1;
  }
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, mx, (const uint4*)wz, (const int*)ex, (__nv_bfloat16*)out, err, M, N,
                                     K / 64, S, stages, cap, stride, chmax, q4, neg_wa, evict);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

template <int NT, int RW, int NCW, int D>
int occupancy(int S, int stages, int cap, int chmax) {
  const int smem = smem_bytes<NT, RW, NCW, D>(stages, cap, chmax);
  if (ensure_smem<NT, RW, NCW, D>(smem)) return -1;
  auto kern = zg_kernel<NT, RW, NCW, D>;
  if (S == 1) {
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, 128 * (NCW + 1), smem) != cudaSuccess) {
      cudaGetLastError();
      return -2;
    }
    return nb;
  }
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  cfg.gridDim = dim3((unsigned)(16 * S), 1, 1);
  cfg.blockDim = dim3((unsigned)(128 * (NCW + 1)), 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)S;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, (void*)kern, &cfg) != cudaSuccess) {
    cudaGetLastError();
    return -3;
  }
  return n;
}

// planes -> [N/16][K/64][4 k16 blocks][32 lanes] uint4 A fragments (bit-exact decode check in prepare)
__global__ void zg_decode(const uint4* __restrict__ wz, uint4* __restrict__ outp, int nblk, uint32_t q4) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nblk * 32) return;
  const int bc = i >> 5, lane = i & 31;
  const uint4* p = wz + (size_t)bc * CHU + lane;
  const uint4 s0 = p[0], s1 = p[32], cc = p[64];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint4& sv = k < 2 ? s0 : s1;
    const uint32_t cw = k == 0 ? cc.x : k == 1 ? cc.y : k == 2 ? cc.z : cc.w;
    uint32_t a[4];
    dec8((k & 1) ? sv.z : sv.x, (k & 1) ? sv.w : sv.y, cw, q4, a);
    outp[((size_t)bc * 4 + k) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
  }
}

}  // namespace zg

// variant id -> (NT, RW, NCW, D)
#define ZG_VARIANTS(X) @@VARIANTS@@

int64_t zg_launch(int64_t var, int64_t wz, int64_t ex, int64_t x, int64_t out, int64_t err, int64_t M, int64_t N,
                  int64_t K, int64_t S, int64_t stages, int64_t cap, int64_t stride, int64_t chmax, int64_t q4,
                  double neg_wa, int64_t evict, int64_t stream) {
#define X(VID, NT_, RW_, NCW_, D_)                                                                                  \
  if (var == VID)                                                                                                   \
    return zg::launch<NT_, RW_, NCW_, D_>((const void*)wz, (const void*)ex, (const void*)x, (void*)out, (int*)err,  \
                                          (int)M, (int)N, (int)K, (int)S, (int)stages, (int)cap, (int)stride,       \
                                          (int)chmax, (uint32_t)q4, (float)neg_wa, (int)evict, (cudaStream_t)stream);
  ZG_VARIANTS(X)
#undef X
  return -1000;
}

int64_t zg_occupancy(int64_t var, int64_t S, int64_t stages, int64_t cap, int64_t chmax) {
#define X(VID, NT_, RW_, NCW_, D_) \
  if (var == VID) return zg::occupancy<NT_, RW_, NCW_, D_>((int)S, (int)stages, (int)cap, (int)chmax);
  ZG_VARIANTS(X)
#undef X
  return -1000;
}

int64_t zg_decode_launch(int64_t wz, int64_t outp, int64_t nblk, int64_t q4, int64_t stream) {
  zg::zg_decode<<<(unsigned)((nblk * 32 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
      (const uint4*)wz, (uint4*)outp, (int)nblk, (uint32_t)q4);
  return (int)cudaGetLastError();
}
"""
_ZG_CPP = """
int64_t zg_launch(int64_t var, int64_t wz, int64_t ex, int64_t x, int64_t out, int64_t err, int64_t M, int64_t N,
                  int64_t K, int64_t S, int64_t stages, int64_t cap, int64_t stride, int64_t chmax, int64_t q4,
                  double neg_wa, int64_t evict, int64_t stream);
int64_t zg_occupancy(int64_t var, int64_t S, int64_t stages, int64_t cap, int64_t chmax);
int64_t zg_decode_launch(int64_t wz, int64_t outp, int64_t nblk, int64_t q4, int64_t stream);
"""
# variant id -> (NT, RW, NCW, D): BM = 64 * RW * NCW rows per CTA
ZG_VARS = {0: (128, 1, 1, 2), 1: (128, 1, 1, 4), 2: (128, 1, 2, 2), 3: (128, 1, 1, 3)}
_ZG_SRC = _ZG_SRC.replace("@@WGMMA@@", _zg_gen_mma()).replace(
    "@@VARIANTS@@", " ".join(f"X({v}, {a}, {b}, {c}, {d})" for v, (a, b, c, d) in sorted(ZG_VARS.items())))
ZG_CAP_MAX = 192  # max exceptions per (row tile, K split) group (xe smem: cap x NT x 2 B)
ZG_MAX_RATE = 1e-3
ZG_WEXP_MIN, ZG_WEXP_MAX = -100, 0  # window-position guard on the placeholder's exponent 2q-127 (= lzk / lskc)
_ZG = None
_ZG_ERR = ""


def _zg_build():
    global _ZG, _ZG_ERR
    if _ZG is not None or _ZG_ERR:
        return _ZG
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_ZG_SRC + _ZG_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_zg_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _ZG = load_inline("okc_zg", _ZG_CPP, cuda_sources=_ZG_SRC,
                          functions=["zg_launch", "zg_occupancy", "zg_decode_launch"],
                          extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                          build_directory=bdir, verbose=False)
        print(f"[zg] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _ZG = None
        _ZG_ERR = f"{type(e).__name__}: {str(e)[-400:]}"
        print(f"[zg] BUILD FAILED after {time.time() - t0:.1f}s: {_ZG_ERR}", flush=True)
    return _ZG


def _zg_frag(t):
    """[N, K] -> natural m16n8k16 A-fragment order [N/16, K/64, 4 (k16 block), 32 (lane = 4g + q), 8]: element
    4p + 2h + e of lane (g, q) in k16 block i = row 16 rb + 8h + g, column 64c + 16i + 8p + 2q + e, i.e. registers
    a0..a3 = (row g, k 2q), (row g + 8, k 2q), (row g, k 2q + 8), (row g + 8, k 2q + 8) (a lossless permutation; the low
    bytes / codes of the planes use it)."""
    n, k = t.shape
    v = t.contiguous().view(n // 16, 2, 8, k // 64, 4, 2, 4, 2)  # rb, h, g, c, i, p, q, e
    return v.permute(0, 3, 4, 2, 6, 5, 1, 7).contiguous().view(n // 16, k // 64, 4, 32, 8)


def _zg_encode(w):
    """BF16 [N, K] -> (planes, q, exceptions) or (None, reason). Same 12-bit format and guards as lzk."""
    n, k = w.shape
    if w.dtype != torch.bfloat16 or n % 64 or k % 64 or k > 65535:
        return None, "shape/dtype"
    b = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    if bool(((b >> 7) & 0xFF).eq(255).any()):
        return None, "non-finite weights"
    hi7 = (b >> 8) & 0x7F
    h = torch.bincount(hi7.flatten(), minlength=128).to(torch.int64)
    cs = torch.cat([torch.zeros(1, dtype=torch.int64, device=h.device), h.cumsum(0)])
    q = int((cs[8:128] - cs[:120]).argmax())
    if not (ZG_WEXP_MIN <= 2 * q - 127 <= ZG_WEXP_MAX):
        return None, f"window position (q={q}, 2q-127={2 * q - 127})"
    inw = (hi7 >= q) & (hi7 < q + 8)
    nexc = int((~inw).sum())
    if nexc > ZG_MAX_RATE * n * k:
        return None, f"{nexc} exceptions"
    code = torch.where(inw, (hi7 - q) | (((b >> 15) & 1) << 3), torch.zeros_like(b)).to(torch.uint8)
    low = torch.where(inw, b & 0xFF, torch.zeros_like(b)).to(torch.uint8)
    fl, fc = _zg_frag(low), _zg_frag(code)
    nrb, nch = n // 16, k // 64
    s = fl.view(nrb, nch, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrb, nch, 2, 32, 16)
    cpl = (fc[..., :4] | (fc[..., 4:] << 4)).permute(0, 1, 3, 2, 4).reshape(nrb, nch, 1, 32, 16)
    wz = torch.cat([s, cpl], dim=2).contiguous().view(-1).view(torch.int32)
    del fl, fc, s, cpl, code, low
    rows, cols = (~inw).nonzero(as_tuple=True)  # row-major: sorted by (row, col)
    vals = (b[rows, cols]).to(torch.int32)
    return dict(wz=wz, q=q, q4=q * 0x01010101, neg_wa=-(2.0 ** (2 * q - 127)), nexc=nexc, n=n, k=k, rows=rows,
                cols=cols, vals=vals, geo={}), None


def _zg_verify(w, enc):
    """Decoded planes == the natural-order fragments of W with exceptions at Wa; the exception list holds exactly the
    out-of-window weights with their own BF16 bits."""
    n, k = w.shape
    nblk = (n // 16) * (k // 64)
    dec = torch.empty((n // 16, k // 64, 4, 32, 8), dtype=torch.bfloat16, device=w.device)
    e = _ZG.zg_decode_launch(enc["wz"].data_ptr(), dec.data_ptr(), nblk, enc["q4"], torch.cuda.current_stream().cuda_stream)
    if e:
        return f"decode launch error {e}"
    b = w.contiguous().view(torch.int16)
    hi7 = (b.to(torch.int32) >> 8) & 0x7F
    q = enc["q"]
    inw = (hi7 >= q) & (hi7 < q + 8)
    wa_bits = torch.tensor(q << 8, dtype=torch.int16, device=w.device)
    want = torch.where(inw, b, wa_bits)
    if not torch.equal(dec.view(torch.int16), _zg_frag(want)):
        return "decoded planes differ from the weights"
    rebuilt = want.clone()
    rebuilt[enc["rows"], enc["cols"]] = torch.where(enc["vals"] >= 32768, enc["vals"] - 65536, enc["vals"]).to(torch.int16)
    if not torch.equal(rebuilt, b) or bool(inw[enc["rows"], enc["cols"]].any()) or int((~inw).sum()) != enc["nexc"]:
        return "exception list does not restore the weights"
    if bool((enc["vals"] >> 16).any()):
        return "exception values wider than 16 bits"
    return None


def _zg_geo(enc, bm, s):
    """Exception lists of one geometry (row tile bm, K split s): int32 [G, stride] (see the kernel comment), or None
    when a group holds more than ZG_CAP_MAX exceptions."""
    key = (bm, s)
    if key in enc["geo"]:
        return enc["geo"][key]
    n, k = enc["n"], enc["k"]
    nkb = k // 64
    chmax = -(-nkb // s)
    dev = enc["wz"].device
    rows, cols, vals = enc["rows"], enc["cols"], enc["vals"]
    ng = (n // bm) * s
    clo = torch.tensor([(r * nkb) // s for r in range(s)], device=dev)
    rank = torch.searchsorted(clo, cols // 64, right=True) - 1
    grp = (rows // bm) * s + rank
    cnt = torch.bincount(grp, minlength=ng) if len(rows) else torch.zeros(ng, dtype=torch.int64, device=dev)
    cap = max(int(cnt.max()) if len(rows) else 0, 1)
    if cap > ZG_CAP_MAX:
        enc["geo"][key] = None
        return None
    stride = 2 + chmax + 1 + 5 * cap + 1
    exl = torch.zeros((ng, stride), dtype=torch.int32, device="cpu")
    g_c, r_c, c_c, v_c, rk_c = (t.cpu().tolist() for t in (grp, rows, cols, vals, rank))
    per = {}
    for gg, rr, cc, vv, rk in zip(g_c, r_c, c_c, v_c, rk_c):
        per.setdefault(gg, []).append((rr % bm, cc, vv, rk))
    for gg, lst in per.items():
        rk = gg % s
        kb0 = (rk * nkb) // s
        nk = ((rk + 1) * nkb) // s - kb0
        byc = sorted(lst, key=lambda z: (z[1], z[0]))  # slot order = column order
        slot = {(z[0], z[1]): i for i, z in enumerate(byc)}
        row = exl[gg]
        row[0] = len(byc)
        gptr = [0] * (nk + 1)
        for z in byc:
            gptr[z[1] // 64 - kb0 + 1] += 1
        for i in range(nk):
            gptr[i + 1] += gptr[i]
        base = 2
        row[base:base + nk + 1] = torch.tensor(gptr, dtype=torch.int32)
        base += chmax + 1
        row[base:base + len(byc)] = torch.tensor([z[1] % 64 for z in byc], dtype=torch.int32)
        base += cap
        byr = sorted(lst, key=lambda z: (z[0], z[1]))
        prow, pptr, pslot, pbits = [], [0], [], []
        for z in byr:
            if not prow or prow[-1] != z[0]:
                if prow:
                    pptr.append(len(pslot))
                prow.append(z[0])
            pslot.append(slot[(z[0], z[1])])
            pbits.append(z[2])
        pptr.append(len(pslot))
        row[1] = len(prow)
        row[base:base + len(prow)] = torch.tensor(prow, dtype=torch.int32)
        base += cap
        row[base:base + len(pptr)] = torch.tensor(pptr, dtype=torch.int32)
        base += cap + 1
        row[base:base + len(pslot)] = torch.tensor(pslot, dtype=torch.int32)
        base += cap
        row[base:base + len(pbits)] = torch.tensor(pbits, dtype=torch.int32)
    for gg in range(ng):  # empty groups still need their (all-zero) gather CSR: already zero
        pass
    r = (exl.to(dev).contiguous(), cap, stride, chmax)
    enc["geo"][key] = r
    return r


# zg cfg = (var, S, stages, evict)
def _zg_ok(m, n, k, cfg):
    var, s, st, ev = cfg
    if _ZG is None or var not in ZG_VARS:
        return False
    nt, rw, ncw, d = ZG_VARS[var]
    return 1 <= m <= nt and n % (64 * rw * ncw) == 0 and k % 64 == 0 and 1 <= s <= min(8, k // 64) and 2 <= st <= 8


def _zg_run(cfg, x, enc, n, state):
    var, s, st, ev = cfg
    m, k = x.shape
    nt, rw, ncw, d = ZG_VARS[var]
    exl, cap, stride, chmax = enc["geo"][(64 * rw * ncw, s)]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    e = _ZG.zg_launch(var, enc["wz"].data_ptr(), exl.data_ptr(), x.data_ptr(), out.data_ptr(), state["zg_err"].data_ptr(),
                      m, n, k, s, st, cap, stride, chmax, enc["q4"], enc["neg_wa"], ev,
                      torch.cuda.current_stream().cuda_stream)
    if e:
        raise RuntimeError(f"zg_launch {cfg} m={m} n={n}: error {e}")
    return out


def _zg_fmt(c):
    var, s, st, ev = c[1]
    nt, rw, ncw, d = ZG_VARS.get(var, (0, 0, 0, 0))
    return f"G{var}:{64 * rw * ncw}x{nt}s{s}d{d}st{st}{'e' if ev else ''}"


# ======== appended: zg_int.py (dev/r10)
# ================================================================ zg dispatch: frozen table (+ optional in-prepare A/B)
# A (layer, bucket) uses zg only if the frozen ZG_TABLE says so (or, ZG_TUNE, it wins a same-run cold-L2 graph-replay A/B
# on this GPU by >= ZG_MARGIN) AND it is correct here: at the bucket's m and a smaller m of the bucket, twice, rel. error
# vs FP64 within 5e-3 and not above F.linear's by more than PREC_RATIO, finite, no pipeline error flag, one-hot probe
# rows on exception columns bit-exact. The previous entry stays the fallback (non-contiguous / misaligned x, m above
# the tile, layer not compressed).
ZG_TUNE = False
ZG_MARGIN = 0.3  # us
ZG_BUDGET_S = 230.0  # seconds since prepare() started
ZG_TABLE: dict = {}  # (layer, bucket) -> ("zg", (var, S, stages, evict))
ZG_SHAPES = [("unpooler", 128), ("pooler", 128), ("qkv_gate", 128), ("o", 128)]

_run_zg_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "zg":
        m, k = x.shape
        enc = state.get("zg", {}).get(layer)
        cfg = choice[1]
        ok = enc is not None and x.is_contiguous() and x.data_ptr() % 16 == 0 and _zg_ok(m, n, k, cfg)
        if ok:
            nt, rw, ncw, d = ZG_VARS[cfg[0]]
            ok = n == enc["n"] and enc["geo"].get((64 * rw * ncw, cfg[1])) is not None
        if not ok:
            b = next((bb for bb in M_BUCKETS if m <= bb), M_BUCKETS[-1])
            inc = state.get("zg_inc", {}).get((layer, b), _default_choice(layer, m))
            return _run_zg_base(inc, layer, x, n, state, slot)
        return _zg_run(cfg, x, enc, n, state)
    return _run_zg_base(choice, layer, x, n, state, slot)


_fmt_zg_base = _fmt


def _fmt(c):
    return _zg_fmt(c) if c[0] == "zg" else _fmt_zg_base(c)


def _zg_enc(state, weights, layer):
    zs = state.setdefault("zg", {})
    if layer in zs:
        return zs[layer]
    w = weights[layer]
    t0 = time.time()
    enc, why = _zg_encode(w)
    if enc is not None:
        why = _zg_verify(w, enc)
    if why is not None:
        print(f"[zg] {layer}: PLAIN ({why})", flush=True)
        zs[layer] = None
        return None
    print(f"[zg] {layer}: q{enc['q']} exc {enc['nexc']} ({enc['nexc'] / w.numel() * 100:.4f}%) {time.time() - t0:.2f}s",
          flush=True)
    zs[layer] = enc
    return enc


def _zg_check(c, layer, m, n, state, weights, gen):
    """'' if config c is correct for (layer, m) here (see the section comment), else why."""
    w = weights[layer][:n]
    k = w.shape[1]
    enc = state["zg"][layer]
    i = M_BUCKETS.index(m)
    lo = M_BUCKETS[i - 1] + 1 if i else 1
    cols = enc["cols"][:256].tolist()
    for mm in sorted({m, lo + (m - lo) // 3}):
        x = torch.randn((mm, k), generator=gen, device=w.device)
        pr = list(range(0, mm, 3))
        for j, r in enumerate(pr):
            x[r].zero_()
            cc = int(cols[(j * 7919) % len(cols)]) if cols else (r * 7919) % k
            x[r, cc] = (-1) ** j * 2.0 ** (3 + j % 5)
        x = x.to(torch.bfloat16)
        ref = x.double() @ w.double().T
        rb = ref.to(torch.bfloat16).double()
        eb = float((F.linear(x, w).double() - rb).norm() / rb.norm())
        for _ in range(2):
            state["zg_err"].zero_()
            o = _run(c, layer, x, n, state)
            torch.cuda.synchronize()
            if int(state["zg_err"].max()):
                return f"pipeline error flag m{mm}"
            if o.dtype != torch.bfloat16 or tuple(o.shape) != (mm, n) or not bool(torch.isfinite(o).all()):
                return f"bad output m{mm}"
            ec = float((o.double() - rb).norm() / rb.norm())
            if not (ec < 5e-3 and ec <= max(PREC_FLOOR, PREC_RATIO * eb)):
                return f"err m{mm} {ec:.1e} (F.linear {eb:.1e})"
            if not torch.equal(o[pr], ref[pr].to(torch.bfloat16)):
                return f"probe rows m{mm}"
    return ""


def _zg_geo_ok(layer, m, n, cfg, state):
    enc = state.get("zg", {}).get(layer)
    if enc is None or not _zg_ok(m, n, enc["k"], cfg):
        return False
    var, s, st, ev = cfg
    nt, rw, ncw, d = ZG_VARS[var]
    geo = _zg_geo(enc, 64 * rw * ncw, s)
    if geo is None:
        return False
    occ = _ZG.zg_occupancy(var, s, st, geo[1], geo[3])
    ctas = n // (64 * rw * ncw) * s
    return occ >= 1 and (s == 1 or occ * s >= min(ctas, NUM_SMS))


def _zg_cands(layer, m, n, k, state):
    out = []
    for var, (nt, rw, ncw, d) in ZG_VARS.items():
        bm = 64 * rw * ncw
        for s in (1, 2, 3, 4, 6, 8):
            ctas = n // bm * s
            if ctas < 60 or ctas > 270 or s > k // 64 // 2:
                continue
            for st in (4, 6):
                for ev in (1, 0):
                    c = ("zg", (var, s, st, ev))
                    if _zg_geo_ok(layer, m, n, c[1], state):
                        out.append(c)
    return out


def _zg_adopt(state, key, c):
    state.setdefault("zg_inc", {})[key] = state["table"][key]
    state["table"][key] = c
    state["prec_alt"].pop(key, None)


def _zg_apply(state, weights, table):
    gen = torch.Generator(device=weights["router"].device).manual_seed(97531)
    for key, c in table.items():
        layer, m = key
        n = _n_for(layer, m, weights[layer].shape[0])
        if _zg_enc(state, weights, layer) is None or not _zg_geo_ok(layer, m, n, c[1], state):
            print(f"[zg] frozen {key} {_fmt(c)} cannot run here; keeping {_fmt(state['table'][key])}", flush=True)
            continue
        try:
            e = _zg_check(c, layer, m, n, state, weights, gen)
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            print(f"[zg] frozen {key} {_fmt(c)} wrong here ({e}); keeping {_fmt(state['table'][key])}", flush=True)
            continue
        _zg_adopt(state, key, c)


def _zg_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(11235)
    table = state["table"]
    for layer, m in ZG_SHAPES:
        if time.time() - t_start > ZG_BUDGET_S - 15:
            print(f"ZG BUDGET at {layer} m{m}", flush=True)
            break
        if _zg_enc(state, weights, layer) is None:
            continue
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        inc = table[(layer, m)]
        x = _synthetic_x(m, k, gen, flush.device)
        res, bad = [], []
        try:
            res.append([_graph_time(lambda: _run(inc, layer, x, n, state), flush, 7), inc])
        except Exception as ex:  # noqa: BLE001
            print(f"ZG {layer[:3]}{m} incumbent failed {type(ex).__name__}", flush=True)
            torch.cuda.synchronize()
            continue
        for c in _zg_cands(layer, m, n, k, state):
            if time.time() - t_start > ZG_BUDGET_S - 8:
                break
            try:
                e = _zg_check(c, layer, m, n, state, weights, gen)
                if e:
                    bad.append(f"{_fmt(c)}:{e}")
                    continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 7), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:60]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:4] + [r for r in res[4:] if r[1] == inc]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (top[0][0] < t_inc - ZG_MARGIN):
            win = inc
        if win != inc:
            _zg_adopt(state, (layer, m), win)
        allr = sorted(res, key=lambda r: r[0])
        print(f"ZG {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
              + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:5]) + f" -> {_fmt(win)}"
              + (" | " + " ".join(f"{t:.1f}:{_fmt(c)}" for t, c in allr[4:14]) if len(allr) > 4 else "")
              + (f" | bad {' '.join(bad[:4])}" if bad else ""), flush=True)


def _zg_post(state, weights, t_start):
    if not (ZG_TUNE or ZG_TABLE) or _zg_build() is None:
        return
    state["zg_err"] = torch.zeros(4, dtype=torch.int32, device=weights["router"].device)
    _zg_apply(state, weights, ZG_TABLE)
    if ZG_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _zg_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[zg] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    used = {(l, c[1]) for (l, _), c in state["table"].items() if c[0] == "zg"}
    zs = {}
    for l, enc in state.get("zg", {}).items():
        cf = [cfg for (ll, cfg) in used if ll == l]
        if enc is None or not cf:
            continue
        geo = {(64 * ZG_VARS[cfg[0]][1] * ZG_VARS[cfg[0]][2], cfg[1]) for cfg in cf}
        zs[l] = {kk: enc[kk] for kk in ("wz", "q", "q4", "neg_wa", "nexc", "n", "k")}
        zs[l]["geo"] = {g: v for g, v in enc["geo"].items() if g in geo}
        zs[l]["cols"] = enc["cols"][:256].clone()
    state["zg"] = zs
    for (l, m), c in state["table"].items():  # warm the smallest m of each zg bucket
        if c[0] == "zg":
            i = M_BUCKETS.index(m)
            lo = M_BUCKETS[i - 1] + 1 if i else 1
            _run(c, l, torch.zeros((lo, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, lo, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[zg-table] " + repr({kk: c for kk, c in sorted(state["table"].items()) if c[0] == "zg"}), flush=True)


_post_prepare_zg_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_zg_base(state, weights, t_start)
    try:
        _zg_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[zg] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()


# ======== appended: lt_r10.py (dev/r10)
# ================================================================ lt: cuBLASLt with an explicit algorithm at m = 128 / 256
# The BF16 m >= 128 shapes run cuBLAS's default heuristic (F.linear / mm on W^T / addmm). cuBLASLt can run any of its
# other algorithms for the same GEMM (same BF16 inputs, FP32 compute, BF16 output): a (layer, bucket) uses one only at
# exactly the bucket's m (other m of the bucket keep the incumbent), only if it is at least as precise as F.linear here
# (rel. error vs FP64 <= max(PREC_FLOOR, PREC_RATIO x F.linear's), finite, one-hot probe rows exact) and only if an
# in-prepare cold-L2 graph-replay A/B (H200) showed it faster. Frozen algorithms are rebuilt from their config
# attributes (cublasLtMatmulAlgoInit + ConfigSetAttribute + AlgoCheck); any that this GPU / library rejects keeps the
# incumbent. Host-only C++ (cpp_sources): cuBLASLt entry points via dlsym from the library torch already loaded.
_LT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <cstring>
#include <dlfcn.h>
#define LT_FNS(X) X(Matmul) X(MatmulAlgoCheck) X(MatmulAlgoConfigGetAttribute) X(MatmulAlgoConfigSetAttribute) X(MatmulAlgoGetHeuristic) X(MatmulAlgoInit) X(MatmulDescCreate) X(MatmulDescSetAttribute) X(MatmulPreferenceCreate) X(MatmulPreferenceDestroy) X(MatmulPreferenceSetAttribute) X(MatrixLayoutCreate)
struct LtApi {
#define LT_DECL_FN(f) decltype(&cublasLt##f) f = nullptr;
  LT_FNS(LT_DECL_FN)
#undef LT_DECL_FN
};
static LtApi& lt_api() {
  static LtApi a;
  static bool init = false;
  if (!init) {
    const char* names[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
    void* h = nullptr;
    for (const char* n : names)
      if ((h = dlopen(n, RTLD_NOW | RTLD_NOLOAD)) != nullptr) break;
    if (h == nullptr)
      for (const char* n : names)
        if ((h = dlopen(n, RTLD_NOW | RTLD_LOCAL)) != nullptr) break;
    TORCH_CHECK(h != nullptr, "cublasLt: library not found");
#define LT_LOAD_FN(f) a.f = (decltype(&cublasLt##f))dlsym(h, "cublasLt" #f); TORCH_CHECK(a.f != nullptr, "cublasLt: no symbol " #f);
    LT_FNS(LT_LOAD_FN)
#undef LT_LOAD_FN
    init = true;
  }
  return a;
}
#define LTF(f) (lt_api().f)

namespace {
struct LtDesc {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
};
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, LtDesc> g_desc;

void ck(cublasStatus_t s, const char* w) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cublasLt ", w, ": ", (int)s); }

// y[M, N] (row-major) = x[M, K] (row-major) . W^T. Column-major view: C[N, M] = op(A) . B with B = x as [K, M].
// wt = 0: A = W [N, K] row-major = col-major [K, N], op T.  wt = 1: A = W^T [K, N] row-major = col-major [N, K], op N.
LtDesc& desc(int64_t M, int64_t N, int64_t K, int64_t wt) {
  auto key = std::make_tuple(M, N, K, wt);
  auto it = g_desc.find(key);
  if (it != g_desc.end()) return it->second;
  LtDesc d;
  ck(LTF(MatmulDescCreate)(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
  cublasOperation_t ta = wt ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)), "transa");
  ck(LTF(MatmulDescSetAttribute)(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)), "transb");
  if (wt) {
    ck(LTF(MatrixLayoutCreate)(&d.a, CUDA_R_16BF, (uint64_t)N, (uint64_t)K, (int64_t)N), "layout a");
  } else {
    ck(LTF(MatrixLayoutCreate)(&d.a, CUDA_R_16BF, (uint64_t)K, (uint64_t)N, (int64_t)K), "layout a");
  }
  ck(LTF(MatrixLayoutCreate)(&d.b, CUDA_R_16BF, (uint64_t)K, (uint64_t)M, (int64_t)K), "layout b");
  ck(LTF(MatrixLayoutCreate)(&d.c, CUDA_R_16BF, (uint64_t)N, (uint64_t)M, (int64_t)N), "layout c");
  return g_desc.emplace(key, d).first->second;
}
}  // namespace

// [n, 72] uint8: per algorithm the 64-byte cublasLtMatmulAlgo_t + its workspace size (uint64)
torch::Tensor lt_algos(int64_t M, int64_t N, int64_t K, int64_t wt, int64_t nreq, int64_t ws_max) {
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  LtDesc& d = desc(M, N, K, wt);
  cublasLtMatmulPreference_t pref;
  ck(LTF(MatmulPreferenceCreate)(&pref), "pref");
  uint64_t wsz = (uint64_t)ws_max;
  ck(LTF(MatmulPreferenceSetAttribute)(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof(wsz)), "pref ws");
  std::vector<cublasLtMatmulHeuristicResult_t> res((size_t)nreq);
  int ret = 0;
  cublasStatus_t st = LTF(MatmulAlgoGetHeuristic)(h, d.op, d.a, d.b, d.c, d.c, pref, (int)nreq, res.data(), &ret);
  LTF(MatmulPreferenceDestroy)(pref);
  ck(st, "heuristic");
  auto out = torch::zeros({(int64_t)ret, (int64_t)72}, torch::kUInt8);
  for (int i = 0; i < ret; ++i) {
    std::memcpy(out.data_ptr<uint8_t>() + i * 72, &res[i].algo, 64);
    uint64_t w = res[i].workspaceSize;
    std::memcpy(out.data_ptr<uint8_t>() + i * 72 + 64, &w, 8);
  }
  return out;
}

// config attributes of an algorithm blob: id, tile, splitK, reduction, cta swizzling, custom option, stages, inner
// shape, cluster shape (int64 each) -> a frozen file rebuilds exactly this algorithm with lt_algo_build
torch::Tensor lt_algo_attrs(torch::Tensor algo) {
  cublasLtMatmulAlgo_t a;
  std::memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  auto out = torch::zeros({(int64_t)9}, torch::kInt64);
  int64_t* o = out.data_ptr<int64_t>();
  size_t wr = 0;
  int32_t i32 = 0; uint32_t u32 = 0; uint16_t u16 = 0;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_ID, &i32, sizeof(i32), &wr), "attr id"); o[0] = i32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &u32, sizeof(u32), &wr), "attr tile"); o[1] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &i32, sizeof(i32), &wr), "attr splitk"); o[2] = i32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &u32, sizeof(u32), &wr), "attr red"); o[3] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &u32, sizeof(u32), &wr), "attr swz"); o[4] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &u32, sizeof(u32), &wr), "attr custom"); o[5] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &u32, sizeof(u32), &wr), "attr stages"); o[6] = u32;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &u16, sizeof(u16), &wr), "attr inner"); o[7] = u16;
  ck(LTF(MatmulAlgoConfigGetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &u16, sizeof(u16), &wr), "attr cluster"); o[8] = u16;
  return out;
}

// rebuild an algorithm from its config attributes for this (M, N, K, wt); [72] blob, or empty if cuBLASLt rejects it
torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs) {
  const int64_t* v = attrs.data_ptr<int64_t>();
  LtDesc& d = desc(M, N, K, wt);
  cublasLtHandle_t h = at::cuda::getCurrentCUDABlasLtHandle();
  cublasLtMatmulAlgo_t a;
  if (LTF(MatmulAlgoInit)(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                          (int)v[0], &a) != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({(int64_t)0}, torch::kUInt8);
  uint32_t u32; int32_t i32; uint16_t u16;
  bool ok = true;
  u32 = (uint32_t)v[1]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  i32 = (int32_t)v[2]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &i32, sizeof(i32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[3]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[4]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[5]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u32 = (uint32_t)v[6]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &u32, sizeof(u32)) == CUBLAS_STATUS_SUCCESS;
  u16 = (uint16_t)v[7]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &u16, sizeof(u16)) == CUBLAS_STATUS_SUCCESS;
  u16 = (uint16_t)v[8]; ok &= LTF(MatmulAlgoConfigSetAttribute)(&a, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &u16, sizeof(u16)) == CUBLAS_STATUS_SUCCESS;
  if (!ok) return torch::zeros({(int64_t)0}, torch::kUInt8);
  cublasLtMatmulHeuristicResult_t r;
  if (LTF(MatmulAlgoCheck)(h, d.op, d.a, d.b, d.c, d.c, &a, &r) != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS)
    return torch::zeros({(int64_t)0}, torch::kUInt8);
  auto out = torch::zeros({(int64_t)72}, torch::kUInt8);
  std::memcpy(out.data_ptr<uint8_t>(), &a, 64);
  uint64_t w = r.workspaceSize;
  std::memcpy(out.data_ptr<uint8_t>() + 64, &w, 8);
  return out;
}

// y = x . W^T with algorithm blob `algo`; w is W [N, K] (wt = 0) or W^T [K, N] (wt = 1)
void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, int64_t wt) {
  const int64_t M = x.size(0), K = x.size(1), N = wt ? w.size(1) : w.size(0);
  TORCH_CHECK(algo.numel() == 72 && algo.device().is_cpu(), "lt_gemm: algo blob");
  LtDesc& d = desc(M, N, K, wt);
  cublasLtMatmulAlgo_t a;
  std::memcpy(&a, algo.data_ptr<uint8_t>(), 64);
  uint64_t need;
  std::memcpy(&need, algo.data_ptr<uint8_t>() + 64, 8);
  TORCH_CHECK((uint64_t)ws.numel() >= need, "lt_gemm: workspace");
  const float alpha = 1.f, beta = 0.f;
  ck(LTF(Matmul)(at::cuda::getCurrentCUDABlasLtHandle(), d.op, &alpha, w.data_ptr(), d.a, x.data_ptr(), d.b, &beta,
                 y.data_ptr(), d.c, y.data_ptr(), d.c, &a, ws.data_ptr(), (size_t)ws.numel(),
                 at::cuda::getCurrentCUDAStream()), "matmul");
}
"""
_LT_DECL = ("torch::Tensor lt_algos(int64_t M, int64_t N, int64_t K, int64_t wt, int64_t nreq, int64_t ws_max);\n"
            "torch::Tensor lt_algo_attrs(torch::Tensor algo);\n"
            "torch::Tensor lt_algo_build(int64_t M, int64_t N, int64_t K, int64_t wt, torch::Tensor attrs);\n"
            "void lt_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor algo, torch::Tensor ws, "
            "int64_t wt);")
_LT = {"mod": None, "err": None}
LT_WS_BYTES = 32 * 2**20
LT_TUNE = False
LT_MARGIN = 0.3  # us (same-run cold-L2 graph replay, 25 reps)
LT_BUDGET_S = 225.0  # seconds since prepare() started
LT_NREQ = 48  # heuristic algorithms requested per (shape, layout)
LT_SHAPES = [("pooler", 256), ("qkv_gate", 128), ("pooler", 128), ("qkv_gate", 256), ("unpooler", 128),
             ("unpooler", 256), ("o", 256), ("o", 128)]
LT_FROZEN: dict = {}  # (layer, m) -> (wt, (id, tile, splitK, reduction, swizzle, custom, stages, inner, cluster))


def _lt_module():
    if _LT["mod"] is None and _LT["err"] is None:
        try:
            import hashlib

            from torch.utils.cpp_extension import load_inline

            t0 = time.time()
            tag = hashlib.sha1(_LT_SRC.encode()).hexdigest()[:12]
            # host-only code, compiled as C++ (the judge's nvcc front end crashed on host STL code in a .cu file)
            _LT["mod"] = load_inline(name=f"okc_lt_{tag}", cpp_sources=[_LT_DECL, _LT_SRC], with_cuda=True,
                                     functions=["lt_algos", "lt_algo_attrs", "lt_algo_build", "lt_gemm"],
                                     verbose=False)
            print(f"[lt] built in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            txt = str(e)
            errs = [ln for ln in txt.splitlines() if "error" in ln.lower()][:6]
            _LT["err"] = f"{type(e).__name__}: " + (" | ".join(errs) if errs else txt[-600:])
            print(f"[lt] build failed: {_LT['err'][:1500]}", flush=True)
    return _LT["mod"]


def _lt_wmat(state, layer, wt):
    if not wt:
        return state[layer]
    wts = state.setdefault("lt_wt", {})
    if layer not in wts:
        wts[layer] = state.get("wt", {}).get(layer)
        if wts[layer] is None:
            wts[layer] = state[layer].t().contiguous()  # same BF16 values, transposed layout
    return wts[layer]


_run_lt_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "lt":
        mm, wt, key = choice[1]
        lt = state.get("lt")
        blob = lt["algos"].get(key) if lt is not None else None
        w = _lt_wmat(state, layer, wt) if blob is not None else None
        if blob is None or x.shape[0] != mm or not x.is_contiguous() or (w.shape[1] if wt else w.shape[0]) != n:
            b = next((bb for bb in M_BUCKETS if x.shape[0] <= bb), M_BUCKETS[-1])
            inc = state.get("lt_inc", {}).get((layer, b), _default_choice(layer, x.shape[0]))
            return _run_lt_base(inc, layer, x, n, state, slot)
        y = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
        _LT["mod"].lt_gemm(x, w, y, blob, lt["ws"], wt)
        return y
    return _run_lt_base(choice, layer, x, n, state, slot)


_fmt_lt_base = _fmt


def _fmt(c):
    if c[0] == "lt":
        a = c[1][2][3]
        return f"LT{'t' if c[1][1] else ''}:{a[0]}/{a[1]}/k{a[2]}r{a[3]}/s{a[4]}c{a[5]}/st{a[6]}/cl{a[8]}"
    return _fmt_lt_base(c)


_LT_REF: dict = {}


def _lt_err(c, layer, m, n, state, weights, gen):
    """('' if c is at least as precise as F.linear at m (rel err vs FP64, finite, one-hot probe rows exact), else why,
    choice error, F.linear error)."""
    key = (layer, m, n)
    if key not in _LT_REF:
        w = weights[layer][:n]
        x = _synthetic_x(m, w.shape[1], torch.Generator(device=w.device).manual_seed(4242 + m), w.device)
        ref = x.double() @ w.double().T
        rb = ref.to(torch.bfloat16).double()
        eb = float((F.linear(x, w).double() - rb).norm() / rb.norm())
        _LT_REF[key] = (x, ref.to(torch.bfloat16), rb, eb)
    x, refb, rb, eb = _LT_REF[key]
    out = _run(c, layer, x, n, state)
    torch.cuda.synchronize()
    if out.dtype != torch.bfloat16 or tuple(out.shape) != (m, n) or not bool(torch.isfinite(out).all()):
        return "bad output", 0.0, eb
    ec = float((out.double() - rb).norm() / rb.norm())
    if ec > max(PREC_FLOOR, PREC_RATIO * eb):
        return f"err {ec:.1e} > F.linear {eb:.1e}", ec, eb
    pr = torch.arange(0, m, 5, device=x.device)
    if not torch.equal(out[pr], refb[pr]):
        return "probe rows", ec, eb
    return "", ec, eb


def _lt_add(state, layer, m, n, k, wt, blob):
    """Register an algorithm blob; returns the choice tuple."""
    attrs = tuple(int(v) for v in _LT["mod"].lt_algo_attrs(blob).tolist())
    key = (layer, m, wt, attrs)
    state["lt"]["algos"][key] = blob
    return ("lt", (m, wt, key))


def _lt_cands(state, layer, m, n, k):
    mod = _LT["mod"]
    out, seen = [], set()
    for wt in (0, 1):
        _lt_wmat(state, layer, wt)
        algos = mod.lt_algos(m, n, k, wt, LT_NREQ, LT_WS_BYTES)
        heur = []
        for i in range(algos.shape[0]):
            c = _lt_add(state, layer, m, n, k, wt, algos[i].clone())
            if c[1][2] not in seen:
                seen.add(c[1][2])
                heur.append(c)
        out += heur
        # split-K mutations of the heuristic's first 6 (FP32 reductions only: in place / compute type)
        for c in heur[:6]:
            a = c[1][2][3]
            for sk in (1, 2, 3, 4, 6, 8):
                for red in ((0,) if sk == 1 else (1, 2)):
                    na = a[:2] + (sk, red) + a[4:]
                    key = (layer, m, wt, na)
                    if key in seen:
                        continue
                    seen.add(key)
                    blob = mod.lt_algo_build(m, n, k, wt, torch.tensor(na, dtype=torch.int64))
                    if blob.numel() == 72:
                        out.append(_lt_add(state, layer, m, n, k, wt, blob))
    return out


def _lt_sweep(state, weights, t_start, flush):
    gen = torch.Generator(device=flush.device).manual_seed(24680)
    table = state["table"]
    for layer, m in LT_SHAPES:
        if time.time() - t_start > LT_BUDGET_S - 12:
            print(f"LT BUDGET at {layer} m{m}", flush=True)
            break
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        inc = table[(layer, m)]
        x = _synthetic_x(m, k, gen, flush.device)
        try:
            cands = _lt_cands(state, layer, m, n, k)
        except Exception as ex:  # noqa: BLE001
            print(f"LT {layer[:3]}{m} cands FAILED {type(ex).__name__}: {str(ex)[:160]}", flush=True)
            torch.cuda.synchronize()
            continue
        alts = [("cublas",), ("cublas_t",), ("addmm",)]
        res, bad = [], []
        for c in [inc] + [a for a in alts if a != inc] + cands:
            if time.time() - t_start > LT_BUDGET_S - 6:
                break
            try:
                if c[0] == "cublas_t" and layer not in state.get("wt", {}):
                    state.setdefault("wt", {})[layer] = _lt_wmat(state, layer, 1)
                if c != inc:
                    e, _, _ = _lt_err(c, layer, m, n, state, weights, gen)
                    if e:
                        bad.append(f"{_fmt(c)}:{e}")
                        continue
                res.append([_graph_time(lambda c=c: _run(c, layer, x, n, state), flush, 5), c])
            except Exception as ex:  # noqa: BLE001
                bad.append(f"{_fmt(c)}:{type(ex).__name__}:{str(ex)[:50]}")
                torch.cuda.synchronize()
        res.sort(key=lambda r: r[0])
        top = res[:6] + [r for r in res[6:] if r[1] in [inc] + alts]
        for r in top:
            r[0] = _graph_time(lambda c=r[1]: _run(c, layer, x, n, state), flush, 25)
        top.sort(key=lambda r: r[0])
        t_inc = next((t for t, c in top if c == inc), float("nan"))
        win = top[0][1] if top else inc
        if win != inc and not (win[0] == "lt" and top[0][0] < t_inc - LT_MARGIN):
            win = inc
        if win != inc:
            state.setdefault("lt_inc", {})[(layer, m)] = inc
            table[(layer, m)] = win
        ref_t = {c[0]: t for t, c in top if c[0] != "lt"}
        print(f"LT {layer[:3]}{m} inc={t_inc:.2f}:{_fmt(inc)} n={len(res)} bad={len(bad)} | "
              + " ".join(f"{t:.2f}:{_fmt(c)}" for t, c in top[:7]) + f" -> {_fmt(win)}"
              + " | lib " + " ".join(f"{kk}={v:.2f}" for kk, v in ref_t.items())
              + (f" | bad {' '.join(bad[:3])}" if bad else ""), flush=True)


def _lt_apply(state, weights):
    gen = torch.Generator(device=weights["router"].device).manual_seed(13579)
    lines = []
    for (layer, m), (wt, attrs) in sorted(LT_FROZEN.items()):
        n_full, k = weights[layer].shape
        n = _n_for(layer, m, n_full)
        try:
            _lt_wmat(state, layer, wt)
            blob = _LT["mod"].lt_algo_build(m, n, k, wt, torch.tensor(attrs, dtype=torch.int64))
            if blob.numel() != 72:
                lines.append(f"{layer[:3]}{m}: rejected here")
                continue
            c = _lt_add(state, layer, m, n, k, wt, blob)
            e, ec, eb = _lt_err(c, layer, m, n, state, weights, gen)
            e = e or _lt_err(c, layer, m, n, state, weights, gen)[0]
        except Exception as ex:  # noqa: BLE001
            e = f"{type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
        if e:
            lines.append(f"{layer[:3]}{m}: kept {_fmt(state['table'][(layer, m)])} ({e})")
            continue
        state.setdefault("lt_inc", {})[(layer, m)] = state["table"][(layer, m)]
        state["table"][(layer, m)] = c
        lines.append(f"{layer[:3]}{m}: lt {_fmt(c)} err {ec:.1e} (F.linear {eb:.1e})")
    print("[lt] " + "; ".join(lines), flush=True)


def _lt_post(state, weights, t_start):
    if not (LT_TUNE or LT_FROZEN) or _lt_module() is None:
        return
    state["lt"] = {"algos": {}, "ws": torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=weights["router"].device)}
    state["lt_wt0"] = set(state.get("wt", {}))  # transposed copies the earlier stages keep (their fallbacks use them)
    if LT_FROZEN:
        _lt_apply(state, weights)
    if LT_TUNE:
        flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=weights["router"].device)
        try:
            _lt_sweep(state, weights, t_start, flush)
        except Exception as e:  # noqa: BLE001
            print(f"[lt] sweep FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            torch.cuda.synchronize()
        del flush
    used = {c[1][2] for c in state["table"].values() if c[0] == "lt"}
    state["lt"]["algos"] = {kk: v for kk, v in state["lt"]["algos"].items() if kk in used}
    if not used:
        state.pop("lt", None)
    _LT_REF.clear()
    inc_items = list(state["table"].items()) + list(state.get("lt_inc", {}).items())
    inc_all = [c for _, c in inc_items]
    keep_t = state.pop("lt_wt0", set()) | {l for (l, _), c in inc_items if c[0] == "cublas_t"}
    state["wt"] = {l: w for l, w in state.get("wt", {}).items() if l in keep_t}
    lw = {c[1][2][0] for c in inc_all if c[0] == "lt" and c[1][1]}
    state["lt_wt"] = {l: w for l, w in state.get("lt_wt", {}).items() if l in lw}
    for (l, m), c in state["table"].items():  # warm every lt entry and its incumbent (other m of the bucket)
        if c[0] == "lt":
            _run(c, l, torch.zeros((m, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, m, weights[l].shape[0]), state)
            _run(c, l, torch.zeros((m - 1, weights[l].shape[1]), device=weights[l].device, dtype=torch.bfloat16),
                 _n_for(l, m - 1, weights[l].shape[0]), state)
    torch.cuda.synchronize()
    print("[lt-table] " + repr({kk: (c[1][1], c[1][2][3]) for kk, c in sorted(state["table"].items())
                                if c[0] == "lt"}), flush=True)
    print("[table+lt] " + "; ".join(f"{l[:3]}{m}:{_fmt(c)}" for (l, m), c in sorted(state["table"].items())),
          flush=True)


_post_prepare_lt_base = _post_prepare


def _post_prepare(state, weights, t_start):
    _post_prepare_lt_base(state, weights, t_start)
    try:
        _lt_post(state, weights, t_start)
    except Exception as e:  # noqa: BLE001
        print(f"[lt] post FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
        torch.cuda.synchronize()


# ======== appended: r10 lab switches (zg sweep first, then the LT sweep)
ZG_TUNE = True
ZG_BUDGET_S = 170.0
LT_TUNE = True
LT_BUDGET_S = 215.0
