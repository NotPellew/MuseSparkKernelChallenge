# h200: source module (not a submission): wg kernel + glue, appended to base_r3f1 by dev/r5/mk_r5a.py / mkfinal_r5.py
# ================================================================ r5: wg -- Hopper swap-AB wgmma GEMM for BF16 m >= 64 (CUDA via load_inline)
# out[m, N] = x[m, K] @ W[N, K]^T with W rows on the wgmma M side (64 rows per consumer warpgroup, RW row blocks each)
# and all m tokens on the wgmma N side (NT = 128 / 256), so every W byte is read from DRAM exactly once.
# W and x tiles (64 k each, 128B swizzle) arrive by TMA into an mbarrier ring (one producer thread, NCW consumer
# warpgroups). Split-K over S CTAs per row tile: each CTA writes its FP32 partial tile to a slot of a global workspace,
# bumps a per-tile monotonic arrival counter (all CTAs are co-resident: the launcher checks grid <= SMs x occupancy)
# and, once all S arrived, sums a 1/S slice of the tile over the S slots in fixed order (deterministic) into BF16.
# S = 1 writes BF16 straight from the accumulators. One kernel, no memset.
# Off Hopper (the local sm_120 test GPU) the consumer step runs as an mma.sync + ldmatrix emulation over the same
# swizzled smem tiles and the same accumulator layout, so everything but the wgmma instructions is testable there.
# Every mbarrier / counter wait is bounded: a broken pipeline sets an error flag and finishes (garbage output, rejected
# by prepare()'s check) instead of hanging.


def _wg_gen_mma():
    src = []
    for n in (8, 16, 32, 64, 128, 256):
        nr = n // 2
        regs = ", ".join("%" + str(i) for i in range(nr))
        cons = ", ".join('"+f"(d[' + str(i) + '])' for i in range(nr))
        src.append(
            "__device__ __forceinline__ void wgmma_n" + str(n) + "(float* d, uint64_t da, uint64_t db) {\n"
            '  asm volatile("{\\n.reg .pred p;\\nsetp.ne.b32 p, %' + str(nr + 2) + ', 0;\\n"\n'
            '               "wgmma.mma_async.sync.aligned.m64n' + str(n) + 'k16.f32.bf16.bf16 {' + regs + '}, %'
            + str(nr) + ', %' + str(nr + 1) + ', p, 1, 1, 0, 0;\\n}\\n"\n'
            "               : " + cons + '\n               : "l"(da), "l"(db), "r"(1));\n}\n')
    return "\n".join(src)


_WG_SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>

namespace wg {

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WG_HOPPER 1
#else
#define WG_HOPPER 0
#endif

constexpr int WG_MAX_STAGES = 12;
constexpr long long WG_TIMEOUT = 1ll << 29;  // cycles (~0.27 s at 1.98 GHz)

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
    if (clock64() - t0 > WG_TIMEOUT) { dead = true; atomicOr(err, 1); return; }
  }
}
__device__ __forceinline__ uint64_t pol_make(int kind) {
  uint64_t p;
  if (kind == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol,
                                      bool hint) {
  if (hint)
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                 " [%0], [%1, {%3, %4}], [%2], %5;"
                 :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
  else
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                 :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
// 1-D bulk copy global -> shared (contiguous bytes), completes on the mbarrier's transaction count
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol, bool hint) {
  if (hint)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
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
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
template <typename T>
__device__ __forceinline__ T cvt_out(float v) {
  if constexpr (std::is_same<T, float>::value) return v;
  else return __float2bfloat16_rn(v);
}
__device__ __forceinline__ void bar_consumers(int n) { asm volatile("bar.sync 1, %0;" :: "r"(n) : "memory"); }

#if WG_HOPPER
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r) :: "memory"); }
// K-major operand tile in smem, 128B swizzle, rows of 128 B, 8-row groups 1024 B apart (SBO), tile 1024-B aligned
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
@@WGMMA@@
template <int NT>
__device__ __forceinline__ void wgmma_nt(float* d, uint64_t da, uint64_t db) {
  if constexpr (NT == 8) wgmma_n8(d, da, db);
  else if constexpr (NT == 16) wgmma_n16(d, da, db);
  else if constexpr (NT == 32) wgmma_n32(d, da, db);
  else if constexpr (NT == 64) wgmma_n64(d, da, db);
  else if constexpr (NT == 128) wgmma_n128(d, da, db);
  else wgmma_n256(d, da, db);
}
#else
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// address of 16-B chunk ch of row `row` in a 128B-swizzled tile whose base is 1024-B aligned (what TMA wrote)
__device__ __forceinline__ uint32_t swz(uint32_t base, int row, int ch) {
  return base + row * 128 + ((ch ^ (row & 7)) << 4);
}
#endif

// HL = 1: router, W = BF16 hi + lo (two tiles per stage, both accumulated into one FP32 accumulator), FP32 out
template <int NT, int RW, int NCW, int HL>
__global__ void __launch_bounds__(128 * (NCW + 1), 1)
wg_kernel(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmL,
          const __grid_constant__ CUtensorMap tmX, const uint8_t* wpk, const uint8_t* wlpk, void* out_, float* ws,
          unsigned* cnt, int* err, int M, int N, int nkb, int S, int stages, int evict) {
  constexpr int BM = 64 * RW * NCW, NW = HL ? 2 : 1;
  constexpr int WBYTES = BM * 128, XBYTES = NT * 128, SBYTES = NW * WBYTES + XBYTES;
  using OutT = typename std::conditional<HL != 0, float, __nv_bfloat16>::type;
  OutT* out = reinterpret_cast<OutT*>(out_);
  extern __shared__ uint8_t wg_smem_raw[];
  __shared__ __align__(8) uint64_t bars[2 * WG_MAX_STAGES];
  const uint32_t sbase = (su32(wg_smem_raw) + 1023u) & ~1023u;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile = blockIdx.x / S, sp = blockIdx.x - tile * S;
  const int kb0 = (int)((long long)sp * nkb / S), kb1 = (int)((long long)(sp + 1) * nkb / S);
  const int nk = kb1 - kb0;
  const int n0 = tile * BM;
  const uint32_t full0 = su32(&bars[0]), empty0 = su32(&bars[WG_MAX_STAGES]);
  bool dead = false;
  if (tid == 0) {
    for (int i = 0; i < stages; ++i) {
      mb_init(full0 + 8 * i, 1);
      mb_init(empty0 + 8 * i, 128 * NCW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (warp < 4) {  // producer warpgroup: one thread issues the TMA ring
    if (tid == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmW)) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmX)) : "memory");
      if (HL) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmL)) : "memory");
      const uint64_t pw = pol_make(1), px = pol_make(2);
      int s = 0;
      uint32_t ph = 0;
      for (int i = 0; i < ((evict & 64) ? 0 : nk); ++i) {
        mb_wait(empty0 + 8 * s, ph ^ 1u, err, dead);
        const uint32_t fb = full0 + 8 * s, dst = sbase + s * SBYTES;
        mb_expect(fb, SBYTES);
        const int k = (kb0 + i) * 64;
        if (evict & 4) {  // W prepacked: 64-row x 64-k blocks of 8 KB, [N/64][K/64], already 128B-swizzled
#pragma unroll
          for (int b = 0; b < BM / 64; ++b) {
            const size_t off = ((size_t)(n0 / 64 + b) * nkb + (kb0 + i)) * 8192;
            bulk_g2s(dst + b * 8192, wpk + off, 8192, fb, pw, (evict & 1) != 0);
            if (HL) bulk_g2s(dst + WBYTES + b * 8192, wlpk + off, 8192, fb, pw, (evict & 1) != 0);
          }
        } else {
          tma2d(dst, &tmW, fb, k, n0, pw, (evict & 1) != 0);
          if (HL) tma2d(dst + WBYTES, &tmL, fb, k, n0, pw, (evict & 1) != 0);
        }
        tma2d(dst + NW * WBYTES, &tmX, fb, k, 0, px, (evict & 2) != 0);
        if (++s == stages) { s = 0; ph ^= 1u; }
      }
    }
    if ((evict & 128) && S > 1) {  // cluster split-K: every thread of every CTA takes part in both cluster barriers
      cluster_sync_all();
      cluster_sync_all();
    }
    return;
  }
  // consumer warpgroups
  const int cw = warp - 4, c = cw >> 2, w4 = cw & 3, ctid = tid - 128;
  float acc[RW][NT / 2];
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int e = 0; e < NT / 2; ++e) acc[r][e] = 0.f;
  int s = 0, prev = -1;
  uint32_t ph = 0;
  for (int i = 0; i < ((evict & 64) ? 0 : nk); ++i) {
    mb_wait(full0 + 8 * s, ph, err, dead);
    const uint32_t sw = sbase + s * SBYTES + c * RW * 8192, sx = sbase + s * SBYTES + NW * WBYTES;
#if WG_HOPPER
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint64_t db = wg_desc(sx + kk * 32);
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        wgmma_nt<NT>(acc[r], wg_desc(sw + r * 8192 + kk * 32), db);
        if (HL) wgmma_nt<NT>(acc[r], wg_desc(sw + WBYTES + r * 8192 + kk * 32), db);
      }
    }
    wg_commit();
    wg_wait<1>();
#else
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int r = 0; r < RW; ++r) {
        uint32_t a0, a1, a2, a3, l0 = 0, l1 = 0, l2 = 0, l3 = 0;
        const int ra = r * 64 + 16 * w4 + (lane & 7) + 8 * ((lane >> 3) & 1);
        ldsm_x4(swz(sw, ra, 2 * kk + (lane >> 4)), a0, a1, a2, a3);
        if (HL) ldsm_x4(swz(sw + WBYTES, ra, 2 * kk + (lane >> 4)), l0, l1, l2, l3);
#pragma unroll
        for (int j = 0; j + 1 < NT / 8; j += 2) {
          uint32_t b0, b1, b2, b3;
          const int rb = 8 * (j + (lane >> 4)) + (lane & 7);
          ldsm_x4(swz(sx, rb, 2 * kk + ((lane >> 3) & 1)), b0, b1, b2, b3);
          mma16816(&acc[r][4 * j], a0, a1, a2, a3, b0, b1);
          mma16816(&acc[r][4 * j + 4], a0, a1, a2, a3, b2, b3);
          if (HL) {
            mma16816(&acc[r][4 * j], l0, l1, l2, l3, b0, b1);
            mma16816(&acc[r][4 * j + 4], l0, l1, l2, l3, b2, b3);
          }
        }
        if constexpr ((NT / 8) % 2 == 1) {
          constexpr int j = NT / 8 - 1;
          uint32_t b0, b1;
          ldsm_x2(swz(sx, 8 * j + (lane & 7), 2 * kk + ((lane >> 3) & 1)), b0, b1);
          mma16816(&acc[r][4 * j], a0, a1, a2, a3, b0, b1);
          if (HL) mma16816(&acc[r][4 * j], l0, l1, l2, l3, b0, b1);
        }
      }
    }
    __syncwarp();
#endif
    if (prev >= 0) mb_arrive(empty0 + 8 * prev);
    prev = s;
    if (++s == stages) { s = 0; ph ^= 1u; }
  }
#if WG_HOPPER
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int e = 0; e < NT / 2; ++e) reg_fence(acc[r][e]);
#endif
  const int g = lane >> 2, q4 = lane & 3;
  if (S == 1) {
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = n0 + (c * RW + r) * 64 + 16 * w4 + g;
#pragma unroll
      for (int j = 0; j < NT / 8; ++j) {
        const int t = 8 * j + 2 * q4;
        if (t < M) {
          out[(size_t)t * N + row] = cvt_out<OutT>(acc[r][4 * j]);
          out[(size_t)t * N + row + 8] = cvt_out<OutT>(acc[r][4 * j + 2]);
        }
        if (t + 1 < M) {
          out[(size_t)(t + 1) * N + row] = cvt_out<OutT>(acc[r][4 * j + 1]);
          out[(size_t)(t + 1) * N + row + 8] = cvt_out<OutT>(acc[r][4 * j + 3]);
        }
      }
    }
    return;
  }
  constexpr int R4 = BM / 4;
  if (evict & 128) {  // split-K over the S CTAs of this cluster (rank = sp), reduced through DSMEM
    float* part = reinterpret_cast<float*>(wg_smem_raw + (sbase - su32(wg_smem_raw)));
    bar_consumers(128 * NCW);  // every consumer warp is done reading the ring before it is overwritten
#pragma unroll
    for (int r = 0; r < RW; ++r) {
      const int row = (c * RW + r) * 64 + 16 * w4 + g;
#pragma unroll
      for (int j = 0; j < NT / 8; ++j) {
        const int t = 8 * j + 2 * q4;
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
    cluster_sync_all();  // all partial tiles of the cluster written (release / acquire at cluster scope)
    constexpr int T = 128 * NCW, SMAX = 16;
    uint32_t pb[SMAX];
#pragma unroll
    for (int z = 0; z < SMAX; ++z) pb[z] = z < S ? mapa_rank(sbase, z) : 0u;
    const int e4 = M * R4;
    const int e0 = (int)((long long)sp * e4 / S), e1 = (int)((long long)(sp + 1) * e4 / S);
    for (int e = e0 + ctid; e < e1; e += T) {
      float4 v[SMAX];
#pragma unroll
      for (int z = 0; z < SMAX; ++z)
        if (z < S) v[z] = ld_dsmem4(pb[z] + (uint32_t)e * 16u);
      float4 a = v[0];
#pragma unroll
      for (int z = 1; z < SMAX; ++z)
        if (z < S) { a.x += v[z].x; a.y += v[z].y; a.z += v[z].z; a.w += v[z].w; }
      const int t = e / R4, row = (e - t * R4) * 4;
      if constexpr (HL != 0) {
        *reinterpret_cast<float4*>(out + (size_t)t * N + n0 + row) = a;
      } else {
        __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
        uint2 v2;
        v2.x = *reinterpret_cast<uint32_t*>(&lo);
        v2.y = *reinterpret_cast<uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(out + (size_t)t * N + n0 + row) = v2;
      }
    }
    cluster_sync_all();  // no CTA leaves (and frees its smem) while a peer may still read it
    return;
  }
  // split-K: FP32 partial tile -> slot [t][row] of this (tile, split)
  float* slot = ws + ((size_t)tile * S + sp) * (size_t)(NT * BM);
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const int row = (c * RW + r) * 64 + 16 * w4 + g;
#pragma unroll
    for (int j = 0; j < NT / 8; ++j) {
      const int t = 8 * j + 2 * q4;
      if (t < M) {
        __stcg(slot + t * BM + row, acc[r][4 * j]);
        __stcg(slot + t * BM + row + 8, acc[r][4 * j + 2]);
      }
      if (t + 1 < M) {
        __stcg(slot + (t + 1) * BM + row, acc[r][4 * j + 1]);
        __stcg(slot + (t + 1) * BM + row + 8, acc[r][4 * j + 3]);
      }
    }
  }
  bar_consumers(128 * NCW);
  if (ctid == 0) {
    __threadfence();
    const unsigned old = atomicAdd(cnt + tile, 1u);
    const unsigned target = (old / (unsigned)S + 1u) * (unsigned)S;
    if ((int)(ld_acquire(cnt + tile) - target) < 0) {
      const long long t0 = clock64();
      while ((int)(ld_acquire(cnt + tile) - target) < 0) {
        if (clock64() - t0 > WG_TIMEOUT) { atomicOr(err, 2); break; }
      }
    }
  }
  bar_consumers(128 * NCW);
  const float4* t4 = reinterpret_cast<const float4*>(ws + (size_t)tile * S * (size_t)(NT * BM));
  constexpr int SLOT4 = NT * BM / 4;
  const int e4 = M * R4;
  const int e0 = (int)((long long)sp * e4 / S), e1 = (int)((long long)(sp + 1) * e4 / S);
  if (evict & 16) {
    float4* red = reinterpret_cast<float4*>(wg_smem_raw + (sbase - su32(wg_smem_raw)));
    constexpr int T = 128 * NCW, U = 8;
    const int E = e1 - e0, L = S * E;
    for (int b0 = 0; b0 < L; b0 += T * U) {
      float4 v[U];
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int idx = b0 + u * T + ctid;
        if (idx < L) {
          const int z = idx / E;
          v[u] = __ldcg(t4 + (size_t)z * SLOT4 + e0 + (idx - z * E));
        }
      }
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int idx = b0 + u * T + ctid;
        if (idx < L) red[idx] = v[u];
      }
    }
    bar_consumers(T);
    for (int e = ctid; e < E; e += T) {
      float4 a = red[e];
#pragma unroll 8
      for (int z = 1; z < S; ++z) {
        const float4 b = red[z * E + e];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
      const int ee = e0 + e, t = ee / R4, row = (ee - t * R4) * 4;
      if constexpr (HL != 0) {
        *reinterpret_cast<float4*>(out + (size_t)t * N + n0 + row) = a;
      } else {
        __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
        uint2 v;
        v.x = *reinterpret_cast<uint32_t*>(&lo);
        v.y = *reinterpret_cast<uint32_t*>(&hi);
        *reinterpret_cast<uint2*>(out + (size_t)t * N + n0 + row) = v;
      }
    }
    return;
  }
  for (int e = e0 + ctid; e < e1; e += 128 * NCW) {
    float4 a = __ldcg(t4 + e);
#pragma unroll 4
    for (int z = 1; z < S; ++z) {
      const float4 b = __ldcg(t4 + (size_t)z * SLOT4 + e);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    const int t = e / R4, row = (e - t * R4) * 4;
    if constexpr (HL != 0) {
      *reinterpret_cast<float4*>(out + (size_t)t * N + n0 + row) = a;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y), hi = __floats2bfloat162_rn(a.z, a.w);
      uint2 v;
      v.x = *reinterpret_cast<uint32_t*>(&lo);
      v.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(out + (size_t)t * N + n0 + row) = v;
    }
  }
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                             const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeFn get_encode() {
  static EncodeFn fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess)
      fn = (EncodeFn)p;
    else
      cudaGetLastError();
  }
  return fn;
}

// 2-D bf16 [outer, inner] row-major tensor, box {64 (inner, 128 B), box_outer rows}, 128B swizzle, OOB -> 0
static int make_map(EncodeFn enc, CUtensorMap* m, const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_outer) {
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {inner * 2};
  cuuint32_t box[2] = {64, box_outer};
  cuuint32_t es[2] = {1, 1};
  return (int)enc(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

static int max_smem() {
  static int v = 0;
  if (!v) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    v -= 1024;  // static smem (mbarriers) headroom
  }
  return v;
}

static int num_sms() {
  static int n = 0;
  if (!n) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  }
  return n;
}

template <int NT, int RW, int NCW, int HL>
int launch(const void* w, const void* wl, const void* wpk, const void* wlpk, const void* x, void* out, float* ws,
           unsigned* cnt, int* err, int M, int N, int K, int S, int stages, int evict, cudaStream_t st) {
  constexpr int BM = 64 * RW * NCW, NW = HL ? 2 : 1;
  if (M < 1 || M > NT || N % BM || K % 64 || S < 1 || S > K / 64 || stages < 2 || stages > WG_MAX_STAGES) return -1;
  if (((uintptr_t)w | (uintptr_t)x | (HL ? (uintptr_t)wl : 0)) & 15) return -3;
  if ((evict & 4) && (!wpk || (HL && !wlpk) || (((uintptr_t)wpk | (uintptr_t)wlpk) & 15))) return -4;
  EncodeFn enc = get_encode();
  if (!enc) return -2;
  CUtensorMap mw, ml, mx;
  int r = make_map(enc, &mw, w, (uint64_t)K, (uint64_t)N, BM);
  if (r) return 1000 + r;
  r = make_map(enc, &ml, HL ? wl : w, (uint64_t)K, (uint64_t)N, BM);
  if (r) return 1000 + r;
  r = make_map(enc, &mx, x, (uint64_t)K, (uint64_t)M, NT);
  if (r) return 1000 + r;
  int smem = stages * (NW * BM + NT) * 128 + 1024;
  if ((evict & 128) && S > 1) {
    if (S > 16) return -5;
    const int need = M * BM * 4 + 1024;
    if (need > max_smem()) return -6;
    if (need > smem) smem = need;
    evict &= ~16;
  }
  if ((evict & 16) && S > 1) {  // fast reduce stages the CTA's S x (tile / S) slice of float4 partials in smem
    const int need = (M * (BM / 4) + S) * 16 + 1024;
    if (need > max_smem()) evict &= ~16;  // too big for this GPU: plain reduce
    else if (need > smem) smem = need;
  }
  auto kern = wg_kernel<NT, RW, NCW, HL>;
  static int smem_set = 0;
  cudaError_t e;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return 2000 + (int)e; }
    smem_set = smem;
  }
  const int grid = N / BM * S, threads = 128 * (NCW + 1);
  if (S > 1 && !(evict & 128)) {  // the split-K arrival wait needs every CTA of the grid resident at once
    int nb = 0;
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, threads, smem);
    if (e != cudaSuccess) { cudaGetLastError(); return 3000 + (int)e; }
    if (nb * num_sms() < grid) return 4000 + nb;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid, 1, 1);
  cfg.blockDim = dim3((unsigned)threads, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  cfg.attrs = at;
  cfg.numAttrs = 0;
  if ((evict & 128) && S > 1) {
    static bool np_set = false;
    if (S > 8 && !np_set) {
      e = cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      if (e != cudaSuccess) { cudaGetLastError(); return 5000 + (int)e; }
      np_set = true;
    }
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = (unsigned)S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.numAttrs = 1;
  }
  e = cudaLaunchKernelEx(&cfg, kern, mw, ml, mx, (const uint8_t*)wpk, (const uint8_t*)wlpk, out, ws, cnt, err, M, N,
                         K / 64, S, stages, evict);
  if (e != cudaSuccess) cudaGetLastError();
  return (int)e;
}

}  // namespace wg

// variant id -> (NT tokens per tile, RW m64 row blocks per consumer warpgroup, NCW consumer warpgroups, HL router);
// BM = 64*RW*NCW W rows per tile
#define WG_VARIANTS(X) @@VARIANTS@@

int64_t wg_launch(int64_t var, int64_t w, int64_t wl, int64_t wpk, int64_t wlpk, int64_t x, int64_t out, int64_t ws,
                  int64_t cnt, int64_t err, int64_t M, int64_t N, int64_t K, int64_t S, int64_t stages, int64_t evict,
                  int64_t stream) {
#define X(VID, NT_, RW_, NCW_, HL_)                                                                                   \
  if (var == VID)                                                                                                     \
    return wg::launch<NT_, RW_, NCW_, HL_>((const void*)w, (const void*)wl, (const void*)wpk, (const void*)wlpk,      \
                                           (const void*)x, (void*)out, (float*)ws,                                    \
                                           (unsigned*)cnt, (int*)err, (int)M, (int)N, (int)K, (int)S, (int)stages,   \
                                           (int)evict, (cudaStream_t)stream);
  WG_VARIANTS(X)
#undef X
  return -1000;
}
"""
# variant id -> (NT, RW, NCW, HL); BF16 m128/256: 0-4, BF16 m<=32: 11-17, router (HL): 5-10
WG_VARS = {0: (128, 1, 2, 0), 1: (128, 2, 2, 0), 2: (256, 1, 2, 0), 3: (128, 1, 1, 0), 4: (256, 1, 1, 0),
           5: (32, 1, 1, 1), 6: (64, 1, 1, 1), 7: (128, 1, 1, 1), 8: (256, 1, 1, 1), 9: (128, 1, 2, 1), 10: (16, 1, 1, 1),
           11: (32, 1, 2, 0), 12: (32, 2, 2, 0), 13: (16, 1, 2, 0), 14: (16, 2, 2, 0), 15: (8, 1, 2, 0), 16: (8, 2, 2, 0),
           17: (32, 1, 1, 0), 18: (128, 2, 1, 0), 19: (32, 2, 1, 0), 20: (16, 2, 1, 0), 21: (8, 2, 1, 0),
           22: (128, 2, 1, 1), 23: (32, 2, 1, 1)}
_WG_SRC = _WG_SRC.replace("@@WGMMA@@", _wg_gen_mma()).replace(
    "@@VARIANTS@@", " ".join(f"X({v}, {a}, {b}, {c}, {d})" for v, (a, b, c, d) in sorted(WG_VARS.items())))
_WG_CPP = """
int64_t wg_launch(int64_t var, int64_t w, int64_t wl, int64_t wpk, int64_t wlpk, int64_t x, int64_t out, int64_t ws,
                  int64_t cnt, int64_t err, int64_t M, int64_t N, int64_t K, int64_t S, int64_t stages, int64_t evict,
                  int64_t stream);
"""
WG_WS_FLOATS = 16 * 2**20  # 64 MB split-K partial slots
WG_CNT = 1 << 16  # arrival counters; 256 per (layer, n, cfg) region
_WG = None
_WG_ERR = ""


def _wg_build():
    global _WG, _WG_ERR
    if _WG is not None or _WG_ERR:
        return _WG
    t0 = time.time()
    try:
        import hashlib
        import tempfile

        from torch.utils.cpp_extension import load_inline

        cc = torch.cuda.get_device_capability()
        arch = f"{cc[0]}{cc[1]}" + ("a" if cc[0] >= 9 else "")
        tag = hashlib.md5((_WG_SRC + _WG_CPP).encode()).hexdigest()[:10]
        bdir = os.path.join(tempfile.gettempdir(), f"okc_wg_{arch}_{tag}")
        os.makedirs(bdir, exist_ok=True)
        _WG = load_inline("okc_wg", _WG_CPP, cuda_sources=_WG_SRC, functions=["wg_launch"],
                          extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"],
                          build_directory=bdir, verbose=False)
        print(f"[wg] built in {time.time() - t0:.1f}s for sm_{arch}", flush=True)
    except Exception as e:  # noqa: BLE001
        _WG = None
        _WG_ERR = f"{type(e).__name__}: {str(e)[-400:]}"
        print(f"[wg] BUILD FAILED after {time.time() - t0:.1f}s: {_WG_ERR}", flush=True)
    return _WG


def _wg_bm(var):
    nt, rw, ncw, hl = WG_VARS[var]
    return 64 * rw * ncw


# wg cfg = (var, S, stages, evict)
def _wg_ok(m, n, k, cfg):
    var, sp, st, ev = cfg
    if _WG is None or var not in WG_VARS:
        return False
    nt = WG_VARS[var][0]
    bm = _wg_bm(var)
    return (1 <= m <= nt and n % bm == 0 and k % 64 == 0 and 1 <= sp <= k // 64 and 2 <= st <= 12
            and sp * nt * n <= WG_WS_FLOATS and n // bm <= 256)


def _wg_state(state, dev):
    if "wg_ws" not in state:
        state["wg_ws"] = torch.empty(WG_WS_FLOATS, dtype=torch.float32, device=dev)
        state["wg_cnt"] = torch.zeros(WG_CNT, dtype=torch.int32, device=dev)
        state["wg_err"] = torch.zeros(4, dtype=torch.int32, device=dev)
        state["wg_regs"] = {}


def _wg_pack(w):
    """Lossless permutation of a BF16 [N, K] weight into 64-row x 64-k blocks of 8 KB, ordered [N/64][K/64], each block
    already in the 128B-swizzled smem layout the wgmma descriptors read (16-B chunk c of row r at chunk c ^ (r % 8)), so
    one contiguous 1-D bulk copy per block lands it in smem. A row prefix (the unpooler's 1024-row slice) is a prefix."""
    n, k = w.shape
    r = torch.arange(64, device=w.device)
    cc = torch.arange(8, device=w.device)[None, :] ^ (r[:, None] % 8)
    t = w.view(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    return t[:, :, r[:, None], cc, :].contiguous()


def _wg_packed(state, name):
    pk = state.setdefault("wg_pk", {})
    if name not in pk:
        pk[name] = _wg_pack(state[name])
    return pk[name]


def _wg_region(state, key):
    regs = state["wg_regs"]
    if key not in regs:
        if 256 * (len(regs) + 1) > WG_CNT:
            raise RuntimeError("wg: out of counter regions")
        regs[key] = 256 * len(regs)
    return regs[key]


def _wg_run(cfg, layer, x, n, state):
    var, sp, st, ev = cfg
    m, k = x.shape
    hl = layer == "router"
    names = ("router_hi", "router_lo") if hl else (layer, layer)
    w, wl = state[names[0]], state[names[1]]
    wp = wlp = 0
    if ev & 4:
        wp = _wg_packed(state, names[0]).data_ptr()
        wlp = _wg_packed(state, names[1]).data_ptr()
    out = torch.empty((m, n), dtype=torch.float32 if hl else torch.bfloat16, device=x.device)
    off = _wg_region(state, (layer, n, cfg)) if sp > 1 else 0
    err = _WG.wg_launch(var, w.data_ptr(), wl.data_ptr(), wp, wlp, x.data_ptr(), out.data_ptr(), state["wg_ws"].data_ptr(),
                        state["wg_cnt"].data_ptr() + 4 * off, state["wg_err"].data_ptr(), m, n, k, sp, st, ev,
                        torch.cuda.current_stream().cuda_stream)
    if err:
        raise RuntimeError(f"wg_launch {cfg} m={m} n={n}: error {err}")
    return out


_run_wg_base = _run


def _run(choice, layer, x, n, state, slot=None):
    if choice[0] == "wg":
        m, k = x.shape
        if ("wg_ws" not in state or not x.is_contiguous() or x.data_ptr() % 16 or not _wg_ok(m, n, k, choice[1])
                or bool(WG_VARS[choice[1][0]][3]) != (layer == "router")):
            return _run_wg_base(_default_choice(layer, m), layer, x, n, state)
        return _wg_run(choice[1], layer, x, n, state)
    return _run_wg_base(choice, layer, x, n, state, slot)


_fmt_wg_base = _fmt


def _fmt(c):
    if c[0] == "wg":
        var, sp, st, ev = c[1]
        nt, rw, ncw, hl = WG_VARS.get(var, (0, 0, 0, 0))
        return (f"W{var}:{64 * rw * ncw}x{nt}{'H' if hl else ''}s{sp}st{st}" + ("e" if ev & 1 else "")
                + ("l" if ev & 2 else "") + ("P" if ev & 4 else "") + ("F" if ev & 16 else "") + ("N" if ev & 64 else "") + ("C" if ev & 128 else ""))
    return _fmt_wg_base(c)


_try_choice_wg_base = _try_choice


def _try_choice(choice, layer, x, n, state):
    if choice[0] != "wg":
        return _try_choice_wg_base(choice, layer, x, n, state)
    try:
        _run(choice, layer, x, n, state)
        torch.cuda.synchronize()
        return choice
    except Exception:  # noqa: BLE001
        torch.cuda.synchronize()
        return None
