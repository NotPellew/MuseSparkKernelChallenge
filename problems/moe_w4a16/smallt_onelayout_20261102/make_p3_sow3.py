"""keell/cand_keell_p3_sow3.py = keell/cand_keell_p3_sow2.py (a60ebd60) + one exact-once patch L2. Deterministic.

  L2  At T <= 3 the decode layer's Triton route kernel (_graft_route: top-8 routing, routing weights, local ids and the
      pre-expert RMSNorm of the pooled row) is folded into SOW's prologue ("route mode", okc_run_route). The kernel reads
      the router outputs (pooled BF16 [T, 4096], logits FP32 [T, 256]) plus the router bias, g_preexp and local_start,
      and every CTA computes the routing it needs on chip:
        - compute warps 0 .. T-1: one token each; sigmoid, + bias, top-8 by redux.sync (largest value, lowest expert
          index among equal values), routing weights, local ids; published to the helper warp by a named barrier
          (bar.arrive / bar.sync 3); CTA 0 writes the global ids to the layer's `ids` output, as the Triton kernel did.
        - compute warps T .. 2T-1: one pooled row each; Triton's own sum-of-squares tree, rsqrt, gain; the BF16 x rows go
          to shared memory, where phase A reads them (instead of global xm).
        - the helper warp waits only for the routing (it needs the experts before its first weight issue), never for the
          norm; the norm overlaps the first weight copies.
      Arithmetic is Triton 3.8's for this call on sm_90 (the JIT build with the decode call's specialization; PTX and
      SASS in route/graft_route_sm90jit.*): the same instruction sequence (ex2.approx.f32, div.full.f32,
      rsqrt.approx.ftz.f32, FFMA(S, 2^-12, 1e-5) for div.full(S, 4096) + 1e-5 as ptxas folds it) and the same reduction
      orders (8-weight sum ((w0+w4)+(w2+w6))+((w1+w5)+(w3+w7)); per-lane balanced tree of fma(x_2i, x_2i, x_2i+1^2) over
      x_n = element 256 (n >> 3) + 8 lane + (n & 7), then butterfly 16..1). OKS_RT_TREE=120 selects Triton's sm_120
      order (local identity test only). The plain SOW kernel (okc_run) is the same code as in p3_sow2 (now
      sow_kernel<false>); the decode path takes route mode only for the exact operand types of the _graft_route call
      and otherwise keeps the original launches.

Usage: python3 -I make_p3_sow3.py [--skip L2] [--out NAME]
"""
import argparse
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DEC = HERE.parents[1] / "decode_layer" / "pubbase_20261102" / "keell"
BASE = DEC / "cand_keell_p3_sow2.py"
BASE_MD5 = "a60ebd60e0ebb5f96bf2a3aa45cb5f0d"

P = {}  # name -> list of (old, new, expected_count)

# ---------------------------------------------------------------------------------------------- L2: SOW_SRC (CUDA)
L2_CUDA = [
    (r'''#define OKS_TG_MAX_M 4  // two-group unit order (TG) at M <= this
#endif
''',
     r'''#define OKS_TG_MAX_M 4  // two-group unit order (TG) at M <= this
#endif
#ifndef OKS_RMAX
#define OKS_RMAX 3      // route mode (L2): at most this many tokens per launch
#endif
#ifndef OKS_RT_TREE
#define OKS_RT_TREE 90  // route mode: per-lane sum-of-squares order of Triton's _graft_route on sm_90 (90, the H200)
#endif                  // or on sm_120 (120, local identity test only)
#if OKS_RT_TREE != 90 && OKS_RT_TREE != 120
#error "OKS_RT_TREE is 90 or 120"
#endif
''', 1),
    (r'''static_assert(NS >= 1 && NS <= 6 && NRB >= 2 && NRB <= 8, "ring sizes");
''',
     r'''static_assert(NS >= 1 && NS <= 6 && NRB >= 2 && NRB <= 8, "ring sizes");
constexpr int RMAX = OKS_RMAX;
static_assert(RMAX >= 1 && 2 * RMAX <= NW, "route mode: one routing warp and one norm warp per token");
''', 1),
    (r'''  uint32_t zero;          // always 0 (opaque to the compiler)
};
''',
     r'''  uint32_t zero;          // always 0 (opaque to the compiler)
  // route mode (L2): the router outputs in; routing, routing weights and the pre-expert norm on chip (x, ids, tw unused)
  const __nv_bfloat16* pooled;  // [M][HD] BF16 pooler output
  const float* logits;          // [M][256] FP32 router logits
  const float* rbias;           // [256] FP32 router bias
  const __nv_bfloat16* gpre;    // [HD] pre-expert norm weight (gain BF16(1 + w))
  const int* ls;                // [1] local_start
  int* ids_out;                 // [M][8] global expert ids (written by CTA 0)
  float* dbg_w; int* dbg_l; __nv_bfloat16* dbg_x;  // local identity test only (nullptr in the decode layer)
};
''', 1),
    (r'''  short pjob[EMAX];       // sorted position -> job
};
''',
     r'''  short pjob[EMAX];       // sorted position -> job
};

struct Rt {               // route mode: this CTA's routing (written by compute warps 0 .. M-1 before bar 3)
  int rid[RMAX * 8];      // local expert of entry token * 8 + slot (0 .. 31), -1 = another GPU's expert
  float rw[RMAX * 8];     // routing weight of the entry
};
// route mode: the BF16 pre-expert-normalized rows x [RMAX][HD] follow Rt, 16-byte aligned
constexpr size_t RT_XOFF = ((size_t)NS * SLOT + sizeof(Ctl) + sizeof(Rt) + 15) / 16 * 16;
''', 1),
    (r'''extern __shared__ __align__(1024) unsigned char sow_smem[];
''',
     r'''// ---------------------------------------------------------------- route mode (L2)
// The arithmetic of the decode layer's Triton _graft_route as Triton 3.8 builds it for sm_90 (JIT build with the
// decode call's specialization; its SASS is the reference): sc = 1 / (1 + 2^((logit * -0.17677669) * log2 e)) with
// ex2.approx.f32 and div.full.f32, sel = sc + bias; top-8 = largest sel first, the lowest expert index among equal
// values (+0 == -0); w_k = sc of the k-th pick, weight w_k / ((((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7))) +
// 1e-15) with div.full.f32; local id (id - local_start + 256) % 256 if < 32, else -1. Pre-expert norm of a pooled row:
// lane l holds x_n = element 256 (n >> 3) + 8 l + (n & 7), n = 0..127; per-lane sum of squares in Triton's tree
// (OKS_RT_TREE), butterfly 16, 8, 4, 2, 1; rs = rsqrt.approx.ftz(fma(S, 2^-12, 1e-5)) (ptxas folds div.full(S, 4096)
// + 1e-5 into this one FFMA in Triton's build); x = bf16(rs * p * bf16(1 + g)). No contraction: _rn intrinsics.
__device__ __forceinline__ float rt_ex2(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rt_div(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float rt_rsqrt(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// order-preserving u32 key of a float; -0 and +0 share one key (they compare equal)
__device__ __forceinline__ uint32_t rt_key(float v) {
  uint32_t u = __float_as_uint(v);
  u = u == 0x80000000u ? 0u : u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float rt_lo(uint32_t w) { return __uint_as_float(w << 16); }          // BF16 pair -> FP32
__device__ __forceinline__ float rt_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t rt_word(const uint4& q, int k) { return k == 0 ? q.x : k == 1 ? q.y : k == 2 ? q.z : q.w; }
__device__ __forceinline__ float rt_pair(float a, float b) { return __fmaf_rn(a, a, __fmul_rn(b, b)); }  // a^2 + b^2 as Triton
// sm_90 tree: balanced over adjacent pairs of f_i = fma(x_2i, x_2i, x_2i+1^2) (the two halves of word i & 3 of q[i >> 2]),
// i = B .. B + N - 1; written depth first (same tree, few live values)
template <int N, int B>
__device__ __forceinline__ float rt_t90(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t w = rt_word(q[B >> 2], B & 3);
    return rt_pair(rt_lo(w), rt_hi(w));
  } else {
    return __fadd_rn(rt_t90<N / 2, B>(q), rt_t90<N / 2, B + N / 2>(q));
  }
}
// sm_120 tree (f32x2 pairs): balanced over g_j = fma(x_4j, x_4j, x_4j+2^2) (HI false) or h_j = fma(x_4j+1, x_4j+1,
// x_4j+3^2) (HI true), j = B .. B + N - 1
template <int N, int B, bool HI>
__device__ __forceinline__ float rt_t120(const uint4 (&q)[16]) {
  if constexpr (N == 1) {
    const uint32_t a = rt_word(q[B >> 1], 2 * (B & 1)), b = rt_word(q[B >> 1], 2 * (B & 1) + 1);
    return HI ? rt_pair(rt_hi(a), rt_hi(b)) : rt_pair(rt_lo(a), rt_lo(b));
  } else {
    return __fadd_rn(rt_t120<N / 2, B, HI>(q), rt_t120<N / 2, B + N / 2, HI>(q));
  }
}
// per-lane sum of squares of the lane's 128 values q (16 x 8 BF16)
__device__ __forceinline__ float rt_sumsq(const uint4 (&q)[16]) {
#if OKS_RT_TREE == 90
  return rt_t90<64, 0>(q);
#else
  return __fadd_rn(rt_t120<32, 0, false>(q), rt_t120<32, 0, true>(q));
#endif
}
// routing of token t by one warp (after griddepcontrol.wait); b4 = this lane's router bias (loaded before the wait).
// Lane l holds experts e = 128 h + 4 l + i (h = 0, 1; i = 0..3), slot s = 4 h + i (Triton's layout; any layout gives
// the same picks).
__device__ __forceinline__ void rt_route(const Params& p, Rt& R, int t, int lane, const float4 (&b4)[2]) {
  const float4* lg = reinterpret_cast<const float4*>(p.logits + (size_t)t * 256);
  const float4 l4[2] = {__ldcg(lg + lane), __ldcg(lg + 32 + lane)};
  float sc[8];
  uint32_t key[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float4 lv = l4[s >> 2], bv = b4[s >> 2];
    const int i = s & 3;
    const float lgt = i == 0 ? lv.x : i == 1 ? lv.y : i == 2 ? lv.z : lv.w;
    const float bia = i == 0 ? bv.x : i == 1 ? bv.y : i == 2 ? bv.z : bv.w;
    const float z = __fmul_rn(__fmul_rn(lgt, __uint_as_float(0xBE3504F3u)), __uint_as_float(0x3FB8AA3Bu));
    sc[s] = rt_div(1.f, __fadd_rn(rt_ex2(z), 1.f));
    key[s] = rt_key(__fadd_rn(sc[s], bia));
  }
  int idk[8];
  float vk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint32_t bk = key[0];
    int bs = 0;
#pragma unroll
    for (int s = 1; s < 8; ++s)
      if (key[s] > bk) { bk = key[s]; bs = s; }   // first maximum = this lane's lowest expert among equal values
    float sb = sc[0];
#pragma unroll
    for (int s = 1; s < 8; ++s) sb = bs == s ? sc[s] : sb;
    const uint32_t kmax = __reduce_max_sync(0xffffffffu, bk);
    const int eb = 128 * (bs >> 2) + 4 * lane + (bs & 3);
    const int ek = (int)__reduce_min_sync(0xffffffffu, bk == kmax ? (uint32_t)eb : 0xffffffffu);
    idk[k] = ek;
    vk[k] = __shfl_sync(0xffffffffu, sb, (ek >> 2) & 31);   // sc of the pick, from its lane
#pragma unroll
    for (int s = 0; s < 8; ++s) key[s] = (eb == ek && bs == s) ? 0u : key[s];   // picked: below every value
  }
  const float S = __fadd_rn(__fadd_rn(__fadd_rn(vk[0], vk[4]), __fadd_rn(vk[2], vk[6])),
                            __fadd_rn(__fadd_rn(vk[1], vk[5]), __fadd_rn(vk[3], vk[7])));
  const float den = __fadd_rn(S, __uint_as_float(0x26901D7Du));   // + 1e-15
  const int ls = __ldcg(p.ls);
  if (lane < 8) {
    int id = idk[0];
    float v = vk[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) { id = lane == k ? idk[k] : id; v = lane == k ? vk[k] : v; }
    const float wgt = rt_div(v, den);
    int lid = (id - ls + 256) % 256;
    lid = lid < 32 ? lid : -1;
    R.rid[t * 8 + lane] = lid;
    R.rw[t * 8 + lane] = wgt;
    if (blockIdx.x == 0) {
      p.ids_out[t * 8 + lane] = id;
      if (p.dbg_w != nullptr) { p.dbg_w[t * 8 + lane] = wgt; p.dbg_l[t * 8 + lane] = lid; }
    }
  }
}
// pre-expert norm of pooled row t by one warp (after griddepcontrol.wait) into Xs row t; the g words (same element
// mapping as the pooled words) were prefetched to L1 before the wait
__device__ __forceinline__ void rt_norm(const Params& p, __nv_bfloat16* Xs, int t, int lane) {
  const uint4* src = reinterpret_cast<const uint4*>(p.pooled + (size_t)t * HD) + lane;
  uint4 q[16];
#pragma unroll
  for (int r = 0; r < 16; ++r) q[r] = __ldcg(src + 32 * r);
  float S = rt_sumsq(q);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) S = __fadd_rn(S, __shfl_xor_sync(0xffffffffu, S, o));
  const float rs = rt_rsqrt(__fmaf_rn(S, __uint_as_float(0x39800000u), __uint_as_float(0x3727C5ACu)));
  uint4* dst = reinterpret_cast<uint4*>(Xs + (size_t)t * HD) + lane;
  uint4* dbg = (p.dbg_x != nullptr && blockIdx.x == 0) ? reinterpret_cast<uint4*>(p.dbg_x + (size_t)t * HD) + lane : nullptr;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    const uint4 gq = __ldg(reinterpret_cast<const uint4*>(p.gpre) + 32 * r + lane);
    uint32_t o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t pw = rt_word(q[r], k), gw = rt_word(gq, k);
      const float g0 = bf16r(__fadd_rn(1.f, rt_lo(gw))), g1 = bf16r(__fadd_rn(1.f, rt_hi(gw)));
      const __nv_bfloat162 x2 = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(rs, rt_lo(pw)), g0),
                                                      __fmul_rn(__fmul_rn(rs, rt_hi(pw)), g1));
      o[k] = *reinterpret_cast<const uint32_t*>(&x2);
    }
    const uint4 v = make_uint4(o[0], o[1], o[2], o[3]);
    dst[32 * r] = v;
    if (dbg != nullptr) dbg[32 * r] = v;
  }
}

extern __shared__ __align__(1024) unsigned char sow_smem[];
''', 1),
    (r'''__global__ void __launch_bounds__(NTL, 1) sow_kernel(const __grid_constant__ Params p) {
''',
     r'''template <bool RT>   // RT: route mode (L2)
__global__ void __launch_bounds__(NTL, 1) sow_kernel(const __grid_constant__ Params p) {
''', 1),
    (r'''  Ctl& C = *reinterpret_cast<Ctl*>(ring + NS * SLOT);
  const int M = p.M, E = M * 8, G = gridDim.x;
''',
     r'''  Ctl& C = *reinterpret_cast<Ctl*>(ring + NS * SLOT);
  const int M = p.M, E = M * 8, G = gridDim.x;
  Rt& R = *reinterpret_cast<Rt*>(ring + NS * SLOT + sizeof(Ctl));            // route mode only
  __nv_bfloat16* Xs = reinterpret_cast<__nv_bfloat16*>(ring + RT_XOFF);    // route mode only
''', 1),
    (r'''    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // (no-op without programmatic dependent launch)
    int ev[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { const int i = r * 32 + lane; ev[r] = i < E ? __ldg(p.ids + i) : 0; }
''',
     r'''    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // (no-op without programmatic dependent launch)
    int ev[4];
    if constexpr (RT) {
      // route mode: compute warps 0 .. M-1 publish this CTA's routing in R (bar.arrive 3); the norm is not waited for
      asm volatile("bar.sync 3, %0;\n" ::"r"(32 * (M + 1)) : "memory");
#pragma unroll
      for (int r = 0; r < 4; ++r) { const int i = r * 32 + lane; ev[r] = i < E ? R.rid[i] : 0; }
    } else {
#pragma unroll
      for (int r = 0; r < 4; ++r) { const int i = r * 32 + lane; ev[r] = i < E ? __ldg(p.ids + i) : 0; }
    }
''', 1),
    (r'''  // -------------------------------------------------- compute warps
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // (no-op without programmatic dependent launch)
  for (int li = blockIdx.x * NT + tid; li < M * (HD * 2 / 128); li += G * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
''',
     r'''  // -------------------------------------------------- compute warps
  if constexpr (RT) {
    // route mode: warps 0 .. M-1 route one token each (then bar.arrive 3 to the helper), warps M .. 2M-1 normalize one
    // pooled row each into Xs (read by phase A after bar_all); the weight reads (bias, g) go out before the wait
    float4 b4[2] = {make_float4(0.f, 0.f, 0.f, 0.f), make_float4(0.f, 0.f, 0.f, 0.f)};
    if (warp < M) {
      b4[0] = __ldg(reinterpret_cast<const float4*>(p.rbias) + lane);
      b4[1] = __ldg(reinterpret_cast<const float4*>(p.rbias) + 32 + lane);
    } else if (warp < 2 * M) {
#pragma unroll
      for (int r = 0; r < 16; ++r)
        asm volatile("prefetch.global.L1 [%0];\n" ::"l"(reinterpret_cast<const uint4*>(p.gpre) + 32 * r + lane));
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // (no-op without programmatic dependent launch)
    if (warp < M) {
      rt_route(p, R, warp, lane, b4);
      __syncwarp();
      asm volatile("bar.arrive 3, %0;\n" ::"r"(32 * (M + 1)) : "memory");
    } else if (warp < 2 * M) {
      rt_norm(p, Xs, warp - M, lane);
    }
  } else {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // (no-op without programmatic dependent launch)
    for (int li = blockIdx.x * NT + tid; li < M * (HD * 2 / 128); li += G * NT)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  }
''', 1),
    (r'''        const __nv_bfloat16* row = pb ? p.inter + (size_t)(js + g) * ID : p.x + (size_t)(C.ent[js + g] >> 3) * HD;
        const uint4* src = reinterpret_cast<const uint4*>(row + 512 * warp + 64 * t);
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int k = 0; k < 8; ++k) xr[s][k] = pb ? __ldcg(src + 32 * s + k) : __ldg(src + 32 * s + k);
''',
     r'''        if constexpr (RT) {
          if (pb) {
            const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(js + g) * ID + 512 * warp + 64 * t);
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
              for (int k = 0; k < 8; ++k) xr[s][k] = __ldcg(src + 32 * s + k);
          } else {  // route mode: the normalized x rows are in shared memory
            const uint4* src = reinterpret_cast<const uint4*>(Xs + (size_t)(C.ent[js + g] >> 3) * HD + 512 * warp + 64 * t);
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
              for (int k = 0; k < 8; ++k) xr[s][k] = src[32 * s + k];
          }
        } else {
          const __nv_bfloat16* row = pb ? p.inter + (size_t)(js + g) * ID : p.x + (size_t)(C.ent[js + g] >> 3) * HD;
          const uint4* src = reinterpret_cast<const uint4*>(row + 512 * warp + 64 * t);
#pragma unroll
          for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int k = 0; k < 8; ++k) xr[s][k] = pb ? __ldcg(src + 32 * s + k) : __ldg(src + 32 * s + k);
        }
''', 1),
    (r'''      if (lane == 0) C.fin[warp] = sp >= 0 ? __ldg(p.tw + tk * 8 + warp) * rsqrtf(v * (1.f / HD) + 1e-8f) : 0.f;
''',
     r'''      if (lane == 0)
        C.fin[warp] = sp >= 0 ? (RT ? R.rw[tk * 8 + warp] : __ldg(p.tw + tk * 8 + warp)) * rsqrtf(v * (1.f / HD) + 1e-8f) : 0.f;
''', 1),
    (r'''static size_t oks_smem_bytes() { return 1024 + (size_t)oks::NS * oks::SLOT + sizeof(oks::Ctl); }
''',
     r'''static size_t oks_smem_bytes() { return 1024 + (size_t)oks::NS * oks::SLOT + sizeof(oks::Ctl); }
static size_t oks_smem_bytes_rt() { return 1024 + oks::RT_XOFF + (size_t)oks::RMAX * oks::HD * 2; }
''', 1),
    (r'''  cudaFuncGetAttributes(&a, oks::sow_kernel);
''',
     r'''  cudaFuncGetAttributes(&a, oks::sow_kernel<false>);
''', 1),
    (r'''    const cudaError_t e0 = cudaFuncSetAttribute(sow_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
''',
     r'''    const cudaError_t e0 = cudaFuncSetAttribute(sow_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
''', 1),
    (r'''    const cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sow_kernel, NTL, sm);
''',
     r'''    const cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sow_kernel<false>, NTL, sm);
''', 1),
    (r'''  const cudaError_t err = cudaLaunchKernelEx(&cfg, sow_kernel, p);
  TORCH_CHECK(err == cudaSuccess, "SOW cooperative launch failed: ", cudaGetErrorString(err));
}"""
''',
     r'''  const cudaError_t err = cudaLaunchKernelEx(&cfg, sow_kernel<false>, p);
  TORCH_CHECK(err == cudaSuccess, "SOW cooperative launch failed: ", cudaGetErrorString(err));
}

std::vector<int64_t> okc_attrs_rt() {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, oks::sow_kernel<true>);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)oks_smem_bytes_rt(), 0, 0};
}

// route mode (L2): the decode layer's router outputs in (pooled BF16 [M, 4096], logits FP32 [M, 256], router bias FP32
// [256], g_preexp BF16 [4096], local_start int32 [1]); routing, routing weights and the pre-expert norm run in the
// kernel's prologue; ids_out [M, 8] int32 receives the global expert ids. dbg (local identity test only): {} or
// {weights FP32 [M, 8], local ids int32 [M, 8], x BF16 [M, 4096]}, written by CTA 0.
void okc_run_route(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor pooled, torch::Tensor logits,
                   torch::Tensor bias, torch::Tensor gpre, torch::Tensor ls, torch::Tensor ids_out, torch::Tensor out,
                   int64_t lo, int64_t nloc, int64_t grid, std::vector<torch::Tensor> dbg) {
  using namespace oks;
  const int M = (int)pooled.size(0);
  TORCH_CHECK(M >= 1 && M <= RMAX, "SOW route mode: 1 <= M <= OKS_RMAX");
  TORCH_CHECK(lo == 0 && nloc == 32, "SOW route mode: the 32 local experts from local_start");
  TORCH_CHECK(w.size() > 13, "SOW reads the WGS banks w[12], w[13]");
  TORCH_CHECK(pooled.scalar_type() == torch::kBFloat16 && pooled.dim() == 2 && pooled.size(1) == HD && pooled.is_contiguous(),
              "SOW route: pooled BF16 [M, 4096]");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32 && logits.dim() == 2 && logits.size(0) == M && logits.size(1) == 256 &&
              logits.is_contiguous(), "SOW route: logits FP32 [M, 256]");
  TORCH_CHECK(bias.scalar_type() == torch::kFloat32 && bias.numel() == 256 && bias.is_contiguous(), "SOW route: bias FP32 [256]");
  TORCH_CHECK(gpre.scalar_type() == torch::kBFloat16 && gpre.numel() == HD && gpre.is_contiguous(), "SOW route: g_preexp BF16 [4096]");
  TORCH_CHECK(ls.scalar_type() == torch::kInt32 && ls.numel() >= 1, "SOW route: local_start int32");
  TORCH_CHECK(ids_out.scalar_type() == torch::kInt32 && ids_out.numel() == (int64_t)M * 8 && ids_out.is_contiguous(),
              "SOW route: ids int32 [M, 8]");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.numel() == (int64_t)M * HD && out.is_contiguous(), "SOW route: out BF16 [M, 4096]");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(pooled.data_ptr()) | reinterpret_cast<uintptr_t>(logits.data_ptr()) |
               reinterpret_cast<uintptr_t>(bias.data_ptr()) | reinterpret_cast<uintptr_t>(gpre.data_ptr())) % 16 == 0,
              "SOW route: 16-byte aligned inputs");
  TORCH_CHECK(dbg.empty() || dbg.size() == 3, "SOW route: dbg is {} or {weights, local ids, x}");
  const size_t abytes = (size_t)w[12].numel() * w[12].element_size(), bbytes = (size_t)w[13].numel() * w[13].element_size();
  TORCH_CHECK(abytes == (size_t)nloc * 512 * STG && bbytes == (size_t)nloc * 256 * STG,
              "SOW: WGS bank size does not match this build's scale regime");
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)CTR_INTS, "SOW scratch[0]");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)EMAX * HD + (size_t)EMAX * 256, "SOW scratch[1]");
  TORCH_CHECK((size_t)scratch[2].numel() >= (size_t)EMAX * ID, "SOW scratch[2]");
  Params p;
  memset(&p, 0, sizeof(p));
  oks_maps(&p.tmAc, &p.tmAs, &p.tmAh, (const unsigned char*)w[12].data_ptr(), (cuuint64_t)nloc * 512);
  oks_maps(&p.tmBc, &p.tmBs, &p.tmBh, (const unsigned char*)w[13].data_ptr(), (cuuint64_t)nloc * 256);
  p.gsA = (const float*)w[2].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.ctr = (int*)scratch[0].data_ptr();
  p.ybuf = (float*)scratch[1].data_ptr();
  p.sspart = p.ybuf + (size_t)EMAX * HD;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  p.M = M; p.lo = 0; p.nloc = 32; p.zero = 0;
  p.pooled = (const __nv_bfloat16*)pooled.data_ptr(); p.logits = (const float*)logits.data_ptr();
  p.rbias = (const float*)bias.data_ptr(); p.gpre = (const __nv_bfloat16*)gpre.data_ptr();
  p.ls = (const int*)ls.data_ptr(); p.ids_out = (int*)ids_out.data_ptr();
  if (dbg.size() == 3) {
    TORCH_CHECK(dbg[0].scalar_type() == torch::kFloat32 && dbg[0].numel() >= (int64_t)M * 8 && dbg[0].is_contiguous() &&
                dbg[1].scalar_type() == torch::kInt32 && dbg[1].numel() >= (int64_t)M * 8 && dbg[1].is_contiguous() &&
                dbg[2].scalar_type() == torch::kBFloat16 && dbg[2].numel() >= (int64_t)M * HD && dbg[2].is_contiguous() &&
                reinterpret_cast<uintptr_t>(dbg[2].data_ptr()) % 16 == 0, "SOW route: dbg tensors");
    p.dbg_w = (float*)dbg[0].data_ptr(); p.dbg_l = (int*)dbg[1].data_ptr(); p.dbg_x = (__nv_bfloat16*)dbg[2].data_ptr();
  }
  const size_t sm = oks_smem_bytes_rt();
  static bool attr = false;
  static int occ = 0;
  if (!attr) {
    const cudaError_t e0 = cudaFuncSetAttribute(sow_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    TORCH_CHECK(e0 == cudaSuccess, "SOW route smem attribute failed");
    const cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sow_kernel<true>, NTL, sm);
    TORCH_CHECK(o0 == cudaSuccess && occ >= 1, "SOW route requires one resident CTA per SM with its dynamic smem");
    attr = true;
  }
  int dev = 0, nsm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  TORCH_CHECK(grid >= 1 && grid <= (int64_t)occ * nsm, "SOW: the cooperative grid must be co-resident");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(NTL);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[2];
  int na = 0;
  if (g_oks_pdl) {
    attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  attrs[na].id = cudaLaunchAttributeCooperative;
  attrs[na++].val.cooperative = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = na;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, sow_kernel<true>, p);
  TORCH_CHECK(err == cudaSuccess, "SOW route cooperative launch failed: ", cudaGetErrorString(err));
}"""
''', 1),
]

# ---------------------------------------------------------------------------------------------- L2: Python glue
L2_PY = [
    ('''void okc_set_pdl(int64_t on);
std::vector<int64_t> okc_attrs();
"""
_SOW_EXTS = {}
''',
     '''void okc_set_pdl(int64_t on);
std::vector<int64_t> okc_attrs();
void okc_run_route(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor pooled, torch::Tensor logits,
                   torch::Tensor bias, torch::Tensor gpre, torch::Tensor ls, torch::Tensor ids_out, torch::Tensor out,
                   int64_t lo, int64_t nloc, int64_t grid, std::vector<torch::Tensor> dbg);
std::vector<int64_t> okc_attrs_rt();
"""
_SOW_EXTS = {}
''', 1),
    ('''            functions=["okc_run", "okc_set_pdl", "okc_attrs"],
''',
     '''            functions=["okc_run", "okc_set_pdl", "okc_attrs", "okc_run_route", "okc_attrs_rt"],
''', 1),
    ('''    def okc_set_pdl(self, on):
        return self._ext.okc_set_pdl(on)

    def __deepcopy__(self, memo):
        return self
''',
     '''    def okc_set_pdl(self, on):
        return self._ext.okc_set_pdl(on)

    def okc_run_route(self, w, pooled, logits, bias, gpre, ls, ids_out, out, lo, nloc, grid, dbg=()):
        """route mode (L2): routing + pre-expert norm in SOW's prologue; ids_out receives the global expert ids"""
        return self._ext.okc_run_route(w, self._scratch, pooled, logits, bias, gpre, ls, ids_out, out, lo, nloc, grid,
                                       list(dbg))

    def __deepcopy__(self, memo):
        return self
''', 1),
    ('''_sow_parent_prepare = prepare
''',
     '''# ---- NotPellew L2 (make_p3_sow3.py): T <= SOW_RT_MAX_T folds the _graft_route launch into SOW's prologue. Route mode
# reproduces that call's outputs bit for bit (ids, weights, local ids, the normalized x; Triton 3.8's sm_90 arithmetic,
# see SOW_SRC "route mode"); ids still reach the layer's output (written by SOW's CTA 0); the weights, local ids and
# x stay on chip.
SOW_RT = True
SOW_RT_MAX_T = 3   # = OKS_RMAX of the SOW build


def _sow_rt_ok(T, state, pooled, logits, data, use_ma):
    """Route mode only where the folded kernel reproduces the _graft_route call exactly: T <= SOW_RT_MAX_T, the agent
    backend with SOW installed, and the operand types and shapes that call is specialized for (metadata checks only)."""
    if not (SOW_RT and use_ma and T <= min(SOW_MAX_T, SOW_RT_MAX_T) and state.get("sow") is not None):
        return False
    b, g, ls = state.get("bias"), state.get("g_preexp"), data.get("local_start")
    return (b is not None and g is not None and ls is not None
            and pooled.dtype == torch.bfloat16 and tuple(pooled.shape) == (T, D_EXPERT) and pooled.is_contiguous()
            and logits.dtype == torch.float32 and tuple(logits.shape) == (T, N_EXPERTS) and logits.is_contiguous()
            and b.dtype == torch.float32 and b.numel() == N_EXPERTS and b.is_contiguous()
            and g.dtype == torch.bfloat16 and g.numel() == D_EXPERT and g.is_contiguous()
            and ls.dtype == torch.int32 and ls.numel() == 1 and ls.device == pooled.device)


_sow_parent_prepare = prepare
''', 1),
    ('''    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if S == -1:
        pooled, logits = P
        _graft_al(pooled, logits, xm, ids, wts, lids)
        if T in (16, 32):
''',
     '''    xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    sow_rt = None   # NotPellew L2: (pooled, logits) when SOW routes in its prologue
    if S == -1:
        pooled, logits = P
        _graft_al(pooled, logits, xm, ids, wts, lids)
        if T in (16, 32):
''', 1),
    ('''        else:
            _graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, num_warps=4 if T > 32 else 1, launch_pdl=True)
''',
     '''        elif _sow_rt_ok(T, state, pooled, logits, data, use_ma):
            sow_rt = (pooled, logits)   # no route launch: SOW computes the ids, weights and normalized x itself
        else:
            _graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
                             data["local_start"], lids, SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, num_warps=4 if T > 32 else 1, launch_pdl=True)
''', 1),
    ('''        if MOE_HAS_PDL:
            ext.okc_set_pdl(1 if _pdl(T) else 0)
        for m0 in range(0, T, _MA_MMAX):
            m1 = min(T, m0 + _MA_MMAX)
            ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
                        state["nsm"])
    elif use_marlin:
        m = _marlin_experts(xm, wts, lids, state)
    wu = state["unpool_slice"] if T <= 8 else state["unpool"]
    P = _np_gather_unpool(m, wu, T, state) if T <= 8 else None
''',
     '''        if MOE_HAS_PDL:
            ext.okc_set_pdl(1 if _pdl(T) else 0)
        if sow_rt is not None:   # ext is the layer's SOW (_moe(T <= SOW_MAX_T)); it also writes ids
            ext.okc_run_route(state["ma_w"], sow_rt[0], sow_rt[1], state["bias"], state["g_preexp"], data["local_start"],
                              ids, m, 0, 32, state["nsm"])
        else:
            for m0 in range(0, T, _MA_MMAX):
                m1 = min(T, m0 + _MA_MMAX)
                ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
                            state["nsm"])
    elif use_marlin:
        m = _marlin_experts(xm, wts, lids, state)
    wu = state["unpool_slice"] if T <= 8 else state["unpool"]
    P = _np_gather_unpool(m, wu, T, state) if T <= 8 else None
''', 1),
]

P["L2"] = L2_CUDA + L2_PY
ORDER = ["L2"]
HEADER = [
    "NotPellew p3_sow3 (generator problems/moe_w4a16/smallt_onelayout_20261102/make_p3_sow3.py, 2026-11-02): parent",
    "keell/cand_keell_p3_sow2.py (md5 a60ebd60) + exact-once patch {applied}: at T <= 3 the _graft_route launch is",
    "folded into SOW's prologue (route mode: same routing, weights, local ids and normalized x bit for bit, Triton 3.8's",
    "sm_90 arithmetic; ids written by SOW's CTA 0). Details: that generator's docstring.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default="cand_keell_p3_sow3.py")
    args = ap.parse_args()
    skip = {s for s in args.skip.split(",") if s}
    bad = skip - set(ORDER)
    if bad:
        sys.exit(f"unknown patch names {bad}")
    raw = BASE.read_bytes()
    if hashlib.md5(raw).hexdigest() != BASE_MD5:
        sys.exit("base md5 mismatch")
    s = raw.decode()
    applied = []
    for name in ORDER:
        if name in skip:
            continue
        for old, new, want in P[name]:
            n = s.count(old)
            if n != want:
                sys.exit(f"patch {name}: anchor matched {n} times (want {want}): {old[:70]!r}")
            s = s.replace(old, new)
        applied.append(name)
    first, rest = s.split("\n", 1)
    assert first == "# okc: problem=muse_decode_layer"
    hdr = "".join("# " + h.format(applied=",".join(applied) or "(none)") + "\n" for h in HEADER)
    out_text = first + "\n" + hdr + rest
    out = DEC / args.out
    if out.exists() and out.read_text() != out_text:
        sys.exit(f"{out} exists with different content; refusing to overwrite")
    out.write_text(out_text)
    print(out.name, hashlib.md5(out_text.encode()).hexdigest(), len(out_text.encode()), "patches:", ",".join(applied))


if __name__ == "__main__":
    main()
