// wv9_merge.cuh -- split merges of wv9_kernel, ONE WARP PER OUTPUT ROW (device code only; included by wv9.cu, whose
// wv9_forward() launches them).
//
// merge_t<MAXP>  static split: merges the nsplit <= MAXP partials of each request. Partial layout (written by wv9_kernel):
//                slot = (b * nsplit + c) * 128 + row, row = j * 16 + h (block token j, q head h); ws[slot][64] = normalised o,
//                wsl[slot] = base-2 log-sum-exp (-inf for an empty split).
// merge_tu<CH>   token-uniform split (wv9 cfg 2): request b's partials are slots off_b .. off_b + n_b - 1, recomputed here from
//                the step's lengths exactly as wv9::tu_scan does (same tile size tu_bn = the BN the main kernel was compiled with,
//                same G = nsplit, seq, window, L), then merged in chunks of CH with a running max.
// Both finish with RMSNorm(o * v_scale) x sigmoid(gate) -> bf16, like wv9::wv_merge.
//
// Why one warp per row: wv_merge runs one 256-thread CTA per row (B * L * 16 CTAs: 2,048 at B16, 4,096 at B32 = 2-4 waves after the
// main kernel ends, because wv9_kernel holds the whole register file of every SM: ~12 / ~22 us of tail in the judge profile of
// check c94d30f8). Here: 8 rows per CTA, B * L * 2 CTAs = one wave, each lane 2 dims, all partial loads in flight, no shared
// memory, the row's RMSNorm sum by warp shuffles (judge lab 41c942ba: x1.08 / x1.09 at full verify B16 / B32).
//
// PDL contract: launched with programmatic stream serialization right after wv9_kernel (which executes launch_dependents); only
// INPUTS (gate row of qkv, v_scale, seq) are read before griddepcontrol.wait; ws / wsl (wv9_kernel's outputs) only after it, by
// ld.global.cg asm volatile (not hoistable above the wait). tools/pdl_check.py verifies this in the sm_90a SASS.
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
  // TU (token-uniform split, wv9 cfg 2): nsplit = G CTAs in total share the batch's BN-key tiles; request b's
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

constexpr int MT_MAXP = 8;  // static splits per request handled here (more: wv9::wv_merge)

// MAXP = 4 / 8 >= nsplit (the shipped routes need at most 8 splits; only <4> and <8> are instantiated). The partial loads
// are unconditional (a split index past nsplit re-reads split 0 and gets weight 0 below), so all 2 x MAXP loads issue back
// to back before any use (predicated loads were serialized).
// __launch_bounds__(256, 2): without the min-blocks hint ptxas holds the kernel at 32 registers (full occupancy) and
// defers half of the loads behind the exponentials (2+ dependent L2 trips); with it every load is in flight at once
// (sm_90a: 28 / 48 registers for MAXP 4 / 8; the grid B*L*2 still fits one wave).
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
