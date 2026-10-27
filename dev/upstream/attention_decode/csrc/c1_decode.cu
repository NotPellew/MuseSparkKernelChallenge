// c1_decode.cu -- fused gated attention for single-token DECODE (q_len = 1) over a paged FP8 E4M3 KV cache, sm_90a
// (Hopper).  Hq = 16, Hkv = 2, head_dim 64 (TP8 of the Muse Spark layout).  One launch per layer, no helper kernels:
// query/key norm + RoPE, the cache update of the new token, split-K attention, the split merge and the output stage
// (RMSNorm * sigmoid(gate) -> bf16) all happen in dec_kernel.  Plain mma.sync + cp.async (no wgmma / TMA / clusters).
//
// WHAT IT COMPUTES (request b, new token at position seq_b)
//   qkv row b = [ q (16 heads x 64) | k (2 x 64) | v (2 x 64) | gate (16 x 64) ] bf16: the fused projection output
//   (q at column 0, k 1024, v 1152, gate 20 * 64 = 1280).  kc / vc = the fp8 cache [rows][128 B]: ONE 128-byte row holds
//   BOTH kv heads of a token (key = e4m3 * ksc, value = e4m3 * vsc), so a cached token is one K row and one V row and every
//   cached byte is read exactly once for both heads.  pt = page table [B][stride_pt] (page size `page`; the entries of the
//   tokens < seq_b must be valid, the rest is never read), seq = cached tokens per request (the new token follows),
//   loc[b] = cache row of the new token.
//     q' = RMSNorm(q) [+ interleaved RoPE at position seq_b on sliding layers], rounded to E4M3 (as FA3 does); the
//          model's 5.473 qk-scale and the softmax scale 1/8 are folded into sm_log2 (scores are s * sm_log2 * ksc, base 2).
//     k' = RMSNorm(k) [+ RoPE], v' = v; both divided by their cache scale, rounded to E4M3 and STORED in the cache at row
//          loc[b]: the kernel does the cache update of the new token itself (split 0) and attends the new token from
//          shared memory, i.e. through the exact fp8 bytes it stored.
//     o  = softmax(q' K^T) V over the cached keys [lo, seq_b) plus the new token, lo = 0 (full layer) or
//          max(seq_b - (window - 1), 0) (sliding layer: the last `window` keys including the new one); 8 q heads per kv head.
//     out = RMSNorm(o * vsc) * sigmoid(gate) -> bf16 [B, 1, 1024].
//
// SHIPPED INSTANCES (template parameter ST = cp.async ring stages per warp; chosen by the launcher from the opt-in smem)
//   dec_kernel<3>  smem 108,560 B  H100 / H200 (227 KB opt-in): full-layer decode (B16 / B32, 80K context) and every
//                                  untuned decode shape.
//   dec_kernel<2>  smem  75,792 B  small-smem fallback for parts where 3 stages do not fit (~99 KB opt-in, e.g. the local
//                                  RTX 5070 Ti, sm_120): used by the local functional tests, NOT by the H200 routing.
//   (A 4-stage ring needs 141,328 B and leaves one CTA per SM; it is not shipped.)  157 / 156 registers (ST 3 / 2), no spills,
//   a 32-byte stack frame (the slow path of sincosf, RoPE only).
//
// WHY IT IS FAST (decode is HBM-bound: 256 cache bytes per token)
//   * CTA = (split, request): grid (nsplit, B), 128 threads (NW = 4 warps), both kv heads in one CTA.
//   * No CTA barrier inside the main loop.  Each warp streams its own token sub-range of the CTA's chunk
//     (sub = chunk / 4 rounded up to a multiple of 32 tokens) through a PRIVATE cp.async ring of ST stages of 32 tokens
//     (K tile 4 KB + V tile 4 KB; 128-byte rows with the 16-byte chunk index XOR-swizzled by (row & 7)), keeps its own
//     online softmax state and only needs __syncwarp.  Lane l holds the cache row of token 32 i + l (the page-table loads of a
//     tile are issued one loop iteration before its cp.asyncs, so their latency hides behind the previous tile's math);
//     8 shuffles per tile broadcast the rows, each lane copies one 16-byte chunk of K and of V per shuffle.  Rows past the
//     end of the sub-range are zero-filled by cp.async (src-size 0) and masked, so partial tiles never read out of bounds.
//   * QK: mma.sync m16n8k32 e4m3, K fragments straight from ldmatrix.  The 16 MMA rows are the 16 q heads with a
//     BLOCK-DIAGONAL q [16][128 B]: rows 0-7 (kv head 0) hold q in bytes 0..63 and zeros in 64..127, rows 8-15 (kv head 1)
//     the opposite, so one 128-wide contraction yields both kv heads' scores and the K row is used as stored.
//   * Softmax in fp32 with exp2: P' = 2^(s * sc - m + POFF), POFF = 8 keeps small probabilities representable in the
//     f16 P (P' <= 256) and cancels in o / l.  l sums the UNROUNDED fp32 P'.  Lazy rescale: the running o and l are only
//     multiplied by alpha when some row's max changed (__any_sync; skipping a multiply by exactly 1.0 is exact).
//   * PV: mma.sync m16n8k16 f16 (P in f16, V e4m3 -> f16 is exact).  V fragments need no transpose: per 16 tokens x 32 dims
//     a thread does 4 lds32 + 4 prmt + 8 cvt.rn.f16x2.e4m3x2, using a column permutation (n-tile 4 qq + r, column c holds
//     dim 32 qq + 4 c + r) that makes each thread's V bytes contiguous; the C fragment then holds 8 consecutive dims per
//     thread.  Only the diagonal blocks of the 16 x 16 PV product are kept (rows 0-7 x kv head 0 dims, rows 8-15 x kv head 1).
//
// SPLITS AND THE TWO-LEVEL MERGE (no second kernel, no PDL: the kernel is launched with <<<>>> in stream order)
//   The span of a request (page-table capacity, capped at the window) is cut into `nsplit` = grid.x chunks of `chunk` tokens;
//   CTA (s, b) takes [lo + s chunk, min(lo + (s + 1) chunk, seq_b)).  The number of splits a request really needs is
//   nsp = max(ceil((seq_b - lo) / chunk), 1) <= nsplit; CTAs with s >= nsp return at once (before any barrier or counter).
//   After the four warps of a CTA merged their softmax states in smem (-> normalised o [16][64] and the base-2 lse of each
//   row, lse = m + log2(l) - POFF; these buffers, 21,056 B, reuse warp 0's ring), finish() runs the merge:
//     nsp == 1: the epilogue runs directly from smem.
//     else:     1. the CTA writes its partial (o, lse) to slot b * nsplit + s of wso / wsl, __threadfence, __syncthreads,
//                  then thread 0 does atomicAdd on the group counter cnt[b * (maxg + 1) + 1 + s / gs];
//               2. the CTA that arrives LAST in its group (old value == gsize - 1, gsize = min(gs, nsp - group * gs)) merges
//                  the group's gsize partials (lse-weighted, ld.global.cg after a __threadfence) and resets the group
//                  counter to 0;
//               3. if there is one group (ngrp = ceil(nsp / gs) == 1) it runs the epilogue; otherwise it writes the group's
//                  partial to slot b * maxg + group of ws2o / ws2l, fence, and does atomicAdd on cnt[b * (maxg + 1)];
//               4. the last GROUP merger (old value == ngrp - 1) merges the ngrp group partials, resets cnt[b * (maxg + 1)]
//                  to 0 and runs the epilogue: RMSNorm(o * vsc) * sigmoid(gate) -> bf16 (each output element written once).
//   Invariants that make graph replay (and back-to-back launches) safe:
//   (a) The counters self-reset: the CTA that completes a group (level 1) or the whole request (level 2) is the only one
//       left to touch that counter in this launch and sets it back to 0 before it exits, so `cnt` is all zero again at the
//       end of every launch and needs no memset.  It must be zero-initialised once (int32) and hold B * (maxg + 1) entries.
//       One `cnt` buffer must not be used by two launches that can overlap in time (launches on one stream do not: the
//       next starts after this one completed).  A launch that is aborted half-way (device error) leaves it dirty.
//   (b) Every workspace slot that is read was written in the same launch: level 1 reads slots s in [grp gs, grp gs + gsize)
//       with s < nsp (those CTAs ran and wrote before their atomicAdd); level 2 reads groups 0 .. ngrp - 1 <= maxg - 1, each
//       written by that group's last arriver before the level-2 atomicAdd.  So the workspaces need no initialisation.
//   (c) Nobody ever waits for another CTA (last-arriver scheme), so there is no deadlock for any grid size or residency;
//       early-returning CTAs touch no counter.
//   (d) The control flow of finish() depends only on nsp, gs and the broadcast `sflag`, never on a per-thread value, so
//       every __syncthreads is reached by all 128 threads (and `sflag` is rewritten only after a __syncthreads that follows
//       every thread's read of the previous value).
//   ws2o / ws2l are only touched when maxg > 1 (the launcher aliases them to wso / wsl otherwise).
//
// SHIPPED TUNING (H200: 132 SMs; the launcher takes `chunk` and `gs` from the caller)
//   Two CTAs fit one SM with ST = 3 (2 * (108,560 B + 1 KB reserved) <= 228 KB; ST = 4 would leave one), i.e. a "wave" is
//   264 CTAs.  Full-layer decode, batch 16 and 32, 80K context (agentic spread, page size 1, page table 86,001 wide):
//   chunk 5120, gs 32: a request has at most ceil(86,001 / 5120) = 17 splits <= gs, so the group level is the only merge
//   level (maxg = 1, no ws2 traffic).  Judge profile: 99.1 us (B16) / 176.1 us (B32), about 3.3 / 3.7 TB/s of K/V traffic.
//   For untuned decode shapes the caller derives the chunk (muse_attn/routing.py heuristic_c1, gs 16): full layers use the fewest
//   waves of 264 CTAs, `waves = max(1, round(W / (264 * 5120)))` with W = B * span, and the smallest chunk for which all
//   requests still fit, room = waves * 264 - B (a request has at most span / chunk + 1 splits, so W / chunk + B <= waves * 264),
//   chunk = ceil(W / room); a wave that spills a few CTAs into a second one cost 13% at batch 32.  Sliding layers: about one
//   CTA per SM, chunk = ceil(W / 132).  Both are rounded up to a multiple of 128 so the four warps get equal sub-ranges.
//
// INVARIANTS (keep in any edit)
//   (a) `Params` (168 bytes, passed by value) is the layout of the validated build; ptxas schedules the prologue
//       differently for other layouts.  p.L must be 1: the new-token tile has one valid row and finish() writes the 16 rows
//       of token b (L is still a runtime argument of the kernel, see Params).
//   (b) Ring ordering (per warp): cp.async.wait_group + __syncwarp make tile i visible to all lanes, and the refill that
//       follows (tile i + ST - 1) overwrites the stage of tile i - 1, which every lane finished reading in the previous
//       iteration.  cp.async.wait_group 0 precedes the post-loop __syncthreads that lets the merge buffers reuse the rings.
//   (c) The new-token tiles nk / nv are zeroed before use: masked rows get P = 0 but their V bytes still enter the PV
//       mma, so stale shared memory (possibly an E4M3 NaN pattern) must not be there (cp.async zero-fills the ring tiles).
//
// BUILD SWITCHES: none.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

namespace c1 {

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, stride_tok]
  uint8_t* kc;               // [rows, 128] fp8
  uint8_t* vc;
  const int* pt;             // [B, stride_pt]
  const int* seq;            // [B]
  const long long* loc;      // [B*L]
  const float* ksc;
  const float* vsc;
  const float* invf;         // [32]
  __nv_bfloat16* out;        // [B*L, 1024]
  float* wso;                // [B, nsplit, R, 64]   R = ROWS = 16 rows (q heads) per request
  float* wsl;                // [B, nsplit, R]
  float* ws2o;               // [B, maxg, R, 64]
  float* ws2l;               // [B, maxg, R]
  int* cnt;                  // [B, maxg + 1]
  // L = q_len is always 1 in this file, but it stays a runtime member read by the kernel (new_kv8, the new-token tile's
  // row count, finish): the validated build's SASS was generated that way and the launcher sets p.L = 1.
  int stride_tok, stride_pt, page, window, rope, nsplit, chunk, maxg, gs, L;
  float sm_log2, eps;
};

constexpr int NW = 4;                 // warps per CTA
constexpr int TILE_B = 32 * 128;      // one 32-token K (or V) tile
constexpr int NT = NW * 32;           // threads per CTA
constexpr int ROWS = 16;              // output rows of a request = its 16 q heads (R in the Params comments)
constexpr int ND = ROWS * 64 / NT;    // output dims per thread in the merge / epilogue
constexpr int TPR = 64 / ND;          // threads per output row
// dynamic smem of a CTA with an ST-stage ring: ring | q [16][128] | new K, V tiles | sflag
__host__ __device__ constexpr int dec_smem(int st) { return NW * st * 2 * TILE_B + 2048 + 2 * TILE_B + 16; }

DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma_fp8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI void mma_f16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEVI uint32_t cvt_e4m3x2(uint32_t v16) {
  uint32_t r;
  uint16_t h = (uint16_t)v16;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h));
  return r;
}
DEVI float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEVI uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
DEVI uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
DEVI uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// swizzled byte offset of (token row r, 16-byte chunk c) inside a 32 x 128 tile
DEVI uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }

DEVI int row_of(const int* ptr, int tok, int hi, int page) {
  if (tok >= hi) return 0;
  if (page == 1) return __ldg(ptr + tok);
  return __ldg(ptr + tok / page) * page + tok % page;
}

// 8 consecutive bf16 -> float
DEVI void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}

// RMSNorm over a 64-dim head held by 8 consecutive lanes (8 values each), then interleaved RoPE.
DEVI void norm_rope8(float (&x)[8], int c8, float pos, const Params& p, bool rope) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
  if (rope) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float ang = pos * __ldg(p.invf + 4 * c8 + k);
      float sn, cs;
      sincosf(ang, &sn, &cs);
      const float x0 = x[2 * k], x1 = x[2 * k + 1];
      x[2 * k] = x0 * cs - x1 * sn;
      x[2 * k + 1] = x0 * sn + x1 * cs;
    }
  }
}

// One new-token row (token j, which = 0/1 k heads, 2/3 v heads) handled by 8 lanes (c8 = lane & 7):
// k: norm (+RoPE), /k_scale; v: /v_scale; E4M3 -> cache row and the smem new-token tiles.
// (j is always 0 for q_len = 1; the parameter is kept as in the validated build.)
DEVI void new_kv8(const Params& p, int b, int j, int which, int c8, int seq, uint8_t* nk, uint8_t* nv,
                  float ksc, float vsc) {
  const int t = b * p.L + j;
  const int head = which & 1;
  const bool is_k = which < 2;
  const uint4 u = *reinterpret_cast<const uint4*>(p.qkv + (size_t)t * p.stride_tok + 16 * 64 +
                                                   (is_k ? 0 : 128) + head * 64 + 8 * c8);
  float x[8], xn[8];
  bf16x8(u, x);
#pragma unroll
  for (int i = 0; i < 8; i++) xn[i] = x[i];
  norm_rope8(xn, c8, (float)(seq + j), p, p.rope != 0);  // every lane (shuffles are full-warp); used for k only
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; i++) y[i] = is_k ? xn[i] / ksc : x[i] / vsc;
  uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
  const long long row = p.loc[t];
  uint8_t* dst = (is_k ? p.kc : p.vc) + row * 128 + head * 64 + 8 * c8;
  *reinterpret_cast<uint2*>(dst) = w;
  const int col = head * 64 + 8 * c8;  // byte column in the 128-byte row
  uint8_t* tile = is_k ? nk : nv;
  *reinterpret_cast<uint2*>(tile + swz(j, col >> 4) + (col & 15)) = w;
}

// P' = 2^(s*sc - m + POFF): offset so the f16 P keeps small probabilities (P' <= 2^8); cancels in o = PV / l.
constexpr float POFF = 8.f;

// Online-softmax update + PV for one 32-token tile already in smem.
// 16 rows (block-diagonal over both kv heads), acc0 = rows g (dims of kv head 0),
// acc1 = rows g+8 (dims of kv head 1), 8 n-tiles each (2 floats per n-tile kept).
struct DecState {
  float m0, m1, l0, l1;
  float acc0[8][2], acc1[8][2];
};

template <bool MASK>
DEVI void dec_tile(DecState& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int nval, float sc, int lane) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swz(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swz(tok, 4 + mi), r4, r5, r6, r7);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_fp8(s[nt], aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_fp8(s[nt], aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const bool ok = (nt * 8 + 2 * t + e) < nval;  // token held by (thread t, n-tile nt, element e)
        s[nt][e] = ok ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = ok ? s[nt][2 + e] : NEG_INF;
      }
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0 * sc), mn1 = fmaxf(S.m1, mx1 * sc);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {  // lazy rescale (exact)
    S.l0 *= al0;
    S.l1 *= al1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S.acc0[j][0] *= al0;
      S.acc0[j][1] *= al0;
      S.acc1[j][0] *= al1;
      S.acc1[j][1] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  float pp[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    pp[nt][0] = ex2(fmaf(s[nt][0], sc, nb0));
    pp[nt][1] = ex2(fmaf(s[nt][1], sc, nb0));
    pp[nt][2] = ex2(fmaf(s[nt][2], sc, nb1));
    pp[nt][3] = ex2(fmaf(s[nt][3], sc, nb1));
    S.l0 += pp[nt][0] + pp[nt][1];
    S.l1 += pp[nt][2] + pp[nt][3];
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(pp[nt][0], pp[nt][1]);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(pp[nt][2], pp[nt][3]);
  }
#pragma unroll
  for (int ks = 0; ks < 2; ks++) {
    const int T0 = 16 * ks + 2 * t;
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      const int ch = 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      const uint32_t W0 = lds32(vb + swz(T0, ch) + wi);
      const uint32_t W1 = lds32(vb + swz(T0 + 1, ch) + wi);
      const uint32_t W2 = lds32(vb + swz(T0 + 8, ch) + wi);
      const uint32_t W3 = lds32(vb + swz(T0 + 9, ch) + wi);
      const uint32_t xa = prmt(W0, W1, 0x5140), xb = prmt(W0, W1, 0x7362);
      const uint32_t ya = prmt(W2, W3, 0x5140), yb = prmt(W2, W3, 0x7362);
      const uint32_t bb0[4] = {cvt_e4m3x2(xa), cvt_e4m3x2(xa >> 16), cvt_e4m3x2(xb), cvt_e4m3x2(xb >> 16)};
      const uint32_t bb1[4] = {cvt_e4m3x2(ya), cvt_e4m3x2(ya >> 16), cvt_e4m3x2(yb), cvt_e4m3x2(yb >> 16)};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        float d0 = 0.f, d1 = 0.f;
        if (qq < 2) {
          const int j = 4 * qq + r;
          mma_f16(S.acc0[j][0], S.acc0[j][1], d0, d1, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r], bb1[r]);
        } else {
          const int j = 4 * (qq - 2) + r;
          mma_f16(d0, d1, S.acc1[j][0], S.acc1[j][1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r], bb1[r]);
        }
      }
    }
  }
}

// issue the cp.async copies of one 32-token tile (one warp: lane holds the row of token lane)
DEVI void dec_issue(uint32_t kb, uint32_t vb, const uint8_t* kc, const uint8_t* vc, int myrow, int nval, int lane) {
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int tok = 4 * j + (lane >> 3);
    const int row = __shfl_sync(0xffffffffu, myrow, tok);
    const bool ok = tok < nval;
    const int ch = lane & 7;
    const size_t src = (size_t)(ok ? row : 0) * 128 + ch * 16;
    cp_async16(kb + swz(tok, ch), kc + src, ok);
    cp_async16(vb + swz(tok, ch), vc + src, ok);
  }
}

// Merge `count` partials (normalised o [ROWS][64] and base-2 lse [ROWS] per slot, slots slot0 ..) of row r, dims
// [d0, d0 + ND): o = sum_s w_s o_s, w_s = 2^(lse_s - max lse) / sum; lse = max + log2(sum). Slots with lse = -inf weigh 0.
DEVI void merge_rows(const float* wo, const float* wl, int slot0, int count, int r, int d0, float (&o)[ND],
                     float& lse) {
  float mx = NEG_INF;
  for (int s = 0; s < count; s++) mx = fmaxf(mx, __ldcg(wl + (size_t)(slot0 + s) * ROWS + r));
  const float mu = mx == NEG_INF ? 0.f : mx;
  float den = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] = 0.f;
#pragma unroll 4
  for (int s = 0; s < count; s++) {
    const float w = ex2(__ldcg(wl + (size_t)(slot0 + s) * ROWS + r) - mu);
    den += w;
    const float4* src = reinterpret_cast<const float4*>(wo + ((size_t)(slot0 + s) * ROWS + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++) {
      const float4 v = __ldcg(src + i);
      o[4 * i] += w * v.x;
      o[4 * i + 1] += w * v.y;
      o[4 * i + 2] += w * v.z;
      o[4 * i + 3] += w * v.w;
    }
  }
  const float inv = den > 0.f ? 1.f / den : 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] *= inv;
  lse = den > 0.f ? mu + __log2f(den) : NEG_INF;
}

// RMSNorm(o * v_scale) x sigmoid(gate) for row (token tk, q head qh), dims [d0, d0+ND); the row's 64 dims are
// spread over 64/ND lanes adjacent in the warp (xor-reduction over `span` lanes).
DEVI void epilogue(const Params& p, int tk, int qh, int d0, float (&o)[ND], float vsc, bool store) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) {
    o[i] *= vsc;
    ss += o[i] * o[i];
  }
#pragma unroll
  for (int m = 1; m < 64 / ND; m <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  if (!store) return;
  const __nv_bfloat16* gp = p.qkv + (size_t)tk * p.stride_tok + 20 * 64 + qh * 64 + d0;
  __nv_bfloat16* op = p.out + (size_t)tk * 1024 + qh * 64 + d0;
#pragma unroll
  for (int i = 0; i < ND / 8; i++) {
    float gt[8];
    bf16x8(*reinterpret_cast<const uint4*>(gp + 8 * i), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = o[8 * i + 2 * k] * rs / (1.f + __expf(-gt[2 * k]));
      const float y1 = o[8 * i + 2 * k + 1] * rs / (1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    *reinterpret_cast<uint4*>(op + 8 * i) = w;
  }
}

// Split merge + epilogue (protocol in the file header). `fin` [ROWS][64] (normalized o) and `flse` [ROWS] are in smem
// for this CTA's split. NT threads; each thread handles (row, ND dims): r = q head (token 0).
DEVI void finish(const Params& p, int b, int s_id, int nsp, const float* fin, const float* flse, float vsc,
                 int* sflag) {
  const int tid = threadIdx.x;
  const int r = tid / TPR, d0 = (tid % TPR) * ND;
  const int tk = b * p.L + r / 16, qh = r % 16;
  const bool live = (r / 16) < p.L;  // always true for q_len = 1 (L is a runtime argument, see Params)
  float o[ND];
  if (nsp == 1) {
#pragma unroll
    for (int i = 0; i < ND; i++) o[i] = fin[r * 64 + d0 + i];
    epilogue(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {  // this split's partial -> workspace
    const size_t slot = (size_t)b * p.nsplit + s_id;
    float4* dst = reinterpret_cast<float4*>(p.wso + (slot * ROWS + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++)
      dst[i] = make_float4(fin[r * 64 + d0 + 4 * i], fin[r * 64 + d0 + 4 * i + 1], fin[r * 64 + d0 + 4 * i + 2],
                           fin[r * 64 + d0 + 4 * i + 3]);
    if (tid % TPR == 0) p.wsl[slot * ROWS + r] = flse[r];
  }
  __threadfence();
  __syncthreads();
  const int gs = p.gs;
  const int grp = s_id / gs, ngrp = (nsp + gs - 1) / gs;
  const int gsize = min(gs, nsp - grp * gs);
  int* cb = p.cnt + (size_t)b * (p.maxg + 1);
  if (tid == 0) *sflag = atomicAdd(cb + 1 + grp, 1);
  __syncthreads();
  if (*sflag != gsize - 1) return;
  __threadfence();
  float lse;
  merge_rows(p.wso, p.wsl, b * p.nsplit + grp * gs, gsize, r, d0, o, lse);
  if (tid == 0) cb[1 + grp] = 0;
  if (ngrp == 1) {
    epilogue(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {
    const size_t slot2 = (size_t)b * p.maxg + grp;
    float4* dst = reinterpret_cast<float4*>(p.ws2o + (slot2 * ROWS + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++) dst[i] = make_float4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    if (tid % TPR == 0) p.ws2l[slot2 * ROWS + r] = lse;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) *sflag = atomicAdd(cb, 1);
  __syncthreads();
  if (*sflag != ngrp - 1) return;
  __threadfence();
  merge_rows(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);
  if (tid == 0) cb[0] = 0;
  epilogue(p, tk, qh, d0, o, vsc, live);
}

// ------------------------------------------------------------------------------------------- decode kernel
template <int ST>  // cp.async ring stages per warp: 3 (sm_90) or 2 (parts with ~99 KB opt-in shared memory)
__global__ void __launch_bounds__(NW * 32) dec_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int WARP_B = ST * 2 * TILE_B;
  uint8_t* qs = sm + NW * WARP_B;  // [16][128] fp8, block-diagonal
  uint8_t* nk = qs + 2048;         // new-token tiles
  uint8_t* nv = nk + TILE_B;
  int* sflag = reinterpret_cast<int*>(nv + TILE_B);
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;

  const int seq = __ldg(p.seq + b);
  uint4 qraw = make_uint4(0, 0, 0, 0);
  if (tid < 128) qraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)b * p.stride_tok + (tid >> 3) * 64 + 8 * (tid & 7));
  if (s_id == 0 && tid < 16) {  // L2 prefetch of the gate rows (16 heads x 128 B)
    const char* gp = reinterpret_cast<const char*>(p.qkv + (size_t)b * p.stride_tok + 20 * 64 + tid * 64);
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(gp));
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int sub = (((p.chunk + NW - 1) / NW) + 31) & ~31;
  const int w_lo = s_lo + warp * sub, w_hi = min(w_lo + sub, s_hi);
  const int ntiles = w_hi > w_lo ? (w_hi - w_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, w_lo + 32 * k + lane, w_hi, p.page);

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // queries -> block-diagonal E4M3 [16][128]
  if (tid < 128) {
    float x[8];
    bf16x8(qraw, x);
    norm_rope8(x, tid & 7, (float)seq, p, p.rope != 0);
    const int h = tid >> 3;
    const int col = (h >> 3) * 64 + 8 * (tid & 7);
    *reinterpret_cast<uint2*>(qs + h * 128 + col) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
    *reinterpret_cast<uint2*>(qs + h * 128 + (col ^ 64)) = make_uint2(0u, 0u);
  }
  const bool has_new = s_id == 0;
  if (has_new && warp == NW - 1) {
    // zero the new-token tiles, then write the L (=1) new rows
    uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      reinterpret_cast<uint4*>(nk)[lane * 8 + i] = z;
      reinterpret_cast<uint4*>(nv)[lane * 8 + i] = z;
    }
    __syncwarp();
    // lanes 0..31: which = lane >> 3 (k0, k1, v0, v1), c8 = lane & 7
    new_kv8(p, b, 0, lane >> 3, lane & 7, seq, nk, nv, ksc, vsc);
  }
  __syncthreads();
  uint32_t aq[4][4];
#pragma unroll
  for (int kk = 0; kk < 4; kk++) {
    aq[kk][0] = *reinterpret_cast<const uint32_t*>(qs + g * 128 + 32 * kk + 4 * t);
    aq[kk][1] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * 128 + 32 * kk + 4 * t);
    aq[kk][2] = *reinterpret_cast<const uint32_t*>(qs + g * 128 + 32 * kk + 16 + 4 * t);
    aq[kk][3] = *reinterpret_cast<const uint32_t*>(qs + (g + 8) * 128 + 32 * kk + 16 + 4 * t);
  }
  const float sc = p.sm_log2 * ksc;

  DecState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc0[j][0] = S.acc0[j][1] = S.acc1[j][0] = S.acc1[j][1] = 0.f;

  const uint32_t wb = smem_u32(sm + warp * WARP_B);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) dec_issue(wb + k * 2 * TILE_B, wb + k * 2 * TILE_B + TILE_B, p.kc, p.vc, rr[k],
                              w_hi - (w_lo + 32 * k), lane);
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncwarp();
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles)
        dec_issue(wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, p.kc, p.vc, r_ahead, w_hi - (w_lo + 32 * ti),
                  lane);
      cp_commit();
      r_ahead = row_of(ptr, w_lo + 32 * (ti + 1) + lane, w_hi, p.page);
    }
    const int stg = i % ST;
    const int nval = w_hi - (w_lo + 32 * i);
    if (nval >= 32)
      dec_tile<false>(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, 32, sc, lane);
    else
      dec_tile<true>(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, nval, sc, lane);
  }
  cp_wait<0>();
  if (has_new && warp == NW - 1) dec_tile<true>(S, aq, smem_u32(nk), smem_u32(nv), p.L, sc, lane);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);

  // ---- merge the warps (smem: per warp m/l [16][2] and acc [16][64])
  __syncthreads();
  float* mw = reinterpret_cast<float*>(sm);  // [NW][16][2]
  float* aw = mw + NW * 32;                  // [NW][16][64]
  if (t == 0) {
    mw[(warp * 16 + g) * 2] = S.m0;
    mw[(warp * 16 + g) * 2 + 1] = S.l0;
    mw[(warp * 16 + g + 8) * 2] = S.m1;
    mw[(warp * 16 + g + 8) * 2 + 1] = S.l1;
  }
#pragma unroll
  for (int qq = 0; qq < 2; qq++)
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int d = 32 * qq + 8 * t + 4 * e + r;
        aw[(warp * 16 + g) * 64 + d] = S.acc0[4 * qq + r][e];
        aw[(warp * 16 + g + 8) * 64 + d] = S.acc1[4 * qq + r][e];
      }
  __syncthreads();
  float* fin = aw + NW * 16 * 64;  // [16][64]
  float* flse = fin + 16 * 64;     // [16]
  if (tid < 128) {
    const int r = tid >> 3, d0 = 8 * (tid & 7);
    float M = NEG_INF;
#pragma unroll
    for (int w = 0; w < NW; w++) M = fmaxf(M, mw[(w * 16 + r) * 2]);
    const float mu = M == NEG_INF ? 0.f : M;
    float l = 0.f, o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) {
      const float wt = ex2(mw[(w * 16 + r) * 2] - mu);
      l += wt * mw[(w * 16 + r) * 2 + 1];
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += wt * aw[(w * 16 + r) * 64 + d0 + i];
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) fin[r * 64 + d0 + i] = o[i] * inv;
    if ((tid & 7) == 0) flse[r] = l > 0.f ? mu + __log2f(l) - POFF : NEG_INF;
  }
  __syncthreads();
  finish(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

}  // namespace c1

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <climits>

// launches the decode kernel with an ST-stage ring
template <int ST>
static void c1_run(const c1::Params& p, dim3 grid, cudaStream_t stream) {
  constexpr int SMEM = c1::dec_smem(ST);
  static bool attr = false;  // once per process (the device of the first call)
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(c1::dec_kernel<ST>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    attr = true;
  }
  c1::dec_kernel<ST><<<grid, c1::NT, SMEM, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// One decode step (q_len = 1) of the gated attention: dec_kernel only; returns out [B, 1, 1024] bf16 (B = seq.size(0)).
// Arguments (all tensors are CUDA tensors on the current device; B is derived from seq):
//   qkv   [B, D] (or [B, 1, D]) bf16, D >= 2304, unit column stride, 16-byte aligned rows (stride(0) % 8 == 0):
//         q | k | v | gate; row b is read at qkv.stride(0) * b
//   kc,vc fp8 E4M3 caches, contiguous, 128 B per cache row (e.g. [pages, page, 2, 64]); the new token's K/V rows are
//         WRITTEN (row loc[b]), everything else is read-only
//   pt    [B, n_pages] int32 page table, unit column stride, entries of the tokens < seq_b valid.  Its width times `page`
//         is the attended span the grid is sized for (not the data!), so seq_b <= pt.size(1) * page must hold
//   seq   [B] int32 cached tokens per request (the new token is at position seq_b)
//   loc   [B] int64 cache row (page * page_size + offset) of the new token
//   ksc, vsc  float32 scalars on the device: cache scales (value = e4m3 * scale)
//   invf  [32] float32 RoPE inverse frequencies theta^(-2 i / 64); only read when rope is true (pass any [32] tensor otherwise)
//   cnt   persistent ZERO-INITIALISED int32 tensor with >= B * (maxg + 1) entries (maxg <= 256); the kernel
//         resets what it uses, so one buffer serves every launch as long as launches that use it never overlap in time
//         (one stream); see "invariants" in the header
//   page  tokens per cache page (>= 1; the kernel divides by it at run time, page 1 has a fast path)
//   window  0 = full layer, else the sliding-window length (keys seq - window + 1 .. seq)
//   rope  apply interleaved RoPE to q and k (sliding layers)
//   chunk tuning knob: tokens per CTA (split).  Raised to ceil(span / 256) and rounded up to a multiple of 32, so the
//         grid has at most 256 splits per request; choose a multiple of 128 (the four warps get equal ranges), see the header
//   gs    tuning knob: splits per merge group, rounded up to a power of two (<= 0 means 16)
//   sm_log2  sm_scale * qk_scale_factor * log2(e): the 1/8 softmax scale, the 5.473 qk scale and the base change
//   eps   RMSNorm epsilon (1e-5)
// Derived here (mechanical): span = min(pt.size(1) * page, window) [window > 0], the normalised chunk, grid.x = nsplit =
// ceil(span / chunk), gs, maxg = ceil(nsplit / gs), the partial-result workspaces (at::empty) and the ring depth: 3 stages
// where 108,560 B of opt-in smem exist (sm_90), else 2 (75,792 B; error if even that does not fit).  Launch: grid
// (nsplit, B), 128 threads, <<<>>> on the current stream.  The dynamic-smem attribute is set once per process and ring depth.
at::Tensor c1_decode_forward(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq,
                             at::Tensor loc, at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor cnt,
                             int64_t page, int64_t window, bool rope, int64_t chunk, int64_t gs, double sm_log2,
                             double eps) {
  constexpr int64_t MAX_SPLITS = 256;  // per request; longer spans get longer chunks
  constexpr int64_t UNIT = 32;         // chunk granularity (tokens)
  const int64_t B = seq.size(0);
  for (const at::Tensor* t : {&qkv, &kc, &vc, &pt, &seq, &loc, &ksc, &vsc, &invf, &cnt})
    TORCH_CHECK(t->is_cuda() && t->get_device() == c10::cuda::current_device(),
                "c1: all tensors must be CUDA tensors on the current device");
  TORCH_CHECK(B >= 1 && B <= 65535, "c1: batch 1..65535");
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && (qkv.dim() == 2 || (qkv.dim() == 3 && qkv.size(1) == 1)) &&
                  qkv.size(0) == B && qkv.size(-1) >= 2304 && qkv.stride(-1) == 1 && qkv.stride(0) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0,
              "c1: qkv must be [B, >= 2304] (or [B, 1, >= 2304]) bf16 (q|k|v|gate), unit column stride, 16-byte aligned rows");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.element_size() == 1 && vc.element_size() == 1 &&
                  kc.dim() >= 2 && kc.size(-1) * kc.size(-2) == 128 && vc.size(-1) * vc.size(-2) == 128 &&
                  kc.numel() == vc.numel() && kc.numel() / 128 <= INT_MAX &&
                  reinterpret_cast<uintptr_t>(kc.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(vc.data_ptr()) % 16 == 0,
              "c1: K/V cache rows must be 128 contiguous bytes (2 kv heads x 64), 16-byte aligned, < 2^31 rows");
  TORCH_CHECK(pt.scalar_type() == at::kInt && pt.dim() == 2 && pt.size(0) == B && pt.size(1) >= 1 && pt.stride(1) == 1,
              "c1: pt must be [B, n_pages] int32 with a unit column stride");
  TORCH_CHECK(seq.scalar_type() == at::kInt && seq.is_contiguous() && seq.numel() == B, "c1: seq must be [B] int32");
  TORCH_CHECK(loc.scalar_type() == at::kLong && loc.is_contiguous() && loc.numel() == B, "c1: loc must be [B] int64");
  TORCH_CHECK(ksc.scalar_type() == at::kFloat && ksc.numel() == 1 && vsc.scalar_type() == at::kFloat && vsc.numel() == 1,
              "c1: ksc / vsc must be float32 scalars");
  TORCH_CHECK(invf.scalar_type() == at::kFloat && invf.is_contiguous() && invf.numel() == 32,
              "c1: invf must be [32] float32");
  TORCH_CHECK(cnt.scalar_type() == at::kInt && cnt.is_contiguous(), "c1: cnt must be a contiguous int32 tensor");
  TORCH_CHECK(page >= 1 && page <= INT_MAX && window >= 0 && window <= INT_MAX && chunk >= 1 && chunk <= INT_MAX,
              "c1: page >= 1, window >= 0, chunk >= 1");
  // ring stages: 3 where dec_smem(3) = 108,560 B fit (sm_90: 227 KB), else 2 (75,792 B; the ~99 KB parts)
  const int64_t optin = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin;
  TORCH_CHECK(optin >= c1::dec_smem(2), "c1: needs ", c1::dec_smem(2), " bytes of opt-in shared memory per block");
  const int st = (int)std::max<int64_t>(
      2, std::min<int64_t>(3, (optin - 2048 - 2 * c1::TILE_B - 16) / (c1::NW * 2 * c1::TILE_B)));

  const int64_t max_tok = pt.size(1) * page;
  const int64_t span = window ? std::min(max_tok, window) : max_tok;
  chunk = std::max(chunk, (span + MAX_SPLITS - 1) / MAX_SPLITS);
  chunk = (chunk + UNIT - 1) / UNIT * UNIT;
  const int64_t grid0 = std::max<int64_t>(1, (span + chunk - 1) / chunk);
  int64_t gsz = 1;
  for (const int64_t want = gs > 0 ? gs : 16; gsz < want;) gsz <<= 1;
  const int64_t maxg = (grid0 + gsz - 1) / gsz;
  TORCH_CHECK(max_tok <= INT_MAX, "c1: page-table capacity (width * page) must be < 2^31 tokens");
  TORCH_CHECK(B * (maxg + 1) <= cnt.numel(), "c1: cnt has too few counters (needs B * (maxg + 1))");

  auto f32 = qkv.options().dtype(at::kFloat);
  at::Tensor out = at::empty({B, 1, 1024}, qkv.options().dtype(at::kBFloat16));
  at::Tensor wso = at::empty({B * grid0 * c1::ROWS * 64}, f32), wsl = at::empty({B * grid0 * c1::ROWS}, f32);
  at::Tensor ws2o = wso, ws2l = wsl;  // never touched when maxg == 1 (a single group goes straight to the epilogue)
  if (maxg > 1) {
    ws2o = at::empty({B * maxg * c1::ROWS * 64}, f32);
    ws2l = at::empty({B * maxg * c1::ROWS}, f32);
  }

  c1::Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.invf = reinterpret_cast<const float*>(invf.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.wso = reinterpret_cast<float*>(wso.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.ws2o = reinterpret_cast<float*>(ws2o.data_ptr());
  p.ws2l = reinterpret_cast<float*>(ws2l.data_ptr());
  p.cnt = reinterpret_cast<int*>(cnt.data_ptr());
  p.stride_tok = (int)qkv.stride(0);
  p.stride_pt = (int)pt.stride(0);
  p.page = (int)page;
  p.window = (int)window;
  p.rope = rope ? 1 : 0;
  p.nsplit = (int)grid0;
  p.chunk = (int)chunk;
  p.maxg = (int)maxg;
  p.gs = (int)gsz;
  p.L = 1;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)grid0, (unsigned)B);
  if (st == 3)
    c1_run<3>(p, grid, stream);
  else
    c1_run<2>(p, grid, stream);
  return out;
}
