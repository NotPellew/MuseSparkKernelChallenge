// C1: fused gated attention decode/verify for Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache.
// One CTA = (split, request); both kv heads per CTA, so every cached token is one 128-byte K row and one
// 128-byte V row, read once (cp.async, swizzled smem).
//   QK : mma.sync m16n8k32 e4m3 (q rounded to E4M3 as FA3 does), K fragments via ldmatrix.
//   PV : mma.sync m16n8k16 f16 (P in f16, V e4m3 -> f16 exactly); V fragments from 4 lds + prmt + cvt per
//        16 tokens x 32 dims, using a column permutation that makes each thread's V bytes contiguous.
//   decode (L=1): each warp streams its own token sub-range with its own online softmax (no CTA barrier in
//        the loop); 16 rows = 16 q heads with a block-diagonal q (rows 0-7 kv head 0, rows 8-15 kv head 1).
//   verify (L<=8): 8 warps share the token tiles; warp w owns 2 tokens x 8 heads of kv head w/4.
//   split 0 also normalizes/ropes/quantizes the block's new keys/values, stores them at cache_loc and
//   attends them from smem (the exact FP8 bytes it stored).
//   splits merge through a workspace: last-arriving CTA per group of GS splits merges the group, the last
//   group merger merges the groups (self-resetting counters), then RMSNorm x sigmoid(gate) -> bf16.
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
  float* wso;                // [B, nsplit, R, 64]
  float* wsl;                // [B, nsplit, R]
  float* ws2o;               // [B, maxg, R, 64]
  float* ws2l;               // [B, maxg, R]
  int* cnt;                  // [B, maxg + 1]
  int stride_tok, stride_pt, page, window, rope, nsplit, chunk, maxg, gs, L;
  float sm_log2, eps;
};

constexpr int TILE_B = 32 * 128;  // one 32-token K (or V) tile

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
// P8 layout: conflict-free for ldmatrix over the permuted QK token rows and for the 4-row V transposes
DEVI uint32_t swz8(int r, int c) { return (uint32_t)(r * 128 + ((c ^ ((((r >> 2) & 3) << 1) | (r & 1))) << 4)); }
template <bool P8>
DEVI uint32_t swzt(int r, int c) { return P8 ? swz8(r, c) : swz(r, c); }
// P8: QK n-tile nt, column n holds token tokq(nt, n), so each thread's S values are tokens 4t..4t+3 (nt 0,1) and
// 16+4t..16+4t+3 (nt 2,3): exactly the A fragment of the e4m3 m16n8k32 PV mma.
DEVI int tokq(int nt, int n) { return (nt >> 1) * 16 + 4 * (n >> 1) + (nt & 1) * 2 + (n & 1); }
// token held by (thread t, n-tile nt, element e) of the QK accumulator
template <bool P8>
DEVI int tok_of(int nt, int t, int e) { return P8 ? (nt >> 1) * 16 + 4 * t + (nt & 1) * 2 + e : nt * 8 + 2 * t + e; }
// 4x4 byte transpose: out[r] = (w0.byte r, w1.byte r, w2.byte r, w3.byte r)
DEVI void tr4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t (&o)[4]) {
  const uint32_t a = prmt(w0, w1, 0x5140), b = prmt(w0, w1, 0x7362);
  const uint32_t c = prmt(w2, w3, 0x5140), d = prmt(w2, w3, 0x7362);
  o[0] = prmt(a, c, 0x5410);
  o[1] = prmt(a, c, 0x7632);
  o[2] = prmt(b, d, 0x5410);
  o[3] = prmt(b, d, 0x7632);
}
DEVI void mma_fp8s(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                   uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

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
template <bool P8>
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
  *reinterpret_cast<uint2*>(tile + swzt<P8>(j, col >> 4) + (col & 15)) = w;
}

// Online-softmax update + PV for one 32-token tile already in smem.
// Decode variant: 16 rows (block-diagonal over both kv heads), acc0 = rows g (dims of kv head 0),
// acc1 = rows g+8 (dims of kv head 1), 8 n-tiles each (2 floats per n-tile kept).

// P' = 2^(s*sc - m + POFF): offset so E4M3 P keeps small probabilities (P' <= 2^8 < 448); cancels in o = PV / l.
constexpr float POFF = 8.f;

// Online-softmax update + PV for one 32-token tile already in smem.
// Decode: 16 rows (block-diagonal over both kv heads), acc0 = rows g (dims of kv head 0),
// acc1 = rows g+8 (dims of kv head 1), 8 n-tiles each (2 floats per n-tile kept).
struct DecState {
  float m0, m1, l0, l1;
  float acc0[8][2], acc1[8][2];
};

template <bool P8, bool MASK>
DEVI void dec_tile(DecState& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int nval, float sc, int lane) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = P8 ? tokq(nt, lane & 7) : nt * 8 + (lane & 7);
    const int mi = lane >> 3;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kb + swzt<P8>(tok, mi), r0, r1, r2, r3);
    ldsm_x4(kb + swzt<P8>(tok, 4 + mi), r4, r5, r6, r7);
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
        const bool ok = tok_of<P8>(nt, t, e) < nval;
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
  if constexpr (P8) {
    // A (16 x 32 tokens, e4m3): a0 row g tok 4t.., a1 row g+8, a2 row g tok 16+4t.., a3 row g+8
    const uint32_t a0 = f4_to_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
    const uint32_t a1 = f4_to_e4m3x4(pp[0][2], pp[0][3], pp[1][2], pp[1][3]);
    const uint32_t a2 = f4_to_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
    const uint32_t a3 = f4_to_e4m3x4(pp[2][2], pp[2][3], pp[3][2], pp[3][3]);
#pragma unroll
    for (int qq = 0; qq < 4; qq++) {
      const int ch = 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      uint32_t b0[4], b1[4];
      tr4x4(lds32(vb + swz8(4 * t, ch) + wi), lds32(vb + swz8(4 * t + 1, ch) + wi),
            lds32(vb + swz8(4 * t + 2, ch) + wi), lds32(vb + swz8(4 * t + 3, ch) + wi), b0);
      tr4x4(lds32(vb + swz8(16 + 4 * t, ch) + wi), lds32(vb + swz8(17 + 4 * t, ch) + wi),
            lds32(vb + swz8(18 + 4 * t, ch) + wi), lds32(vb + swz8(19 + 4 * t, ch) + wi), b1);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        float d0 = 0.f, d1 = 0.f;
        if (qq < 2) {
          const int j = 4 * qq + r;
          mma_fp8s(S.acc0[j][0], S.acc0[j][1], d0, d1, a0, a1, a2, a3, b0[r], b1[r]);
        } else {
          const int j = 4 * (qq - 2) + r;
          mma_fp8s(d0, d1, S.acc1[j][0], S.acc1[j][1], a0, a1, a2, a3, b0[r], b1[r]);
        }
      }
    }
  } else {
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
}

// issue the cp.async copies of one 32-token tile (one warp: lane holds the row of token lane)
template <bool P8>
DEVI void dec_issue(uint32_t kb, uint32_t vb, const uint8_t* kc, const uint8_t* vc, int myrow, int nval, int lane) {
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int tok = 4 * j + (lane >> 3);
    const int row = __shfl_sync(0xffffffffu, myrow, tok);
    const bool ok = tok < nval;
    const int ch = lane & 7;
    const size_t src = (size_t)(ok ? row : 0) * 128 + ch * 16;
    cp_async16(kb + swzt<P8>(tok, ch), kc + src, ok);
    cp_async16(vb + swzt<P8>(tok, ch), vc + src, ok);
  }
}

// Verify: 8 warps; warp w: kv head kh = w >> 2, tokens j0 = 2 * (w & 3) (rows g) and j0 + 1 (rows g + 8).
struct VerState {
  float m0, m1, l0, l1;
  float acc[8][4];
};

template <bool P8, bool MASK>
DEVI void ver_tile(VerState& S, const uint32_t (&aq)[2][4], uint32_t kb, uint32_t vb, int kh, int nval, float sc,
                   int lane, int kpos0, int wsA, int wsB, bool causal, int jA, int jB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = P8 ? tokq(nt, lane & 7) : nt * 8 + (lane & 7);
    uint32_t r0, r1, r2, r3;
    ldsm_x4(kb + swzt<P8>(tok, kh * 4 + (lane >> 3)), r0, r1, r2, r3);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = tok_of<P8>(nt, t, e);
        bool okA, okB;
        if (causal) {
          okA = tk < nval && tk <= jA;
          okB = tk < nval && tk <= jB;
        } else {
          const int kp = kpos0 + tk;
          okA = tk < nval && kp >= wsA;
          okB = tk < nval && kp >= wsB;
        }
        s[nt][e] = okA ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = okB ? s[nt][2 + e] : NEG_INF;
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
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
    S.l0 *= al0;
    S.l1 *= al1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S.acc[j][0] *= al0;
      S.acc[j][1] *= al0;
      S.acc[j][2] *= al1;
      S.acc[j][3] *= al1;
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
  if constexpr (P8) {
    const uint32_t a0 = f4_to_e4m3x4(pp[0][0], pp[0][1], pp[1][0], pp[1][1]);
    const uint32_t a1 = f4_to_e4m3x4(pp[0][2], pp[0][3], pp[1][2], pp[1][3]);
    const uint32_t a2 = f4_to_e4m3x4(pp[2][0], pp[2][1], pp[3][0], pp[3][1]);
    const uint32_t a3 = f4_to_e4m3x4(pp[2][2], pp[2][3], pp[3][2], pp[3][3]);
#pragma unroll
    for (int qq = 0; qq < 2; qq++) {
      const int ch = kh * 4 + 2 * qq + (g >> 2);
      const int wi = 4 * (g & 3);
      uint32_t b0[4], b1[4];
      tr4x4(lds32(vb + swz8(4 * t, ch) + wi), lds32(vb + swz8(4 * t + 1, ch) + wi),
            lds32(vb + swz8(4 * t + 2, ch) + wi), lds32(vb + swz8(4 * t + 3, ch) + wi), b0);
      tr4x4(lds32(vb + swz8(16 + 4 * t, ch) + wi), lds32(vb + swz8(17 + 4 * t, ch) + wi),
            lds32(vb + swz8(18 + 4 * t, ch) + wi), lds32(vb + swz8(19 + 4 * t, ch) + wi), b1);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int j = 4 * qq + r;
        mma_fp8s(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], a0, a1, a2, a3, b0[r], b1[r]);
      }
    }
  } else {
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
      for (int qq = 0; qq < 2; qq++) {
        const int ch = kh * 4 + 2 * qq + (g >> 2);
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
          const int j = 4 * qq + r;
          mma_f16(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3],
                  bb0[r], bb1[r]);
        }
      }
    }
  }
}

template <int ND, int R>
DEVI void merge_rows(const float* wo, const float* wl, int slot0, int count, int r, int d0, float (&o)[ND],
                     float& lse) {
  float mx = NEG_INF;
  for (int s = 0; s < count; s++) mx = fmaxf(mx, __ldcg(wl + (size_t)(slot0 + s) * R + r));
  const float mu = mx == NEG_INF ? 0.f : mx;
  float den = 0.f;
#pragma unroll
  for (int i = 0; i < ND; i++) o[i] = 0.f;
#pragma unroll 4
  for (int s = 0; s < count; s++) {
    const float w = ex2(__ldcg(wl + (size_t)(slot0 + s) * R + r) - mu);
    den += w;
    const float4* src = reinterpret_cast<const float4*>(wo + ((size_t)(slot0 + s) * R + r) * 64 + d0);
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
template <int ND>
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

// Split merge + epilogue. `fin` [R][64] (normalized o) and `flse` [R] are in smem for this CTA's split.
// NT threads; each thread handles (row, ND dims). Rows: decode r = q head (token 0); verify r = j*16 + qh.
template <int R, int NT>
DEVI void finish(const Params& p, int b, int s_id, int nsp, const float* fin, const float* flse, float vsc,
                 int* sflag) {
  constexpr int ND = R * 64 / NT;
  constexpr int TPR = 64 / ND;  // threads per row
  const int tid = threadIdx.x;
  const int r = tid / TPR, d0 = (tid % TPR) * ND;
  const int tk = b * p.L + r / 16, qh = r % 16;
  const bool live = (r / 16) < p.L;
  float o[ND];
  if (nsp == 1) {
#pragma unroll
    for (int i = 0; i < ND; i++) o[i] = fin[r * 64 + d0 + i];
    epilogue<ND>(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {  // this split's partial -> workspace
    const size_t slot = (size_t)b * p.nsplit + s_id;
    float4* dst = reinterpret_cast<float4*>(p.wso + (slot * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++)
      dst[i] = make_float4(fin[r * 64 + d0 + 4 * i], fin[r * 64 + d0 + 4 * i + 1], fin[r * 64 + d0 + 4 * i + 2],
                           fin[r * 64 + d0 + 4 * i + 3]);
    if (tid % TPR == 0) p.wsl[slot * R + r] = flse[r];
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
  merge_rows<ND, R>(p.wso, p.wsl, b * p.nsplit + grp * gs, gsize, r, d0, o, lse);
  if (tid == 0) cb[1 + grp] = 0;
  if (ngrp == 1) {
    epilogue<ND>(p, tk, qh, d0, o, vsc, live);
    return;
  }
  {
    const size_t slot2 = (size_t)b * p.maxg + grp;
    float4* dst = reinterpret_cast<float4*>(p.ws2o + (slot2 * R + r) * 64 + d0);
#pragma unroll
    for (int i = 0; i < ND / 4; i++) dst[i] = make_float4(o[4 * i], o[4 * i + 1], o[4 * i + 2], o[4 * i + 3]);
    if (tid % TPR == 0) p.ws2l[slot2 * R + r] = lse;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) *sflag = atomicAdd(cb, 1);
  __syncthreads();
  if (*sflag != ngrp - 1) return;
  __threadfence();
  merge_rows<ND, R>(p.ws2o, p.ws2l, b * p.maxg, ngrp, r, d0, o, lse);
  if (tid == 0) cb[0] = 0;
  epilogue<ND>(p, tk, qh, d0, o, vsc, live);
}

// ------------------------------------------------------------------------------------------- decode
template <int NW, int ST, bool P8>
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
    new_kv8<P8>(p, b, 0, lane >> 3, lane & 7, seq, nk, nv, ksc, vsc);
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
    if (k < ntiles) dec_issue<P8>(wb + k * 2 * TILE_B, wb + k * 2 * TILE_B + TILE_B, p.kc, p.vc, rr[k],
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
        dec_issue<P8>(wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, p.kc, p.vc, r_ahead, w_hi - (w_lo + 32 * ti),
                  lane);
      cp_commit();
      r_ahead = row_of(ptr, w_lo + 32 * (ti + 1) + lane, w_hi, p.page);
    }
    const int stg = i % ST;
    const int nval = w_hi - (w_lo + 32 * i);
    if (nval >= 32)
      dec_tile<P8, false>(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, 32, sc, lane);
    else
      dec_tile<P8, true>(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, nval, sc, lane);
  }
  cp_wait<0>();
  if (has_new && warp == NW - 1) dec_tile<P8, true>(S, aq, smem_u32(nk), smem_u32(nv), p.L, sc, lane);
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
  static_assert(NW == 4, "decode kernel: 4 warps");
  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

// smem: stage ring | q [128][64] | new K tile | new V tile; the final o [128][64] f32 + lse [128] reuse it
__host__ __device__ constexpr int ver_sflag_off(int st) {
  return st * 2 * TILE_B + 128 * 64 + 2 * TILE_B > 128 * 64 * 4 + 128 * 4 ? st * 2 * TILE_B + 128 * 64 + 2 * TILE_B
                                                                          : 128 * 64 * 4 + 128 * 4;
}
__host__ __device__ constexpr int ver_smem(int st) { return ver_sflag_off(st) + 16; }
__host__ __device__ constexpr int dec_smem(int st) { return 4 * st * 2 * TILE_B + 2048 + 2 * TILE_B + 16; }

template <int ST, bool P8>
__global__ void __launch_bounds__(256) ver_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int STG_B = 2 * TILE_B;
  uint8_t* qs = sm + ST * STG_B;  // [128 rows = j*16 + qh][64] fp8
  uint8_t* nk = qs + 128 * 64;
  uint8_t* nv = nk + TILE_B;
  constexpr int SFL = ver_sflag_off(ST);
  int* sflag = reinterpret_cast<int*>(sm + SFL);  // past the final merge buffer too
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = p.L;

  const int seq = __ldg(p.seq + b);
  uint4 qraw[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;  // (token, head) pair = j*16 + h
    qraw[k] = make_uint4(0, 0, 0, 0);
    if ((pr >> 4) < L)
      qraw[k] = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 +
                                                8 * (tid & 7));
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // thread -> (token tid >> 3, chunk tid & 7) of each tile
  const int mytok = tid >> 3, mych = tid & 7;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, s_lo + 32 * k + mytok, s_hi, p.page);

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;
    float x[8];
    bf16x8(qraw[k], x);
    norm_rope8(x, tid & 7, (float)(seq + (pr >> 4)), p, p.rope != 0);
    *reinterpret_cast<uint2*>(qs + pr * 64 + 8 * (tid & 7)) =
        make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]));
  }
  const bool has_new = s_id == 0;
  if (has_new) {
    uint4 z = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(nk)[tid] = z;
    reinterpret_cast<uint4*>(nv)[tid] = z;
  }
  __syncthreads();
  if (has_new) {
    const int pr = tid >> 3;  // 0..31: token pr >> 2, which pr & 3
    if ((pr >> 2) < L) new_kv8<P8>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);
  }
  const int kh = warp >> 2, j0 = 2 * (warp & 3);
  uint32_t aq[2][4];
  __syncthreads();
  {
    const uint8_t* rowA = qs + (j0 * 16 + kh * 8 + g) * 64;
    const uint8_t* rowB = qs + ((j0 + 1) * 16 + kh * 8 + g) * 64;
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      aq[kk][0] = *reinterpret_cast<const uint32_t*>(rowA + 32 * kk + 4 * t);
      aq[kk][1] = *reinterpret_cast<const uint32_t*>(rowB + 32 * kk + 4 * t);
      aq[kk][2] = *reinterpret_cast<const uint32_t*>(rowA + 32 * kk + 16 + 4 * t);
      aq[kk][3] = *reinterpret_cast<const uint32_t*>(rowB + 32 * kk + 16 + 4 * t);
    }
  }
  const float sc = p.sm_log2 * ksc;
  const int wsA = p.window > 0 ? seq + j0 - (p.window - 1) : -1;
  const int wsB = p.window > 0 ? seq + j0 + 1 - (p.window - 1) : -1;

  VerState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;

  const uint32_t base = smem_u32(sm);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) {
      const bool ok = mytok < s_hi - (s_lo + 32 * k);
      const size_t src = (size_t)(ok ? rr[k] : 0) * 128 + mych * 16;
      cp_async16(base + k * STG_B + swzt<P8>(mytok, mych), p.kc + src, ok);
      cp_async16(base + k * STG_B + TILE_B + swzt<P8>(mytok, mych), p.vc + src, ok);
    }
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncthreads();
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles) {
        const bool ok = mytok < s_hi - (s_lo + 32 * ti);
        const size_t src = (size_t)(ok ? r_ahead : 0) * 128 + mych * 16;
        cp_async16(base + stg * STG_B + swzt<P8>(mytok, mych), p.kc + src, ok);
        cp_async16(base + stg * STG_B + TILE_B + swzt<P8>(mytok, mych), p.vc + src, ok);
      }
      cp_commit();
      r_ahead = row_of(ptr, s_lo + 32 * (ti + 1) + mytok, s_hi, p.page);
    }
    const int stg = i % ST;
    const int kpos0 = s_lo + 32 * i;
    const int nval = s_hi - kpos0;
    if (nval >= 32 && kpos0 >= wsB)  // wsB >= wsA: every key of the tile is visible to every row
      ver_tile<P8, false>(S, aq, base + stg * STG_B, base + stg * STG_B + TILE_B, kh, 32, sc, lane, kpos0, wsA, wsB,
                          false, 0, 0);
    else
      ver_tile<P8, true>(S, aq, base + stg * STG_B, base + stg * STG_B + TILE_B, kh, nval, sc, lane, kpos0, wsA, wsB,
                         false, 0, 0);
  }
  cp_wait<0>();
  if (has_new) ver_tile<P8, true>(S, aq, smem_u32(nk), smem_u32(nv), kh, L, sc, lane, 0, 0, 0, true, j0, j0 + 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  __syncthreads();
  // normalized o of this split -> smem [128 rows = j*16 + qh][64], lse [128]
  float* fin = reinterpret_cast<float*>(sm);
  float* flse = fin + 128 * 64;
  const int rA = j0 * 16 + kh * 8 + g, rB = (j0 + 1) * 16 + kh * 8 + g;
  const float iA = S.l0 > 0.f ? 1.f / S.l0 : 0.f, iB = S.l1 > 0.f ? 1.f / S.l1 : 0.f;
#pragma unroll
  for (int qq = 0; qq < 2; qq++)
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int d = 32 * qq + 8 * t + 4 * e + r;
        fin[rA * 64 + d] = S.acc[4 * qq + r][e] * iA;
        fin[rB * 64 + d] = S.acc[4 * qq + r][2 + e] * iB;
      }
  if (t == 0) {
    flse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
    flse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
  }
  __syncthreads();
  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}


// ------------------------------------------------------------------------- verify, f16 MMAs (Hopper path)
// sm_90 has no native mma.sync e4m3 (ptxas converts both operands to f16 on every call). This kernel converts
// each fp8 tile to f16 once per CTA (all 256 threads), then every warp reads K via ldmatrix and V via
// ldmatrix.trans; q stays f16 (finer than the E4M3 that FA3 uses). Rows/warps as in ver_kernel.
DEVI void lds128(uint32_t addr, uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
DEVI void sts128(uint32_t addr, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(a), "r"(b), "r"(c), "r"(d));
}
DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// f16 tile [32 tokens][128 dims] (256 B rows), 16-byte chunk c (0..15) of row r
DEVI uint32_t swzh(int r, int c) { return (uint32_t)(r * 256 + ((c ^ (r & 7)) << 4)); }

// fp8 tile (swz layout) -> f16 tile (swzh layout); thread -> (token tid >> 3, 16-byte fp8 chunk tid & 7)
DEVI void cvt_tile(uint32_t src, uint32_t dst, int tid) {
  const int r = tid >> 3, c = tid & 7;
  uint32_t w[4];
  lds128(src + swz(r, c), w[0], w[1], w[2], w[3]);
  uint32_t h[8];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    h[2 * i] = cvt_e4m3x2(w[i]);
    h[2 * i + 1] = cvt_e4m3x2(w[i] >> 16);
  }
  sts128(dst + swzh(r, 2 * c), h[0], h[1], h[2], h[3]);
  sts128(dst + swzh(r, 2 * c + 1), h[4], h[5], h[6], h[7]);
}

template <bool MASK>
DEVI void vf_tile(VerState& S, const uint32_t (&aq)[4][4], uint32_t kh16, uint32_t vh16, int kh, int nval, float sc,
                  int lane, int kpos0, int wsA, int wsB, bool causal, int jA, int jB) {
  const int g = lane >> 2, t = lane & 3;
  const int mi = lane >> 3, ri = lane & 7;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = nt * 8 + ri;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    ldsm_x4(kh16 + swzh(tok, kh * 8 + mi), r0, r1, r2, r3);      // dims kh*64 + 0..31
    ldsm_x4(kh16 + swzh(tok, kh * 8 + 4 + mi), r4, r5, r6, r7);  // dims kh*64 + 32..63
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[2][0], aq[2][1], aq[2][2], aq[2][3], r4, r5);
    mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[3][0], aq[3][1], aq[3][2], aq[3][3], r6, r7);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = nt * 8 + 2 * t + e;
        bool okA, okB;
        if (causal) {
          okA = tk < nval && tk <= jA;
          okB = tk < nval && tk <= jB;
        } else {
          const int kp = kpos0 + tk;
          okA = tk < nval && kp >= wsA;
          okB = tk < nval && kp >= wsB;
        }
        s[nt][e] = okA ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = okB ? s[nt][2 + e] : NEG_INF;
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
  if (__any_sync(0xffffffffu, (al0 != 1.f) || (al1 != 1.f))) {
    S.l0 *= al0;
    S.l1 *= al1;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      S.acc[j][0] *= al0;
      S.acc[j][1] *= al0;
      S.acc[j][2] *= al1;
      S.acc[j][3] *= al1;
    }
  }
  const float nb0 = POFF - mu0, nb1 = POFF - mu1;
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(fmaf(s[nt][0], sc, nb0)), p1 = ex2(fmaf(s[nt][1], sc, nb0));
    const float p2 = ex2(fmaf(s[nt][2], sc, nb1)), p3 = ex2(fmaf(s[nt][3], sc, nb1));
    S.l0 += p0 + p1;
    S.l1 += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
  }
#pragma unroll
  for (int ks = 0; ks < 2; ks++) {
#pragma unroll
    for (int jp = 0; jp < 4; jp++) {  // n-tiles 2jp, 2jp+1 (dims kh*64 + 16jp .. +15)
      uint32_t b00, b01, b10, b11;
      ldsm_x4_t(vh16 + swzh(16 * ks + 8 * (mi & 1) + ri, kh * 8 + 2 * jp + (mi >> 1)), b00, b01, b10, b11);
      mma_f16(S.acc[2 * jp][0], S.acc[2 * jp][1], S.acc[2 * jp][2], S.acc[2 * jp][3], pa[ks][0], pa[ks][1], pa[ks][2],
              pa[ks][3], b00, b01);
      mma_f16(S.acc[2 * jp + 1][0], S.acc[2 * jp + 1][1], S.acc[2 * jp + 1][2], S.acc[2 * jp + 1][3], pa[ks][0],
              pa[ks][1], pa[ks][2], pa[ks][3], b10, b11);
    }
  }
}

// smem: fp8 stage ring | f16 K tile | f16 V tile (8 KB each; q16 [128][64] aliases them in the prologue) |
//       new-token fp8 K, V tiles | sflag; the final o [128][64] f32 + lse [128] reuse the front.
__host__ __device__ constexpr int vf_sflag_off(int st) {
  return st * 2 * TILE_B + 16384 + 2 * TILE_B > 128 * 64 * 4 + 128 * 4 ? st * 2 * TILE_B + 16384 + 2 * TILE_B
                                                                       : 128 * 64 * 4 + 128 * 4;
}
__host__ __device__ constexpr int vf_smem(int st) { return vf_sflag_off(st) + 16; }

template <int ST>
__global__ void __launch_bounds__(256) vf_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int STG_B = 2 * TILE_B;
  uint8_t* k16 = sm + ST * STG_B;
  uint8_t* v16 = k16 + 8192;
  uint8_t* q16 = k16;  // [128 rows = j*16 + qh][64] f16 = 16 KB, prologue only
  uint8_t* nk = k16 + 16384;
  uint8_t* nv = nk + TILE_B;
  constexpr int SFL = vf_sflag_off(ST);
  int* sflag = reinterpret_cast<int*>(sm + SFL);
  const int s_id = blockIdx.x, b = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = p.L;

  const int seq = __ldg(p.seq + b);
  uint4 qraw[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;  // (token, head) pair = j*16 + h
    qraw[k] = make_uint4(0, 0, 0, 0);
    if ((pr >> 4) < L)
      qraw[k] = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 +
                                                8 * (tid & 7));
  }
  if (s_id == 0 && tid < 16 * 8) {  // L2 prefetch of the gate rows (L tokens x 2 KB)
    const int j = tid >> 4;
    if (j < L) {
      const char* gp = reinterpret_cast<const char*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 +
                                                     (tid & 15) * 64);
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(gp));
    }
  }
  const int lo = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
  const int n = seq - lo;
  const int nsp = max((n + p.chunk - 1) / p.chunk, 1);
  if (s_id >= nsp) return;
  const int s_lo = lo + s_id * p.chunk, s_hi = min(s_lo + p.chunk, seq);
  const int ntiles = s_hi > s_lo ? (s_hi - s_lo + 31) >> 5 : 0;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  const int mytok = tid >> 3, mych = tid & 7;
  int rr[ST];
#pragma unroll
  for (int k = 0; k < ST; k++) rr[k] = row_of(ptr, s_lo + 32 * k + mytok, s_hi, p.page);

  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int pr = (tid >> 3) + 32 * k;
    float x[8];
    bf16x8(qraw[k], x);
    norm_rope8(x, tid & 7, (float)(seq + (pr >> 4)), p, p.rope != 0);
    uint4 h;
    h.x = pack_h2(x[0], x[1]);
    h.y = pack_h2(x[2], x[3]);
    h.z = pack_h2(x[4], x[5]);
    h.w = pack_h2(x[6], x[7]);
    *reinterpret_cast<uint4*>(q16 + pr * 128 + 16 * (tid & 7)) = h;
  }
  const bool has_new = s_id == 0;
  if (has_new) {
    uint4 z = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(nk)[tid] = z;
    reinterpret_cast<uint4*>(nv)[tid] = z;
  }
  __syncthreads();
  if (has_new) {
    const int pr = tid >> 3;  // 0..31: token pr >> 2, which pr & 3
    if ((pr >> 2) < L) new_kv8<false>(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);
  }
  const int kh = warp >> 2, j0 = 2 * (warp & 3);
  uint32_t aq[4][4];
  {
    const uint8_t* rowA = q16 + (j0 * 16 + kh * 8 + g) * 128;
    const uint8_t* rowB = q16 + ((j0 + 1) * 16 + kh * 8 + g) * 128;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      aq[ks][0] = *reinterpret_cast<const uint32_t*>(rowA + 2 * (16 * ks + 2 * t));
      aq[ks][1] = *reinterpret_cast<const uint32_t*>(rowB + 2 * (16 * ks + 2 * t));
      aq[ks][2] = *reinterpret_cast<const uint32_t*>(rowA + 2 * (16 * ks + 8 + 2 * t));
      aq[ks][3] = *reinterpret_cast<const uint32_t*>(rowB + 2 * (16 * ks + 8 + 2 * t));
    }
  }
  const float sc = p.sm_log2 * ksc;
  const int wsA = p.window > 0 ? seq + j0 - (p.window - 1) : -1;
  const int wsB = p.window > 0 ? seq + j0 + 1 - (p.window - 1) : -1;

  VerState S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;

  const uint32_t base = smem_u32(sm);
  const uint32_t kh16a = smem_u32(k16), vh16a = smem_u32(v16);
#pragma unroll
  for (int k = 0; k < ST - 1; k++) {
    if (k < ntiles) {
      const bool ok = mytok < s_hi - (s_lo + 32 * k);
      const size_t src = (size_t)(ok ? rr[k] : 0) * 128 + mych * 16;
      cp_async16(base + k * STG_B + swz(mytok, mych), p.kc + src, ok);
      cp_async16(base + k * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
    }
    cp_commit();
  }
  int r_ahead = rr[ST - 1];
  for (int i = 0; i < ntiles; i++) {
    cp_wait<ST - 2>();
    __syncthreads();  // tile i landed; every warp is done with the f16 tiles and with stage (i-1) % ST
    {
      const int ti = i + ST - 1;
      const int stg = ti % ST;
      if (ti < ntiles) {
        const bool ok = mytok < s_hi - (s_lo + 32 * ti);
        const size_t src = (size_t)(ok ? r_ahead : 0) * 128 + mych * 16;
        cp_async16(base + stg * STG_B + swz(mytok, mych), p.kc + src, ok);
        cp_async16(base + stg * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
      }
      cp_commit();
      r_ahead = row_of(ptr, s_lo + 32 * (ti + 1) + mytok, s_hi, p.page);
    }
    const int stg = i % ST;
    cvt_tile(base + stg * STG_B, kh16a, tid);
    cvt_tile(base + stg * STG_B + TILE_B, vh16a, tid);
    __syncthreads();
    const int kpos0 = s_lo + 32 * i;
    const int nval = s_hi - kpos0;
    if (nval >= 32 && kpos0 >= wsB)
      vf_tile<false>(S, aq, kh16a, vh16a, kh, 32, sc, lane, kpos0, wsA, wsB, false, 0, 0);
    else
      vf_tile<true>(S, aq, kh16a, vh16a, kh, nval, sc, lane, kpos0, wsA, wsB, false, 0, 0);
  }
  cp_wait<0>();
  if (has_new) {
    __syncthreads();
    cvt_tile(smem_u32(nk), kh16a, tid);
    cvt_tile(smem_u32(nv), vh16a, tid);
    __syncthreads();
    vf_tile<true>(S, aq, kh16a, vh16a, kh, L, sc, lane, 0, 0, 0, true, j0, j0 + 1);
  }
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  __syncthreads();
  float* fin = reinterpret_cast<float*>(sm);
  float* flse = fin + 128 * 64;
  const int rA = j0 * 16 + kh * 8 + g, rB = (j0 + 1) * 16 + kh * 8 + g;
  const float iA = S.l0 > 0.f ? 1.f / S.l0 : 0.f, iB = S.l1 > 0.f ? 1.f / S.l1 : 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++)
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int d = 8 * j + 2 * t + e;
      fin[rA * 64 + d] = S.acc[j][e] * iA;
      fin[rB * 64 + d] = S.acc[j][2 + e] * iB;
    }
  if (t == 0) {
    flse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
    flse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
  }
  __syncthreads();
  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

}  // namespace c1
