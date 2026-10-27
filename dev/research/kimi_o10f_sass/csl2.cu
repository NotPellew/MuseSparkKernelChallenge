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

// Online-softmax update + PV for one 32-token tile already in smem.
// Decode variant: 16 rows (block-diagonal over both kv heads), acc0 = rows g (dims of kv head 0),
// acc1 = rows g+8 (dims of kv head 1), 8 n-tiles each (2 floats per n-tile kept).
struct DecState {
  float m0, m1, l0, l1;
  float acc0[8][2], acc1[8][2];
};

DEVI void dec_tile(DecState& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int nval, float sc,
                   int lane) {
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
      const bool ok = nt * 8 + 2 * t + e < nval;
      s[nt][e] = ok ? s[nt][e] * sc : NEG_INF;
      s[nt][2 + e] = ok ? s[nt][2 + e] * sc : NEG_INF;
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0), mn1 = fmaxf(S.m1, mx1);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  S.l0 *= al0;
  S.l1 *= al1;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    S.acc0[j][0] *= al0;
    S.acc0[j][1] *= al0;
    S.acc1[j][0] *= al1;
    S.acc1[j][1] *= al1;
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(s[nt][0] - mu0), p1 = ex2(s[nt][1] - mu0);
    const float p2 = ex2(s[nt][2] - mu1), p3 = ex2(s[nt][3] - mu1);
    S.l0 += p0 + p1;
    S.l1 += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
  }
  // pa[ks] = {a0 (row g, tok 2t..), a1 (row g+8), a2 (row g, tok 8+2t..), a3 (row g+8)}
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
          mma_f16(S.acc0[j][0], S.acc0[j][1], d0, d1, pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r],
                  bb1[r]);
        } else {
          const int j = 4 * (qq - 2) + r;
          mma_f16(d0, d1, S.acc1[j][0], S.acc1[j][1], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], bb0[r],
                  bb1[r]);
        }
      }
    }
  }
}

// issue the cp.async copies of one 32-token tile (one warp: lane holds the row of token lane)
DEVI void dec_issue(uint32_t kb, uint32_t vb, const uint8_t* kc, const uint8_t* vc, int myrow, int nval,
                    int lane) {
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

// Merge `count` partials (normalized o [R][64], lse [R]) of rows r, dims [d0, d0+ND).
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
template <int NW, int ST>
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
    dec_tile(S, aq, wb + stg * 2 * TILE_B, wb + stg * 2 * TILE_B + TILE_B, min(32, w_hi - (w_lo + 32 * i)), sc,
             lane);
  }
  cp_wait<0>();
  if (has_new && warp == NW - 1) dec_tile(S, aq, smem_u32(nk), smem_u32(nv), p.L, sc, lane);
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
    if ((tid & 7) == 0) flse[r] = l > 0.f ? mu + __log2f(l) : NEG_INF;
  }
  __syncthreads();
  static_assert(NW == 4, "decode kernel: 4 warps");
  finish<16, 128>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

// ------------------------------------------------------------------------------------------- verify
// 8 warps; warp w: kv head kh = w >> 2, tokens j0 = 2 * (w & 3) (rows g) and j0 + 1 (rows g + 8), q heads kh*8+g.
struct VerState {
  float m0, m1, l0, l1;
  float acc[8][4];
};

DEVI void ver_tile(VerState& S, const uint32_t (&aq)[2][4], uint32_t kb, uint32_t vb, int kh, int nval, float sc,
                   int lane, int kpos0, int wsA, int wsB, bool causal, int jA, int jB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    const int tok = nt * 8 + (lane & 7);
    uint32_t r0, r1, r2, r3;
    ldsm_x4(kb + swz(tok, kh * 4 + (lane >> 3)), r0, r1, r2, r3);
    mma_fp8(s[nt], aq[0][0], aq[0][1], aq[0][2], aq[0][3], r0, r1);
    mma_fp8(s[nt], aq[1][0], aq[1][1], aq[1][2], aq[1][3], r2, r3);
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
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
      s[nt][e] = okA ? s[nt][e] * sc : NEG_INF;
      s[nt][2 + e] = okB ? s[nt][2 + e] * sc : NEG_INF;
      mx0 = fmaxf(mx0, s[nt][e]);
      mx1 = fmaxf(mx1, s[nt][2 + e]);
    }
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  const float mn0 = fmaxf(S.m0, mx0), mn1 = fmaxf(S.m1, mx1);
  const float mu0 = mn0 == NEG_INF ? 0.f : mn0, mu1 = mn1 == NEG_INF ? 0.f : mn1;
  const float al0 = ex2(S.m0 - mu0), al1 = ex2(S.m1 - mu1);
  S.m0 = mn0;
  S.m1 = mn1;
  S.l0 *= al0;
  S.l1 *= al1;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    S.acc[j][0] *= al0;
    S.acc[j][1] *= al0;
    S.acc[j][2] *= al1;
    S.acc[j][3] *= al1;
  }
  uint32_t pa[2][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    const float p0 = ex2(s[nt][0] - mu0), p1 = ex2(s[nt][1] - mu0);
    const float p2 = ex2(s[nt][2] - mu1), p3 = ex2(s[nt][3] - mu1);
    S.l0 += p0 + p1;
    S.l1 += p2 + p3;
    pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
    pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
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

// smem: stage ring | q [128][64] | new K tile | new V tile; the final o [128][64] f32 + lse [128] reuse it
__host__ __device__ constexpr int ver_sflag_off(int st) {
  return st * 2 * TILE_B + 128 * 64 + 2 * TILE_B > 128 * 64 * 4 + 128 * 4 ? st * 2 * TILE_B + 128 * 64 + 2 * TILE_B
                                                                          : 128 * 64 * 4 + 128 * 4;
}
__host__ __device__ constexpr int ver_smem(int st) { return ver_sflag_off(st) + 16; }
__host__ __device__ constexpr int dec_smem(int st) { return 4 * st * 2 * TILE_B + 2048 + 2 * TILE_B + 16; }

template <int ST>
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
    if ((pr >> 2) < L) new_kv8(p, b, pr >> 2, pr & 3, tid & 7, seq, nk, nv, ksc, vsc);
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
      cp_async16(base + k * STG_B + swz(mytok, mych), p.kc + src, ok);
      cp_async16(base + k * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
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
        cp_async16(base + stg * STG_B + swz(mytok, mych), p.kc + src, ok);
        cp_async16(base + stg * STG_B + TILE_B + swz(mytok, mych), p.vc + src, ok);
      }
      cp_commit();
      r_ahead = row_of(ptr, s_lo + 32 * (ti + 1) + mytok, s_hi, p.page);
    }
    const int stg = i % ST;
    const int kpos0 = s_lo + 32 * i;
    ver_tile(S, aq, base + stg * STG_B, base + stg * STG_B + TILE_B, kh, min(32, s_hi - kpos0), sc, lane, kpos0,
             wsA, wsB, false, 0, 0);
  }
  cp_wait<0>();
  if (has_new) ver_tile(S, aq, smem_u32(nk), smem_u32(nv), kh, L, sc, lane, 0, 0, 0, true, j0, j0 + 1);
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
    flse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) : NEG_INF;
    flse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) : NEG_INF;
  }
  __syncthreads();
  finish<128, 256>(p, b, s_id, nsp, fin, flse, vsc, sflag);
}

}  // namespace c1

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void c1_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, at::Tensor wso, at::Tensor wsl,
               at::Tensor ws2o, at::Tensor ws2l, at::Tensor cnt, int64_t B, int64_t L, int64_t stride_tok,
               int64_t stride_pt, int64_t page, int64_t window, int64_t rope, int64_t nsplit, int64_t chunk,
               int64_t maxg, int64_t gs, double sm_log2, double eps, int64_t st) {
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
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  p.page = (int)page;
  p.window = (int)window;
  p.rope = (int)rope;
  p.nsplit = (int)nsplit;
  p.chunk = (int)chunk;
  p.maxg = (int)maxg;
  p.gs = (int)gs;
  p.L = (int)L;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)nsplit, (unsigned)B);
  if (L == 1) {
    const int smem = c1::dec_smem((int)st);
    if (st == 4) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::dec_kernel<4, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::dec_kernel<4, 4><<<grid, 128, smem, stream>>>(p);
    } else if (st == 2) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::dec_kernel<4, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::dec_kernel<4, 2><<<grid, 128, smem, stream>>>(p);
    } else {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::dec_kernel<4, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::dec_kernel<4, 3><<<grid, 128, smem, stream>>>(p);
    }
  } else {
    const int smem = c1::ver_smem((int)st);
    if (st == 4) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<4><<<grid, 256, smem, stream>>>(p);
    } else if (st == 2) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<2><<<grid, 256, smem, stream>>>(p);
    } else if (st == 6) {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<6><<<grid, 256, smem, stream>>>(p);
    } else {
      static bool once = false;
      if (!once) { cudaFuncSetAttribute(c1::ver_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); once = true; }
      c1::ver_kernel<3><<<grid, 256, smem, stream>>>(p);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// SL: compact sliding-window gated attention, decode (L=1) and verify (L<=8), for Hq=16, Hkv=2, head_dim 64,
// FP8 E4M3 paged cache. One launch per call, no global workspace, no atomics.
//   grid (NS, B) with a thread-block cluster of NS CTAs per request. The request's keys (window start of
//   token 0 .. its newest new token) are cut into 32-token tiles; CTA s gets tiles [s*nt/NS, (s+1)*nt/NS).
//   Every K/V tile of the CTA is issued at once (cp.async, 128-byte rows = both kv heads, swizzled smem);
//   the block's new tokens are the continuation of the key sequence: the CTA owning their tile normalizes /
//   ropes / quantizes them, stores them at cache_loc and writes the same FP8 bytes into its smem tile.
//   8 warps: warp w = (kv head w>>2, quarter w&3). Verify: rows = tokens 2q, 2q+1 x the 8 heads of the kv
//   head, every tile. Decode: rows = token 0 x 8 heads, tiles q, q+4, ...; merged in smem.
//   QK: f16 mma.sync m16n8k16 (q in f16, finer than E4M3; K e4m3 -> f16 exactly), PV: f16 mma.sync.
//   Partials (normalized o, lse) stay in smem; after a cluster barrier each CTA merges R/NS rows over the
//   cluster through DSMEM and applies RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__
#define NEG_INF (-__int_as_float(0x7f800000))

namespace sl {
namespace cg = cooperative_groups;

struct Params {
  const __nv_bfloat16* qkv;  // [B*L, stride_tok]: q | k | v | gate
  uint8_t* kc;               // [rows, 128] fp8
  uint8_t* vc;
  const int* pt;             // [B, stride_pt]
  const int* seq;            // [B]
  const long long* loc;      // [B*L]
  const float* ksc;
  const float* vsc;
  const float* invf;         // [32]
  __nv_bfloat16* out;        // [B*L, 1024]
  int stride_tok, stride_pt, page_lg, window, L, qs_off;  // page size = 1 << page_lg
  float sm_log2, eps;
  float* ws;                 // ncl > 1 (full layers): per-cluster partials [B*ncl][R][64] (normalized o), lse [B*ncl][R]
  float* wsl;
  int ncl;                   // clusters per request (the key range is split over ncl * NS CTAs)
  int push;                  // decode: push partials to the row owners (st.async + mbarrier) instead of barrier + pull
  int pdl;                   // layer chain, ncl == 1: K/V tiles issued before griddepcontrol.wait, qkv read after it
  unsigned long long* prof;  // LAB builds only (SL_PROF): [CTA][16] globaltimer stamps of thread 0
};

#ifdef SL_PROF
#define STAMP(i)                                                                                    \
  do {                                                                                              \
    if (threadIdx.x == 0 && p.prof != nullptr) {                                                    \
      unsigned long long gt_;                                                                       \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt_)::"memory");                             \
      p.prof[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = gt_;                       \
    }                                                                                               \
  } while (0)
#else
#define STAMP(i) do {} while (0)
#endif

DEVI uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
DEVI void cp_async16(uint32_t dst, const void* src, bool valid) {
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
DEVI uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
  return v;
}
DEVI void mma_f16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2,
                  uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// both halves of 4 packed e4m3 -> two f16x2 (lo: bytes 0-1, hi: bytes 2-3), no shift for the high half
DEVI void cvt_e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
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
DEVI void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
DEVI uint32_t mapa(uint32_t a, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEVI float4 ld_dsm4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a));
  return v;
}
DEVI float ld_dsm(uint32_t a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a));
  return v;
}
DEVI void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
DEVI void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
DEVI void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
DEVI void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(n) : "memory"); }
DEVI void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
DEVI void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(a), "r"(bytes) : "memory");
}
DEVI void st_async4(uint32_t ra, float a, float b, float c, float d, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];\n"
               ::"r"(ra), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rmbar) : "memory");
}
DEVI void st_async1(uint32_t ra, float a, uint32_t rmbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
               ::"r"(ra), "r"(__float_as_uint(a)), "r"(rmbar) : "memory");
}
DEVI void mbar_wait0(uint32_t a) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(a) : "memory");
}

// RMSNorm over a 64-dim head held by 8 consecutive lanes (8 values each), then interleaved RoPE at `pos`
// (angle = fp32(pos * inv_freq) as the reference, reduced mod 2*pi in fp64, then the MUFU sin/cos).
DEVI void norm_rope8(float (&x)[8], float4 iv, float pos, float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k] * rs, x1 = x[2 * k + 1] * rs;
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}

constexpr float POFF = 8.f;  // P' = 2^(s - m + POFF); cancels in o = PV / l

struct St {
  float m0, m1, l0, l1;
  float acc[8][4];  // [n-tile j = 4qq + r][row A e0, e1, row B e0, e1]: dim 32qq + 8t + 4e + r
};

// One 32-token tile: rows g = A (lo/hi: valid key range relative to the tile, inclusive), g + 8 = B.
template <bool MASK>
DEVI void tile(St& S, const uint32_t (&aq)[4][4], uint32_t kb, uint32_t vb, int kh, float sc, int lane, int loA,
               int hiA, int loB, int hiB) {
  const int g = lane >> 2, t = lane & 3;
  float s[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
    uint32_t r[4];
    ldsm_x4(kb + swz(nt * 8 + (lane & 7), kh * 4 + (lane >> 3)), r[0], r[1], r[2], r[3]);
#pragma unroll
    for (int m = 0; m < 4; m++)
    {
      uint32_t b0, b1;
      cvt_e4m3x4(r[m], b0, b1);
      mma_f16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], aq[m][0], aq[m][1], aq[m][2], aq[m][3], b0, b1);
    }
  }
  float mx0 = NEG_INF, mx1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
#pragma unroll
    for (int e = 0; e < 2; e++) {
      if (MASK) {
        const int tk = nt * 8 + 2 * t + e;
        s[nt][e] = (tk >= loA && tk <= hiA) ? s[nt][e] : NEG_INF;
        s[nt][2 + e] = (tk >= loB && tk <= hiB) ? s[nt][2 + e] : NEG_INF;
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
      uint32_t bb0[4], bb1[4];
      cvt_e4m3x4(xa, bb0[0], bb0[1]);
      cvt_e4m3x4(xb, bb0[2], bb0[3]);
      cvt_e4m3x4(ya, bb1[0], bb1[1]);
      cvt_e4m3x4(yb, bb1[2], bb1[3]);
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int j = 4 * qq + r;
        mma_f16(S.acc[j][0], S.acc[j][1], S.acc[j][2], S.acc[j][3], pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3],
                bb0[r], bb1[r]);
      }
    }
  }
}

// smem: [0, qs_off): K/V tiles (tile k: K at k*8192, V at k*8192 + 4096), later reused for the partials
//       (o [R][64] f32, lse [R]) and the decode warp-merge scratch; [qs_off, +R*128): q in f16 [R][64]
// MINB: min CTAs per SM for the register allocator (decode MINB 3 = 80 regs, 3 CTAs/SM: more clusters co-resident)
template <bool VER, int NW, int MINB>
__global__ void __launch_bounds__(NW * 32, MINB) sl_kernel(const Params p) {
  static_assert(NW == 8 || (VER && NW == 16), "8 warps, or 16 for verify");
  constexpr int NT = NW * 32;
  extern __shared__ __align__(1024) uint8_t sm[];
  constexpr int R = VER ? 128 : 16;  // partial rows: token j * 16 + q head
  cg::cluster_group cluster = cg::this_cluster();
  const int NS = (int)cluster.num_blocks();  // any size (host: 1..16)
  const int s = (int)cluster.block_rank();
  const int ncl = p.ncl;
  const int b = ncl == 1 ? (int)blockIdx.y : (int)blockIdx.y / ncl;
  const int cl = (int)blockIdx.y - b * ncl;  // cluster index within the request
  if (ncl > 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // merge kernel (PDL) may start
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = VER ? p.L : 1;
  uint8_t* qs = sm + p.qs_off;
  constexpr int PS = 68;                       // partial row stride (floats): conflict-free float4 reads
  float* part = reinterpret_cast<float*>(sm);  // [R][PS]
  float* plse = part + R * PS;                 // [R]

  // ---- loads that depend on nothing
  STAMP(0);
  // push merge (decode): staging [(R + 16) (row, rank) entries][64] + lse [R + 16] + mbarrier, after the q rows
  const bool push = p.push != 0;
  float* pst = reinterpret_cast<float*>(sm + p.qs_off + R * 128);
  const uint32_t pmb = smem_u32(pst + (R + 16) * 65);
  if (push) {
    if (threadIdx.x == 0) {
      const int rl = ((int)cluster.block_rank() * R) / (int)cluster.num_blocks();
      const int rc = (((int)cluster.block_rank() + 1) * R) / (int)cluster.num_blocks() - rl;
      const int nlive = max(0, min(rl + rc, (VER ? p.L : 1) * 16) - rl);  // rows j * 16 + h with j < L get pushed
      mbar_init(pmb, 1);
      fence_mbar_init();
      mbar_expect_tx(pmb, (uint32_t)(nlive * (int)cluster.num_blocks() * 65 * 4));
    }
    cluster_arrive_relaxed();  // phase 1: the barrier is initialized (waited for right before the first push)
  }
  const int seq = __ldg(p.seq + b);
  const int c8 = tid & 7;
  const float4 iv = __ldg(reinterpret_cast<const float4*>(p.invf) + c8);
  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int NSP = NS * ncl, sp = cl * NS + s;  // split sp of NSP over the request's tiles
  const int t_lo = (sp * ntile) / NSP, nt = ((sp + 1) * ntile) / NSP - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles; rows past the cached keys are zero-filled (the new-token rows are written after the wait). Inputs
  // only (page table, cache rows below seq): under PDL (layer chain) they go out before griddepcontrol.wait.
  // The page-table loads of a warp's first PTW tiles are all issued before any cp.async (one DRAM round trip, not
  // one per tile); tiles past NW * PTW (large CTAs) take the per-tile loop.
  auto issue_kv = [&]() {
    constexpr int PTW = 3;
    const int pmask = (1 << p.page_lg) - 1;
    int pg[PTW];
#pragma unroll
    for (int u = 0; u < PTW; u++) {
      const int k = warp + NW * u, i0 = (t_lo + k) * 32;
      pg[u] = 0;
      if (k < nt && i0 + lane < ncached) pg[u] = __ldg(ptr + ((lo + i0 + lane) >> p.page_lg));
    }
#pragma unroll 1
    for (int u = 0; warp + NW * u < nt; u++) {  // one copy of the issue code (small SASS)
      const int k = warp + NW * u, i0 = (t_lo + k) * 32;
      int pgv = u == 0 ? pg[0] : (u == 1 ? pg[1] : pg[2]);
      if (u >= PTW) pgv = i0 + lane < ncached ? __ldg(ptr + ((lo + i0 + lane) >> p.page_lg)) : 0;
      const int row = (pgv << p.page_lg) + ((lo + i0 + lane) & pmask);
      const int nval = ncached - i0;
#pragma unroll
      for (int jj = 0; jj < 8; jj++) {
        const int tk = 4 * jj + (lane >> 3);
        const int r = __shfl_sync(0xffffffffu, row, tk);
        const bool ok = tk < nval;
        const size_t src = (size_t)(ok ? r : 0) * 128 + c8 * 16;
        cp_async16(sb + k * 8192 + swz(tk, c8), p.kc + src, ok);
        cp_async16(sb + k * 8192 + 4096 + swz(tk, c8), p.vc + src, ok);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
  if (p.pdl) {
    issue_kv();  // group 0 = K/V
    asm volatile("griddepcontrol.wait;" ::: "memory");  // the qkv GEMM's output is complete and visible
  }
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0, or group 1 under PDL); thread (row, chunk c8)
  constexpr int NQ = VER ? R * 8 / NT : 1;
#pragma unroll
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    const bool ok = (pr >> 4) < L;
    if (pr < R)
      cp_async16(qsb + pr * 128 + 16 * c8,
                 p.qkv + (ok ? (size_t)(b * L + (pr >> 4)) * p.stride_tok + (pr & 15) * 64 + 8 * c8 : 0), ok);
  }
  asm volatile("cp.async.commit_group;\n" ::);
  // new keys/values: warp j = token, lane = (which = k0, k1, v0, v1) x 8 lanes
  const int nj = warp, which = lane >> 3;
  uint4 nraw = make_uint4(0, 0, 0, 0);
  long long nloc = 0;
  if (nj < L) {
    const void* np_ = p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 + (which >> 1) * 128 + (which & 1) * 64 + 8 * c8;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(nraw.x), "=r"(nraw.y), "=r"(nraw.z), "=r"(nraw.w)
                 : "l"(np_) : "memory");  // the qkv GEMM's output: ordered after griddepcontrol.wait
    nloc = p.loc[b * L + nj];
  }
  // this CTA's merge rows: thread (row mr, dims md0..md0+7)
  const int r_lo = (s * R) / NS, rpc = ((s + 1) * R) / NS - r_lo;  // this CTA's merge rows
  const int mr = tid >> 3, md0 = 8 * c8;
  const int grow = r_lo + mr;
  const bool mlive = mr < rpc && (grow >> 4) < L;
  uint2 graw0 = make_uint2(0u, 0u), graw1 = make_uint2(0u, 0u);
  if (mlive && ncl == 1) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + (grow >> 4)) * p.stride_tok + 20 * 64 + (grow & 15) * 64 + 4 * c8;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw0.x), "=r"(graw0.y) : "l"(gp) : "memory");
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(graw1.x), "=r"(graw1.y) : "l"(gp + 32) : "memory");
  }
  STAMP(1);
  if (!p.pdl) issue_kv();  // group 1 = K/V
  STAMP(2);

  // ---- new tokens owned by this CTA: k RMSNorm + RoPE, / scale, E4M3 -> cache row (smem tile after the wait)
  const int ni = ncached + nj;
  const int nk = (ni >> 5) - t_lo;
  const bool nown = nj < L && nk >= 0 && nk < nt;  // warp-uniform
  const bool is_k = which < 2;
  const int ncol = (which & 1) * 64 + 8 * c8;
  uint2 nw = make_uint2(0u, 0u);
  if (nown) {
    float x[8], xn[8];
    bf16x8(nraw, x);
#pragma unroll
    for (int e = 0; e < 8; e++) xn[e] = x[e];
    norm_rope8(xn, iv, (float)(seq + nj), p.eps);
    const float rsc = __frcp_rn(is_k ? ksc : vsc);
    float y[8];
#pragma unroll
    for (int e = 0; e < 8; e++) y[e] = (is_k ? xn[e] : x[e]) * rsc;
    nw = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
    *reinterpret_cast<uint2*>((is_k ? p.kc : p.vc) + nloc * 128 + ncol) = nw;
  }
  STAMP(3);
  // ---- q: RMSNorm, RoPE -> f16, in place (each thread rewrites the 16 bytes it copied)
  if (p.pdl)
    asm volatile("cp.async.wait_group 0;\n" ::);  // q is the newest group under PDL (K/V went out first)
  else
    asm volatile("cp.async.wait_group 1;\n" ::);
#pragma unroll 1
  for (int k = 0; k < NQ; k++) {
    const int pr = (tid >> 3) + (NT / 8) * k;
    uint4* qp = reinterpret_cast<uint4*>(qs + pr * 128 + 16 * c8);
    float x[8];
    bf16x8(pr < R ? *qp : make_uint4(0, 0, 0, 0), x);
    norm_rope8(x, iv, (float)(seq + (pr >> 4)), p.eps);
    if (pr < R) *qp = make_uint4(pack_h2(x[0], x[1]), pack_h2(x[2], x[3]), pack_h2(x[4], x[5]), pack_h2(x[6], x[7]));
  }
  STAMP(4);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();  // cp.async.wait_group is per-thread: all K/V tile writes (incl. zero-fills) must land before the new-token store
  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;
  __syncthreads();
  STAMP(5);

  // ---- attention: warp (kv head kh, quarter wq)
  const int kh = (warp >> 2) & 1, wq = warp & 3, half = warp >> 3;  // half: 16-warp verify
  const int jA = VER ? min(2 * wq, L - 1) : 0, jB = VER ? min(2 * wq + 1, L - 1) : 0;
  uint32_t aq[4][4];
  {
    const uint8_t* qa = qs + (jA * 16 + kh * 8 + g) * 128 + 8 * t;
    const uint8_t* qb = qs + (jB * 16 + kh * 8 + g) * 128 + 8 * t;
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const uint2 ua = *reinterpret_cast<const uint2*>(qa + 32 * m);
      const uint2 ub = *reinterpret_cast<const uint2*>(qb + 32 * m);
      aq[m][0] = ua.x;
      aq[m][1] = ub.x;
      aq[m][2] = ua.y;
      aq[m][3] = ub.y;
    }
  }
  const float sc = p.sm_log2 * ksc;
  // valid key indices of token j: [max(seq + j - (W-1), 0) - lo, ncached + j]
  const int loA = max(seq + jA - (p.window - 1), 0) - lo, hiA = ncached + jA;
  const int loB = max(seq + jB - (p.window - 1), 0) - lo, hiB = ncached + jB;
  St S;
  S.m0 = S.m1 = NEG_INF;
  S.l0 = S.l1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) S.acc[j][0] = S.acc[j][1] = S.acc[j][2] = S.acc[j][3] = 0.f;
#pragma unroll 1
  for (int k = VER ? half : wq; k < nt; k += VER ? NW / 8 : 4) {
    const int i0 = (t_lo + k) * 32;
    const uint32_t kb = sb + k * 8192;
    if (VER && i0 >= loB && i0 + 31 <= hiA)
      tile<false>(S, aq, kb, kb + 4096, kh, sc, lane, 0, 0, 0, 0);
    else
      tile<true>(S, aq, kb, kb + 4096, kh, sc, lane, loA - i0, hiA - i0, loB - i0, hiB - i0);
  }
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 1);
  S.l0 += __shfl_xor_sync(0xffffffffu, S.l0, 2);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 1);
  S.l1 += __shfl_xor_sync(0xffffffffu, S.l1, 2);
  __syncthreads();  // tiles are dead from here on
  STAMP(6);

  if (VER && NW == 16) {  // the two halves of each (kv head, token pair): half 1 -> smem, half 0 merges
    float* scr = plse + R;  // [8 warps][36][32 lanes]: m0, l0, m1, l1, acc[32]
    float* my = scr + (warp & 7) * 36 * 32 + lane;
    if (half == 1) {
      my[0] = S.m0;
      my[32] = S.l0;
      my[64] = S.m1;
      my[96] = S.l1;
#pragma unroll
      for (int j = 0; j < 8; j++)
#pragma unroll
        for (int e = 0; e < 4; e++) my[(4 + 4 * j + e) * 32] = S.acc[j][e];
    }
    __syncthreads();
    if (half == 0) {
      const float om0 = my[0], ol0 = my[32], om1 = my[64], ol1 = my[96];
      const float M0 = fmaxf(S.m0, om0), M1 = fmaxf(S.m1, om1);
      const float u0 = M0 == NEG_INF ? 0.f : M0, u1 = M1 == NEG_INF ? 0.f : M1;
      const float a0 = ex2(S.m0 - u0), b0 = ex2(om0 - u0), a1 = ex2(S.m1 - u1), b1 = ex2(om1 - u1);
      S.m0 = M0;
      S.m1 = M1;
      S.l0 = a0 * S.l0 + b0 * ol0;
      S.l1 = a1 * S.l1 + b1 * ol1;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        S.acc[j][0] = a0 * S.acc[j][0] + b0 * my[(4 + 4 * j) * 32];
        S.acc[j][1] = a0 * S.acc[j][1] + b0 * my[(5 + 4 * j) * 32];
        S.acc[j][2] = a1 * S.acc[j][2] + b1 * my[(6 + 4 * j) * 32];
        S.acc[j][3] = a1 * S.acc[j][3] + b1 * my[(7 + 4 * j) * 32];
      }
    }
  }
  if (push) cluster_wait();  // phase 1: every CTA's mbarrier is initialized (all threads; arrived at kernel start)
  if (VER && half == 0 && push) {  // push this warp's rows (dims 32qq + 8t + 4e + r, r = 0..3 consecutive)
    const int rA = jA * 16 + kh * 8 + g, rB = jB * 16 + kh * 8 + g;
    const float iA = S.l0 > 0.f ? __frcp_rn(S.l0) : 0.f, iB = S.l1 > 0.f ? __frcp_rn(S.l1) : 0.f;
#pragma unroll
    for (int which = 0; which < 2; which++) {
      if (2 * wq + which < L) {
        const int row = which ? rB : rA;
        const float iv = which ? iB : iA;
        const int k = ((row + 1) * NS - 1) / R, slot = (row - (k * R) / NS) * NS + s;
        const uint32_t rb = mapa(smem_u32(pst), k), rmb = mapa(pmb, k);
#pragma unroll
        for (int qq = 0; qq < 2; qq++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 2 * which + e;
            st_async4(rb + (slot * 64 + 32 * qq + 8 * t + 4 * e) * 4, S.acc[4 * qq + 0][c] * iv,
                      S.acc[4 * qq + 1][c] * iv, S.acc[4 * qq + 2][c] * iv, S.acc[4 * qq + 3][c] * iv, rmb);
          }
        if (t == 0) {
          const float ml = which ? S.m1 : S.m0, ll = which ? S.l1 : S.l0;
          st_async1(rb + ((R + 16) * 64 + slot) * 4, ll > 0.f ? ml + __log2f(ll) - POFF : NEG_INF, rmb);
        }
      }
    }
  } else if (VER && half == 0) {
    const int rA = jA * 16 + kh * 8 + g, rB = jB * 16 + kh * 8 + g;
    const float iA = S.l0 > 0.f ? __frcp_rn(S.l0) : 0.f, iB = S.l1 > 0.f ? __frcp_rn(S.l1) : 0.f;
    const bool wA = 2 * wq < L, wB = 2 * wq + 1 < L;
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int d = 32 * qq + 8 * t + 4 * e + r;
          if (wA) part[rA * PS + d] = S.acc[4 * qq + r][e] * iA;
          if (wB) part[rB * PS + d] = S.acc[4 * qq + r][2 + e] * iB;
        }
    if (t == 0) {
      if (wA) plse[rA] = S.l0 > 0.f ? S.m0 + __log2f(S.l0) - POFF : NEG_INF;
      if (wB) plse[rB] = S.l1 > 0.f ? S.m1 + __log2f(S.l1) - POFF : NEG_INF;
    }
  } else if (!VER) {
    float* scr = plse + R;  // [8 warps][8 rows][66]: m, l, acc[64]
    float* my = scr + (warp * 8 + g) * 66;
    if (t == 0) {
      my[0] = S.m0;
      my[1] = S.l0;
    }
#pragma unroll
    for (int qq = 0; qq < 2; qq++)
#pragma unroll
      for (int r = 0; r < 4; r++)
#pragma unroll
        for (int e = 0; e < 2; e++) my[2 + 32 * qq + 8 * t + 4 * e + r] = S.acc[4 * qq + r][e];
    __syncthreads();
    if (tid < 128) {  // row h = tid >> 3 = kv head h >> 3, g = h & 7
      const int h = tid >> 3;
      const float* src = scr + ((h >> 3) * 32 + (h & 7)) * 66;  // warp (h >> 3) * 4 + q -> + q * 8 * 66
      float M = NEG_INF;
#pragma unroll
      for (int q = 0; q < 4; q++) M = fmaxf(M, src[q * 528]);
      const float mu = M == NEG_INF ? 0.f : M;
      float l = 0.f, o[8];
#pragma unroll
      for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float w = ex2(src[q * 528] - mu);
        l += w * src[q * 528 + 1];
#pragma unroll
        for (int e = 0; e < 8; e++) o[e] += w * src[q * 528 + 2 + md0 + e];
      }
      const float inv = l > 0.f ? __frcp_rn(l) : 0.f;
      if (!push) {
#pragma unroll
        for (int e = 0; e < 8; e++) part[h * PS + md0 + e] = o[e] * inv;
        if (c8 == 0) plse[h] = l > 0.f ? mu + __log2f(l) - POFF : NEG_INF;
      } else {
        // row h's owner k (rows [kR/NS, (k+1)R/NS)), entry (h - r_lo(k)) * NS + s of its staging
        const int k = ((h + 1) * NS - 1) / R, slot = (h - (k * R) / NS) * NS + s;
        const uint32_t rb = mapa(smem_u32(pst), k), rmb = mapa(pmb, k);
        st_async4(rb + (slot * 64 + md0) * 4, o[0] * inv, o[1] * inv, o[2] * inv, o[3] * inv, rmb);
        st_async4(rb + (slot * 64 + md0 + 4) * 4, o[4] * inv, o[5] * inv, o[6] * inv, o[7] * inv, rmb);
        if (c8 == 0) st_async1(rb + ((R + 16) * 64 + slot) * 4, l > 0.f ? mu + __log2f(l) - POFF : NEG_INF, rmb);
      }
    }
  }
  STAMP(7);
  if (!push) {
    cluster_arrive();
    cluster_wait();  // every CTA's partial is in its smem
  }
  STAMP(8);

  // ---- gather rows [r_lo, r_lo + rpc) of every CTA of the cluster (DSMEM, one round trip): task
  // (row mr', rank k, chunk c8) -> local staging so[(mr' * NS + k)][64], sl_[mr' * NS + k]
  float* so = push ? pst : plse + R + (VER ? 0 : 8 * 8 * 66);  // past the partials (and the dead decode scratch)
  float* sl_ = so + (R + 16) * 64;  // rpc * NS <= R + NS - 1 staged (row, rank) pairs
  if (push) {
    cluster_arrive_relaxed();  // phase 2 (pushes issued); waited for before exit
    mbar_wait0(pmb);           // every rank's partial of this CTA's rows has landed in the staging
  } else {
    constexpr int NTK = (8 * (R + 15) + NT - 1) / NT;
    float lk[NTK];
    float4 va[NTK], vb[NTK];
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3, k = rk % NS, row = r_lo + rk / NS;
      if (rk < rpc * NS) {
        const uint32_t ra = mapa(smem_u32(part + row * PS + 4 * c8), k);
        lk[u] = ld_dsm(mapa(smem_u32(plse + row), k));
        va[u] = ld_dsm4(ra);
        vb[u] = ld_dsm4(ra + 128);
      }
    }
#pragma unroll
    for (int u = 0; u < NTK; u++) {
      const int q = tid + NT * u;
      const int rk = q >> 3;  // = mr' * NS + k
      if (rk < rpc * NS) {
        if (c8 == 0) sl_[rk] = lk[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 4 * c8) = va[u];
        *reinterpret_cast<float4*>(so + rk * 64 + 32 + 4 * c8) = vb[u];
      }
    }
  }
  STAMP(9);
  if (!push) {
    cluster_arrive_relaxed();  // done reading the other CTAs' smem (values consumed)
    __syncthreads();
  }
  // ---- merge (local smem); thread (row mr, c8) holds dims 4c8..4c8+3 (o[0..3]) and 32+4c8..+3 (o[4..7])
  float o[8];
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
  if (mr < rpc) {
    const float* sr = so + mr * NS * 64;
    const float* lr = sl_ + mr * NS;
    // groups of 4 ranks, unrolled with predicates: 4 independent smem loads in flight (compact code)
    float M = NEG_INF;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) M = fmaxf(M, k0 + u < NS ? lr[k0 + u] : NEG_INF);
    }
    const float mu = M == NEG_INF ? 0.f : M;
    float den = 0.f;
#pragma unroll 1
    for (int k0 = 0; k0 < NS; k0 += 4) {
#pragma unroll
      for (int u = 0; u < 4; u++) {
        const int k = k0 + u;
        if (k < NS) {
          const float w = ex2(lr[k] - mu);
          den += w;
          const float4 xa = *reinterpret_cast<const float4*>(sr + k * 64 + 4 * c8);
          const float4 xb = *reinterpret_cast<const float4*>(sr + k * 64 + 32 + 4 * c8);
          o[0] += w * xa.x;
          o[1] += w * xa.y;
          o[2] += w * xa.z;
          o[3] += w * xa.w;
          o[4] += w * xb.x;
          o[5] += w * xb.y;
          o[6] += w * xb.z;
          o[7] += w * xb.w;
        }
      }
    }
    const float inv = den > 0.f ? (ncl == 1 ? vsc : 1.f) * __frcp_rn(den) : 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) o[e] *= inv;
    if (ncl > 1 && (grow >> 4) < L) {  // this cluster's partial of row grow -> workspace (merged by sl_merge)
      const size_t slot = (size_t)(b * ncl + cl) * R + grow;
      *reinterpret_cast<float4*>(p.ws + slot * 64 + 4 * c8) = make_float4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<float4*>(p.ws + slot * 64 + 32 + 4 * c8) = make_float4(o[4], o[5], o[6], o[7]);
      if (c8 == 0) p.wsl[slot] = den > 0.f ? mu + __log2f(den) : NEG_INF;
    }
  }
  if (ncl > 1) {  // uniform: the merge kernel normalizes and gates
    STAMP(10);
    cluster_wait();
    STAMP(11);
    return;
  }
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ss += o[e] * o[e];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (mlive) {
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    float gt[8];
    bf16x8(make_uint4(graw0.x, graw0.y, graw1.x, graw1.y), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(o[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(o[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + (grow >> 4)) * 1024 + (grow & 15) * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
  STAMP(10);
  cluster_wait();  // nobody reads this CTA's smem any more
  STAMP(11);
}

DEVI float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
DEVI float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// Merge of the ncl cluster partials of each row (full layers), then RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
// grid B * L * 16 (one CTA per row j * 16 + h), 256 threads: thread (partial group pg = tid >> 3, c8 = tid & 7)
// loads partials pg, pg + 32, ... (dims 4c8..+3 and 32+4c8..+3) all at once, merges them locally, then the 32 groups
// are merged through smem by warp 0's first 8 lanes. Launched with programmatic stream serialization: the partials
// are read only after griddepcontrol.wait (ld.global.cg, asm volatile).
constexpr int MG_MAXP = 6;  // partials per thread: ncl <= 32 * 6
__global__ void __launch_bounds__(256) sl_merge(const Params p, int R) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h, ncl = p.ncl;
  // inputs of the step (not written by sl_kernel): gate, v scale
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // sl_kernel's partials are complete and visible
  const size_t base = (size_t)b * ncl * R + row;
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = NEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * R;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = NEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == NEG_INF ? 0.f : m;
  float o[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) o[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      o[0] += w * xa[u].x;
      o[1] += w * xa[u].y;
      o[2] += w * xa[u].z;
      o[3] += w * xa[u].w;
      o[4] += w * xb[u].x;
      o[5] += w * xb[u].y;
      o[6] += w * xb[u].z;
      o[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = o[e];
  __syncthreads();
  if (tid < 8) {  // warp 0, lanes 0..7 (pg 0): merge the 32 groups
    float M = NEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == NEG_INF ? 0.f : M;
    float dd = 0.f, oo[8];
#pragma unroll
    for (int e = 0; e < 8; e++) oo[e] = 0.f;
#pragma unroll 4
    for (int q = 0; q < 32; q++) {
      const float* r = red[q][c8];
      const float w = ex2(r[0] - mv);
      dd += w * r[1];
#pragma unroll
      for (int e = 0; e < 8; e++) oo[e] += w * r[2 + e];
    }
    const float inv = dd > 0.f ? vsc * __frcp_rn(dd) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      oo[e] *= inv;
      ss += oo[e] * oo[e];
    }
    ss += __shfl_xor_sync(0xffu, ss, 1);
    ss += __shfl_xor_sync(0xffu, ss, 2);
    ss += __shfl_xor_sync(0xffu, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
    float gt[8];
    bf16x8(make_uint4(g0.x, g0.y, g1.x, g1.y), gt);
    uint4 w;
    __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
      const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
      wh[k] = __floats2bfloat162_rn(y0, y1);
    }
    __nv_bfloat16* op = p.out + (size_t)(b * L + j) * 1024 + h * 64 + 4 * c8;
    *reinterpret_cast<uint2*>(op) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(op + 32) = make_uint2(w.z, w.w);
  }
}

}  // namespace sl

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// kernel attributes only ever grow (one setting serves every smaller launch)
template <bool VER, int NW, int MB>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW, MB>;
  cudaError_t e = cudaSuccess;
  if (smem > smem_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (e != cudaSuccess) return e;
    smem_set = smem;
  }
  if (ns > 8 && !np_set) {
    e = cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return e;
    np_set = true;
  }
  return e;
}

static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr,
                                 int pdl = 0) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)ns, (unsigned)B, 1);
  cfg.blockDim = dim3(32 * nw, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = stream;
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = (unsigned)ns;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (pdl) {
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 2;
  }
  return cfg;
}

template <bool VER, int NW, int MB>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW, MB>(smem, ns)));
  cudaLaunchAttribute attr[2];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr, p.pdl);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW, MB>, p));
}

template <bool VER, int NW, int MB>
static int sl_occ(int ns, int smem) {
  int n = 0;
  if (sl_attr<VER, NW, MB>(smem, ns) != cudaSuccess) return 0;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, 1, smem, NW, 0, attr);
  if (cudaOccupancyMaxActiveClusters(&n, sl::sl_kernel<VER, NW, MB>, &cfg) != cudaSuccess) return 0;
  return n;
}

// max co-resident clusters for (L, ns, smem, warps); 0 = cannot launch
int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw) {
  const int n = L == 1 ? (nw == 3 ? sl_occ<false, 8, 3>((int)ns, (int)smem) : sl_occ<false, 8, 0>((int)ns, (int)smem))
                       : (nw == 16 ? sl_occ<true, 16, 1>((int)ns, (int)smem) : sl_occ<true, 8, 0>((int)ns, (int)smem));
  cudaGetLastError();  // clear any error of the attribute calls (e.g. smem above the opt-in limit)
  return n;
}

static unsigned long long* g_sl_prof = nullptr;  // LAB builds only
void sl_prof_set(at::Tensor buf) {
  g_sl_prof = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
}

void sl_launch(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
               at::Tensor ksc, at::Tensor vsc, at::Tensor invf, at::Tensor out, int64_t B, int64_t L,
               int64_t stride_tok, int64_t stride_pt, int64_t page, int64_t window, int64_t ns, int64_t smem,
               int64_t qs_off, double sm_log2, double eps, int64_t nw, at::Tensor ws, at::Tensor wsl, int64_t ncl,
               int64_t push, int64_t pdl) {
  TORCH_CHECK(!(pdl && ncl > 1), "SL2: PDL launch only with one cluster per request (sl_merge reads gate rows early)");
  sl::Params p;
  p.pdl = pdl ? 1 : 0;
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
  p.stride_tok = (int)stride_tok;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "SL: page size must be a power of two");
  p.page_lg = lg;
  p.window = (int)window;
  p.L = (int)L;
  p.qs_off = (int)qs_off;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = g_sl_prof;
  p.ncl = (int)ncl;
  p.push = push ? 1 : 0;
  p.ws = ncl > 1 ? reinterpret_cast<float*>(ws.data_ptr()) : nullptr;
  p.wsl = ncl > 1 ? reinterpret_cast<float*>(wsl.data_ptr()) : nullptr;
  const int gy = (int)(B * ncl);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  if (L == 1 && nw == 3)  // decode, 8 warps, 3 CTAs/SM
    sl_go<false, 8, 3>(p, (int)ns, gy, (int)smem, stream);
  else if (L == 1)
    sl_go<false, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  else if (nw == 16)
    sl_go<true, 16, 1>(p, (int)ns, gy, (int)smem, stream);
  else
    sl_go<true, 8, 0>(p, (int)ns, gy, (int)smem, stream);
  TORCH_CHECK(ncl <= 32 * sl::MG_MAXP, "SL: too many clusters per request for sl_merge");
  if (ncl > 1) {  // merge the clusters' partials (programmatic dependent launch: overlaps sl_kernel's tail)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_merge, p, (int)(L == 1 ? 16 : 128)));
  }
}
