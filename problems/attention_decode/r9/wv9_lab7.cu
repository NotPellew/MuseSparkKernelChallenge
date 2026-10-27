// WV9 (round 9, L1): warp-specialized FP8 GQA verify kernel, Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache.
//   After the board's hybrid pre-kernel (q -> E4M3 [T][16][64], new K/V rows already stored in the cache).
//   One CTA per (split, request), 384 threads, 1 CTA/SM, roles:
//     WG0 warp 0 (+ warp 3 with NLD=2, all 4 warps with NLD=4 = LOADONLY diagnostic only): LOADER. Page-table
//       entries of tile k+2 are loaded (LDG, coalesced) while tile k is issued; per row one SHFL broadcast; K and V
//       128-byte rows by cp.async 16 B (each warp-instruction covers 4 whole rows), zero-filled past the request's
//       end; cp.async.mbarrier.arrive.noinc landed[s].
//     WG0 warps 1-2: TRANSPOSER. wait landed[s]; V raw [BN keys][128 B] -> fp8 V^T per kv head [64 dims][keys]
//       (wv8's judge-proven FP8PV byte transpose, keys permuted to the wgmma A-fragment order); fence.proxy.async;
//       arrive full[s] and empty[s] (per thread).
//     WG1, WG2: CONSUMERS, kv head kh = wg - 1, M = 64 rows (row = token * 8 + q head of the group).
//       S = Q K^T: wgmma m64nBNk32 e4m3 SS x 2; online softmax (FP32, exp2), P -> E4M3 (x 2^8, as FA3/wv8);
//       O += P V: wgmma m64n64k32 e4m3 RS x BN/32 (P from registers, V^T from smem).
//       MODE 0 SYNC: QK -> wait -> softmax -> PV -> wait -> release.  MODE 1 OVL (FA3 IntraWGOverlap):
//       QK(k) and PV(k-1) in flight together; wait<1>; softmax(k); wait<0>; release k-1; rescale O; pack P(k).
//   One barrier triple per stage (landed / full / empty). Partials (normalized o, log2-lse) in wv8's ws/wsl layout;
//   wv_merge (= wv8's, judge-proven, PDL) merges splits and applies RMSNorm(o v_scale) x sigmoid(gate) -> bf16.
// WV_EMU (sm_80+, local testing): the same roles, mbarriers, smem layouts; mma.sync instead of wgmma, no setmaxnreg.
// VAR bits: 1 D_LOADONLY (transposer and consumers only wait/release: the ring alone), 2 D_LOADVT (the transposer
// runs, consumers only wait/release), 4 NOFC (no consumer-side fence.proxy.async after the full wait), 8 PROF
// (clock64 phase sums per role -> p.prof), 16 FUSE (no pre-kernel: the consumers RMSNorm(+RoPE) q -> E4M3 into the
// Q tile (named barrier); the CTA whose segment holds the new tokens has them zero-filled by the loader, and the
// transposer warps normalize/rope/quantize the new K/V rows, store them at cache_loc and into the landed smem tile
// before the transpose). 1 and 2 are DIAGNOSTICS (wrong results by design).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv9 {

struct Params {
  const uint8_t* q8;         // [B*L][16][64] fp8 (pre-kernel)
  uint8_t* kc;               // [rows][128] fp8 (FUSE: the new rows are written here)
  uint8_t* vc;
  const long long* loc;      // [B*L] cache rows of the new tokens (FUSE)
  const float* invf;         // [32] RoPE inverse frequencies (FUSE, sliding layers), nullptr = no RoPE
  const int* pt;             // [B][stride_pt]
  const int* seq;            // [B] cached tokens (the L new ones follow)
  const __nv_bfloat16* qkv;  // [B*L][stride_tok] (gate for the merge)
  const float* ksc;
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  float* ws;                 // [B*nsplit][128][64]
  float* wsl;                // [B*nsplit][128]
  int L, stride_pt, page_lg, nsplit, stride_tok;
  int window;                // 0 = full layer; else token j attends [max(seq + j - (window - 1), 0), seq + j]
  int B;                     // requests
  int tu_bn;                 // TU (token-uniform split): the main kernel's BN (the merge recomputes the split); 0 = static
  float sm_log2, eps;
  long long* prof;           // PROF: [grid][16]
};

constexpr float POFF = 8.f;  // P = 2^(x - m + 8) <= 256 (E4M3 max 448)

WDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#ifndef WV9_SYNC_LOAD
WDEV void cp16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
WDEV void cp_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(bar) : "memory");
}
#else
// local racecheck build only: synchronous 16-byte copies + a plain (release) mbarrier arrive, so the sanitizer sees the
// producer -> consumer ordering through ordinary mbarrier semantics (it does not follow cp.async.mbarrier.arrive
// completion across threads)
WDEV void cp16(uint32_t dst, const void* src, bool valid) {
  uint4 v = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0u, 0u, 0u, 0u);
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
WDEV void cp_arrive_noinc(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
#endif
WDEV void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
WDEV void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
WDEV void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred q;\n WV9_W:\n mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n @!q bra WV9_W;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
WDEV void mb_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
WDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
WDEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
WDEV uint32_t mapa(uint32_t addr, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
WDEV float ld_dsm(uint32_t a) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(a) : "memory");
  return v;
}
WDEV float4 ld_dsm4(uint32_t a) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
  return v;
}
// 128B swizzle: 16-byte chunk c of 128-byte row r (tile base 1024-aligned)
WDEV uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
WDEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// 2^x on the FMA/ALU pipes (no MUFU): round-to-nearest split x = r + f, f in [-0.5, 0.5], degree-3 fit of 2^f (max rel
// err 2e-4, below the E4M3 rounding of P), exponent added to the bits; x clamped at -126 (wv8's ex2_poly)
WDEV float ex2_poly(float x) {
  x = fmaxf(x, -126.f);
  const float t = x + 12582912.f;
  const float r = t - 12582912.f;
  const float f = x - r;
  float q = fmaf(f, 0.053027354180812836f, 0.24221421778202057f);
  q = fmaf(q, f, 0.6935727000236511f);
  q = fmaf(q, f, 0.9999590516090393f);
  return __int_as_float(__float_as_int(q) + (__float_as_int(t) << 23));
}
WDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
WDEV uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
WDEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(a), "r"(v) : "memory"); }
WDEV uint32_t e4m3x2(float lo, float hi) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
WDEV uint32_t f4_to_e4m3x4(float a, float b, float c, float d) { return e4m3x2(a, b) | (e4m3x2(c, d) << 16); }
WDEV void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
// interleaved RoPE of 8 dims (4 pairs) at position pos: fp32 angle as the reference, reduced mod 2 pi in fp64, then
// the MUFU sin/cos (wv8's, judge-proven in WV /f)
WDEV void rope8(float (&x)[8], const float* invf, int c8, float pos) {
  const float4 iv = __ldg(reinterpret_cast<const float4*>(invf) + c8);
  const float ivs[4] = {iv.x, iv.y, iv.z, iv.w};
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const double a = (double)__fmul_rn(pos, ivs[k]);
    const float r = (float)fma(-rint(a * 0.15915494309189535), 6.283185307179586, a);
    float sn, cs;
    __sincosf(r, &sn, &cs);
    const float x0 = x[2 * k], x1 = x[2 * k + 1];
    x[2 * k] = x0 * cs - x1 * sn;
    x[2 * k + 1] = x0 * sn + x1 * cs;
  }
}
// RMSNorm over 64 values held by 8 consecutive lanes (8 each); every lane of the warp must call it
WDEV void rms8(float (&x)[8], float eps) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rs = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int i = 0; i < 8; i++) x[i] *= rs;
}
template <int N>
WDEV void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
template <int N>
WDEV void fence_pa(uint32_t (&a)[N][4]) {  // P fragments stay live (in their registers) until the PV wgmma completed
#pragma unroll
  for (int i = 0; i < N; i++)
#pragma unroll
    for (int e = 0; e < 4; e++) asm volatile("" : "+r"(a[i][e])::"memory");
}

#ifndef WV_EMU
WDEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
WDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
WDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
WDEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
#define W9R8(d, o) "+f"(d[o]), "+f"(d[o + 1]), "+f"(d[o + 2]), "+f"(d[o + 3]), "+f"(d[o + 4]), "+f"(d[o + 5]), "+f"(d[o + 6]), "+f"(d[o + 7])
// S[64 x 64] (+)= Q[64 x 32] K[64 x 32]^T, e4m3, SS
WDEV void wg_qk64(float (&d)[32], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24)
      : "l"(da), "l"(db), "r"(accum));
}
// S[64 x 128] (+)= Q[64 x 32] K[128 x 32]^T, e4m3, SS
WDEV void wg_qk128(float (&d)[64], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
      "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,"
      "%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,"
      "%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1;\n}\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24), W9R8(d, 32), W9R8(d, 40), W9R8(d, 48), W9R8(d, 56)
      : "l"(da), "l"(db), "r"(accum));
}
// O[64 x 64] += P[64 x 32 e4m3, registers] Vt[64 x 32]^T (B K-major in smem: V^T rows, keys permuted)
WDEV void wg_pv8(float (&d)[32], const uint32_t* a, uint64_t db) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
      : W9R8(d, 0), W9R8(d, 8), W9R8(d, 16), W9R8(d, 24)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
#else
WDEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
WDEV void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// S for 64 keys (rows of kb), this warp's 16 rows 16 w4.., k-step at byte column cb (32 B)
WDEV void emu_qk(float* d, uint32_t qb, uint32_t kb, int cb, int w4, int lane, bool accum) {
  if (!accum)
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] = 0.f;
  const int mi = lane >> 3, rr = lane & 7;
  uint32_t a0, a1, a2, a3;
  {
    const int r = 16 * w4 + rr + 8 * (mi & 1);
    ldsm_x4(qb + swz(r, (cb >> 4) + (mi >> 1)), a0, a1, a2, a3);
  }
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(kb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a0, a1, a2, a3, b0, b1);
    mma_e4m3(&d[4 * nt + 4], a0, a1, a2, a3, b2, b3);
  }
}
WDEV void emu_pv8(float (&d)[32], const uint32_t* a, uint32_t vtb, int cb, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, (cb >> 4) + (mi & 1)), b0, b1, b2, b3);
    mma_e4m3(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_e4m3(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
}
#endif

// TU (token-uniform split, B <= 32): the requests' BN-key tiles concatenated (T in total) are cut into G equal
// ranges, CTA c takes [c T / G, (c + 1) T / G) -- possibly parts of several requests (segments). Computed from the
// fresh lengths by one warp (lane = request): tile prefix, and the partial slots: request b's partials are the CTAs
// cof(first tile) .. cof(last tile), stored at off_b + (c - cof(first)) (off = prefix of the per-request counts).
struct TuLane {
  int T, excl, incl, cf, nb, off, seq;
};
WDEV int tu_cof(int x, int G, int T) { return (int)(((long long)(x + 1) * G + T - 1) / T) - 1; }  // CTA of tile x
WDEV TuLane tu_scan(const Params& p, int G, int bn, int lane) {
  TuLane r;
  const bool ok = lane < p.B;
  r.seq = ok ? __ldg(p.seq + lane) : 0;
  const int lo = p.window ? max(r.seq - (p.window - 1), 0) : 0;
  const int nt = ok ? (r.seq + p.L - lo + bn - 1) / bn : 0;
  int x = nt;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  r.incl = x;
  r.excl = x - nt;
  r.T = __shfl_sync(0xffffffffu, x, 31);
  r.cf = ok ? tu_cof(r.excl, G, r.T) : 0;
  r.nb = ok ? tu_cof(r.incl - 1, G, r.T) - r.cf + 1 : 0;
  x = r.nb;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, d);
    if (lane >= d) x += y;
  }
  r.off = x - r.nb;
  return r;
}
constexpr int TU_MAXSEG = 32;

constexpr int NVT = 3;  // VTR: V^T slots (PV of k-1 in flight, k ready, k+1 being transposed)
template <int BN, int ST, bool TU, bool VTR = false>
struct Lay {
  static constexpr int TB = BN * 128;                    // one [BN][128 B] tile
  static constexpr int SB = (VTR ? 2 : 3) * TB;          // K, V raw (+ V^T unless VTR)
  static constexpr int VTOFF = ST * SB;                  // VTR: V^T ring [NVT][TB]
  static constexpr int QOFF = VTOFF + (VTR ? NVT * TB : 0);  // Q [64][128 B] (TU: 2 slots)
  // barriers: landed[ST], full[ST], empty[ST], qfull, qempty[2], vtfull[NVT], vtempty[NVT]
  static constexpr int BOFF = QOFF + (TU ? 16384 : 8192);
  static constexpr int SOFF = BOFF + 24 * ST + 24 + 16 * NVT;  // TU segment table: [TU_MAXSEG][5] ints + count
  static constexpr int BYTES = SOFF + (TU ? 4 * (5 * TU_MAXSEG + 4) : 0) + 1024;  // + alignment slack
};

// PROF slots (per CTA, 16 x int64): 0 cons wait-full, 1 cons QK (issue+wait), 2 cons softmax+pack, 3 cons PV
// (issue + wait), 4 loader wait-empty, 5 loader issue, 6 transposer wait-landed, 7 transposer work, 8 tiles,
// 9 cons total, 10 loader total, 11 transposer total, 12 CTA start (globaltimer ns), 13 cons end (globaltimer)
template <int BN, int ST, int NLD, int MODE, int VAR>
__global__ void __launch_bounds__(384, 1) wv9_kernel(const Params p) {
  constexpr bool D_LO = VAR & 1, D_LVT = VAR & 2, NOFC = VAR & 4, PROF = VAR & 8, FUSE = VAR & 16, TU = VAR & 32;
  // VTR (64): V^T in its own ring of NVT slots: a K/V-raw stage is released once its QK completed and the transposer
  // read it (the consumers hold only the stage of the tile in QK); V^T slots are released after their PV
  constexpr bool VTR = VAR & 64;
  // PEXP (128): exp2 of 25% of the scores (n-tiles 0 .. BN/32 - 1) on the FMA pipe (ex2_poly) instead of MUFU
  // PP (256): FA3-style inter-warpgroup ping-pong: a consumer WG issues its QK (and PV) wgmma only after the other WG
  // issued its own (named barriers 3/4), which staggers the two WGs' MUFU-bound softmax phases
  constexpr bool PEXP = VAR & 128, PP = VAR & 256;
  // CLM (512): the splits of a request form a thread-block cluster (grid (nsplit, B), cluster (nsplit, 1, 1)); the
  // partials stay in shared memory and are merged over DSMEM in the kernel (RMSNorm(o v_scale) x sigmoid(gate) ->
  // bf16 out): one node with FUSE, no workspace, no merge kernel
  constexpr bool CLM = VAR & 512;
  // FMASK (1024): two softmax code paths, mask-free for interior tiles (without it the compiler if-converts the
  // per-element causal/window mask: ~230 of the ~650 SASS per warp-tile run on every tile)
  constexpr bool FMASK = VAR & 1024;
  constexpr int NTR = NLD == 4 ? 0 : 2;  // transposer warps
  static_assert(NTR > 0 || D_LO, "NLD=4 is a LOADONLY diagnostic");
  static_assert(BN == 64 || BN == 128, "BN");
  static_assert(MODE == 0 || ST >= 2, "OVL holds two stages (PV of k-1 and QK of k): needs ST >= 2");
  static_assert(!(FUSE && TU), "TU segments need per-segment q tiles: pre-kernel q only");
  static_assert(!VTR || (!FUSE && NTR > 0), "VTR: consumers read K right after landed (FUSE patches K later)");
  static_assert(!(CLM && TU), "CLM: one request per cluster (static split)");
  static_assert(!CLM || ST * (VTR ? 2 : 3) * BN * 128 >= 128 * 65 * 4, "CLM: the partial must fit in the ring");
  using LY = Lay<BN, ST, TU, VTR>;
  constexpr int TB = LY::TB, SB = LY::SB;
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const uint32_t sb = smem_u32(sm);
  const uint32_t qb = sb + LY::QOFF, bar = sb + LY::BOFF;
  auto landed = [&](int s) { return bar + 8 * s; };
  auto fullb = [&](int s) { return bar + 8 * (ST + s); };
  auto emptyb = [&](int s) { return bar + 8 * (2 * ST + s); };
  const uint32_t qfull = bar + 24 * ST;
  auto qemptyb = [&](int i) { return bar + 24 * ST + 8 + 8 * i; };
  auto vtfullb = [&](int v) { return bar + 24 * ST + 24 + 8 * v; };
  auto vtemptyb = [&](int v) { return bar + 24 * ST + 24 + 8 * NVT + 8 * v; };
  int* segt = reinterpret_cast<int*>(sm + LY::SOFF);  // TU: [TU_MAXSEG][5] = b, t_lo, nt, seq, slot; [5 TU_MAXSEG] = count
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  if (tid == 0) {
    for (int s = 0; s < ST; s++) {
      mb_init(landed(s), 32 * NLD);
      mb_init(fullb(s), NTR > 0 ? 32 * NTR : 1);
      mb_init(emptyb(s), 256 + 32 * NTR);  // per-thread arrivals (as CUTLASS PipelineAsync): consumers + transposers
    }
    mb_init(qfull, 96);
    mb_init(qemptyb(0), 256);
    mb_init(qemptyb(1), 256);
    for (int v = 0; v < NVT; v++) {
      mb_init(vtfullb(v), 32 * NTR > 0 ? 32 * NTR : 1);
      mb_init(vtemptyb(v), 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (TU && warp == 0) {  // segment table of this CTA
    const int G = p.nsplit, c = blockIdx.x;
    const TuLane r = tu_scan(p, G, BN, lane);
    const int start = (int)(((long long)c * r.T) / G), end = (int)(((long long)(c + 1) * r.T) / G);
    // an empty CTA (T < G) strictly inside a request's CTA range still owns a partial slot: it writes an empty one
    // (a segment with nt = 0 -> l = 0, lse = -inf)
    const bool has = lane < p.B && ((start < end && r.excl < end && r.incl > start) ||
                                    (start == end && r.excl < start && start < r.incl));
    const unsigned msk = __ballot_sync(0xffffffffu, has);
    if (has) {
      const int i = __popc(msk & ((1u << lane) - 1u)), a = max(start, r.excl);
      int* e = segt + 5 * i;
      e[0] = lane;
      e[1] = a - r.excl;
      e[2] = max(min(end, r.incl) - a, 0);
      e[3] = r.seq;
      e[4] = r.off + (c - r.cf);
    }
    if (lane == 0) segt[5 * TU_MAXSEG] = __popc(msk);
  }
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wv_merge may launch (it waits for us)
  long long* pr = PROF ? p.prof + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 16 : nullptr;
  // segments (b, t_lo, nt, seq, slot): static split = one segment (request blockIdx.y, split blockIdx.x); TU = the
  // table above. Computed after setmaxnreg in each role (values live across it get spilled).
  struct Seg {
    int b, t_lo, nt, seq, slot;
  };
  auto seg_of = [&](int i) -> Seg {
    Seg g;
    if constexpr (TU) {
      const int* e = segt + 5 * i;
      g.b = e[0];
      g.t_lo = e[1];
      g.nt = e[2];
      g.seq = e[3];
      g.slot = e[4];
    } else {
      g.b = b;
      g.seq = __ldg(p.seq + b);
      const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
      const int ntile = (g.seq + L - lo_ + BN - 1) / BN;
      g.t_lo = (sp * ntile) / p.nsplit;
      g.nt = ((sp + 1) * ntile) / p.nsplit - g.t_lo;
      g.slot = b * p.nsplit + sp;
    }
    return g;
  };
#define WV9_GEOM                                                              \
  const int nseg = TU ? segt[5 * TU_MAXSEG] : 1;                              \
  const Seg sg0 = seg_of(0);                                                  \
  int ntall = nseg > 0 ? sg0.nt : 0;                                          \
  for (int i = 1; i < nseg; i++) ntall += seg_of(i).nt;

  if (wg == 0) {
#ifndef WV_EMU
    // producer / consumer register split from the 168 at launch: 128 (168 - P) >= 256 (C - 168)
    if constexpr (TU)
      asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    else
      asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
#endif
    WV9_GEOM
    const int lw = NLD == 1 ? (warp == 0 ? 0 : -1) : (NLD == 2 ? (warp == 0 ? 0 : (warp == 3 ? 1 : -1)) : warp);
    if (lw >= 0) {
      // ------------------------------------------------------------------------------------------ loader
      constexpr int RPW = BN / NLD;           // rows of a tile this warp issues
      constexpr int NE = (RPW + 31) / 32;     // page-table entries per lane
      constexpr int NR = RPW / 4;             // issue steps (4 whole rows per warp-instruction)
      const int lg = p.page_lg, pmask = (1 << lg) - 1;
      // warp-local key e -> tile row
      auto erow = [&](int e) { return 4 * ((e >> 2) * NLD + lw) + (e & 3); };
      // cursors (segment, local tile): ci/ct the tile being issued, ai/at the page-table lookahead (2 tiles on)
      auto advance = [&](int& si, int& tl) {
        if (++tl >= (TU ? (si < nseg ? seg_of(si).nt : 1) : sg0.nt)) {
          if (TU) {
            si++;
            tl = 0;
          }
        }
      };
      auto ptload = [&](int si, int tl, int (&v)[NE]) {
        const Seg g = TU ? seg_of(max(0, min(si, nseg - 1))) : sg0;
        const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
        const int* ptr = p.pt + (size_t)g.b * p.stride_pt;
        const bool tv = TU ? si < nseg : tl < g.nt;
#pragma unroll
        for (int j = 0; j < NE; j++) {
          const int e = 32 * j + lane;
          const int idx = lo_ + (g.t_lo + tl) * BN + erow(e);
          v[j] = (tv && e < RPW && idx < (FUSE ? g.seq : g.seq + L)) ? __ldg(ptr + (idx >> lg)) : -1;
        }
      };
      // q tile of request qbq into slot qs (tracked by the next landed arrive): 512 chunks (row r = j*8 + gh,
      // chunk c: kv head c >> 2, dims 16 (c & 3) ..)
      auto issue_q = [&](int qbq, int qs) {
#pragma unroll 1
        for (int u = 0; u < 16 / NLD; u++) {  // not unrolled: hoisted addresses would be spilled (TU issues in the loop)
          const int q = (u * NLD + lw) * 32 + lane, r = q >> 3, c = q & 7, j = r >> 3, gh = r & 7;
          const bool ok = j < L;
          cp16(qb + 8192 * qs + swz(r, c), p.q8 + (ok ? ((size_t)(qbq * L + j) * 16 + (c >> 2) * 8 + gh) * 64 + 16 * (c & 3) : 0), ok);
        }
      };
      if (!FUSE && !TU) issue_q(b, 0);
      int va[NE], vb[NE], vc[NE];
      int ci = 0, ct = 0, ai = 0, at = 0;
      ptload(ai, at, va);
      advance(ai, at);
      ptload(ai, at, vb);
      advance(ai, at);
      long long t0 = PROF ? clock64() : 0, tw = 0, ti = 0;
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        ptload(ai, at, vc);
        advance(ai, at);
        const int s = k % ST;
        long long ta = PROF ? clock64() : 0;
        if (k >= ST) mb_wait(emptyb(s), ((k / ST) - 1) & 1);
        long long tb = PROF ? clock64() : 0;
        const int sgi = ci, tl = ct;
        advance(ci, ct);
        const Seg g = TU ? seg_of(sgi) : sg0;
        if (TU && tl == 0) {  // a new segment: its q tile into slot sgi & 1 (free once segment sgi - 2 finished)
          if (sgi >= 2) mb_wait(qemptyb(sgi & 1), ((sgi >> 1) - 1) & 1);
          issue_q(g.b, sgi & 1);
        }
        const uint32_t kt = sb + s * SB;
        const int lo_ = p.window ? max(g.seq - (p.window - 1), 0) : 0;
        const int base = lo_ + (g.t_lo + tl) * BN;
        const int q4 = lane >> 3, c = lane & 7;
        // row r = 4 g4 + q4 with g4 = i NLD + lw: smem kt + 128 r + ((c ^ (r & 7)) << 4), r & 7 = 4 (g4 & 1) + q4
        const uint32_t d0 = kt + 512 * lw + 128 * q4;
        const uint32_t x0 = (uint32_t)((c ^ q4) << 4), x1 = (uint32_t)((c ^ (4 + q4)) << 4);
        const uint32_t xl = (lw & 1) ? x1 : x0;
        const int rb = base + 4 * lw + q4;
#pragma unroll
        for (int jj = 0; jj < NE; jj++) {
#pragma unroll
          for (int u = 0; u < 8; u++) {
            const int i = 8 * jj + u;  // rows e = 4 i + q4: page entry in lane (4 u + q4) of register jj
            if (i < NR) {
              const int pv = __shfl_sync(0xffffffffu, va[jj], 4 * u + q4);
              const bool ok = pv >= 0;
              const size_t row = ok ? ((size_t)(unsigned)pv << lg) + ((rb + 4 * NLD * i) & pmask) : 0;
              const uint32_t dst = d0 + 512 * NLD * i + (NLD == 1 ? ((i & 1) ? x1 : x0) : xl);
              cp16(dst, p.kc + row * 128 + 16 * c, ok);
              cp16(dst + TB, p.vc + row * 128 + 16 * c, ok);
            }
          }
        }
        cp_arrive_noinc(landed(s));
#pragma unroll
        for (int j = 0; j < NE; j++) {
          va[j] = vb[j];
          vb[j] = vc[j];
        }
        if (PROF) {
          const long long tc = clock64();
          tw += tb - ta;
          ti += tc - tb;
        }
      }
      cp_wait_all();
      if (PROF && lw == 0 && lane == 0) {
        pr[4] = tw;
        pr[5] = ti;
        pr[10] = clock64() - t0;
      }
    } else if (NTR > 0 && (warp == 1 || warp == 2)) {
      // ------------------------------------------------------------------------------------------ transposer
      const int tw_ = warp - 1;  // 0 .. NTR-1 (warps 1, 2)
      const int tq = lane >> 3, dq = lane & 7, dh = dq >> 2, dl = dq & 3;
      uint32_t ld0[8], st0[8];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = 8 * (i >> 1) + 2 * tq + (i & 1);
#pragma unroll
        for (int w = 0; w < 2; w++) ld0[2 * i + w] = key * 128 + ((((dq >> 1)) ^ (key & 7)) << 4) + 8 * (dq & 1) + 4 * (w ^ dh);
      }
#pragma unroll
      for (int r = 0; r < 8; r++) {
        const int n = 8 * dq + (r ^ dq);
        st0[r] = n * 128 + ((n & 7) << 4) + 4 * tq;
      }
      const int x0 = dl, x1 = 1 ^ dl, x2 = 2 ^ dl, x3 = 3 ^ dl;
      const uint32_t f8_sa = (uint32_t)(x0 | ((4 + x0) << 4) | (x1 << 8) | ((4 + x1) << 12));
      const uint32_t f8_sb = (uint32_t)(x2 | ((4 + x2) << 4) | (x3 << 8) | ((4 + x3) << 12));
      constexpr int NU = BN / 8;   // units: 2 heads x BN/32 k-steps x 2 halves (16 keys x 64 dims each)
      long long t0 = PROF ? clock64() : 0, tw = 0, tx = 0;
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        const int s = k % ST;
        long long ta = PROF ? clock64() : 0;
        mb_wait(landed(s), (k / ST) & 1);
        long long tb = PROF ? clock64() : 0;
        if constexpr (FUSE) {
          const int seq = sg0.seq, b_ = sg0.b;
          const int base = (p.window ? max(seq - (p.window - 1), 0) : 0) + (sg0.t_lo + k) * BN;
          if (base + BN > seq) {  // uniform: this tile holds new tokens (zero-filled by the loader)
            // item (token j, which: k head 0, k head 1, v head 0, v head 1, 8 dims 8 c8); 256 items on 64 threads
            const int t64 = tid - 32;
#pragma unroll 1
            for (int u = 0; u < 4; u++) {
              const int it = t64 + 64 * u, c8 = it & 7, which = (it >> 3) & 3, j = it >> 5, i = seq + j;
              const bool ok = j < L && i >= base && i < base + BN;  // uniform over the 8 lanes of a row
              float x[8];
              bf16x8(j < L ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b_ * L + j) * p.stride_tok + (16 + which) * 64 + 8 * c8)
                           : make_uint4(0u, 0u, 0u, 0u), x);
              float xn[8];
#pragma unroll
              for (int e = 0; e < 8; e++) xn[e] = x[e];
              rms8(xn, p.eps);  // every lane (converged shuffles); the k items keep the normalized values
              if (p.invf != nullptr) rope8(xn, p.invf, c8, (float)i);
              const bool is_k = which < 2;
              const float scl = is_k ? __ldg(p.ksc) : __ldg(p.vsc);
              float y[8];
#pragma unroll
              for (int e = 0; e < 8; e++) y[e] = __fdiv_rn(is_k ? xn[e] : x[e], scl);
              if (ok) {
                const uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
                const int col = (which & 1) * 64 + 8 * c8, rr = i - base;
                *reinterpret_cast<uint2*>((is_k ? p.kc : p.vc) + p.loc[b_ * L + j] * 128 + col) = w;
                *reinterpret_cast<uint2*>(sm + s * SB + (is_k ? 0 : TB) + rr * 128 + (((col >> 4) ^ (rr & 7)) << 4) + (col & 15)) = w;
              }
            }
            asm volatile("bar.sync 1, 64;\n" ::: "memory");  // both transposer warps: the new V rows are in V raw
          }
        }
        if (VTR && k >= NVT) mb_wait(vtemptyb(k % NVT), ((k / NVT) - 1) & 1);  // PV of tile k - NVT completed
        if constexpr (!D_LO) {
          const uint32_t vr = sb + s * SB + TB, vtt = VTR ? sb + LY::VTOFF + (k % NVT) * TB : vr + TB;
#pragma unroll 1
          for (int uu = 0; uu < NU / NTR; uu++) {  // not unrolled: the per-unit XOR offsets would be hoisted and spilled
            const int u = uu * NTR + tw_;
            const int kh = u / (BN / 16), rem = u % (BN / 16), ks = rem >> 1, hh = rem & 1;
            const int kb0 = 32 * ks + 16 * hh;
            const uint32_t lb = vr + kb0 * 128;
            const uint32_t khx = (uint32_t)kh << 6;
            uint32_t sw[4][2];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
              for (int w = 0; w < 2; w++) sw[i][w] = lds32(lb + (ld0[2 * i + w] ^ khx));
            const int cu = BN == 128 ? 2 * ks + hh : 4 * kh + 2 * ks + hh;
            const uint32_t vth = vtt + (BN == 128 ? kh * 8192 : 0);
            const uint32_t cux = (uint32_t)cu << 4;
#pragma unroll
            for (int rh = 0; rh < 2; rh++) {
              const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
              const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
              sts32(vth + (st0[4 * rh + 0] ^ cux), prmt(a01, a23, 0x5410));
              sts32(vth + (st0[4 * rh + 1] ^ cux), prmt(a01, a23, 0x7632));
              sts32(vth + (st0[4 * rh + 2] ^ cux), prmt(b01, b23, 0x5410));
              sts32(vth + (st0[4 * rh + 3] ^ cux), prmt(b01, b23, 0x7632));
            }
          }
          fence_async_smem();  // V^T writes -> async proxy (wgmma)
        }
        mb_arrive(VTR ? vtfullb(k % NVT) : fullb(s));
        mb_arrive(emptyb(s));  // this thread's reads of V raw [s] are done
        if (PROF) {
          const long long tc = clock64();
          tw += tb - ta;
          tx += tc - tb;
        }
      }
      if (PROF && tw_ == 0 && lane == 0) {
        pr[6] = tw;
        pr[7] = tx;
        pr[11] = clock64() - t0;
      }
    }
    if constexpr (CLM) {  // the producers take part in the consumers' two cluster barriers
      cluster_sync();
      cluster_sync();
    }
    return;
  }
  // -------------------------------------------------------------------------------------------- consumers
#ifndef WV_EMU
  if constexpr (TU)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 216;\n" ::: "memory");
  else
    asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
#endif
  WV9_GEOM
#undef WV9_GEOM
  const int kh = wg - 1, w4 = warp & 3, g = lane >> 2, t = lane & 3;
  long long pc0 = 0, pcs[4] = {0, 0, 0, 0}, pct = 0;
  unsigned long long gt0 = 0;
  if (PROF) {
    pct = clock64();
    pc0 = pct;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
  }
#define WV9_PT(i)                         \
  if constexpr (PROF) {                   \
    const long long _c = clock64();       \
    pcs[i] += _c - pct;                   \
    pct = _c;                             \
  }
  const float sc = p.sm_log2 * __ldg(p.ksc);
  const int j0 = 2 * w4, j1 = 2 * w4 + 1;
  // per-segment geometry (set at each segment start)
  int seq = 0, lo = 0, t_lo = 0, hi0 = 0, hi1 = 0, lo0 = 0, lo1 = 0, lomax = 0, kf0 = 0;
  uint32_t qbs = qb;
  constexpr int NS = BN / 2;   // S floats per thread
  constexpr int NKS = BN / 32; // PV k-steps
  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  uint32_t pa[NKS][4];
#pragma unroll
  for (int i = 0; i < NKS; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;
  float s[NS];

  if constexpr (FUSE) {
    // q prologue on the 256 consumer threads (hidden behind the first tile's page-table + K/V trips): item = (q row
    // qr = j*16 + h, 8 dims 8 c8): bf16 -> RMSNorm (-> RoPE) -> E4M3 into the swizzled Q tile (row r = j*8 + (h & 7),
    // kv head h >> 3); zero rows for j >= L
    const int t256 = tid - 128;
#pragma unroll 1
    for (int u = 0; u < 4; u++) {
      const int it = t256 + 256 * u, qr = it >> 3, c8 = it & 7, j = qr >> 4, h = qr & 15;
      const bool ok = j < L;
      float x[8];
      bf16x8(ok ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(sg0.b * L + j) * p.stride_tok + h * 64 + 8 * c8)
                : make_uint4(0u, 0u, 0u, 0u), x);
      rms8(x, p.eps);
      if (p.invf != nullptr) rope8(x, p.invf, c8, (float)(sg0.seq + j));
      const uint2 w = ok ? make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]))
                         : make_uint2(0u, 0u);
      const int r = j * 8 + (h & 7), ch = 4 * (h >> 3) + (c8 >> 1);
      *reinterpret_cast<uint2*>(sm + LY::QOFF + r * 128 + ((ch ^ (r & 7)) << 4) + 8 * (c8 & 1)) = w;
    }
    fence_async_smem();                                   // Q writes -> async proxy (wgmma)
    asm volatile("bar.sync 2, 256;\n" ::: "memory");      // both consumer warpgroups wrote their Q rows
  }
  // k: the segment's local tile; kf0 + k: the flat tile (ring stage / phase)
  // QK needs K (VTR: straight after landed; else after the transposer's full); PV needs V^T (VTR: vtfull)
  auto wait_full = [&](int k) {
    k += kf0;
    const int st_ = k % ST;
    if (NTR > 0 && !VTR)
      mb_wait(fullb(st_), (k / ST) & 1);
    else
      mb_wait(landed(st_), (k / ST) & 1);
    if (!NOFC) fence_async_smem();
  };
  auto wait_vt = [&](int k) {
    if constexpr (VTR) {
      k += kf0;
      mb_wait(vtfullb(k % NVT), (k / NVT) & 1);
      if (!NOFC) fence_async_smem();
    }
  };
  // release: non-VTR: the whole stage after PV(k); VTR: release_k after QK(k), release_vt after PV(k)
  auto release = [&](int k) {
    if constexpr (VTR)
      mb_arrive(vtemptyb((kf0 + k) % NVT));
    else
      mb_arrive(emptyb((kf0 + k) % ST));
  };
  auto release_k = [&](int k) {
    if constexpr (VTR) mb_arrive(emptyb((kf0 + k) % ST));
  };
  // ping-pong: WG kh waits on barrier 3 + kh (its 128 threads + 128 arrivals of the other WG), then lets the other go
  auto pp_sync = [&]() {
    if constexpr (PP) asm volatile("bar.sync %0, 256;\n" ::"r"(3 + kh) : "memory");
  };
  auto pp_arrive = [&]() {
    if constexpr (PP) asm volatile("bar.arrive %0, 256;\n" ::"r"(4 - kh) : "memory");
  };
  if (PP && kh == 1) pp_arrive();  // WG1 (kv head 0) goes first
  auto qk_issue = [&](int k) {
    const uint32_t kb = sb + ((kf0 + k) % ST) * SB;
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < NS; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    if constexpr (BN == 128) {
      wg_qk128(s, desc_sw128(qbs + 64 * kh), desc_sw128(kb + 64 * kh), 0);
      wg_qk128(s, desc_sw128(qbs + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    } else {
      wg_qk64(s, desc_sw128(qbs + 64 * kh), desc_sw128(kb + 64 * kh), 0);
      wg_qk64(s, desc_sw128(qbs + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    }
    wg_commit();
#else
#pragma unroll
    for (int h = 0; h < BN / 64; h++) {
      emu_qk(s + 32 * h, qbs, kb + h * 8192, 64 * kh, w4, lane, false);
      emu_qk(s + 32 * h, qbs, kb + h * 8192, 64 * kh + 32, w4, lane, true);
    }
#endif
  };
  auto pv_issue = [&](int k) {
    const uint32_t vth = (VTR ? sb + LY::VTOFF + ((kf0 + k) % NVT) * TB : sb + ((kf0 + k) % ST) * SB + 2 * TB) +
                         (BN == 128 ? kh * 8192 : 0);
    const int cb0 = BN == 128 ? 0 : 64 * kh;
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < NKS; ks++) wg_pv8(o, pa[ks], desc_sw128(vth + cb0 + 32 * ks));
    wg_commit();
#else
#pragma unroll
    for (int ks = 0; ks < NKS; ks++) emu_pv8(o, pa[ks], vth, cb0 + 32 * ks, lane);
#endif
  };
  // mask + online softmax of tile k (S in s), returns the row rescale factors; P (fp32) left in s
  auto softmax_t = [&](int k, float& al0, float& al1, auto mflag) {
    const int i0 = lo + (t_lo + k) * BN;
    if (decltype(mflag)::value && (i0 + BN - 1 > seq || i0 < lomax)) {
#pragma unroll
      for (int nt = 0; nt < BN / 8; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int i = i0 + 8 * nt + 2 * t + e;
          if (i > hi0 || i < lo0) s[4 * nt + e] = WNEG_INF;
          if (i > hi1 || i < lo1) s[4 * nt + 2 + e] = WNEG_INF;
        }
    }
    float mx0 = WNEG_INF, mx1 = WNEG_INF;
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
    const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
    al0 = ex2(m0 - mu0);
    al1 = ex2(m1 - mu1);
    m0 = mn0;
    m1 = mn1;
    const float nb0 = POFF - mu0, nb1 = POFF - mu1;
    float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      if (PEXP && nt < BN / 32) {
        s[4 * nt] = ex2_poly(fmaf(s[4 * nt], sc, nb0));
        s[4 * nt + 1] = ex2_poly(fmaf(s[4 * nt + 1], sc, nb0));
        s[4 * nt + 2] = ex2_poly(fmaf(s[4 * nt + 2], sc, nb1));
        s[4 * nt + 3] = ex2_poly(fmaf(s[4 * nt + 3], sc, nb1));
      } else {
        s[4 * nt] = ex2(fmaf(s[4 * nt], sc, nb0));
        s[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], sc, nb0));
        s[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], sc, nb1));
        s[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], sc, nb1));
      }
      ls0 += s[4 * nt] + s[4 * nt + 1];
      ls1 += s[4 * nt + 2] + s[4 * nt + 3];
    }
    l0 = l0 * al0 + ls0;
    l1 = l1 * al1 + ls1;
  };
  auto softmax = [&](int k, float& al0, float& al1) {
    if constexpr (FMASK) {
      const int i0 = lo + (t_lo + k) * BN;
      if (i0 + BN - 1 > seq || i0 < lomax)  // warp-uniform: boundary tile (causal end / window start)
        softmax_t(k, al0, al1, std::true_type{});
      else
        softmax_t(k, al0, al1, std::false_type{});
    } else {
      softmax_t(k, al0, al1, std::true_type{});
    }
  };
  auto pack = [&]() {  // P (fp32 in s) -> E4M3 A fragments: k-step nt >> 2, reg 2 ((nt >> 1) & 1) + row half
#pragma unroll
    for (int nt = 0; nt < BN / 8; nt++) {
      const uint32_t r0 = e4m3x2(s[4 * nt], s[4 * nt + 1]);
      const uint32_t r1 = e4m3x2(s[4 * nt + 2], s[4 * nt + 3]);
      uint32_t& x0 = pa[nt >> 2][2 * ((nt >> 1) & 1)];
      uint32_t& x1 = pa[nt >> 2][2 * ((nt >> 1) & 1) + 1];
      if (nt & 1) {
        x0 |= r0 << 16;
        x1 |= r1 << 16;
      } else {
        x0 = r0;
        x1 = r1;
      }
    }
  };
  auto rescale = [&](float al0, float al1) {
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      o[4 * nt] *= al0;
      o[4 * nt + 1] *= al0;
      o[4 * nt + 2] *= al1;
      o[4 * nt + 3] *= al1;
    }
  };

#pragma unroll 1
  for (int sgi = 0; sgi < nseg; sgi++) {
  const Seg gs = seg_of(sgi);
  const int nt_s = gs.nt;
  seq = gs.seq;
  lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  t_lo = gs.t_lo;
  hi0 = seq + j0;
  hi1 = seq + j1;
  lo0 = p.window ? max(seq + j0 - (p.window - 1), 0) : 0;
  lo1 = p.window ? max(seq + j1 - (p.window - 1), 0) : 0;
  lomax = p.window ? max(seq + L - 1 - (p.window - 1), 0) : 0;
  qbs = qb + (TU ? 8192 * (sgi & 1) : 0);
  m0 = WNEG_INF;
  m1 = WNEG_INF;
  l0 = 0.f;
  l1 = 0.f;
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  if constexpr (D_LO || D_LVT) {
#pragma unroll 1
    for (int k = 0; k < nt_s; k++) {
      wait_full(k);
      wait_vt(k);
      release_k(k);
      release(k);
    }
  } else if constexpr (MODE == 0) {
#pragma unroll 1
    for (int k = 0; k < nt_s; k++) {
      wait_full(k);
      WV9_PT(0)
      pp_sync();
      qk_issue(k);
      pp_arrive();
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(s);
#endif
      release_k(k);
      WV9_PT(1)
      float al0, al1;
      softmax(k, al0, al1);
      rescale(al0, al1);
      pack();
      WV9_PT(2)
      wait_vt(k);
      pv_issue(k);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(o);
      fence_pa(pa);
#endif
      release(k);
      WV9_PT(3)
    }
  } else {
    // OVL: FA3 IntraWGOverlap. prologue: tile 0's QK + softmax; loop: QK(k), PV(k-1) in flight, wait<1>,
    // softmax(k), wait<0>, release k-1, rescale O by k's factors, pack P(k); epilogue: PV(n-1)
    if (nt_s > 0) {
      wait_full(0);
      WV9_PT(0)
      pp_sync();
      qk_issue(0);
      pp_arrive();
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(s);
#endif
      release_k(0);
      WV9_PT(1)
      float al0, al1;
      softmax(0, al0, al1);
      pack();
      WV9_PT(2)
#pragma unroll 1
      for (int k = 1; k < nt_s; k++) {
        wait_full(k);
        WV9_PT(0)
        wait_vt(k - 1);
        pp_sync();
        qk_issue(k);
        pv_issue(k - 1);
        pp_arrive();
#ifndef WV_EMU
        wg_wait<1>();
        fence_regs(s);
#endif
        release_k(k);
        WV9_PT(1)
        softmax(k, al0, al1);
        WV9_PT(2)
#ifndef WV_EMU
        wg_wait<0>();
        fence_regs(o);
        fence_pa(pa);
#endif
        release(k - 1);
        WV9_PT(3)
        rescale(al0, al1);
        pack();
        WV9_PT(2)
      }
      wait_vt(nt_s - 1);
      pv_issue(nt_s - 1);
#ifndef WV_EMU
      wg_wait<0>();
      fence_regs(o);
      fence_pa(pa);
#endif
      release(nt_s - 1);
      WV9_PT(3)
    }
  }
  // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const size_t slot0 = (size_t)gs.slot * 128;
  const float i0v = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1v = l1 > 0.f ? __frcp_rn(l1) : 0.f;
  if constexpr (CLM) {
    // both consumer WGs are done with the ring (every tile consumed) -> the partial [128 rows][64] + lse [128] goes
    // to the start of the ring
    asm volatile("bar.sync 5, 256;\n" ::: "memory");
    float* po = reinterpret_cast<float*>(sm);
    float* pl = po + 128 * 64;
    const int r0 = j0 * 16 + kh * 8 + g, r1 = j1 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      *reinterpret_cast<float2*>(po + r0 * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt] * i0v, o[4 * nt + 1] * i0v);
      *reinterpret_cast<float2*>(po + r1 * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    }
    if (t == 0) {
      pl[r0] = l0 > 0.f ? m0 + __log2f(l0) - POFF : WNEG_INF;
      pl[r1] = l1 > 0.f ? m1 + __log2f(l1) - POFF : WNEG_INF;
    }
  } else {
  if (j0 < L) {
    const size_t r = slot0 + j0 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt] * i0v, o[4 * nt + 1] * i0v);
    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POFF : WNEG_INF;
  }
  if (j1 < L) {
    const size_t r = slot0 + j1 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF : WNEG_INF;
  }
  }  // !CLM
  if (TU) mb_arrive(qemptyb(sgi & 1));  // the q slot of this segment is free (its last QK completed)
  kf0 += nt_s;
  }  // segments
  if constexpr (CLM) {
    cluster_sync();  // every CTA's partial is in its shared memory
    // rows of this CTA: q = rank + ns i (q = j*16 + h); 8 threads per row, 8 dims each
    const int ns = p.nsplit, rank = blockIdx.x, t256 = tid - 128, grp = t256 >> 3, c8 = t256 & 7;
    const unsigned gmask = 0xffu << (lane & 24);
    const uint32_t po_l = sb, pl_l = sb + 128 * 64 * 4;
    const int nr = (128 - rank + ns - 1) / ns;
    const float vsc = __ldg(p.vsc);
#pragma unroll 1
    for (int i0 = 0; i0 < nr; i0 += 32) {
      const int i = i0 + grp, q = rank + ns * i, j = q >> 4, h = q & 15;
      if (i < nr && j < L) {  // uniform over the 8 lanes of the row
        float mx = WNEG_INF;
        for (int c = 0; c < ns; c++) mx = fmaxf(mx, ld_dsm(mapa(pl_l + 4 * q, c)));
        const float mu = mx == WNEG_INF ? 0.f : mx;
        float den = 0.f, oo[8];
#pragma unroll
        for (int e = 0; e < 8; e++) oo[e] = 0.f;
        for (int c = 0; c < ns; c++) {
          const float w = ex2(ld_dsm(mapa(pl_l + 4 * q, c)) - mu);
          const uint32_t a = mapa(po_l + 4 * (q * 64 + 8 * c8), c);
          const float4 xa = ld_dsm4(a), xb = ld_dsm4(a + 16);
          den += w;
          oo[0] += w * xa.x; oo[1] += w * xa.y; oo[2] += w * xa.z; oo[3] += w * xa.w;
          oo[4] += w * xb.x; oo[5] += w * xb.y; oo[6] += w * xb.z; oo[7] += w * xb.w;
        }
        const float inv = den > 0.f ? vsc * __frcp_rn(den) : 0.f;
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          oo[e] *= inv;
          ss += oo[e] * oo[e];
        }
        ss += __shfl_xor_sync(gmask, ss, 1);
        ss += __shfl_xor_sync(gmask, ss, 2);
        ss += __shfl_xor_sync(gmask, ss, 4);
        const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
        float gt[8];
        bf16x8(*reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 8 * c8), gt);
        uint4 w;
        __nv_bfloat162* wh = reinterpret_cast<__nv_bfloat162*>(&w);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float y0 = __fdividef(oo[2 * k] * rs, 1.f + __expf(-gt[2 * k]));
          const float y1 = __fdividef(oo[2 * k + 1] * rs, 1.f + __expf(-gt[2 * k + 1]));
          wh[k] = __floats2bfloat162_rn(y0, y1);
        }
        *reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * 1024 + h * 64 + 8 * c8) = w;
      }
    }
    cluster_sync();  // no CTA exits while the others read its shared memory
  }
  if (PROF && kh == 0 && w4 == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 4; i++) pr[i] = pcs[i];
    pr[8] = ntall;
    pr[9] = clock64() - pc0;
    unsigned long long gt1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
    pr[12] = (long long)gt0;
    pr[13] = (long long)gt1;
  }
#undef WV9_PT
}

WDEV float4 ld_cg4(const float* a) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(a) : "memory");
  return v;
}
WDEV float ld_cg(const float* a) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(a) : "memory");
  return v;
}

// split merge + RMSNorm(o * v_scale) x sigmoid(gate) -> bf16; grid B * L * 16 (one CTA per row), 256 threads
// (identical to wv8's wv_merge, judge-proven: ws/wsl loads only after griddepcontrol.wait, ld.global.cg asm volatile)
constexpr int MG_MAXP = 6;
__global__ void __launch_bounds__(256) wv_merge(const Params p) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h;
  int ncl = p.nsplit;
  size_t base = (size_t)b * ncl * 128 + row;
  if (p.tu_bn) {  // TU: request b's partials are slots off_b .. off_b + n_b - 1 (inputs only: before the wait)
    const TuLane r = tu_scan(p, p.nsplit, p.tu_bn, tid & 31);
    ncl = __shfl_sync(0xffffffffu, r.nb, b);
    base = (size_t)__shfl_sync(0xffffffffu, r.off, b) * 128 + row;
  }
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float lk[MG_MAXP];
  float4 xa[MG_MAXP], xb[MG_MAXP];
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    const int c = pg + 32 * u;
    lk[u] = WNEG_INF;
    if (c < ncl) {
      const size_t slot = base + (size_t)c * 128;
      lk[u] = ld_cg(p.wsl + slot);
      xa[u] = ld_cg4(p.ws + slot * 64 + 4 * c8);
      xb[u] = ld_cg4(p.ws + slot * 64 + 32 + 4 * c8);
    }
  }
  float m = WNEG_INF;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) m = fmaxf(m, lk[u]);
  const float mu = m == WNEG_INF ? 0.f : m;
  float ov[8], den = 0.f;
#pragma unroll
  for (int e = 0; e < 8; e++) ov[e] = 0.f;
#pragma unroll
  for (int u = 0; u < MG_MAXP; u++) {
    if (pg + 32 * u < ncl) {
      const float w = ex2(lk[u] - mu);
      den += w;
      ov[0] += w * xa[u].x;
      ov[1] += w * xa[u].y;
      ov[2] += w * xa[u].z;
      ov[3] += w * xa[u].w;
      ov[4] += w * xb[u].x;
      ov[5] += w * xb[u].y;
      ov[6] += w * xb[u].z;
      ov[7] += w * xb[u].w;
    }
  }
  float* my = red[pg][c8];
  my[0] = m;
  my[1] = den;
#pragma unroll
  for (int e = 0; e < 8; e++) my[2 + e] = ov[e];
  __syncthreads();
  if (tid < 8) {
    float M = WNEG_INF;
#pragma unroll 8
    for (int q = 0; q < 32; q++) M = fmaxf(M, red[q][c8][0]);
    const float mv = M == WNEG_INF ? 0.f : M;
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
    const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&g0);
    const __nv_bfloat162* gh2 = reinterpret_cast<const __nv_bfloat162*>(&g1);
    float gt[8];
    {
      float2 f;
      f = __bfloat1622float2(gh[0]); gt[0] = f.x; gt[1] = f.y;
      f = __bfloat1622float2(gh[1]); gt[2] = f.x; gt[3] = f.y;
      f = __bfloat1622float2(gh2[0]); gt[4] = f.x; gt[5] = f.y;
      f = __bfloat1622float2(gh2[1]); gt[6] = f.x; gt[7] = f.y;
    }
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

// ---------------------------------------------------------------------------------------------- XU microbench
// OP 0: ex2.approx.ftz.f32; 1: cvt.rn.satfinite.e4m3x2.f32 (P pack); 2: cvt.rn.f16x2.f32; 3: 2 ex2 + 1 e4m3x2 (the
// softmax mix); 4: FFMA (reference). 8 independent chains per thread; per CTA clock64 cycles -> cyc[blockIdx]
template <int OP>
__global__ void xu_bench(float* out, int iters, long long* cyc) {
  float a[8];
  uint32_t u[8];
#pragma unroll
  for (int i = 0; i < 8; i++) {
    a[i] = 0.001f * (threadIdx.x + i);
    u[i] = threadIdx.x * 7 + i;
  }
  __syncthreads();
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
      if constexpr (OP == 0) {
        asm volatile("ex2.approx.ftz.f32 %0, %0;\n" : "+f"(a[i]));
      } else if constexpr (OP == 1) {
        uint16_t r;
        asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(a[i]), "f"(__uint_as_float(u[i])));
        u[i] = (u[i] & 0xffff0000u) | r;
      } else if constexpr (OP == 2) {
        uint32_t r;
        asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(a[i]), "f"(__uint_as_float(u[i])));
        u[i] = r;
      } else if constexpr (OP == 3) {
        asm volatile("ex2.approx.ftz.f32 %0, %0;\n" : "+f"(a[i]));
        if (i & 1) {
          uint16_t r;
          asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(a[i]), "f"(a[i - 1]));
          u[i] ^= r;
        }
      } else {
        asm volatile("fma.rn.f32 %0, %0, %0, %0;\n" : "+f"(a[i]));
      }
    }
  }
  __syncthreads();
  const long long t1 = clock64();
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) acc += a[i] + __uint_as_float(u[i] & 0x007fffffu);
  if (acc == 1.2345f) out[threadIdx.x] = acc;
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

}  // namespace wv9

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

template <int BN, int ST, int NLD, int MODE, int VAR>
static void wv9_go(const wv9::Params& p, dim3 grid, cudaStream_t stream) {
  constexpr int SM = wv9::Lay<BN, ST, ((VAR & 32) != 0), ((VAR & 64) != 0)>::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(wv9::wv9_kernel<BN, ST, NLD, MODE, VAR>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  if constexpr ((VAR & 512) != 0) {  // CLM: one cluster per request, no merge kernel
    static bool cattr = false;
    if (!cattr) {
      if (grid.x > 8)
        C10_CUDA_CHECK(cudaFuncSetAttribute(wv9::wv9_kernel<BN, ST, NLD, MODE, VAR>,
                                            cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
      cattr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(384, 1, 1);
    cfg.dynamicSmemBytes = SM;
    cfg.stream = stream;
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeClusterDimension;
    at_[0].val.clusterDim.x = grid.x;
    at_[0].val.clusterDim.y = 1;
    at_[0].val.clusterDim.z = 1;
    cfg.attrs = at_;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9::wv9_kernel<BN, ST, NLD, MODE, VAR>, p));
  } else {
    wv9::wv9_kernel<BN, ST, NLD, MODE, VAR><<<grid, 384, SM, stream>>>(p);
  }
}

template <int BN, int ST, int NLD, int MODE, int VAR>
static int wv9_occ_t(int cluster) {
  constexpr int SM = wv9::Lay<BN, ST, ((VAR & 32) != 0), ((VAR & 64) != 0)>::BYTES;
  auto fn = wv9::wv9_kernel<BN, ST, NLD, MODE, VAR>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
  if (cluster <= 1) {
    int nb = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, 384, SM));
    return nb;
  }
  if (cluster > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(cluster * 16), 1, 1);
  cfg.blockDim = dim3(384, 1, 1);
  cfg.dynamicSmemBytes = SM;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeClusterDimension;
  at_[0].val.clusterDim.x = (unsigned)cluster;
  at_[0].val.clusterDim.y = 1;
  at_[0].val.clusterDim.z = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  int nc = 0;
  cudaError_t e = cudaOccupancyMaxActiveClusters(&nc, fn, &cfg);
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  return nc;
}

// config id = BN | ST << 8 | NLD << 12 | MODE << 16 | VAR << 20
#define WV9_CFGS(X)        \
  X(128, 4, 1, 0, 1)       \
  X(128, 4, 2, 0, 1)       \
  X(128, 4, 4, 0, 1)       \
  X(128, 3, 1, 0, 1)       \
  X(128, 4, 1, 0, 2)       \
  X(128, 4, 2, 0, 2)       \
  X(64, 6, 1, 0, 1)        \
  X(64, 6, 1, 0, 2)        \
  X(128, 4, 1, 0, 0)       \
  X(128, 4, 1, 1, 0)       \
  X(128, 4, 2, 1, 0)       \
  X(128, 4, 1, 1, 8)       \
  X(64, 6, 1, 1, 0)        \
  X(64, 6, 1, 0, 0)        \
  X(128, 4, 1, 1, 16)      \
  X(64, 6, 1, 1, 16)       \
  X(64, 6, 1, 0, 16)       \
  X(128, 4, 1, 1, 32)      \
  X(128, 4, 1, 0, 32)      \
  X(128, 4, 2, 1, 32)

#ifdef WV_EMU
#undef WV9_CFGS
#define WV9_CFGS(X)  \
  X(128, 1, 1, 0, 0) \
  X(128, 1, 2, 0, 0) \
  X(128, 1, 1, 0, 8) \
  X(64, 3, 1, 1, 8)  \
  X(64, 3, 1, 0, 0)  \
  X(64, 3, 1, 1, 0)  \
  X(64, 3, 2, 1, 0)  \
  X(64, 2, 1, 1, 4)  \
  X(64, 3, 1, 0, 1)  \
  X(64, 3, 4, 0, 1)  \
  X(64, 3, 1, 0, 2)  \
  X(128, 1, 1, 0, 16) \
  X(64, 3, 1, 1, 16) \
  X(64, 3, 1, 0, 16) \
  X(128, 1, 1, 0, 32) \
  X(64, 3, 1, 1, 32) \
  X(64, 3, 2, 1, 32) \
  X(64, 3, 2, 1, 64) \
  X(64, 3, 2, 0, 64) \
  X(64, 2, 2, 1, 96) \
  X(64, 2, 1, 1, 65) \
  X(64, 3, 2, 1, 16) \
  X(64, 3, 2, 1, 256) \
  X(64, 3, 2, 0, 256) \
  X(64, 3, 2, 1, 128) \
  X(64, 3, 2, 1, 320) \
  X(64, 2, 2, 1, 288) \
  X(64, 3, 2, 1, 528) \
  X(64, 3, 2, 0, 528) \
  X(128, 1, 2, 0, 528) \
  X(64, 3, 2, 1, 1024) \
  X(64, 3, 2, 0, 1280) \
  X(64, 3, 2, 1, 1552) \
  X(128, 1, 2, 0, 1024)
#endif

void wv9_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
                at::Tensor qkv, at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B,
                int64_t L, int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2,
                double eps, int64_t cfgid, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof,
                int64_t nomerge) {
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv9::MG_MAXP, "WV9: nsplit out of range");
  TORCH_CHECK(L >= 1 && L <= 8, "WV9: q_len 1..8");
  wv9::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
  p.invf = rope ? reinterpret_cast<const float*>(invf.data_ptr()) : nullptr;
  p.pt = reinterpret_cast<const int*>(pt.data_ptr());
  p.seq = reinterpret_cast<const int*>(seq.data_ptr());
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.ksc = reinterpret_cast<const float*>(ksc.data_ptr());
  p.vsc = reinterpret_cast<const float*>(vsc.data_ptr());
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws = reinterpret_cast<float*>(ws.data_ptr());
  p.wsl = reinterpret_cast<float*>(wsl.data_ptr());
  p.L = (int)L;
  p.stride_pt = (int)stride_pt;
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "WV9: page size must be a power of two");
  p.page_lg = lg;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.window = (int)window;
  p.B = (int)B;
  p.tu_bn = ((cfgid >> 20) & 32) ? (int)(cfgid & 255) : 0;
  if (p.tu_bn) TORCH_CHECK(B <= 32, "WV9 TU: batch <= 32");
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = ((cfgid >> 20) & 8) ? reinterpret_cast<long long*>(prof.data_ptr()) : nullptr;
  if ((cfgid >> 20) & 8) TORCH_CHECK(prof.numel() >= B * nsplit * 16, "WV9: prof too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)nsplit, (unsigned)(p.tu_bn ? 1 : B));  // TU: nsplit = CTAs in total
  switch ((int)cfgid) {
#define WV9_CASE(bn, st, nld, mode, var)                     \
  case (bn) | ((st) << 8) | ((nld) << 12) | ((mode) << 16) | ((var) << 20): \
    wv9_go<bn, st, nld, mode, var>(p, grid, stream);         \
    break;
    WV9_CFGS(WV9_CASE)
#undef WV9_CASE
    default:
      TORCH_CHECK(false, "WV9: config not compiled: ", cfgid);
  }
  C10_CUDA_CHECK(cudaGetLastError());
  if (nomerge || ((cfgid >> 20) & 512)) return;  // diagnostics: the main kernel alone; CLM: merged in the kernel
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(B * L * 16), 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv9::wv_merge, p));
}

std::vector<int64_t> wv9_cfgs() {
  std::vector<int64_t> v;
#define WV9_LIST(bn, st, nld, mode, var) v.push_back((bn) | ((st) << 8) | ((nld) << 12) | ((mode) << 16) | ((var) << 20));
  WV9_CFGS(WV9_LIST)
#undef WV9_LIST
  return v;
}

int64_t wv9_occ(int64_t cfgid, int64_t cluster) {
  switch ((int)cfgid) {
#define WV9_OCC(bn, st, nld, mode, var)                                     \
  case (bn) | ((st) << 8) | ((nld) << 12) | ((mode) << 16) | ((var) << 20): \
    return wv9_occ_t<bn, st, nld, mode, var>((int)cluster);
    WV9_CFGS(WV9_OCC)
#undef WV9_OCC
    default:
      return -2;
  }
}

// XU microbench: returns per-CTA cycles; op 0..4, nwarps per CTA, CTAs = grid
at::Tensor xu_bench(int64_t op, int64_t nwarps, int64_t grid, int64_t iters) {
  auto cyc = torch::zeros({grid}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  auto out = torch::zeros({1024}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 g((unsigned)grid), bl((unsigned)(32 * nwarps));
  float* o = out.data_ptr<float>();
  long long* c = reinterpret_cast<long long*>(cyc.data_ptr());
  switch ((int)op) {
    case 0: wv9::xu_bench<0><<<g, bl, 0, stream>>>(o, (int)iters, c); break;
    case 1: wv9::xu_bench<1><<<g, bl, 0, stream>>>(o, (int)iters, c); break;
    case 2: wv9::xu_bench<2><<<g, bl, 0, stream>>>(o, (int)iters, c); break;
    case 3: wv9::xu_bench<3><<<g, bl, 0, stream>>>(o, (int)iters, c); break;
    default: wv9::xu_bench<4><<<g, bl, 0, stream>>>(o, (int)iters, c); break;
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return cyc;
}
