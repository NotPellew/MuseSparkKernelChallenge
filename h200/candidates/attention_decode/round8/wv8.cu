// WV: full-layer verify (q_len <= 8), Hq=16, Hkv=2, head_dim 64, FP8 E4M3 paged cache, on sm_90a WGMMA.
//   After the hybrid's pre-kernel (q -> FP8 E4M3 [T][16][64], new K/V rows stored in the cache), one CTA per
//   (split, request), 2 warpgroups = the 2 kv heads. Each warpgroup owns M = 64 rows (8 tokens x 8 q heads,
//   row r = token * 8 + head) and runs over 64-key tiles:
//     S = Q K^T     wgmma m64n64k32 e4m3 x 2 (Q and K from swizzled smem, K rows = 128 B = both kv heads)
//     online softmax in registers (FP32), P -> f16 (A operand from registers)
//     O += P V      wgmma m64n64k16 f16 x 4 (V converted per tile to f16 V^T [64 dims][64 keys] in smem)
//   K/V tiles: cp.async 16-byte chunks of 128-byte rows (one page-table lookup per key) into a STAGES ring,
//   128B-swizzled (the layout wgmma reads with SWIZZLE_128B descriptors).
//   Partials (normalized o, lse) -> workspace; wv_merge (PDL) merges the splits and applies
//   RMSNorm(o * v_scale) x sigmoid(gate) -> bf16.
// WV_EMU (any sm_80+): the same smem layouts and data flow with mma.sync instead of wgmma (local testing).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv8 {

struct Params {
  const uint8_t* q8;         // [B*L][16][64] fp8 (pre-kernel: rms(q), E4M3); unused with FUSE
  uint8_t* kc;               // [rows][128] fp8 (FUSE: the new rows are written here)
  uint8_t* vc;
  const long long* loc;      // [B*L] cache rows of the new tokens (FUSE)
  const int* pt;             // [B][stride_pt]
  const int* seq;            // [B] cached tokens (the L new ones follow)
  const __nv_bfloat16* qkv;  // [B*L][stride_tok] (gate for the merge)
  const float* ksc;
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  float* ws;                 // [B*nsplit][128][64]
  float* wsl;                // [B*nsplit][128]
  int L, stride_pt, page_lg, nsplit, stride_tok;
  int window;                // 0 = full layer; else sliding: token j attends [max(seq + j - (window - 1), 0), seq + j]
  const float* invf;         // [32] RoPE inverse frequencies (FUSE, sliding layers), nullptr = no RoPE
  float sm_log2, eps;
  long long* prof;           // PROF: [grid][2 warpgroups][8] clock64 phase sums (nullptr otherwise)
};

#ifndef WV_STAGES
#define WV_STAGES 4  // the emulation build (99 KB smem parts) uses 3
#endif
constexpr int STAGES = WV_STAGES;
constexpr int TILE_B = 8192;  // 64 keys x 128 B
constexpr float POFF = 8.f;

WDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
WDEV void cp_async16(uint32_t dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
WDEV void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
WDEV void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
WDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
WDEV void bar_wg(int id) { asm volatile("bar.sync %0, 128;\n" ::"r"(id) : "memory"); }
// 128B swizzle: 16-byte chunk c of 128-byte row r (tile base 1024-aligned)
WDEV uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
WDEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// 2^x on the FMA/ALU pipes (no MUFU): round-to-nearest split x = r + f, f in [-0.5, 0.5], degree-3 fit of 2^f
// (max rel err 2e-4, below the f16 / E4M3 rounding of P), exponent added to the bits; x clamped at -126 (masked
// keys: 2^-126 instead of 0, negligible against l >= 1)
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
WDEV uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
WDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
WDEV uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
WDEV void bf16x8(uint4 u, float (&x)[8]) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 f = __bfloat1622float2(h[i]);
    x[2 * i] = f.x;
    x[2 * i + 1] = f.y;
  }
}
// interleaved RoPE of 8 dims (4 pairs, inverse frequencies iv) at position pos: fp32 angle as the reference,
// reduced mod 2 pi in fp64, then the MUFU sin/cos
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
// RMSNorm over 64 values held by 8 consecutive lanes (8 each)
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
WDEV void cvt_e4m3x4(uint32_t v, uint32_t& lo, uint32_t& hi) {
  asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}\n"
      : "=r"(lo), "=r"(hi) : "r"(v));
}

#ifndef WV_EMU
// ---------------------------------------------------------------------------------------------- wgmma
// smem matrix descriptor: K-major, SWIZZLE_128B, 8-row groups 1024 B apart (SBO), LBO unused (1)
WDEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
         ((uint64_t)1 << 62);
}
WDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
WDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
WDEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }

#define WV_D32(d)                                                                                          \
  "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), \
      "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),   \
      "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),  \
      "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])

// D (+)= A[64x32 e4m3] * B[32x64 e4m3]^T (both K-major in smem)
WDEV void wg_qk(float (&d)[32], uint64_t da, uint64_t db, int accum) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
      : WV_D32(d)
      : "l"(da), "l"(db), "r"(accum));
}
// D += A[64x16 f16, registers] * B[16x64 f16] (B K-major in smem: V^T rows)
WDEV void wg_pv(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
      : WV_D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// D += A[64x32 e4m3, registers] * B[32x64 e4m3] (B K-major in smem: V^T rows, keys permuted, see FP8PV)
WDEV void wg_pv8(float (&d)[32], const uint32_t (&a)[4], uint64_t db) {
  asm volatile(
      "{\n .reg .pred p;\n setp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
      "%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
      : WV_D32(d)
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
// keep the compiler from moving accumulator registers across async wgmma (as cutlass warpgroup_fence_operand)
WDEV void fence_regs(float (&d)[32]) {
#pragma unroll
  for (int i = 0; i < 32; i++) asm volatile("" : "+f"(d[i])::"memory");
}
#else
// ---------------------------------------------------------------------------------------------- emulation
WDEV void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
WDEV void mma_e4m3(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
WDEV void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// rows of this warp: 16 w4 .. +15 of a [64][128 B] swizzled tile; byte column base cb (32-byte k-step)
WDEV void emu_qk(float (&d)[32], uint32_t qb, uint32_t kb, int cb, int w4, int lane, bool accum) {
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
// FP8 PV emulation: A = P e4m3 fragments (registers), B = fp8 V^T [64 dims][128 B] rows, byte column base cb
WDEV void emu_pv8(float (&d)[32], const uint32_t (&a)[4], uint32_t vtb, int cb, int lane) {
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
WDEV void emu_pv(float (&d)[32], const uint32_t (&a)[4], uint32_t vtb, int ks, int lane) {
  const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
  for (int nt = 0; nt < 8; nt += 2) {
    uint32_t b0, b1, b2, b3;
    const int r = 8 * nt + rr + 8 * (mi >> 1);
    ldsm_x4(vtb + swz(r, 2 * ks + (mi & 1)), b0, b1, b2, b3);
    mma_f16(&d[4 * nt], a[0], a[1], a[2], a[3], b0, b1);
    mma_f16(&d[4 * nt + 4], a[0], a[1], a[2], a[3], b2, b3);
  }
}
#endif

// smem: [0, STAGES*16K): ring of {K tile, V tile} (8 KB each); then V^T f16 [2 heads][64 dims][64 keys] (16 KB);
//       then Q fp8 [64 rows = token*8 + head][128 B = kv head 0 | kv head 1] (8 KB)
// DEFER: V^T double-buffered and the PV wgmma of tile k left in flight until tile k+1's single wait (it overlaps
// the next tile's barrier, load issue, QK issue and V conversion).
// FUSE: no pre-kernel: q RMSNorm -> E4M3 straight into the Q tile; the CTA whose tile holds a new token normalizes /
// quantizes its K and V, stores them at cache_loc and writes the same bytes into the landed smem tile.
// r8 VAR bits: 1 DEFER, 2 FUSE, 4 LAZY (rescale o/l only when a row max grows by > TAU), 8 INTV (V e4m3 -> f16 x 2^-8
// by integer ops, no F2FP; o x 256 at the end), 16 D_LOADONLY, 32 D_NOEXP, 64 D_NOVT, 128 D_NOSOFT (16-128 are
// DIAGNOSTICS: wrong results), 256 PROF (clock64 phase sums of warp 0 / 4 lane 0 -> p.prof)
constexpr float TAU = 6.f;
template <int VAR>
__global__ void __launch_bounds__(256, 2) wv_kernel(const Params p) {
  constexpr bool DEFER = VAR & 1, FUSE = VAR & 2, LAZY = VAR & 4, INTV = VAR & 8, D_LO = VAR & 16, D_NOEXP = VAR & 32,
                 D_NOVT = VAR & 64, D_NOSOFT = VAR & 128, PROF = VAR & 256, FP8PV = VAR & 512;
  // FP8PV: P -> E4M3 (as FA3), V^T kept fp8 (byte transpose, keys permuted to the wgmma A-fragment order), PV
  // m64n64k32 e4m3 x 2. P offset: 2^POFF_ <= 448 (with LAZY: 2^(POFF_ + TAU) <= 448)
  constexpr int ST = (VAR & 1024) ? STAGES + 1 : STAGES;
  // XWG (16384): the two warpgroups run the tile's phases in different orders so their MIO-heavy (load issue, V^T)
  // and MUFU-heavy (softmax) work overlap: WG0 issue -> QK -> V^T -> wait -> softmax -> PV, WG1 QK -> wait ->
  // softmax -> issue -> V^T -> PV
  constexpr bool XWG = VAR & 16384;
  constexpr int NEMU = (VAR & 4096) ? 4 : ((VAR & 2048) ? 2 : 0);  // n-tiles (of 8) whose exp2 runs on FMA (2048: 25%, 4096: 50%)  // 1024: one more ring stage (fits 2 CTAs/SM with FP8PV)
  constexpr float TAU_ = FP8PV ? 3.f : TAU;
  constexpr float POFF_ = FP8PV ? (LAZY ? 8.f - TAU_ : 8.f) : POFF;
  long long pr_t = 0, pr_s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#define WV8_PT(i)                                      \
  if constexpr (PROF) {                                \
    const long long _c = clock64();                    \
    pr_s[i] += _c - pr_t;                              \
    pr_t = _c;                                         \
  }
  extern __shared__ __align__(1024) uint8_t smraw[];
  // wgmma's 128B swizzle acts on absolute smem address bits: tiles must sit on 1024-byte boundaries
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kh = warp >> 2, w4 = warp & 3;  // warpgroup = kv head; warp's rows 16 w4 .. +15
  const int g = lane >> 2, t = lane & 3;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wv_merge may launch (it waits for us)
  const uint32_t sb = smem_u32(sm);
  const uint32_t vtb0 = sb + ST * 2 * TILE_B, qb = vtb0 + (FP8PV ? (DEFER ? 2 : 1) : (DEFER ? 4 : 2)) * TILE_B;
  const int seq = __ldg(p.seq + b);
  const int ntot = seq + L;
  // keys [lo, ntot): sliding layers start at token 0's window
  const int lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  const int ntile = (ntot - lo + 63) >> 6;
  const int t_lo = (sp * ntile) / p.nsplit, nt_ = ((sp + 1) * ntile) / p.nsplit - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  const int pmask = (1 << p.page_lg) - 1;

  // ---- q tile: 512 chunks of 16 B (row r = j*8 + gh, chunk c: kv head c >> 2, dims 16 (c & 3) ..), zero rows j >= L
  if (!FUSE) {
#pragma unroll
    for (int u = 0; u < 2; u++) {
      const int q = tid + 256 * u, r = q >> 3, c = q & 7, j = r >> 3, gh = r & 7;
      const bool ok = j < L;
      cp_async16(qb + swz(r, c), p.q8 + (ok ? ((size_t)(b * L + j) * 16 + (c >> 2) * 8 + gh) * 64 + 16 * (c & 3) : 0), ok);
    }
  } else {  // item (q row qr = j*16 + h, 8 dims 8 c8): bf16 -> RMSNorm -> E4M3 (8 bytes) into the swizzled Q tile
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const int qr = (tid >> 3) + 32 * u, c8 = tid & 7, j = qr >> 4, h = qr & 15;
      float x[8];
      bf16x8(j < L ? *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + h * 64 + 8 * c8)
                   : make_uint4(0u, 0u, 0u, 0u), x);
      rms8(x, p.eps);
      if (p.invf != nullptr) rope8(x, p.invf, c8, (float)(seq + j));
      const uint2 w = j < L ? make_uint2(f4_to_e4m3x4(x[0], x[1], x[2], x[3]), f4_to_e4m3x4(x[4], x[5], x[6], x[7]))
                            : make_uint2(0u, 0u);
      const int r = j * 8 + (h & 7), ch = 4 * (h >> 3) + (c8 >> 1);
      *reinterpret_cast<uint2*>(sm + (qb - sb) + r * 128 + ((ch ^ (r & 7)) << 4) + 8 * (c8 & 1)) = w;
    }
    fence_async_smem();  // Q writes -> async proxy (ordered for the other threads by the first tile's barrier)
  }
  cp_commit();
  // ---- K/V tile issue: thread = (key kr = tid >> 2, chunks 2 (tid & 3), +1); COAL (8192): keys kr = tid >> 3 and
  // kr + 32, chunk tid & 7 (every LDGSTS of a warp covers 4 whole 128-byte rows instead of half sectors of 8 rows)
  constexpr bool COAL = VAR & 8192;
  constexpr int NK = COAL ? 2 : 1, NC = COAL ? 1 : 2;
  const int kr = COAL ? (tid >> 3) : (tid >> 2), kc0 = COAL ? (tid & 7) : 2 * (tid & 3);
  // page-table entries are loaded PTD tiles before their cp.async is issued (the load's DRAM latency would
  // otherwise stall every tile's issue); pte(k) = the page of this thread's key in tile k (-1: zero-fill); only the
  // raw load is carried between iterations, the row is formed at issue time
  struct PT {
    int v[NK];
  };
  auto pte = [&](int k) -> PT {
    PT r;
#pragma unroll
    for (int h = 0; h < NK; h++) {
      const int i = lo + (t_lo + k) * 64 + kr + 32 * h;
      // FUSE: new-token rows are zero-filled, patched after landing
      r.v[h] = (k >= nt_ || i >= (FUSE ? seq : ntot)) ? -1 : __ldg(ptr + (i >> p.page_lg));
    }
    return r;
  };
  // all prologue page-table loads first (independent DRAM round trips in flight together), then the issues
  PT pt0[ST - 1];
#pragma unroll
  for (int k = 0; k < ST - 1; k++) pt0[k] = pte(k);
  PT pt_a = pte(ST - 1), pt_b = pte(ST);  // tiles STAGES-1 and STAGES (the loop's first two issues)
  auto issue_row = [&](int k, const PT& prow) {
    if (k < nt_) {
      const uint32_t kd = sb + (k % ST) * 2 * TILE_B;
#pragma unroll
      for (int h = 0; h < NK; h++) {
        const bool ok = prow.v[h] >= 0;
        const int key = kr + 32 * h;
        const size_t row = ok ? ((size_t)prow.v[h] << p.page_lg) + ((lo + (t_lo + k) * 64 + key) & pmask) : 0;
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
          const int c = kc0 + cc;
          cp_async16(kd + swz(key, c), p.kc + row * 128 + 16 * c, ok);
          cp_async16(kd + TILE_B + swz(key, c), p.vc + row * 128 + 16 * c, ok);
        }
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int k = 0; k < ST - 1; k++) issue_row(k, pt0[k]);

  const float sc = p.sm_log2 * __ldg(p.ksc);
  const int j0 = 2 * w4, j1 = 2 * w4 + 1;  // tokens of rows g (j0) and g + 8 (j1)
  const int hi0 = seq + j0, hi1 = seq + j1;  // last visible key index of each row's token
  // first visible key index of each row's token (sliding), and the largest one over the block (mask bound)
  const int lo0 = p.window ? max(seq + j0 - (p.window - 1), 0) : 0, lo1 = p.window ? max(seq + j1 - (p.window - 1), 0) : 0;
  const int lomax = p.window ? max(seq + L - 1 - (p.window - 1), 0) : 0;
  float m0 = WNEG_INF, m1 = WNEG_INF, l0 = 0.f, l1 = 0.f;
  float o[32];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  const uint32_t vtbh = FP8PV ? vtb0 : vtb0 + kh * (DEFER ? 2 : 1) * TILE_B;  // FP8PV: one [64][128 B] V^T, both heads
  // FP8PV transpose job of this thread (its warpgroup's head kh): k-step ks / half h = warp w4, slot quad t = lane >> 3
  // (slots 16h + 4t .. +3 = keys 16h + {2t, 2t+1, 2t+8, 2t+9} of the k-step), dims 8 dq .. +7 (dq = lane & 7);
  // word loads XOR-rotated by dq so that loads and stores are bank-conflict free
  uint32_t f8_ld[8], f8_st[8], f8_sa = 0, f8_sb = 0;
  if constexpr (FP8PV) {
    const int ks = w4 >> 1, hh = w4 & 1, tq = lane >> 3, dq = lane & 7, dh = dq >> 2, dl = dq & 3;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int key = 32 * ks + 16 * hh + 8 * (i >> 1) + 2 * tq + (i & 1);
#pragma unroll
      for (int w = 0; w < 2; w++)
        f8_ld[2 * i + w] = key * 128 + ((((4 * kh + (dq >> 1)) ^ (key & 7))) << 4) + 8 * (dq & 1) + 4 * (w ^ dh);
    }
#pragma unroll
    for (int r = 0; r < 8; r++) {
      const int n = 8 * dq + (r ^ dq);
      f8_st[r] = n * 128 + (((4 * kh + 2 * ks + hh) ^ (n & 7)) << 4) + 4 * tq;
    }
    const int x0 = dl, x1 = 1 ^ dl, x2 = 2 ^ dl, x3 = 3 ^ dl;
    f8_sa = (uint32_t)(x0 | ((4 + x0) << 4) | (x1 << 8) | ((4 + x1) << 12));
    f8_sb = (uint32_t)(x2 | ((4 + x2) << 4) | (x3 << 8) | ((4 + x3) << 12));
  }
  uint32_t pa[4][4];  // P (f16 A fragments); with DEFER read by the in-flight PV until the next wait
#pragma unroll
  for (int i = 0; i < 4; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;

  if constexpr (PROF) pr_t = clock64();
#pragma unroll 1
  for (int k = 0; k < nt_; k++) {
    cp_wait<ST - 2>();  // this thread's copies of tile k (and q) landed
    fence_async_smem();     // ... and are visible to the async proxy (wgmma)
    __syncthreads();        // everyone's copies of tile k; everyone is done with tile k - 1 (its slot, V^T)
    WV8_PT(0)
    auto do_issue = [&]() {
      issue_row(k + ST - 1, pt_a);  // into the slot of tile k - 1 (every thread finished it: the barrier above)
      pt_a = pt_b;
      pt_b = pte(k + ST + 1);
    };
    const bool late = XWG && kh == 1;  // warpgroup-uniform
    if (!late) do_issue();
    WV8_PT(1)
    const uint32_t kb = sb + (k % ST) * 2 * TILE_B, vb = kb + TILE_B;
    const uint32_t vtb = vtbh + (DEFER ? (k & 1) * TILE_B : 0);
    if (FUSE) {
      const int ti0 = lo + (t_lo + k) * 64;
      if (ti0 + 63 >= seq && ti0 < ntot) {  // uniform: this tile holds new tokens; warp j = token j
        const int j = warp, which = lane >> 3, c8 = lane & 7;  // which: k head 0, k head 1, v head 0, v head 1
        const int i = seq + j;
        if (j < L && i >= ti0 && i < ti0 + 64) {
          float x[8];
          bf16x8(*reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * p.stride_tok + 16 * 64 +
                                                 (which >> 1) * 128 + (which & 1) * 64 + 8 * c8), x);
          float xn[8];
#pragma unroll
          for (int e = 0; e < 8; e++) xn[e] = x[e];
          rms8(xn, p.eps);  // every lane (converged shuffles); the k groups keep the normalized values
          if (p.invf != nullptr) rope8(xn, p.invf, c8, (float)i);
          const bool is_k = which < 2;
          const float rsc = __frcp_rn(is_k ? __ldg(p.ksc) : __ldg(p.vsc));
          float y[8];
#pragma unroll
          for (int e = 0; e < 8; e++) y[e] = (is_k ? xn[e] : x[e]) * rsc;
          const uint2 w = make_uint2(f4_to_e4m3x4(y[0], y[1], y[2], y[3]), f4_to_e4m3x4(y[4], y[5], y[6], y[7]));
          const int col = (which & 1) * 64 + 8 * c8;
          *reinterpret_cast<uint2*>((which < 2 ? p.kc : p.vc) + p.loc[b * L + j] * 128 + col) = w;
          const int rr = i - ti0;
          *reinterpret_cast<uint2*>(sm + (kb - sb) + (which < 2 ? 0 : TILE_B) + rr * 128 +
                                    (((col >> 4) ^ (rr & 7)) << 4) + (col & 15)) = w;
        }
        fence_async_smem();
        __syncthreads();
      }
    }
    if constexpr (D_LO) continue;  // DIAGNOSTIC: the load ring alone
    float s[32];
#ifndef WV_EMU
#pragma unroll
    for (int i = 0; i < 32; i++) s[i] = 0.f;
    fence_regs(s);
    wg_fence();
    wg_qk(s, desc_sw128(qb + 64 * kh), desc_sw128(kb + 64 * kh), 0);
    wg_qk(s, desc_sw128(qb + 64 * kh + 32), desc_sw128(kb + 64 * kh + 32), 1);
    wg_commit();
    fence_regs(s);
#endif
    // V tile (this kv head) -> f16 V^T [64 dims][64 keys]: thread (key pair kp, dim group dg of 16)
    auto do_vt = [&]() {
    if constexpr (FP8PV && !D_NOVT) {
      uint32_t sw[4][2];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int w = 0; w < 2; w++) sw[i][w] = *reinterpret_cast<const uint32_t*>(sm + (vb - sb) + f8_ld[2 * i + w]);
#pragma unroll
      for (int rh = 0; rh < 2; rh++) {
        const uint32_t a01 = prmt(sw[0][rh], sw[1][rh], f8_sa), a23 = prmt(sw[2][rh], sw[3][rh], f8_sa);
        const uint32_t b01 = prmt(sw[0][rh], sw[1][rh], f8_sb), b23 = prmt(sw[2][rh], sw[3][rh], f8_sb);
        uint8_t* vt = sm + (vtb - sb);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 0]) = prmt(a01, a23, 0x5410);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 1]) = prmt(a01, a23, 0x7632);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 2]) = prmt(b01, b23, 0x5410);
        *reinterpret_cast<uint32_t*>(vt + f8_st[4 * rh + 3]) = prmt(b01, b23, 0x7632);
      }
    } else if constexpr (!D_NOVT) {
      const int i128 = tid & 127, kp = i128 & 31, dg = i128 >> 5;
      const int ka = 2 * kp, kb2 = 2 * kp + 1;
      const uint4 va = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(ka, 4 * kh + dg));
      const uint4 vv = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(kb2, 4 * kh + dg));
      const uint32_t wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int d = 16 * dg + 4 * q;
        const uint32_t base = (vtb - sb);
        if constexpr (INTV) {
          // e4m3 byte -> f16 bits ((b & 0x7f) << 7) | ((b & 0x80) << 8) = value x 2^-8 (exact, subnormals too):
          // byte e of key ka -> low half, of key kb2 -> high half
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const uint32_t pe = prmt(wa[q], wb[q], (uint32_t)(((4 + e) << 12) | ((4 + e) << 8) | (e << 4) | e));
            const uint32_t mm = (pe >> 1) & 0x7f807f80u;
            const uint32_t pr = mm + (mm & 0x40004000u);
            const int row = d + e;
            *reinterpret_cast<uint32_t*>(sm + base + row * 128 + ((((kp >> 2)) ^ (row & 7)) << 4) + 4 * (kp & 3)) = pr;
          }
        } else {
          uint32_t al, ah, bl, bh;  // dims 4q, 4q+1 (lo) and 4q+2, 4q+3 (hi) of keys ka / kb2
          cvt_e4m3x4(wa[q], al, ah);
          cvt_e4m3x4(wb[q], bl, bh);
#pragma unroll
          for (int e = 0; e < 4; e++) {
            const uint32_t x = e < 2 ? al : ah, y = e < 2 ? bl : bh;
            const uint32_t pr = (e & 1) ? prmt(x, y, 0x7632) : prmt(x, y, 0x5410);
            const int row = d + e;
            *reinterpret_cast<uint32_t*>(sm + base + row * 128 + ((((kp >> 2)) ^ (row & 7)) << 4) + 4 * (kp & 3)) = pr;
          }
        }
      }
    }
    fence_async_smem();  // V^T writes -> async proxy
    bar_wg(1 + kh);      // the warpgroup's V^T is complete
    };
    auto do_wait = [&]() {
#ifndef WV_EMU
    wg_wait0();  // QK of this tile (and with DEFER the PV of the previous one)
    fence_regs(s);
    if (DEFER) {
      fence_regs(o);
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) asm volatile("" : "+r"(pa[i][e])::"memory");
    }
#else
    emu_qk(s, qb, kb, 64 * kh, w4, lane, false);
    emu_qk(s, qb, kb, 64 * kh + 32, w4, lane, true);
#endif
    };
    auto do_soft = [&]() {
    if constexpr (D_NOSOFT) {  // DIAGNOSTIC: P = S
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(s[4 * nt], s[4 * nt + 1]);
        pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(s[4 * nt + 2], s[4 * nt + 3]);
      }
    } else {
      // ---- mask (tile holds keys past a row's last visible one), online softmax
      const int i0 = lo + (t_lo + k) * 64;
      if (i0 + 63 > seq || i0 < lomax) {
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const int i = i0 + 8 * nt + 2 * t + e;
            if (i > hi0 || i < lo0) s[4 * nt + e] = WNEG_INF;
            if (i > hi1 || i < lo1) s[4 * nt + 2 + e] = WNEG_INF;
          }
      }
      float mx0 = WNEG_INF, mx1 = WNEG_INF;
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
        mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
      }
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
      if constexpr (LAZY) {
        // keep the running max unless a row's tile max exceeds it by > TAU (log2 units): P <= 2^(POFF + TAU) = 2^14
        // stays inside f16; o / l are rescaled only in the (rare, warp-uniform) update branch
        const float xs0 = mx0 * sc, xs1 = mx1 * sc;
        const bool n0 = xs0 > m0 + TAU_, n1 = xs1 > m1 + TAU_;
        if (__any_sync(0xffffffffu, n0 || n1)) {
          const float mn0 = n0 ? xs0 : m0, mn1 = n1 ? xs1 : m1;
          const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
          const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
          m0 = mn0;
          m1 = mn1;
          l0 *= al0;
          l1 *= al1;
#pragma unroll
          for (int nt = 0; nt < 8; nt++) {
            o[4 * nt] *= al0;
            o[4 * nt + 1] *= al0;
            o[4 * nt + 2] *= al1;
            o[4 * nt + 3] *= al1;
          }
        }
      } else {
        const float mn0 = fmaxf(m0, mx0 * sc), mn1 = fmaxf(m1, mx1 * sc);
        const float mu0 = mn0 == WNEG_INF ? 0.f : mn0, mu1 = mn1 == WNEG_INF ? 0.f : mn1;
        const float al0 = ex2(m0 - mu0), al1 = ex2(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        l0 *= al0;
        l1 *= al1;
#pragma unroll
        for (int nt = 0; nt < 8; nt++) {
          o[4 * nt] *= al0;
          o[4 * nt + 1] *= al0;
          o[4 * nt + 2] *= al1;
          o[4 * nt + 3] *= al1;
        }
      }
      const float nb0 = POFF_ - (m0 == WNEG_INF ? 0.f : m0), nb1 = POFF_ - (m1 == WNEG_INF ? 0.f : m1);
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        float p0, p1, p2, p3;
        if constexpr (D_NOEXP) {  // DIAGNOSTIC: no MUFU
          p0 = fmaf(s[4 * nt], sc, nb0), p1 = fmaf(s[4 * nt + 1], sc, nb0);
          p2 = fmaf(s[4 * nt + 2], sc, nb1), p3 = fmaf(s[4 * nt + 3], sc, nb1);
        } else if (nt < NEMU) {
          p0 = ex2_poly(fmaf(s[4 * nt], sc, nb0)), p1 = ex2_poly(fmaf(s[4 * nt + 1], sc, nb0));
          p2 = ex2_poly(fmaf(s[4 * nt + 2], sc, nb1)), p3 = ex2_poly(fmaf(s[4 * nt + 3], sc, nb1));
        } else {
          p0 = ex2(fmaf(s[4 * nt], sc, nb0)), p1 = ex2(fmaf(s[4 * nt + 1], sc, nb0));
          p2 = ex2(fmaf(s[4 * nt + 2], sc, nb1)), p3 = ex2(fmaf(s[4 * nt + 3], sc, nb1));
        }
        l0 += p0 + p1;
        l1 += p2 + p3;
        if constexpr (FP8PV) {  // A fragment of k-step nt >> 2: reg 2 ((nt >> 1) & 1) + {0: row g, 1: row g + 8},
          // bytes 2 (nt & 1) .. +1 (slots 4t + 2 (nt & 1) .. = keys 8 nt + 2t, +1)
          const uint32_t r0 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p0, p1), __NV_SATFINITE, __NV_E4M3);
          const uint32_t r1 = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(p2, p3), __NV_SATFINITE, __NV_E4M3);
          uint32_t& x0 = pa[nt >> 2][2 * ((nt >> 1) & 1)];
          uint32_t& x1 = pa[nt >> 2][2 * ((nt >> 1) & 1) + 1];
          if (nt & 1) {
            x0 |= r0 << 16;
            x1 |= r1 << 16;
          } else {
            x0 = r0;
            x1 = r1;
          }
        } else {
          pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
          pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
        }
      }
    }
    };
    if (late) {
      do_wait();
      WV8_PT(3)
      do_soft();
      WV8_PT(4)
      do_issue();
      do_vt();
      WV8_PT(2)
    } else {
      do_vt();
      WV8_PT(2)
      do_wait();
      WV8_PT(3)
      do_soft();
      WV8_PT(4)
    }
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
    if constexpr (FP8PV) {
#pragma unroll
      for (int ks = 0; ks < 2; ks++) wg_pv8(o, pa[ks], desc_sw128(vtb + 64 * kh + 32 * ks));
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ks++) wg_pv(o, pa[ks], desc_sw128(vtb + 32 * ks));
    }
    wg_commit();
    if (!DEFER) {
      wg_wait0();
      fence_regs(o);
    }
#else
    if constexpr (FP8PV) {
#pragma unroll
      for (int ks = 0; ks < 2; ks++) emu_pv8(o, pa[ks], vtb, 64 * kh + 32 * ks, lane);
    } else {
#pragma unroll
      for (int ks = 0; ks < 4; ks++) emu_pv(o, pa[ks], vtb, ks, lane);
    }
#endif
    WV8_PT(5)
  }
#ifndef WV_EMU
  if (DEFER) {
    wg_wait0();
    fence_regs(o);
  }
#endif
  cp_wait<0>();
  // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const size_t slot0 = (size_t)(b * p.nsplit + sp) * 128;
  constexpr float VS8 = INTV ? 256.f : 1.f;  // INTV: V^T holds V x 2^-8
  const float i0v = l0 > 0.f ? VS8 * __frcp_rn(l0) : 0.f, i1v = l1 > 0.f ? VS8 * __frcp_rn(l1) : 0.f;
  if constexpr (PROF) {
    if (lane == 0 && w4 == 0) {
      long long* pp = p.prof + ((size_t)(b * p.nsplit + sp) * 2 + kh) * 8;
#pragma unroll
      for (int i = 0; i < 6; i++) pp[i] = pr_s[i];
      pp[6] = nt_;
      pp[7] = clock64();
    }
  }
  if (j0 < L) {
    const size_t r = slot0 + j0 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt] * i0v, o[4 * nt + 1] * i0v);
    if (t == 0) p.wsl[r] = l0 > 0.f ? m0 + __log2f(l0) - POFF_ : WNEG_INF;
  }
  if (j1 < L) {
    const size_t r = slot0 + j1 * 16 + kh * 8 + g;
#pragma unroll
    for (int nt = 0; nt < 8; nt++)
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) =
          make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF_ : WNEG_INF;
  }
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
constexpr int MG_MAXP = 6;
__global__ void __launch_bounds__(256) wv_merge(const Params p) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h, ncl = p.nsplit;
  uint2 g0 = make_uint2(0u, 0u), g1 = make_uint2(0u, 0u);
  if (tid < 8) {
    const __nv_bfloat16* gp = p.qkv + (size_t)(b * L + j) * p.stride_tok + 20 * 64 + h * 64 + 4 * c8;
    g0 = *reinterpret_cast<const uint2*>(gp);
    g1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float vsc = __ldg(p.vsc);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  const size_t base = (size_t)b * ncl * 128 + row;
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

}  // namespace wv8

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>


template <int VAR>
static void wv8_go(const wv8::Params& p, dim3 grid, cudaStream_t stream) {
  constexpr int ST = (VAR & 1024) ? wv8::STAGES + 1 : wv8::STAGES;
  constexpr int VT = (VAR & 512) ? ((VAR & 1) ? 2 : 1) : ((VAR & 1) ? 4 : 2);
  constexpr int SM = ST * 2 * wv8::TILE_B + VT * wv8::TILE_B + 8192 + 1024;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(wv8::wv_kernel<VAR>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  wv8::wv_kernel<VAR><<<grid, 256, SM, stream>>>(p);
}

void wv_launch(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, at::Tensor qkv,
               at::Tensor ksc, at::Tensor vsc, at::Tensor out, at::Tensor ws, at::Tensor wsl, int64_t B, int64_t L,
               int64_t stride_pt, int64_t page, int64_t nsplit, int64_t stride_tok, double sm_log2, double eps,
               int64_t variant, int64_t window, at::Tensor invf, int64_t rope, at::Tensor prof) {
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv8::MG_MAXP, "WV8: nsplit out of range");
  wv8::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
  p.loc = reinterpret_cast<const long long*>(loc.data_ptr());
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
  TORCH_CHECK((1LL << lg) == page, "WV8: page size must be a power of two");
  p.page_lg = lg;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)stride_tok;
  p.window = (int)window;
  p.invf = rope ? reinterpret_cast<const float*>(invf.data_ptr()) : nullptr;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.prof = (variant & 256) ? reinterpret_cast<long long*>(prof.data_ptr()) : nullptr;
  if (variant & 256) TORCH_CHECK(prof.numel() >= B * nsplit * 16, "WV8: prof too small");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)nsplit, (unsigned)B);
  switch ((int)variant) {
#define WV8_CASE(v) \
  case v:           \
    wv8_go<v>(p, grid, stream); \
    break;
    WV8_CASE(1) WV8_CASE(3) WV8_CASE(5) WV8_CASE(9) WV8_CASE(13) WV8_CASE(17) WV8_CASE(33) WV8_CASE(65)
    WV8_CASE(129) WV8_CASE(193) WV8_CASE(257) WV8_CASE(269) WV8_CASE(513) WV8_CASE(517) WV8_CASE(769) WV8_CASE(1537) WV8_CASE(1541) WV8_CASE(2565) WV8_CASE(4613) WV8_CASE(3589) WV8_CASE(5637) WV8_CASE(2053) WV8_CASE(4101) WV8_CASE(8705) WV8_CASE(8709) WV8_CASE(8193) WV8_CASE(9733) WV8_CASE(10757) WV8_CASE(8197) WV8_CASE(8961) WV8_CASE(16385) WV8_CASE(16897) WV8_CASE(24577) WV8_CASE(25089) WV8_CASE(16389) WV8_CASE(16641) WV8_CASE(25345) WV8_CASE(24581) WV8_CASE(16387) WV8_CASE(16899)
#undef WV8_CASE
    default:
      TORCH_CHECK(false, "WV8: variant not compiled: ", variant);
  }
  C10_CUDA_CHECK(cudaGetLastError());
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
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv8::wv_merge, p));
}
