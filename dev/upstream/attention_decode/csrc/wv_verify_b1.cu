// wv_verify_b1.cu -- FP8 attention for a speculative-decoding VERIFY block (q_len L = 2..8, 1 works too) over a paged
// FP8 E4M3 KV cache, sm_90a (Hopper), one launch pair (main kernel + split merge) per layer call. Hq = 16, Hkv = 2,
// head_dim 64 (TP8 of the Muse Spark layout). Shipped route: the SLIDING-window layers (window 2048, RoPE) at batch
// 1; the code is general in B and also handles full layers (window = 0, no RoPE), where other kernels of this
// package are faster.
//
// WHAT IT COMPUTES (nothing else runs before it: there is no pre-kernel)
//   For B requests x L block tokens x 16 query heads. Block token j of request b sits at position seq_b + j and
//   attends the keys [lo_j, seq_b + j] (causal inside the block); lo_j = 0 (full layer) or seq_b + j - (window - 1).
//     q  = RMSNorm(q) [+ RoPE] rounded to E4M3 (the x5.473 q-scale and the 1/8 softmax scale live in sm_log2)
//     k  = RMSNorm(k) [+ RoPE], quantised to E4M3 with 1/ksc;  v quantised with 1/vsc;  both stored to the cache
//     out = RMSNorm(softmax(q k^T) v * vsc) * sigmoid(gate)  -> bf16 [B, L, 1024]
//   Inputs: qkv = the fused projection output [B*L][q 16x64 | k 2x64 | v 2x64 | gate 16x64] (bf16); kc / vc = the fp8
//   cache [rows][128 B]: ONE 128-byte row holds BOTH kv heads of a token, so every cached byte is read once for both
//   heads; pt = page table [B][stride_pt] (page size 2^page_lg), seq = cached tokens per request, loc = cache row of
//   each new token, ksc / vsc = the cache scales (key = e4m3 * ksc), invf = RoPE inverse frequencies (nullptr = none).
//
// WHY THIS DESIGN
//   Batch-1 sliding verify attends one window of 2048 + L - 1 keys (33 tiles of 64): the whole call is a few
//   microseconds, so latency, not bandwidth, decides. The kernel therefore (1) fuses the q / new-K / new-V
//   normalisation, RoPE, quantisation and cache store into the prologue (saves a launch), (2) cuts the key range over
//   nsplit = 33 CTAs, ONE 64-key tile each, so all tiles stream in parallel, (3) loads the page-table entries of the
//   first tiles in one batch in the prologue and the following ones two tiles ahead, and (4) leaves the PV wgmma of a
//   tile in flight under the next tile's barrier / load issue / V conversion (this only matters for CTAs with several
//   tiles, i.e. other splits / shapes). The merge is a second kernel launched with programmatic dependent launch.
//
// MAIN KERNEL wv_kernel: CTA = (split sp = blockIdx.x, request b = blockIdx.y); 256 threads = 2 warpgroups; 2 CTAs / SM
//   (__launch_bounds__(256, 2): 128 registers, dynamic smem WV_SMEM = 107,520 B with 4 stages; 3 stages / 91,136 B in
//   the 99 KB emulation build). Warpgroup kh = warp / 4 = kv head kh; no warp specialisation, every thread loads,
//   converts and computes. Each warpgroup owns M = 64 accumulator rows = 8 block tokens x the 8 q heads of its kv group
//   (row r = token * 8 + head); warp w4 of the group holds rows 16 w4 + g and 16 w4 + g + 8 = tokens 2 w4 and 2 w4 + 1
//   (g = lane / 4), so tokens j >= L are zero rows whose results are never stored.
//   Per 64-key tile k, in this order (all synchronisation is cp.async groups + __syncthreads + 2 named barriers):
//    1. cp.async.wait_group STAGES-2, fence.proxy.async, __syncthreads: this thread's and everyone's copies of tile k
//       (and of Q) have landed and are visible to the async proxy; everyone has finished reading the K / V slot of tile
//       k-1 (its QK wgmma retired and its V converted in the previous iteration).
//    2. issue tile k+STAGES-1 into the slot of tile k-1 (thread = key row tid/4, 2 of the 8 16-byte chunks of each of
//       the K and V rows; cp.async.cg, src-size 0 = zero fill past the cached tokens), one commit group per tile (empty
//       groups keep the accounting uniform); load the page-table entry for tile k+STAGES+1 (consumed two iterations
//       later, so its DRAM round trip is hidden).
//    3. if the tile holds block tokens (CTA-uniform test): warp j = token j RMSNorms (+RoPE) / quantises its new K and
//       V rows (4 lane groups of 8: k head 0, k head 1, v head 0, v head 1), stores them at cache_loc and patches the
//       same bytes into the landed (zero-filled) smem tile; fence.proxy.async + __syncthreads.
//    4. S = Q K^T: 2 x wgmma m64n64k32 e4m3 (SS: Q and K from swizzled smem, +32 B per k-step, the warpgroup's head
//       is the 64-byte half of the 128-byte rows); committed, NOT waited for yet.
//    5. while QK runs: the V tile of this kv head is converted E4M3 -> f16 and TRANSPOSED into V^T [64 dims][64 keys]
//       (thread = key pair x 16 dims; cvt.rn.f16x2.e4m3x2 + prmt; 128B-swizzled rows of 128 B) in the buffer k & 1;
//       fence.proxy.async; bar.sync (1 + kh) over the warpgroup's 128 threads.
//    6. wgmma.wait_group 0: retires QK(k) AND the PV of tile k-1 that was left in flight.
//    7. mask (keys past a row's last visible one or before its window start -> -inf), online softmax in FP32 (base 2,
//       ex2.approx): P = 2^(s*sc - m + 8) <= 256, converted to f16 A fragments (the 2^8 cancels in o / l; l sums the
//       UNROUNDED fp32 P); o and l are rescaled by 2^(m_old - m_new).
//    8. O += P V: 4 x wgmma m64n64k16 f16 (RS: P from registers, V^T from smem), committed and left in flight; the P
//       registers stay live (asm "+r" fences) and the V^T buffer is not rewritten before the next tile's step 6 has
//       retired the PV (V^T is double-buffered, hence 2 heads x 2 buffers x 8 KB).
//   Precision: Q K^T in E4M3 x E4M3 -> FP32 (FA3-style FP8 query), P in f16, V exact in f16, PV in f16 x f16 -> FP32.
//   After the last tile: wgmma.wait_group 0, then each row's partial = o / l (normalised) and its base-2 lse
//   m + log2(l) - 8 go to ws / wsl: row slot = (b * nsplit + sp) * 128 + token * 16 + q head. A split without keys
//   (nsplit > number of tiles) writes o = 0, lse = -inf (merge weight 0).
//   Shared memory (1024-byte aligned base; the 128B swizzle acts on absolute smem address bits):
//     [0, STAGES * 16 KB)   ring of {K tile, V tile}, each 64 keys x 128 B, 128B-swizzled (SW128, K-major, SBO 1024)
//     then V^T f16          2 kv heads x 2 buffers x [64 dims][64 keys] (8 KB each)
//     then Q e4m3           [64 rows = token * 8 + head][128 B = kv head 0 | kv head 1] (8 KB), written in the prologue
//
// MERGE wv_merge: grid B * L * 16 CTAs (one per output row (b, j, h)), 256 threads = 32 partial groups x 8 lanes of 8
//   dims. Each group combines the partials c = pg, pg + 32, ... (at most MG_MAXP = 6 per group -> nsplit <= 192) with
//   the lse weights, the groups are reduced through shared memory, then 8 threads normalise (x vsc / sum), apply the
//   RMSNorm (eps) and sigmoid(gate) and write 64 bf16 of the row.
//   PROGRAMMATIC DEPENDENT LAUNCH (PDL) contract:
//   * wv_kernel executes griddepcontrol.launch_dependents at its very start, so the merge CTAs (launched with
//     cudaLaunchAttributeProgrammaticStreamSerialization right behind it) are scheduled early and wait.
//   * wv_merge reads only INPUTS (the gate row of qkv, v_scale) before griddepcontrol.wait; the partials ws / wsl are
//     read only after it, with ld.global.cg in asm volatile (not hoistable above the wait). It writes only `out`.
//   * wv_kernel itself is launched with <<<>>> (full stream serialization after whatever precedes it) and contains no
//     griddepcontrol.wait; nothing may be enqueued between the main kernel and its merge (wv_forward launches both).
//
// SHIPPED INSTANCE  wv_kernel (the challenge file's wv_kernel<DEFER = true, FUSE = true>, "variant 3") + wv_merge
//   sliding-layer verify at batch 1, q_len 8, page size 1: nsplit = 33, window 2048, RoPE theta 5e5
//   (judge profile: 6.0 us kernel + 2.6 us merge). DEFER = the PV of tile k stays in flight with V^T double-buffered;
//   FUSE = no pre-kernel. The challenge file also compiled the DEFER = false / FUSE = false variants (separate q8 pre-kernel
//   output, PV waited at once, V^T single-buffered); no shipped route uses them and they are gone.
//
// INVARIANTS (keep in any edit)
//   (a) wv_kernel is never PDL-launched; wv_merge reads only inputs before griddepcontrol.wait; no work is enqueued
//       between wv_kernel and its merge.
//   (b) Every thread of the CTA reaches every __syncthreads (no early exit; the new-token test of step 3 is
//       CTA-uniform) and every thread of a warpgroup reaches bar.sync (1 + kh) once per tile.
//   (c) Q and the K / V / V^T tiles are 1024-byte aligned (128B swizzle); descriptors SW128, K-major, SBO 1024.
//   (d) A tile's cp.async zero-fill of the new-token rows must have landed (step 1) before step 3 patches them.
//   (e) 2 CTAs / SM: <= 128 registers (launch bound) and <= 113 KB dynamic smem per CTA.
//   (f) nsplit <= 32 * MG_MAXP; Params keeps the byte layout of the validated build (see Params).
//
// BUILD SWITCHES
//   WV_EMU     (local testing on parts without wgmma, e.g. sm_120): the same smem layouts, cp.async ring and data flow,
//              but mma.sync (m16n8k32 e4m3, m16n8k16 f16) instead of wgmma. It still needs sm_90+ PTX (griddepcontrol,
//              fence.proxy.async), so it does not build for sm_80 / 86 / 89. Never used on sm_90a.
//   WV_STAGES  ring depth (default 4; the emulation build for the 99 KB smem parts uses 3).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv {

// Kernel parameter block. `reserved_a` was the pre-kernel's quantised q (`q8`) of a variant that this file no longer
// contains (the kernel normalises and quantises q itself). It is kept ONLY so that the block has the byte layout of
// the H200-validated build: ptxas schedules the kernel prologue differently when the struct changes size or moves a
// member (checked with tools/sass_compare.py: with this layout the SASS of wv_kernel and wv_merge is byte-identical
// to the validated binary). It is never read.
struct Params {
  const void* reserved_a;    // (unused)
  uint8_t* kc;               // [rows][128] fp8 (the new tokens' rows are written here)
  uint8_t* vc;
  const long long* loc;      // [B*L] cache rows of the new tokens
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
  const float* invf;         // [32] RoPE inverse frequencies (sliding layers), nullptr = no RoPE
  float sm_log2, eps;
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
// V^T is double-buffered and the PV wgmma of tile k is left in flight until tile k+1's single wait (it overlaps the
// next tile's barrier, load issue, QK issue and V conversion).
// No pre-kernel: q RMSNorm -> E4M3 straight into the Q tile; the CTA whose tile holds a new token normalizes /
// quantizes its K and V, stores them at cache_loc and writes the same bytes into the landed smem tile.
__global__ void __launch_bounds__(256, 2) wv_kernel(const Params p) {
  extern __shared__ __align__(1024) uint8_t smraw[];
  // wgmma's 128B swizzle acts on absolute smem address bits: tiles must sit on 1024-byte boundaries
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kh = warp >> 2, w4 = warp & 3;  // warpgroup = kv head; warp's rows 16 w4 .. +15
  const int g = lane >> 2, t = lane & 3;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // wv_merge may launch (it waits for us)
  const uint32_t sb = smem_u32(sm);
  const uint32_t vtb0 = sb + STAGES * 2 * TILE_B, qb = vtb0 + 4 * TILE_B;
  const int seq = __ldg(p.seq + b);
  const int ntot = seq + L;
  // keys [lo, ntot): sliding layers start at token 0's window
  const int lo = p.window ? max(seq - (p.window - 1), 0) : 0;
  const int ntile = (ntot - lo + 63) >> 6;
  const int t_lo = (sp * ntile) / p.nsplit, nt_ = ((sp + 1) * ntile) / p.nsplit - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  const int pmask = (1 << p.page_lg) - 1;

  // ---- q tile: item (q row qr = j*16 + h, 8 dims 8 c8): bf16 -> RMSNorm -> E4M3 (8 bytes) into the swizzled Q tile;
  // rows j >= L are zero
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
  cp_commit();
  // ---- K/V tile issue: thread = (key kr = tid >> 2, chunks 2 (tid & 3), +1)
  const int kr = tid >> 2, kc0 = 2 * (tid & 3);
  // page-table entries are loaded PTD tiles before their cp.async is issued (the load's DRAM latency would
  // otherwise stall every tile's issue); pte(k) = the page of this thread's key in tile k (-1: zero-fill); only the
  // raw load is carried between iterations, the row is formed at issue time
  auto pte = [&](int k) -> int {
    const int i = lo + (t_lo + k) * 64 + kr;
    if (k >= nt_ || i >= seq) return -1;  // new-token rows are zero-filled, patched after landing
    return __ldg(ptr + (i >> p.page_lg));
  };
  // all prologue page-table loads first (independent DRAM round trips in flight together), then the issues
  int pt0[STAGES - 1];
#pragma unroll
  for (int k = 0; k < STAGES - 1; k++) pt0[k] = pte(k);
  int pt_a = pte(STAGES - 1), pt_b = pte(STAGES);  // tiles STAGES-1 and STAGES (the loop's first two issues)
  auto issue_row = [&](int k, int prow) {
    if (k < nt_) {
      const bool ok = prow >= 0;
      const size_t row = ok ? ((size_t)prow << p.page_lg) + ((lo + (t_lo + k) * 64 + kr) & pmask) : 0;
      const uint32_t kd = sb + (k % STAGES) * 2 * TILE_B;
#pragma unroll
      for (int cc = 0; cc < 2; cc++) {
        const int c = kc0 + cc;
        cp_async16(kd + swz(kr, c), p.kc + row * 128 + 16 * c, ok);
        cp_async16(kd + TILE_B + swz(kr, c), p.vc + row * 128 + 16 * c, ok);
      }
    }
    cp_commit();
  };
#pragma unroll
  for (int k = 0; k < STAGES - 1; k++) issue_row(k, pt0[k]);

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
  const uint32_t vtbh = vtb0 + kh * 2 * TILE_B;
  uint32_t pa[4][4];  // P (f16 A fragments); read by the in-flight PV until the next wait
#pragma unroll
  for (int i = 0; i < 4; i++) pa[i][0] = pa[i][1] = pa[i][2] = pa[i][3] = 0u;

#pragma unroll 1
  for (int k = 0; k < nt_; k++) {
    cp_wait<STAGES - 2>();  // this thread's copies of tile k (and q) landed
    fence_async_smem();     // ... and are visible to the async proxy (wgmma)
    __syncthreads();        // everyone's copies of tile k; everyone is done with tile k - 1 (its slot, V^T)
    issue_row(k + STAGES - 1, pt_a);  // into the slot of tile k - 1
    pt_a = pt_b;
    pt_b = pte(k + STAGES + 1);
    const uint32_t kb = sb + (k % STAGES) * 2 * TILE_B, vb = kb + TILE_B;
    const uint32_t vtb = vtbh + (k & 1) * TILE_B;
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
    {
      const int i128 = tid & 127, kp = i128 & 31, dg = i128 >> 5;
      const int ka = 2 * kp, kb2 = 2 * kp + 1;
      const uint4 va = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(ka, 4 * kh + dg));
      const uint4 vv = *reinterpret_cast<const uint4*>(sm + (vb - sb) + swz(kb2, 4 * kh + dg));
      const uint32_t wa[4] = {va.x, va.y, va.z, va.w}, wb[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
      for (int q = 0; q < 4; q++) {
        uint32_t al, ah, bl, bh;  // dims 4q, 4q+1 (lo) and 4q+2, 4q+3 (hi) of keys ka / kb2
        cvt_e4m3x4(wa[q], al, ah);
        cvt_e4m3x4(wb[q], bl, bh);
        const int d = 16 * dg + 4 * q;
        const uint32_t base = (vtb - sb);
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const uint32_t x = e < 2 ? al : ah, y = e < 2 ? bl : bh;
          const uint32_t pr = (e & 1) ? prmt(x, y, 0x7632) : prmt(x, y, 0x5410);
          const int row = d + e;
          *reinterpret_cast<uint32_t*>(sm + base + row * 128 + ((((kp >> 2)) ^ (row & 7)) << 4) + 4 * (kp & 3)) = pr;
        }
      }
    }
    fence_async_smem();  // V^T writes -> async proxy
    bar_wg(1 + kh);      // the warpgroup's V^T is complete
#ifndef WV_EMU
    wg_wait0();  // QK of this tile and the PV of the previous one
    fence_regs(s);
    fence_regs(o);
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int e = 0; e < 4; e++) asm volatile("" : "+r"(pa[i][e])::"memory");
#else
    emu_qk(s, qb, kb, 64 * kh, w4, lane, false);
    emu_qk(s, qb, kb, 64 * kh + 32, w4, lane, true);
#endif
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
    const float nb0 = POFF - mu0, nb1 = POFF - mu1;
#pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      const float p0 = ex2(fmaf(s[4 * nt], sc, nb0)), p1 = ex2(fmaf(s[4 * nt + 1], sc, nb0));
      const float p2 = ex2(fmaf(s[4 * nt + 2], sc, nb1)), p3 = ex2(fmaf(s[4 * nt + 3], sc, nb1));
      l0 += p0 + p1;
      l1 += p2 + p3;
      pa[nt >> 1][(nt & 1) * 2 + 0] = pack_h2(p0, p1);
      pa[nt >> 1][(nt & 1) * 2 + 1] = pack_h2(p2, p3);
    }
#ifndef WV_EMU
    fence_regs(o);
    wg_fence();
#pragma unroll
    for (int ks = 0; ks < 4; ks++) wg_pv(o, pa[ks], desc_sw128(vtb + 32 * ks));
    wg_commit();
#else
#pragma unroll
    for (int ks = 0; ks < 4; ks++) emu_pv(o, pa[ks], vtb, ks, lane);
#endif
  }
#ifndef WV_EMU
  wg_wait0();  // the last tile's PV
  fence_regs(o);
#endif
  cp_wait<0>();
  // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const size_t slot0 = (size_t)(b * p.nsplit + sp) * 128;
  const float i0v = l0 > 0.f ? __frcp_rn(l0) : 0.f, i1v = l1 > 0.f ? __frcp_rn(l1) : 0.f;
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
      *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) =
          make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
    if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF : WNEG_INF;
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

}  // namespace wv

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// ring of STAGES {K, V} tiles + V^T (2 kv heads x 2 buffers) + Q tile + 1 KB for the 1024-byte alignment of the base
constexpr int WV_SMEM = wv::STAGES * 2 * wv::TILE_B + 4 * wv::TILE_B + 8192 + 1024;

// One verify call: main kernel + merge (PDL); returns out [B, L, 1024] bf16.
//   kc / vc   [rows, 2, 64] (any leading shape) 1-byte (E4M3) contiguous cache, one 128-byte row per token holding both
//             kv heads; the new tokens' rows are written by the kernel (K normalised/RoPE'd/quantised, V quantised)
//   pt        [B, stride_pt] int32 page table (unit column stride; entries are pages of `page` tokens)
//   seq       [B] int32 cached tokens per request (the L block tokens follow at positions seq .. seq + L - 1)
//   loc       [B * L] int64 cache row (page * page_size + offset) of each new token
//   qkv       [B * L, D >= 2304] bf16 fused projection output per token: q (16 x 64) | k (2 x 64) | v (2 x 64) | gate
//             (16 x 64, column 20 * 64); unit column stride, row stride a multiple of 8 elements, 16-byte aligned
//   ksc / vsc fp32 cache scales (one element each)
//   invf      [32] fp32 RoPE inverse frequencies 1 / theta^(2i / 64) (interleaved pairs), or None = no RoPE
//             (full layers)
//   B, L      requests, block tokens per request (1..8)
//   page      page size in tokens (power of two)
//   nsplit    CTAs per request (1..192); the key tiles of a request are cut into nsplit contiguous ranges
//   window    0 = full attention; else token j attends [max(seq + j - (window - 1), 0), seq + j]
//   sm_log2   sm_scale * qk_scale_factor * log2(e) (the 5.473 q-scale; q8 is the E4M3-rounded unscaled RMSNorm(q))
//   eps       RMSNorm epsilon
// Allocates the split workspaces ws [B * nsplit, 128, 64] / wsl [B * nsplit, 128] fp32 (row = block token * 16 +
// q head) and the output; both kernels run on the current stream.
at::Tensor wv_forward(at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc, at::Tensor qkv,
                      at::Tensor ksc, at::Tensor vsc, c10::optional<at::Tensor> invf, int64_t B, int64_t L,
                      int64_t page, int64_t nsplit, int64_t window, double sm_log2, double eps) {
  TORCH_CHECK(B >= 1 && L >= 1 && L <= 8, "wv: need B >= 1 and 1 <= q_len <= 8");
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv::MG_MAXP, "wv: nsplit out of range (1..192)");
  TORCH_CHECK(window >= 0, "wv: window must be >= 0 (0 = full attention)");
  TORCH_CHECK(kc.is_cuda() && vc.is_cuda() && pt.is_cuda() && seq.is_cuda() && loc.is_cuda() && qkv.is_cuda() &&
                  ksc.is_cuda() && vsc.is_cuda(),
              "wv: all tensors must be CUDA tensors");
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(0) == B * L && qkv.size(1) >= 2304 &&
                  qkv.stride(1) == 1 && qkv.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0,
              "wv: qkv must be [B*L, >= 2304] bf16, unit column stride, row stride a multiple of 8, 16-byte aligned");
  TORCH_CHECK(kc.element_size() == 1 && vc.element_size() == 1 && kc.is_contiguous() && vc.is_contiguous() &&
                  kc.dim() >= 2 && vc.dim() >= 2 && kc.size(-1) * kc.size(-2) == 128 &&
                  vc.size(-1) * vc.size(-2) == 128 && reinterpret_cast<uintptr_t>(kc.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(vc.data_ptr()) % 16 == 0,
              "wv: K/V cache rows must be 128 contiguous bytes (2 kv heads x 64 E4M3), 16-byte aligned");
  TORCH_CHECK(pt.scalar_type() == at::kInt && pt.dim() == 2 && pt.size(0) == B && pt.stride(1) == 1,
              "wv: page table must be [B, stride_pt] int32 with a unit column stride");
  TORCH_CHECK(seq.scalar_type() == at::kInt && seq.numel() == B, "wv: seq must be [B] int32");
  TORCH_CHECK(loc.scalar_type() == at::kLong && loc.is_contiguous() && loc.numel() == B * L,
              "wv: loc must be [B*L] int64");
  TORCH_CHECK(ksc.scalar_type() == at::kFloat && vsc.scalar_type() == at::kFloat && ksc.numel() >= 1 &&
                  vsc.numel() >= 1,
              "wv: cache scales must be fp32");
  if (invf.has_value())
    TORCH_CHECK(invf->is_cuda() && invf->scalar_type() == at::kFloat && invf->is_contiguous() && invf->numel() >= 32 &&
                    reinterpret_cast<uintptr_t>(invf->data_ptr()) % 16 == 0,
                "wv: invf must be a contiguous fp32 [32] CUDA tensor (or None)");
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK(page >= 1 && (1LL << lg) == page, "wv: page size must be a power of two");
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(wv::wv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, WV_SMEM));
    attr = true;
  }
  auto f32 = qkv.options().dtype(at::kFloat);
  at::Tensor ws = at::empty({B * nsplit * 128 * 64}, f32), wsl = at::empty({B * nsplit * 128}, f32);
  at::Tensor out = at::empty({B, L, 1024}, qkv.options().dtype(at::kBFloat16));
  wv::Params p;
  p.reserved_a = nullptr;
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
  p.stride_pt = (int)pt.stride(0);
  p.page_lg = lg;
  p.nsplit = (int)nsplit;
  p.stride_tok = (int)qkv.stride(0);
  p.window = (int)window;
  p.invf = invf.has_value() ? reinterpret_cast<const float*>(invf->data_ptr()) : nullptr;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 grid((unsigned)nsplit, (unsigned)B);
  wv::wv_kernel<<<grid, 256, WV_SMEM, stream>>>(p);
  C10_CUDA_CHECK(cudaGetLastError());
  // merge: launched right behind the main kernel with programmatic dependent launch (nothing may come in between)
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
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wv::wv_merge, p));
  return out;
}
