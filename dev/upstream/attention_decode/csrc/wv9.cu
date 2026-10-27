// wv9.cu -- warp-specialised FP8 attention for speculative-decoding VERIFY blocks (q_len 2..8) over a paged FP8
// E4M3 KV cache, sm_90a (Hopper). Hq = 16, Hkv = 2, head_dim 64 (TP8 of the Muse Spark layout).
//
// WHAT IT COMPUTES
//   For B requests x L <= 8 block tokens x 16 query heads: causal attention of the block's tokens over the cached
//   keys/values of their request plus the block itself (the block's new K/V rows are already in the cache -- the
//   pre-kernel in pre_r.py stored them), then the model's output stage RMSNorm(o * v_scale) * sigmoid(gate) -> bf16.
//     token j of request b attends keys [lo_j, seq_b + j];  lo_j = 0 (full layer) or seq_b + j - (window - 1).
//   Inputs: q8 = RMSNorm(q) [+ RoPE] rounded to E4M3, [B*L][16][64] (the 5.473 q-scale and 1/8 live in sm_log2);
//   kc/vc = the fp8 cache [rows][128 B]: ONE 128-byte row holds BOTH kv heads of a token, so a token is one K row and
//   one V row, and every cached byte is read exactly once for both heads. pt = page table [B][stride_pt] (page size
//   2^page_lg; -1 = unused), seq = cached tokens per request, qkv = the fused projection output (gate at column
//   20 * 64), ksc/vsc = the cache scales (key = e4m3 * ksc).
//
// WHY IT IS FAST
//   The attention is HBM-bound (K/V bytes) but the verify block makes it also math-heavy enough that a plain
//   mma.sync kernel stalls on the exponentials. One CTA per SM streams the cache through a cp.async + mbarrier
//   ring while two consumer warpgroups run FP8 wgmma and the softmax of the previous tile concurrently (FA3's
//   intra-warpgroup overlap); V is transposed to V^T in shared memory by dedicated warps because the FP8 wgmma
//   needs the V operand K-major (ldmatrix.trans moves 16-bit elements only on sm_90). Roles are balanced at
//   about 2.4-2.5k cycles per 128-key tile (loader / transposer / consumers), so no single role is the bottleneck.
//
// CTA = (split, request); 384 threads (3 warpgroups), 1 CTA per SM (smem 157-215 KB, 168 registers/thread):
//   WG0 warp 0 and warp 3  LOADERS (lw 0 and 1). The page-table entries of tile k+2 are loaded (coalesced) while tile k
//                          is issued; per key row one shuffle broadcasts the page entry; K and V rows (128 B) are
//                          copied with cp.async 16 B (a warp instruction covers 4 whole rows), zero-filled past the end
//                          of the request (src-size 0) so garbage rows are 0, never NaN; then
//                          cp.async.mbarrier.arrive.noinc on landed[s] (completes when this thread's copies landed).
//   WG0 warp 1 and warp 2  TRANSPOSERS. Wait landed[s]; convert V raw [BN keys][128 B] into fp8 V^T per kv head
//                          [64 dims][BN keys] (byte transpose with prmt, keys permuted into the wgmma A-fragment order
//                          of the PV step); fence.proxy.async; arrive full[s] and empty[s] (one arrival per thread).
//   WG1, WG2               CONSUMERS: kv head kh = wg - 1, M = 64 rows (8 tokens x the 8 q heads of the group).
//                          S = Q K^T   wgmma m64nBNk32 e4m3 (SS, 2 k-steps over the 64 head dims)
//                          online softmax in FP32 (exp2), P -> E4M3 (P = 2^(s - m + 8) <= 256 < 448; the 2^8 cancels in
//                          o / l; l is the sum of the UNROUNDED fp32 P), O += P V   wgmma m64n64k32 e4m3 (RS: P from
//                          registers, V^T from smem), BN / 32 k-steps.
//   MODE 0 SYNC: QK -> wait -> softmax -> PV -> wait -> release.
//   MODE 1 OVL (FA3 IntraWGOverlap): QK(k) and PV(k-1) are issued together; wait<1> retires QK(k); softmax(k) runs
//                          while PV(k-1) executes; wait<0>; release(k-1); rescale O; pack P(k).
//   Register split from the 168 of the launch bound: producers setmaxnreg.dec to 56 (TU: 64), consumers .inc to 224
//   (TU: 216): 56 * 128 + 224 * 256 = 64,512 = 168 * 384 (TU: 64 * 128 + 216 * 256 = 63,488 <= 64,512).
//
// BARRIER PROTOCOL (stage s = tile k % ST, phase parity (k / ST) & 1; one barrier triple per stage)
//   landed[s]  init 64  = 2 loader warps x 32 lanes: each lane's cp.async.mbarrier.arrive.noinc after ITS 16-byte copies
//                       of the tile (K and V; the Q tile's copies precede tile 0's arrive).  waiters: 64 transposer threads.
//   full[s]    init 64  = 64 transposer threads, after their V^T stores + fence.proxy.async. waiters: the 256 consumer
//                       threads, then fence.proxy.async (generic-proxy cp.async/STS writes -> async-proxy wgmma reads).
//   empty[s]   init 320 = 256 consumer threads (once per tile, after the wgmma.wait_group that retired the tile's PV)
//                       + 64 transposer threads (after their reads of V raw).  waiter: loader lane, for k >= ST.
//   qempty[i]  init 256 (TU only) = all consumer threads, once per segment, after the segment's partial was written.
//   Parity cannot alias: landed(s) round r+1 needs empty(s) round r, which needs the transposers' arrival after their
//   landed(s) round-r wait; full(s) round r+1 needs landed round r+1; empty round r+1 needs full round r+1. So no
//   barrier runs a phase ahead of any waiter and the 1-bit parity is sufficient for any ST.
//   WAR: K/Vraw[s] are refilled only after empty(s); V^T[s] is rewritten only after landed(s) of the next round, i.e.
//   after that same empty(s), so no consumer still reads V^T[s].
//   Deadlock freedom: the OVL consumer holds at most stages k-1 and k; the loader needs k-ST released: ST >= 2.
//
// SPLITS (the key range of a request is cut over several CTAs; partials = normalised o and base-2 lse per row)
//   static: grid (nsplit, B); CTA sp of request b takes tiles [sp * ntile / nsplit, (sp + 1) * ntile / nsplit).
//   TU (token-uniform, B <= 32): the tiles of ALL requests concatenated (T in total) are cut into G = nsplit equal
//     ranges, CTA c takes [c T / G, (c + 1) T / G) -- possibly parts of several requests ("segments"). A request's
//     partials are slots off_b .. off_b + n_b - 1; tu_scan() (one warp, lane = request: shuffle scans over the
//     fresh lengths) computes the slot ranges, and merge_tu recomputes the SAME ranges from the same inputs.
//     Fixes the load imbalance of a static split when request lengths are skewed (mixed batches), at no cost for
//     equal lengths.  An empty CTA strictly inside a request's CTA range still writes an empty partial (l = 0,
//     lse = -inf), so the request's slot range has no hole.
//   Empty splits (nt = 0): no loads/waits/arrivals; the consumers write o = 0, lse = -inf (merge weight 0).
//
// MERGE (this file: wv_merge for static splits with up to 192 partials; wv9_merge.cuh: merge_t / merge_tu, one warp
//   per output row, one wave) is launched right behind the main kernel on the same stream with programmatic
//   dependent launch (PDL):
//   * wv9_kernel executes griddepcontrol.launch_dependents right after its mbarrier init (and, for TU, the segment
//     table), so the merge CTAs can be scheduled early; the merge reads only INPUTS (gate row, v_scale, seq) before griddepcontrol.wait and the
//     partials ws/wsl (ld.global.cg, asm volatile: not hoistable above the wait) only after it.
//   * wv9_kernel itself is launched with <<<>>> (stream order after the pre-kernel). It must never be PDL-launched, and
//     nothing may be enqueued between the main kernel and its merge (wv9_forward() below launches both).
//
// SHIPPED CONFIGURATIONS (config id: BN, ST, MODE, split)            used for (see routing.py)
//   0  BN  64, ST 6, OVL,  static  (smem 156,840 B)                  full verify B1 (nsplit 132); sliding verify B16-40
//   1  BN 128, ST 4, SYNC, static  (smem 205,944 B)                  full verify B2-4 (nsplit 128 / B)
//   2  BN 128, ST 4, OVL,  TU      (smem 214,792 B)                  full verify B5-32 (G = 132 CTAs)
//
// INVARIANTS (keep in any edit; each was checked in review, see README.md)
//   (a) wv9_kernel is never PDL-launched; the merge kernels read only inputs before griddepcontrol.wait; no work is
//       enqueued between wv9_kernel and its merge.
//   (b) The 168-register launch bound (__launch_bounds__(384, 1)) is what makes setmaxnreg 56/224 (TU 64/216) legal.
//   (c) OVL needs ST >= 2 (static_assert).
//   (d) Every consumer thread and every transposer thread arrives on empty[s] exactly once per tile (init 320), and
//       every consumer thread on qempty exactly once per segment (init 256): no early exit, no elected single arrive.
//   (e) merge_tu must use the BN the main kernel was compiled with and the same G, seq, window and L (wv9_forward()
//       passes them from one place).
//   (f) TU: partials <= G + B slots (nslot = G + B), TU_MAXSEG = 32 segments per CTA needs B <= 32.
//   (g) Q and the K/V/V^T tiles are 1024-byte aligned (128 B swizzle); descriptors: SW128, K-major, SBO 1024, +32 B per k-step.
//
// BUILD SWITCHES
//   WV_EMU        (local testing on sm_90+ parts that are not sm_90a, e.g. an RTX 50-series card): the same roles, mbarriers,
//                 cp.async ring and smem layouts, but mma.sync instead of wgmma and no setmaxnreg; fewer stages (99 KB
//                 smem). Never used on sm_90a. (It needs griddepcontrol / fence.proxy.async, so it does not build below sm_90.)
//   WV9_SYNC_LOAD (sanitizer builds only): synchronous 16-byte copies + a plain mbarrier arrive, so racecheck can follow
//                 the ordering (it does not follow cp.async.mbarrier.arrive completion across threads).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define WDEV __device__ __forceinline__
#define WNEG_INF (-__int_as_float(0x7f800000))

namespace wv9 {

// Kernel parameter block. The four `reserved_*` members belonged to diagnostics that this file no longer contains
// (in-kernel prologue / profiling / TU merge). They are kept ONLY so that the block has the byte layout of the
// H200-validated build: ptxas schedules the kernels' prologue differently when the struct shrinks (checked with
// tools/sass_compare.py: with this layout the SASS of all three main kernels is byte-identical to the validated
// binary, without it it is not). They are never read.
struct Params {
  const uint8_t* q8;         // [B*L][16][64] fp8 (pre-kernel)
  uint8_t* kc;               // [rows][128] fp8
  uint8_t* vc;
  const void* reserved_a;    // (unused)
  const void* reserved_b;    // (unused)
  const int* pt;             // [B][stride_pt]
  const int* seq;            // [B] cached tokens (the L new ones follow)
  const __nv_bfloat16* qkv;  // [B*L][stride_tok] (gate for the merge)
  const float* ksc;
  const float* vsc;
  __nv_bfloat16* out;        // [B*L][1024]
  float* ws;                 // [nslot][128][64]
  float* wsl;                // [nslot][128]
  int L, stride_pt, page_lg, nsplit, stride_tok;
  int window;                // 0 = full layer; else token j attends [max(seq + j - (window - 1), 0), seq + j]
  int B;                     // requests
  int reserved_c;            // (unused)
  float sm_log2, eps;
  void* reserved_d;          // (unused)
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
// 128B swizzle: 16-byte chunk c of 128-byte row r (tile base 1024-aligned)
WDEV uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
WDEV float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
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

// Shared-memory map (1024-byte aligned base; every tile is [rows][128 B] with the 128-byte swizzle, see swz()):
//   per stage s: K [BN] | V raw [BN] | V^T [2 kv heads][64 dims][BN keys]   (3 * TB bytes)
//   then the Q tile(s) [64 rows][128 B] (TU: 2 slots, one per in-flight segment), the mbarriers
//   landed[ST] full[ST] empty[ST] qfull qempty[2], and for TU the segment table.
template <int BN, int ST, bool TU>
struct Lay {
  static constexpr int TB = BN * 128;                    // one [BN][128 B] tile
  static constexpr int SB = 3 * TB;                      // K, V raw, V^T
  static constexpr int QOFF = ST * SB;                   // Q [64][128 B] (TU: 2 slots)
  static constexpr int BOFF = QOFF + (TU ? 16384 : 8192);  // barriers: landed[ST], full[ST], empty[ST], qfull, qempty[2]
  static constexpr int SOFF = BOFF + 24 * ST + 24;       // TU segment table: [TU_MAXSEG][5] ints + count
  static constexpr int BYTES = SOFF + (TU ? 4 * (5 * TU_MAXSEG + 4) : 0) + 1024;  // + alignment slack
};

// BN: keys per tile; ST: ring stages; MODE: 0 SYNC / 1 OVL; TU: token-uniform split (see the header)
template <int BN, int ST, int MODE, bool TU>
__global__ void __launch_bounds__(384, 1) wv9_kernel(const Params p) {
  constexpr int NLD = 2;  // loader warps (WG0 warps 0 and 3)
  constexpr int NTR = 2;  // transposer warps (WG0 warps 1 and 2)
  static_assert(BN == 64 || BN == 128, "BN");
  static_assert(MODE == 0 || ST >= 2, "OVL holds two stages (PV of k-1 and QK of k): needs ST >= 2");
  using LY = Lay<BN, ST, TU>;
  constexpr int TB = LY::TB, SB = LY::SB;
  extern __shared__ __align__(1024) uint8_t smraw[];
  uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
  const uint32_t sb = smem_u32(sm);
  const uint32_t qb = sb + LY::QOFF, bar = sb + LY::BOFF;
  auto landed = [&](int s) { return bar + 8 * s; };
  auto fullb = [&](int s) { return bar + 8 * (ST + s); };
  auto emptyb = [&](int s) { return bar + 8 * (2 * ST + s); };
  const uint32_t qfull = bar + 24 * ST;  // unused (formerly the in-kernel q-prologue barrier); slot and init kept, see Params
  auto qemptyb = [&](int i) { return bar + 24 * ST + 8 + 8 * i; };
  int* segt = reinterpret_cast<int*>(sm + LY::SOFF);  // TU: [TU_MAXSEG][5] = b, t_lo, nt, seq, slot; [5 TU_MAXSEG] = count
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2;
  const int sp = blockIdx.x, b = blockIdx.y, L = p.L;
  if (tid == 0) {
    for (int s = 0; s < ST; s++) {
      mb_init(landed(s), 32 * NLD);
      mb_init(fullb(s), 32 * NTR);
      mb_init(emptyb(s), 256 + 32 * NTR);  // per-thread arrivals (as CUTLASS PipelineAsync): consumers + transposers
    }
    mb_init(qfull, 96);
    mb_init(qemptyb(0), 256);
    mb_init(qemptyb(1), 256);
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
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // the merge kernel may launch now (it waits for our stores)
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
    const int lw = warp == 0 ? 0 : (warp == 3 ? 1 : -1);  // loader index (-1: not a loader)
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
          v[j] = (tv && e < RPW && idx < g.seq + L) ? __ldg(ptr + (idx >> lg)) : -1;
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
      if (!TU) issue_q(b, 0);
      int va[NE], vb[NE], vc[NE];
      int ci = 0, ct = 0, ai = 0, at = 0;
      ptload(ai, at, va);
      advance(ai, at);
      ptload(ai, at, vb);
      advance(ai, at);
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        ptload(ai, at, vc);
        advance(ai, at);
        const int s = k % ST;
        if (k >= ST) mb_wait(emptyb(s), ((k / ST) - 1) & 1);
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
              const uint32_t dst = d0 + 512 * NLD * i + xl;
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
      }
      cp_wait_all();
    } else if (warp == 1 || warp == 2) {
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
#pragma unroll 1
      for (int k = 0; k < ntall; k++) {
        const int s = k % ST;
        mb_wait(landed(s), (k / ST) & 1);
        // V raw [BN][128 B] -> V^T per kv head [64 dims][BN keys], fp8 byte transpose (prmt), keys permuted into the
        // wgmma A-fragment order of the PV step (so the P registers need no shuffle); 2 transposer warps split the units
        const uint32_t vr = sb + s * SB + TB, vtt = vr + TB;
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
        mb_arrive(fullb(s));
        mb_arrive(emptyb(s));  // this thread's reads of V raw [s] are done
      }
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

  // k: the segment's local tile; kf0 + k: the flat tile (ring stage / phase)
  auto wait_full = [&](int k) {
    k += kf0;
    const int st_ = k % ST;
    mb_wait(fullb(st_), (k / ST) & 1);
    fence_async_smem();
  };
  auto release = [&](int k) { mb_arrive(emptyb((kf0 + k) % ST)); };  // per thread, after its reads of stage k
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
    const uint32_t vth = sb + ((kf0 + k) % ST) * SB + 2 * TB + (BN == 128 ? kh * 8192 : 0);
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
  auto softmax = [&](int k, float& al0, float& al1) {
    const int i0 = lo + (t_lo + k) * BN;
    if (i0 + BN - 1 > seq || i0 < lomax) {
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
      s[4 * nt] = ex2(fmaf(s[4 * nt], sc, nb0));
      s[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], sc, nb0));
      s[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], sc, nb1));
      s[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], sc, nb1));
      ls0 += s[4 * nt] + s[4 * nt + 1];
      ls1 += s[4 * nt + 2] + s[4 * nt + 3];
    }
    l0 = l0 * al0 + ls0;
    l1 = l1 * al1 + ls1;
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
    if constexpr (MODE == 0) {
#pragma unroll 1
      for (int k = 0; k < nt_s; k++) {
        wait_full(k);
        qk_issue(k);
#ifndef WV_EMU
        wg_wait<0>();
        fence_regs(s);
#endif
        float al0, al1;
        softmax(k, al0, al1);
        rescale(al0, al1);
        pack();
        pv_issue(k);
#ifndef WV_EMU
        wg_wait<0>();
        fence_regs(o);
        fence_pa(pa);
#endif
        release(k);
      }
    } else {
      // OVL: FA3 IntraWGOverlap. prologue: tile 0's QK + softmax; loop: QK(k), PV(k-1) in flight, wait<1>,
      // softmax(k), wait<0>, release k-1, rescale O by k's factors, pack P(k); epilogue: PV(n-1)
      if (nt_s > 0) {
        wait_full(0);
        qk_issue(0);
#ifndef WV_EMU
        wg_wait<0>();
        fence_regs(s);
#endif
        float al0, al1;
        softmax(0, al0, al1);
        pack();
#pragma unroll 1
        for (int k = 1; k < nt_s; k++) {
          wait_full(k);
          qk_issue(k);
          pv_issue(k - 1);
#ifndef WV_EMU
          wg_wait<1>();
          fence_regs(s);
#endif
          softmax(k, al0, al1);
#ifndef WV_EMU
          wg_wait<0>();
          fence_regs(o);
          fence_pa(pa);
#endif
          release(k - 1);
          rescale(al0, al1);
          pack();
        }
        pv_issue(nt_s - 1);
#ifndef WV_EMU
        wg_wait<0>();
        fence_regs(o);
        fence_pa(pa);
#endif
        release(nt_s - 1);
      }
    }
    // ---- partial of this split: rows j0*16 + kh*8 + g (o[4nt], o[4nt+1]) and j1*16 + ... (o[4nt+2..3])
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const size_t slot0 = (size_t)gs.slot * 128;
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
        *reinterpret_cast<float2*>(p.ws + r * 64 + 8 * nt + 2 * t) = make_float2(o[4 * nt + 2] * i1v, o[4 * nt + 3] * i1v);
      if (t == 0) p.wsl[r] = l1 > 0.f ? m1 + __log2f(l1) - POFF : WNEG_INF;
    }
    if (TU) mb_arrive(qemptyb(sgi & 1));  // the q slot of this segment is free (its last QK completed)
    kf0 += nt_s;
  }  // segments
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

// Static-split merge + RMSNorm(o * v_scale) x sigmoid(gate) -> bf16; grid B * L * 16 (one CTA per row), 256 threads,
// <= 32 * MG_MAXP = 192 partials per request. Used for the long static splits (full verify B1-4: 132 / 64 / 42 / 32
// splits); the short ones (<= 8 splits) use merge_t (wv9_merge.cuh), TU uses merge_tu.
// PDL contract: only inputs (gate row of qkv, v_scale) before griddepcontrol.wait; ws / wsl (wv9_kernel's outputs) only
// after it, by ld.global.cg asm volatile (not hoistable above the wait).
constexpr int MG_MAXP = 6;
__global__ void __launch_bounds__(256) wv_merge(const Params p) {
  __shared__ float red[32][8][10];
  const int tid = threadIdx.x, pg = tid >> 3, c8 = tid & 7;
  const int L = p.L, h = blockIdx.x & 15, bj = blockIdx.x >> 4, b = bj / L, j = bj - b * L;
  const int row = j * 16 + h;
  const int ncl = p.nsplit;
  const size_t base = (size_t)b * ncl * 128 + row;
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

}  // namespace wv9

#include "wv9_merge.cuh"

// ------------------------------------------------------------------------------------------------ host
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

// The three shipped main-kernel configurations (see the header). The emulation build (WV_EMU, 99 KB smem parts) has
// fewer stages and runs BN128-OVL as BN64.
template <int BN_, int ST_, int MODE_, bool TU_>
struct Cfg {
  static constexpr int bn = BN_, st = ST_, mode = MODE_;
  static constexpr bool tu = TU_;
};
#ifndef WV_EMU
using Cfg0 = Cfg<64, 6, 1, false>;   // BN64  ST6 OVL  static
using Cfg1 = Cfg<128, 4, 0, false>;  // BN128 ST4 SYNC static
using Cfg2 = Cfg<128, 4, 1, true>;   // BN128 ST4 OVL  TU
#else
using Cfg0 = Cfg<64, 3, 1, false>;
using Cfg1 = Cfg<128, 1, 0, false>;
using Cfg2 = Cfg<64, 3, 1, true>;
#endif

// launches the main kernel; returns the TU tile size the merge must use (0 = static split)
template <class C>
static int wv9_run(const wv9::Params& p, int64_t nsplit, int64_t B, cudaStream_t stream) {
  constexpr int SM = wv9::Lay<C::bn, C::st, C::tu>::BYTES;
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(wv9::wv9_kernel<C::bn, C::st, C::mode, C::tu>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, SM));
    attr = true;
  }
  const dim3 grid((unsigned)nsplit, (unsigned)(C::tu ? 1 : B));  // TU: nsplit = CTAs in total
  wv9::wv9_kernel<C::bn, C::st, C::mode, C::tu><<<grid, 384, SM, stream>>>(p);
  C10_CUDA_CHECK(cudaGetLastError());
  return C::tu ? C::bn : 0;
}

// One verify call after the pre-kernel: main kernel + merge (PDL); returns out [B, L, 1024] bf16.
//   qkv [B*L, D] bf16 (row stride qkv.stride(0)), q8 [B*L, 16, 64] e4m3, kc / vc [rows, 128] e4m3,
//   pt [B, stride_pt] i32, seq [B] i32 = cached tokens per request, ksc / vsc fp32 scalars,
//   sm_log2 = sm_scale * qk_scale_factor * log2(e).
//   cfg: 0 / 1 / 2 (see the header); nsplit: static = splits per request (1..192; <= 8 use merge_t, more wv_merge),
//   TU (cfg 2) = CTAs in total (G), batch <= 32.
at::Tensor wv9_forward(at::Tensor q8, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor qkv,
                       at::Tensor ksc, at::Tensor vsc, int64_t B, int64_t L, int64_t page, int64_t nsplit,
                       int64_t window, double sm_log2, double eps, int64_t cfg) {
  TORCH_CHECK(cfg >= 0 && cfg <= 2, "wv9: config id 0..2");
  TORCH_CHECK(L >= 1 && L <= 8 && B >= 1, "wv9: q_len 1..8");
  TORCH_CHECK(nsplit >= 1 && nsplit <= 32 * wv9::MG_MAXP, "wv9: nsplit 1..192");
  TORCH_CHECK(cfg != 2 || B <= wv9::TU_MAXSEG, "wv9 TU: batch <= 32");
  TORCH_CHECK(qkv.dim() == 2 && qkv.stride(1) == 1 && qkv.size(0) == B * L && qkv.size(1) >= 2304,
              "wv9: qkv must be [B*L, >= 2304] bf16 with a unit column stride");
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.size(-1) * kc.size(-2) == 128,
              "wv9: K/V cache rows must be 128 contiguous bytes (2 kv heads x 64)");
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "wv9: page size must be a power of two");
  const bool tu = cfg == 2;
  const int64_t nslot = tu ? nsplit + B : B * nsplit;  // TU: at most G + B partials
  auto f32 = qkv.options().dtype(at::kFloat);
  at::Tensor ws = at::empty({nslot * 128 * 64}, f32), wsl = at::empty({nslot * 128}, f32);
  at::Tensor out = at::empty({B, L, 1024}, qkv.options().dtype(at::kBFloat16));
  wv9::Params p;
  p.q8 = reinterpret_cast<const uint8_t*>(q8.data_ptr());
  p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
  p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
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
  p.B = (int)B;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.reserved_a = p.reserved_b = nullptr;
  p.reserved_c = 0;
  p.reserved_d = nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int tu_bn = 0;
  switch ((int)cfg) {
    case 0: tu_bn = wv9_run<Cfg0>(p, nsplit, B, stream); break;
    case 1: tu_bn = wv9_run<Cfg1>(p, nsplit, B, stream); break;
    default: tu_bn = wv9_run<Cfg2>(p, nsplit, B, stream); break;
  }
  // merge: launched right behind the main kernel with programmatic dependent launch (nothing may come in between)
  const bool warp_merge = tu_bn > 0 || nsplit <= wv9t::MT_MAXP;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = warp_merge ? dim3((unsigned)((B * L * 16 + 7) / 8), 1, 1) : dim3((unsigned)(B * L * 16), 1, 1);
  lc.blockDim = dim3(256, 1, 1);
  lc.dynamicSmemBytes = 0;
  lc.stream = stream;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  lc.attrs = at_;
  lc.numAttrs = 1;
  if (warp_merge) {
    wv9t::MParams mp;
    mp.ws = p.ws;
    mp.wsl = p.wsl;
    mp.qkv = p.qkv;
    mp.vsc = p.vsc;
    mp.out = p.out;
    mp.B = (int)B;
    mp.L = (int)L;
    mp.nsplit = (int)nsplit;
    mp.stride_tok = p.stride_tok;
    mp.eps = p.eps;
    mp.seq = p.seq;
    mp.window = p.window;
    mp.tu_bn = tu_bn;
    if (tu_bn > 0)
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, wv9t::merge_tu<8>, mp));
    else if (nsplit <= 4)
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, wv9t::merge_t<4>, mp));
    else
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, wv9t::merge_t<8>, mp));
  } else {
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, wv9::wv_merge, p));
  }
  return out;
}
