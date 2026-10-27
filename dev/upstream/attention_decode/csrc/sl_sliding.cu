// sl_sliding.cu -- one-launch decode / speculative-verify attention over a paged FP8 E4M3 KV cache, built on
// thread-block clusters (sm_90+): the whole step (q/k RMSNorm + RoPE, new K/V -> fp8 cache rows, windowed or full
// attention, merge of the splits, output RMSNorm * sigmoid(gate)) is ONE kernel launch, with no global workspace and
// no atomics. Full layers whose key range needs more CTAs than one cluster add a second, tiny merge kernel (see MERGE).
// Hq = 16, Hkv = 2, head_dim 64 (TP8 of the Muse Spark layout); q_len L = 1 (decode) or 2..8 (verify block, causal
// inside the block); page size any power of two. Only mma.sync is used (no wgmma / TMA), so it runs on any sm_90+ part.
//
// WHAT IT COMPUTES
//   Request b, block token j (position pos = seq_b + j), fused projection row qkv[b * L + j] (bf16) =
//   q (16 x 64) | k (2 x 64) | v (2 x 64) | gate (16 x 64)   (the gate starts at column 20 * 64):
//     q = RMSNorm(q), k = RMSNorm(k)      no weight; interleaved RoPE at pos on both (angle = fp32(pos * inv_freq), reduced
//                                         mod 2 pi in fp64, then the MUFU sin / cos). inv_freq == 0 on full layers: a
//                                         rotation by exactly 0, so the same code path serves both layer kinds
//     k, v -> fp8 E4M3 (k / k_scale, v / v_scale), stored to the cache row cache_loc[b * L + j]
//     o_j = softmax(q_j K^T * sm_scale * 5.473) V over the keys [max(pos - (window - 1), 0), pos]: the cached tokens and
//           the block's own new tokens 0..j. The new tokens are attended through the very bytes that are stored to the cache.
//     out = RMSNorm(o * v_scale) * sigmoid(gate) -> bf16 [B, L, 1024]
//   sm_scale * 5.473 * log2(e) is one factor (sm_log2); k_scale multiplies it, v_scale multiplies the merged o.
//   Precision: q stays f16 after the norm (finer than fp8); K / V e4m3 -> f16 is exact; QK and PV are f16 mma.sync with
//   fp32 accumulation; the softmax is fp32 (exp2, lazily rescaled), P is f16; partials and the merge are fp32.
//   The cache holds both kv heads of a token in ONE 128-byte row ([rows][128]: head 0 bytes 0..63, head 1 bytes 64..127),
//   so every cached byte is read exactly once for both heads. kc, vc = the K and V cache, pt = page table [B][stride_pt]
//   (page size 2^page_lg), seq = cached tokens per request (the L new ones follow), ksc / vsc = the cache scales.
//
// DESIGN
//   A sliding-window decode step reads only ~0.5 MB per request, far too little for one CTA, and a split kernel pays a
//   second launch plus a global-memory merge. Here a request is cut over the NS CTAs of one CLUSTER (grid (NS, B), cluster
//   dims (NS, 1, 1), NS = 1..16; clusters > 8 are non-portable): its keys (from the window start of token 0 to its
//   newest new token; index i <-> position lo + i) form ntile = ceil((ncached + L) / 32) tiles of 32 keys, and CTA s
//   takes tiles [s * ntile / NS, (s + 1) * ntile / NS). EVERY K/V tile of a CTA is issued at once with cp.async into shared
//   memory, so one DRAM round trip covers the whole window and the math then runs out of shared memory. The per-CTA
//   partials (normalised o and base-2 lse per (token, head) row) never leave the cluster: each CTA merges R / NS of
//   the R rows (R = 16 decode, 128 verify) over distributed shared memory (DSMEM) and writes the final bf16 output.
//   Full layers (window 0, ~80K keys) split the range over ncl clusters per request (grid (NS, B * ncl); the shipped
//   batch-1 route is 2 x 132 = 264 CTAs, two per SM on a 132-SM H200); each cluster merges its own CTAs and writes one
//   partial per row to a global workspace, and sl_merge (below) combines the ncl partials.
//
// CTA PHASES (NT = 32 * NW threads; 8 warps, or 16 for verify; tile k of a CTA = K at k * 8192, V at k * 8192 + 4096,
//   32 rows x 128 B each, 128-byte swizzle: 16-byte chunk c of row r at chunk c ^ (r & 7))
//   1. Loads that depend on nothing: the q rows (raw bf16, row j * 16 + h, 128 B) -> smem by cp.async (commit group 0);
//      the page-table entries of each warp's first 3 tiles (all issued before any cp.async: one DRAM round trip, not one
//      per tile); the new tokens' raw k / v and cache_loc (warp j = token j, lane = (which = k0 k1 v0 v1) x 8 lanes of 8
//      elements); the gate rows this CTA will merge (ncl == 1). With push != 0 thread 0 also initialises the mbarrier.
//   2. K/V issue: warp w issues tiles w, w + NW, ...; lane -> page-table entry -> row (shuffle); one 32-lane cp.async
//      instruction (16 B per lane) copies 4 whole 128-byte rows, K and V each, 8 such pairs per tile. Rows past the cached
//      keys (the L new tokens and the pad of the last tile) are zero-filled (src-size 0), so a garbage row is 0, never
//      NaN. One commit group (group 1).
//   3. New tokens, while the copies fly: warp j < L normalises / ropes / quantises its token; the one CTA whose tiles
//      contain the token's key index (nown) stores the fp8 bytes to the cache row, and later into its smem tile.
//   4. q: cp.async.wait_group 1, then RMSNorm + RoPE -> f16 in place; each thread rewrites exactly the 16 bytes it copied
//      itself, so no barrier is needed.
//   5. cp.async.wait_group 0; __syncthreads; new-token store into the smem tile; __syncthreads (see HAZARDS).
//   6. Attention. Warp = (kv head kh = (w >> 2) & 1, quarter wq = w & 3, half = w >> 3). The 16 rows of one m16n8k16 f16 MMA
//      are the 8 q heads of kh for token A (fragment rows 0..7) and token B (rows 8..15). Verify: A / B = tokens 2 wq /
//      2 wq + 1 (clamped to L - 1) and the warp walks every tile of the CTA (16 warps: half 0 / 1 take alternate tiles and
//      are merged in smem, half 0 keeps the result). Decode: A = B = token 0; quarter wq takes tiles wq, wq + 4, ... and
//      the 4 quarters of a kv head are merged in smem. Per tile: QK^T with K fragments by ldmatrix (e4m3 -> f16x2 cvt),
//      4 MMAs per 8 keys; softmax on the accumulator fragments (quad shuffles for the row max, ex2(s * sc - m), the
//      accumulators are rescaled only when some lane's max moved; P' = 2^(s - m + 8), the 2^8 cancels in o / l);
//      P -> f16 A fragments; PV with V fragments by 4-byte lds + prmt (byte transpose) + cvt, 8 MMAs per 16 keys.
//      Verify tiles that lie completely inside both rows' windows take the unmasked variant of tile().
//   7. Partials: row = j * 16 + h: o / l and lse = m + log2(l) - 8 (-inf if the row saw no key).
//   8. Merge over the cluster (below), then the output stage.
//
// MERGE (per row: M = max lse, w_k = 2^(lse_k - M), o = sum w_k o_k / sum w_k, scaled by v_scale in the last stage)
//   CTA s owns the rows [s * R / NS, (s + 1) * R / NS) of the cluster. Thread (row mr, c8 = tid & 7) merges the dims
//   4 c8 .. 4 c8 + 3 and 32 + 4 c8 .. 32 + 4 c8 + 3. Two ways to deliver the other CTAs' partials of those rows:
//   * pull (push == 0): every CTA stores its partials in its own smem (part [R][68] f32, plse [R]; the row stride 68
//     keeps the float4 reads conflict free), cluster_arrive (release) + cluster_wait (acquire), then each CTA reads the rows
//     it owns from all NS CTAs (mapa + ld.shared::cluster; one round trip) into a local staging area, and
//     arrives (relaxed, "done reading") before the local merge. The final cluster_wait keeps every CTA alive until
//     all peers are done reading its smem.
//   * push (push != 0, the decode routes at batch 16 / 32): every CTA st.async's its normalised rows straight into the
//     owner CTA's dedicated staging area (st.async ... mbarrier::complete_tx::bytes), the owner waits on its own mbarrier
//     (expected bytes = live rows x NS x 65 x 4, armed by thread 0 at kernel start). One cluster barrier phase guards the
//     mbarrier initialisation (arrive.relaxed at the start, wait right before the first push); the second phase is the
//     exit barrier. The staging does not alias any memory that is live while a peer may push into it (peers can push as
//     soon as they pass the phase-1 wait, while this CTA may still run its attention loop).
//   Full layers (ncl > 1): after the cluster merge (either way) each CTA writes its rows' partial (normalised o, lse) to
//   ws / wsl [(b * ncl + cl) * R + row] and returns after the final cluster_wait. sl_merge (grid B * L * 16, one CTA per row,
//   256 threads: 32 partial groups x 8 chunks) merges the ncl partials of a row, applies v_scale, RMSNorm, sigmoid(gate)
//   and stores bf16. It is launched right behind sl_kernel with programmatic dependent launch (PDL): sl_kernel executes
//   griddepcontrol.launch_dependents at its start, sl_merge reads only INPUTS (gate row, v_scale) before
//   griddepcontrol.wait and the partials (ld.global.cg, asm volatile: not hoistable above the wait) only after it. The
//   merge CTAs cannot starve the primary grid: they launch only after every sl_kernel CTA has executed the trigger or exited.
//
// SHARED MEMORY (dynamic, sized by the caller; qs_off and the total are launcher arguments, see sl_forward())
//   [0, qs_off)     K/V tiles, maxt * 8192 B (maxt = ceil(ntile / (NS * ncl)) tiles of the busiest CTA). Once the attention
//                   loop is done (all tiles dead; __syncthreads) the same bytes are reused, in this order:
//                     part [R][68] f32      this CTA's partial o rows (normalised)
//                     plse [R] f32          their base-2 lse
//                     scratch               16 warps: 8 x 36 x 32 f32 (half merge); decode: 8 warps x 8 rows x 66 f32 (quarter
//                                           merge); verify with 8 warps: none
//                     so [R + 16][64] f32 + sl_ [R + 16] f32   (pull only) the gathered (row, rank) pairs of the merge,
//                                           <= R + NS - 1 of them; with 16 warps it starts at the scratch (dead by then)
//   [qs_off, qs_off + R * 128)  q as f16 [R][64]
//   push only: [qs_off + R * 128, + (R + 16) * 65 * 4 + 16)  staging o [R + 16][64] f32 | lse [R + 16] f32 | mbarrier
//   Minimum qs_off = round_up(max(maxt * 8192, R * 68 * 4 + R * 4 + X), 1024) with stg = (push ? 0 : (R + 16) * 65 * 4) and
//   X = max(8 * 36 * 32 * 4, stg) for 16 warps, (decode ? 8 * 8 * 66 * 4 : 0) + stg for 8 warps. Minimum total = qs_off +
//   R * 128 (+ (R + 16) * 65 * 4 + 16 with push). sl_forward() checks both (qs_off against the page table's capacity); a
//   larger total only caps the CTAs per SM (the caller may pad on purpose).
//
// SHIPPED INSTANCES (kernel<VER, NW>: VER = verify, NW = warps)                       used for (muse_attn/routing.py)
//   sl_kernel<false, 8>   decode, 8 warps (128 regs)       sliding decode: batch 1 (NS 16, pull merge), 16 (NS 6, push), 32 (NS 7,
//                                                          push), other batches by routing.py's heuristic (NS 16 / 8 / 6 / 7, pull);
//                                                          full-layer decode, batch 1 (NS 2 x ncl 132 + sl_merge)
//   sl_kernel<true, 8>    verify, 8 warps (125 regs)       sliding verify, 2..8 requests (NS 16 for <= 4, 8 for 5..8) and the
//                                                          fallback for 17..40 when the WV9 kernel is unavailable (NS 6 / 7)
//   sl_kernel<true, 16>   verify, 16 warps (125 regs)      sliding verify, 9..16 requests (NS 6); 512 threads, one CTA per SM
//   sl_merge              merge of the ncl cluster partials (full layers, ncl > 1), 256 threads, 74 regs
//   The scored sliding verify shapes (batch 1 / 16 / 32) and the full-layer verify run on the WV kernels (wv9.cu); the
//   SL verify instances serve the nearby shapes. The verify variants also contain the push merge and the ncl > 1 path
//   (both were swept in review) although no shipped route selects them: push and ncl are runtime values of the kernel.
//
// HAZARDS AND INVARIANTS (each was found or checked in review, see README.md; keep in any edit)
//   (a) cp.async.wait_group is PER THREAD. The zero-fill of a new token's smem row is issued by another warp's cp.async,
//       so the owner's store must come after cp.async.wait_group 0 AND a __syncthreads (every thread's copies landed),
//       and a second __syncthreads must separate the store from the first read of the tile. Without the first barrier the
//       zero-fill can land after the store and silently drop the newest key / value (found by compute-sanitizer racecheck in review).
//   (b) Every thread of every CTA executes exactly two cluster barrier phases (arrive ... wait, arrive ... wait), the
//       barrier.cluster instructions are .aligned (warp-uniform control flow), and no thread leaves the kernel before its
//       final cluster_wait (the ncl > 1 early return comes after it): a CTA must outlive every peer access to its smem.
//   (c) sl_kernel is never PDL-launched; sl_merge reads only inputs before griddepcontrol.wait; nothing is enqueued
//       between the two kernels; sl_kernel's global writes are the cache rows and `out` (ncl == 1) or ws / wsl (ncl > 1).
//   (d) Shared memory sizing as above; the push staging must not alias the tile / partial region; the mbarrier needs 8-byte
//       alignment ((qs_off + R * 128 + (R + 16) * 65 * 4) is a multiple of 8).
//   (e) 1 <= NS <= 16, NS * ncl CTAs per request, ncl <= 32 * MG_MAXP = 192 (sl_merge holds 6 partials per thread), a
//       cluster that cannot be co-scheduled does not launch: ask sl_clusters() first (0 = cannot launch).
//   (f) qkv rows are read with 16-byte vector loads: base pointer and row stride 16-byte aligned. Page-table entries are
//       read only for cached keys (-1 padding is never dereferenced). The L new rows are never read back from the cache, so
//       cache_loc must not alias a cached row of any request of the batch (the kernel does not order its cache stores
//       against other CTAs' loads).
//
// BUILD SWITCHES: none.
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

// Kernel parameter block. `reserved_prof` belonged to a profiling build that this file no longer contains. It is kept
// ONLY so that the block has the byte layout (size 144) of the validated build: sl_merge takes (Params, int R), so
// removing the trailing member moves R and changes sl_merge's SASS (tools/sass_compare.py: the three sl_kernel
// instances stay byte-identical, sl_merge is then identical only after parameter normalisation). Never read.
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
  int stride_tok, stride_pt, page_lg, window, L, qs_off;  // page size = 1 << page_lg; window 1 << 30 = full attention
  float sm_log2, eps;
  float* ws;                 // ncl > 1 (full layers): per-cluster partials [B*ncl][R][64] (normalized o), lse [B*ncl][R]
  float* wsl;
  int ncl;                   // clusters per request (the key range is split over ncl * NS CTAs)
  int push;                  // decode: push partials to the row owners (st.async + mbarrier) instead of barrier + pull
  void* reserved_prof;       // (unused)
};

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
    for (int m = 0; m < 4; m++) {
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
//       (full layout and sizing: header, SHARED MEMORY)
// VER: verify block (L = 2..8, R = 128 partial rows) or decode (L = 1, R = 16); NW: 8 warps, or 16 (verify only).
// Launch bound: 16 warps ask for one CTA per SM (512 threads: at most 128 registers each); 8 warps leave it open.
template <bool VER, int NW>
__global__ void __launch_bounds__(NW * 32, NW == 16 ? 1 : 0) sl_kernel(const Params p) {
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
  // merge kernel (PDL) may start; sl_kernel itself is never PDL-launched
  if (ncl > 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int L = VER ? p.L : 1;
  uint8_t* qs = sm + p.qs_off;
  constexpr int PS = 68;                       // partial row stride (floats): conflict-free float4 reads
  float* part = reinterpret_cast<float*>(sm);  // [R][PS]
  float* plse = part + R * PS;                 // [R]

  // ---- loads that depend on nothing
  // push merge: staging [(R + 16) (row, rank) entries][64] + lse [R + 16] + mbarrier, after the q rows. Dedicated memory:
  // peers may push into it as soon as they pass the phase-1 cluster_wait, while this CTA still runs its attention loop.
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
    cluster_arrive_relaxed();  // phase 1: the mbarrier is initialized and armed (waited for right before the first push)
  }
  const int seq = __ldg(p.seq + b);
  const int c8 = tid & 7;
  const float4 iv = __ldg(reinterpret_cast<const float4*>(p.invf) + c8);
  const uint32_t sb = smem_u32(sm), qsb = sb + p.qs_off;
  // raw bf16 q rows (row j * 16 + h, 128 B) -> qs by cp.async (group 0); thread (row, chunk c8) of each pass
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
    nraw = *reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + nj) * p.stride_tok + 16 * 64 +
                                           (which >> 1) * 128 + (which & 1) * 64 + 8 * c8);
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
    graw0 = *reinterpret_cast<const uint2*>(gp);
    graw1 = *reinterpret_cast<const uint2*>(gp + 32);
  }
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);

  // ---- key range: indices i in [0, ntot) are positions lo + i; [0, ncached) from the cache, then the L new ones
  const int lo = max(seq - (p.window - 1), 0);
  const int ncached = seq - lo;
  const int ntot = ncached + L;
  const int ntile = (ntot + 31) >> 5;
  const int NSP = NS * ncl, sp = cl * NS + s;  // split sp of NSP over the request's tiles
  const int t_lo = (sp * ntile) / NSP, nt = ((sp + 1) * ntile) / NSP - t_lo;
  const int* ptr = p.pt + (size_t)b * p.stride_pt;
  // K/V tiles (group 1); rows past the cached keys are zero-filled (the new-token rows are written after the wait).
  // The page-table loads of a warp's first PTW tiles are all issued before any cp.async (one DRAM round trip, not
  // one per tile); tiles past NW * PTW (large CTAs) take the per-tile loop.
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
  // ---- q: RMSNorm, RoPE -> f16, in place (each thread rewrites the 16 bytes it copied)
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
  asm volatile("cp.async.wait_group 0;\n" ::);
  // cp.async.wait_group is PER THREAD: the zero-fill of a new token's smem row is issued by another warp, so every thread's
  // K/V tile writes (incl. zero-fills) must have landed before the owner stores the new token (else the zero-fill can land
  // after the store and drop the newest key / value). Do not remove, do not move the store above it.
  __syncthreads();
  if (nown) *reinterpret_cast<uint2*>(sm + nk * 8192 + (is_k ? 0 : 4096) + swz(ni & 31, ncol >> 4) + (ncol & 15)) = nw;
  __syncthreads();  // the new-token stores precede every warp's reads of the tiles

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
  // Partials: push = straight into the row owners' staging; pull = into our own part / plse (peers read them after the barrier)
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
  if (!push) {
    cluster_arrive();  // release: this CTA's partials (part / plse) are visible cluster-wide ...
    cluster_wait();    // ... acquire: every CTA's partial is in its smem
  }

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
    cluster_wait();  // second (exit) barrier phase: no early return before it, peers may still read this CTA's smem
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
  cluster_wait();  // exit barrier: nobody reads this CTA's smem any more (pull: every peer finished its DSMEM reads)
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
template <bool VER, int NW>
static cudaError_t sl_attr(int smem, int ns) {
  static int smem_set = 0;
  static bool np_set = false;
  auto k = sl::sl_kernel<VER, NW>;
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

static cudaLaunchConfig_t sl_cfg(int ns, int B, int smem, int nw, cudaStream_t stream, cudaLaunchAttribute* attr) {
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
  return cfg;
}

template <bool VER, int NW>
static void sl_go(const sl::Params& p, int ns, int B, int smem, cudaStream_t stream) {
  C10_CUDA_CHECK((sl_attr<VER, NW>(smem, ns)));
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, B, smem, NW, stream, attr);
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_kernel<VER, NW>, p));
}

template <bool VER, int NW>
static int sl_occ(int ns, int smem) {
  int n = 0;
  if (sl_attr<VER, NW>(smem, ns) != cudaSuccess) return 0;
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = sl_cfg(ns, 1, smem, NW, 0, attr);
  if (cudaOccupancyMaxActiveClusters(&n, sl::sl_kernel<VER, NW>, &cfg) != cudaSuccess) return 0;
  return n;
}

// The three shipped kernel instances: decode (L == 1, 8 warps), verify with 8 warps, verify with 16 warps.
enum class SlKernel { Decode8, Verify8, Verify16 };
static SlKernel sl_select(int64_t L, int64_t nw) {
  TORCH_CHECK(L >= 1 && L <= 8, "sl: q_len must be 1..8");
  TORCH_CHECK(nw == 8 || (nw == 16 && L > 1), "sl: nw must be 8, or 16 for a verify block (q_len > 1)");
  return L == 1 ? SlKernel::Decode8 : (nw == 16 ? SlKernel::Verify16 : SlKernel::Verify8);
}

// Maximum number of clusters of `ns` CTAs (ns in 1..16) that can be co-resident with `smem` bytes of dynamic shared
// memory per CTA, for the kernel that serves q_len L with nw warps; 0 = such a cluster cannot be launched (cluster size
// or shared memory beyond the part's limits, or no co-schedulable cluster). Also raises the kernel's shared-memory /
// non-portable-cluster attributes, like the launch does. The caller uses it to pick the largest cluster size that fits.
// Throws for q_len outside 1..8 and for nw other than 8 (16 is verify only, q_len > 1).
int64_t sl_clusters(int64_t L, int64_t ns, int64_t smem, int64_t nw) {
  const SlKernel k = sl_select(L, nw);
  int n = 0;
  if (ns >= 1 && ns <= 16 && smem > 0) {
    n = k == SlKernel::Decode8  ? sl_occ<false, 8>((int)ns, (int)smem)
        : k == SlKernel::Verify16 ? sl_occ<true, 16>((int)ns, (int)smem)
                                  : sl_occ<true, 8>((int)ns, (int)smem);
  }
  cudaGetLastError();  // clear any error of the attribute calls (e.g. smem above the opt-in limit)
  return n;
}

// One decode / verify call: sl_kernel (+ sl_merge when ncl > 1) on the current stream; returns out [B, L, 1024] bf16.
// Tensors (all CUDA):
//   qkv   [B*L, D] bf16, D >= 2304, unit column stride, 16-byte aligned base and row stride: q | k | v | gate per token
//   kc, vc  the K / V cache, fp8 E4M3, contiguous, [..., Hkv, 64] = rows of 128 bytes (both kv heads of a token in a row)
//   pt    [B, stride_pt] int32 page table: entry e = page of tokens [e * page, (e + 1) * page); must cover seq + L tokens
//   seq   [B] int32, cached tokens per request (the L tokens of this block are not counted)
//   loc   [B*L] int64, cache row of every new token (the kernel stores its fp8 K / V there)
//   ksc, vsc  float32 scalars, the cache scales (value = e4m3 * scale)
//   invf  [32] float32, RoPE inverse frequencies theta^(-2 i / 64); all zero = no RoPE (full layers)
// Scalars:
//   B, L  requests, tokens per request (1 = decode kernel, 2..8 = verify kernel)
//   page  tokens per cache page (power of two)
//   window  sliding window in tokens (token j attends [pos - window + 1, pos]); 0 = full attention
//   sm_log2  sm_scale * qk_scale_factor * log2(e);  eps  RMSNorm epsilon
// Geometry, chosen by the caller (shape-derived; ask sl_clusters() whether the cluster size can be scheduled):
//   ns    CTAs per cluster, 1..16 (a cluster serves one request; 8 or less is portable)
//   smem  dynamic shared memory per CTA in bytes; qs_off  byte offset of the q tile inside it. Both follow the
//         SHARED MEMORY section of the header (minimum qs_off, minimum smem; more smem only caps the CTAs per SM);
//         the launcher checks the minima for the page table's capacity (pt.size(1) * page).
//   nw    warps per CTA: 8, or 16 (verify only; one CTA per SM)
//   ncl   clusters per request, 1..192: 1 = sliding layers; > 1 = full layers (the key range is split over ns * ncl
//         CTAs, partials go through a global workspace allocated here and sl_merge combines them)
//   push  1 = DSMEM merge by st.async pushes into the row owners, 0 = cluster barrier + pull
at::Tensor sl_forward(at::Tensor qkv, at::Tensor kc, at::Tensor vc, at::Tensor pt, at::Tensor seq, at::Tensor loc,
                      at::Tensor ksc, at::Tensor vsc, at::Tensor invf, int64_t B, int64_t L, int64_t page,
                      int64_t window, double sm_log2, double eps, int64_t ns, int64_t smem, int64_t qs_off,
                      int64_t nw, int64_t ncl, int64_t push) {
  const SlKernel kernel = sl_select(L, nw);
  TORCH_CHECK(B >= 1, "sl: batch must be >= 1");
  TORCH_CHECK(ns >= 1 && ns <= 16, "sl: cluster size must be 1..16");
  TORCH_CHECK(ncl >= 1 && ncl <= 32 * sl::MG_MAXP, "sl: clusters per request must be 1..", 32 * sl::MG_MAXP);
  TORCH_CHECK(B * ncl <= 65535, "sl: B * ncl must fit gridDim.y");
  TORCH_CHECK(push == 0 || push == 1, "sl: push must be 0 or 1");
  TORCH_CHECK(window >= 0 && window <= (1LL << 30), "sl: window must be 0 (full attention) or 1..2^30");
  for (const at::Tensor* t : {&qkv, &kc, &vc, &pt, &seq, &loc, &ksc, &vsc, &invf})
    TORCH_CHECK(t->is_cuda() && t->device() == qkv.device(), "sl: all tensors must be CUDA tensors of one device");
  TORCH_CHECK(qkv.dim() == 2 && qkv.scalar_type() == at::kBFloat16 && qkv.stride(1) == 1 && qkv.size(0) == B * L &&
                  qkv.size(1) >= 2304,
              "sl: qkv must be [B*L, >= 2304] bf16 with a unit column stride");
  TORCH_CHECK(qkv.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16 == 0,
              "sl: qkv rows must be 16-byte aligned");
  TORCH_CHECK(kc.dim() >= 2 && vc.dim() >= 2 && kc.is_contiguous() && vc.is_contiguous() && kc.element_size() == 1 &&
                  vc.element_size() == 1 && kc.size(-1) * kc.size(-2) == 128 && vc.size(-1) * vc.size(-2) == 128,
              "sl: K/V cache rows must be 128 contiguous bytes (2 kv heads x 64)");
  TORCH_CHECK(pt.dim() == 2 && pt.scalar_type() == at::kInt && pt.size(0) == B && pt.stride(1) == 1,
              "sl: page table must be int32 [B, stride_pt] with a unit column stride");
  TORCH_CHECK(seq.scalar_type() == at::kInt && seq.numel() == B, "sl: seq must be int32 [B]");
  TORCH_CHECK(loc.scalar_type() == at::kLong && loc.numel() == B * L, "sl: cache_loc must be int64 [B*L]");
  TORCH_CHECK(ksc.scalar_type() == at::kFloat && ksc.numel() == 1 && vsc.scalar_type() == at::kFloat && vsc.numel() == 1,
              "sl: k/v scales must be float32 scalars");
  TORCH_CHECK(invf.scalar_type() == at::kFloat && invf.numel() == 32 && invf.is_contiguous(),
              "sl: inv_freq must be a contiguous float32 [32]");
  TORCH_CHECK(page >= 1 && page <= (1LL << 30), "sl: page size must be a power of two");
  int lg = 0;
  while ((1LL << lg) < page) lg++;
  TORCH_CHECK((1LL << lg) == page, "sl: page size must be a power of two");

  // Shared memory contract (header: SHARED MEMORY). The bound on the tiles of a CTA is the page table's capacity (it covers
  // seq + L tokens), the same bound the caller's geometry must have used; the actual lengths are on the device.
  const int64_t R = L == 1 ? 16 : 128;  // partial rows per request: token j * 16 + q head
  const int64_t stg = (R + 16) * 65 * 4;  // DSMEM staging of the merge: o [R + 16][64] + lse [R + 16] f32
  const int64_t scratch = nw == 16 ? std::max<int64_t>(8 * 36 * 32 * 4, push ? 0 : stg)
                                   : (L == 1 ? 8 * 8 * 66 * 4 : 0) + (push ? 0 : stg);
  const int64_t part_bytes = R * 68 * 4 + R * 4 + scratch;
  const int64_t max_tok = pt.size(1) << lg;
  const int64_t keys = window ? std::min<int64_t>(window - 1, max_tok) + L : max_tok;  // keys of a request, at most
  const int64_t ntile = (keys + 31) / 32;
  const int64_t maxt = (ntile + ns * ncl - 1) / (ns * ncl);  // tiles of the busiest CTA
  TORCH_CHECK(qs_off % 16 == 0, "sl: qs_off must be a multiple of 16 bytes");
  TORCH_CHECK(qs_off >= std::max<int64_t>(maxt * 8192, part_bytes), "sl: qs_off ", qs_off,
              " is below the K/V tile + partial region (", std::max<int64_t>(maxt * 8192, part_bytes), " bytes)");
  TORCH_CHECK(smem >= qs_off + R * 128 + (push ? stg + 16 : 0), "sl: smem ", smem, " is below qs_off + q tile (+ push staging)");

  auto f32 = qkv.options().dtype(at::kFloat);
  at::Tensor out = at::empty({B, L, 1024}, qkv.options().dtype(at::kBFloat16));
  at::Tensor ws, wsl;
  if (ncl > 1) {
    ws = at::empty({B * ncl * R * 64}, f32);
    wsl = at::empty({B * ncl * R}, f32);
  }
  sl::Params p{};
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
  p.stride_tok = (int)qkv.stride(0);
  p.stride_pt = (int)pt.stride(0);
  p.page_lg = lg;
  p.window = window ? (int)window : 1 << 30;  // full attention = a window no request reaches
  p.L = (int)L;
  p.qs_off = (int)qs_off;
  p.sm_log2 = (float)sm_log2;
  p.eps = (float)eps;
  p.ncl = (int)ncl;
  p.push = (int)push;
  p.ws = ncl > 1 ? reinterpret_cast<float*>(ws.data_ptr()) : nullptr;
  p.wsl = ncl > 1 ? reinterpret_cast<float*>(wsl.data_ptr()) : nullptr;
  const int gy = (int)(B * ncl);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  switch (kernel) {
    case SlKernel::Decode8: sl_go<false, 8>(p, (int)ns, gy, (int)smem, stream); break;
    case SlKernel::Verify16: sl_go<true, 16>(p, (int)ns, gy, (int)smem, stream); break;
    case SlKernel::Verify8: sl_go<true, 8>(p, (int)ns, gy, (int)smem, stream); break;
  }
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
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, sl::sl_merge, p, (int)R));
  }
  return out;
}
