
// SOW: routed experts for 1 <= M <= 16 tokens on the single WGS/KPERM3 NVFP4 bank (team NotPellew, 2026-11-02).
//
// Bank (cand_keell_p.py _wgs_copy): per expert, [256-row unit][stage 16][warpgroup q 4][piece], piece = 8 KB codes
// [lg 4][wp 4][lane 32][16 B] + scales (plain [wp][lane][8 B] = 1 KB, or SC6 W [wp][lane][4 B] + H [wp][lane][2 B]).
// The 16-row block r16 = 16 u + 4 q + wp of a matrix is warp wp of warpgroup q of unit u; its lane words are the
// mma.sync m16n8k16 A fragments (the wgmma register-A layout per warp), with K permuted inside each 256-K stage
// (KPERM3: lane t, word (lg, j) of stage st holds logical K = 256 st + 64 t + 16 j + 4 lg + i).
// Unit = (job, r16) x full K: one 5-D TMA box gathers its 32 KB of codes as [stage][lg][lane][16 B], one or two 4-D
// boxes its scales as [stage][lane][8 B] (plain) or W [stage][lane][4 B] + H [stage][lane][2 B] (SC6).
// Compute warp w owns stages 2w, 2w+1 (K 512 w .. +511) with x (phase A) / inter (phase B) in registers in the KPERM3
// lane order. Helper warp: routing, TMA, cross-warp sums, epilogues, per-job completion counters.
// Numerics as cand_keell_p.py: FP32 accumulation; gate and up rounded to BF16 before SiLU, SiLU product BF16;
// GEMM2 result rounded to BF16, times BF16(1 + w) in FP32; FP32 y; row sum of squares from fixed-order per-tile
// partials (no float atomics); out = sum_s w_s * rsqrt(ss / 4096 + 1e-8) * y_s, rounded to BF16.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdint.h>
#include <string.h>

#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_SC6W
#define OKC_SC6W 0
#endif
#ifndef OKS_NS
#define OKS_NS 3   // weight ring slots (one 16-row unit each, 36 KB / 35 KB)
#endif
#ifndef OKS_NRB
#define OKS_NRB 4  // cross-warp partial buffers between the compute warps and the helper
#endif
#ifndef OKS_TG_MAX_M
#define OKS_TG_MAX_M 4  // two-group unit order (TG) at M <= this
#endif
#if OKC_SC6W && !OKC_PRMTSC
#error "SC6 WGS scales need the PRMT decode"
#endif

namespace oks {

constexpr int HD = 4096, ID = 4096;
constexpr int NW = 8, NT = NW * 32, NTL = NT + 32;
constexpr int MMAX = 16, EMAX = MMAX * 8, JMAX = 64;
constexpr int NS = OKS_NS, NRB = OKS_NRB;
constexpr int RB_A = 512, RB_B = 256;               // 16-row blocks per job: w13 (8192 rows), w2 (4096 rows)
constexpr int PIECE = OKC_SC6W ? 8960 : 9216;
constexpr int STG = 4 * PIECE;                      // bytes per stage of a 256-row unit in the bank
constexpr int CODE_BYTES = 32768;                   // [stage 16][lg 4][lane 32][16 B]
constexpr int SC_BYTES = OKC_SC6W ? 3072 : 4096;    // SC6: W [16][128 B] then H [16][64 B]; plain [16][256 B]
constexpr int SLOT = CODE_BYTES + SC_BYTES;
constexpr int NSEGF = 8;                            // final pass: 8 column segments of 512 per token
constexpr float TWO62 = 4.611686018427388e18f;
// scratch[0] (int32): [0] launch counter (parity), [64 + gen * JMAX + j] doneA, [64 + 2 JMAX + gen * JMAX + j] doneB
constexpr int CTR_EXIT = 0, CTR_DA = 64, CTR_DB = 64 + 2 * JMAX, CTR_INTS = 64 + 4 * JMAX;
static_assert(SLOT % 128 == 0, "TMA destinations stay 128 B aligned");
static_assert(NS >= 1 && NS <= 6 && NRB >= 2 && NRB <= 8, "ring sizes");

struct Params {
  CUtensorMap tmAc, tmAs, tmAh, tmBc, tmBs, tmBh;   // codes / scales (plain or SC6 W) / SC6 H, for w13 and w2
  const float* gsA; const float* gsB;
  const __nv_bfloat16* normw;
  const __nv_bfloat16* x; const int* ids; const float* tw;
  __nv_bfloat16* out;
  __nv_bfloat16* inter;   // [EMAX][ID], logical (natural) column order
  float* ybuf;            // [EMAX][HD]
  float* sspart;          // [EMAX][256]: per (sorted route, phase-B 16-row block) sum of squares of y
  int* ctr;
  int M, lo, nloc;
  uint32_t zero;          // always 0 (opaque to the compiler)
};

struct Ctl {
  uint64_t full[NS];      // slot landed (TMA tx)
  uint64_t sempty[NS];    // slot read by all compute warps (NW arrivals)
  uint64_t pready[NRB];   // partials stored by all compute warps (NW arrivals)
  uint64_t pfree[NRB];    // partials consumed by the helper (1 arrival)
  float red[NRB][NW][32][4];
  uint32_t lut[256];
  int cnt[32], off[32], jfirst[32];
  int jE[JMAX], jS[JMAX], jC[JMAX];
  int sbeg[4], slen[4];   // this CTA's unit segments, in order A(G0), A(G1), B(G0), B(G1) (G1 empty without TG)
  int nj, gen, pad0, pad1;
  float fin[8];
  short ent[EMAX];        // sorted position -> entry (token * 8 + slot)
  short pos[EMAX];        // entry -> sorted position, -1 if not local
  short pjob[EMAX];       // sorted position -> job
};

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) { return (uint32_t)__cvta_generic_to_shared(ptr); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n SOWW_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra SOWW_%=;\n}\n"
               ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ int ld_acquire(const int* ptr) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_add(int* ptr, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(ptr), "r"(v) : "memory");
}
__device__ __forceinline__ void bar_compute() { asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory"); }
__device__ __forceinline__ void bar_all() { asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory"); }
__device__ __forceinline__ void tma5(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, int c3, int c4, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.5d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, %6}], [%7];\n"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma4(uint32_t dst, const CUtensorMap* tm, int c0, int c1, int c2, int c3, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n"
               ::"r"(dst), "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar) : "memory");
}
__device__ __forceinline__ void tm_prefetch(const CUtensorMap* tm) {
  asm volatile("prefetch.tensormap [%0];\n" ::"l"(reinterpret_cast<uint64_t>(tm)) : "memory");
}
// floor(a * c / G) without an integer divide routine (a * c < 2^24), exact by the +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int pr = a * c;
  int q = __float2int_rz((float)pr * rG);
  if (q * G > pr) --q;
  else if ((q + 1) * G <= pr) ++q;
  return q;
}
__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
// a x (b.lo, b.lo) and a x (b.hi, b.hi)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// one 32-bit word (8 E2M1 codes, DQ7 bit layout of the bank) -> the 4 bf16x2 A registers, values e2m1 * 2^-126
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t Mk = 0x81C081C0u;
  r0 = q & Mk;
  r1 = (q * 16u) & Mk;
  r2 = __funnelshift_l(q, q, 10) & Mk;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

extern __shared__ __align__(1024) unsigned char sow_smem[];

// q-th unit of this CTA: phase pb and global unit index v (segments A(G0), A(G1), B(G0), B(G1) in order)
__device__ __forceinline__ void unit_at(const Ctl& C, int q, bool& pb, int& v) {
  int s = 0;
#pragma unroll
  for (int k = 0; k < 3; ++k)
    if (s == k && q >= C.slen[k]) { q -= C.slen[k]; s = k + 1; }
  pb = s >= 2;
  v = C.sbeg[s] + q;
}
// unit q of this CTA into ring slot q % NS (helper lane 0)
__device__ __forceinline__ void issue_unit(const Params& p, Ctl& C, unsigned char* ring, int q) {
  bool pb;
  int v;
  unit_at(C, q, pb, v);
  const int j = pb ? (v >> 8) : (v >> 9);
  const int r16 = pb ? (v & (RB_B - 1)) : (v & (RB_A - 1));
  const int e = C.jE[j];
  const int u = r16 >> 4, qq = (r16 >> 2) & 3, wp = r16 & 3;
  const int st0 = ((pb ? (e << 4) : (e << 5)) + u) << 4;   // first global stage of the 256-row unit
  const int s = q % NS;
  const uint32_t dst = smem_u32(ring + s * SLOT), bar = smem_u32(&C.full[s]);
  // tx bytes = SLOT; "+ (st0 & zero)" (zero is 0 at run time, opaque to the compiler) makes the arrive wait for the
  // table loads behind the coordinates, so no shared load is in flight at this arrive
  const uint32_t tx = (uint32_t)SLOT + ((uint32_t)(st0 | (wp << 24) | (qq << 26)) & p.zero);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
  tma5(dst, pb ? &p.tmBc : &p.tmAc, 0, wp, 0, qq, st0, bar);
  tma4(dst + CODE_BYTES, pb ? &p.tmBs : &p.tmAs, 0, wp, qq, st0, bar);
#if OKC_SC6W
  tma4(dst + CODE_BYTES + 2048, pb ? &p.tmBh : &p.tmAh, 0, wp, qq, st0, bar);
#endif
}

__global__ void __launch_bounds__(NTL, 1) sow_kernel(const __grid_constant__ Params p) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint32_t pad = (1024u - (smem_u32(sow_smem) & 1023u)) & 1023u;
  unsigned char* ring = sow_smem + pad;
  Ctl& C = *reinterpret_cast<Ctl*>(ring + NS * SLOT);
  const int M = p.M, E = M * 8, G = gridDim.x;

  if (warp == NW) {
    // ------------------------------------------------ helper warp: routing, first weight copies, then the unit loop
    if (lane == 0) {  // shared-memory and descriptor work only: may overlap the previous kernel under PDL
      for (int k = 0; k < NS; ++k) { mbar_init(&C.full[k], 1); mbar_init(&C.sempty[k], NW); }
      for (int k = 0; k < NRB; ++k) { mbar_init(&C.pready[k], NW); mbar_init(&C.pfree[k], 1); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      tm_prefetch(&p.tmAc); tm_prefetch(&p.tmAs); tm_prefetch(&p.tmBc); tm_prefetch(&p.tmBs);
#if OKC_SC6W
      tm_prefetch(&p.tmAh); tm_prefetch(&p.tmBh);
#endif
    }
    asm volatile("griddepcontrol.wait;\n" ::: "memory");  // (no-op without programmatic dependent launch)
    int ev[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) { const int i = r * 32 + lane; ev[r] = i < E ? __ldg(p.ids + i) : 0; }
    int gen = 0;
    if (lane == 0) {
      // launch parity: every CTA bumps the counter once per launch; it wraps at 2 G, so it reads n G (mod 2 G) plus
      // the CTAs of this launch that came first: >= G exactly in odd launches
      gen = atomicInc(reinterpret_cast<unsigned*>(p.ctr + CTR_EXIT), 2u * (unsigned)G - 1u) >= (unsigned)G ? 1 : 0;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int i = r * 32 + lane, e = ev[r] - p.lo;
      ev[r] = (i < E && e >= 0 && e < p.nloc) ? e : -1;
    }
    C.cnt[lane] = 0;
    __syncwarp();
    int rk[4];  // rank of the entry inside its expert (stable by entry index)
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int e = ev[r];
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      const int prior = e >= 0 ? C.cnt[e] : 0;
      __syncwarp();
      if (e >= 0 && lane == __ffs(peers) - 1) C.cnt[e] = prior + __popc(peers);
      __syncwarp();
      rk[r] = prior + __popc(peers & ((1u << lane) - 1u));
    }
    const int c = C.cnt[lane];
    const int nje = (c + 7) >> 3;   // jobs of <= 8 tokens per expert (an expert with more re-streams its weights)
    int jin = nje, cin = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, jin, d), b = __shfl_up_sync(0xffffffffu, cin, d);
      if (lane >= d) { jin += a; cin += b; }
    }
    const int nj = __shfl_sync(0xffffffffu, jin, 31);
    const int jf = jin - nje, of = cin - c;
    C.off[lane] = of;
    C.jfirst[lane] = jf;
    for (int k = 0; k < nje; ++k) { C.jE[jf + k] = lane; C.jS[jf + k] = of + 8 * k; C.jC[jf + k] = min(8, c - 8 * k); }
    const float rG = __fdividef(1.f, (float)G);
    // TG at small M: G0 = the first ceil(nj / 2) jobs, G1 the rest; each group's units are split over the CTAs
    // exactly as v1 splits all units. Without TG, nj0 = nj: A(G1) and B(G1) are empty and the order is v1's.
    const int nj0 = (M <= OKS_TG_MAX_M && nj >= 2) ? (nj + 1) >> 1 : nj;
    if (lane < 4) {
      const int sp = lane >> 1, sg = lane & 1;
      const int Rs = sp ? RB_B : RB_A;
      const int jlo = sg ? nj0 : 0, jhi = sg ? nj : nj0;
      const int ns = (jhi - jlo) * Rs;
      const int s0 = muldiv_g(ns, blockIdx.x, G, rG), s1 = muldiv_g(ns, blockIdx.x + 1, G, rG);
      C.sbeg[lane] = jlo * Rs + s0;
      C.slen[lane] = s1 - s0;
    }
    if (lane == 0) C.nj = nj;
    __syncwarp();
    const int N = C.slen[0] + C.slen[1] + C.slen[2] + C.slen[3];
    if (lane == 0) {  // the first units go out before the entry tables and the CTA join
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      for (int q = 0; q < NS && q < N; ++q) issue_unit(p, C, ring, q);
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int i = r * 32 + lane, e = ev[r];
      if (e >= 0) {
        const int sp = C.off[e] + rk[r];
        C.ent[sp] = (short)i; C.pos[i] = (short)sp; C.pjob[sp] = (short)(C.jfirst[e] + (rk[r] >> 3));
      } else if (i < E) {
        C.pos[i] = -1;
      }
    }
    gen = __shfl_sync(0xffffffffu, gen, 0);
    if (lane == 0) C.gen = gen;
    if (blockIdx.x == 0) {  // the other parity's counters belong to the next launch (the previous one is over)
      for (int k = lane; k < JMAX; k += 32) { p.ctr[CTR_DA + (1 - gen) * JMAX + k] = 0; p.ctr[CTR_DB + (1 - gen) * JMAX + k] = 0; }
    }
    __syncwarp();
    bar_all();  // routing tables, ranges and the parity are ready
    int* doneA = p.ctr + CTR_DA + gen * JMAX;
    int* doneB = p.ctr + CTR_DB + gen * JMAX;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll 1
    for (int q = 0; q < N; ++q) {
      if (q + NS < N && lane == 0) {  // refill this unit's slot as soon as every compute warp holds its words
        mbar_wait(&C.sempty[q % NS], (uint32_t)((q / NS) & 1));
        issue_unit(p, C, ring, q + NS);
      }
      bool pb;
      int v;
      unit_at(C, q, pb, v);
      const int j = pb ? (v >> 8) : (v >> 9);
      const int r16 = pb ? (v & (RB_B - 1)) : (v & (RB_A - 1));
      const int e = C.jE[j], cnt = C.jC[j], js = C.jS[j];  // read-only after the join; loaded before the release below
      const int bb = q % NRB;
      mbar_wait(&C.pready[bb], (uint32_t)((q / NRB) & 1));
      float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 t4 = *reinterpret_cast<const float4*>(&C.red[bb][w][lane][0]);
        sm.x += t4.x; sm.y += t4.y; sm.z += t4.z; sm.w += t4.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&C.pfree[bb]);
      // sm: (row g, token 2t), (row g, token 2t + 1), (row g + 8, token 2t), (row g + 8, token 2t + 1)
      if (!pb) {
        // rows g / g + 8 are gate / up of the inter column at position P = 8 r16 + g (KPERM3 row order)
        const int P = 8 * r16 + g, pp = P & 255, ss = pp >> 4, cc = pp & 15;
        const int col = (P & ~255) + 16 * (4 * ((cc >> 1) & 3) + (ss & 3)) + 4 * (ss >> 2) + ((cc & 1) | ((cc >> 3) << 1));
        const float gsc = __ldg(p.gsA + e) * TWO62;
        // tokens 2t, 2t + 1 rounded in pairs (cvt.rn.bf16x2.f32, F2FP): the same RN-even values as one at a time
        const float2 gt2 = __bfloat1622float2(__floats2bfloat162_rn(sm.x * gsc, sm.y * gsc));
        const float2 up2 = __bfloat1622float2(__floats2bfloat162_rn(sm.z * gsc, sm.w * gsc));
        const __nv_bfloat162 v2 = __floats2bfloat162_rn(__fdividef(gt2.x, 1.f + __expf(-gt2.x)) * up2.x,
                                                        __fdividef(gt2.y, 1.f + __expf(-gt2.y)) * up2.y);
        if (2 * t < cnt) p.inter[(size_t)(js + 2 * t) * ID + col] = __low2bfloat16(v2);
        if (2 * t + 1 < cnt) p.inter[(size_t)(js + 2 * t + 1) * ID + col] = __high2bfloat16(v2);
      } else {
        const int n0 = 16 * r16 + g;
        const float gsc = __ldg(p.gsB + e) * TWO62;
        const float2 wv = __bfloat1622float2(__floats2bfloat162_rn(1.f + __bfloat162float(__ldg(p.normw + n0)),
                                                                   1.f + __bfloat162float(__ldg(p.normw + n0 + 8))));
        const float2 ya = __bfloat1622float2(__floats2bfloat162_rn(sm.x * gsc, sm.y * gsc));  // row n0, tokens 2t, 2t + 1
        const float2 yb = __bfloat1622float2(__floats2bfloat162_rn(sm.z * gsc, sm.w * gsc));  // row n0 + 8
        float sq[2] = {0.f, 0.f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = 2 * t + h;
          if (tk < cnt) {
            const float y0 = (h ? ya.y : ya.x) * wv.x;
            const float y1 = (h ? yb.y : yb.x) * wv.y;
            p.ybuf[(size_t)(js + tk) * HD + n0] = y0;
            p.ybuf[(size_t)(js + tk) * HD + n0 + 8] = y1;
            sq[h] = y0 * y0 + y1 * y1;
          }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {  // over the 8 row lanes g of this token pair: fixed tree
          sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
          sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
          sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
        }
        if (g == 0) {
#pragma unroll
          for (int h = 0; h < 2; ++h)
            if (2 * t + h < cnt) p.sspart[(size_t)(js + 2 * t + h) * 256 + r16] = sq[h];
        }
      }
      // credit this CTA's units of job j once its last one is stored (release, cumulative over the warp's stores)
      bool last = q == N - 1;
      if (!last) {
        bool pb2;
        int v2;
        unit_at(C, q + 1, pb2, v2);
        last = pb2 != pb || (pb2 ? (v2 >> 8) : (v2 >> 9)) != j;
      }
      if (last) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {  // this CTA's units of (phase, job j): one contiguous run inside one segment
          const int Rs = pb ? RB_B : RB_A;
          int cntu = 0;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if ((k >= 2) == pb) {
              const int lo = max(C.sbeg[k], j * Rs), hi = min(C.sbeg[k] + C.slen[k], (j + 1) * Rs);
              if (hi > lo) cntu += hi - lo;
            }
          }
          red_release_add((pb ? doneB : doneA) + j, cntu);
        }
      }
    }
    return;
  }

  // -------------------------------------------------- compute warps
  asm volatile("griddepcontrol.wait;\n" ::: "memory");  // (no-op without programmatic dependent launch)
  for (int li = blockIdx.x * NT + tid; li < M * (HD * 2 / 128); li += G * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#if !OKC_PRMTSC
  for (int i = tid; i < 256; i += NT) {  // e4m3 byte -> bf16x2(value * 2^64), exact for every byte
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    C.lut[i] = b | (b << 16);
  }
#endif
  bar_all();
  const int gen = C.gen;
  const int* doneA = p.ctr + CTR_DA + gen * JMAX;
  const int* doneB = p.ctr + CTR_DB + gen * JMAX;
  const int N = C.slen[0] + C.slen[1] + C.slen[2] + C.slen[3];
  const uint32_t k16 = (OKC_SC6W ? 4u : 16u) + p.zero;  // opaque: the scale decode's multiply stays an IMAD
  const int g = lane >> 2, t = lane & 3;
  uint4 xr[2][8];
  int curkey = -1;
#pragma unroll 1
  for (int q = 0; q < N; ++q) {
    bool pb;
    int v;
    unit_at(C, q, pb, v);
    const int j = pb ? (v >> 8) : (v >> 9);
    const int key = (pb ? 65536 : 0) + j;
    if (key != curkey) {  // this warp's K slice of the job's x (phase A) or inter (phase B) rows, KPERM3 lane order
      curkey = key;
      if (pb) {
        if (lane == 0) { while (ld_acquire(doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      const int cnt = C.jC[j], js = C.jS[j];
      if (g < cnt) {
        const __nv_bfloat16* row = pb ? p.inter + (size_t)(js + g) * ID : p.x + (size_t)(C.ent[js + g] >> 3) * HD;
        const uint4* src = reinterpret_cast<const uint4*>(row + 512 * warp + 64 * t);
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int k = 0; k < 8; ++k) xr[s][k] = pb ? __ldcg(src + 32 * s + k) : __ldg(src + 32 * s + k);
      } else {
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int k = 0; k < 8; ++k) xr[s][k] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int sl = q % NS;
    mbar_wait(&C.full[sl], (uint32_t)((q / NS) & 1));
    const unsigned char* slot = ring + sl * SLOT;
    uint4 cw[2][4];
    uint32_t sg[2][4];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const int st = 2 * warp + s;
#pragma unroll
      for (int lg = 0; lg < 4; ++lg) cw[s][lg] = *reinterpret_cast<const uint4*>(slot + ((st * 4 + lg) * 32 + lane) * 16);
#if OKC_SC6W
      // SC6 (cand_keell_p.py wgs_seg): plane W 4 B + plane H 2 B per lane -> the stage's 4 scale pairs [j][h]
      const uint32_t W = *reinterpret_cast<const uint32_t*>(slot + CODE_BYTES + st * 128 + lane * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(slot + CODE_BYTES + 2048 + st * 64 + lane * 2));
      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      sg[s][0] = __byte_perm(X, 0u, 0x4140u) * k16 + 0x60006000u;
      sg[s][1] = __byte_perm(X, 0u, 0x4342u) * k16 + 0x60006000u;
      sg[s][2] = __byte_perm(Hm, 0u, 0x4140u) * k16 + 0x60006000u;
      sg[s][3] = __byte_perm(p6, p7, 0x0703u) * k16 + 0x60006000u;
#else
      const uint2 scs = *reinterpret_cast<const uint2*>(slot + CODE_BYTES + st * 256 + lane * 8);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        const uint32_t sw = jj < 2 ? scs.x : scs.y, sb = (uint32_t)(jj & 1) * 2u;
#if OKC_PRMTSC
        sg[s][jj] = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16 + 0x5C005C00u;
#else
        const uint32_t s0 = C.lut[(sw >> (8u * sb)) & 255u], s1 = C.lut[(sw >> (8u * (sb + 1u))) & 255u];
        sg[s][jj] = (s0 & 65535u) | (s1 << 16);
#endif
      }
#endif
    }
    // every word of this slot is in registers: order the generic reads before the async refill, then free the slot
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mbar_arrive(&C.sempty[sl]);
    float acc[4][4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[jj][k] = 0.f;
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
      for (int lg = 0; lg < 4; ++lg) {
        const uint32_t w4[4] = {cw[s][lg].x, cw[s][lg].y, cw[s][lg].z, cw[s][lg].w};
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          uint32_t r0, r1, r2, r3;
          dq4(w4[jj], r0, r1, r2, r3);
          const uint4 xv = xr[s][2 * jj + (lg >> 1)];   // logical K 64 t + 16 jj + 4 lg + {0, 1 | 2, 3}
          const uint32_t xb0 = (lg & 1) ? xv.z : xv.x, xb1 = (lg & 1) ? xv.w : xv.y;
          const uint32_t sc = sg[s][jj];
          mma_bf16(acc[jj], bmul2l(r0, sc), bmul2h(r1, sc), bmul2l(r2, sc), bmul2h(r3, sc), xb0, xb1);
        }
      }
    float4 part;
    part.x = (acc[0][0] + acc[1][0]) + (acc[2][0] + acc[3][0]);
    part.y = (acc[0][1] + acc[1][1]) + (acc[2][1] + acc[3][1]);
    part.z = (acc[0][2] + acc[1][2]) + (acc[2][2] + acc[3][2]);
    part.w = (acc[0][3] + acc[1][3]) + (acc[2][3] + acc[3][3]);
    const int bb = q % NRB;
    mbar_wait(&C.pfree[bb], (uint32_t)(((q / NRB) & 1) ^ 1));
    *reinterpret_cast<float4*>(&C.red[bb][warp][lane][0]) = part;
    __syncwarp();
    if (lane == 0) mbar_arrive(&C.pready[bb]);
  }

  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // -------------------------------------------------- final pass: item = (token, 512-column segment), 2 columns/thread
#pragma unroll 1
  for (int it = blockIdx.x; it < M * NSEGF; it += G) {
    const int tk = it / NSEGF, seg = it % NSEGF;
    if (tid < 8) {
      const int sp = C.pos[tk * 8 + tid];
      if (sp >= 0) { const int jb = C.pjob[sp]; while (ld_acquire(doneB + jb) < RB_B) __nanosleep(32); }
    }
    bar_compute();
    const int col = seg * (HD / NSEGF) + tid * 2;
    float2 yv[8];
#pragma unroll
    for (int s8 = 0; s8 < 8; ++s8) {
      const int sp = C.pos[tk * 8 + s8];
      yv[s8] = sp >= 0 ? __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)sp * HD + col)) : make_float2(0.f, 0.f);
    }
    {  // warp w: route w's sum of squares from its 256 tile partials (fixed order)
      const int sp = C.pos[tk * 8 + warp];
      float v = 0.f;
      if (sp >= 0) {
        const float4* src = reinterpret_cast<const float4*>(p.sspart + (size_t)sp * 256) + lane * 2;
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        v = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) C.fin[warp] = sp >= 0 ? __ldg(p.tw + tk * 8 + warp) * rsqrtf(v * (1.f / HD) + 1e-8f) : 0.f;
    }
    bar_compute();
    float2 acc = make_float2(0.f, 0.f);
#pragma unroll
    for (int s8 = 0; s8 < 8; ++s8) {
      if (C.pos[tk * 8 + s8] >= 0) {
        const float r = C.fin[s8];
        acc.x += r * yv[s8].x; acc.y += r * yv[s8].y;
      }
    }
    *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
    bar_compute();  // C.fin is reused by the next item
  }
}

}  // namespace oks

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

typedef CUresult (*oks_encode_fn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static oks_encode_fn oks_encoder() {
  static oks_encode_fn fn = nullptr;
  if (fn == nullptr) {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult qr = cudaDriverEntryPointSymbolNotFound;
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &qr);
    TORCH_CHECK(e == cudaSuccess && qr == cudaDriverEntryPointSuccess && ptr != nullptr, "SOW: cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<oks_encode_fn>(ptr);
  }
  return fn;
}

// u32 elements; dims innermost first; strides in bytes for dims 1..rank-1
static void oks_encode(CUtensorMap* tm, const unsigned char* base, int rank, const cuuint64_t* dims, const cuuint64_t* strides,
                       const cuuint32_t* box) {
  const cuuint32_t es[5] = {1, 1, 1, 1, 1};
  const CUresult r = oks_encoder()(tm, CU_TENSOR_MAP_DATA_TYPE_UINT32, (cuuint32_t)rank, const_cast<unsigned char*>(base), dims,
                                   strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "SOW: cuTensorMapEncodeTiled failed (", (int)r, ")");
}

// the three boxes of one matrix's bank: codes [128 u32][wp][lg][q][stage], scales [n u32][wp][q][stage]
static void oks_maps(CUtensorMap* codes, CUtensorMap* sc, CUtensorMap* sch, const unsigned char* bank, cuuint64_t nstg) {
  using namespace oks;
  {
    const cuuint64_t dims[5] = {128, 4, 4, 4, nstg};
    const cuuint64_t strides[4] = {512, 2048, (cuuint64_t)PIECE, (cuuint64_t)STG};
    const cuuint32_t box[5] = {128, 1, 4, 1, 16};
    oks_encode(codes, bank, 5, dims, strides, box);
  }
#if OKC_SC6W
  {
    const cuuint64_t dims[4] = {32, 4, 4, nstg};
    const cuuint64_t strides[3] = {128, (cuuint64_t)PIECE, (cuuint64_t)STG};
    const cuuint32_t box[4] = {32, 1, 1, 16};
    oks_encode(sc, bank + 8192, 4, dims, strides, box);
  }
  {
    const cuuint64_t dims[4] = {16, 4, 4, nstg};
    const cuuint64_t strides[3] = {64, (cuuint64_t)PIECE, (cuuint64_t)STG};
    const cuuint32_t box[4] = {16, 1, 1, 16};
    oks_encode(sch, bank + 8192 + 512, 4, dims, strides, box);
  }
#else
  {
    const cuuint64_t dims[4] = {64, 4, 4, nstg};
    const cuuint64_t strides[3] = {256, (cuuint64_t)PIECE, (cuuint64_t)STG};
    const cuuint32_t box[4] = {64, 1, 1, 16};
    oks_encode(sc, bank + 8192, 4, dims, strides, box);
  }
  (void)sch;
#endif
}

static size_t oks_smem_bytes() { return 1024 + (size_t)oks::NS * oks::SLOT + sizeof(oks::Ctl); }

static int g_oks_pdl = 0;
void okc_set_pdl(int64_t on) { g_oks_pdl = on ? 1 : 0; }  // programmatic dependent launch for embedders (decode)

std::vector<int64_t> okc_attrs() {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, oks::sow_kernel);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, (int64_t)oks_smem_bytes(), 0, 0};
}

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  using namespace oks;
  const int M = (int)x.size(0);
  TORCH_CHECK(M >= 1 && M <= MMAX, "SOW is the 1 <= M <= 16 path");
  TORCH_CHECK(nloc >= 1 && nloc <= 32, "SOW: at most 32 local experts");
  TORCH_CHECK(w.size() > 13, "SOW reads the WGS banks w[12], w[13]");
  TORCH_CHECK(x.is_contiguous() && ids.is_contiguous() && tw.is_contiguous() && out.is_contiguous(), "SOW: contiguous inputs");
  TORCH_CHECK(ids.size(0) == M && ids.size(1) == 8 && tw.size(0) == M && tw.size(1) == 8, "SOW: top-8 routing");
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
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ids = (const int*)ids.data_ptr(); p.tw = (const float*)tw.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.ctr = (int*)scratch[0].data_ptr();
  p.ybuf = (float*)scratch[1].data_ptr();
  p.sspart = p.ybuf + (size_t)EMAX * HD;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
  p.M = M; p.lo = (int)lo; p.nloc = (int)nloc; p.zero = 0;
  const size_t sm = oks_smem_bytes();
  static bool attr = false;
  static int occ = 0;
  if (!attr) {
    const cudaError_t e0 = cudaFuncSetAttribute(sow_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    TORCH_CHECK(e0 == cudaSuccess, "SOW smem attribute failed");
    const cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, sow_kernel, NTL, sm);
    TORCH_CHECK(o0 == cudaSuccess && occ >= 1, "SOW requires one resident CTA per SM with its dynamic smem");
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
  const cudaError_t err = cudaLaunchKernelEx(&cfg, sow_kernel, p);
  TORCH_CHECK(err == cudaSuccess, "SOW cooperative launch failed: ", cudaGetErrorString(err));
}
