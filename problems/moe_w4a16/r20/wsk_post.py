# =============================================================================================== r20: wsk
# wsk = warp-specialized NVFP4 RS-wgmma K1 (W13 + SwiGLU) for the decode / small-verify buckets (DESIGN_r20.md).
# v3 (after r20a / r20b): CTA = 1 producer warpgroup + NC consumer warpgroups. WG0 warp 0 issues the weights (ONE
# TMA warp-instruction per stage: lane c = consumer c's contiguous KPS x 2304 B); warps 1-2 copy the x rows by
# cp.async into the 128B-swizzled K-major sub-tiles (the wgmma B operand) and arrive on full after wait_group +
# fence.proxy.async; warp 3 = the DFL release warp (dflow). Consumer c = (rgi, ksi): 64-row tile rgi of the task's
# row group (RG = NC / KS tiles), k-slice ksi (64 / KS k64 steps). S-stage CTA-wide ring across task boundaries:
# full[s] = 1 (expect_tx) + 2 (x warps) arrivals + tx bytes; empty[s] = one arrival per consumer warp after the wgmma
# group that read the stage completed. K-slices reduce through shared memory (mbarriers red_full / red_empty,
# 2 buffers), the ksi = 0 warpgroups run the SwiGLU epilogue (and, with dflow, the done arrivals for warp 3).
# Routing / pair order / inter layout = the board's (mkw's build_routing), so the board's K2 and K3 follow unchanged.
# Weights: a permutation of mkw's lossless copy (same bytes): per (e, 64-row tile, k64) one 2304-B block = 4 rb x
# 512 B codes (L13 placement) + 4 rb x 64 B scales. Off Hopper each wgmma runs as mma.sync over the same smem tile.
_WSK_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <stdint.h>
#include <type_traits>

#ifndef WSK_SPIN
#define WSK_SPIN 26  // bounded spins trap after 2^WSK_SPIN failed tries (sanitizer builds raise it: 100x slower)
#endif
#ifndef WSK_PFENCE
#define WSK_PFENCE 1   // r20 fb (Astra ASTRA_lds_tma_war_2026-10-27.md, jakozaur forum report): fence.proxy.async.shared::cta by every consumer thread before its warp's empty
                       // arrive (generic LDS reads of the stage -> the producers' async-proxy TMA refill)
#endif
#ifndef WSK_CTRL
#define WSK_CTRL 0   // test only (sanitizer positive controls): 1 = consumers release a stage before reading it,
                     // 2 = x warps arrive on full before their copies landed (no wait_group / fence)
#endif
namespace wsk {
constexpr int HD = 4096;
constexpr int NK64 = 64;
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WSK_HOPPER 1
#else
#define WSK_HOPPER 0
#endif
#define KDEV __device__ __forceinline__

KDEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
KDEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
KDEV int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
KDEV int ld_relaxed_gpu(const int* p) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// = the board's wait_ready (every calling lane returns through an acquire load that saw >= need), bounded: trap
KDEV void wait_ready(const int* p, int need) {
  if (ld_acquire_gpu(p) >= need) return;
  uint32_t n = 0;
  do {
    __nanosleep(128);
    if (++n > (1u << (WSK_SPIN - 2))) __trap();
  } while (ld_relaxed_gpu(p) < need);
  (void)ld_acquire_gpu(p);
}
KDEV void mbar_init(uint32_t a, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
KDEV void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
KDEV void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
KDEV void red_relaxed_add(int* p, int v) {
  asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
KDEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
KDEV bool mbar_try(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0u;
}
// bounded spin: a protocol bug traps (fails the run fast) instead of hanging the GPU until the job timeout
KDEV void mbar_wait(uint32_t a, uint32_t parity) {
  if (mbar_try(a, parity)) return;
  uint32_t n = 0;
  while (!mbar_try(a, parity)) {
    if (++n > (1u << WSK_SPIN)) __trap();
  }
}
KDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
KDEV void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
KDEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
KDEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
KDEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
KDEV uint4 lds128(uint32_t saddr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(saddr) : "memory");
  return r;
}
KDEV uint2 lds64(uint32_t saddr) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(saddr) : "memory");
  return r;
}
KDEV uint32_t lds32(uint32_t saddr) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(saddr) : "memory");
  return r;
}
KDEV uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// board layout L13 (identical to the board's / mkw's dequant13)
KDEV void dequant13(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  a0 = (q << 2) & M;
  a1 = (q << 6) & M;
  a2 = __funnelshift_l(q, q, 12) & M;
  a3 = (q & 0x81808180u) | (__funnelshift_l(q, q, 8) & 0x00400040u);
}
KDEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
KDEV void scale2x(uint32_t sw, int cp, uint32_t& Sg, uint32_t& Sg8) {
  const uint32_t x = __byte_perm(sw, 0u, cp ? 0x4342u : 0x4140u);
  const uint32_t t = x * 16u + 0x77007700u;
  __nv_bfloat162 tt = *reinterpret_cast<const __nv_bfloat162*>(&t);
  __nv_bfloat162 lo = __low2bfloat162(tt), hi = __high2bfloat162(tt);
  Sg = *reinterpret_cast<uint32_t*>(&lo);
  Sg8 = *reinterpret_cast<uint32_t*>(&hi);
}
template <int N>
KDEV void fence_f(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
template <int RW>
KDEV void fence_a(uint32_t (&a)[RW][4][4]) {
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int s = 0; s < 4; s++)
#pragma unroll
      for (int e = 0; e < 4; e++) asm volatile("" : "+r"(a[r][s][e])::"memory");
}

// K-major operand tile in smem, 128B swizzle, rows of 128 B, 8-row groups 1024 B apart (SBO), tile 1024-B aligned
KDEV uint64_t wg_desc_x(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
#if WSK_HOPPER
KDEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
KDEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
KDEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// K-major operand tile in smem, 128B swizzle, rows of 128 B, 8-row groups 1024 B apart (SBO), tile 1024-B aligned
KDEV uint64_t wg_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
@@WGRS@@
template <int N>
KDEV void wgrs(float* d, const uint32_t* a, uint64_t db) {
  if constexpr (N == 8) wgrs_n8(d, a, db);
  else if constexpr (N == 16) wgrs_n16(d, a, db);
  else if constexpr (N == 32) wgrs_n32(d, a, db);
  else wgrs_n64(d, a, db);
}
#else
KDEV void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

KDEV int warp_sum(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
KDEV int warp_incl_scan(int v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int t = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += t;
  }
  return v;
}

constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132, SI_N = 164;

// = mkw's / the board's deterministic routing (non-adaptive): per local expert the sorted pairs p = t*8+s (s = the
// token's first slot of that expert); active experts in id order; ceil(cnt / (8 * NT8)) chunks; T = chunks x NRBG.
template <int NW>
KDEV void build_routing(const int* __restrict__ ids, int bs, int lstart, int lcount, int NT8, int NRBG,
                        uint32_t* s_mask, uint8_t* s_ids8, uint16_t* s_tok, int* s_int) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int MW = (bs + 31) >> 5;
  const int np = bs * 8;
  for (int i = tid; i < 32 * MW; i += NW * 32) s_mask[i] = 0u;
  __syncthreads();
  for (int p = tid; p < np; p += NW * 32) {
    const int e = __ldg(ids + p) - lstart;
    const bool loc = (unsigned)e < (unsigned)lcount;
    s_ids8[p] = loc ? (uint8_t)e : (uint8_t)0xFF;
    if (loc) {
      const int t = p >> 3;
      atomicOr(&s_mask[e * MW + (t >> 5)], 1u << (t & 31));
    }
  }
  __syncthreads();
  for (int e = warp; e < 32; e += NW) {
    int c = 0;
    for (int w = lane; w < MW; w += 32) c += __popc(s_mask[e * MW + w]);
    c = warp_sum(c);
    if (lane == 0) s_int[SI_CNT + e] = c;
  }
  __syncthreads();
  if (warp == 0) {
    const int c = s_int[SI_CNT + lane];
    const int incl = warp_incl_scan(c);
    s_int[SI_TOKB + lane] = incl - c;
    if (lane == 31) s_int[SI_TOKB + 32] = incl;
    const int nt = (c + 8 * NT8 - 1) / (8 * NT8);
    const unsigned act = __ballot_sync(0xffffffffu, c > 0);
    const int idx = __popc(act & ((1u << lane) - 1u));
    const int tincl = warp_incl_scan(nt);
    if (c > 0) {
      s_int[SI_ACTE + idx] = lane;
      s_int[SI_ACTTB + idx] = tincl - nt;
      s_int[SI_ACTW + idx] = NT8;
    }
    if (lane == 31) {
      const int na = __popc(act);
      s_int[SI_NACT] = na;
      s_int[SI_ACTTB + na] = tincl;
      s_int[SI_T] = tincl * NRBG;
    }
  }
  __syncthreads();
  for (int e = warp; e < 32; e += NW) {
    if (s_int[SI_CNT + e] == 0) continue;
    int pos = s_int[SI_TOKB + e];
    const uint32_t ee = 0x01010101u * (uint32_t)e;
    for (int w0 = 0; w0 < MW; w0 += 32) {
      const int w = w0 + lane;
      uint32_t m = (w < MW) ? s_mask[e * MW + w] : 0u;
      const int pc = __popc(m);
      const int incl = warp_incl_scan(pc);
      int q = pos + incl - pc;
      while (m) {
        const int b = __ffs(m) - 1;
        m &= m - 1u;
        const int t = w * 32 + b;
        const uint2 v = *reinterpret_cast<const uint2*>(s_ids8 + t * 8);
        const uint32_t mx = __vcmpeq4(v.x, ee), my = __vcmpeq4(v.y, ee);
        const int s = mx ? ((__ffs(mx) - 1) >> 3) : (4 + ((__ffs(my) - 1) >> 3));
        s_tok[q++] = (uint16_t)(t * 8 + s);
      }
      pos += __shfl_sync(0xffffffffu, incl, 31);
    }
  }
  __syncthreads();
}

struct TaskInfo { int e, rbg, tt, tb, cnt; };

KDEV TaskInfo decode_task(const int* s_int, int t, int NRBG) {
  const int na = s_int[SI_NACT];
  int lo = 0, hi = na - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (s_int[SI_ACTTB + mid] * NRBG <= t) lo = mid; else hi = mid - 1;
  }
  TaskInfo ti;
  const int nt = s_int[SI_ACTTB + lo + 1] - s_int[SI_ACTTB + lo];
  const int local = t - s_int[SI_ACTTB + lo] * NRBG;
  ti.rbg = local / nt;
  ti.tt = local - ti.rbg * nt;
  ti.e = s_int[SI_ACTE + lo];
  ti.tb = s_int[SI_TOKB + ti.e];
  ti.cnt = s_int[SI_CNT + ti.e];
  return ti;
}

struct WArgs {
  const __nv_bfloat16* x;     // K1: hidden [bs, HD]; K2: inter [bs * 8, HD] (written by the previous kernel)
  const int* ids;             // [bs * 8] global expert ids
  const uint8_t* wq;          // r20 v3: [32][ntile][64][2304 B] = per (64-row tile, k64): 4 rb x 512 B codes, 4 x 64 B scales
  const float* gsc;           // [32] global scale * 256
  void* out;                  // K1: inter bf16 [bs * 8, HD]; K2: y fp32 [bs * 8, HD] (pair-indexed rows)
  int* rdy;                   // r20 DFL: [32] per-local-expert counters of finished K1 tasks (zero between calls)
  int bs, lstart, lcount, ntile;
  int dflow;                  // 1: release rdy[e] once per task (WG0 warp 3), for the board's DFL K2
  int slow;                   // test only (poison gate): > 0 -> consumers of every 5th CTA sleep slow us per task
  int pdl;                    // K2: launched under PDL; without dflow the x warps run griddepcontrol.wait first
  int k1nt, k1nrbg;           // K2 with dflow: K1 tasks of expert e = ceil(cnt / k1nt) x k1nrbg (= its releases)
  // r20 stage 4 (GT 2, fused K1 + K2 in one persistent launch): phase B = W2 over inter -> y
  const uint8_t* wq2;         // W2 [32][ntile2][64][2304 B]
  const float* gsc2;          // [32] W2 global scale * 256
  const __nv_bfloat16* x2;    // inter (= out of phase A)
  void* out2;                 // y fp32 [bs * 8, HD]
  int ntile2;
};

template <int NC, int KS, int KPS, int S, int NTMAX, int RW, int EP>
struct WCfg {
  static_assert(NC % KS == 0 && (NK64 / KS) % KPS == 0 && NTMAX % 8 == 0 && NTMAX <= 64, "wsk config");
  static_assert(RW == 1 || RW == 2, "wsk: RW 1 or 2");
  static constexpr int RG = NC / KS;                 // consumers per k-slice (each RW adjacent 64-row tiles)
  static constexpr int TPT = RG * RW;                // 64-row tiles per task
  static constexpr int KPW = NK64 / KS;              // k64 steps per consumer per task
  static constexpr int SPT = KPW / KPS;              // stages per task
  static constexpr int WB1 = KPS * 2304;             // one tile's weights per stage (codes + scales, contiguous)
  static constexpr int WB = RW * WB1;                // one consumer's weights per stage (RW tiles)
  static constexpr int XSUB = NTMAX * 128;           // one k64 x sub-tile (1024-B multiple)
  static constexpr int XOFF = ((NC * WB + 1023) / 1024) * 1024;
  static constexpr int NXW = 2;                      // x producer warps (WG0 warps 1 .. NXW); warp 3 = DFL release
  // x cp.async groups in flight per x producer. Consumers release stage v only after the first wait<1> of stage v+1,
  // so release(v) needs full(v+1), whose x arrival is made at x iteration v+1+XP; the x warp waits on empty(v) at
  // iteration v+S. No cycle iff v+1+XP <= v+S-1, i.e. XP <= S-2.
  static constexpr int XP = S - 2 < 3 ? S - 2 : 3;
  static_assert(S >= 3, "wsk: S >= 3 (x pipeline needs XP = S - 2 >= 1)");
  static constexpr int STB = ((XOFF + KS * KPS * XSUB + 1023) / 1024) * 1024;
  static constexpr int NBUF = 2;
  static_assert(EP == 0 || EP == 1, "wsk: EP 0 or 1");
  // reduction buffers (floats): EP 0 = the ksi > 0 consumers' partials (the ksi = 0 warpgroup reduces + stores);
  // EP 1 = every consumer's partials (WG0 warp 3 = the epilogue warp reduces, stores and releases)
  static constexpr int REDF = EP ? NBUF * KS * RG * 128 * RW * (NTMAX / 2)
                                 : (KS > 1 ? NBUF * (KS - 1) * RG * 128 * RW * (NTMAX / 2) : 0);
  static constexpr int ND = 4;                       // r20 DFL: done / dfree ring (release warp back-pressure)
  static constexpr int NBAR = 2 * S + 2 * NBUF + 2 * ND;   // even: keeps 16-B alignment after the barriers
  static constexpr int FIXED = S * STB + NBAR * 8 + REDF * 4;
};

// WG0 warp 0: weights. Per stage ONE TMA warp-instruction (lane c < NC: consumer c's KPS x 2304 B, contiguous in
// the v3 layout): the issuing warp pays ~110-130 ns per TMA instruction (r20b), so 1 per 18 KB stage keeps it far
// below the ~0.55 us a stage lasts at 4.4 TB/s.
template <int NC, int KS, int KPS, int S, int NTMAX, int RW, int EP, int GT>
KDEV void wsk_produce_w(const WArgs& a, uint32_t ring, uint32_t bars, const int* s_int, int T, int G, int NRBG, int T2,
                        int NRBG2, int B2) {
  using C = WCfg<NC, KS, KPS, S, NTMAX, RW, EP>;
  const int lane = threadIdx.x & 31;
  int u = 0, slot = 0;
  uint32_t ph = 0;
  // GT 2: phase A (W13 tasks) then phase B (W2 tasks) through the same ring: W2 streams while phase A drains
  for (int phz = 0; phz < (GT == 2 ? 2 : 1); phz++) {
  const uint8_t* wq = phz ? a.wq2 : a.wq;
  const int ntile = phz ? a.ntile2 : a.ntile, Tn = phz ? T2 : T, NRBGn = phz ? NRBG2 : NRBG;
  for (int t = phz ? B2 : (int)blockIdx.x; t < Tn; t += G) {
    const TaskInfo ti = decode_task(s_int, t, NRBGn);
    const size_t tile0 = (size_t)ti.e * ntile + (size_t)ti.rbg * C::TPT;
    for (int j = 0; j < C::SPT; j++, u++) {
      const uint32_t full = bars + 8u * (uint32_t)slot, empty = bars + 8u * (uint32_t)(S + slot);
      if (u >= S) mbar_wait(empty, ph ^ 1u);   // every consumer warp released the slot's previous use
      if (lane == 0) mbar_expect_tx(full, (uint32_t)(NC * C::WB));
      __syncwarp();
      if (lane < NC * RW) {   // lane = consumer c x RW + tile r of the consumer (one TMA instruction for the stage)
        const int c = lane / RW, r = lane % RW;
        const int rgi = c % C::RG, ksi = c / C::RG;
        const size_t kidx = (tile0 + (size_t)(rgi * RW + r)) * NK64 + (size_t)(ksi * C::KPW + j * KPS);
        bulk_g2s(ring + (uint32_t)slot * (uint32_t)C::STB + (uint32_t)(c * C::WB + r * C::WB1), wq + kidx * 2304,
                 (uint32_t)C::WB1, full);
      }
      if (++slot == S) {
        slot = 0;
        ph ^= 1u;
      }
    }
  }
  }
}

// WG0 warps 1 .. NXW: x. Per stage the KS x KPS x cn x 8 16-B chunks of the stage's x sub-tiles (128B-swizzled K-major
// rows = the wgmma B operand) by cp.async; XP commit groups in flight; for stage v: cp.async.wait_group<XP> (this
// thread's copies of v complete), fence.proxy.async (generic -> async proxy, as mkw / CUTLASS before wgmma),
// __syncwarp, lane 0 arrives on full[v] (release). full[v] completes with the weight producer's expect_tx arrival,
// the NXW x warp arrivals and the TMA bytes. XP <= S - 2 (see WCfg::XP): the arrival for stage v+1 is made before
// this warp waits on the empty barrier of stage v + S (which needs release(v), i.e. full(v+1)), so there is no cycle.
template <int NC, int KS, int KPS, int S, int NTMAX, int RW, int EP, int GT>
KDEV void wsk_produce_x(const WArgs& a, uint32_t ring, uint32_t bars, const int* s_int, const uint16_t* s_tok, int T,
                        int G, int NRBG, int xw, int T2, int NRBG2, int B2) {
  using C = WCfg<NC, KS, KPS, S, NTMAX, RW, EP>;
  static_assert(C::NXW * 32 == 64, "x mapping: 64 threads = 8 chunks x 8 row groups");
  constexpr int NRP = NTMAX / 8;   // rows per thread (n = n0 + 8 m)
  const int lane = threadIdx.x & 31, xt = xw * 32 + lane;
  const int cc = xt & 7, n0 = xt >> 3;               // this thread: 16-B chunk cc of rows n0, n0 + 8, ...
  const uint32_t xsw = (uint32_t)(((cc ^ n0) << 4) + n0 * 128);   // swizzled offset of (row n0, chunk cc); n & 7 = n0
  int u = 0, slot = 0;
  uint32_t ph = 0;
  int pe = -1;   // K2 DFL: expert whose K1 rows this thread already acquired
  int na = 0;    // next stage whose full arrival this warp has not made yet (arrivals are made in stage order)
  // all stages < u: wait for this thread's copies, proxy fence, one arrival per stage (lane 0 after __syncwarp)
  auto flush = [&]() {
    cp_wait<0>();
    fence_proxy_async();
    __syncwarp();
    if (lane == 0 && !(WSK_CTRL & 2))
      for (int v = na; v < u; v++) mbar_arrive(bars + 8u * (uint32_t)(v % S));
    na = u;
  };
  if (!GT && a.pdl && !a.dflow) griddep_wait();   // K2 without DFL: K1's inter complete + visible from here on
  // GT 2: phase A = K1 tasks (x = hidden rows), phase B = K2 tasks (x = inter rows, polled per expert: K1 tasks of
  // the expert, possibly of other CTAs of this grid, released; flush first, so this CTA's own phase A completes)
  for (int phz = 0; phz < (GT == 2 ? 2 : 1); phz++) {
  const bool k2 = GT == 0 || phz == 1;
  const __nv_bfloat16* xsrc = phz ? a.x2 : a.x;
  const int Tn = phz ? T2 : T, NRBGn = phz ? NRBG2 : NRBG;
  for (int t = phz ? B2 : (int)blockIdx.x; t < Tn; t += G) {
    const TaskInfo ti = decode_task(s_int, t, NRBGn);
    const int c0 = ti.tt * NTMAX;
    const int cn = min(ti.cnt - c0, NTMAX);
    const int ts = ti.tb + c0;
    const __nv_bfloat16* rp[NRP];   // this thread's row pointers (chunk cc included); nullptr past cn
#pragma unroll
    for (int m = 0; m < NRP; m++) {
      const int n = n0 + 8 * m;
      rp[m] = nullptr;
      if (n < cn) {
        const int row = k2 ? (int)s_tok[ts + n] : (int)(s_tok[ts + n] >> 3);   // K1: token, K2: pair
        rp[m] = xsrc + (size_t)row * HD + cc * 8;
      }
    }
    if (k2 && a.dflow && ti.e != pe) {   // K2 DFL: every K1 task of expert e released (acquire) before its rows
      const int need = ((ti.cnt + a.k1nt - 1) / a.k1nt) * a.k1nrbg;
      // before a poll that may block, signal every stage already issued (the consumers keep going meanwhile)
      if (__any_sync(0xffffffffu, ld_relaxed_gpu(a.rdy + ti.e) < need)) flush();
      wait_ready(a.rdy + ti.e, need);
      pe = ti.e;
    }
    for (int j = 0; j < C::SPT; j++, u++) {
      if (u >= S) mbar_wait(bars + 8u * (uint32_t)(S + slot), ph ^ 1u);
      const uint32_t xb = ring + (uint32_t)slot * (uint32_t)C::STB + (uint32_t)C::XOFF + xsw;
#pragma unroll
      for (int ksi = 0; ksi < KS; ksi++)
#pragma unroll
        for (int i = 0; i < KPS; i++) {
          const int ko = (ksi * C::KPW + j * KPS + i) * 64;
#pragma unroll
          for (int m = 0; m < NRP; m++)
            if (rp[m] != nullptr) cp_async16(xb + (uint32_t)((ksi * KPS + i) * C::XSUB + m * 1024), rp[m] + ko);
        }
      cp_commit();
      if (WSK_CTRL & 2) {
        __syncwarp();
        if (lane == 0) mbar_arrive(bars + 8u * (uint32_t)slot);
      } else if (u - C::XP >= na) {   // this thread's copies of stage u - XP have landed (<= XP groups pending)
        cp_wait<C::XP>();
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(bars + 8u * (uint32_t)((u - C::XP) % S));
        na = u - C::XP + 1;
      }
      if (++slot == S) {
        slot = 0;
        ph ^= 1u;
      }
    }
  }
  }
  flush();
}

// one task of consumer warpgroup c: 64 rows x KPW k64 steps x cn (<= NTC) tokens, then reduction + epilogue.
template <int NC, int KS, int KPS, int S, int NTMAX, int RW, int EP, int NTC, int PR, int GT>
KDEV void wsk_task(const WArgs& a, uint32_t ring, uint32_t bars, float* red, const uint16_t* s_tok, const TaskInfo& ti,
                   int cn, int ts, int u, int tc, int c, const float* gsc, void* out) {
  using C = WCfg<NC, KS, KPS, S, NTMAX, RW, EP>;
  const int lane = threadIdx.x & 31, w4 = (threadIdx.x >> 5) & 3, g = lane >> 2, tig = lane & 3;
  const int ltid = threadIdx.x & 127;
  const int rgi = c % C::RG, ksi = c / C::RG;
  float acc[RW][NTC / 2];   // RW adjacent 64-row tiles, same tokens / k-slice / B operand
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int i = 0; i < NTC / 2; i++) acc[r][i] = 0.f;
  uint32_t A0[RW][4][4], A1[RW][4][4];
  const uint32_t woff = (uint32_t)(c * C::WB + w4 * 512 + lane * 16);   // + r * WB1 + i * 2304: tile r, step i codes
  const uint32_t soff = (uint32_t)(c * C::WB + 2048 + w4 * 64 + g * 8); // + r * WB1 + i * 2304: tile r, step i scales
  const uint32_t xoff = (uint32_t)(C::XOFF + ksi * KPS * C::XSUB);
  if constexpr (PR == 1) {   // lab probe: stream only (wait every stage, release it; no LDS / decode / MMA / stores)
#pragma unroll 1
    for (int j = 0; j < C::SPT; j++) {
      const int v = u + j;
      mbar_wait(bars + 8u * (uint32_t)(v % S), (uint32_t)(v / S) & 1u);
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 8u * (uint32_t)(S + v % S));
    }
    (void)woff; (void)soff; (void)xoff; (void)red; (void)tc; (void)A0; (void)A1;
    return;
  }
  // r20 v2: warp-uniform stage cursor (slot / parity / base / x descriptor advanced once per stage, no div / mod per
  // step); per wgmma only a compile-time offset is added to the stage's descriptor (start address field, 16-B units).
  auto step = [&](uint32_t st, uint64_t dx, int i, int rel, uint32_t (&A)[RW][4][4], uint32_t (&Ap)[RW][4][4]) {
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const uint4 wv = lds128(st + woff + (uint32_t)(r * C::WB1 + i * 2304));
      const uint2 sv = lds64(st + soff + (uint32_t)(r * C::WB1 + i * 2304));
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t Sg, Sg8, a0, a1, a2, a3;
        scale2x(s < 2 ? sv.x : sv.y, s & 1, Sg, Sg8);
        dequant13(sel_word(wv, s), a0, a1, a2, a3);
        A[r][s][0] = hmul2(a0, Sg);
        A[r][s][1] = hmul2(a1, Sg8);
        A[r][s][2] = hmul2(a2, Sg);
        A[r][s][3] = hmul2(a3, Sg8);
      }
    }
#if WSK_HOPPER
    wg_fence();
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint64_t db = dx + (uint64_t)((i * C::XSUB + s * 32) >> 4);
#pragma unroll
      for (int r = 0; r < RW; r++) wgrs<NTC>(acc[r], A[r][s], db);
    }
    wg_commit();
    wg_wait<1>();
    fence_a<RW>(Ap);   // the previous step's A fragments were live until its wgmma group completed
    (void)st;
#else
    const uint32_t xs = st + xoff + (uint32_t)(i * C::XSUB);
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int jj = 0; jj < NTC / 8; jj++) {
        if (jj * 8 < cn) {
          const int n = jj * 8 + g;
          const uint32_t rowb = xs + (uint32_t)(n * 128 + tig * 4);
          const uint32_t b0 = lds32(rowb + (uint32_t)(((2 * s) ^ (n & 7)) << 4));
          const uint32_t b1 = lds32(rowb + (uint32_t)(((2 * s + 1) ^ (n & 7)) << 4));
#pragma unroll
          for (int r = 0; r < RW; r++) mma16816(&acc[r][4 * jj], A[r][s][0], A[r][s][1], A[r][s][2], A[r][s][3], b0, b1);
        }
      }
    }
    (void)Ap;
    (void)dx;
#endif
    if (rel >= 0 && !(WSK_CTRL & 1)) {   // every wgmma group of stage `rel` is complete (wait<1> above), its LDS consumed
      if (WSK_PFENCE) fence_proxy_async();
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 8u * (uint32_t)(S + rel));
    }
  };
  int slot = u % S;
  uint32_t ph = (uint32_t)(u / S) & 1u;
  int prev = -1;   // the previous stage of this task (the last stage of the previous task was released at its end)
  auto open_stage = [&](uint32_t& st, uint64_t& dx) {
    st = ring + (uint32_t)slot * (uint32_t)C::STB;
    mbar_wait(bars + 8u * (uint32_t)slot, ph);
    dx = wg_desc_x(st + xoff);
    if (WSK_CTRL & 1) {   // test only: release before reading (the producers may overwrite the slot under us)
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 8u * (uint32_t)(S + slot));
    }
  };
  auto next_stage = [&]() {
    prev = slot;
    if (++slot == S) {
      slot = 0;
      ph ^= 1u;
    }
  };
  if constexpr (KPS == 1) {
#pragma unroll 1
    for (int j = 0; j < C::SPT; j += 2) {
      uint32_t st;
      uint64_t dx;
      open_stage(st, dx);
      step(st, dx, 0, prev, A0, A1);
      next_stage();
      open_stage(st, dx);
      step(st, dx, 0, prev, A1, A0);
      next_stage();
    }
  } else {
#pragma unroll 1
    for (int j = 0; j < C::SPT; j++) {
      uint32_t st;
      uint64_t dx;
      open_stage(st, dx);
#pragma unroll
      for (int i = 0; i < KPS; i += 2) {
        step(st, dx, i, i == 0 ? prev : -1, A0, A1);
        step(st, dx, i + 1, -1, A1, A0);
      }
      next_stage();
    }
  }
#if WSK_HOPPER
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RW; r++) fence_f<NTC / 2>(acc[r]);
  fence_a<RW>(A0);
  fence_a<RW>(A1);
#endif
  if (WSK_PFENCE) fence_proxy_async();
  __syncwarp();
  if (lane == 0 && !(WSK_CTRL & 1)) mbar_arrive(bars + 8u * (uint32_t)(S + prev));
  if (a.slow > 0 && blockIdx.x % 5 == 3) __nanosleep((unsigned)a.slow * 1000u);   // test only: late inter stores
  if constexpr (EP == 1) {   // hand the accumulators to the epilogue warp (WG0 warp 3) and go on with the next task
    const int b = tc % C::NBUF, use = tc / C::NBUF;
    constexpr int PER = 128 * RW * (NTMAX / 2);   // per consumer: [r][i][128 threads]
    float* dst = red + ((size_t)(b * KS + ksi) * C::RG + rgi) * PER;
    const uint32_t rfull = bars + 8u * (uint32_t)(2 * S + b), rempty = bars + 8u * (uint32_t)(2 * S + C::NBUF + b);
    if (use > 0) mbar_wait(rempty, (uint32_t)(use - 1) & 1u);   // the epilogue warp is done with this buffer's last use
#pragma unroll
    for (int r = 0; r < RW; r++)
#pragma unroll
      for (int i = 0; i < NTC / 2; i++) dst[(r * (NTMAX / 2) + i) * 128 + ltid] = acc[r][i];
    mbar_arrive(rfull);   // release.cta: these stores -> the epilogue warp's reads after its wait
    (void)gsc; (void)out; (void)s_tok; (void)cn; (void)ts;
    return;
  }
  if constexpr (KS > 1) {
    const int b = tc % C::NBUF, use = tc / C::NBUF;
    constexpr int PER = 128 * RW * (NTMAX / 2);   // per consumer: [r][i][128 threads]
    float* rb = red + b * (KS - 1) * C::RG * PER;
    const uint32_t rfull = bars + 8u * (uint32_t)(2 * S + b), rempty = bars + 8u * (uint32_t)(2 * S + C::NBUF + b);
    if (ksi > 0) {
      if (use > 0) mbar_wait(rempty, (uint32_t)(use - 1) & 1u);   // the reader is done with this buffer's last use
      float* dst = rb + ((ksi - 1) * C::RG + rgi) * PER;
#pragma unroll
      for (int r = 0; r < RW; r++)
#pragma unroll
        for (int i = 0; i < NTC / 2; i++) dst[(r * (NTMAX / 2) + i) * 128 + ltid] = acc[r][i];
      mbar_arrive(rfull);
      return;
    }
    mbar_wait(rfull, (uint32_t)use & 1u);
#pragma unroll
    for (int k2 = 1; k2 < KS; k2++) {
      const float* src = rb + ((k2 - 1) * C::RG + rgi) * PER;
#pragma unroll
      for (int r = 0; r < RW; r++)
#pragma unroll
        for (int i = 0; i < NTC / 2; i++) acc[r][i] += src[(r * (NTMAX / 2) + i) * 128 + ltid];
    }
    mbar_arrive(rempty);
  }
  // epilogue (ksi == 0): rows g / g + 8 of row block rb (K1: gate / up -> inter column rb * 8 + g; K2: y rows
  // rb * 16 + g, + 8), tokens 8 jj + 2 tig + h
  const float gs = __ldg(gsc + ti.e);
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int rb = ((ti.rbg * C::RG + rgi) * RW + r) * 4 + w4;
#pragma unroll
    for (int jj = 0; jj < NTC / 8; jj++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = jj * 8 + 2 * tig + h;
        if (idx < cn) {
          const size_t p = (size_t)s_tok[ts + idx];
          if constexpr (GT) {
            const float gt = acc[r][4 * jj + h] * gs, up = acc[r][4 * jj + 2 + h] * gs;
            const float v = gt / (1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(out)[p * HD + (size_t)(rb * 8 + g)] = __float2bfloat16_rn(v);
          } else {
            float* y = reinterpret_cast<float*>(out) + p * HD + (size_t)(rb * 16 + g);
            y[0] = acc[r][4 * jj + h] * gs;
            y[8] = acc[r][4 * jj + 2 + h] * gs;
          }
        }
      }
    }
  }
  if (GT && a.dflow) {   // r20 DFL (K1): this thread's inter stores of the task precede its done arrival (release.cta)
    const int bd = tc % C::ND, k = tc / C::ND;
    const uint32_t done = bars + 8u * (uint32_t)(2 * S + 2 * C::NBUF + bd);
    const uint32_t dfree = bars + 8u * (uint32_t)(2 * S + 2 * C::NBUF + C::ND + bd);
    if (k > 0) mbar_wait(dfree, (uint32_t)(k - 1) & 1u);   // the release warp consumed this slot's previous phase
    mbar_arrive(done);
  }
}

// EP 1: WG0 warp 3 = the epilogue warp. Per task (the CTA's sequence, both phases): wait until every consumer thread
// handed its partial accumulators over (red_full), sum the KS k-slices, apply the epilogue (K1: SwiGLU -> inter bf16;
// K2: y fp32), free the buffer (red_empty), and for a K1 task with dflow release rdy[e] once: __syncwarp orders every
// lane's stores before lane 0's fence.acq_rel.gpu + relaxed add (the board's DFL pattern). The consumers never stall
// on reduction / epilogue work, and there is no done / dfree ring.
template <int NC, int KS, int KPS, int S, int NTMAX, int RW, int EP, int GT>
KDEV void wsk_epilogue(const WArgs& a, uint32_t bars, const float* red, const int* s_int, const uint16_t* s_tok, int T,
                       int G, int NRBG, int T2, int NRBG2, int B2) {
  using C = WCfg<NC, KS, KPS, S, NTMAX, RW, EP>;
  constexpr int PER = 128 * RW * (NTMAX / 2);
  const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  int tc = 0;
  auto run = [&](auto g1, int t0, int Tn, int NRBGn, const float* gsc, void* out, bool rel) {
    constexpr int G1 = decltype(g1)::value;
    for (int t = t0; t < Tn; t += G, tc++) {
      const TaskInfo ti = decode_task(s_int, t, NRBGn);
      const int c0 = ti.tt * NTMAX;
      const int cn = min(ti.cnt - c0, NTMAX);
      const int ts = ti.tb + c0;
      const int ntc = cn > 32 ? 64 : (cn > 16 ? 32 : (cn > 8 ? 16 : 8));   // = the consumers' NTC for this task
      const int b = tc % C::NBUF, use = tc / C::NBUF;
      mbar_wait(bars + 8u * (uint32_t)(2 * S + b), (uint32_t)use & 1u);
      const float* buf = red + (size_t)b * KS * C::RG * PER;
      const float gs = __ldg(gsc + ti.e);
      for (int rgi = 0; rgi < C::RG; rgi++)
#pragma unroll
        for (int r = 0; r < RW; r++)
#pragma unroll
          for (int m = 0; m < 4; m++) {   // source thread m * 32 + lane = warp m, same (g, tig) as this lane
            const int rb = ((ti.rbg * C::RG + rgi) * RW + r) * 4 + m;
            for (int jj = 0; jj < ntc / 8; jj++)
#pragma unroll
              for (int h = 0; h < 2; h++) {
                const int idx = jj * 8 + 2 * tig + h;
                if (idx < cn) {
                  float v0 = 0.f, v1 = 0.f;
#pragma unroll
                  for (int k = 0; k < KS; k++) {
                    const float* src = buf + (size_t)(k * C::RG + rgi) * PER + (size_t)(r * (NTMAX / 2)) * 128 + m * 32 + lane;
                    v0 += src[(4 * jj + h) * 128];
                    v1 += src[(4 * jj + 2 + h) * 128];
                  }
                  const size_t p = (size_t)s_tok[ts + idx];
                  if constexpr (G1) {
                    const float gt = v0 * gs, up = v1 * gs;
                    reinterpret_cast<__nv_bfloat16*>(out)[p * HD + (size_t)(rb * 8 + g)] =
                        __float2bfloat16_rn(gt / (1.f + __expf(-gt)) * up);
                  } else {
                    float* y = reinterpret_cast<float*>(out) + p * HD + (size_t)(rb * 16 + g);
                    y[0] = v0 * gs;
                    y[8] = v1 * gs;
                  }
                }
              }
          }
      // every lane's buffer reads and output stores of this task precede lane 0's operations below. A named barrier
      // private to this warp (id 1, 32 threads) instead of __syncwarp: ptxas lowers a converged __syncwarp to a bare
      // reconvergence, while BAR.SYNC stays explicit with its documented memory ordering among the participants
      // (r20 SASS audit, A-EP). No other warp uses barrier 1 (__syncthreads = 0 only before the role split).
      asm volatile("bar.sync 1, 32;" ::: "memory");
      if (lane == 0) {
        mbar_arrive(bars + 8u * (uint32_t)(2 * S + C::NBUF + b));
        if (G1 && rel) {
          fence_acq_rel_gpu();
          red_relaxed_add(a.rdy + ti.e, 1);
        }
      }
    }
  };
  if constexpr (GT == 1) {
    run(std::integral_constant<int, 1>{}, (int)blockIdx.x, T, NRBG, a.gsc, a.out, a.dflow != 0);
  } else if constexpr (GT == 0) {
    run(std::integral_constant<int, 0>{}, (int)blockIdx.x, T, NRBG, a.gsc, a.out, false);
  } else {
    run(std::integral_constant<int, 1>{}, (int)blockIdx.x, T, NRBG, a.gsc, a.out, a.dflow != 0);
    run(std::integral_constant<int, 0>{}, B2, T2, NRBG2, a.gsc2, a.out2, false);
  }
}

template <int NC, int KS, int KPS, int S, int NTMAX, int RW, int EP, int PR, int GT>
KDEV void wsk_consume(const WArgs& a, uint32_t ring, uint32_t bars, float* red, const int* s_int, const uint16_t* s_tok,
                      int T, int G, int NRBG, int T2, int NRBG2, int B2) {
  using C = WCfg<NC, KS, KPS, S, NTMAX, RW, EP>;
  const int c = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 7), 0) - 1;   // consumer index, warp-uniform
  int u = 0, tc = 0;
  // one phase of tasks; G1 = 1: gated K1 epilogue (SwiGLU -> inter bf16), 0: K2 epilogue (y fp32)
  auto run = [&](auto g1, int t0, int Tn, int NRBGn, const float* gsc, void* out) {
    constexpr int G1 = decltype(g1)::value;
    for (int t = t0; t < Tn; t += G, tc++, u += C::SPT) {
      const TaskInfo ti = decode_task(s_int, t, NRBGn);
      const int c0 = ti.tt * NTMAX;
      const int cn = min(ti.cnt - c0, NTMAX);
      const int ts = ti.tb + c0;
      if constexpr (NTMAX >= 64) {
        if (cn > 32) { wsk_task<NC, KS, KPS, S, NTMAX, RW, EP, 64, PR, G1>(a, ring, bars, red, s_tok, ti, cn, ts, u, tc, c, gsc, out); continue; }
      }
      if constexpr (NTMAX >= 32) {
        if (cn > 16) { wsk_task<NC, KS, KPS, S, NTMAX, RW, EP, 32, PR, G1>(a, ring, bars, red, s_tok, ti, cn, ts, u, tc, c, gsc, out); continue; }
      }
      if constexpr (NTMAX >= 16) {
        if (cn > 8) { wsk_task<NC, KS, KPS, S, NTMAX, RW, EP, 16, PR, G1>(a, ring, bars, red, s_tok, ti, cn, ts, u, tc, c, gsc, out); continue; }
      }
      wsk_task<NC, KS, KPS, S, NTMAX, RW, EP, 8, PR, G1>(a, ring, bars, red, s_tok, ti, cn, ts, u, tc, c, gsc, out);
    }
  };
  if constexpr (GT == 1) {
    run(std::integral_constant<int, 1>{}, (int)blockIdx.x, T, NRBG, a.gsc, a.out);
  } else if constexpr (GT == 0) {
    run(std::integral_constant<int, 0>{}, (int)blockIdx.x, T, NRBG, a.gsc, a.out);
  } else {   // fused: phase A (K1 tasks, releases) then phase B (K2 tasks, round robin continued after phase A's)
    run(std::integral_constant<int, 1>{}, (int)blockIdx.x, T, NRBG, a.gsc, a.out);
    run(std::integral_constant<int, 0>{}, B2, T2, NRBG2, a.gsc2, a.out2);
  }
}

template <int NC, int KS, int KPS, int S, int NTMAX, int RW, int EP, int MINB, int PR, int GT>
__global__ void __launch_bounds__((NC + 1) * 128, MINB) wsk_gemm(const __grid_constant__ WArgs a) {
  using C = WCfg<NC, KS, KPS, S, NTMAX, RW, EP>;
  extern __shared__ __align__(1024) uint8_t smem[];
  griddep_launch();
  const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t ring = (s0 + 1023u) & ~1023u;
  uint8_t* gb = smem + (ring - s0);
  const uint32_t bars = ring + (uint32_t)(S * C::STB);
  float* red = reinterpret_cast<float*>(gb + S * C::STB + C::NBAR * 8);
  uint8_t* rbase = gb + C::FIXED;
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(rbase);
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(rbase + SI_N * 4);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  const int NRBG = a.ntile / C::TPT;
  if (threadIdx.x == 0) {
    for (int i = 0; i < S; i++) {
      mbar_init(bars + 8u * (uint32_t)i, (uint32_t)(1 + C::NXW));   // weight producer (expect_tx) + x warps
      mbar_init(bars + 8u * (uint32_t)(S + i), (uint32_t)(NC * 4));
    }
    for (int i = 0; i < C::NBUF; i++) {
      // red_full: the writers' per-thread arrivals (EP 1: every consumer; EP 0: the ksi > 0 ones); red_empty: the
      // reader (EP 1: the epilogue warp's lane 0; EP 0: the ksi = 0 consumers, per thread)
      mbar_init(bars + 8u * (uint32_t)(2 * S + i),
                (uint32_t)(EP ? KS * C::RG * 128 : ((KS - 1) * C::RG * 128 > 0 ? (KS - 1) * C::RG * 128 : 1)));
      mbar_init(bars + 8u * (uint32_t)(2 * S + C::NBUF + i), (uint32_t)(EP ? 1 : C::RG * 128));
    }
    for (int i = 0; i < C::ND; i++) {
      mbar_init(bars + 8u * (uint32_t)(2 * S + 2 * C::NBUF + i), (uint32_t)(C::RG * 128));
      mbar_init(bars + 8u * (uint32_t)(2 * S + 2 * C::NBUF + C::ND + i), 1u);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  build_routing<(NC + 1) * 4>(a.ids, bs, a.lstart, a.lcount, NTMAX / 8, NRBG, s_mask, s_ids8, s_tok, s_int);  // ends with __syncthreads
  if constexpr (PR == 2) return;   // lab probe: launch + routing only (the per-CTA routing cost, BACKLOG M7)
  const int T = s_int[SI_T];
  const int G = gridDim.x;
  // GT 2: phase B (W2 tasks) over the same chunks with W2's row groups (T = chunks x NRBG)
  const int NRBG2 = GT == 2 ? a.ntile2 / C::TPT : 0;
  const int T2 = GT == 2 ? (T / NRBG) * NRBG2 : 0;
  // phase B continues phase A's round robin: CTA b's first phase-B task is the one after phase A's last over the grid
  // (phase A gives CTAs b < T % G one task more), so a CTA's tasks of both phases total ceil or floor of (T + T2) / G
  const int B2 = ((int)blockIdx.x - T % G + G) % G;
  if ((int)blockIdx.x >= T && (GT != 2 || B2 >= T2)) return;   // CTA-uniform, before the role split
  const int wsel = __shfl_sync(0xffffffffu, (int)(threadIdx.x >> 5), 0);   // warp index, provably warp-uniform
  if (wsel < 4) {
    if (wsel == 0) wsk_produce_w<NC, KS, KPS, S, NTMAX, RW, EP, GT>(a, ring, bars, s_int, T, G, NRBG, T2, NRBG2, B2);
    else if (wsel <= C::NXW)
      wsk_produce_x<NC, KS, KPS, S, NTMAX, RW, EP, GT>(a, ring, bars, s_int, s_tok, T, G, NRBG, wsel - 1, T2, NRBG2, B2);
    else if (EP == 1 && PR == 0 && wsel == 3)
      wsk_epilogue<NC, KS, KPS, S, NTMAX, RW, EP, GT>(a, bars, red, s_int, s_tok, T, G, NRBG, T2, NRBG2, B2);
    else if (EP == 0 && GT && wsel == 3 && a.dflow && (threadIdx.x & 31) == 0) {
      // r20 DFL release warp: per task of this CTA (in order) wait until every storing thread arrived, then one
      // gpu-scope release (fence.acq_rel.gpu + relaxed add, the board's DFL pattern); the board's K2 polls rdy[e]
      // until it reaches its K1 task count (k1_need = chunks x NRBG), the combine resets the counters.
      int tc = 0;
      for (int t = (int)blockIdx.x; t < T; t += G, tc++) {
        const int e = decode_task(s_int, t, NRBG).e;
        const int bd = tc % C::ND, k = tc / C::ND;
        mbar_wait(bars + 8u * (uint32_t)(2 * S + 2 * C::NBUF + bd), (uint32_t)k & 1u);
        fence_acq_rel_gpu();
        red_relaxed_add(a.rdy + e, 1);
        mbar_arrive(bars + 8u * (uint32_t)(2 * S + 2 * C::NBUF + C::ND + bd));
      }
    }
    return;
  }
  wsk_consume<NC, KS, KPS, S, NTMAX, RW, EP, PR, GT>(a, ring, bars, red, s_int, s_tok, T, G, NRBG, T2, NRBG2, B2);
}
}  // namespace wsk

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

typedef void (*WskFn)(wsk::WArgs);
struct WskVariant { WskFn fn; int nc, ks, kps, s, nt, minb, pr, gated, rw, ep, fixed; };
static const WskVariant WSK_VARIANTS[] = {
@@WSK_VARIANTS@@
};
static const int WSK_NVAR = sizeof(WSK_VARIANTS) / sizeof(WSK_VARIANTS[0]);

static int64_t wsk_smem_bytes(int vi, int64_t bs) {
  const WskVariant& v = WSK_VARIANTS[vi];
  const int64_t mw = (bs + 31) / 32;
  const int64_t route = wsk::SI_N * 4 + 32 * mw * 4 + 2 * ((bs * 8 + 7) & ~(int64_t)7) + bs * 8;
  return 1024 + (int64_t)v.fixed + ((route + 15) & ~(int64_t)15);
}
int wsk_num_variants() { return WSK_NVAR; }
std::vector<int64_t> wsk_variant_info(int64_t vi) {
  const WskVariant& v = WSK_VARIANTS[vi];
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, (const void*)v.fn));
  return {(int64_t)v.nc, (int64_t)v.ks, (int64_t)v.kps, (int64_t)v.s, (int64_t)v.nt, (int64_t)v.minb,
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes, (int64_t)v.fixed, (int64_t)v.pr, (int64_t)v.gated,
          (int64_t)v.rw, (int64_t)v.ep};
}
int64_t wsk_smem(int64_t vi, int64_t bs) { return wsk_smem_bytes((int)vi, bs); }
bool wsk_set_max_smem(int64_t vi, int64_t bytes) {
  cudaFuncAttributes at;
  if (cudaFuncGetAttributes(&at, (const void*)WSK_VARIANTS[vi].fn) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  int dev = 0, optin = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  const int64_t lim = (int64_t)optin - (int64_t)at.sharedSizeBytes;
  if (bytes > lim) bytes = lim;
  if (cudaFuncSetAttribute((const void*)WSK_VARIANTS[vi].fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}
int64_t wsk_fused(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor w13, torch::Tensor gs13, torch::Tensor x,
                  torch::Tensor inter, torch::Tensor w2, torch::Tensor gs2, torch::Tensor y, int64_t lstart,
                  int64_t lcount, int64_t ntile1, int64_t ntile2, torch::Tensor rdy, int64_t slow, int64_t k1nrbg_ovr,
                  int64_t coop) {
  // r20 stage 4: one persistent launch, phase A = K1 (releases rdy[e] per task), phase B = K2 (its x warps poll the
  // K1 tasks of each expert, possibly other CTAs'). r20 fb: coop 1 = cooperative launch (cudaLaunchAttributeCooperative,
  // valid in graphs): the driver guarantees every CTA of the grid (<= SMs x occupancy) co-resident, which the phase-B
  // polls need; a grid it cannot guarantee is refused at launch (nothing runs, rdy untouched) and the error code is
  // returned (cleared) so the caller can take the board path. Returns 0 on success.
  const WskVariant& v = WSK_VARIANTS[vi];
  TORCH_CHECK(v.gated == 2, "wsk_fused: fused variant (gated 2) required");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous(), "wsk: ids int32 contiguous");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(1) == wsk::HD, "wsk: x bf16 [*, 4096]");
  TORCH_CHECK(inter.scalar_type() == at::kBFloat16 && inter.is_contiguous() && inter.size(1) == wsk::HD, "wsk: inter");
  TORCH_CHECK(y.scalar_type() == at::kFloat && y.is_contiguous() && y.size(1) == wsk::HD, "wsk: y fp32");
  TORCH_CHECK(w13.is_contiguous() && w13.size(-1) == 2304 && w2.is_contiguous() && w2.size(-1) == 2304, "wsk: v3 weights");
  wsk::WArgs a;
  memset(&a, 0, sizeof(a));
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint8_t*>(w13.data_ptr());
  a.gsc = gs13.data_ptr<float>();
  a.out = inter.data_ptr();
  a.rdy = rdy.data_ptr<int>();
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.ntile = (int)ntile1;
  a.dflow = 1;
  a.slow = (int)slow;
  a.pdl = 0;
  a.k1nt = v.nt;
  a.k1nrbg = k1nrbg_ovr > 0 ? (int)k1nrbg_ovr : (int)ntile1 / ((v.nc / v.ks) * v.rw);   // override: test-only
  a.wq2 = reinterpret_cast<const uint8_t*>(w2.data_ptr());
  a.gsc2 = gs2.data_ptr<float>();
  a.x2 = reinterpret_cast<const __nv_bfloat16*>(inter.data_ptr());
  a.out2 = y.data_ptr();
  a.ntile2 = (int)ntile2;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)((v.nc + 1) * 128));
  cfg.dynamicSmemBytes = (size_t)wsk_smem_bytes((int)vi, a.bs);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeCooperative;
  attr[0].val.cooperative = 1;
  cfg.attrs = coop ? attr : nullptr;
  cfg.numAttrs = coop ? 1 : 0;
  void* args[] = {(void*)&a};
  const cudaError_t r = cudaLaunchKernelExC(&cfg, (const void*)v.fn, args);
  if (r != cudaSuccess) {
    (void)cudaGetLastError();   // launch-configuration errors are not sticky: clear, report, let the caller fall back
    return (int64_t)r;
  }
  return 0;
}
int64_t wsk_occupancy(int64_t vi, int64_t bs) {
  const WskVariant& v = WSK_VARIANTS[vi];
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, (v.nc + 1) * 128, (size_t)wsk_smem_bytes((int)vi, bs)) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void wsk_gemm(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor gsc,
              torch::Tensor x, torch::Tensor out, int64_t lstart, int64_t lcount, int64_t ntile, torch::Tensor rdy,
              int64_t dflow, int64_t slow, int64_t pdl, int64_t k1nt, int64_t k1nrbg) {
  const WskVariant& v = WSK_VARIANTS[vi];
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous(), "wsk: ids int32 contiguous");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 && x.size(1) == wsk::HD, "wsk: x bf16 [*, 4096]");
  TORCH_CHECK(out.scalar_type() == (v.gated ? at::kBFloat16 : at::kFloat) && out.is_contiguous() && out.size(1) == wsk::HD,
              "wsk: out [*, 4096] (K1 bf16 / K2 fp32)");
  TORCH_CHECK(v.gated || !dflow || k1nt > 0, "wsk: K2 dflow needs the K1 tiling");
  TORCH_CHECK(wq.is_contiguous() && wq.size(-1) == 2304, "wsk: v3 weights [*, 2304] contiguous");
  wsk::WArgs a;
  memset(&a, 0, sizeof(a));
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint8_t*>(wq.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.out = out.data_ptr();
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.ntile = (int)ntile;
  a.rdy = rdy.data_ptr<int>();
  a.dflow = dflow ? 1 : 0;
  a.slow = (int)slow;
  a.pdl = pdl ? 1 : 0;
  a.k1nt = (int)k1nt;
  a.k1nrbg = (int)k1nrbg;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)((v.nc + 1) * 128));
  cfg.dynamicSmemBytes = (size_t)wsk_smem_bytes((int)vi, a.bs);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  // K1 is the chain's first kernel: plain launch (stream order); K2: PDL (its x warps wait / poll before inter loads)
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  void* args[] = {(void*)&a};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, (const void*)v.fn, args));
}
"""
_WSK_PYBIND = r"""
m.def("wsk_num_variants", &wsk_num_variants);
m.def("wsk_variant_info", &wsk_variant_info);
m.def("wsk_smem", &wsk_smem);
m.def("wsk_set_max_smem", &wsk_set_max_smem);
m.def("wsk_occupancy", &wsk_occupancy);
m.def("wsk_gemm", &wsk_gemm);
m.def("wsk_fused", &wsk_fused);
"""


def _wsk_gen_rs():
    src = []
    for n in (8, 16, 32, 64):
        nr = n // 2
        regs = ", ".join("%" + str(i) for i in range(nr))
        cons = ", ".join('"+f"(d[' + str(i) + '])' for i in range(nr))
        src.append(
            "KDEV void wgrs_n" + str(n) + "(float* d, const uint32_t* a, uint64_t db) {\n"
            '  asm volatile("wgmma.mma_async.sync.aligned.m64n' + str(n) + 'k16.f32.bf16.bf16 {' + regs + '}, {%'
            + str(nr) + ", %" + str(nr + 1) + ", %" + str(nr + 2) + ", %" + str(nr + 3) + "}, %" + str(nr + 4)
            + ', 1, 1, 1, 0;\\n"\n'
            "               : " + cons + '\n               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));\n}\n')
    return "\n".join(src)


# (nc consumer warpgroups, ks k-slices, kps k64 steps per stage, s stages, ntmax pairs per task, minb CTAs/SM,
#  pr: 0 = the kernel, 1 = lab probe streaming weights + x only, no decode / MMA / stores, 2 = routing only)
WSK_VARIANTS = [(4, 4, 2, 5, 16, 1, 0)]
WSK_LOCAL_S = None      # tests: compile every variant with min(S, this) stages (sm_120: 99 KB shared memory)
WSK_LOCAL_KPS = None    # tests: ... and min(KPS, this) k64 steps per stage (local twins of judge-sized variants)
# per bucket: (wsk K1 variant key (nc, ks, kps, s, nt, minb, pr = 0), df); K2 / K3 = the bucket's board kernels;
# df 1 = DFL: wsk K1 releases rdy[e] per task, the board's DFL K2 polls (k1_need = chunks x NRBG), combine resets
WS_TABLE = {}
WS_MINBS = {}             # r20 fb: per bucket, the smallest bs that runs its WS entry (below: the r19 path; Kimi r20_fa)
WSK_COOP = 1              # r20 fb: fused grid launched cooperatively (guaranteed co-residency); 0 = ordinary launch
WSK_SWEEP = 1             # r20 fc: prepare launches every dispatchable size of a WS bucket once before enabling it
WSK_SLOW = 0              # test only (poison gate): consumers of every 5th CTA sleep this many us per task
WS_ALWAYS_BUILD = False   # lab: build + repack even with an empty table
_WSK = {}
_WSK_TEST = {}
WSK_DEFINES = ""         # test only: e.g. "#define WSK_CTRL 1\n" (sanitizer positive-control builds)           # test only (poison control): {'k2nrbg': n} understates K1's task count to wsk K2


def _wsk_s(s):
    return s if WSK_LOCAL_S is None else min(s, WSK_LOCAL_S)


def _wsk_norm(v):
    """(nc, ks, kps, s, nt, minb, pr[, gated = 1[, rw = 1[, ep = 0]]]) -> the 10-tuple (gated 1 = K1 W13 + SwiGLU,
    0 = K2 W2 -> y fp32, 2 = fused K1 + K2 persistent launch; rw = adjacent 64-row tiles per consumer warpgroup;
    ep 1 = WG0 warp 3 does the reduction / epilogue / DFL release, the consumers only hand over their accumulators)."""
    v = tuple(v)
    return v + (1, 1, 0)[len(v) - 7:] if len(v) < 10 else v


def _wsk_key(v):
    nc, ks, kps, s, nt, minb, pr, gt, rw, ep = _wsk_norm(v)
    if WSK_LOCAL_KPS is not None:
        kps = min(kps, WSK_LOCAL_KPS)
    return (nc, ks, kps, _wsk_s(s), nt, minb, pr, gt, rw, ep)


def _wsk_source():
    lines = []
    for v in WSK_VARIANTS:
        nc, ks, kps, s, nt, minb, pr, gt, rw, ep = _wsk_key(v)
        lines.append(f"  {{(WskFn)wsk::wsk_gemm<{nc},{ks},{kps},{s},{nt},{rw},{ep},{minb},{pr},{gt}>, {nc}, {ks}, {kps}, "
                     f"{s}, {nt}, {minb}, {pr}, {gt}, {rw}, {ep}, wsk::WCfg<{nc},{ks},{kps},{s},{nt},{rw},{ep}>::FIXED}},")
    return WSK_DEFINES + _WSK_CUDA.replace("@@WGRS@@", _wsk_gen_rs()).replace("@@WSK_VARIANTS@@", "\n".join(lines))


def _wsk_vid(key):
    return [_wsk_norm(v) for v in WSK_VARIANTS].index(_wsk_norm(key))


def _wsk_build():
    if "ext" in _WSK:
        return _WSK["ext"]
    from torch.utils.cpp_extension import load_inline

    if os.environ.get("MOE_ARCH"):  # compile-only checks without touching the GPU
        major, minor = (int(c) for c in os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    garch = f"{major}{minor}" + ("a" if major == 9 else "")   # wgmma needs sm_90a
    src = _wsk_source()
    h = hashlib.sha1((src + garch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = os.path.join(tempfile.gettempdir(), f"moe_wsk_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"moe_wsk_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _WSK_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _WSK["ext"] = ext
    _WSK["arch"] = garch
    _log(f"[wsk] build {time.time() - t0:.1f}s sm_{garch} variants={len(WSK_VARIANTS)}")
    return ext


def _wsk_repack(state, weights, names=("w13", "w2")):
    """Lossless permutation of mkw's copies (themselves permutations of the given NVFP4 bytes): codes
    [e][nrb][k64][512 B] and scales [e][nrb][k64][64 B] -> [e][tile = nrb / 4][k64][4 rb x 512 B codes | 4 rb x 64 B]
    (one 2304-B block per (64-row tile, k64), one bulk copy per consumer per stage)."""
    for name in names:
        q, s = state.get("kw_" + name + "_q"), state.get("kw_" + name + "_s")
        if q is None:   # mkw prepare did not run (or failed): build the mkw copy here
            qs, ss = [], []
            for e in range(LOCAL0, LOCAL0 + NLOCAL):
                qe, se = _mkw_repack_one(weights[name][e], weights[name + "_sf"][e], name == "w13")
                qs.append(qe)
                ss.append(se)
            q, s = torch.stack(qs), torch.stack(ss)
            del qs, ss
        ne, nrb = q.shape[0], q.shape[1]
        assert nrb % 4 == 0
        qb = q.contiguous().view(torch.uint8).view(ne, nrb // 4, 4, 64, 512).permute(0, 1, 3, 2, 4)
        sb = s.contiguous().view(torch.uint8).view(ne, nrb // 4, 4, 64, 64).permute(0, 1, 3, 2, 4)
        state["ws_" + name] = torch.cat((qb.reshape(ne, nrb // 4, 64, 2048), sb.reshape(ne, nrb // 4, 64, 256)),
                                        dim=3).contiguous()
        state["ws_" + name + "_ntile"] = nrb // 4
    state["ws_ntile"] = state["ws_w13_ntile"]


def _wsk_grid(state, vi, bs):
    return _num_sms() * max(1, state["ws_occ"][vi].get(bs, 1))


def _wsk_k1(state, vi, ids, x, inter, lstart, lcount, grid=None, df=0):
    _WSK["ext"].wsk_gemm(vi, grid or _wsk_grid(state, vi, ids.shape[0]), ids, state["ws_w13"], state["w13_gs"], x,
                         inter, lstart, lcount, state["ws_w13_ntile"], state["rdy"], int(df), int(WSK_SLOW), 0, 0, 0)


def _wsk_k2(state, vi, ids, inter, y, lstart, lcount, k1key, df=0, pdl=True, grid=None):
    """wsk K2 (W2 -> y fp32), PDL launch: its x warps run griddepcontrol.wait (df 0) or poll rdy[e] up to wsk K1's
    task count ceil(cnt / k1 ntmax) x k1 NRBG (df 1) before their first inter load; the weight producer streams W2 from
    the start."""
    k1 = _wsk_norm(k1key)
    _WSK["ext"].wsk_gemm(vi, grid or _wsk_grid(state, vi, ids.shape[0]), ids, state["ws_w2"], state["w2_gs"], inter, y,
                         lstart, lcount, state["ws_w2_ntile"], state["rdy"], int(df), 0, 1 if pdl else 0,
                         k1[4], _WSK_TEST.get("k2nrbg", state["ws_w13_ntile"] // ((k1[0] // k1[1]) * k1[8])))


def _ws_nrbg(state, key):
    k = _wsk_norm(key)
    return state["ws_ntile"] // ((k[0] // k[1]) * k[8])   # row groups per expert = ntile / (RG x RW)


def _ws_k2_df(state, spec, bs, ids, inter, y, lstart, lcount, key, df, nrbg=None):
    """The bucket's board K2 with its DFL poll against wsk K1's tiling: k1_need(e) = ceil(cnt / ntmax) x NRBG
    (nt8 = ntmax / 8, adapt 0) = the number of wsk K1 tasks of expert e, each released once (= _gemm2 otherwise)."""
    k, c = spec[1], spec[2]
    v2 = _vid(*k[:5], 0, 0, *k[5:])
    z = state["zrow"]
    il = "j" if _is_il2(v2) else "i" if _is_il(v2) else ""
    _EXT.gemm(v2, _grid(v2, bs, c), ids, state["w2_q" + il], state["w2_s" + il], state["w2_gs"], inter, y, z, lstart,
              lcount, state["w2_nrb"], True, 0, 0, 0, 0, state["w2_q"], state["w2_s"], state["w2_nrb"], 0, 0,
              0, z, z, z, z, df, state["rdy"], key[4] // 8, 0, _ws_nrbg(state, key) if nrbg is None else nrbg, 0)


class _WskRefused(RuntimeError):
    """The fused cooperative launch was refused (nothing ran, rdy untouched): the caller takes the r19 path."""


def _ws_fused1_core(x, ids, state, key, inter, y, lstart, lcount):
    vi = _wsk_vid(key)
    rc = _WSK["ext"].wsk_fused(vi, _wsk_grid(state, vi, x.shape[0]), ids, state["ws_w13"], state["w13_gs"], x, inter,
                               state["ws_w2"], state["w2_gs"], y, lstart, lcount, state["ws_w13_ntile"],
                               state["ws_w2_ntile"], state["rdy"], int(WSK_SLOW), int(_WSK_TEST.get("k2nrbg", 0)),
                               int(WSK_COOP))
    if rc:
        raise _WskRefused(f"wsk fused launch refused: cudaError {rc}")


def _ws_hybrid(x, ids, topw, state, ent, lstart, lcount):
    """("HW", thr, fused key, hot K1 mkw key, hot K2 mkw key): r19's hot / cold split with the cold experts (<= thr
    distinct tokens) on the fused wsk kernel and the hot ones on mkw: mkw_split (hot routes -> -1) -> wsk fused on the
    cold ids (plain launch; DFL inside the grid) -> mkw K1 hot (PDL, exit wait) -> mkw K2 hot (PDL, waits before its
    inter loads and before exit) -> combine (PDL, resets the 32 counters). The mkw kernels' waits make every later
    griddepcontrol.wait imply the whole chain before it is complete (as in r19's hybrid); all wsk CTAs are resident
    before any mkw CTA can start, so no cross-kernel spin can block a wsk CTA."""
    _, thr, fkey, hk1, hk2 = ent
    bs = x.shape[0]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    ids_cold = torch.empty_like(ids)
    _MKW["ext"].mkw_split(ids, lstart, lcount, int(thr), ids_cold)
    _ws_fused1_core(x, ids_cold, state, fkey, inter, y, lstart, lcount)
    _mkw_gemm(state, _mkw_vid(hk1, True), ids, x, inter, lstart, lcount, True, 3, hthr=int(thr))
    _mkw_gemm(state, _mkw_vid(hk2, False), ids, inter, y, lstart, lcount, False, 1, hthr=int(thr))
    _EXT.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, True, state["rdy"], 32)
    return out


def _ws_fused1(x, ids, topw, state, key, lstart, lcount):
    """r20 stage 4: one persistent wsk launch (gated 2: K1 tasks, then K2 tasks through the same ring; DFL rdy
    release / poll inside the grid) -> combine (PDL, resets the 32 counters)."""
    bs = x.shape[0]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    _ws_fused1_core(x, ids, state, key, inter, y, lstart, lcount)
    _EXT.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, True, state["rdy"], 32)
    return out


def _ws_fused(x, ids, topw, state, ent, lstart, lcount):
    """ent = (wsk K1 key, df[, wsk K2 key]). Without a K2 key, K2 = the bucket's board K2. df 0: wsk K1 (plain launch) -> the bucket's board K2 (PDL, DF off: griddepcontrol.wait
    before inter loads) -> combine (PDL, nrdy 0: no DF counter touched). df 1: wsk K1 releases rdy[e] per task -> the
    bucket's board DFL K2 (PDL, polls rdy[e] per task instead of the wait) -> combine (PDL, resets the 32 counters)."""
    if ent[0] == "F":   # ("F", fused key)
        return _ws_fused1(x, ids, topw, state, ent[1], lstart, lcount)
    if ent[0] == "HW":  # ("HW", thr, fused key, hot mkw K1 key, hot mkw K2 key)
        return _ws_hybrid(x, ids, topw, state, ent, lstart, lcount)
    key, df = ent[0], ent[1]
    k2key = ent[2] if len(ent) > 2 else None
    bs = x.shape[0]
    tb = DEFAULTS[_bucket(bs)]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    dfk = (_dfl(tb[4]) or 17) if df else 0
    _wsk_k1(state, _wsk_vid(key), ids, x, inter, lstart, lcount, df=1 if df else 0)
    if k2key is not None:   # r20 stage 3: wsk K2 (DFL poll against wsk K1's tiling, or the PDL wait)
        _wsk_k2(state, _wsk_vid(k2key), ids, inter, y, lstart, lcount, key, df=1 if df else 0)
    elif dfk:
        _ws_k2_df(state, ("b", tb[2], tb[3]), bs, ids, inter, y, lstart, lcount, key, dfk)
    else:
        _kw_k2(state, ("b", tb[2], tb[3]), bs, ids, inter, y, lstart, lcount, True)
    _EXT.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, True, state["rdy"],
                 32 if (dfk or (k2key is not None and df)) else 0)
    return out


def _wsk_prepare(state, weights, table=None):
    """Build + repack + per-bucket self-test (eager vs the fp32 torch path, graph capture / replay vs eager) of every
    WS_TABLE entry; a failing entry's bucket keeps r19's path. Any exception: wsk off."""
    t0 = time.time()
    state["ws"] = {}
    state["ws_mx"] = {}
    table = dict(WS_TABLE if table is None else table)
    if (not table and not WS_ALWAYS_BUILD) or not state.get("sf_fast", False):
        _log(f"[wsk] off (table {len(table)} entries, sf_fast={state.get('sf_fast')})")
        return
    try:
        ext = _wsk_build()
        dev = weights["w13"].device
        smax = int(getattr(torch.cuda.get_device_properties(dev), "shared_memory_per_block_optin", 227 * 1024))
        occ = {}
        info = []
        for vi in range(ext.wsk_num_variants()):
            need = ext.wsk_smem(vi, BS_CHUNK)
            ok = ext.wsk_set_max_smem(vi, min(need, smax))
            occ[vi] = {}
            if ok:
                for b in range(1, BS_CHUNK + 1):
                    if ext.wsk_smem(vi, b) <= smax:
                        o = int(ext.wsk_occupancy(vi, b))
                        if o <= 0:
                            break
                        occ[vi][b] = o
            vi_info = ext.wsk_variant_info(vi)
            info.append(f"#{vi}{tuple(WSK_VARIANTS[vi])}:{vi_info[6]}r{vi_info[7]}L/"
                        f"{ext.wsk_smem(vi, 32) // 1024}KB@32/occ{occ[vi].get(32, 0)}")
        state["ws_occ"] = occ
        _log("[wsk] " + " ".join(info))
        _wsk_repack(state, weights)
        torch.cuda.synchronize()
        _log(f"[wsk] repack {time.time() - t0:.1f}s")
        worst = 0.0
        for b, ent in sorted(table.items()):
            try:
                if ent[0] in ("F", "HW"):
                    fk = ent[1] if ent[0] == "F" else ent[2]
                    vis = [_wsk_vid(fk)]
                    if _wsk_norm(fk)[7] != 2:
                        raise RuntimeError("entry: F / HW key must be a fused variant (gated 2)")
                    if ent[0] == "HW":   # the hot side needs mkw built (r19's prepare ran first) and runnable at the bucket
                        if "ext" not in _MKW or not state.get("kw_occ"):
                            raise RuntimeError("HW entry: mkw unavailable")
                        for hk, g in ((ent[3], True), (ent[4], False)):
                            if state["kw_occ"][_mkw_vid(hk, g)].get(min(int(b * 1.41), BS_CHUNK), 0) <= 0:
                                raise RuntimeError("HW entry: mkw hot kernel not runnable at the bucket's top size")
                else:
                    vis = [_wsk_vid(ent[0])] + ([_wsk_vid(ent[2])] if len(ent) > 2 and ent[2] is not None else [])
                    if _wsk_norm(WSK_VARIANTS[vis[0]])[7] != 1 or (len(vis) > 1 and _wsk_norm(WSK_VARIANTS[vis[1]])[7] != 0):
                        raise RuntimeError("entry: K1 key must be gated, K2 key non-gated")
                lo = max(1, int(b / 1.42) + 1, WS_MINBS.get(b, 1)) if b > 1 else 1
                hi = min(int(b * 1.41), BS_CHUNK)
                mx = min(max([bb for bb in occ[vi] if bb <= BS_CHUNK], default=0) for vi in vis)
                if mx < hi:
                    raise RuntimeError(f"not runnable above bs {mx} (shared memory)")
                sizes = sorted({lo, min(max(lo, b), hi), hi})   # bucket 1: just [1] (lo = hi = 1)
                for bs, dist in [(sizes[0], "normal"), (sizes[len(sizes) // 2], "skewed"), (sizes[-1], "normal")]:
                    d = _synth(bs, 4343 + bs, dist, dev)
                    ref = _ref_out(d, weights)
                    got = _ws_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ent, 0, 32)
                    torch.cuda.synchronize()
                    err = _rel(got, ref)
                    if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                        raise RuntimeError(f"self-test bs={bs} {dist}: rel err {err:.3e}")
                    worst = max(worst, err)
                d = _synth(b, 778 + b, "normal", dev)
                run = lambda: _ws_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ent, 0, 32)
                ref = run().float()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    run()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    o = run()
                g.replay()
                g.replay()
                torch.cuda.synchronize()
                err = _rel(o, ref)
                if not err < 1e-3:
                    raise RuntimeError(f"graph replay differs: {err:.2e}")
                del g
                if int(state["rdy"].abs().sum()) != 0:
                    raise RuntimeError("DF counters not reset")
                if WSK_SWEEP:
                    # r20 fc: every size kernel_fn can dispatch to this entry is launched once, eagerly, with its exact
                    # grid before the bucket is enabled. A refused cooperative launch (or any launch error) keeps the
                    # r19 path here, so no launch that could be refused ever reaches a CUDA-graph capture (a refusal
                    # inside a capture would invalidate it). Each output is checked against the r19 path.
                    dsz = [bb for bb in range(1, BS_CHUNK + 1) if _bucket(bb) == b and WS_MINBS.get(b, 0) <= bb <= mx]
                    if dsz:
                        dd = _synth(dsz[-1], 991 + b, "normal", dev)
                        sw = 0.0
                        for bb in dsz:
                            xx = dd["hidden_states"][:bb]
                            ii = dd["topk_ids"][:bb].contiguous()
                            ww = dd["topk_weights"][:bb].contiguous()
                            got = _ws_fused(xx, ii, ww, state, ent, 0, 32)
                            e19 = _rel(got, _run_chunk_r19(xx, ii, ww, state, 0, 32))
                            if not (e19 < 1e-2) or not bool(torch.isfinite(got).all()):
                                raise RuntimeError(f"sweep bs={bb}: rel err vs r19 {e19:.3e}")
                            sw = max(sw, e19)
                        torch.cuda.synchronize()
                        if int(state["rdy"].abs().sum()) != 0:
                            raise RuntimeError("sweep: DF counters not reset")
                        _log(f"[wsk] bucket {b}: sweep bs {dsz[0]}-{dsz[-1]} ({len(dsz)} sizes) launched, worst vs r19 "
                             f"{sw:.1e}")
                state["ws_mx"][b] = mx
                state["ws"][b] = ent
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                state["rdy"].zero_()
                _log(f"[wsk] bucket {b} keeps the r19 path ({type(e).__name__}: {str(e)[:200]})")
        _log(f"[wsk] prepare {time.time() - t0:.1f}s buckets {sorted(state['ws'])} worst rel err {worst:.2e}")
    except Exception as e:  # noqa: BLE001
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        state["ws"] = {}
        state["rdy"].zero_()
        _log(f"[wsk] unavailable ({type(e).__name__}): {str(e)[:600]}")


_prepare_r19fc = prepare


def prepare(weights):
    state = _prepare_r19fc(weights)
    if state.get("mode") == "fused":
        _wsk_prepare(state, weights)
    return state


_run_chunk_r19 = _run_chunk


def _run_chunk(x, ids, topw, state, lstart, lcount):
    try:
        ws = state.get("ws")
        if ws:
            b = _bucket(x.shape[0])
            ent = ws.get(b)
            if ent is not None and WS_MINBS.get(b, 0) <= x.shape[0] <= state["ws_mx"].get(b, 0):   # shape-only guards
                try:
                    return _ws_fused(x, ids, topw, state, ent, lstart, lcount)
                except _WskRefused as e:   # nothing launched: the r19 path is safe; say so once
                    if not state.get("ws_refused_logged"):
                        state["ws_refused_logged"] = True
                        _log(f"[wsk] {e}; bucket {b} runs the r19 path")
        return _run_chunk_r19(x, ids, topw, state, lstart, lcount)
    except Exception:
        # a launch failing between a DF K1 (counters released) and the combine (counters reset) must not leave rdy
        # non-zero for the next call (Grok's r19_fc low 3); zero_ is stream-ordered after the kernels in flight
        try:
            state["rdy"].zero_()
        except Exception:  # noqa: BLE001
            pass
        raise
