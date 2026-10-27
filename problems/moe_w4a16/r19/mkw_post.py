
# =============================================================================================== r19: mkw
# mkw = prefill r10 F4's "ckw" decode-once NVFP4 expert GEMM pair on Hopper RS-wgmma, ported to this problem's interface.
# A task = (local expert, row group of NCW x RW x 64 weight rows, chunk of <= NTMAX of the expert's pairs); the row
# group's weights are decoded once per chunk into registers (wgmma A operand) and multiplied with all of the chunk's
# tokens at once (wgmma B: a 128B-swizzled K-major smem tile, N = 16 / 32 / 64 / 128). S-stage cp.async ring (x tile +
# codes + scales per k64 step), one __syncthreads per step. Routing: the board kernels' build_routing (same pairs, same
# order, same first-slot rule for a token that routes twice to one expert), recomputed by every CTA; inter / y are the
# board's [bs * 8, HD] pair-indexed buffers, so K3 (moe_combine) is the board's and either GEMM can be the board's.
# Weights: a second, lossless copy of the same NVFP4 bytes in the natural-k fragment order (_mkw_repack_one: per
# 16-row block and k64 step, lane (g, tig) holds one uint4 = the 4 k16 slices of its A fragment; the 8 E2M1 codes of a
# word placed by the board's L13 POS table, decoded by the board's dequant13); scales as given (E4M3 bytes, permuted).
# Off Hopper (the local sm_120 test GPU) each wgmma runs as mma.sync over the same smem tile (local tests only).
_MKW_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace mkw {
constexpr int HD = 4096;
constexpr int NK64 = 64;
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MKW_HOPPER 1
#else
#define MKW_HOPPER 0
#endif
#define KDEV __device__ __forceinline__

KDEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
KDEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
KDEV void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
KDEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
KDEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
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
KDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
KDEV uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// board layout L13: a0 = (q << 2) & M, a1 = (q << 6) & M, a2 = rotl(q, 12) & M, a3 = (q & 0x81808180) | (rotl(q, 8) & 0x00400040)
KDEV void dequant13(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  a0 = (q << 2) & M;
  a1 = (q << 6) & M;
  a2 = __funnelshift_l(q, q, 12) & M;
  a3 = (q & 0x81808180u) | (__funnelshift_l(q, q, 8) & 0x00400040u);
}
KDEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
// fast scale path (every scale byte 0 or a positive normal E4M3; prepare checks sf_fast): bytes {2cp, 2cp+1} -> bf16x2 {S_g}, {S_g8}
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

#if MKW_HOPPER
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
  if constexpr (N == 16) wgrs_n16(d, a, db);
  else if constexpr (N == 32) wgrs_n32(d, a, db);
  else if constexpr (N == 64) wgrs_n64(d, a, db);
  else wgrs_n128(d, a, db);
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

// s_int layout (= the board's)
constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132, SI_N = 164;

// The board's deterministic routing (build_routing, non-adaptive, every warp): per local expert the sorted list of
// pairs p = t*8+s (s = the token's first slot of that expert); active experts in id order; per active expert
// ceil(cnt / (8 * NT8)) chunks; T = total chunks x NRBG tasks. Same result in every CTA.
template <int NW>
KDEV void build_routing(const int* __restrict__ ids, int bs, int lstart, int lcount, int NT8, int NRBG, int hthr,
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
    int c = s_int[SI_CNT + lane];
    if (hthr > 0 && c <= hthr) {   // r19 hybrid: this kernel runs only the experts with more than hthr pairs
      c = 0;
      s_int[SI_CNT + lane] = 0;
    }
    const int incl = warp_incl_scan(c);
    s_int[SI_TOKB + lane] = incl - c;
    if (lane == 31) s_int[SI_TOKB + 32] = incl;
    const int w = NT8;
    const int nt = (c + 8 * w - 1) / (8 * w);
    const unsigned act = __ballot_sync(0xffffffffu, c > 0);
    const int idx = __popc(act & ((1u << lane) - 1u));
    const int tincl = warp_incl_scan(nt);
    if (c > 0) {
      s_int[SI_ACTE + idx] = lane;
      s_int[SI_ACTTB + idx] = tincl - nt;
      s_int[SI_ACTW + idx] = w;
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

// task t -> active expert (by acttb), then (row group, chunk) with the chunk fastest (= the board's decode_task)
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

struct Args {
  const int* ids;             // [bs * 8] global expert ids
  const uint4* wq;            // codes [32][nrb][64][32] uint4
  const uint4* wsf;           // scales [32][nrb][64][4] uint4 (64 B per (row block, k64))
  const float* gsc;           // [32] global scale * 256
  const __nv_bfloat16* x;     // K1: hidden [bs, HD]; K2: inter [bs * 8, HD] (written by the previous kernel)
  void* out;                  // K1: inter bf16 [bs * 8, HD]; K2: y fp32 [bs * 8, HD] (pair-indexed rows)
  int bs, lstart, lcount, nrb, pdl;
  int pdlx;                   // 1: every CTA executes griddepcontrol.wait before it exits (PDL chain transitivity)
  int hthr;                   // > 0: only experts with more than hthr pairs (hybrid hot side)
};

template <int NCW, int RW, int NTMAX>
struct Cfg {
  static constexpr int NTH = NCW * 128;
  static constexpr int RBC = NCW * RW * 4;  // 16-row blocks per task
  static constexpr int XB = NTMAX * 128;    // x tile bytes per stage
  static constexpr int WB = RBC * 512;      // code bytes per stage
  static constexpr int SB = RBC * 64;       // scale bytes per stage
  static constexpr int STB = ((XB + WB + SB + 1023) / 1024) * 1024;
};

// one task: RBC row blocks x cn (<= NTC) pairs (s_tok[ts ..]) over the full K, then the epilogue.
// wfirst (K2 under PDL, the CTA's first task): the first P stages' weights are issued before griddepcontrol.wait,
// their x (K1's inter) only after it; the extra P commit groups keep wait_group<P-1> exact (see the NOTES guide).
template <int NCW, int RW, int NTC, int NTMAX, int S, bool GATED>
KDEV void mkw_pass(const Args& a, uint32_t sbase, const uint16_t* s_tok, int e, int cn, int ts, int rbt0, float gs,
                   bool wfirst) {
  using C = Cfg<NCW, RW, NTMAX>;
  constexpr int NTH = C::NTH, XB = C::XB, WB = C::WB, STB = C::STB;
  constexpr int P = S - 2;  // stages in flight ahead of the one being consumed (slot k-2 is refilled at step k)
  constexpr int XCH = (NTC * 8 + NTH - 1) / NTH;
  static_assert(S >= 4 && NK64 % 2 == 0, "stages");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cw = warp >> 2, w4 = warp & 3;
  const int g = lane >> 2, tig = lane & 3;
  __syncthreads();  // every warp is done with the previous task's stages (its wgmma groups waited, its lds done)
  const __nv_bfloat16* xsrc[XCH];
  uint32_t xdst[XCH];
#pragma unroll
  for (int i = 0; i < XCH; i++) {
    const int ch = tid + i * NTH;
    const int n = ch >> 3, cc = ch & 7;
    xsrc[i] = nullptr;
    xdst[i] = (uint32_t)(n * 128 + ((cc ^ (n & 7)) << 4));
    if (ch < NTC * 8 && n < cn) {
      const int p = (int)s_tok[ts + n];
      const int row = GATED ? (p >> 3) : p;
      xsrc[i] = a.x + (size_t)row * HD + cc * 8;
    }
  }
  const uint4* wq[RW];
  const uint4* wsc[RW];
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int rb = rbt0 + (cw * RW + r) * 4 + w4;
    wq[r] = a.wq + ((size_t)e * a.nrb + rb) * (NK64 * 32) + lane;
    wsc[r] = a.wsf + ((size_t)e * a.nrb + rb) * (NK64 * 4) + (lane & 3);
  }
  auto issue_x = [&](int k, int slot) {
    const uint32_t st = sbase + (uint32_t)(slot * STB);
#pragma unroll
    for (int i = 0; i < XCH; i++)
      if (xsrc[i] != nullptr) cp_async16(st + xdst[i], xsrc[i] + k * 64);
  };
  auto issue_w = [&](int k, int slot) {
    const uint32_t st = sbase + (uint32_t)(slot * STB);
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      cp_async16(st + (uint32_t)(XB + bi * 512 + lane * 16), wq[r] + k * 32);
      if (lane < 4) cp_async16(st + (uint32_t)(XB + WB + bi * 64 + lane * 16), wsc[r] + k * 4);
    }
  };
  float acc[RW][NTC / 2];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int i = 0; i < NTC / 2; i++) acc[r][i] = 0.f;
  uint32_t A0[RW][4][4], A1[RW][4][4];
  if (wfirst) {
#pragma unroll
    for (int i = 0; i < P; i++) {
      issue_w(i, i);
      cp_commit();
    }
    griddep_wait();  // K1's inter complete and visible from here on (x loads below are cp.async, after this asm)
#pragma unroll
    for (int i = 0; i < P; i++) {
      issue_x(i, i);
      cp_commit();
    }
  } else {
#pragma unroll
    for (int i = 0; i < P; i++) {
      issue_x(i, i);
      issue_w(i, i);
      cp_commit();
    }
  }
  auto step = [&](int k, uint32_t (&A)[RW][4][4], uint32_t (&Ap)[RW][4][4]) {
    cp_wait<P - 1>();
    fence_async_smem();  // this thread's cp.async writes of stage k -> visible to the async proxy (wgmma)
    __syncthreads();     // stage k complete for every thread; every warpgroup is past step k-1's wait<1> (k-2 done)
    if (k + P < NK64) {
      issue_x(k + P, (k + P) % S);
      issue_w(k + P, (k + P) % S);
    }
    cp_commit();
    const uint32_t st = sbase + (uint32_t)((k % S) * STB);
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      const uint4 wv = lds128(st + (uint32_t)(XB + bi * 512 + lane * 16));
      const uint2 sv = lds64(st + (uint32_t)(XB + WB + bi * 64 + g * 8));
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
#if MKW_HOPPER
    wg_fence();
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint64_t db = wg_desc(st + (uint32_t)(s * 32));
#pragma unroll
      for (int r = 0; r < RW; r++) wgrs<NTC>(acc[r], A[r][s], db);
    }
    wg_commit();
    wg_wait<1>();
    fence_a<RW>(Ap);  // step k-1's A fragments were live until its wgmma group completed
#else
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
      for (int j = 0; j < NTC / 8; j++) {
        if (j * 8 < cn) {
          const int n = j * 8 + g;
          const uint32_t rowb = st + (uint32_t)(n * 128 + tig * 4);
          const uint32_t b0 = lds32(rowb + (uint32_t)(((2 * s) ^ (n & 7)) << 4));
          const uint32_t b1 = lds32(rowb + (uint32_t)(((2 * s + 1) ^ (n & 7)) << 4));
#pragma unroll
          for (int r = 0; r < RW; r++) mma16816(&acc[r][4 * j], A[r][s][0], A[r][s][1], A[r][s][2], A[r][s][3], b0, b1);
        }
      }
    }
    (void)Ap;
#endif
  };
#pragma unroll 1
  for (int k = 0; k < NK64; k += 2) {
    step(k, A0, A1);
    step(k + 1, A1, A0);
  }
#if MKW_HOPPER
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RW; r++) fence_f<NTC / 2>(acc[r]);
  fence_a<RW>(A0);
  fence_a<RW>(A1);
#endif
  cp_wait<0>();
  // epilogue: rows g (gate / out row) and g + 8 (up / out row + 8) of each row block, tokens 8j + 2 tig + h
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int rb = rbt0 + (cw * RW + r) * 4 + w4;
#pragma unroll
    for (int j = 0; j < NTC / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = j * 8 + 2 * tig + h;
        if (idx < cn) {
          const size_t p = (size_t)s_tok[ts + idx];
          if (GATED) {
            const float gt = acc[r][4 * j + h] * gs, up = acc[r][4 * j + 2 + h] * gs;
            const float v = gt / (1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(a.out)[p * HD + rb * 8 + g] = __float2bfloat16_rn(v);
          } else {
            float* y = reinterpret_cast<float*>(a.out) + p * HD + rb * 16 + g;
            y[0] = acc[r][4 * j + h] * gs;
            y[8] = acc[r][4 * j + 2 + h] * gs;
          }
        }
      }
    }
  }
}

// static task order: CTA b runs tasks b, b + G, ... (tasks: active expert, row group, chunk; chunk fastest)
template <int NCW, int RW, int NTMAX, int S, bool GATED, int MINB>
__global__ void __launch_bounds__(NCW * 128, MINB) mkw_gemm(Args a) {
  extern __shared__ __align__(1024) uint8_t smem[];
  using C = Cfg<NCW, RW, NTMAX>;
  griddep_launch();
  const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sbase = (s0 + 1023u) & ~1023u;
  uint8_t* rbase = smem + (sbase - s0) + (size_t)S * C::STB;   // routing area after the stage ring
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(rbase);
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(rbase + SI_N * 4);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  const int tpe = a.nrb / C::RBC;
  build_routing<NCW * 4>(a.ids, bs, a.lstart, a.lcount, NTMAX / 8, tpe, a.hthr, s_mask, s_ids8, s_tok, s_int);
  const int T = s_int[SI_T];
  const int G = gridDim.x;
  bool first = true;
  for (int t = (int)blockIdx.x; t < T; t += G) {
    const TaskInfo ti = decode_task(s_int, t, tpe);
    const int c0 = ti.tt * NTMAX;
    const int cn = min(ti.cnt - c0, NTMAX);
    const int ts = ti.tb + c0;
    const int rbt0 = ti.rbg * C::RBC;
    const float gs = __ldg(a.gsc + ti.e);
    const bool wf = first && a.pdl != 0;
    first = false;
    if constexpr (NTMAX >= 128) {
      if (cn > 64) { mkw_pass<NCW, RW, 128, NTMAX, S, GATED>(a, sbase, s_tok, ti.e, cn, ts, rbt0, gs, wf); continue; }
    }
    if constexpr (NTMAX >= 64) {
      if (cn > 32) { mkw_pass<NCW, RW, 64, NTMAX, S, GATED>(a, sbase, s_tok, ti.e, cn, ts, rbt0, gs, wf); continue; }
    }
    if constexpr (NTMAX >= 32) {
      if (cn > 16) { mkw_pass<NCW, RW, 32, NTMAX, S, GATED>(a, sbase, s_tok, ti.e, cn, ts, rbt0, gs, wf); continue; }
    }
    mkw_pass<NCW, RW, 16, NTMAX, S, GATED>(a, sbase, s_tok, ti.e, cn, ts, rbt0, gs, wf);
  }
  // a CTA that exits without waiting would let this grid complete before its PDL predecessor; the next kernel's
  // griddepcontrol.wait must imply every earlier kernel of the chain is complete
  if (a.pdlx) griddep_wait();
}

// r19 hybrid: ids with the hot experts' (more than thr distinct tokens) routes masked to -1 (non-local), for the
// board kernels of the cold side. One CTA; the count rule = build_routing's (distinct tokens per expert).
__global__ void __launch_bounds__(1024) mkw_split(const int* __restrict__ ids, int bs, int lstart, int lcount, int thr,
                                                  int* __restrict__ ids_cold) {
  __shared__ int cnt[32];
  const int tid = threadIdx.x;
  if (tid < 32) cnt[tid] = 0;
  __syncthreads();
  for (int t = tid; t < bs; t += blockDim.x) {
    int ev[8];
#pragma unroll
    for (int s = 0; s < 8; s++) ev[s] = __ldg(ids + t * 8 + s) - lstart;
#pragma unroll
    for (int s = 0; s < 8; s++) {
      bool first = (unsigned)ev[s] < (unsigned)lcount;
#pragma unroll
      for (int s2 = 0; s2 < s; s2++) first = first && ev[s2] != ev[s];
      if (first) atomicAdd(&cnt[ev[s]], 1);
    }
  }
  __syncthreads();
  for (int p = tid; p < bs * 8; p += blockDim.x) {
    const int id = __ldg(ids + p);
    const int e = id - lstart;
    ids_cold[p] = ((unsigned)e < (unsigned)lcount && cnt[e] > thr) ? -1 : id;
  }
}
}  // namespace mkw

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

typedef void (*MkwFn)(mkw::Args);
struct MkwVariant { MkwFn fn; int ncw, rw, nt, s, gated, minb; };
static const MkwVariant MKW_VARIANTS[] = {
@@MKW_VARIANTS@@
};
static const int MKW_NVAR = sizeof(MKW_VARIANTS) / sizeof(MKW_VARIANTS[0]);

static int64_t mkw_smem_bytes(int vi, int64_t bs) {
  const MkwVariant& v = MKW_VARIANTS[vi];
  const int64_t rbc = v.ncw * v.rw * 4;
  const int64_t stb = ((v.nt * 128 + rbc * 576 + 1023) / 1024) * 1024;
  const int64_t mw = (bs + 31) / 32;
  const int64_t route = mkw::SI_N * 4 + 32 * mw * 4 + 2 * ((bs * 8 + 7) & ~(int64_t)7) + bs * 8;
  return 1024 + v.s * stb + ((route + 15) & ~(int64_t)15);
}
int mkw_num_variants() { return MKW_NVAR; }
std::vector<int64_t> mkw_variant_info(int64_t vi) {
  const MkwVariant& v = MKW_VARIANTS[vi];
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, (const void*)v.fn));
  return {(int64_t)v.ncw, (int64_t)v.rw, (int64_t)v.nt, (int64_t)v.s, (int64_t)v.gated, (int64_t)v.minb,
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes};
}
int64_t mkw_smem(int64_t vi, int64_t bs) { return mkw_smem_bytes((int)vi, bs); }
bool mkw_set_max_smem(int64_t vi, int64_t bytes) {
  // clamp to what the device allows next to the kernel's static shared memory
  cudaFuncAttributes at;
  if (cudaFuncGetAttributes(&at, (const void*)MKW_VARIANTS[vi].fn) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  int dev = 0, optin = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  const int64_t lim = (int64_t)optin - (int64_t)at.sharedSizeBytes;
  if (bytes > lim) bytes = lim;
  if (cudaFuncSetAttribute((const void*)MKW_VARIANTS[vi].fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}
int64_t mkw_occupancy(int64_t vi, int64_t bs) {
  const MkwVariant& v = MKW_VARIANTS[vi];
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.ncw * 128, (size_t)mkw_smem_bytes((int)vi, bs)) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void mkw_gemm(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gsc,
              torch::Tensor x, torch::Tensor out, int64_t lstart, int64_t lcount, int64_t nrb, int64_t pdl,
              int64_t hthr) {
  // pdl: 0 = plain launch; 1 = PDL launch, K2 waits (griddepcontrol.wait) before its first inter load and every CTA
  // waits before it exits; 3 = PDL launch, exit wait only (a kernel that reads nothing its predecessor writes);
  // 2 = test-only negative control: PDL launch without any wait (never used by kernel_fn)
  const MkwVariant& v = MKW_VARIANTS[vi];
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous(), "mkw: ids int32 contiguous");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(1) == mkw::HD, "mkw: x bf16 [*, 4096]");
  TORCH_CHECK(out.is_contiguous() && out.size(1) == mkw::HD, "mkw: out [*, 4096]");
  TORCH_CHECK(out.scalar_type() == (v.gated ? at::kBFloat16 : at::kFloat), "mkw: out dtype");
  mkw::Args a;
  a.ids = ids.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = out.data_ptr();
  a.bs = (int)ids.size(0);
  a.lstart = (int)lstart;
  a.lcount = (int)lcount;
  a.nrb = (int)nrb;
  a.pdl = pdl == 1 ? 1 : 0;
  a.pdlx = (pdl == 1 || pdl == 3) ? 1 : 0;
  a.hthr = (int)hthr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3((unsigned)(v.ncw * 128));
  cfg.dynamicSmemBytes = (size_t)mkw_smem_bytes((int)vi, a.bs);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  void* args[] = {(void*)&a};
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, (const void*)v.fn, args));
}
void mkw_split(torch::Tensor ids, int64_t lstart, int64_t lcount, int64_t thr, torch::Tensor ids_cold) {
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() && ids_cold.is_contiguous(), "mkw_split: int32");
  const int bs = (int)ids.size(0);
  mkw::mkw_split<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), bs, (int)lstart, (int)lcount,
                                                                   (int)thr, ids_cold.data_ptr<int>());
  C10_CUDA_CHECK(cudaGetLastError());
}
"""
_MKW_PYBIND = r"""
m.def("mkw_num_variants", &mkw_num_variants);
m.def("mkw_variant_info", &mkw_variant_info);
m.def("mkw_smem", &mkw_smem);
m.def("mkw_set_max_smem", &mkw_set_max_smem);
m.def("mkw_occupancy", &mkw_occupancy);
m.def("mkw_gemm", &mkw_gemm);
m.def("mkw_split", &mkw_split);
"""


def _mkw_gen_rs():
    """RS wgmma wrappers: D[64 x N] += A[64 x 16] (bf16, 4 registers per thread) * B[N x 16]^T (K-major smem)."""
    src = []
    for n in (16, 32, 64, 128):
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


# (ncw consumer warpgroups, rw 64-row blocks per warpgroup, ntmax pairs per task, stages, gated, minb CTAs/SM)
MKW_VARIANTS = [(2, 1, 64, 8, 1, 1), (2, 1, 64, 8, 0, 1)]
MKW_LOCAL_S = None      # tests: compile every variant with min(S, this) stages (sm_120: 99 KB shared memory)
MKW_MAX_BS = 2048       # an all-mkw entry of the largest bucket runs bs <= this in one pass (the board: 1024-chunks)
# per bucket: (K1, K2); "w" = mkw variant key (ncw, rw, nt, s, minb), "b" = a board kernel (DEFAULTS-style key, cps)
KW_TABLE = {}               # KW_BIG (> max(BUCKETS)): an all-mkw entry for BS_CHUNK < bs <= its max, one pass
KW_BIG = 2048
KW_MINBS = {}              # bucket -> smallest bs of that bucket that takes its kw entry (the rest: board path)
MKW_ALWAYS_BUILD = False   # lab: build + repack even with an empty table
_MKW = {}


def _mkw_s(s):
    return s if MKW_LOCAL_S is None else min(s, MKW_LOCAL_S)


def _mkw_source():
    lines = []
    for ncw, rw, nt, s, gated, minb in MKW_VARIANTS:
        lines.append(f"  {{(MkwFn)mkw::mkw_gemm<{ncw},{rw},{nt},{_mkw_s(s)},{'true' if gated else 'false'},{minb}>, "
                     f"{ncw}, {rw}, {nt}, {_mkw_s(s)}, {gated}, {minb}}},")
    return _MKW_CUDA.replace("@@WGRS@@", _mkw_gen_rs()).replace("@@MKW_VARIANTS@@", "\n".join(lines))


def _mkw_vid(key, gated):
    ncw, rw, nt, s, minb = key
    return MKW_VARIANTS.index((ncw, rw, nt, s, int(gated), minb))


def _mkw_build():
    if "ext" in _MKW:
        return _MKW["ext"]
    from torch.utils.cpp_extension import load_inline

    if os.environ.get("MOE_ARCH"):  # compile-only checks without touching the GPU
        major, minor = (int(c) for c in os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    garch = f"{major}{minor}" + ("a" if major == 9 else "")   # wgmma needs sm_90a
    src = _mkw_source()
    h = hashlib.sha1((src + garch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = os.path.join(tempfile.gettempdir(), f"moe_mkw_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"moe_mkw_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _MKW_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _MKW["ext"] = ext
    _MKW["arch"] = garch
    _log(f"[mkw] build {time.time() - t0:.1f}s sm_{garch} variants={len(MKW_VARIANTS)}")
    return ext


def _mkw_repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb, 64, 32, 4],
    scales uint8 [nrb, 64, 64]). Lossless permutation of the NVFP4 bytes: rows in the board's order (gated: blocks of
    8 gate + 8 up rows), k natural (k = 64 q + 16 s + 8 hk + 2 tig + e), the 8 codes of a word placed by the board's
    L13 POS table; codes of groups whose scale is 0 are zeroed (their values are 0, as in the board's repack)."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == HD
    dev = w.device
    order = _row_order(R, gated, dev)
    w = w[order]
    sfb = sf.view(torch.uint8)[order]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K)
    codes = codes * (sfb != 0).repeat_interleave(16, dim=1).to(torch.uint8)
    nrb = R // 16
    c = codes.view(nrb, 2, 8, 64, 4, 2, 4, 2)                 # rb, mh, g, q, s, hk, tig, e
    c = c.permute(0, 3, 2, 6, 4, 1, 5, 7).reshape(nrb, 64, 32, 4, 8)  # rb, q, lane (g, tig), s, (mh, hk, e)
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for mh in range(2):
        for hk in range(2):
            for e in range(2):
                o = 2 * hk + mh  # a0 (g, k), a1 (g+8, k), a2 (g, k+8), a3 (g+8, k+8)
                code = c[..., mh * 4 + hk * 2 + e].to(torch.int64)
                for b in range(4):
                    word |= ((code >> b) & 1) << POS[o][e][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 64, 4).permute(0, 3, 2, 4, 1).reshape(nrb, 64, 64).contiguous()  # rb, q, (g, s, mh)
    return word, s


def _mkw_repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q = None
        s = None
        for i, e in enumerate(range(start, start + count)):
            qe, se = _mkw_repack_one(weights[name][e], weights[name + "_sf"][e], gated)
            if q is None:
                q = torch.empty((count,) + tuple(qe.shape), dtype=qe.dtype, device=qe.device)
                s = torch.empty((count,) + tuple(se.shape), dtype=se.dtype, device=se.device)
            q[i].copy_(qe)
            s[i].copy_(se)
            del qe, se
        out["kw_" + name + "_q"] = q
        out["kw_" + name + "_s"] = s
        out["kw_" + name + "_nrb"] = q.shape[1]
    return out


def _mkw_grid(state, vi, bs):
    return _num_sms() * max(1, state["kw_occ"][vi].get(bs, 1))


def _mkw_gemm(state, vi, ids, x, out, lstart, lcount, gated, pdl, grid=None, hthr=0):
    n = "w13" if gated else "w2"
    _MKW["ext"].mkw_gemm(vi, grid or _mkw_grid(state, vi, ids.shape[0]), ids, state["kw_" + n + "_q"],
                         state["kw_" + n + "_s"], state[n + "_gs"], x, out, lstart, lcount, state["kw_" + n + "_nrb"],
                         int(pdl), int(hthr))


def _kw_k1(state, spec, bs, ids, x, inter, lstart, lcount):
    if spec[0] == "w":
        _mkw_gemm(state, _mkw_vid(spec[1], True), ids, x, inter, lstart, lcount, True, False)
    else:
        k, c = spec[1], spec[2]
        vi = _vid(*k[:5], 1, 0, *k[5:])
        _gemm1(state, vi, _grid(vi, bs, c), ids, x, inter, lstart, lcount, False, 0, 0, 0, 0, 0, 0)


def _kw_k2(state, spec, bs, ids, inter, y, lstart, lcount, pdl=True):
    if spec[0] == "w":
        _mkw_gemm(state, _mkw_vid(spec[1], False), ids, inter, y, lstart, lcount, False, pdl)
    else:
        k, c = spec[1], spec[2]
        vi = _vid(*k[:5], 0, 0, *k[5:])
        _gemm2(state, vi, _grid(vi, bs, c), ids, inter, y, lstart, lcount, pdl, 0, 0, 0, 0)


def _kw_specs(kw):
    """(spec, gated) of every GEMM a kw entry launches. Entries: (K1 spec, K2 spec), or the hybrid
    ("H", thr, cold K1 board spec, cold K2 board spec, hot K1 mkw key, hot K2 mkw key[, cold pdl field]); a cold pdl
    field with DF bits runs the cold board pair with its DFL dataflow (K1 releases, K2 polls, combine resets)."""
    if kw[0] == "H":
        return [(kw[2], True), (kw[3], False), (("w", kw[4]), True), (("w", kw[5]), False)]
    return [(kw[0], True), (kw[1], False)]


def _kw_fused(x, ids, topw, state, kw, lstart, lcount):
    """K1 / K2 per the kw entry (mkw or board kernels, board kernels without DF), K3 = the board's combine (PDL).
    No DF counters are touched on this path (combine runs with nrdy 0).
    Hybrid: split (hot routes masked) -> board K1 cold -> board K2 cold (PDL) -> mkw K1 hot (PDL, exit wait) ->
    mkw K2 hot (PDL, waits before its inter loads and before exit) -> combine (PDL). The mkw kernels always wait, so
    each griddepcontrol.wait implies the whole chain before it is complete even when a board kernel had no task."""
    bs = x.shape[0]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    df = 0
    if kw[0] == "H":
        thr = int(kw[1])
        ids_cold = torch.empty_like(ids)
        _MKW["ext"].mkw_split(ids, lstart, lcount, thr, ids_cold)
        dfp = int(kw[6]) if len(kw) > 6 else 0
        df, fl = _dfl(dfp), _dff(dfp)
        if df:   # cold pair with the board's DFL dataflow (DFL builds; the combine below resets the counters)
            k, c = kw[2][1], kw[2][2]
            v1 = _vid(*k[:5], 1, 0, *k[5:])
            _gemm1(state, v1, _grid(v1, bs, c), ids_cold, x, inter, lstart, lcount, False, 0, 0, 0, 0, 0, 0,
                   dflow=df, dfl=fl)
            k, c = kw[3][1], kw[3][2]
            v2 = _vid(*k[:5], 0, 0, *k[5:])
            _gemm2(state, v2, _grid(v2, bs, c), ids_cold, inter, y, lstart, lcount, True, 0, 0, 0, 0, dflow=df, v1=v1)
        else:
            _kw_k1(state, kw[2], bs, ids_cold, x, inter, lstart, lcount)
            _kw_k2(state, kw[3], bs, ids_cold, inter, y, lstart, lcount, True)
        _mkw_gemm(state, _mkw_vid(kw[4], True), ids, x, inter, lstart, lcount, True, 3, hthr=thr)
        _mkw_gemm(state, _mkw_vid(kw[5], False), ids, inter, y, lstart, lcount, False, 1, hthr=thr)
    else:
        _kw_k1(state, kw[0], bs, ids, x, inter, lstart, lcount)
        _kw_k2(state, kw[1], bs, ids, inter, y, lstart, lcount, True)
    _EXT.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, True, state["rdy"], 32 if df else 0)
    return out


def _kw_allw(kw):
    return all(sp[0] == "w" for sp, _ in _kw_specs(kw))


def _bucket(bs):
    return min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))


def _kw_ok_spec(spec, gated):
    if spec[0] != "w":
        return True
    try:
        _mkw_vid(spec[1], gated)
        return True
    except ValueError:
        return False


def _mkw_prepare(state, weights, table=None):
    """Build + repack + per-bucket self-test (eager vs the fp32 torch path, then graph capture / replay vs eager) of
    every kw entry; a failing entry's bucket keeps the board path. Any exception: mkw off, board path everywhere."""
    t0 = time.time()
    state["kw"] = {}
    state["kw_mx"] = {}
    table = dict(KW_TABLE if table is None else table)
    if (not table and not MKW_ALWAYS_BUILD) or not state.get("sf_fast", False):
        _log(f"[mkw] off (table {len(table)} entries, sf_fast={state.get('sf_fast')})")
        return
    try:
        ext = _mkw_build()
        dev = weights["w13"].device
        smax = int(getattr(torch.cuda.get_device_properties(dev), "shared_memory_per_block_optin", 227 * 1024))
        occ = {}
        info = []
        for vi in range(ext.mkw_num_variants()):
            need = ext.mkw_smem(vi, MKW_MAX_BS)
            ok = ext.mkw_set_max_smem(vi, min(need, smax))
            occ[vi] = {}
            if ok:
                for b in range(1, MKW_MAX_BS + 1):
                    if ext.mkw_smem(vi, b) <= smax:
                        o = int(ext.mkw_occupancy(vi, b))
                        if o <= 0:
                            break   # shared memory only grows with bs
                        occ[vi][b] = o
            vi_info = ext.mkw_variant_info(vi)
            info.append(f"#{vi}{tuple(MKW_VARIANTS[vi])}:{vi_info[6]}r{vi_info[7]}L/"
                        f"{ext.mkw_smem(vi, 256) // 1024}KB@256/occ{occ[vi].get(256, 0)}")
        state["kw_occ"] = occ
        _log("[mkw] " + " ".join(info))
        state.update(_mkw_repack(weights, LOCAL0, NLOCAL))
        torch.cuda.synchronize()
        _log(f"[mkw] repack {time.time() - t0:.1f}s")

        def runnable(spec, bs, gated):
            if spec[0] != "w":
                vi = _vid(*spec[1][:5], 1 if gated else 0, 0, *spec[1][5:])
                return bs <= BS_CHUNK and _smem_ok(vi, bs)   # board kernels: shared memory sized for BS_CHUNK
            vi = _mkw_vid(spec[1], gated)
            return occ[vi].get(bs, 0) > 0

        worst = 0.0
        for b, kw in sorted(table.items()):
            try:
                if not all(_kw_ok_spec(sp, g) for sp, g in _kw_specs(kw)):
                    raise RuntimeError("variant not compiled")
                # largest bs this entry can launch (shared memory grows with bs); the bucket's own range must fit
                mx = 0
                while mx < MKW_MAX_BS and all(runnable(sp, mx + 1, g) for sp, g in _kw_specs(kw)):
                    mx += 1
                if b == KW_BIG:   # one pass above BS_CHUNK, up to mx (kernel_fn checks kw_mx)
                    if not (_kw_allw(kw) and mx > BS_CHUNK):
                        raise RuntimeError(f"one-pass entry not all-mkw or not runnable above {BS_CHUNK} (max {mx})")
                    lo, hi = BS_CHUNK + 1, mx
                else:
                    lo = max(max(1, int(b / 1.42) + 1) if b > 1 else 1, KW_MINBS.get(b, 0))
                    hi = min(int(b * 1.41), BS_CHUNK)
                    if mx < hi:
                        raise RuntimeError(f"not runnable above bs {mx} (shared memory)")
                    mx = min(mx, BS_CHUNK)
                sizes = sorted({lo, min(max(lo, b), hi), hi})
                for bs, dist in [(sizes[0], "normal"), (sizes[1], "skewed"), (sizes[-1], "normal")]:
                    d = _synth(bs, 4242 + bs, dist, dev)
                    ref = _ref_out(d, weights)
                    got = _kw_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, kw, 0, 32)
                    torch.cuda.synchronize()
                    err = _rel(got, ref)
                    if not (err < 1e-2) or not bool(torch.isfinite(got).all()):
                        raise RuntimeError(f"self-test bs={bs} {dist}: rel err {err:.3e}")
                    worst = max(worst, err)
                # graph capture + 2 replays == eager
                gb = min(max(b, KW_MINBS.get(b, 0)), mx)
                d = _synth(gb, 777 + gb, "normal", dev)
                run = lambda: _kw_fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, kw, 0, 32)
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
                state["kw_mx"][b] = mx
                state["kw"][b] = kw
            except Exception as e:  # noqa: BLE001
                torch.cuda.synchronize()
                state["rdy"].zero_()
                _log(f"[mkw] bucket {b} keeps the board path ({type(e).__name__}: {str(e)[:200]})")
        _log(f"[mkw] prepare {time.time() - t0:.1f}s buckets {sorted(state['kw'])} worst rel err {worst:.2e}")
    except Exception as e:  # noqa: BLE001
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        state["kw"] = {}
        state["rdy"].zero_()
        _log(f"[mkw] unavailable ({type(e).__name__}): {str(e)[:600]}")


_prepare_r18 = prepare


def prepare(weights):
    state = _prepare_r18(weights)
    if state.get("mode") == "fused":
        _mkw_prepare(state, weights)
    return state


def _run_chunk(x, ids, topw, state, lstart, lcount):
    bs = x.shape[0]
    kw = state.get("kw")
    if kw:
        b = _bucket(bs)
        e = kw.get(b)
        if e is not None and KW_MINBS.get(b, 0) <= bs <= state["kw_mx"].get(b, 0):   # shape-only guards
            return _kw_fused(x, ids, topw, state, e, lstart, lcount)
    return _fused(x, ids, topw, state, _pick(state, bs), lstart, lcount)


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"]
    lstart, lcount = cfg["local_start"], cfg["local_count"]
    ok = (state["mode"] == "fused" and lstart == LOCAL0 and 0 < lcount <= NLOCAL and x.shape[-1] == HD
          and cfg["d_expert"] == HD and data["topk_ids"].shape[-1] == 8)
    if not ok:
        if state["mode"] == "sgl" and lstart == LOCAL0 and lcount == NLOCAL:
            return _sgl_kernel(data, state["sgl"])
        return _torch_path(data, state["weights"])
    x = x.contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous()
    topw = data["topk_weights"].to(torch.float32).contiguous()
    bs = x.shape[0]
    if bs <= BS_CHUNK:
        return _run_chunk(x, ids, topw, state, lstart, lcount)
    kw = state.get("kw")
    e = kw.get(KW_BIG) if kw else None
    if e is not None and bs <= state["kw_mx"].get(KW_BIG, 0):
        return _kw_fused(x, ids, topw, state, e, lstart, lcount)   # r19: one pass (each weight read once)
    outs = []
    for i in range(0, bs, BS_CHUNK):
        j = min(bs, i + BS_CHUNK)
        outs.append(_run_chunk(x[i:j], ids[i:j], topw[i:j], state, lstart, lcount))
    return torch.cat(outs, 0)
