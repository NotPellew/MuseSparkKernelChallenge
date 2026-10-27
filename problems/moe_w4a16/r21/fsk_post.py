# =============================================================================================== r21: fsk
# fsk = fused split-K strip engine for small batches (DESIGN_r21.md). One persistent CTA per SM (16 consumer warps +
# 1 TMA producer warp). The touched experts' inter columns (16-column granules, 256 per (virtual) expert) are split
# into equal contiguous ranges, one per CTA. For each segment (one virtual expert's columns [c0, c1)) the CTA runs
# phase A: W13 gate/up rows of those columns over all K (warp w = k-slice w, its x fragments in registers; one 36,864-B
# stage = one row block; partials reduced in-CTA in fixed order + SwiGLU -> inter in shared memory) and phase B:
# W2[:, c0:c1] for all 4096 output rows (warp w = 4 row blocks of each 64-row-block batch), writing a partial y per
# segment into a fixed slot. No cross-CTA dependency in the main kernel. Two small PDL kernels then sum each virtual
# expert's slots in fixed order per (token, column chunk); the last CTA of a token normalizes + combines (fsk_comb).
# Weights: two lossless permutations of the board's L13 repack (FA: [e][rb][super-step][2048 B codes | 256 B
# scales]; FB: [e][batch][k32 chunk][warp][1024 B codes | 128 B scales]).
_FSK_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef FSK_SPIN
#define FSK_SPIN 26   // bounded mbarrier spins: trap after 2^FSK_SPIN failed tries
#endif
namespace fsk {
#define FDEV __device__ __forceinline__
constexpr int HD = 4096;
constexpr int NCW = 16;                 // consumer warps
constexpr int NTHR = (NCW + 1) * 32;    // + 1 TMA producer warp
constexpr int STAGE = 36864;            // one W13 row block over all K, or 2 W2 k32 chunks of one 64-rb batch
constexpr int CHB = 18432;              // FB bytes per (batch, chunk)
constexpr int WB = 1152;                // FB bytes per (batch, chunk, warp): 1024 codes + 128 scales
constexpr int NT = 8;                   // tokens per virtual expert (one n8 MMA tile)
constexpr int RED_SLOT = NCW * 512;     // phase-A partials of one row block (16 warps x 32 lanes x 4 floats)
constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_ACTW = 132,
              SI_N = 164;
constexpr int FIX_BARS = 256, FIX_INT = 1024, FIX_SEG = 2048;

FDEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }
FDEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
FDEV uint32_t cvta_s(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
FDEV void mbar_init(uint32_t a, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory"); }
FDEV void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
FDEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
FDEV bool mbar_try(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
FDEV void mbar_wait(uint32_t a, uint32_t parity) {
  uint32_t n = 0;
  while (!mbar_try(a, parity)) {
    if (++n > (1u << FSK_SPIN)) __trap();
  }
}
FDEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
FDEV uint32_t atom_add_acqrel_s(uint32_t a, uint32_t v) {
  uint32_t old;
  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(a), "r"(v) : "memory");
  return old;
}
FDEV void sts32v(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
FDEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
FDEV uint64_t pol_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
FDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
FDEV uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a) : "memory");
  return r;
}
FDEV uint2 lds64(uint32_t a) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a) : "memory");
  return r;
}
FDEV void sts128f(uint32_t a, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" ::"r"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
FDEV float4 lds128f(uint32_t a) {
  float4 r;
  asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(a) : "memory");
  return r;
}
FDEV void sts16(uint32_t a, unsigned short v) { asm volatile("st.shared.u16 [%0], %1;" ::"r"(a), "h"(v) : "memory"); }
FDEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
FDEV uint4 ldg_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
FDEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
FDEV uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// = the board's L13 decode (prepare's POS13 placement) and fast scale path (scales 0 or positive normal E4M3)
FDEV void dequant13(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u;
  a0 = (q << 2) & M;
  a1 = (q << 6) & M;
  a2 = __funnelshift_l(q, q, 12) & M;
  a3 = (q & 0x81808180u) | (__funnelshift_l(q, q, 8) & 0x00400040u);
}
FDEV void scale2x(uint32_t sw, int cp, uint32_t& Sg, uint32_t& Sg8) {
  const uint32_t x = __byte_perm(sw, 0u, cp ? 0x4342u : 0x4140u);
  const uint32_t t = x * 16u + 0x77007700u;
  __nv_bfloat162 tt = *reinterpret_cast<const __nv_bfloat162*>(&t);
  __nv_bfloat162 lo = __low2bfloat162(tt), hi = __high2bfloat162(tt);
  Sg = *reinterpret_cast<uint32_t*>(&lo);
  Sg8 = *reinterpret_cast<uint32_t*>(&hi);
}
FDEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
FDEV int warp_sum(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
FDEV int warp_incl_scan(int v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int t = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += t;
  }
  return v;
}

// = the board's build_routing (deterministic per-expert pair lists sorted by p = t * 8 + s, first slot per token),
// all NW warps of the CTA; ends with __syncthreads
template <int NW>
FDEV void build_routing(const int* __restrict__ ids, int bs, int lstart, int lcount, uint32_t* s_mask, uint8_t* s_ids8,
                        uint16_t* s_tok, int* s_int) {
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
    const unsigned act = __ballot_sync(0xffffffffu, c > 0);
    const int idx = __popc(act & ((1u << lane) - 1u));
    if (c > 0) s_int[SI_ACTE + idx] = lane;
    if (lane == 31) s_int[SI_NACT] = __popc(act);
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

// CTA b's segments: global granules [U b / G, U (b + 1) / G) cut at virtual-expert ends (256 granules) and every SEGG
// granules. seg i = (virtual expert, first granule, end granule) inside that expert. Returns the count (<= cap stored).
FDEV int cta_segs(int b, int U, int G, int SEGG, int* out, int cap) {
  const int GA = U * b / G, GB = U * (b + 1) / G;
  int g = GA;
  int n = 0;
  while (g < GB) {
    const int v = g >> 8;
    int e = (v + 1) << 8;
    if (GB < e) e = GB;
    if (g + SEGG < e) e = g + SEGG;
    if (n < cap) {
      out[3 * n + 0] = v;
      out[3 * n + 1] = g - (v << 8);
      out[3 * n + 2] = e - (v << 8);
    }
    n++;
    g = e;
  }
  return n;
}

__host__ __device__ constexpr int maxch(int SEGG) { return SEGG / 2 + 1; }
__host__ __device__ constexpr size_t fixed_smem(int S, int D, int SEGG) {
  return (size_t)S * STAGE + (size_t)D * RED_SLOT + 2 * (size_t)maxch(SEGG) * 512 + FIX_BARS + FIX_INT + FIX_SEG;
}
__host__ __device__ inline size_t r16(size_t v) { return (v + 15) & ~(size_t)15; }
__host__ __device__ inline size_t smem_bytes(int S, int D, int SEGG, int bs) {
  const int MW = (bs + 31) >> 5;
  return fixed_smem(S, D, SEGG) + r16((size_t)32 * MW * 4) + r16((size_t)bs * 16) + r16((size_t)bs * 8);
}

// ring stage sequence of one CTA: per segment, phase A row blocks 2 g0 .. 2 g1, then phase B batches 0..3 x chunk pairs
struct Cur {
  int si, ph, i, bt;
};
FDEV bool cur_src(const Cur& c, int nseg, const int* s_seg, const int* s_v, const uint8_t* fa, const uint8_t* fb,
                  const uint8_t*& src, uint32_t& bytes) {
  if (c.si >= nseg) return false;
  const int v = s_seg[3 * c.si], g0 = s_seg[3 * c.si + 1], g1 = s_seg[3 * c.si + 2];
  const int e = s_v[3 * v];
  if (c.ph == 0) {
    src = fa + ((size_t)e * 512 + 2 * g0 + c.i) * STAGE;
    bytes = STAGE;
  } else {
    const int ch0 = g0 >> 1, ch1 = (g1 + 1) >> 1, ch = ch0 + 2 * c.i;
    src = fb + ((size_t)e * 512 + c.bt * 128 + ch) * CHB;
    bytes = (uint32_t)(min(2, ch1 - ch) * CHB);
  }
  return true;
}
FDEV void cur_next(Cur& c, int nseg, const int* s_seg) {
  if (c.si >= nseg) return;
  const int g0 = s_seg[3 * c.si + 1], g1 = s_seg[3 * c.si + 2];
  if (c.ph == 0) {
    if (++c.i == 2 * (g1 - g0)) { c.ph = 1; c.i = 0; c.bt = 0; }
  } else {
    const int ch0 = g0 >> 1, ch1 = (g1 + 1) >> 1;
    if (ch0 + 2 * (++c.i) >= ch1) {
      c.i = 0;
      if (++c.bt == 4) { c.si++; c.ph = 0; c.bt = 0; }
    }
  }
}

struct MainArgs {
  const int* ids;
  const __nv_bfloat16* x;
  const uint8_t* fa;     // [32][512 rb][16][2304]
  const uint8_t* fb;     // [32][4][128][16][1152]
  const float* gs13;     // [32] global scale * 256 (the board's)
  const float* gs2;
  float* ypart;          // [segments][NT][HD]: slot = the segment's index in CTA order (= (v, granule) order)
  int* vinfo;            // [0] = V; [1 + 3 v] = e, tok offset, count; [1 + 3 VMAX + 2 v] = v's slot run [s0, s1)
  int vmax;
  int* vmap;             // [bs * 8] = v * NT + local token, or -1
  int* cnt;              // [bs] the combine's per-token arrival counters (zeroed here; the combine runs after)
  int bs, lstart, lcount, pdl;
};

// NP 1: no producer warp (16 warps, 128 regs); the consumer whose release completes a slot (acq_rel smem counter)
// refills it with the stage S ahead (each warp's lane 0 keeps a cursor S stages ahead of its own position)
template <int S, int D, int SEGG, int MAXSEG, int PR, int NP>   // lab probes: PR 1 consumers only wait / release; PR 2 no phase-A reduction
__global__ void __launch_bounds__(NP ? NCW * 32 : NTHR, 1) fsk_main(MainArgs a) {
  constexpr int MAXCH = maxch(SEGG);
  constexpr int INTER_BUF = MAXCH * 512;
  static_assert(MAXSEG * 3 * 4 + 16 <= 512, "segment table");
  extern __shared__ __align__(1024) uint8_t smem[];
  griddep_launch();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int bs = a.bs, G = gridDim.x, MW = (bs + 31) >> 5;
  const uint32_t sb = cvta_s(smem);
  const uint32_t s_ring = sb;
  const uint32_t s_red = sb + S * STAGE;
  const uint32_t s_inter = s_red + D * RED_SLOT;
  const uint32_t s_bar = s_inter + 2 * INTER_BUF;
  const uint32_t b_full = s_bar, b_empty = s_bar + 8 * S, b_redf = s_bar + 16 * S, b_rede = s_bar + 16 * S + 8 * D;
  const uint32_t s_cnt = s_bar + 192;   // NP: per-slot release counters (S <= 8)
  static_assert(16 * S + 16 * D <= 192 && S <= 8, "barrier area");
  constexpr int NT_ = NP ? NCW * 32 : NTHR;
  uint8_t* gb = smem + (fixed_smem(S, D, SEGG) - FIX_INT - FIX_SEG);
  int* s_int = reinterpret_cast<int*>(gb);
  int* s_hdr = reinterpret_cast<int*>(gb + FIX_INT);         // V, nseg
  int* s_seg = s_hdr + 4;                                     // MAXSEG x (v, g0, g1)
  int* s_v = reinterpret_cast<int*>(gb + FIX_INT + 512);      // V x (e, tok offset, count)
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(gb + FIX_INT + FIX_SEG);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(s_mask) + r16((size_t)32 * MW * 4));
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok) + r16((size_t)bs * 16);
  if (a.pdl) griddep_wait();   // decode port: ids / x come from the previous kernels
  build_routing<NP ? NCW : NCW + 1>(a.ids, bs, a.lstart, a.lcount, s_mask, s_ids8, s_tok, s_int);
  if (warp == 0) {
    const int na = s_int[SI_NACT];
    const int e = lane < na ? s_int[SI_ACTE + lane] : 0;
    const int c = lane < na ? s_int[SI_CNT + e] : 0;
    const int nv = (c + NT - 1) / NT;
    const int incl = warp_incl_scan(nv);
    for (int k = 0; k < nv; k++) {
      const int v = incl - nv + k;
      s_v[3 * v + 0] = e;
      s_v[3 * v + 1] = s_int[SI_TOKB + e] + k * NT;
      s_v[3 * v + 2] = min(NT, c - k * NT);
    }
    const int V = __shfl_sync(0xffffffffu, incl, 31);
    if (lane == 0) {
      s_hdr[0] = V;
      s_hdr[1] = V > 0 ? cta_segs(blockIdx.x, 256 * V, G, SEGG, s_seg, MAXSEG) : 0;
    }
  }
  if (tid == 0) {
    for (int s = 0; s < S; s++) {
      mbar_init(b_full + 8 * s, 1u);
      mbar_init(b_empty + 8 * s, (uint32_t)NCW);
      sts32v(s_cnt + 4 * s, 0u);
    }
    for (int d = 0; d < D; d++) {
      mbar_init(b_redf + 8 * d, (uint32_t)NCW);   // one arrival per consumer warp (after __syncwarp)
      mbar_init(b_rede + 8 * d, 1u);              // the reducer warp's lane 0 (after __syncwarp)
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int V = s_hdr[0];
  const int nseg = min(s_hdr[1], MAXSEG);
  if (blockIdx.x == 0) {   // the combine's maps: virtual experts and pair -> (v, local token)
    if (tid == 0) a.vinfo[0] = V;
    for (int t = tid; t < bs; t += NT_) a.cnt[t] = 0;
    for (int i = tid; i < 3 * V; i += NT_) a.vinfo[1 + i] = s_v[i];
    for (int p = tid; p < bs * 8; p += NT_) {
      const int e = s_ids8[p];
      int m = -1;
      if (e != 0xFF) {
        const int t = p >> 3, tb = s_int[SI_TOKB + e], c = s_int[SI_CNT + e];
        int idx = 0;
        while (idx < c && (s_tok[tb + idx] >> 3) != t) idx++;   // the token's entry (its first slot of e)
        int vb = 0;
        while (s_v[3 * vb] != e) vb++;                            // e's first virtual expert
        m = (vb + idx / NT) * NT + idx % NT;
      }
      a.vmap[p] = m;
    }
  }
  if (V == 0 || nseg == 0) return;
  if (warp == 0) {
    // this CTA's first slot = the segments of CTAs 0 .. b-1 (all lanes); then the slot runs of the virtual experts that
    // start or end here (each run end is written by exactly one CTA)
    int pre = 0, sg[3 * MAXSEG];
    for (int b2 = lane; b2 < (int)blockIdx.x; b2 += 32) pre += cta_segs(b2, 256 * V, G, SEGG, sg, 0);
    pre = warp_sum(pre);
    if (lane == 0) {
      s_hdr[2] = pre;
      int* vrun = a.vinfo + 1 + 3 * a.vmax;
      for (int si = 0; si < nseg; si++) {
        const int v = s_seg[3 * si];
        if (s_seg[3 * si + 1] == 0) vrun[2 * v] = pre + si;
        if (s_seg[3 * si + 2] == 256) vrun[2 * v + 1] = pre + si + 1;
      }
    }
  }
  Cur cur{0, 0, 0, 0};   // NP: this warp's lane 0 cursor, S stages ahead of its consumption
  uint64_t pol = 0;
  if (NP && lane == 0) {
    pol = pol_evict_first();
    for (int k = 0; k < S; k++) {
      const uint8_t* src;
      uint32_t bytes;
      if (warp == 0 && cur_src(cur, nseg, s_seg, s_v, a.fa, a.fb, src, bytes)) {
        mbar_expect_tx(b_full + 8 * k, bytes);
        bulk_g2s(s_ring + k * STAGE, src, bytes, b_full + 8 * k, pol);
      }
      cur_next(cur, nseg, s_seg);
    }
  }
  // stage release: generic reads of the slot done -> proxy fence -> warp sync -> lane 0 releases (NP: the last
  // releasing warp refills the slot with the stage S ahead)
  auto release = [&](int st) {
    fence_proxy_async();
    __syncwarp();
    if (lane == 0) {
      if (NP) {
        const uint32_t old = atom_add_acqrel_s(s_cnt + 4 * st, 1u);
        if (old == NCW - 1) {
          sts32v(s_cnt + 4 * st, 0u);
          const uint8_t* src;
          uint32_t bytes;
          if (cur_src(cur, nseg, s_seg, s_v, a.fa, a.fb, src, bytes)) {
            mbar_expect_tx(b_full + 8 * st, bytes);
            bulk_g2s(s_ring + st * STAGE, src, bytes, b_full + 8 * st, pol);
          }
        }
        cur_next(cur, nseg, s_seg);
      } else {
        mbar_arrive(b_empty + 8 * st);
      }
    }
  };
  if (!NP && warp == NCW) {
    // ------------------------------------------------------------------ TMA producer (one lane)
    if (lane != 0) return;
    const uint64_t pol = pol_evict_first();
    uint32_t u = 0;
    for (int si = 0; si < nseg; si++) {
      const int v = s_seg[3 * si], g0 = s_seg[3 * si + 1], g1 = s_seg[3 * si + 2];
      const int e = s_v[3 * v];
      const uint8_t* fa = a.fa + (size_t)e * 512 * STAGE;
      for (int R = 2 * g0; R < 2 * g1; R++, u++) {
        const int st = u % S;
        if (u >= S) mbar_wait(b_empty + 8 * st, ((u / S) - 1) & 1);
        mbar_expect_tx(b_full + 8 * st, STAGE);
        bulk_g2s(s_ring + st * STAGE, fa + (size_t)R * STAGE, STAGE, b_full + 8 * st, pol);
      }
      const int ch0 = g0 >> 1, ch1 = (g1 + 1) >> 1;
      const uint8_t* fb = a.fb + (size_t)e * 4 * 128 * CHB;
      for (int bt = 0; bt < 4; bt++)
        for (int c = ch0; c < ch1; c += 2, u++) {
          const int st = u % S;
          const uint32_t bytes = (uint32_t)(min(2, ch1 - c) * CHB);
          if (u >= S) mbar_wait(b_empty + 8 * st, ((u / S) - 1) & 1);
          mbar_expect_tx(b_full + 8 * st, bytes);
          bulk_g2s(s_ring + st * STAGE, fb + (size_t)(bt * 128 + c) * CHB, bytes, b_full + 8 * st, pol);
        }
    }
    return;
  }
  // -------------------------------------------------------------------- consumers (warps 0..15)
  const int w = warp;
  uint32_t u = 0;
  uint32_t ra = 0;   // phase-A row blocks so far (partial-buffer ring position)
  for (int si = 0; si < nseg; si++) {
    const int v = s_seg[3 * si], g0 = s_seg[3 * si + 1], g1 = s_seg[3 * si + 2];
    const int e = s_v[3 * v], tokoff = s_v[3 * v + 1], cv = s_v[3 * v + 2];
    int slot = -1;   // read at the first flush (after the phase-switch barrier, which orders warp 0's store)
    const uint32_t ib = s_inter + (uint32_t)(si & 1) * INTER_BUF;
    const int ch0 = g0 >> 1, ch1 = (g1 + 1) >> 1;
    const float gs13 = __ldg(a.gs13 + e), gs2 = __ldg(a.gs2 + e);
    // zero the boundary half-chunks of inter (columns of the chunk range outside [16 g0, 16 g1)); 8 tokens x 8 cols
    // per 16-column half: 32 lanes x 2 bf16 x ... (warp 15 only; disjoint from every reducer write)
    if (w == NCW - 1) {
      if (g0 & 1) {   // first chunk, cols 0..15
        const uint32_t base = ib + (uint32_t)(lane >> 2) * 64 + (uint32_t)(lane & 3) * 8;
        sts32(base, 0u); sts32(base + 4, 0u);
      }
      if (g1 & 1) {   // last chunk, cols 16..31
        const uint32_t base = ib + (uint32_t)(ch1 - 1 - ch0) * 512 + (uint32_t)(lane >> 2) * 64 + 32 + (uint32_t)(lane & 3) * 8;
        sts32(base, 0u); sts32(base + 4, 0u);
      }
    }
    // x fragments of k-slice w (super-step w): chunk cc -> x[tok g][256 w + 32 cc + 8 tig .. + 8]
    uint4 xf[8];
    {
      const int tk = g < cv ? (int)(s_tok[tokoff + g] >> 3) : -1;
      const __nv_bfloat16* xp = a.x + (size_t)(tk < 0 ? 0 : tk) * HD + 256 * w + 8 * tig;
#pragma unroll
      for (int cc = 0; cc < 8; cc++) xf[cc] = tk >= 0 ? ldg_x(xp + 32 * cc) : make_uint4(0u, 0u, 0u, 0u);
    }
    // ---------------- phase A: row blocks 2 g0 .. 2 g1 (8 inter columns each), k-slice w of each
    const int R0 = 2 * g0, nrb = 2 * (g1 - g0);
    for (int r = 0; r < nrb; r++, u++, ra++) {
      const int st = u % S;
      mbar_wait(b_full + 8 * st, (u / S) & 1);
      const uint32_t base = s_ring + st * STAGE + w * 2304;
      uint4 c4[4];
#pragma unroll
      for (int q = 0; q < 4; q++) c4[q] = lds128(base + q * 512 + lane * 16);
      const uint4 sc = lds128(base + 2048 + g * 32 + (tig >> 1) * 16);
      release(st);   // generic reads of the stage before the async-proxy refill (r20 WSK_PFENCE)
      if constexpr (PR == 1) {
        if (c4[0].x == 0x12345679u && sc.y == 0x9abcdef1u && lane == 77) a.vmap[0] = (int)(c4[3].w ^ c4[1].z);
        continue;
      }
      float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int cc = 0; cc < 8; cc++) {
        uint32_t Sg, Sg8;
        scale2x(sel_word(sc, cc >> 1), cc & 1, Sg, Sg8);
        const uint4 wv = c4[cc >> 1];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          uint32_t a0, a1, a2, a3;
          dequant13(sel_word(wv, (cc & 1) * 2 + j), a0, a1, a2, a3);
          a0 = hmul2(a0, Sg); a2 = hmul2(a2, Sg); a1 = hmul2(a1, Sg8); a3 = hmul2(a3, Sg8);
          if (j == 0) mma16816(acc0, a0, a1, a2, a3, xf[cc].x, xf[cc].y);
          else mma16816(acc1, a0, a1, a2, a3, xf[cc].z, xf[cc].w);
        }
      }
      if constexpr (PR == 2) {   // lab probe: full decode + MMA, no in-CTA reduction / SwiGLU (inter stays as is)
        const float sk = acc0[0] + acc0[1] + acc0[2] + acc0[3] + acc1[0] + acc1[1] + acc1[2] + acc1[3];
        if (__float_as_uint(sk) == 0x7f7f0000u + (uint32_t)a.lcount) a.vmap[0] = 1;   // never true; keeps the work
        continue;
      }
      const int d = ra % D;
      if (ra >= (uint32_t)D) mbar_wait(b_rede + 8 * d, ((ra / D) - 1) & 1);
      sts128f(s_red + d * RED_SLOT + w * 512 + lane * 16, acc0[0] + acc1[0], acc0[1] + acc1[1], acc0[2] + acc1[2],
              acc0[3] + acc1[3]);
      __syncwarp();   // every lane's partial store before lane 0's (release) arrive
      if (lane == 0) mbar_arrive(b_redf + 8 * d);
      // lagged reduction: warp (ra' mod 16) reduces row block ra' = ra - 1 now (its successor is written), and the
      // segment's last row block right away
      for (int k = (r >= 1 ? 1 : 0); k >= 0; k--) {
        if (k == 0 && r != nrb - 1) continue;
        const uint32_t rx = ra - k;
        if ((int)(rx % NCW) != w) continue;
        const int dx = rx % D;
        mbar_wait(b_redf + 8 * dx, (rx / D) & 1);
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w2 = 0; w2 < NCW; w2++) {
          const float4 t = lds128f(s_red + dx * RED_SLOT + w2 * 512 + lane * 16);
          s.x += t.x; s.y += t.y; s.z += t.z; s.w += t.w;
        }
        __syncwarp();   // every lane's partial loads done before the slot is handed back
        if (lane == 0) mbar_arrive(b_rede + 8 * dx);
        const float gt0 = s.x * gs13, gt1 = s.y * gs13, up0 = s.z * gs13, up1 = s.w * gs13;
        const float v0 = gt0 / (1.f + __expf(-gt0)) * up0, v1 = gt1 / (1.f + __expf(-gt1)) * up1;
        const int col = (R0 + r - k) * 8 + g;           // inter column inside the expert
        const uint32_t ad = ib + (uint32_t)((col >> 5) - ch0) * 512 + (uint32_t)(2 * tig) * 64 + (uint32_t)(col & 31) * 2;
        __nv_bfloat16 h0 = __float2bfloat16_rn(v0), h1 = __float2bfloat16_rn(v1);
        sts16(ad, *reinterpret_cast<unsigned short*>(&h0));
        sts16(ad + 64, *reinterpret_cast<unsigned short*>(&h1));
      }
    }
    named_bar(1, NCW * 32);   // inter of this segment complete (every reduction and the zero halves)
    // ---------------- phase B: W2 rows of batch bt (64 row blocks; this warp: 4 w .. 4 w + 3) x chunks ch0 .. ch1
    for (int bt = 0; bt < 4; bt++) {
      float acc[4][4];
#pragma unroll
      for (int i = 0; i < 4; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
      for (int c = ch0; c < ch1; c += 2, u++) {
        const int n = min(2, ch1 - c);
        const int st = u % S;
        mbar_wait(b_full + 8 * st, (u / S) & 1);
        uint4 cA[2], cB[2];
        uint2 s2[2];
#pragma unroll
        for (int ci = 0; ci < 2; ci++) {
          if (ci < n) {
            const uint32_t base = s_ring + st * STAGE + ci * CHB + w * WB;
            cA[ci] = lds128(base + lane * 16);
            cB[ci] = lds128(base + 512 + lane * 16);
            s2[ci] = lds64(base + 1024 + g * 16 + (tig >> 1) * 8);
          } else {
            cA[ci] = cB[ci] = make_uint4(0u, 0u, 0u, 0u);
            s2[ci] = make_uint2(0u, 0u);
          }
        }
        release(st);
        if constexpr (PR == 1) {
          if (cA[0].x == 0x12345679u && s2[1].y == 0x9abcdef1u && lane == 77) a.vmap[0] = (int)(cB[1].w ^ cA[1].z);
          continue;
        }
#pragma unroll
        for (int ci = 0; ci < 2; ci++) {
          if (ci < n) {
            const uint4 xv = lds128(ib + (uint32_t)(c + ci - ch0) * 512 + lane * 16);
#pragma unroll
            for (int i = 0; i < 4; i++) {
              uint32_t Sg, Sg8;
              scale2x(i < 2 ? s2[ci].x : s2[ci].y, i & 1, Sg, Sg8);
              const uint4 wv = i < 2 ? cA[ci] : cB[ci];
#pragma unroll
              for (int j = 0; j < 2; j++) {
                uint32_t a0, a1, a2, a3;
                dequant13(sel_word(wv, (i & 1) * 2 + j), a0, a1, a2, a3);
                a0 = hmul2(a0, Sg); a2 = hmul2(a2, Sg); a1 = hmul2(a1, Sg8); a3 = hmul2(a3, Sg8);
                mma16816(acc[i], a0, a1, a2, a3, j ? xv.z : xv.x, j ? xv.w : xv.y);
              }
            }
          }
        }
      }
      // flush: rows (bt * 64 + 4 w + i) * 16 + g (+ 8), tokens 2 tig + h < cv
      if (slot < 0) slot = s_hdr[2] + si;
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int tok = 2 * tig + h;
        if (PR != 1 && tok < cv) {
          float* yp = a.ypart + ((size_t)slot * NT + tok) * HD + (size_t)(bt * 64 + 4 * w) * 16 + g;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            yp[i * 16] = acc[i][h] * gs2;
            yp[i * 16 + 8] = acc[i][2 + h] * gs2;
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------------ combine: one kernel, CTA = (token, column chunk)
// Each CTA sums, for each of the token's pairs, its virtual expert's slot run over CW = HD / NCH columns (GRP = 256 / CW
// slot groups; each group issues 4-slot batches of loads, groups merged in fixed order), stores z = y (1 + w) and the
// chunk's sum of z^2. The last-arriving CTA of the token (int counter, zeroed by the main kernel) normalizes and
// combines all 4096 columns in fixed order. Deterministic; one kernel boundary after the main kernel.
struct CombArgs {
  const float* ypart;
  const int* vinfo;
  const int* vmap;
  const float* topw;
  const __nv_bfloat16* nw;
  float* zbuf;        // [bs * 8][HD]
  float* sspart;      // [bs * 8][NCH]
  int* cnt;           // [bs]
  __nv_bfloat16* out;
  int vmax, nch, G, segg, maxseg;
};
FDEV int owner_of(int x, int U, int G) {
  int b = (int)(((long long)x * G) / U);
  while (b > 0 && U * b / G > x) b--;
  while (b + 1 < G && U * (b + 1) / G <= x) b++;
  return b;
}
// slot run of virtual expert v: segments are numbered in CTA order (P = segments of the CTAs before b)
FDEV void slot_run(int v, int U, int G, int segg, int maxseg, const int* P, int& s0, int& s1) {
  int sg[3 * 64];
  const int blo = owner_of(v << 8, U, G), bhi = owner_of((v << 8) + 255, U, G);
  int n = min(cta_segs(blo, U, G, segg, sg, 64), 64);
  s0 = -1;
  for (int i = 0; i < n && s0 < 0; i++)
    if (sg[3 * i] == v) s0 = P[blo] + i;
  n = min(cta_segs(bhi, U, G, segg, sg, 64), 64);
  s1 = -1;
  for (int i = n - 1; i >= 0 && s1 < 0; i--)
    if (sg[3 * i] == v) s1 = P[bhi] + i + 1;
}
__global__ void __launch_bounds__(256) fsk_comb(CombArgs a) {
  __shared__ float s_part[8][256];
  __shared__ float s_red[8][8];
  __shared__ int s_P[257];
  __shared__ int s_run[8][3];
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nch = a.nch, cw = HD / nch, grp_n = 256 / cw;
  const int t = blockIdx.x / nch, ch = blockIdx.x % nch;
  const int grp = tid / cw, cl = tid % cw, col = ch * cw + cl;
  const float wv = 1.f + __bfloat162float(a.nw[col]);   // input weight, not produced by the main kernel
  griddep_wait();
  // one load round: V, the token's 8 pair maps
  const int V = __ldcg(a.vinfo);
  int m[8];
#pragma unroll
  for (int s = 0; s < 8; s++) m[s] = __ldcg(a.vmap + t * 8 + s);
  const int U = 256 * V;
  // segments of every CTA before b (block scan over the main grid, G <= 256)
  {
    const int ns = (V > 0 && tid < a.G) ? cta_segs(tid, U, a.G, a.segg, nullptr, 0) : 0;
    int incl = ns;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += y;
    }
    if (lane == 31) s_red[0][warp] = __int_as_float(incl);
    __syncthreads();
    int off = 0;
    for (int k = 0; k < warp; k++) off += __float_as_int(s_red[0][k]);
    s_P[tid + 1] = off + incl;
    if (tid == 0) s_P[0] = 0;
    __syncthreads();
  }
  if (tid < 8) {
    const int mm = __ldcg(a.vmap + t * 8 + tid);
    int s0 = 0, s1 = 0;
    if (mm >= 0) slot_run(mm / NT, U, a.G, a.segg, a.maxseg, s_P, s0, s1);
    s_run[tid][0] = s0;
    s_run[tid][1] = s1;
    s_run[tid][2] = mm >= 0 ? mm % NT : 0;
  }
  __syncthreads();
  // every pair's slot loads in flight together (4 per batch per pair), fixed order per thread
  float y[8];
#pragma unroll
  for (int s = 0; s < 8; s++) y[s] = 0.f;
  int nmax = 0;
#pragma unroll
  for (int s = 0; s < 8; s++) nmax = max(nmax, s_run[s][1] - s_run[s][0]);
  for (int k0 = grp; k0 < nmax; k0 += 4 * grp_n) {
    float ld[8][4];
#pragma unroll
    for (int s = 0; s < 8; s++) {
      const int s0 = s_run[s][0], n = s_run[s][1] - s0, lt = s_run[s][2];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const int i = k0 + k * grp_n;
        ld[s][k] = (m[s] >= 0 && i < n) ? __ldcg(a.ypart + ((size_t)(s0 + i) * NT + lt) * HD + col) : 0.f;
      }
    }
#pragma unroll
    for (int s = 0; s < 8; s++)
#pragma unroll
      for (int k = 0; k < 4; k++) y[s] += ld[s][k];
  }
  float ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    s_part[s][tid] = y[s];
    ss[s] = 0.f;
  }
  __syncthreads();
  if (grp == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++) {
      if (m[s] < 0) continue;
      float yy = 0.f;
      for (int k = 0; k < grp_n; k++) yy += s_part[s][k * cw + cl];
      const float z = yy * wv;
      a.zbuf[((size_t)t * 8 + s) * HD + col] = z;
      ss[s] = z * z;
    }
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0)
#pragma unroll
    for (int s = 0; s < 8; s++) s_red[s][warp] = ss[s];
  __syncthreads();
  if (tid < 8 && m[tid] >= 0) {
    float tot = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) tot += s_red[tid][k];
    a.sspart[((size_t)t * 8 + tid) * nch + ch] = tot;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    s_last = atomicAdd(a.cnt + t, 1) == nch - 1;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  // last CTA of token t: rstd per pair (every warp sums the chunk sums in the same order), then all 4096 columns
  float rstd[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    float q = 0.f;
    if (m[s] >= 0)
      for (int k = lane; k < nch; k += 32) q += __ldcg(a.sspart + ((size_t)t * 8 + s) * nch + k);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    rstd[s] = rsqrtf(q * (1.f / HD) + 1e-8f);
  }
  // valid pairs compacted; per thread 16 columns as 4 float4 (cols 4 tid + 1024 k), all loads of a pair in flight
  int ps[8], np = 0;
  float tw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    tw[s] = 0.f;
    ps[s] = 0;
  }
#pragma unroll
  for (int s = 0; s < 8; s++)
    if (m[s] >= 0) {
      ps[np] = s;
      tw[np] = a.topw[t * 8 + s] * rstd[s];
      np++;
    }
  float4 acc[4];
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] = make_float4(0.f, 0.f, 0.f, 0.f);
  for (int j = 0; j < np; j++) {
    const float4* zp = reinterpret_cast<const float4*>(a.zbuf + ((size_t)t * 8 + ps[j]) * HD) + tid;
    float4 z4[4];
#pragma unroll
    for (int k = 0; k < 4; k++) z4[k] = __ldcg(zp + 256 * k);
#pragma unroll
    for (int k = 0; k < 4; k++) {
      acc[k].x += tw[j] * z4[k].x; acc[k].y += tw[j] * z4[k].y;
      acc[k].z += tw[j] * z4[k].z; acc[k].w += tw[j] * z4[k].w;
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(acc[k].x, acc[k].y), hi = __floats2bfloat162_rn(acc[k].z, acc[k].w);
    uint2 pk;
    pk.x = *reinterpret_cast<uint32_t*>(&lo);
    pk.y = *reinterpret_cast<uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(a.out + (size_t)t * HD + 4 * tid + 1024 * k) = pk;
  }
}
}  // namespace fsk

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

struct FskVariant {
  void (*main)(fsk::MainArgs);
  int S, D, SEGG, MAXSEG, PR, NP;
};
#define FSK_V(S, D, SEGG, MAXSEG, PR, NP) {fsk::fsk_main<S, D, SEGG, MAXSEG, PR, NP>, S, D, SEGG, MAXSEG, PR, NP}
static const FskVariant FSK_TABLE[] = {
%(variants)s
};
static const int FSK_NV = sizeof(FSK_TABLE) / sizeof(FSK_TABLE[0]);

static int64_t fsk_smem(int64_t vi, int64_t bs) {
  const FskVariant& v = FSK_TABLE[vi];
  return (int64_t)fsk::smem_bytes(v.S, v.D, v.SEGG, (int)bs);
}
static int64_t fsk_nvariants() { return FSK_NV; }
static std::vector<int64_t> fsk_params(int64_t vi) {
  const FskVariant& v = FSK_TABLE[vi];
  return {v.S, v.D, v.SEGG, v.MAXSEG, v.PR, v.NP, fsk::NT};
}
static void fsk_set_smem(int64_t vi, int64_t bytes) {
  TORCH_CHECK(cudaFuncSetAttribute(FSK_TABLE[vi].main, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) == cudaSuccess,
              "fsk: set smem");
}
static int64_t fsk_occ(int64_t vi, int64_t bs) {
  int n = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, FSK_TABLE[vi].main, FSK_TABLE[vi].NP ? fsk::NCW * 32 : fsk::NTHR, (size_t)fsk_smem(vi, bs)) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return n;
}

static void fsk_run(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor x, torch::Tensor fa, torch::Tensor fb,
                    torch::Tensor gs13, torch::Tensor gs2, torch::Tensor ypart, torch::Tensor vinfo, torch::Tensor vmap,
                    torch::Tensor topw, torch::Tensor nw, torch::Tensor yfull, torch::Tensor ssp, torch::Tensor cnt, torch::Tensor out,
                    int64_t lstart, int64_t lcount, int64_t pdl, int64_t sum_grid, int64_t parts) {
  const FskVariant& v = FSK_TABLE[vi];
  const int bs = (int)x.size(0);
  TORCH_CHECK(bs >= 1 && bs * 8 <= 65535, "fsk: bs");
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  fsk::MainArgs m;
  m.ids = ids.data_ptr<int>();
  m.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  m.fa = fa.data_ptr<uint8_t>();
  m.fb = fb.data_ptr<uint8_t>();
  m.gs13 = gs13.data_ptr<float>();
  m.gs2 = gs2.data_ptr<float>();
  m.ypart = ypart.data_ptr<float>();
  m.vinfo = vinfo.data_ptr<int>();
  m.vmap = vmap.data_ptr<int>();
  m.cnt = cnt.data_ptr<int>();
  m.vmax = (int)((vinfo.size(0) - 1) / 5);
  m.bs = bs;
  m.lstart = (int)lstart;
  m.lcount = (int)lcount;
  m.pdl = (int)pdl;
  cudaLaunchAttribute at1[1];
  at1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at1[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t c1 = {};
  c1.gridDim = dim3((unsigned)grid);
  c1.blockDim = dim3(v.NP ? fsk::NCW * 32 : fsk::NTHR);
  c1.dynamicSmemBytes = (size_t)fsk_smem(vi, bs);
  c1.stream = stream;
  c1.attrs = pdl ? at1 : nullptr;
  c1.numAttrs = pdl ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&c1, v.main, m) == cudaSuccess, "fsk: main launch");
  if (!(parts & 2)) return;   // lab: main kernel alone
  fsk::CombArgs ca;
  ca.ypart = m.ypart;
  ca.vinfo = m.vinfo;
  ca.vmap = m.vmap;
  ca.topw = topw.data_ptr<float>();
  ca.nw = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr());
  ca.zbuf = yfull.data_ptr<float>();
  ca.sspart = ssp.data_ptr<float>();
  ca.cnt = m.cnt;
  ca.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  ca.vmax = m.vmax;
  ca.nch = (int)sum_grid;
  ca.G = (int)grid;
  ca.segg = v.SEGG;
  ca.maxseg = v.MAXSEG;
  TORCH_CHECK(grid <= 256 && v.MAXSEG <= 64, "fsk: combine needs G <= 256, MAXSEG <= 64");
  cudaLaunchConfig_t c2 = {};
  c2.gridDim = dim3((unsigned)(bs * sum_grid));
  c2.blockDim = dim3(256);
  c2.stream = stream;
  c2.attrs = (parts & 8) ? nullptr : at1;   // parts bit 8 (lab / profiling): plain stream order, no PDL
  c2.numAttrs = (parts & 8) ? 0 : 1;
  TORCH_CHECK(cudaLaunchKernelEx(&c2, fsk::fsk_comb, ca) == cudaSuccess, "fsk: comb launch");
}
"""

_FSK_PYBIND = r"""
  m.def("fsk_run", &fsk_run);
  m.def("fsk_smem", &fsk_smem);
  m.def("fsk_nvariants", &fsk_nvariants);
  m.def("fsk_params", &fsk_params);
  m.def("fsk_set_smem", &fsk_set_smem);
  m.def("fsk_occ", &fsk_occ);
"""

# (S, D, SEGG, MAXSEG, PR): ring stages, partial-buffer slots, max granules per segment, max segments per CTA, probe
FSK_VARIANTS = [(4, 4, 64, 4, 0)]
FSK_LOCAL = (2, 2, 8, 40)    # sm_120 (99 KB shared memory): every variant builds as this twin (PR kept)
FSK_TABLE = {}               # bucket -> variant key (S, D, SEGG, MAXSEG); empty = fsk unused
FSK_MAXBS = {}               # bucket -> the largest bs it runs (shape-only guard; default: the bucket's range)
FSK_ALWAYS_BUILD = False     # lab: build + repack even with an empty table
FSK_DEFINES = ""
_FSK = {}


def FSK_NCH(bs):
    """Column chunks per token in the combine (CTAs = bs x NCH; >= ~128 CTAs where possible)."""
    return 128 if bs <= 1 else 64 if bs <= 2 else 32 if bs <= 8 else 16


def _fsk_twin(key):
    key = tuple(key) + (0,) * (6 - len(key))
    return tuple(FSK_LOCAL) + key[4:] if _FSK.get("local") else key


def _fsk_source():
    keys = sorted({_fsk_twin(tuple(k)) for k in FSK_VARIANTS})
    lines = ",\n".join(f"    FSK_V({k[0]}, {k[1]}, {k[2]}, {k[3]}, {k[4]}, {k[5]})" for k in keys)
    return FSK_DEFINES + _FSK_CUDA.replace("%(variants)s", lines), keys


def _fsk_build():
    if "ext" in _FSK:
        return _FSK["ext"]
    from torch.utils.cpp_extension import load_inline

    if os.environ.get("MOE_ARCH"):
        major, minor = (int(c) for c in os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    _FSK["local"] = major != 9
    src, keys = _fsk_source()
    garch = f"{major}{minor}"
    h = hashlib.sha1((src + garch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = os.path.join(tempfile.gettempdir(), f"moe_fsk_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"moe_fsk_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _FSK_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{garch},code=sm_{garch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _FSK["ext"] = ext
    _FSK["keys"] = keys
    _log(f"[fsk] build {time.time() - t0:.1f}s sm_{garch} variants={keys} hash={h}")
    return ext


def _fsk_vid(key):
    return _FSK["keys"].index(_fsk_twin(tuple(key)))


def _fsk_repack(state):
    """FA / FB: lossless permutations of the board's L13 copies (state w13_q / w13_s / w2_q / w2_s)."""
    q13, s13 = state["w13_q"], state["w13_s"]
    ne, nrb = q13.shape[0], q13.shape[1]
    assert nrb == 512
    qa = q13.contiguous().view(torch.uint8).view(ne, nrb, 16, 2048)
    sa = s13.contiguous().view(torch.uint8).view(ne, nrb, 16, 256)
    state["fsk_fa"] = torch.cat((qa, sa), dim=3).contiguous().view(-1)
    del qa, sa
    q2, s2 = state["w2_q"], state["w2_s"]
    assert q2.shape[1] == 256
    # codes: rb = bt * 64 + w * 4 + hh * 2 + ri; word (c', j); chunk = 2 q + c' -> [e][bt][q][c'][w][hh][lane][ri][j]
    qb = q2.contiguous().view(ne, 4, 16, 2, 2, 64, 32, 2, 2).permute(0, 1, 5, 7, 2, 3, 6, 4, 8)
    qb = qb.contiguous().view(torch.uint8).view(ne, 4, 128, 16, 1024)
    # scales: [e][rb][qq][g][t2][c''][h'] with rb = bt * 64 + w * 4 + i, chunk = 8 qq + c'' ->
    # [e][bt][qq][c''][w][g][t2][i][h']
    sb = s2.contiguous().view(torch.uint8).view(ne, 4, 16, 4, 16, 8, 2, 8, 2).permute(0, 1, 4, 7, 2, 5, 6, 3, 8)
    sb = sb.contiguous().view(ne, 4, 128, 16, 128)
    state["fsk_fb"] = torch.cat((qb, sb), dim=4).contiguous().view(-1)
    del qb, sb


def _fsk_vmax(bs):
    return min(NLOCAL, 8 * bs) + (8 * bs + 7) // 8


def _fsk_ok_shape(state, key, bs):
    """Shape-only: the variant's segment table holds every CTA's segments at this bs (worst-case V)."""
    S, D, SEGG, MAXSEG = _fsk_twin(tuple(key))[:4]
    G = _num_sms()
    U = 256 * _fsk_vmax(bs)
    per = -(-U // G)
    return -(-per // SEGG) + 1 <= MAXSEG and _fsk_twin(key) not in state["fsk_bad"]


def _fsk_run(x, ids, topw, state, key, lstart, lcount, pdl=0, parts=7):
    ext = _FSK["ext"]
    vi = _fsk_vid(key)
    bs = x.shape[0]
    dev = x.device
    S, D, SEGG, MAXSEG = _fsk_twin(tuple(key))[:4]
    G = _num_sms()
    vmax = _fsk_vmax(bs)
    ypart = torch.empty((G * MAXSEG * 8 * HD,), dtype=torch.float32, device=dev)
    vinfo = torch.empty((1 + 5 * vmax,), dtype=torch.int32, device=dev)
    vmap = torch.empty((bs * 8,), dtype=torch.int32, device=dev)
    nch = FSK_NCH(bs)
    zbuf = torch.empty((bs * 8 * HD,), dtype=torch.float32, device=dev)
    ssp = torch.empty((bs * 8 * nch,), dtype=torch.float32, device=dev)
    cnt = torch.empty((bs,), dtype=torch.int32, device=dev)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=dev)
    ext.fsk_run(vi, G, ids, x, state["fsk_fa"], state["fsk_fb"], state["w13_gs"], state["w2_gs"], ypart, vinfo, vmap,
                topw, state["norm_w"], zbuf, ssp, cnt, out, lstart, lcount, int(pdl), nch, int(parts))
    return out


def _fsk_prepare(state, weights, table=None):
    table = dict(FSK_TABLE if table is None else table)
    state["fsk"] = {}
    state["fsk_bad"] = set()
    if not table and not FSK_ALWAYS_BUILD:
        return
    if not state.get("sf_fast", False):
        _log("[fsk] generic scales (sf_fast off): fsk disabled")
        return
    t0 = time.time()
    try:
        ext = _fsk_build()
        smax = int(getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 227 * 1024))
        for key in sorted({_fsk_twin(k)[:0] + tuple(k) for k in FSK_VARIANTS}):
            vi = _fsk_vid(key)
            need = ext.fsk_smem(vi, 90)
            if need > smax:
                _log(f"[fsk] variant {key} needs {need} B > {smax}: unused")
                state["fsk_bad"].add(_fsk_twin(key))
                continue
            ext.fsk_set_smem(vi, need)
        _fsk_repack(state)
    except Exception as ex:  # noqa: BLE001
        _log(f"[fsk] unavailable: {type(ex).__name__}: {ex}")
        return
    # self-tests (a bucket is enabled only if all pass): every size kernel_fn can dispatch to it, eager vs the r19 path
    # (normal routing; skewed too at the bucket's own size and at its largest size), then graph capture + 3 replays
    # with fresh inputs at the lo / mid / hi sizes, bitwise vs eager
    worst = 0.0
    for b, key in sorted(table.items()):
        try:
            sizes = _fsk_sizes(b)
            ok = bool(sizes) and all(_fsk_ok_shape(state, key, bs) for bs in sizes)
            cases = [(bs, "normal") for bs in sizes] + [(b, "skewed"), (sizes[-1], "skewed")] if ok else []
            for bs, dist in cases:
                d = _synth(bs, 7000 + bs + (500 if dist == "skewed" else 0), dist)
                ids, x, tw = d["topk_ids"].to(torch.int32).contiguous(), d["hidden_states"], d["topk_weights"].float().contiguous()
                ref = _fused(x, ids, tw, state, _pick(state, bs), LOCAL0, NLOCAL).float()
                got = _fsk_run(x, ids, tw, state, key, LOCAL0, NLOCAL).float()
                torch.cuda.synchronize()
                err = _rel(got, ref)
                worst = max(worst, err)
                if not (err < 2e-3) or not bool(torch.isfinite(got).all()):
                    _log(f"[fsk] bucket {b} bs{bs} {dist}: rel err {err:.2e} vs r19: disabled")
                    ok = False
                    break
            for bs in ((sizes[0], sizes[len(sizes) // 2], sizes[-1]) if ok else ()):
                if not _fsk_graph_selftest(state, key, bs):
                    _log(f"[fsk] bucket {b} bs{bs}: graph replay != eager: disabled")
                    ok = False
                    break
            if ok:
                state["fsk"][b] = tuple(key)
        except Exception as ex:  # noqa: BLE001
            torch.cuda.synchronize()
            _log(f"[fsk] bucket {b} self-test failed: {type(ex).__name__}: {ex}")
    _log(f"[fsk] prepare {time.time() - t0:.1f}s buckets={sorted(state['fsk'])} worst rel {worst:.2e}")


def _fsk_sizes(b):
    """Every bs kernel_fn sends to bucket b's fsk entry (shape-only)."""
    return [bs for bs in range(1, FSK_MAXBS.get(b, 90) + 1) if _bucket(bs) == b]


def _fsk_graph_selftest(state, key, bs):
    d0 = _synth(bs, 9100 + bs)
    sx = d0["hidden_states"].clone()
    si = d0["topk_ids"].to(torch.int32).contiguous().clone()
    sw = d0["topk_weights"].float().contiguous().clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _fsk_run(sx, si, sw, state, key, LOCAL0, NLOCAL)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gout = _fsk_run(sx, si, sw, state, key, LOCAL0, NLOCAL)
    ok = True
    for k in range(3):
        d = _synth(bs, 9200 + 7 * k + bs, "skewed" if k == 1 else "normal")
        sx.copy_(d["hidden_states"])
        si.copy_(d["topk_ids"].to(torch.int32))
        sw.copy_(d["topk_weights"].float())
        g.replay()
        eager = _fsk_run(sx, si, sw, state, key, LOCAL0, NLOCAL)
        torch.cuda.synchronize()
        ok = ok and torch.equal(gout, eager)
    del g
    return ok


_prepare_r20fc = prepare


def prepare(weights):
    state = _prepare_r20fc(weights)
    if state.get("mode") == "fused":
        _fsk_prepare(state, weights)
    return state


_run_chunk_r20 = _run_chunk


def _run_chunk(x, ids, topw, state, lstart, lcount):
    fk = state.get("fsk")
    if fk:
        bs = x.shape[0]
        b = _bucket(bs)
        key = fk.get(b)
        if key is not None and bs <= FSK_MAXBS.get(b, 90) and lstart == LOCAL0 and lcount == NLOCAL:
            return _fsk_run(x, ids, topw, state, key, lstart, lcount)
    return _run_chunk_r20(x, ids, topw, state, lstart, lcount)
