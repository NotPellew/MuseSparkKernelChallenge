# okc: problem=muse_moe_w4a16
"""Fused W4A16 NVFP4 MoE for H200: three CUDA kernels (route+gemm1+SwiGLU, route+gemm2, norm+combine).

See the CUDA source docstring below for the layout; prepare() repacks the 32 local experts losslessly,
self-tests against an fp32 torch path and falls back to it if anything is unavailable."""


CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace moe {

constexpr int HD = 4096;    // K of both GEMMs, width of inter and out
constexpr int NSTEP = 64;   // k64 steps per row
constexpr int NSUP = 16;    // k256 super-steps per row

struct GemmArgs {
  const int* ids;            // [bs*8] global expert ids
  const uint4* wq;           // codes
  const uint4* wsf;          // scales
  const float* gsc;          // [32] global scale * 256
  const __nv_bfloat16* x;    // K1: hidden [bs, HD]; K2: inter [bs*8, HD]
  void* out;                 // K1: inter bf16 [bs*8, HD]; K2: y fp32 [bs*8, HD]
  int bs, lstart, lcount, nrb, pdl;
};

DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }

DEV uint4 ldg_w(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEV uint4 ldg_x(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

DEV void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEV uint32_t hmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

// Layout L11: a0 = q&M, a1 = (q<<3)&M, a2 = mag(q<<6)|sign(q<<1), a3 = mag(q>>3)|sign(q<<2)
DEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u, MM = 0x01C001C0u, MS = 0x80008000u;
  a0 = q & M;
  a1 = (q << 3) & M;
  a2 = ((q << 6) & MM) | ((q << 1) & MS);
  a3 = ((q >> 3) & MM) | ((q << 2) & MS);
}

DEV int warp_sum(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
DEV int warp_incl_scan(int v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int t = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += t;
  }
  return v;
}

// s_int layout
constexpr int SI_CNT = 0, SI_TOKB = 32, SI_ACTE = 65, SI_ACTTB = 97, SI_NACT = 130, SI_T = 131, SI_N = 132;

// Deterministic routing: per local expert the sorted list of pairs p = t*8+s. Same result in every CTA.
template <int NW>
DEV void build_routing(const int* __restrict__ ids, int bs, int lstart, int lcount, int TT, int NRBG,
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
    const int nt = (c + TT - 1) / TT;
    const unsigned act = __ballot_sync(0xffffffffu, c > 0);
    const int idx = __popc(act & ((1u << lane) - 1u));
    const int tincl = warp_incl_scan(nt);
    if (c > 0) {
      s_int[SI_ACTE + idx] = lane;
      s_int[SI_ACTTB + idx] = tincl - nt;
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

DEV TaskInfo decode_task(const int* s_int, int t, int NRBG) {
  const int na = s_int[SI_NACT];
  int lo = 0, hi = na - 1;   // find largest i with acttb[i]*NRBG <= t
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

DEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }

// SFGEN: scales through a 256-entry LUT of bf16x2 {sf*2^118, sf*2^118} (any E4M3 byte); else PRMT+IMAD fast path.
template <bool SFGEN>
DEV uint32_t scale2(uint32_t sw, int byte, const uint32_t* lut) {
  if (SFGEN) {
    return lut[(sw >> (8 * byte)) & 0xFFu];
  } else {
    const uint32_t sel = 0x4040u | ((uint32_t)byte << 8) | (uint32_t)byte;
    return __byte_perm(sw, 0u, sel) * 16u + 0x77007700u;
  }
}

template <int NW, int KS, int RB, int NT8, int DSS, bool GATED, int MINB, bool SFGEN>
__global__ void __launch_bounds__(NW * 32, MINB) moe_gemm(GemmArgs a) {
  constexpr int RBG = NW / KS;          // warps along rows; each warp owns RB consecutive 16-row blocks
  constexpr int TT = NT8 * 8;           // tokens per task
  constexpr int NSS = NSUP / KS;        // k256 super-steps per task per warp
  static_assert(NSS % DSS == 0, "DSS must divide NSS");
  extern __shared__ __align__(16) unsigned char smem[];
  griddep_launch();
  const int bs = a.bs;
  const int MW = (bs + 31) >> 5;
  int* s_int = reinterpret_cast<int*>(smem);
  uint32_t* s_lut = reinterpret_cast<uint32_t*>(smem + SI_N * 4);
  float* s_red = reinterpret_cast<float*>(smem + SI_N * 4 + (SFGEN ? 1024 : 0));
  constexpr int RED_PER = (KS > 1) ? (KS - 1) * RBG * RB * NT8 * 4 * 32 : 0;
  uint32_t* s_mask = reinterpret_cast<uint32_t*>(s_red + 2 * RED_PER);
  uint16_t* s_tok = reinterpret_cast<uint16_t*>(s_mask + 32 * MW);
  uint8_t* s_ids8 = reinterpret_cast<uint8_t*>(s_tok + ((bs * 8 + 7) & ~7));
  const int NRBG = a.nrb / (RBG * RB);

  if (SFGEN) {
    for (int b = threadIdx.x; b < 256; b += NW * 32) {
      const __nv_fp8_e4m3 f = *reinterpret_cast<const __nv_fp8_e4m3*>(&b);
      const float v = float(f) * __int_as_float((118 + 127) << 23);  // exact 2^118
      const __nv_bfloat16 h = __float2bfloat16_rn(v);
      const uint32_t u = *reinterpret_cast<const unsigned short*>(&h);
      s_lut[b] = u | (u << 16);
    }
  }
  build_routing<NW>(a.ids, bs, a.lstart, a.lcount, TT, NRBG, s_mask, s_ids8, s_tok, s_int);

  const int T = s_int[SI_T];
  const int G = gridDim.x;
  const int my_nt = (T > (int)blockIdx.x) ? (T - (int)blockIdx.x + G - 1) / G : 0;
  if (my_nt == 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int r = warp % RBG, ks = warp / RBG;
  const int g = lane >> 2, tig = lane & 3;
  constexpr size_t RB_WSTRIDE = (size_t)NSTEP * 32;   // uint4 between consecutive row blocks (codes)
  constexpr size_t RB_SSTRIDE = (size_t)NSUP * 16;    // uint4 between consecutive row blocks (scales)

  // ---- load cursor (runs DSS super-steps ahead, may be one task ahead)
  int ld_tl = 0, ld_ss = 0;
  const uint4* ld_wp;
  const uint4* ld_sp;
  auto ld_task = [&](int tl) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);
    const size_t blk = (size_t)ti.e * a.nrb + (size_t)((ti.rbg * RBG + r) * RB);
    ld_wp = a.wq + (blk * NSTEP + (size_t)ks * (NSTEP / KS)) * 32 + lane;
    ld_sp = a.wsf + (blk * NSUP + (size_t)ks * NSS) * 16 + (g * 2 + (tig >> 1));
  };
  ld_task(0);
  uint4 rc[DSS][RB][4];
  uint4 rs[DSS][RB];
  const int total = my_nt * NSS;
  auto ld_issue = [&](int slot) {
#pragma unroll
    for (int i = 0; i < DSS; i++) {
      if (i == slot) {
#pragma unroll
        for (int b = 0; b < RB; b++) {
          rc[i][b][0] = ldg_w(ld_wp + b * RB_WSTRIDE);
          rc[i][b][1] = ldg_w(ld_wp + b * RB_WSTRIDE + 32);
          rc[i][b][2] = ldg_w(ld_wp + b * RB_WSTRIDE + 64);
          rc[i][b][3] = ldg_w(ld_wp + b * RB_WSTRIDE + 96);
          rs[i][b] = ldg_w(ld_sp + b * RB_SSTRIDE);
        }
      }
    }
    ld_wp += 128;
    ld_sp += 16;
    if (++ld_ss == NSS) {
      ld_ss = 0;
      if (++ld_tl < my_nt) ld_task(ld_tl);
    }
  };
#pragma unroll
  for (int i = 0; i < DSS; i++)
    if (i < total) ld_issue(i);
  if (a.pdl) griddep_wait();

  const __nv_bfloat16* __restrict__ xb = a.x;
  for (int tl = 0; tl < my_nt; tl++) {
    const TaskInfo ti = decode_task(s_int, (int)blockIdx.x + tl * G, NRBG);
    const int rb0 = (ti.rbg * RBG + r) * RB;
    int xo[NT8];
#pragma unroll
    for (int n = 0; n < NT8; n++) {
      const int idx = ti.tt * TT + n * 8 + g;
      int off = -1;
      if (idx < ti.cnt) {
        const int p = s_tok[ti.tb + idx];
        off = (GATED ? (p >> 3) : p) * HD + tig * 8;
      }
      xo[n] = off;
    }
    float acc[RB][NT8][4];
#pragma unroll
    for (int b = 0; b < RB; b++)
#pragma unroll
      for (int n = 0; n < NT8; n++) acc[b][n][0] = acc[b][n][1] = acc[b][n][2] = acc[b][n][3] = 0.f;
    const int c_begin = ks * NSS * 8;
    const int c_end = c_begin + NSS * 8;
    uint4 xc[NT8];
#pragma unroll
    for (int n = 0; n < NT8; n++) xc[n] = (xo[n] >= 0) ? ldg_x(xb + xo[n] + c_begin * 32) : make_uint4(0, 0, 0, 0);
    int cabs = c_begin;
    for (int ss0 = 0; ss0 < NSS; ss0 += DSS) {
#pragma unroll
      for (int i = 0; i < DSS; i++) {
        uint4 wv4[RB][4], sc[RB];
#pragma unroll
        for (int b = 0; b < RB; b++) {
          wv4[b][0] = rc[i][b][0]; wv4[b][1] = rc[i][b][1]; wv4[b][2] = rc[i][b][2]; wv4[b][3] = rc[i][b][3];
          sc[b] = rs[i][b];
        }
        const int n_glob = (tl * NSS + ss0 + i);
        if (n_glob + DSS < total) ld_issue(i);
#pragma unroll
        for (int cc = 0; cc < 8; cc++) {
          uint4 xv[NT8];
#pragma unroll
          for (int n = 0; n < NT8; n++) xv[n] = xc[n];
          if (cabs + 1 < c_end) {
#pragma unroll
            for (int n = 0; n < NT8; n++)
              if (xo[n] >= 0) xc[n] = ldg_x(xb + xo[n] + (cabs + 1) * 32);
          }
          cabs++;
#pragma unroll
          for (int b = 0; b < RB; b++) {
            const uint32_t sw = sel_word(sc[b], cc >> 1);
            const uint32_t Sg = scale2<SFGEN>(sw, (cc & 1) * 2, s_lut);
            const uint32_t Sg8 = scale2<SFGEN>(sw, (cc & 1) * 2 + 1, s_lut);
            const uint4 wv = wv4[b][cc >> 1];
#pragma unroll
            for (int j = 0; j < 2; j++) {
              const uint32_t q = sel_word(wv, (cc & 1) * 2 + j);
              uint32_t a0, a1, a2, a3;
              dequant(q, a0, a1, a2, a3);
              a0 = hmul2(a0, Sg);
              a2 = hmul2(a2, Sg);
              a1 = hmul2(a1, Sg8);
              a3 = hmul2(a3, Sg8);
#pragma unroll
              for (int n = 0; n < NT8; n++)
                mma16816(acc[b][n], a0, a1, a2, a3, j ? xv[n].z : xv[n].x, j ? xv[n].w : xv[n].y);
            }
          }
        }
      }
    }
    // ---- reduction over k-slices
    if (KS > 1) {
      float* red = s_red + (tl & 1) * RED_PER;
      if (ks > 0) {
#pragma unroll
        for (int b = 0; b < RB; b++)
#pragma unroll
          for (int n = 0; n < NT8; n++)
#pragma unroll
            for (int v = 0; v < 4; v++)
              red[(((((ks - 1) * RBG + r) * RB + b) * NT8 + n) * 4 + v) * 32 + lane] = acc[b][n][v];
      }
      __syncthreads();
      if (ks == 0) {
#pragma unroll
        for (int k2 = 1; k2 < KS; k2++)
#pragma unroll
          for (int b = 0; b < RB; b++)
#pragma unroll
            for (int n = 0; n < NT8; n++)
#pragma unroll
              for (int v = 0; v < 4; v++)
                acc[b][n][v] += red[(((((k2 - 1) * RBG + r) * RB + b) * NT8 + n) * 4 + v) * 32 + lane];
      }
    }
    if (ks == 0) {
      const float gs = a.gsc[ti.e];
#pragma unroll
      for (int n = 0; n < NT8; n++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int idx = ti.tt * TT + n * 8 + 2 * tig + h;
          if (idx < ti.cnt) {
            const int p = s_tok[ti.tb + idx];
#pragma unroll
            for (int b = 0; b < RB; b++) {
              const int rb = rb0 + b;
              if (GATED) {
                const float gt = acc[b][n][h] * gs, up = acc[b][n][2 + h] * gs;
                const float v = gt / (1.f + __expf(-gt)) * up;
                reinterpret_cast<__nv_bfloat16*>(a.out)[(size_t)p * HD + rb * 8 + g] = __float2bfloat16_rn(v);
              } else {
                float* y = reinterpret_cast<float*>(a.out) + (size_t)p * HD + rb * 16 + g;
                y[0] = acc[b][n][h] * gs;
                y[8] = acc[b][n][2 + h] * gs;
              }
            }
          }
        }
      }
    }
  }
}

// K3: one CTA per token, 512 threads x 8 elements.
template <bool PDLWAIT>
__global__ void __launch_bounds__(512) moe_combine(const int* __restrict__ ids, const float* __restrict__ topw,
                                                   const float* __restrict__ y, const float* __restrict__ nw,
                                                   __nv_bfloat16* __restrict__ out, int lstart, int lcount) {
  __shared__ float s_red[16][8];
  __shared__ float s_fin[8];
  const int t = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int lid[8];
  float gw[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    const int e = __ldg(ids + t * 8 + s) - lstart;
    lid[s] = ((unsigned)e < (unsigned)lcount) ? 1 : 0;
    gw[s] = __ldg(topw + t * 8 + s);
  }
  const float4 n0 = __ldg(reinterpret_cast<const float4*>(nw) + tid * 2);
  const float4 n1 = __ldg(reinterpret_cast<const float4*>(nw) + tid * 2 + 1);
  if (PDLWAIT) griddep_wait();
  float z[8][8];
  float ss[8];
#pragma unroll
  for (int s = 0; s < 8; s++) {
    ss[s] = 0.f;
    if (lid[s]) {
      const float4* yp = reinterpret_cast<const float4*>(y + ((size_t)t * 8 + s) * HD) + tid * 2;
      const float4 v0 = yp[0], v1 = yp[1];
      z[s][0] = v0.x * n0.x; z[s][1] = v0.y * n0.y; z[s][2] = v0.z * n0.z; z[s][3] = v0.w * n0.w;
      z[s][4] = v1.x * n1.x; z[s][5] = v1.y * n1.y; z[s][6] = v1.z * n1.z; z[s][7] = v1.w * n1.w;
#pragma unroll
      for (int i = 0; i < 8; i++) ss[s] += z[s][i] * z[s][i];
    } else {
#pragma unroll
      for (int i = 0; i < 8; i++) z[s][i] = 0.f;
    }
  }
#pragma unroll
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss[s] += __shfl_xor_sync(0xffffffffu, ss[s], o);
  }
  if (lane == 0) {
#pragma unroll
    for (int s = 0; s < 8; s++) s_red[warp][s] = ss[s];
  }
  __syncthreads();
  if (warp == 0) {
    const int s = lane & 7;
    float v = 0.f;
    for (int w = lane >> 3; w < 16; w += 4) v += s_red[w][s];
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (lane < 8) s_fin[s] = rsqrtf(v * (1.f / HD) + 1e-8f);
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; i++) o[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; s++) {
    if (lid[s]) {
      const float f = gw[s] * s_fin[s];
#pragma unroll
      for (int i = 0; i < 8; i++) o[i] += f * z[s][i];
    }
  }
  uint4 pk;
  __nv_bfloat162 b0 = __floats2bfloat162_rn(o[0], o[1]), b1 = __floats2bfloat162_rn(o[2], o[3]);
  __nv_bfloat162 b2 = __floats2bfloat162_rn(o[4], o[5]), b3 = __floats2bfloat162_rn(o[6], o[7]);
  pk.x = *reinterpret_cast<uint32_t*>(&b0); pk.y = *reinterpret_cast<uint32_t*>(&b1);
  pk.z = *reinterpret_cast<uint32_t*>(&b2); pk.w = *reinterpret_cast<uint32_t*>(&b3);
  reinterpret_cast<uint4*>(out + (size_t)t * HD)[tid] = pk;
}

}  // namespace moe
"""

# Host side: variant tables generated from Python lists so the sweep and the instantiations agree.
HOST_TMPL = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>

namespace moe {
typedef void (*GemmFn)(GemmArgs);
struct Variant { GemmFn fn; int nw, ks, rb, nt8, dss, gated, minb, sfgen; };
static const Variant VARIANTS[] = {
%(variants)s
};
static const int NVAR = sizeof(VARIANTS) / sizeof(VARIANTS[0]);

static size_t smem_bytes(const Variant& v, int bs) {
  const int rbg = v.nw / v.ks;
  const size_t red = v.ks > 1 ? (size_t)(v.ks - 1) * rbg * v.rb * v.nt8 * 4 * 32 * 4 : 0;
  const int mw = (bs + 31) / 32;
  size_t b = SI_N * 4 + (v.sfgen ? 1024 : 0) + 2 * red + 32 * (size_t)mw * 4 + (size_t)((bs * 8 + 7) & ~7) * 2 + (size_t)bs * 8;
  return (b + 15) & ~(size_t)15;
}

static void launch(const void* fn, int grid, int block, size_t smem, bool pdl, cudaStream_t st, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}
}  // namespace moe

int num_variants() { return moe::NVAR; }

std::vector<int64_t> variant_info(int i) {
  const moe::Variant& v = moe::VARIANTS[i];
  cudaFuncAttributes at;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&at, (const void*)v.fn));
  return {v.nw, v.ks, v.rb, v.nt8, v.dss, v.gated, v.minb, v.sfgen, at.numRegs, (int64_t)at.localSizeBytes, at.maxThreadsPerBlock};
}

int64_t variant_smem(int i, int bs) { return (int64_t)moe::smem_bytes(moe::VARIANTS[i], bs); }

void set_max_smem(int i, int64_t bytes) {
  C10_CUDA_CHECK(cudaFuncSetAttribute((const void*)moe::VARIANTS[i].fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

int max_blocks_per_sm(int i, int bs) {
  const moe::Variant& v = moe::VARIANTS[i];
  int nb = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.nw * 32, moe::smem_bytes(v, bs)));
  return nb;
}

void gemm(int64_t vi, int64_t grid, torch::Tensor ids, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gsc,
          torch::Tensor x, torch::Tensor out, int64_t lstart, int64_t lcount, int64_t nrb, bool pdl) {
  const moe::Variant& v = moe::VARIANTS[vi];
  moe::GemmArgs a;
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
  a.pdl = pdl ? 1 : 0;
  void* args[] = {&a};
  moe::launch((const void*)v.fn, (int)grid, v.nw * 32, moe::smem_bytes(v, a.bs), pdl,
              at::cuda::getCurrentCUDAStream(), args);
}

void combine(torch::Tensor ids, torch::Tensor topw, torch::Tensor y, torch::Tensor nw, torch::Tensor out,
             int64_t lstart, int64_t lcount, bool pdl) {
  const int* ip = ids.data_ptr<int>();
  const float* tp = topw.data_ptr<float>();
  const float* yp = y.data_ptr<float>();
  const float* np_ = nw.data_ptr<float>();
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  int ls = (int)lstart, lc = (int)lcount;
  void* args[] = {(void*)&ip, (void*)&tp, (void*)&yp, (void*)&np_, (void*)&op, &ls, &lc};
  const void* fn = pdl ? (const void*)moe::moe_combine<true> : (const void*)moe::moe_combine<false>;
  moe::launch(fn, (int)ids.size(0), 512, 0, pdl, at::cuda::getCurrentCUDAStream(), args);
}
"""

PYBIND = r"""
m.def("num_variants", &num_variants);
m.def("variant_info", &variant_info);
m.def("variant_smem", &variant_smem);
m.def("set_max_smem", &set_max_smem);
m.def("max_blocks_per_sm", &max_blocks_per_sm);
m.def("gemm", &gemm);
m.def("combine", &combine);
"""


def build_source(variants):
    """variants: list of (nw, ks, rb, nt8, dss, gated, minb, sfgen)."""
    lines = []
    for nw, ks, rb, nt8, dss, gated, minb, sfgen in variants:
        fn = (f"moe_gemm<{nw},{ks},{rb},{nt8},{dss},{'true' if gated else 'false'},"
              f"{minb},{'true' if sfgen else 'false'}>")
        lines.append(f"  {{(GemmFn){fn}, {nw}, {ks}, {rb}, {nt8}, {dss}, {int(gated)}, {minb}, {int(sfgen)}}},")
    return CUDA_SRC + HOST_TMPL % {"variants": "\n".join(lines)}

# ----------------------------------------------------------------------------------------------- python driver
import hashlib
import math
import os
import statistics
import sys
import time
from typing import TypedDict

import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


HD = 4096
LOCAL0, NLOCAL = 0, 32          # the bank prepared (ep8 rank 0 after the busiest rotation), as in baseline.py
BS_CHUNK = 1024                 # larger batches run as independent 1024-token chunks
TUNE = False
TUNE_BUDGET_S = 170.0
VERBOSE = True

# (nw, ks, rb, nt8, dss, gated, minb, sfgen)
_SHAPES = ((4, 1, 1, 2), (8, 1, 1, 2), (2, 1, 1, 2), (2, 1, 1, 4), (4, 1, 1, 4),
           (1, 1, 1, 2), (1, 1, 2, 2), (2, 1, 2, 2), (1, 1, 1, 4),
           (1, 2, 2, 1), (1, 2, 4, 1), (1, 1, 4, 2), (1, 2, 2, 2), (2, 2, 2, 1),
           (4, 1, 1, 1), (2, 1, 1, 1), (1, 1, 2, 1))
VARIANTS = []
for _gated in (1, 0):
    for _ks, _rb, _nt8, _dss in _SHAPES:
        _heavy = _rb * _nt8 >= 4 or _rb * _dss >= 4
        VARIANTS.append((8, _ks, _rb, _nt8, _dss, _gated, 1 if _heavy else (3 if _dss == 1 and _rb == 1 else 2), 0))
    VARIANTS.append((8, 2, 1, 2, 2, _gated, 2, 1))   # generic-scale fallback variant


def _vid(nw, ks, rb, nt8, dss, gated, sfgen=0):
    for i, v in enumerate(VARIANTS):
        if v[:6] == (nw, ks, rb, nt8, dss, gated) and v[7] == sfgen:
            return i
    raise KeyError((nw, ks, rb, nt8, dss, gated, sfgen))


# defaults per bs bucket: (k1 (nw,ks,rb,nt8,dss), k1 ctas/sm, k2 (...), k2 ctas/sm, pdl)
DEFAULTS = {
    1: ((8, 4, 1, 1, 2), 2, (8, 8, 1, 1, 2), 2, 1),
    8: ((8, 2, 1, 1, 2), 2, (8, 2, 1, 1, 2), 2, 1),
    16: ((8, 2, 1, 1, 2), 2, (8, 2, 1, 1, 2), 2, 1),
    32: ((8, 1, 1, 2, 2), 2, (8, 2, 1, 1, 2), 2, 1),
    128: ((8, 1, 2, 2, 1), 2, (8, 1, 2, 2, 1), 2, 1),
    256: ((8, 1, 2, 4, 1), 1, (8, 1, 2, 2, 1), 2, 1),
}
BUCKETS = tuple(sorted(DEFAULTS))

_EXT = None


def _log(*a):
    if VERBOSE:
        print(*a, flush=True)


def _build_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load_inline

    if os.environ.get("MOE_ARCH"):  # compile-only checks without touching the GPU
        major, minor = (int(c) for c in os.environ["MOE_ARCH"].split("."))
    else:
        major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    src = build_source(VARIANTS)
    h = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    import tempfile
    bdir = os.path.join(tempfile.gettempdir(), f"moe_w4a16_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    _EXT = load_inline(
        name=f"moe_w4a16_{h}",
        build_directory=bdir,
        cpp_sources="",
        cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + PYBIND + "\n}\n",
        extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                           "--expt-relaxed-constexpr", "-lineinfo"],
        extra_cflags=["-O3"],
        verbose=False,
    )
    if saved_arch is None:
        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
    else:
        os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    _log(f"[build] {time.time() - t0:.1f}s arch=sm_{arch} variants={len(VARIANTS)}")
    return _EXT


# --------------------------------------------------------------------------------------------- repacking
# Layout L11: output o (0..3: a0,a1,a2,a3), half (lo/hi bf16), code bit b (0 m, 1 e0, 2 e1, 3 sign) -> word bit.
_TGT = (6, 7, 8, 15)
POS = [[[0] * 4 for _ in range(2)] for _ in range(4)]
for _h in range(2):
    for _b in range(4):
        t = _TGT[_b] + 16 * _h
        POS[0][_h][_b] = t
        POS[1][_h][_b] = t - 3
        POS[2][_h][_b] = (t - 6) if _b < 3 else (t - 1)
        POS[3][_h][_b] = (t + 3) if _b < 3 else (t - 2)
assert sorted(p for o in POS for h in o for p in h) == list(range(32))


def _row_order(rows, gated, device):
    if not gated:
        return torch.arange(rows, device=device)
    i = rows // 2
    rb = torch.arange(rows // 16, device=device).view(-1, 1)
    m = torch.arange(16, device=device).view(1, -1)
    return torch.where(m < 8, rb * 8 + m, i + rb * 8 + (m - 8)).reshape(-1)


def _repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb,64,32,4],
    scales uint8 [nrb,16,16,16]). Lossless; codes of groups whose scale is 0 are zeroed (their values are 0)."""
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
    c = codes.view(nrb, 2, 8, 64, 2, 4, 2, 4)            # rb, h', g, q, c', tig, j, i
    c = c.permute(0, 3, 2, 5, 4, 6, 1, 7).reshape(nrb, 64, 32, 4, 8).to(torch.int64)  # (..., (h', i))
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for hp in range(2):
        for i in range(4):
            o = 2 * (i >> 1) + hp
            half = i & 1
            code = c[..., hp * 4 + i]
            for b in range(4):
                word |= ((code >> b) & 1) << POS[o][half][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 16, 8, 2).permute(0, 3, 2, 5, 4, 1).contiguous()   # rb, qq, g, t2, c'', h'
    return word, s


def _repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q_l, s_l = [], []
        for e in range(start, start + count):
            q, s = _repack_one(weights[name][e], weights[name + "_sf"][e], gated)
            q_l.append(q)
            s_l.append(s)
        out[name + "_q"] = torch.stack(q_l).contiguous()
        out[name + "_s"] = torch.stack(s_l).contiguous()
        out[name + "_nrb"] = q_l[0].shape[0]
        out[name + "_gs"] = (weights[name + "_gs"][start:start + count].float() * 256.0).contiguous()
        del q_l, s_l
    sfu = torch.cat([weights[n + "_sf"][start:start + count].view(torch.uint8).flatten() for n in ("w13", "w2")])
    # fast scale path: every scale byte is 0 or a positive normal E4M3 (exponent field 1..15, not NaN)
    exp = (sfu >> 3) & 0xF
    ok = ((sfu == 0) | ((sfu < 0x80) & (exp > 0) & (sfu != 0x7F))).all()
    out["sf_fast"] = bool(ok)
    return out


# --------------------------------------------------------------------------------------------- launching
_NSM = None
_OCC = {}


def _num_sms():
    global _NSM
    if _NSM is None:
        _NSM = torch.cuda.get_device_properties(0).multi_processor_count
    return _NSM


def _init_occupancy():
    """Per variant: CTAs/SM at the largest chunk's shared memory (host queries only here, never in kernel_fn)."""
    ext = _EXT
    for i in range(len(VARIANTS)):
        sm = ext.variant_smem(i, BS_CHUNK)
        if sm > 48 * 1024:
            ext.set_max_smem(i, min(sm, 227 * 1024))
        _OCC[i] = max(1, ext.max_blocks_per_sm(i, BS_CHUNK))


def _grid(vi, bs, cps):
    return _num_sms() * max(1, min(cps, _OCC[vi]))


def _pick(state, bs):
    table = state["table"]
    b = min(BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))
    return table[b]


def _fused(x, ids, topw, state, choice, lstart, lcount):
    ext = _EXT
    bs = x.shape[0]
    v1, c1, v2, c2, pdl = choice
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    inter = torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((bs * 8, HD), dtype=torch.float32, device=x.device)
    out = torch.empty((bs, HD), dtype=torch.bfloat16, device=x.device)
    ext.gemm(v1, _grid(v1, bs, c1), ids, state["w13_q"], state["w13_s"], state["w13_gs"], x, inter,
             lstart, lcount, state["w13_nrb"], False)
    ext.gemm(v2, _grid(v2, bs, c2), ids, state["w2_q"], state["w2_s"], state["w2_gs"], inter, y,
             lstart, lcount, state["w2_nrb"], bool(pdl))
    ext.combine(ids, topw, y, state["norm_w"], out, lstart, lcount, bool(pdl))
    return out


# --------------------------------------------------------------------------------------------- fallbacks
def _torch_path(data, weights):
    """Correct and slow: per routed local expert, fp32 dequant."""
    cfg = data["config"]
    x = data["hidden_states"].float()
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    lo, cnt = cfg["local_start"], cfg["local_count"]
    d = cfg["d_expert"]
    w = weights["post_norm_w"].float() + 1.0
    for e in range(lo, lo + cnt):
        mask = ids == e
        g = (data["topk_weights"] * mask).sum(-1)
        sel = mask.any(-1)
        h = x @ dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        inter = (torch.nn.functional.silu(h[:, :d]) * h[:, d:]).to(torch.bfloat16).float()
        yv = (inter @ dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T) * w
        yv = yv * torch.rsqrt(yv.pow(2).mean(-1, keepdim=True) + 1e-8)
        out += (g * sel)[:, None] * yv
    return out.to(torch.bfloat16)


def _sgl_prepare(weights):
    """SGLang's own Marlin MoE path (as baseline.py), used only if the fused CUDA path is unavailable."""
    import types
    from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    dev = weights["w13"].device
    sl = slice(LOCAL0, LOCAL0 + NLOCAL)
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16), moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2, params_dtype=torch.bfloat16,
        w13_weight=weights["w13"][sl].contiguous(), w2_weight=weights["w2"][sl].contiguous(),
        w13_weight_scale=weights["w13_sf"][sl].contiguous(), w2_weight_scale=weights["w2_sf"][sl].contiguous(),
        w13_weight_scale_2=weights["w13_gs"][sl].contiguous(), w2_weight_scale_2=weights["w2_gs"][sl].contiguous())
    prepare_moe_nvfp4_layer_for_marlin(layer)
    emap = torch.full((256,), -1, dtype=torch.int32, device=dev)
    emap[sl] = torch.arange(NLOCAL, dtype=torch.int32, device=dev)
    return {"w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
            "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
            "emap": emap, "size_n": layer.intermediate_size_per_partition,
            "ws": marlin_make_workspace(dev, max_blocks_per_sm=4),
            "norm_w": (weights["post_norm_w"].float() + 1.0).to(torch.bfloat16)}


def _sgl_kernel(data, st):
    from sgl_kernel.scalar_type import scalar_types
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum)
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    x = data["hidden_states"].contiguous()
    m, k = x.shape
    n = st["size_n"]
    lids = st["emap"][data["topk_ids"].to(torch.int32)].contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    for bm in (8, 16, 32, 48, 64):
        if m * 8 / NLOCAL / bm < 0.9:
            break
    sid, bexp, npad = moe_align_block_size(lids, bm, 256)
    c2 = torch.empty((m * 8, n), device=x.device, dtype=x.dtype)
    c13 = torch.empty((m * 8 * max(2 * n, k),), device=x.device, dtype=x.dtype)
    c1 = c13[: m * 8 * 2 * n].view(-1, 2 * n)
    c3 = c13[: m * 8 * k].view(-1, k)
    common = dict(moe_block_size=bm, mul_topk_weights=False, is_ep=True, b_q_type=scalar_types.float4_e2m1f,
                  is_k_full=True, use_atomic_add=False, use_fp32_reduce=True, is_zp_float=False)
    c1 = moe_wna16_marlin_gemm(x, c1, st["w13"], None, st["w13_s"], st["w13_gs"], None, None, None, st["ws"],
                               sid, bexp, npad, tw, top_k=8, size_m=m, size_n=2 * n, size_k=k, **common)
    silu_and_mul(c1.view(-1, 2 * n), c2, expert_ids=lids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(c2, c3, st["w2"], None, st["w2_s"], st["w2_gs"], None, None, None, st["ws"],
                              sid, bexp, npad, tw, top_k=1, size_m=m * 8, size_n=k, size_k=n, **common).view(m, 8, k)
    return fused_post_expert_norm_weighted_sum(y, tw, norm_weight=st["norm_w"], eps=1e-8, weight_first=True,
                                               slot_expert_ids=lids)


# --------------------------------------------------------------------------------------------- synthetic routing
def _synth(bs, seed, dist="normal", device="cuda"):
    """Router-like synthetic inputs (uniform scores plus heavy-tailed expert popularity), rotated so experts
    0-31 are the busiest 32-expert group, as the judge's ep8 loads are."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, HD), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    if dist == "normal":
        z = torch.randn((256,), generator=gen, device=device)
        u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    else:
        scores = scores + torch.rand((256,), generator=gen, device=device).pow(6) * 4
    r = scores.topk(8, dim=-1)
    ids = r.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    w = (r.values / r.values.sum(-1, keepdim=True)).float()
    cfg = {"bs": bs, "d_hidden": HD, "d_expert": HD, "n_experts": 256, "local_start": 0, "local_count": 32,
           "top_k": 8, "sharding": "ep8"}
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(), "topk_weights": w.contiguous(),
            "config": cfg}


def _ref_out(data, weights):
    return _torch_path(data, weights).float()


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


# --------------------------------------------------------------------------------------------- timing (prepare only)
def _graph_time(fn, flush, reps=15):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for a, b in ev:
        flush.add_(1.0)
        a.record()
        g.replay()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    del g
    return ts[len(ts) // 2]


# --------------------------------------------------------------------------------------------- API
def prepare(weights):
    dev = weights["w13"].device
    state = {"weights": weights, "mode": "torch", "table": {}}
    state["norm_w"] = (weights["post_norm_w"].float() + 1.0).contiguous()
    t0 = time.time()
    try:
        _build_ext()
        _num_sms()
        _init_occupancy()
        state.update(_repack(weights, LOCAL0, NLOCAL))
        state["sfgen_ids"] = (_vid(8, 2, 1, 2, 2, 1, 1), _vid(8, 2, 1, 2, 2, 0, 1))
        state["table"] = {b: (_vid(*k1, 1), c1, _vid(*k2, 0), c2, pdl) for b, (k1, c1, k2, c2, pdl) in DEFAULTS.items()}
        regs = []
        for i in range(len(VARIANTS)):
            info = _EXT.variant_info(i)
            regs.append(f"{'K1' if VARIANTS[i][5] else 'K2'}{_fmt_v(i)}{'g' if VARIANTS[i][7] else ''}:"
                        f"{info[8]}r{info[9]}L{_OCC[i]}o")
        _log("[regs] " + " ".join(regs))
        # self-test against an fp32 torch path on synthetic routings
        worst = 0.0
        for bs, dist in ((1, "normal"), (5, "normal"), (40, "normal"), (128, "skewed"), (257, "normal")):
            d = _synth(bs, 1000 + bs, dist, dev)
            ref = _ref_out(d, weights)
            got = _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, _pick(state, bs), 0, 32)
            torch.cuda.synchronize()
            err = _rel(got, ref)
            worst = max(worst, err)
            if not (err < 1e-2) or not torch.isfinite(got).all():
                raise RuntimeError(f"self-test failed bs={bs} {dist}: rel err {err:.3e}")
        state["mode"] = "fused"
        _log(f"[prepare] fused path ok, self-test worst rel err {worst:.2e}, sf_fast={state['sf_fast']}, "
             f"{time.time() - t0:.1f}s")
        if TUNE:
            state["table"] = _tune(state, weights)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        i = msg.find("error")
        _log(f"[prepare] fused path unavailable ({type(e).__name__}): {msg[:400]} ... {msg[max(0, i - 200):i + 1200]}")
        state["mode"] = "torch"
        try:
            state["sgl"] = _sgl_prepare(weights)
            state["mode"] = "sgl"
            _log("[prepare] using SGLang Marlin fallback")
        except Exception as e2:  # noqa: BLE001
            _log(f"[prepare] SGLang fallback unavailable ({type(e2).__name__}: {str(e2)[:200]}); torch path")
    return state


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
        return _fused(x, ids, topw, state, _pick(state, bs), lstart, lcount)
    outs = []
    for i in range(0, bs, BS_CHUNK):
        j = min(bs, i + BS_CHUNK)
        outs.append(_fused(x[i:j], ids[i:j], topw[i:j], state, _pick(state, j - i), lstart, lcount))
    return torch.cat(outs, 0)


EXP_BYTES = {"w13": 2 * HD * HD * (0.5 + 1 / 16), "w2": HD * HD * (0.5 + 1 / 16)}
TUNE_SEEDS = (11, 22, 33)


def _cands(bs, gated):
    """Pruned per-bs candidate list: (variant id, ctas per SM)."""
    out = []
    for i, v in enumerate(VARIANTS):
        nw, ks, rb, nt8, dss, gt, minb, sfgen = v
        if gt != gated or sfgen:
            continue
        if bs <= 16 and (nt8 > 2 or rb > 1):
            continue
        if bs <= 32 and nt8 * rb >= 8:
            continue
        if bs >= 64 and ks >= 4:
            continue
        if bs >= 128 and ks >= 2 and rb == 1 and nt8 == 1:
            continue
        for cps in (1, 2, 3, 4):
            if cps <= _OCC[i] and not (minb == 1 and cps > 2) and not (minb == 2 and cps > 3):
                out.append((i, cps))
    return out


def _fmt_v(i):
    nw, ks, rb, nt8, dss, gt, minb, sfgen = VARIANTS[i]
    return f"k{ks}r{rb}n{nt8}d{dss}"


def _tune(state, weights):
    t0 = time.time()
    ext = _EXT
    dev = weights["w13"].device
    flush = torch.empty(512 * 2**20 // 4, dtype=torch.float32, device=dev)
    tiny = torch.zeros(1, device=dev)
    lines = []
    cal = [f"empty={_graph_time(lambda: tiny.add_(1), flush):.2f}"]
    for mb in (74, 250, 684):
        buf = state["w13_q"].view(torch.uint8).flatten()[: mb * 10**6].view(torch.float32)
        cal.append(f"read{mb}MB={_graph_time(lambda: buf.sum(), flush):.1f}")
    lines.append("[cal] " + " ".join(cal))
    table = dict(state["table"])
    for bs in BUCKETS:
        if time.time() - t0 > TUNE_BUDGET_S:
            lines.append(f"[tune] budget hit before bs{bs}")
            break
        datas = [_synth(bs, s * 1000 + bs, "normal", dev) for s in TUNE_SEEDS]
        nexp = []
        for d in datas:
            ids = d["topk_ids"]
            nexp.append(int(ids[(ids >= 0) & (ids < 32)].unique().numel()))
        bufs = []
        for d in datas:
            bufs.append((torch.empty((bs * 8, HD), dtype=torch.bfloat16, device=dev),
                         torch.empty((bs * 8, HD), dtype=torch.float32, device=dev),
                         torch.empty((bs, HD), dtype=torch.bfloat16, device=dev)))

        def run_k1(d, b, vi, cps):
            ext.gemm(vi, _grid(vi, bs, cps), d["topk_ids"], state["w13_q"], state["w13_s"], state["w13_gs"],
                     d["hidden_states"], b[0], 0, 32, state["w13_nrb"], False)

        def run_k2(d, b, vi, cps, pdl=False):
            ext.gemm(vi, _grid(vi, bs, cps), d["topk_ids"], state["w2_q"], state["w2_s"], state["w2_gs"],
                     b[0], b[1], 0, 32, state["w2_nrb"], pdl)

        res = {}
        for kname, gated, runner in (("K1", 1, run_k1), ("K2", 0, run_k2)):
            rows = []
            for vi, cps in _cands(bs, gated):
                tsum = 0.0
                for d, b in zip(datas, bufs):
                    if kname == "K2":
                        run_k1(d, b, table[bs][0], table[bs][1])
                    tsum += _graph_time(lambda: runner(d, b, vi, cps), flush, reps=9)
                rows.append((tsum / len(datas), vi, cps))
            rows.sort()
            res[kname] = rows
            mb = statistics.mean(nexp) * EXP_BYTES["w13" if gated else "w2"] / 1e6
            dflt = table[bs][0:2] if gated else table[bs][2:4]
            dt = next((t for t, vi, c in rows if (vi, c) == tuple(dflt)), float("nan"))
            lines.append(f"bs{bs} {kname} {mb:.0f}MB dflt={dt:.1f} | " + " ".join(
                f"{t:.1f}:{_fmt_v(vi)}c{c}({mb / t:.2f})" for t, vi, c in rows[:6]))
        k3t = 0.0
        for d, b in zip(datas, bufs):
            k3t += _graph_time(lambda: ext.combine(d["topk_ids"], d["topk_weights"], b[1], state["norm_w"], b[2], 0, 32, False), flush, reps=9)
        combos = []
        for t1, v1, c1 in res["K1"][:3]:
            for t2, v2, c2 in res["K2"][:2]:
                for pdl in (0, 1):
                    combos.append((v1, c1, v2, c2, pdl))
        full = []
        for ch in combos:
            tsum = 0.0
            for d in datas:
                tsum += _graph_time(lambda: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, ch, 0, 32), flush, reps=11)
            full.append((tsum / len(datas), ch))
        full.sort()
        dfull = 0.0
        for d in datas:
            dfull += _graph_time(lambda: _fused(d["hidden_states"], d["topk_ids"], d["topk_weights"], state, table[bs], 0, 32), flush, reps=11)
        dfull /= len(datas)
        lines.append(f"bs{bs} K3={k3t / len(datas):.1f} experts={nexp} FULL dflt={dfull:.1f} | " + " | ".join(
            f"{t:.1f}:{_fmt_v(c[0])}c{c[1]}+{_fmt_v(c[2])}c{c[3]}p{c[4]}" for t, c in full[:4]))
        if full and full[0][0] < dfull:
            table[bs] = full[0][1]
        del bufs
    del flush
    print(f"[tune] {time.time() - t0:.1f}s {torch.cuda.get_device_name()} torch {torch.__version__}", flush=True)
    print("\n".join(lines), flush=True)
    frozen = {b: (VARIANTS[c[0]][:5], c[1], VARIANTS[c[2]][:5], c[3], c[4]) for b, c in table.items()}
    print("[table] " + repr(frozen), flush=True)
    return table

TUNE = True
