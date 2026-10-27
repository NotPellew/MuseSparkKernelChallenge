# ------------------------------------------------------------------ cold-expert NVFP4 MoE kernels "ck" (round 9)
# The hybrid's cold experts (<= thr routes this call) through one fused NVFP4 kernel pair that decodes every weight
# row exactly once per call: a CTA task = (cold expert, 16 row blocks of 16 weight rows), ALL of the expert's routes
# (<= 128 per pass) as the mma.sync B operand (tokens), weights as the A operand decoded in registers from the MoE
# track's lossless fragment-ordered repack (fx_w13_q / fx_w13_s, same dequant() / scale math as its kernels). The fx
# kernels re-decode a cold expert once per 16-token task (an expert with 120 routes: 8 passes over its weights).
# Pipeline: cp.async ring of S k64 stages (x slices of all routes + the CTA's weight codes), scales one k256
# super-step ahead in registers; dynamic task counter (zeroed by ck_setup), heaviest experts first.
# K1: inter_c[pos] = silu(gs13 * x.Wg) * (gs13 * x.Wu) (BF16, pos = expert-sorted cold position);
# K2: y_c[pos] = gs2 * inter_c[pos].W2 (FP32). No PDL: plain stream-ordered launches.
_CK_CUDA = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__
namespace ck {
constexpr int HD = 4096;
constexpr int NK64 = 64;

DEV void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV uint4 lds128(uint32_t saddr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(saddr) : "memory");
  return r;
}
// weights / scales: prepare-time constants (never written by a kernel of the call)
DEV uint4 ldg_c(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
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
// MoE track layout L11 (fx repack): a0 = q&M, a1 = (q<<3)&M, a2 = mag(q<<6)|sign(q<<1), a3 = mag(q>>3)|sign(q<<2)
DEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u, MM = 0x01C001C0u, MS = 0x80008000u;
  a0 = q & M;
  a1 = (q << 3) & M;
  a2 = ((q << 6) & MM) | ((q << 1) & MS);
  a3 = ((q >> 3) & MM) | ((q << 2) & MS);
}
DEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
// fast scale path (fx sf_fast: every scale byte 0 or a positive normal E4M3): {b_g, b_g8} -> bf16 {S_g}, {S_g8}
DEV void scale2x(uint32_t sw, int cp, uint32_t& Sg, uint32_t& Sg8) {
  const uint32_t x = __byte_perm(sw, 0u, cp ? 0x4342u : 0x4140u);
  const uint32_t t = x * 16u + 0x77007700u;
  __nv_bfloat162 tt = *reinterpret_cast<const __nv_bfloat162*>(&t);
  __nv_bfloat162 lo = __low2bfloat162(tt), hi = __high2bfloat162(tt);
  Sg = *reinterpret_cast<uint32_t*>(&lo);
  Sg8 = *reinterpret_cast<uint32_t*>(&hi);
}

struct Args {
  const int* plan;            // [0] active cold experts na; [1 + 3j ..]: (expert, count, start) by count desc
  const int* xrow;            // K1: token of each expert-sorted cold position
  const uint4* wq;            // fx codes [E][nrb][64][32] uint4
  const uint4* wsf;           // fx scales [E][nrb][16][16] uint4
  const float* gsc;           // [E] global scale * 256
  const __nv_bfloat16* x;     // K1: pn [T, HD]; K2: inter_c [P, HD]
  void* out;                  // K1: inter_c bf16 [P, HD]; K2: y_c fp32 [P, HD]
  const __nv_bfloat16* zrow;  // HD zeros (x source of the padded token slots)
  int* ctr;                   // dynamic task counter (zeroed by ck_setup)
  int nrb;                    // row blocks of 16 rows per expert
};

// one pass of a task: the CTA's RBC row blocks x <= 8 * NTT routes of expert e (positions start .. start + cn - 1)
// over the full K, then the epilogue. Smem stages are sized for NTMAX (stage stride STB).
template <int NW, int RB, int NTT, int NTMAX, int S, bool GATED, int PR, int KPS>
DEV void ck_pass(const Args& a, uint32_t sbase, int e, int cn, int start, int rb0, float gs) {
  constexpr int XSK = NTMAX * 2 * 512;  // x bytes per k64 chunk (NTMAX n8 tiles x 2 k32 chunks x 32 lanes x 16 B)
  constexpr int WSK = NW * RB * 512;    // weight code bytes per k64 chunk
  constexpr int XST = KPS * XSK;        // a stage holds KPS consecutive k64 chunks
  constexpr int STB = KPS * (XSK + WSK);
  constexpr int NST = NK64 / KPS;       // stages per pass
  constexpr int NTH = NW * 32;
  constexpr int XCH = (NTT * 64 + NTH - 1) / NTH;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int nt = (cn + 7) >> 3;
  const uint4* wq = a.wq + ((size_t)e * a.nrb + rb0) * (NK64 * 32) + lane;
  const uint4* wsf = a.wsf + ((size_t)e * a.nrb + rb0) * 256 + g * 2 + (tig >> 1);
  const __nv_bfloat16* xsrc[XCH];
#pragma unroll
  for (int i = 0; i < XCH; i++) {
    const int c = tid + i * NTH;
    const int n = c >> 6, cc2 = (c >> 5) & 1, ln = c & 31;
    const int idx = n * 8 + (ln >> 2);
    const __nv_bfloat16* p = a.zrow;
    if (n < nt && idx < cn) {
      const int pos = start + idx;
      const int row = GATED ? __ldg(a.xrow + pos) : pos;
      p = a.x + (size_t)row * HD;
    }
    xsrc[i] = p + cc2 * 32 + (ln & 3) * 8;
  }
  auto issue = [&](int st, int slot) {
#pragma unroll
    for (int kk = 0; kk < KPS; kk++) {
      const int k64 = st * KPS + kk;
      const uint32_t xs = sbase + (uint32_t)(slot * STB + kk * XSK);
#pragma unroll
      for (int i = 0; i < XCH; i++) {
        const int c = tid + i * NTH;
        if (c < (NTT <= 4 ? NTT : nt) * 64) cp_async16(xs + (uint32_t)(c * 16), xsrc[i] + k64 * 64);
      }
      const uint32_t ws = sbase + (uint32_t)(slot * STB + XST + kk * WSK + (warp * RB) * 512 + lane * 16);
      if (PR != 2)
#pragma unroll
        for (int b = 0; b < RB; b++) cp_async16(ws + (uint32_t)(b * 512), wq + (size_t)b * (NK64 * 32) + k64 * 32);
    }
  };
  float acc[RB][NTT][4];
#pragma unroll
  for (int b = 0; b < RB; b++)
#pragma unroll
    for (int n = 0; n < NTT; n++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[b][n][v] = 0.f;
  uint4 sc[RB], scn[RB];
#pragma unroll
  for (int b = 0; b < RB; b++) {
    sc[b] = ldg_c(wsf + b * 256);
    scn[b] = sc[b];
  }
#pragma unroll
  for (int s = 0; s < S - 1; s++) {
    issue(s, s);
    cp_commit();
  }
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    cp_wait<S - 2>();
    __syncthreads();
    if (st + S - 1 < NST) issue(st + S - 1, (st + S - 1) % S);
    cp_commit();
#pragma unroll
  for (int kk = 0; kk < KPS; kk++) {
    const int k = st * KPS + kk;
    if ((k & 3) == 0 && k + 4 < NK64) {
#pragma unroll
      for (int b = 0; b < RB; b++) scn[b] = ldg_c(wsf + b * 256 + ((k >> 2) + 1) * 16);
    }
    const uint32_t sl = sbase + (uint32_t)((st % S) * STB + kk * XSK);
    const uint32_t swl = sbase + (uint32_t)((st % S) * STB + XST + kk * WSK);
    uint4 wv[RB];
#pragma unroll
    for (int b = 0; b < RB; b++) wv[b] = lds128(swl + (uint32_t)((warp * RB + b) * 512 + lane * 16));
    if (PR == 1) {
#pragma unroll
      for (int b = 0; b < RB; b++) {
        const uint4 xv = lds128(sl + (uint32_t)(lane * 16));
        acc[b][0][k & 3] += __uint_as_float(((wv[b].x ^ wv[b].y ^ wv[b].z ^ wv[b].w ^ xv.x ^ sc[b].x) & 0x3effffffu));
      }
    } else {
#pragma unroll
      for (int cc2 = 0; cc2 < 2; cc2++) {
        uint32_t A[RB][2][4];
#pragma unroll
        for (int b = 0; b < RB; b++) {
          uint32_t Sg, Sg8;
          scale2x(sel_word(sc[b], k & 3), cc2, Sg, Sg8);
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            uint32_t a0, a1, a2, a3;
            dequant(sel_word(wv[b], cc2 * 2 + jj), a0, a1, a2, a3);
            A[b][jj][0] = hmul2(a0, Sg);
            A[b][jj][1] = hmul2(a1, Sg8);
            A[b][jj][2] = hmul2(a2, Sg);
            A[b][jj][3] = hmul2(a3, Sg8);
          }
        }
#pragma unroll
        for (int n = 0; n < NTT; n++) {
          if (NTT <= 4 || n < nt) {
            const uint4 xv = lds128(sl + (uint32_t)((n * 2 + cc2) * 512 + lane * 16));
#pragma unroll
            for (int b = 0; b < RB; b++) {
              mma16816(acc[b][n], A[b][0][0], A[b][0][1], A[b][0][2], A[b][0][3], xv.x, xv.y);
              mma16816(acc[b][n], A[b][1][0], A[b][1][1], A[b][1][2], A[b][1][3], xv.z, xv.w);
            }
          }
        }
      }
    }
    if ((k & 3) == 3) {
#pragma unroll
      for (int b = 0; b < RB; b++) sc[b] = scn[b];
    }
  }
  }
  cp_wait<0>();
  // epilogue: rows g (gate / out row) and g + 8 (up / out row + 8) of each row block, tokens 2 tig + h
#pragma unroll
  for (int n = 0; n < NTT; n++) {
    if (n < nt) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = n * 8 + 2 * tig + h;
        if (idx < cn) {
          const size_t pos = (size_t)(start + idx);
#pragma unroll
          for (int b = 0; b < RB; b++) {
            const int rb = rb0 + b;
            if (GATED) {
              const float gt = acc[b][n][h] * gs, up = acc[b][n][2 + h] * gs;
              const float v = gt / (1.f + __expf(-gt)) * up;
              reinterpret_cast<__nv_bfloat16*>(a.out)[pos * HD + rb * 8 + g] = __float2bfloat16_rn(v);
            } else {
              float* y = reinterpret_cast<float*>(a.out) + pos * HD + rb * 16 + g;
              y[0] = acc[b][n][h] * gs;
              y[8] = acc[b][n][2 + h] * gs;
            }
          }
        }
      }
    }
  }
}

// task loop: dynamic task counter, task = (active cold expert j by count desc, group of NW * RB row blocks); each
// pass covers <= 8 * NTMAX routes with the smallest compiled n-tile count (4 / 8 / 12 / 16) that holds them, so no
// MMA is issued for an empty token tile beyond the next multiple of 4 (a compile-time n loop over a runtime count
// is predicated, not skipped).
template <int NW, int RB, int NTMAX, int S, bool GATED, int PR = 0, int MINB = 1, bool T2 = false, int KPS = 1,
          int LSPLIT = 0>
__global__ void __launch_bounds__(NW * 32, MINB) ck_gemm(Args a) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_task;
  constexpr int RBC = NW * RB;  // row blocks per task
  constexpr bool SPL = LSPLIT > 0 && RB == 2;  // light experts (cnt <= LSPLIT): half-size tasks, 1 row block per warp
  static_assert(LSPLIT <= 32, "a light expert's routes must fit one 4-tile pass");
  const int tid = threadIdx.x, warp = tid >> 5;
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const int na = a.plan[0];
  const int tpe = a.nrb / RBC;
  int nh = na;  // experts sorted by count desc: the heavy ones (full-size tasks) come first
  if (SPL) {
    nh = 0;
    for (int jj = 0; jj < na; jj++) nh += a.plan[2 + 3 * jj] > LSPLIT;
  }
  const int ntask = nh * tpe + (na - nh) * (SPL ? 2 * tpe : tpe);
  while (true) {
    __syncthreads();  // every warp is done with the previous pass's stages and s_task
    if (tid == 0) s_task = atomicAdd(a.ctr, 1);
    __syncthreads();
    const int t = s_task;
    if (t >= ntask) break;
    int j, rb0;
    bool half = false;
    if (t < nh * tpe) {
      j = t / tpe;
      rb0 = (t - j * tpe) * RBC + warp * RB;
    } else {
      const int t2 = t - nh * tpe;
      j = nh + t2 / (2 * tpe);
      rb0 = (t2 % (2 * tpe)) * (RBC / 2) + warp;
      half = true;
    }
    const int e = a.plan[1 + 3 * j], cnt = a.plan[2 + 3 * j], start = a.plan[3 + 3 * j];
    const float gs = a.gsc[e];
    if (SPL && half) {  // cnt <= LSPLIT <= 32: one pass, 2 or 4 token tiles
      if (!T2 || cnt > 16) ck_pass<NW, 1, 4, NTMAX, S, GATED, PR, KPS>(a, sbase, e, cnt, start, rb0, gs);
      else ck_pass<NW, 1, 2, NTMAX, S, GATED, PR, KPS>(a, sbase, e, cnt, start, rb0, gs);
      continue;
    }
    for (int c0 = 0; c0 < cnt; c0 += NTMAX * 8) {
      if (c0 > 0) __syncthreads();  // previous pass's stages fully consumed
      const int cn = min(cnt - c0, NTMAX * 8);
      const int nt = (cn + 7) >> 3;
      if (NTMAX >= 16 && nt > 12) ck_pass<NW, RB, (NTMAX >= 16 ? 16 : 4), NTMAX, S, GATED, PR, KPS>(a, sbase, e, cn, start + c0, rb0, gs);
      else if (NTMAX >= 12 && nt > 8) ck_pass<NW, RB, (NTMAX >= 12 ? 12 : 4), NTMAX, S, GATED, PR, KPS>(a, sbase, e, cn, start + c0, rb0, gs);
      else if (NTMAX >= 8 && nt > 4) ck_pass<NW, RB, (NTMAX >= 8 ? 8 : 4), NTMAX, S, GATED, PR, KPS>(a, sbase, e, cn, start + c0, rb0, gs);
      else if (!T2 || nt > 2) ck_pass<NW, RB, 4, NTMAX, S, GATED, PR, KPS>(a, sbase, e, cn, start + c0, rb0, gs);
      else ck_pass<NW, RB, 2, NTMAX, S, GATED, PR, KPS>(a, sbase, e, cn, start + c0, rb0, gs);
    }
  }
}

// one warp: cold counts (0 < cnt <= thr), positions by local expert id, active list by count desc; zeroes the
// scatter cursors and both task counters
__global__ void ck_setup(const int* __restrict__ cnt, int thr, int* plan, int* pe, int* cur, int* ctr) {
  const int e = threadIdx.x;
  int c = cnt[e];
  c = (c > 0 && c <= thr) ? c : 0;
  int incl = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (e >= o) incl += v;
  }
  const int start = incl - c;
  int rank = 0;
#pragma unroll
  for (int o = 0; o < 32; o++) {
    const int co = __shfl_sync(0xffffffffu, c, o);
    rank += (co > c) || (co == c && o < e);
  }
  const int na = __popc(__ballot_sync(0xffffffffu, c > 0));
  if (c > 0) {
    plan[1 + 3 * rank] = e;
    plan[2 + 3 * rank] = c;
    plan[3 + 3 * rank] = start;
  }
  pe[e] = start;
  pe[32 + e] = c;
  cur[e] = 0;
  if (e == 0) {
    plan[0] = na;
    ctr[0] = 0;
    ctr[1] = 0;
  }
}

// each cold route (lidc >= 0) takes a slot of its expert's segment: xrow[pos] = token, posc[route] = pos (else -1)
__global__ void ck_scatter(const int* __restrict__ lidc, int n_routes, const int* __restrict__ pe, int* cur, int* xrow,
                           int* posc, int cap) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n_routes) return;
  const int e = lidc[r];
  int p = -1;
  if (e >= 0 && e < 32) {
    const int slot = atomicAdd(cur + e, 1);
    const int q = pe[e] + slot;
    if (slot < pe[32 + e] && q < cap) {
      p = q;
      xrow[q] = r >> 3;
    }
  }
  posc[r] = p;
}
}  // namespace ck

typedef void (*CkFn)(ck::Args);
struct CkVariant { CkFn fn; int nw, rb, nt, s, gated, pr, minb, t2, kps, lsplit; };
static const CkVariant CK_VARIANTS[] = {
@@VARIANTS@@
};
static const int CK_NVAR = sizeof(CK_VARIANTS) / sizeof(CK_VARIANTS[0]);

static int ck_smem(int vi) {
  const CkVariant& v = CK_VARIANTS[vi];
  return v.s * v.kps * (v.nt * 2 * 512 + v.nw * v.rb * 512);
}
int ck_num_variants() { return CK_NVAR; }
std::vector<int64_t> ck_variant_info(int vi) {
  const CkVariant& v = CK_VARIANTS[vi];
  cudaFuncAttributes at;
  cudaFuncGetAttributes(&at, (const void*)v.fn);
  return {(int64_t)v.nw, (int64_t)v.rb, (int64_t)v.nt, (int64_t)v.s, (int64_t)v.gated, (int64_t)ck_smem(vi),
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes};
}
int ck_prepare_variant(int vi) {
  const CkVariant& v = CK_VARIANTS[vi];
  const int sm = ck_smem(vi);
  if (cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.nw * 32, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void ck_setup(torch::Tensor cnt, int64_t thr, torch::Tensor plan, torch::Tensor pe, torch::Tensor cur, torch::Tensor ctr) {
  auto st = at::cuda::getCurrentCUDAStream();
  ck::ck_setup<<<1, 32, 0, st>>>(cnt.data_ptr<int>(), (int)thr, plan.data_ptr<int>(), pe.data_ptr<int>(),
                                 cur.data_ptr<int>(), ctr.data_ptr<int>());
}
void ck_scatter(torch::Tensor lidc, torch::Tensor pe, torch::Tensor cur, torch::Tensor xrow, torch::Tensor posc) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int n = (int)lidc.numel();
  ck::ck_scatter<<<(n + 255) / 256, 256, 0, st>>>(lidc.data_ptr<int>(), n, pe.data_ptr<int>(), cur.data_ptr<int>(),
                                                  xrow.data_ptr<int>(), posc.data_ptr<int>(), (int)xrow.numel());
}
void ck_gemm(int64_t vi, int64_t grid, torch::Tensor plan, torch::Tensor xrow, torch::Tensor wq, torch::Tensor wsf,
             torch::Tensor gsc, torch::Tensor x, torch::Tensor out, torch::Tensor zrow, torch::Tensor ctr, int64_t nrb) {
  const CkVariant& v = CK_VARIANTS[vi];
  ck::Args a;
  a.plan = plan.data_ptr<int>();
  a.xrow = xrow.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = out.data_ptr();
  a.zrow = reinterpret_cast<const __nv_bfloat16*>(zrow.data_ptr());
  a.ctr = ctr.data_ptr<int>();
  a.nrb = (int)nrb;
  auto st = at::cuda::getCurrentCUDAStream();
  v.fn<<<(int)grid, v.nw * 32, ck_smem((int)vi), st>>>(a);
}
"""
_CK_PYBIND = r"""
m.def("num_variants", &ck_num_variants);
m.def("variant_info", &ck_variant_info);
m.def("prepare_variant", &ck_prepare_variant);
m.def("setup", &ck_setup);
m.def("scatter", &ck_scatter);
m.def("gemm", &ck_gemm);
"""
# (nw, rb, nt, stages, gated): nt n8 token tiles per pass (8 * nt routes; more -> another pass over the weights)
CK_VARIANTS = [(8, 2, 16, 6, 1), (8, 2, 16, 6, 0), (8, 2, 16, 4, 1), (8, 2, 16, 4, 0), (8, 1, 16, 6, 1),
               (8, 1, 16, 6, 0), (4, 2, 16, 6, 1), (4, 2, 16, 6, 0), (8, 2, 8, 8, 1), (8, 2, 8, 8, 0),
               (8, 1, 16, 4, 1), (8, 1, 16, 4, 0)]
CK_SMEM_LOCAL = None  # set by tests: drop variants above this smem (sm_120: 99 KB)
_CK = {}


def _ck_build():
    if "ext" in _CK:
        return _CK["ext"]
    import hashlib
    import os
    import tempfile
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    lines = []
    for vv in CK_VARIANTS:
        nw, rb, nt, s, gated = vv[:5]
        pr = vv[5] if len(vv) > 5 else 0
        minb = vv[6] if len(vv) > 6 else 1
        t2 = vv[7] if len(vv) > 7 else 0
        kps = vv[8] if len(vv) > 8 else 1
        lsp = vv[9] if len(vv) > 9 else 0
        lines.append(f"  {{(CkFn)ck::ck_gemm<{nw},{rb},{nt},{s},{'true' if gated else 'false'},{pr},{minb},"
                     f"{'true' if t2 else 'false'},{kps},{lsp}>, {nw}, {rb}, {nt}, {s}, {gated}, {pr}, {minb}, {t2}, "
                     f"{kps}, {lsp}}},")
    src = _CK_CUDA.replace("@@VARIANTS@@", "\n".join(lines))
    h = hashlib.sha1((src + arch).encode()).hexdigest()[:12]
    saved_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    bdir = os.path.join(tempfile.gettempdir(), f"pf_ck_{h}")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    try:
        ext = load_inline(
            name=f"pf_ck_{h}", build_directory=bdir, cpp_sources="",
            cuda_sources=src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + _CK_PYBIND + "\n}\n",
            extra_cuda_cflags=["-O3", "-std=c++20", f"-gencode=arch=compute_{arch},code=sm_{arch}",
                               "--expt-relaxed-constexpr", "-lineinfo"],
            extra_cflags=["-O3"], verbose=False)
    finally:
        if saved_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = saved_arch
    occ = []
    for i in range(ext.num_variants()):
        info = list(ext.variant_info(i))
        nb = ext.prepare_variant(i) if (CK_SMEM_LOCAL is None or info[5] <= CK_SMEM_LOCAL) else 0
        occ.append(nb)
        info.append(nb)
    _CK["occ"] = occ
    print(f"[ck] build {time.time() - t0:.1f}s sm_{arch} " + " ".join(
        f"#{i}{CK_VARIANTS[i]}:{ext.variant_info(i)[6]}r{ext.variant_info(i)[7]}L/occ{occ[i]}"
        for i in range(len(CK_VARIANTS))), flush=True)
    _CK["ext"] = ext
    return ext


def _ck_y(x, lidc, state, thr, v1, v2, nsm=0):
    """Cold experts (0 < cnt <= thr) through the ck pair -> (y_c FP32 [P, H] by cold position, gs2 applied;
    posc [T * TOPK] route -> position or -1). x = pn [T, H] BF16."""
    ext = _CK["ext"]
    T = x.shape[0]
    n_routes = T * TOPK
    dev = x.device
    P = min(n_routes, N_LOCAL * thr)
    plan = torch.empty(1 + 3 * N_LOCAL, dtype=torch.int32, device=dev)
    pe = torch.empty(2 * N_LOCAL, dtype=torch.int32, device=dev)
    cur = torch.empty(N_LOCAL, dtype=torch.int32, device=dev)
    ctr = torch.empty(2, dtype=torch.int32, device=dev)
    xrow = torch.empty(P, dtype=torch.int32, device=dev)
    posc = torch.empty(n_routes, dtype=torch.int32, device=dev)
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, D_EXPERT), dtype=torch.float32, device=dev)
    ext.setup(state["cnt"], thr, plan, pe, cur, ctr)
    ext.scatter(lidc, pe, cur, xrow, posc)
    nsm = nsm or _num_sms(dev)
    z = state["fx_zrow"]
    ext.gemm(v1, nsm * max(1, _CK["occ"][v1]), plan, xrow, state["fx_w13_q"], state["fx_w13_s"], state["fx_w13_gs"],
             x, inter, z, ctr[0:1], state["fx_w13_nrb"])
    ext.gemm(v2, nsm * max(1, _CK["occ"][v2]), plan, xrow, state["fx_w2_q"], state["fx_w2_s"], state["fx_w2_gs"],
             inter, y, z, ctr[1:2], state["fx_w2_nrb"])
    return y, posc


@triton.jit
def _wsum_hc_kernel(yq_ptr, yc_ptr, w_ptr, lid_ptr, posmap_ptr, posc_ptr, gs_ptr, nw_ptr, out_ptr, eps,
                    H: tl.constexpr, TOPK_: tl.constexpr, HOT: tl.constexpr):
    """_wsum_hf_kernel with the cold experts' rows from the ck pair (FP32 by cold position posc[route], gs2 applied);
    HOT=False: every local route is a ck row (no quack rows, posmap unused)."""
    tok = tl.program_id(0)
    offs = tl.arange(0, H)
    nw = 1.0 + tl.load(nw_ptr + offs).to(tl.float32)  # BF16 weight as given; 1 + w in FP32
    acc = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(TOPK_):
        r = tok * TOPK_ + k
        e = tl.load(lid_ptr + r)
        if HOT:
            pos = tl.load(posmap_ptr + r).to(tl.int64)
        else:
            pos = tl.full((), -1, tl.int64)
        pc = tl.load(posc_ptr + r).to(tl.int64)
        if (e >= 0) & ((pos >= 0) | (pc >= 0)):
            if pos >= 0:
                x = tl.load(yq_ptr + pos * H + offs).to(tl.float32) * tl.load(gs_ptr + e)
            else:
                x = tl.load(yc_ptr + pc * H + offs)
            x = x * nw
            rs = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
            acc += x * (rs * tl.load(w_ptr + r))
    tl.store(out_ptr + tok.to(tl.int64) * H + offs, acc.to(tl.bfloat16))
