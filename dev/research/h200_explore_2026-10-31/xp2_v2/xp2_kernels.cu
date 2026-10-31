// XP2 kernels: does sharing ONE max/rescale across TWO online-softmax tiles save consumer work? (sealed idea 3,
// dev/research/h200_blind_ideas_astra_2026-10-31.md md5 f311a8aa...; question and rules: XP2_PREREG.md)
//
// CONTROLLED CONSUMER-ONLY TEST, NOT A FULL ATTENTION KERNEL. QK is omitted IDENTICALLY in both arms: the score tiles are
// precomputed FP32 (already the raw attention logits), staged in shared memory by the same code in both arms. What remains
// is the real consumer chain per key tile: row max -> rescale factor -> p = 2^(s*log2e - m*log2e) -> BF16 P -> PV (tensor
// core, swap-AB: u^T[d][q] += V^T[d][key] * P^T[key][q]) with u in registers, and the final BF16(u/l).
//
// Arms (template <NB, G, TAG>), per warp, per PAIR of key tiles (slot 0 = tile 2j, slot 1 = tile 2j+1):
//   G=1  two standard online updates, back to back: max1,alpha1,p1,rescale u,PV1 ; max2,alpha2,p2,rescale u,PV2
//   G=2  one joint update: m' = max(m,max s1,max s2); alpha=2^((m-m')*log2e); p1,p2 with m'; rescale u ONCE; PV1; PV2
//   TAG  0/1: byte-identical renamed twin (the A/A control, its own symbol).
// BOTH arms load BOTH score tiles into registers before the first max (same two-score register reservation, same loads,
// same LDS/LDSM/HMMA counts, same dynamic smem, same __launch_bounds__): only the grouping differs. An odd trailing tile
// is a plain single update in both arms (slot 0).
//
// NB = n8 query blocks per warp (queries per warp = 8*NB). Query group QG = 8 (NB=1) or 64 (NB=2,4,8); GW = QG/(8*NB)
// warps share one group's score rows; the other warps of the 8-warp CTA read identical data (own state, own work).
// Fragment layouts follow the PTX ISA mma.m16n8k16 (row.col) and ldmatrix.x4.trans definitions; xp2_ref.py re-derives them
// on the CPU (selftest) and runs the same algorithm lane by lane.
//
// Precision: P is rounded to BF16 for PV (cvt.rn); l accumulates the FP32 p; u accumulates in FP32 (tensor core);
// ex2.approx.ftz; final out = BF16(u / l) with an IEEE division. No fast-math.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifndef XP2_MINB
#define XP2_MINB 2          // min CTAs/SM for __launch_bounds__ (2 = 128-register cap at 256 threads); 1 = natural usage
#endif

namespace xp2 {

constexpr int kThreads = 256;
constexpr int kWarps = 8;
constexpr int kKeys = 64;
constexpr int kD = 64;
constexpr int kSS = 72;                       // score smem row stride (floats): 8*g + 2*t banks, conflict free
constexpr int kVS = 72;                       // V smem row stride (bf16): 144 B, ldmatrix conflict free
constexpr float kC = 1.4426950408889634f;     // log2(e)
constexpr unsigned kFull = 0xffffffffu;

template <int NB> struct Cfg {
  static constexpr int QG = (NB == 1) ? 8 : 64;
  static constexpr int GW = QG / (8 * NB);
  static constexpr int S_SLOT = QG * kSS * 4;
  static constexpr int V_SLOT = kKeys * kVS * 2;
  static constexpr int SMEM = 2 * (S_SLOT + V_SLOT);
  static constexpr int STW = NB * 18;         // state floats per thread: m, l, 16 u
};

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int NB> struct Warp {
  // lane constants
  int lane, g, t, wg;
  const float* srow[NB];            // score row base (slot 0) for query block nb, this lane's (row g, col 2t)
  uint32_t vaddr;                   // shared address of V slot 0 + this lane's ldmatrix row offset
  // running state
  float m[NB], l[NB];
  float acc[4][NB][4];

  __device__ __forceinline__ void init_consts(const float* Ss, uint32_t Vs_shared, int warp) {
    lane = threadIdx.x & 31; g = lane >> 2; t = lane & 3;
    wg = warp % Cfg<NB>::GW;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
      srow[nb] = Ss + (wg * 8 * NB + nb * 8 + g) * kSS + 2 * t;
    vaddr = Vs_shared + (uint32_t)((((lane & 7) + ((lane >> 4) & 1) * 8) * kVS + ((lane >> 3) & 1) * 8) * 2);
  }
  __device__ __forceinline__ void reset() {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      m[nb] = -INFINITY; l[nb] = 0.f;
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nb][i] = 0.f;
    }
  }
  __device__ __forceinline__ void load_state(const float* st) {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      m[nb] = st[nb * 18]; l[nb] = st[nb * 18 + 1];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[mt][nb][i] = st[nb * 18 + 2 + mt * 4 + i];
    }
  }
  __device__ __forceinline__ void store_state(float* st) const {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      st[nb * 18] = m[nb]; st[nb * 18 + 1] = l[nb];
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i) st[nb * 18 + 2 + mt * 4 + i] = acc[mt][nb][i];
    }
  }

  // this lane's 16 scores of one tile for block nb: s[4*kb+{0,1}] = keys 16kb+2t+{0,1}; s[4*kb+{2,3}] = keys 16kb+8+2t+{0,1}
  __device__ __forceinline__ void load_scores(float (&s)[NB][16], int slot) const {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      const float* p = srow[nb] + slot * Cfg<NB>::QG * kSS;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        float2 a = *reinterpret_cast<const float2*>(p + kb * 16);
        float2 b = *reinterpret_cast<const float2*>(p + kb * 16 + 8);
        s[nb][kb * 4 + 0] = a.x; s[nb][kb * 4 + 1] = a.y; s[nb][kb * 4 + 2] = b.x; s[nb][kb * 4 + 3] = b.y;
      }
    }
  }

  // thread-local max of 16 scores
  static __device__ __forceinline__ float lmax16(const float (&s)[16]) {
    float a0 = fmaxf(s[0], s[1]), a1 = fmaxf(s[2], s[3]), a2 = fmaxf(s[4], s[5]), a3 = fmaxf(s[6], s[7]);
    float a4 = fmaxf(s[8], s[9]), a5 = fmaxf(s[10], s[11]), a6 = fmaxf(s[12], s[13]), a7 = fmaxf(s[14], s[15]);
    return fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
  }
  static __device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(kFull, x, 1));
    return fmaxf(x, __shfl_xor_sync(kFull, x, 2));
  }

  // p = 2^(s*C - mc), FP32 sum chain continues from `ls`, BF16-packed B fragments
  template <bool FIRST>
  static __device__ __forceinline__ float probs(const float (&s)[16], float mc, float ls, uint32_t (&pb)[4][2]) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
      float p0 = ex2(fmaf(s[kb * 4 + 0], kC, -mc)), p1 = ex2(fmaf(s[kb * 4 + 1], kC, -mc));
      float p2 = ex2(fmaf(s[kb * 4 + 2], kC, -mc)), p3 = ex2(fmaf(s[kb * 4 + 3], kC, -mc));
      if (FIRST && kb == 0) ls = p0; else ls = ls + p0;
      ls = ls + p1; ls = ls + p2; ls = ls + p3;
      pb[kb][0] = pack_bf16(p0, p1);
      pb[kb][1] = pack_bf16(p2, p3);
    }
    return ls;
  }

  // alpha of query g -> the C-layout owners: this lane holds columns n = 2t, 2t+1 of the n8 block
  __device__ __forceinline__ void route_alpha(float alpha, float& a0, float& a1) const {
    a0 = __shfl_sync(kFull, alpha, 8 * t);
    a1 = __shfl_sync(kFull, alpha, 8 * t + 4);
  }
  __device__ __forceinline__ void rescale_u(int nb, float a0, float a1) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      acc[mt][nb][0] *= a0; acc[mt][nb][1] *= a1; acc[mt][nb][2] *= a0; acc[mt][nb][3] *= a1;
    }
  }

  // u^T += V_slot^T * P^T for all nb (A fragments shared by the NB blocks)
  __device__ __forceinline__ void pv(int slot, const uint32_t (&pb)[NB][4][2]) {
#pragma unroll
    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        uint32_t a[4];
        ldsm_x4_t(a, vaddr + (uint32_t)(slot * Cfg<NB>::V_SLOT + (kb * 16 * kVS + mt * 16) * 2));
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) mma16816(acc[mt][nb], a, pb[nb][kb][0], pb[nb][kb][1]);
      }
  }

  // ---- standard online update of ONE tile (G=1 arm, and the odd-tail tile of both arms) ----
  __device__ __forceinline__ void update_one(const float (&s)[NB][16], int slot) {
    uint32_t pb[NB][4][2];
    float a0[NB], a1[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      float tm = quad_max(lmax16(s[nb]));
      float mn = fmaxf(m[nb], tm);
      float alpha = ex2((m[nb] - mn) * kC);
      float ls = probs<true>(s[nb], mn * kC, 0.f, pb[nb]);
      l[nb] = fmaf(l[nb], alpha, ls);
      m[nb] = mn;
      route_alpha(alpha, a0[nb], a1[nb]);
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) rescale_u(nb, a0[nb], a1[nb]);
    pv(slot, pb);
  }

  // ---- ONE joint update of a PAIR of tiles (G=2 arm) ----
  __device__ __forceinline__ void update_pair(const float (&s1)[NB][16], const float (&s2)[NB][16]) {
    uint32_t pb1[NB][4][2], pb2[NB][4][2];
    float a0[NB], a1[NB];
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      float tm = quad_max(fmaxf(lmax16(s1[nb]), lmax16(s2[nb])));
      float mn = fmaxf(m[nb], tm);
      float alpha = ex2((m[nb] - mn) * kC);
      float mc = mn * kC;
      float ls = probs<true>(s1[nb], mc, 0.f, pb1[nb]);
      ls = probs<false>(s2[nb], mc, ls, pb2[nb]);
      l[nb] = fmaf(l[nb], alpha, ls);
      m[nb] = mn;
      route_alpha(alpha, a0[nb], a1[nb]);
    }
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) rescale_u(nb, a0[nb], a1[nb]);
    pv(0, pb1);
    pv(1, pb2);
  }

  // pins the loaded scores: the loads must complete before this point (in program order with the volatile mma/ldmatrix),
  // so the compiler cannot sink tile 2's loads below tile 1's PV in the G=1 arm (that would shrink its live range for free)
  __device__ __forceinline__ void pin(float (&s)[NB][16]) const {
#pragma unroll
    for (int nb = 0; nb < NB; ++nb)
#pragma unroll
      for (int i = 0; i < 16; ++i) asm volatile("" : "+f"(s[nb][i]));
  }

  template <int G> __device__ __forceinline__ void pair_step() {
    float s1[NB][16], s2[NB][16];
    load_scores(s1, 0);
    load_scores(s2, 1);                     // both arms: both tiles loaded before the first max
    pin(s1);
    pin(s2);
    if constexpr (G == 1) { update_one(s1, 0); update_one(s2, 1); }
    else update_pair(s1, s2);
  }
  __device__ __forceinline__ void tail_step() {
    float s1[NB][16];
    load_scores(s1, 0);
    update_one(s1, 0);
  }

  // BF16(u / l): returns the packed checksum contribution and (last rep) stores the tile
  __device__ __forceinline__ uint32_t finalize(__nv_bfloat16* outw, bool store) {
    uint32_t ck = 0;
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
      float lf = l[nb];
      lf += __shfl_xor_sync(kFull, lf, 1);
      lf += __shfl_xor_sync(kFull, lf, 2);
      float l0 = __shfl_sync(kFull, lf, 8 * t);
      float l1 = __shfl_sync(kFull, lf, 8 * t + 4);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat16 o = __float2bfloat16_rn(acc[mt][nb][i] / ((i & 1) ? l1 : l0));
          ck += (uint32_t)(*reinterpret_cast<uint16_t*>(&o));
          if (store) {
            int q = nb * 8 + 2 * t + (i & 1);
            int d = mt * 16 + g + ((i >> 1) ? 8 : 0);
            outw[q * kD + d] = o;
          }
        }
    }
    return ck;
  }
};

template <int NB, int G, int TAG>
__global__ void __launch_bounds__(kThreads, XP2_MINB)
pair_kernel(const float* __restrict__ Sg, const __nv_bfloat16* __restrict__ Vg, const float* __restrict__ st_in,
            float* __restrict__ st_out, __nv_bfloat16* __restrict__ out, uint32_t* __restrict__ chk,
            int* __restrict__ meta, int nt, int reps) {
  constexpr int QG = Cfg<NB>::QG;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* Ss = reinterpret_cast<float*>(smem_raw);
  __nv_bfloat16* Vs = reinterpret_cast<__nv_bfloat16*>(smem_raw + 2 * Cfg<NB>::S_SLOT);
  for (int i = threadIdx.x; i < 2 * QG * 64; i += kThreads) {
    int slot = i / (QG * 64), r = (i >> 6) % QG, c = i & 63;
    Ss[(slot * QG + r) * kSS + c] = Sg[i];
  }
  for (int i = threadIdx.x; i < 2 * 64 * 64; i += kThreads) {
    int slot = i >> 12, r = (i >> 6) & 63, c = i & 63;
    Vs[(slot * 64 + r) * kVS + c] = Vg[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) meta[blockIdx.x] = (NB << 8) | (G << 4) | TAG;

  const int warp = threadIdx.x >> 5;
  Warp<NB> w;
  w.init_consts(Ss, (uint32_t)__cvta_generic_to_shared(Vs), warp);
  const long long tid_g = (long long)blockIdx.x * kThreads + threadIdx.x;
  uint32_t ck = 0;
  for (int rep = 0; rep < reps; ++rep) {
    if (rep == 0 && st_in != nullptr) w.load_state(st_in + tid_g * Cfg<NB>::STW);
    else w.reset();
    int tt = 0;
    for (; tt + 1 < nt; tt += 2) w.template pair_step<G>();
    if (tt < nt) w.tail_step();
    const bool last = (rep == reps - 1);
    __nv_bfloat16* outw = out + ((long long)blockIdx.x * kWarps + warp) * (8 * NB * kD);
    ck += w.finalize(outw, last);
    if (last && st_out != nullptr) w.store_state(st_out + tid_g * Cfg<NB>::STW);
  }
  chk[tid_g] = ck;
}

// ------------------------------------------------------------------------------------------- host side
struct Arm {
  int NB, G, TAG;
  const void* fn;
  int smem;
  int (*launch)(const void*, int, int, const float*, const __nv_bfloat16*, const float*, float*, __nv_bfloat16*,
                uint32_t*, int*, int, int, cudaStream_t);
};

template <int NB, int G, int TAG>
int launch_arm(const void* fn, int grid, int smem, const float* Sg, const __nv_bfloat16* Vg, const float* si, float* so,
               __nv_bfloat16* out, uint32_t* chk, int* meta, int nt, int reps, cudaStream_t st) {
  (void)fn;
  pair_kernel<NB, G, TAG><<<grid, kThreads, smem, st>>>(Sg, Vg, si, so, out, chk, meta, nt, reps);
  return (int)cudaGetLastError();
}

template <int NB, int G, int TAG> Arm make_arm() {
  return Arm{NB, G, TAG, reinterpret_cast<const void*>(pair_kernel<NB, G, TAG>), Cfg<NB>::SMEM, &launch_arm<NB, G, TAG>};
}
template <int NB> void add_nb(Arm* a, int& n) {
  a[n++] = make_arm<NB, 1, 0>();
  a[n++] = make_arm<NB, 1, 1>();
  a[n++] = make_arm<NB, 2, 0>();
  a[n++] = make_arm<NB, 2, 1>();
}
static Arm* arms() {
  static Arm a[16];
  static int n = 0;
  if (n == 0) { add_nb<1>(a, n); add_nb<2>(a, n); add_nb<4>(a, n); add_nb<8>(a, n); }
  return a;
}

}  // namespace xp2

extern "C" {
int xp2_num_arms() { return 16; }
int xp2_build_minb() { return XP2_MINB; }
// out[0..9] = NB, G, TAG, regs, occupancy (CTAs/SM at the arm's dynamic smem), smem bytes, local (spill) bytes, static smem, threads, QG
int xp2_arm_info(int i, int* o) {
  if (i < 0 || i >= 16) return 1;
  const xp2::Arm& a = xp2::arms()[i];
  cudaFuncAttributes at;
  if (cudaFuncGetAttributes(&at, a.fn)) return 2;
  if (cudaFuncSetAttribute(a.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, a.smem)) return 3;
  int occ = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, a.fn, xp2::kThreads, a.smem)) return 4;
  o[0] = a.NB; o[1] = a.G; o[2] = a.TAG; o[3] = at.numRegs; o[4] = occ; o[5] = a.smem; o[6] = (int)at.localSizeBytes;
  o[7] = (int)at.sharedSizeBytes; o[8] = xp2::kThreads;
  o[9] = (a.NB == 1) ? 8 : 64;
  return 0;
}
int xp2_launch(int i, const void* Sg, const void* Vg, const void* st_in, void* st_out, void* out, void* chk, void* meta,
               int nt, int reps, int grid, void* stream) {
  if (i < 0 || i >= 16 || nt < 1 || reps < 1) return 1;
  const xp2::Arm& a = xp2::arms()[i];
  return a.launch(a.fn, grid, a.smem, (const float*)Sg, (const __nv_bfloat16*)Vg, (const float*)st_in, (float*)st_out,
                  (__nv_bfloat16*)out, (uint32_t*)chk, (int*)meta, nt, reps, (cudaStream_t)stream);
}
}
