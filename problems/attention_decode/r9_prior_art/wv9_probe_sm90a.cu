// WV9 SASS/register probe (r9 prior-art design, 2026-10-24 UTC). NOT a functional kernel: smem layouts, the
// transposer mapping and the loader addressing are approximate; it exists to count sm_90a SASS per 128-key tile
// and to check register feasibility of the FA3-style structure planned in ../DESIGN_r9_prior-art.md:
//   WG0 = producer (setmaxnreg 40): warp 0 loader (page-table ring -> LDS broadcast -> cp.async 16 B, 4 rows per
//         LDGSTS, cp.async.mbarrier.arrive.noinc), warp 1 V transposer (LDSM.T x4 + byte_perm 0x6420/0x7531 + STSM)
//   WG1/WG2 = consumers, one per KV head (setmaxnreg 232): S = QGMMA 64x128x32 SS x2, PV = QGMMA 64x64x32 RS x4,
//         FA3 IntraWGOverlap order (QK(k), PV(k-1), wait<1>, softmax(k), wait<0>, P -> e4m3 with FA3's C-register
//         permutation, rescale O); first QK peeled (otherwise ptxas C7514 "wgmma serialized").
// Build (CPU only): OKC_NOLOCK=1 dev/gpurun /usr/local/cuda-13.4/bin/nvcc -arch=sm_90a -O3 -cubin -Xptxas -v \
//   -o /tmp/wv9_probe.cubin problems/attention_decode/r9_prior_art/wv9_probe_sm90a.cu
// Result (nvcc 13.4): 0 spills, no C7514; consumer region max R139 (140 regs), producer max R37 (<= 40);
// consumer loop = 417 SASS / warp / 128-key tile: FMNMX 68, FADD 68, FFMA 66, MUFU 66, FMUL 34, F2FP 32, QGMMA 6,
// LOP3 17, R2UR 16, rest 34  ->  26 warp-instr per key per SM (WV8 /d: ~60). Loader ~155 / 8 rows-iterations
// (address math dominated, not optimized), transposer ~130 per 4 KB block group (address math dominated).
// WV9 consumer/producer skeleton for sm_90a SASS accounting (not a functional kernel: layouts approximate).
#include <cuda_runtime.h>
#include <stdint.h>
#define D __device__ __forceinline__
struct P { const uint8_t* kc; const uint8_t* vc; const int* pt; float* out; int ntile; float sc; };
D uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
D void mb_wait(uint32_t a, uint32_t ph) {
  asm volatile("{\n .reg .pred q;\n W: mbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n @!q bra W;\n}\n" :: "r"(a), "r"(ph) : "memory");
}
D void mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
D void cp_arrive_noinc(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
D void cp16(uint32_t d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(s)); }
D void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
D uint32_t swz(int r, int c) { return (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)); }
D uint64_t desc(uint32_t s) { return (uint64_t)((s & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }
D void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
D void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> D void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
#define R8(d,o) "+f"(d[o]),"+f"(d[o+1]),"+f"(d[o+2]),"+f"(d[o+3]),"+f"(d[o+4]),"+f"(d[o+5]),"+f"(d[o+6]),"+f"(d[o+7])
// S[64x128] (+)= Q[64x32] K[128x32]^T, e4m3, SS
D void qk128(float (&d)[64], uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {"
    "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
    " %64, %65, p, 1, 1;\n}\n"
    : R8(d,0),R8(d,8),R8(d,16),R8(d,24),R8(d,32),R8(d,40),R8(d,48),R8(d,56) : "l"(da), "l"(db), "r"(acc));
}
// O[64x64] += P[64x32 e4m3, regs] Vt[64x32]^T, RS
D void pv(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {"
    "%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " {%32,%33,%34,%35}, %36, 1, 1, 1;\n"
    : R8(d,0),R8(d,8),R8(d,16),R8(d,24) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
}
template <int K> D void fr(float (&d)[K]) {
#pragma unroll
  for (int i = 0; i < K; i++) asm volatile("" : "+f"(d[i])::"memory");
}
D float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
D uint32_t e4m3x2(float a, float b) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(a), "f"(b)); return r;
}
constexpr int ST = 4, NT = 128, KB = NT * 128, STAGE = 3 * KB;  // K, Vraw, Vt per stage

__global__ void __launch_bounds__(384, 1) wv9(const P p) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const uint32_t sb = su(sm);
  const uint32_t qb = sb + ST * STAGE;            // Q 8 KB
  const uint32_t bar = qb + 8192;                 // landed[ST], full[ST], empty[ST]
  const int tid = threadIdx.x, wg = tid >> 7, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    for (int s = 0; s < ST; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar + 8 * s), "r"(32));        // landed: 32 noinc arrivals
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar + 8 * (ST + s)), "r"(32));   // full: transposer warp
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar + 8 * (2 * ST + s)), "r"(256)); // empty: consumers
    }
  }
  __syncthreads();
  const int n = p.ntile;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == 0) {  // loader: PT tile k+2 via LDG.128 per lane -> registers -> STS -> per-row LDS broadcast
      int* pts = reinterpret_cast<int*>(sm + (bar - sb) + 256);   // 2 x 128 ints
      int4 pa = __ldg(reinterpret_cast<const int4*>(p.pt) + lane), pb = __ldg(reinterpret_cast<const int4*>(p.pt) + 32 + lane);
#pragma unroll 1
      for (int k = 0; k < n; k++) {
        const int s = k % ST;
        if (k >= ST) mb_wait(bar + 8 * (2 * ST + s), ((k / ST) - 1) & 1);
        int* pk = pts + 128 * (k & 1);
        reinterpret_cast<int4*>(pk)[lane] = pa;
        __syncwarp();
        const int4 pc = __ldg(reinterpret_cast<const int4*>(p.pt) + 32 * (k + 2) + lane);
        const uint32_t kd = sb + s * STAGE;
        const long long dv = p.vc - p.kc;
#pragma unroll 8
        for (int i = 0; i < 32; i++) {          // rows 4i + (lane >> 3), chunk lane & 7
          const int r = 4 * i + (lane >> 3), c = lane & 7;
          const uint8_t* src = p.kc + (size_t)pk[r] * 128 + 16 * c;
          cp16(kd + swz(r, c), src);
          cp16(kd + KB + swz(r, c), src + dv);
        }
        cp_arrive_noinc(bar + 8 * s);
        pa = pb; pb = pc;
      }
    } else if (warp == 1) {  // transposer: V raw [128 keys][128 B] -> Vt [128 dims][128 keys] via LDSM.T + PRMT + STSM
#pragma unroll 1
      for (int k = 0; k < n; k++) {
        const int s = k % ST;
        mb_wait(bar + 8 * s, (k / ST) & 1);
        const uint32_t vb = sb + s * STAGE + KB, vt = vb + KB;
#pragma unroll 4
        for (int blk = 0; blk < 32; blk++) {    // 32 blocks of 512 B (16 keys x 32 B... approximate FA3 mapping)
          uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
          const int key = 16 * (blk & 7) + (lane & 15), cb = 2 * (blk >> 3) + (lane >> 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(vb + swz(key, cb)));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7) : "r"(vb + swz(key, cb) + 8192));
          const uint32_t o0 = __byte_perm(r0, r4, 0x6420), o1 = __byte_perm(r0, r4, 0x7531);
          const uint32_t o2 = __byte_perm(r1, r5, 0x6420), o3 = __byte_perm(r1, r5, 0x7531);
          const uint32_t o4 = __byte_perm(r2, r6, 0x6420), o5 = __byte_perm(r2, r6, 0x7531);
          const uint32_t o6 = __byte_perm(r3, r7, 0x6420), o7 = __byte_perm(r3, r7, 0x7531);
          const int dr = 8 * (blk & 15) + (lane & 7), dc = (blk >> 4) * 4 + (lane >> 3);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(vt + swz(dr, dc)), "r"(o0), "r"(o2), "r"(o4), "r"(o6));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(vt + swz(dr, dc ^ 1)), "r"(o1), "r"(o3), "r"(o5), "r"(o7));
        }
        fence_async();
        mb_arrive(bar + 8 * (ST + s));
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int kh = wg - 1, t = lane & 3;
  const float sc = p.sc;
  float o[32], s[64];
  uint32_t pa[16];
#pragma unroll
  for (int i = 0; i < 32; i++) o[i] = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) pa[i] = 0u;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  {  // first tile: QK only, synchronous
    mb_wait(bar + 8 * ST, 0);
    fence_async();
    wg_fence();
    qk128(s, desc(qb + 64 * kh), desc(sb + 64 * kh), 0);
    qk128(s, desc(qb + 64 * kh + 32), desc(sb + 64 * kh + 32), 1);
    wg_commit();
    wg_wait<0>();
    fr(s);
#pragma unroll
    for (int i = 0; i < 16; i++) pa[i] = __float_as_uint(s[4 * i]);
  }
#pragma unroll 1
  for (int k = 1; k < n; k++) {
    const int s_ = k % ST, sp = (k + ST - 1) % ST;
    const uint32_t kbase = sb + s_ * STAGE, vtp = sb + sp * STAGE + 2 * KB;
    mb_wait(bar + 8 * (ST + s_), (k / ST) & 1);
    fence_async();
    wg_fence();
    qk128(s, desc(qb + 64 * kh), desc(kbase + 64 * kh), 0);
    qk128(s, desc(qb + 64 * kh + 32), desc(kbase + 64 * kh + 32), 1);
    wg_commit();
    {  // PV of the previous tile with its P (registers)
#pragma unroll
      for (int ks = 0; ks < 4; ks++) pv(o, pa[4 * ks], pa[4 * ks + 1], pa[4 * ks + 2], pa[4 * ks + 3], desc(vtp + 64 * 128 * kh + 32 * ks));
      wg_commit();
    }
    wg_wait<1>();
    fr(s);
    float mx0 = s[0], mx1 = s[2];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) {
      mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    mx0 = fmaxf(m0, mx0 * sc); mx1 = fmaxf(m1, mx1 * sc);
    const float al0 = ex2(m0 - mx0), al1 = ex2(m1 - mx1);
    m0 = mx0; m1 = mx1;
    const float nb0 = 8.f - mx0, nb1 = 8.f - mx1;
    float ps[64];
#pragma unroll
    for (int nt = 0; nt < 16; nt++) {
      ps[4 * nt] = ex2(fmaf(s[4 * nt], sc, nb0)); ps[4 * nt + 1] = ex2(fmaf(s[4 * nt + 1], sc, nb0));
      ps[4 * nt + 2] = ex2(fmaf(s[4 * nt + 2], sc, nb1)); ps[4 * nt + 3] = ex2(fmaf(s[4 * nt + 3], sc, nb1));
    }
    float ls0 = 0.f, ls1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 16; nt++) { ls0 += ps[4 * nt] + ps[4 * nt + 1]; ls1 += ps[4 * nt + 2] + ps[4 * nt + 3]; }
    l0 = l0 * al0 + ls0; l1 = l1 * al1 + ls1;
    wg_wait<0>();
    fr(o);
    mb_arrive(bar + 8 * (2 * ST + sp));
#pragma unroll
    for (int i = 0; i < 16; i++) { o[2 * i] *= (i & 1) ? al1 : al0; o[2 * i + 1] *= (i & 1) ? al1 : al0; }
    // P -> e4m3 A fragments with FA3's C-register permutation (register renaming only)
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {  // h: row g (0) / g+8 (1)
        const int b0 = 16 * ks;      // n-tiles 4ks..4ks+3 -> 16 floats per row-half
        const float* q = ps + b0 + 2 * h;
        const uint32_t lo = e4m3x2(q[0], q[1]) | (e4m3x2(q[4], q[5]) << 16);
        const uint32_t hi = e4m3x2(q[8], q[9]) | (e4m3x2(q[12], q[13]) << 16);
        pa[4 * ks + h] = lo; pa[4 * ks + 2 + h] = hi;
      }
    }
  }
  wg_fence();
#pragma unroll
  for (int ks = 0; ks < 4; ks++) pv(o, pa[4 * ks], pa[4 * ks + 1], pa[4 * ks + 2], pa[4 * ks + 3], desc(sb + 2 * KB + 32 * ks));
  wg_commit();
  wg_wait<0>();
  fr(o);
  const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
  for (int i = 0; i < 32; i++) p.out[(blockIdx.x * 256 + tid - 128) * 32 + i] = o[i] * ((i & 2) ? i1 : i0);
  (void)t;
}
