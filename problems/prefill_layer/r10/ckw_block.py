# ------------------------------------------------------------------ ckw: decode-once NVFP4 expert GEMMs on Hopper RS-wgmma
# Same task structure as ck (plan of active experts by count desc, dynamic task counter, K1 gated + SwiGLU -> inter
# BF16, K2 -> y FP32 with gs2), but the MMA is wgmma.m64nNk16 with A (the decoded weights) from registers and B (the
# expert's tokens) from a 128B-swizzled K-major smem tile, N = 16..256 tokens per instruction. Task = (expert, token
# chunk of <= NTMAX routes, group of NCW x RW x 64 weight rows); chunks of one row group run back to back (L2 reuse).
# Weights: a lossless natural-k fragment repack of the same NVFP4 bytes (_ckw_repack_one): per 16-row block and k64
# step, lane (g, tig) holds one uint4 = 4 k16 slices, each word = 8 E2M1 codes placed for the fx decode bit trick
# (a0 = rows g / k 2tig..+1, a1 = row g+8, a2 = row g / k +8, a3 = row g+8 / k +8: the m16n8k16 / wgmma A fragment);
# scales: 64 B per (16-row block, k64): [g][slice][row g, row g+8] (E4M3 bytes as given).
# Off Hopper (the local sm_120 test GPU) every wgmma runs as mma.sync m16n8k16 over the same smem tile and the same
# accumulator layout, so everything except the wgmma instruction itself is testable locally (bf16 r5 "wg" pattern).
_CKW_CUDA = r"""
namespace ckw {
constexpr int HD = 4096;
constexpr int NK64 = 64;
#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define CKW_HOPPER 1
#else
#define CKW_HOPPER 0
#endif
#define KDEV __device__ __forceinline__

KDEV void cp_async16(uint32_t saddr, const void* g) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(g) : "memory");
}
KDEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
KDEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
KDEV void cp_async16h(uint32_t saddr, const void* g, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(saddr), "l"(g), "l"(pol) : "memory");
}
KDEV uint64_t pol_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
KDEV uint64_t pol_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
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
// fx decode (MoE track layout L11): a0 = q&M, a1 = (q<<3)&M, a2 = mag(q<<6)|sign(q<<1), a3 = mag(q>>3)|sign(q<<2)
KDEV void dequant(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t M = 0x81C081C0u, MM = 0x01C001C0u, MS = 0x80008000u;
  a0 = q & M;
  a1 = (q << 3) & M;
  a2 = ((q << 6) & MM) | ((q << 1) & MS);
  a3 = ((q >> 3) & MM) | ((q << 2) & MS);
}
KDEV uint32_t sel_word(const uint4& v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w)); }
// fast scale path (every scale byte 0 or a positive normal E4M3): bytes {2cp, 2cp+1} -> bf16x2 {S_g}, {S_g8}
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

#if CKW_HOPPER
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
  else if constexpr (N == 128) wgrs_n128(d, a, db);
  else wgrs_n256(d, a, db);
}
#else
KDEV void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

struct Args {
  const int* plan;            // [0] active experts na; [1 + 3j ..]: (expert, count, start) by count desc
  const int* xrow;            // K1: token of each expert-sorted position
  const uint4* wq;            // codes [E][nrb][64][32] uint4
  const uint4* wsf;           // scales [E][nrb][64][4] uint4 (64 B per (row block, k64))
  const float* gsc;           // [E] global scale * 256
  const __nv_bfloat16* x;     // K1: pn [T, HD]; K2: inter [P, HD]
  void* out;                  // K1: inter bf16 [P, HD]; K2: y fp32 [P, HD]
  int* ctr;                   // dynamic task counter (zeroed by ck_setup)
  int nrb;                    // 16-row blocks per expert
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

// one task: RBC row blocks x cn (<= NTC) routes (positions start ..) over the full K, then the epilogue
// HINT bit 0: weight codes / scales with L2 evict_first; bit 1: the token tile with evict_last.
// PR (probes, wrong output): 1 = decode but no MMA, 2 = loads + barriers only.
// KPS k64 steps per stage (one block barrier per stage); a stage = KPS sub-blocks [x tile | codes | scales].
template <int NCW, int RW, int NTC, int NTMAX, int S, bool GATED, int HINT, int PR, int KPS>
KDEV void ckw_pass(const Args& a, uint32_t sbase, int e, int cn, int start, int rbt0, float gs) {
  using C = Cfg<NCW, RW, NTMAX>;
  constexpr int NTH = C::NTH, XB = C::XB, WB = C::WB, SUB = C::STB, STB = KPS * C::STB;
  constexpr int NST = NK64 / KPS;
  constexpr int P = S - 2;  // stages in flight ahead of the one being consumed (slot st-2 is refilled at stage st)
  constexpr int XCH = (NTC * 8 + NTH - 1) / NTH;
  static_assert(S >= 4 && NK64 % 2 == 0, "stages");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cw = warp >> 2, w4 = warp & 3;
  const int g = lane >> 2, tig = lane & 3;
  const __nv_bfloat16* xsrc[XCH];
  uint32_t xdst[XCH];
#pragma unroll
  for (int i = 0; i < XCH; i++) {
    const int ch = tid + i * NTH;
    const int n = ch >> 3, cc = ch & 7;
    xsrc[i] = nullptr;
    xdst[i] = (uint32_t)(n * 128 + ((cc ^ (n & 7)) << 4));
    if (ch < NTC * 8 && n < cn) {
      const int pos = start + n;
      const int row = GATED ? __ldg(a.xrow + pos) : pos;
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
  const uint64_t pw = (HINT & 1) ? pol_first() : 0ull, px = (HINT & 2) ? pol_last() : 0ull;
  auto issue = [&](int stg, int slot) {
#pragma unroll
   for (int kk = 0; kk < KPS; kk++) {
    const int k = stg * KPS + kk;
    const uint32_t st = sbase + (uint32_t)(slot * STB + kk * SUB);
#pragma unroll
    for (int i = 0; i < XCH; i++)
      if (xsrc[i] != nullptr) {
        if (HINT & 2) cp_async16h(st + xdst[i], xsrc[i] + k * 64, px);
        else cp_async16(st + xdst[i], xsrc[i] + k * 64);
      }
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      if (HINT & 1) {
        cp_async16h(st + (uint32_t)(XB + bi * 512 + lane * 16), wq[r] + k * 32, pw);
        if (lane < 4) cp_async16h(st + (uint32_t)(XB + WB + bi * 64 + lane * 16), wsc[r] + k * 4, pw);
      } else {
        cp_async16(st + (uint32_t)(XB + bi * 512 + lane * 16), wq[r] + k * 32);
        if (lane < 4) cp_async16(st + (uint32_t)(XB + WB + bi * 64 + lane * 16), wsc[r] + k * 4);
      }
    }
   }
  };
  float acc[RW][NTC / 2];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int i = 0; i < NTC / 2; i++) acc[r][i] = 0.f;
  uint32_t A0[RW][4][4], A1[RW][4][4];
#pragma unroll
  for (int i = 0; i < P; i++) {
    if (i < NST) issue(i, i);
    cp_commit();
  }
  auto stage_begin = [&](int stg) {
    cp_wait<P - 1>();
    fence_async_smem();  // this thread's cp.async writes of stage stg -> visible to the async proxy (wgmma)
    __syncthreads();     // stage stg complete for every thread; every warpgroup is past stage stg-1's last wait<1>
    if (stg + P < NST) issue(stg + P, (stg + P) % S);
    cp_commit();
  };
  auto step = [&](int k, uint32_t (&A)[RW][4][4], uint32_t (&Ap)[RW][4][4]) {
    if (k % KPS == 0) stage_begin(k / KPS);
    const uint32_t st = sbase + (uint32_t)(((k / KPS) % S) * STB + (k % KPS) * SUB);
    if (PR == 2) {
      (void)Ap;
      return;
    }
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      const uint4 wv = lds128(st + (uint32_t)(XB + bi * 512 + lane * 16));
      const uint2 sv = lds64(st + (uint32_t)(XB + WB + bi * 64 + g * 8));
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t Sg, Sg8, a0, a1, a2, a3;
        scale2x(s < 2 ? sv.x : sv.y, s & 1, Sg, Sg8);
        dequant(sel_word(wv, s), a0, a1, a2, a3);
        A[r][s][0] = hmul2(a0, Sg);
        A[r][s][1] = hmul2(a1, Sg8);
        A[r][s][2] = hmul2(a2, Sg);
        A[r][s][3] = hmul2(a3, Sg8);
      }
    }
    if (PR == 1) {  // probe: consume the decoded fragments without any MMA
#pragma unroll
      for (int r = 0; r < RW; r++)
#pragma unroll
        for (int s = 0; s < 4; s++)
          acc[r][s] += __uint_as_float((A[r][s][0] ^ A[r][s][1] ^ A[r][s][2] ^ A[r][s][3]) & 0x3e7fffffu);
      (void)Ap;
      return;
    }
#if CKW_HOPPER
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
#if CKW_HOPPER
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
          const size_t pos = (size_t)(start + idx);
          if (GATED) {
            const float gt = acc[r][4 * j + h] * gs, up = acc[r][4 * j + 2 + h] * gs;
            const float v = gt / (1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(a.out)[pos * HD + rb * 8 + g] = __float2bfloat16_rn(v);
          } else {
            float* y = reinterpret_cast<float*>(a.out) + pos * HD + rb * 16 + g;
            y[0] = acc[r][4 * j + h] * gs;
            y[8] = acc[r][4 * j + 2 + h] * gs;
          }
        }
      }
    }
  }
}

// task loop: task t -> active expert j (by count desc), then (row group, token chunk) with the chunk fastest, so the
// chunks of one row group (same weights) run back to back
template <int NCW, int RW, int NTMAX, int S, bool GATED, int HINT = 0, int PR = 0, int KPS = 1, int MINB = 1>
__global__ void __launch_bounds__(NCW * 128, MINB) ckw_gemm(Args a) {
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ int s_t[4];
  using C = Cfg<NCW, RW, NTMAX>;
  const int tid = threadIdx.x;
  const uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  const int na = a.plan[0];
  const int tpe = a.nrb / C::RBC;
  while (true) {
    __syncthreads();  // every warp is done with the previous task's stages and s_t
    if (tid == 0) {
      int t = atomicAdd(a.ctr, 1);
      int j = 0, nch = 0;
      for (; j < na; j++) {
        nch = (a.plan[2 + 3 * j] + NTMAX - 1) / NTMAX;
        if (t < nch * tpe) break;
        t -= nch * tpe;
      }
      s_t[0] = j;
      s_t[1] = j < na ? t / nch : 0;
      s_t[2] = j < na ? t - (t / nch) * nch : 0;
    }
    __syncthreads();
    const int j = s_t[0];
    if (j >= na) break;
    const int rbg = s_t[1], ci = s_t[2];
    const int e = a.plan[1 + 3 * j], cnt = a.plan[2 + 3 * j], start = a.plan[3 + 3 * j];
    const float gs = a.gsc[e];
    const int c0 = ci * NTMAX;
    const int cn = min(cnt - c0, NTMAX);
    const int rbt0 = rbg * C::RBC;
    if constexpr (NTMAX >= 256) {
      if (cn > 128) { ckw_pass<NCW, RW, 256, NTMAX, S, GATED, HINT, PR, KPS>(a, sbase, e, cn, start + c0, rbt0, gs); continue; }
    }
    if constexpr (NTMAX >= 128) {
      if (cn > 64) { ckw_pass<NCW, RW, 128, NTMAX, S, GATED, HINT, PR, KPS>(a, sbase, e, cn, start + c0, rbt0, gs); continue; }
    }
    if constexpr (NTMAX >= 64) {
      if (cn > 32) { ckw_pass<NCW, RW, 64, NTMAX, S, GATED, HINT, PR, KPS>(a, sbase, e, cn, start + c0, rbt0, gs); continue; }
    }
    if (cn > 16) ckw_pass<NCW, RW, 32, NTMAX, S, GATED, HINT, PR, KPS>(a, sbase, e, cn, start + c0, rbt0, gs);
    else ckw_pass<NCW, RW, 16, NTMAX, S, GATED, HINT, PR, KPS>(a, sbase, e, cn, start + c0, rbt0, gs);
  }
}
}  // namespace ckw

typedef void (*CkwFn)(ckw::Args);
struct CkwVariant { CkwFn fn; int ncw, rw, nt, s, gated, kps; };
static const CkwVariant CKW_VARIANTS[] = {
@@CKW_VARIANTS@@
};
static const int CKW_NVAR = sizeof(CKW_VARIANTS) / sizeof(CKW_VARIANTS[0]);

static int ckw_smem(int vi) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  const int rbc = v.ncw * v.rw * 4;
  const int stb = ((v.nt * 128 + rbc * 576 + 1023) / 1024) * 1024;
  return v.s * v.kps * stb + 1024;
}
int ckw_num_variants() { return CKW_NVAR; }
std::vector<int64_t> ckw_variant_info(int64_t vi) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  cudaFuncAttributes at;
  cudaFuncGetAttributes(&at, (const void*)v.fn);
  return {(int64_t)v.ncw, (int64_t)v.rw, (int64_t)v.nt, (int64_t)v.s, (int64_t)v.gated, (int64_t)ckw_smem((int)vi),
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes};
}
int ckw_prepare_variant(int64_t vi) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  const int sm = ckw_smem((int)vi);
  if (cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.ncw * 128, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void ckw_gemm(int64_t vi, int64_t grid, torch::Tensor plan, torch::Tensor xrow, torch::Tensor wq, torch::Tensor wsf,
              torch::Tensor gsc, torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t nrb) {
  const CkwVariant& v = CKW_VARIANTS[vi];
  ckw::Args a;
  a.plan = plan.data_ptr<int>();
  a.xrow = xrow.data_ptr<int>();
  a.wq = reinterpret_cast<const uint4*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint4*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  a.out = out.data_ptr();
  a.ctr = ctr.data_ptr<int>();
  a.nrb = (int)nrb;
  auto st = at::cuda::getCurrentCUDAStream();
  v.fn<<<(int)grid, v.ncw * 128, ckw_smem((int)vi), st>>>(a);
}
"""
_CKW_PYBIND = r"""
m.def("ckw_num_variants", &ckw_num_variants);
m.def("ckw_variant_info", &ckw_variant_info);
m.def("ckw_prepare_variant", &ckw_prepare_variant);
m.def("ckw_gemm", &ckw_gemm);
"""


def _ckw_gen_rs():
    """RS wgmma wrappers: D[64 x N] += A[64 x 16] (bf16, 4 registers per thread) * B[N x 16]^T (K-major smem)."""
    src = []
    for n in (16, 32, 64, 128, 256):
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


# (ncw consumer warpgroups, rw 64-row blocks per warpgroup, ntmax tokens per task, stages, gated)
CKW_VARIANTS = [(2, 2, 128, 6, 1), (2, 2, 128, 6, 0), (2, 1, 128, 8, 1), (2, 1, 128, 8, 0),
                (2, 1, 256, 5, 1), (2, 1, 256, 5, 0)]
CKW_SMEM_LOCAL = None  # set by tests: drop variants above this smem (sm_120: 99 KB)


def _ckw_source():
    lines = []
    for vv in CKW_VARIANTS:
        ncw, rw, nt, s, gated = vv[:5]
        hint = vv[5] if len(vv) > 5 else 0
        pr = vv[6] if len(vv) > 6 else 0
        kps = vv[7] if len(vv) > 7 else 1
        minb = vv[8] if len(vv) > 8 else 1
        lines.append(f"  {{(CkwFn)ckw::ckw_gemm<{ncw},{rw},{nt},{s},{'true' if gated else 'false'},{hint},{pr},{kps},"
                     f"{minb}>, {ncw}, {rw}, {nt}, {s}, {gated}, {kps}}},")
    return _CKW_CUDA.replace("@@WGRS@@", _ckw_gen_rs()).replace("@@CKW_VARIANTS@@", "\n".join(lines))


def _ckw_repack_one(w, sf, gated):
    """w uint8 [R, K/2] (two E2M1 per byte, low nibble first), sf e4m3 [R, K/16] -> (codes int32 [nrb, 64, 32, 4],
    scales uint8 [nrb, 64, 64]). Lossless permutation of the NVFP4 bytes (rows in fx order: gated blocks = 8 gate +
    8 up rows); codes of groups whose scale is 0 are zeroed (their values are 0)."""
    R, K2 = w.shape
    K = K2 * 2
    assert K == 4096
    dev = w.device
    order = _fx_row_order(R, gated, dev)
    w = w[order]
    sfb = sf.view(torch.uint8)[order]
    codes = torch.stack((w & 0xF, w >> 4), dim=-1).reshape(R, K)
    codes = codes * (sfb != 0).repeat_interleave(16, dim=1).to(torch.uint8)
    nrb = R // 16
    # k = 64 q + 16 s + 8 hk + 2 tig + e ; row m = 8 mh + g
    c = codes.view(nrb, 2, 8, 64, 4, 2, 4, 2)                 # rb, mh, g, q, s, hk, tig, e
    c = c.permute(0, 3, 2, 6, 4, 1, 5, 7).reshape(nrb, 64, 32, 4, 8).to(torch.int64)  # rb, q, lane, s, (mh, hk, e)
    word = torch.zeros((nrb, 64, 32, 4), dtype=torch.int64, device=dev)
    for mh in range(2):
        for hk in range(2):
            for e in range(2):
                o = 2 * hk + mh  # a0 (g, k), a1 (g+8, k), a2 (g, k+8), a3 (g+8, k+8)
                code = c[..., mh * 4 + hk * 2 + e]
                for b in range(4):
                    word |= ((code >> b) & 1) << _FX_POS[o][e][b]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    s = sfb.view(nrb, 2, 8, 64, 4).permute(0, 3, 2, 4, 1).reshape(nrb, 64, 64).contiguous()  # rb, q, (g, s, mh)
    return word, s


def _ckw_repack(weights, start, count):
    out = {}
    for name, gated in (("w13", True), ("w2", False)):
        q_l, s_l = [], []
        for e in range(start, start + count):
            q, s = _ckw_repack_one(weights[name][e], weights[name + "_sf"][e], gated)
            q_l.append(q)
            s_l.append(s)
        out[name + "_q"] = torch.stack(q_l).contiguous()
        out[name + "_s"] = torch.stack(s_l).contiguous()
        out[name + "_nrb"] = q_l[0].shape[0]
        del q_l, s_l
    return out


_CKW = {}


def _ckw_y(x, lidc, state, thr, v1, v2, nsm=0):
    """Experts with 0 < cnt <= thr through the ckw pair -> (y_c FP32 [P, H] by position, gs2 applied; posc [T * TOPK]
    route -> position or -1). x = pn [T, H] BF16. Setup / scatter: the ck module's kernels (same plan format)."""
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
    occ = _CKW["occ"]
    ext.ckw_gemm(v1, nsm * max(1, occ[v1]), plan, xrow, state["kw_w13_q"], state["kw_w13_s"], state["fx_w13_gs"],
                 x, inter, ctr[0:1], state["kw_w13_nrb"])
    ext.ckw_gemm(v2, nsm * max(1, occ[v2]), plan, xrow, state["kw_w2_q"], state["kw_w2_s"], state["fx_w2_gs"],
                 inter, y, ctr[1:2], state["kw_w2_nrb"])
    return y, posc


# ------------------------------------------------------------------ ckw2: warp-specialized ckw (lab4 PR1: the ck-style
# cp.async ring with one block barrier per k64 step streams only ~1.7 TB/s even without any MMA). One producer warp
# (lane 0) feeds an S-stage mbarrier ring: x tile = one TMA 2-D box (64 k x NTC rows, 128B swizzle) of the
# position-ordered activations (K1: a gather of pn by xrow; K2: inter), weights = 1-D bulk copies of contiguous
# (8 row blocks x k64) code / scale chunks. NCW consumer warpgroups: decode + RS-wgmma, release a stage once the
# wgmma that read it completed. Task meta travels with the stage (an end marker stops the consumers).
_CKW2_CUDA = r"""
#include <cuda.h>
namespace ckw2 {
using namespace ckw;
constexpr int GR = 8;  // 16-row blocks per bulk group (contiguous 4 KB codes + 512 B scales per k64)
constexpr long long TIMEOUT = 1ll << 31;

KDEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
KDEV void mb_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
KDEV void mb_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
KDEV void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
KDEV uint32_t mb_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
// bounded wait: a broken pipeline sets the error flag and the kernel finishes (garbage, rejected by the self-test)
KDEV void mb_wait(uint32_t bar, uint32_t ph, int* err, bool& dead) {
  if (dead || mb_try(bar, ph)) return;
  const long long t0 = clock64();
  while (!mb_try(bar, ph)) {
    if (clock64() - t0 > TIMEOUT) { dead = true; atomicOr(err, 1); return; }
  }
}
KDEV void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               :: "r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
KDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
KDEV int ntc_class(int cn, int ntmax) {
  return (cn > 128 && ntmax >= 256) ? 256 : (cn > 64 && ntmax >= 128) ? 128 : (cn > 32 && ntmax >= 64) ? 64 : (cn > 16) ? 32 : 16;
}

struct Args2 {
  const int* plan;     // [0] active experts na; [1 + 3j ..]: (expert, count, start) by count desc
  const uint8_t* wq;   // codes [E][ngr][64][GR * 512]
  const uint8_t* wsf;  // scales [E][ngr][64][GR * 64]
  const float* gsc;    // [E] global scale * 256
  void* out;           // K1: inter bf16 [P, HD]; K2: y fp32 [P, HD]
  int* ctr;            // dynamic task counter (zeroed by ck_setup)
  int* err;            // pipeline timeout flag
  int nrb;             // 16-row blocks per expert
};

template <int NCW, int RW, int NTC, int NTMAX, int S, bool GATED>
KDEV void consume(const Args2& a, uint32_t sbase, uint32_t full0, uint32_t empty0, int& s, uint32_t& ph, bool& dead,
                  int e, int cn, int start, int rbt0) {
  using C = Cfg<NCW, RW, NTMAX>;
  constexpr int XB = C::XB, WB = C::WB, STB = C::STB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cw = warp >> 2, w4 = warp & 3;
  const int g = lane >> 2, tig = lane & 3;
  const float gs = a.gsc[e];
  float acc[RW][NTC / 2];
#pragma unroll
  for (int r = 0; r < RW; r++)
#pragma unroll
    for (int i = 0; i < NTC / 2; i++) acc[r][i] = 0.f;
  uint32_t A0[RW][4][4], A1[RW][4][4];
  int prev = -1;
  auto step = [&](int k, uint32_t (&A)[RW][4][4], uint32_t (&Ap)[RW][4][4]) {
    if (k > 0) mb_wait(full0 + 8 * s, ph, a.err, dead);  // (step 0: waited by the task loop)
    const uint32_t st = sbase + (uint32_t)(s * STB);
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int bi = (cw * RW + r) * 4 + w4;
      const uint4 wv = lds128(st + (uint32_t)(XB + bi * 512 + lane * 16));
      const uint2 sv = lds64(st + (uint32_t)(XB + WB + bi * 64 + g * 8));
#pragma unroll
      for (int q = 0; q < 4; q++) {
        uint32_t Sg, Sg8, a0, a1, a2, a3;
        scale2x(q < 2 ? sv.x : sv.y, q & 1, Sg, Sg8);
        dequant(sel_word(wv, q), a0, a1, a2, a3);
        A[r][q][0] = hmul2(a0, Sg);
        A[r][q][1] = hmul2(a1, Sg8);
        A[r][q][2] = hmul2(a2, Sg);
        A[r][q][3] = hmul2(a3, Sg8);
      }
    }
#if CKW_HOPPER
    wg_fence();
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint64_t db = wg_desc(st + (uint32_t)(q * 32));
#pragma unroll
      for (int r = 0; r < RW; r++) wgrs<NTC>(acc[r], A[r][q], db);
    }
    wg_commit();
    wg_wait<1>();
    fence_a<RW>(Ap);
#else
#pragma unroll
    for (int q = 0; q < 4; q++) {
#pragma unroll
      for (int j = 0; j < NTC / 8; j++) {
        if (j * 8 < cn) {
          const int n = j * 8 + g;
          const uint32_t rowb = st + (uint32_t)(n * 128 + tig * 4);
          const uint32_t b0 = lds32(rowb + (uint32_t)(((2 * q) ^ (n & 7)) << 4));
          const uint32_t b1 = lds32(rowb + (uint32_t)(((2 * q + 1) ^ (n & 7)) << 4));
#pragma unroll
          for (int r = 0; r < RW; r++) mma16816(&acc[r][4 * j], A[r][q][0], A[r][q][1], A[r][q][2], A[r][q][3], b0, b1);
        }
      }
    }
    (void)Ap;
#endif
    if (prev >= 0) mb_arrive(empty0 + 8 * prev);  // the previous stage's wgmma group has completed
    prev = s;
    if (++s == S) { s = 0; ph ^= 1u; }
  };
#pragma unroll 1
  for (int k = 0; k < NK64; k += 2) {
    step(k, A0, A1);
    step(k + 1, A1, A0);
  }
#if CKW_HOPPER
  wg_wait<0>();
#pragma unroll
  for (int r = 0; r < RW; r++) fence_f<NTC / 2>(acc[r]);
  fence_a<RW>(A0);
  fence_a<RW>(A1);
#endif
  mb_arrive(empty0 + 8 * prev);
#pragma unroll
  for (int r = 0; r < RW; r++) {
    const int rb = rbt0 + (cw * RW + r) * 4 + w4;
#pragma unroll
    for (int j = 0; j < NTC / 8; j++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int idx = j * 8 + 2 * tig + h;
        if (idx < cn) {
          const size_t pos = (size_t)(start + idx);
          if (GATED) {
            const float gt = acc[r][4 * j + h] * gs, up = acc[r][4 * j + 2 + h] * gs;
            const float v = gt / (1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(a.out)[pos * HD + rb * 8 + g] = __float2bfloat16_rn(v);
          } else {
            float* y = reinterpret_cast<float*>(a.out) + pos * HD + rb * 16 + g;
            y[0] = acc[r][4 * j + h] * gs;
            y[8] = acc[r][4 * j + 2 + h] * gs;
          }
        }
      }
    }
  }
}

template <int NCW, int RW, int NTMAX, int S, bool GATED>
__global__ void __launch_bounds__(NCW * 128 + 32, 1)
ckw2_gemm(const __grid_constant__ CUtensorMap m16, const __grid_constant__ CUtensorMap m32,
          const __grid_constant__ CUtensorMap m64, const __grid_constant__ CUtensorMap m128,
          const __grid_constant__ CUtensorMap m256, Args2 a) {
  using C = Cfg<NCW, RW, NTMAX>;
  constexpr int RBC = C::RBC, XB = C::XB, WB = C::WB, STB = C::STB;
  static_assert(RBC % GR == 0, "task rows must be whole bulk groups");
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * S];
  __shared__ int4 meta[S];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t sbase = (su32(smem) + 1023u) & ~1023u;
  const uint32_t full0 = su32(&bars[0]), empty0 = su32(&bars[S]);
  if (tid == 0) {
    for (int i = 0; i < S; i++) {
      mb_init(full0 + 8 * i, 1);
      mb_init(empty0 + 8 * i, NCW * 128);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  const int na = a.plan[0];
  const int tpe = a.nrb / RBC;
  const int ngr = a.nrb / GR;
  bool dead = false;
  if (warp == NCW * 4) {  // producer warp: lane 0 drives the ring
    if (lane == 0) {
      int s = 0;
      uint32_t ph = 0;
      while (true) {
        int t = atomicAdd(a.ctr, 1);
        int j = 0, nch = 1;
        for (; j < na; j++) {
          nch = (a.plan[2 + 3 * j] + NTMAX - 1) / NTMAX;
          if (t < nch * tpe) break;
          t -= nch * tpe;
        }
        const bool end = j >= na;
        int e = 0, cn = 0, start = 0, rbg = 0, ntc = 16;
        if (!end) {
          rbg = t / nch;
          const int ci = t - rbg * nch;
          e = a.plan[1 + 3 * j];
          const int cnt = a.plan[2 + 3 * j];
          cn = min(cnt - ci * NTMAX, NTMAX);
          start = a.plan[3 + 3 * j] + ci * NTMAX;
          ntc = ntc_class(cn, NTMAX);
        }
        const CUtensorMap* m = ntc == 16 ? &m16 : ntc == 32 ? &m32 : ntc == 64 ? &m64 : ntc == 128 ? &m128 : &m256;
        const uint8_t* wq = a.wq + ((size_t)e * ngr + (size_t)rbg * (RBC / GR)) * (NK64 * GR * 512);
        const uint8_t* ws = a.wsf + ((size_t)e * ngr + (size_t)rbg * (RBC / GR)) * (NK64 * GR * 64);
        for (int k = 0; k < (end ? 1 : NK64); k++) {
          mb_wait(empty0 + 8 * s, ph ^ 1u, a.err, dead);
          meta[s] = end ? make_int4(-1, 0, 0, 0) : make_int4(e, cn, start, rbg * RBC);
          const uint32_t fb = full0 + 8 * s, dst = sbase + (uint32_t)(s * STB);
          if (end) {
            mb_arrive(fb);
          } else {
            mb_expect(fb, (uint32_t)(ntc * 128 + RBC * 576));
            tma2d(dst, m, fb, k * 64, start);
#pragma unroll
            for (int gq = 0; gq < RBC / GR; gq++) {
              bulk_g2s(dst + (uint32_t)(XB + gq * GR * 512), wq + ((size_t)gq * NK64 + k) * (GR * 512), GR * 512, fb);
              bulk_g2s(dst + (uint32_t)(XB + WB + gq * GR * 64), ws + ((size_t)gq * NK64 + k) * (GR * 64), GR * 64, fb);
            }
          }
          if (++s == S) { s = 0; ph ^= 1u; }
        }
        if (end) break;
      }
    }
    return;
  }
  int s = 0;
  uint32_t ph = 0;
  while (true) {
    mb_wait(full0 + 8 * s, ph, a.err, dead);
    const int4 mt = meta[s];
    if (mt.x < 0 || dead) break;
    const int e = mt.x, cn = mt.y, start = mt.z, rbt0 = mt.w;
    const int ntc = ntc_class(cn, NTMAX);
    if constexpr (NTMAX >= 256) {
      if (ntc == 256) { consume<NCW, RW, 256, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0); continue; }
    }
    if constexpr (NTMAX >= 128) {
      if (ntc == 128) { consume<NCW, RW, 128, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0); continue; }
    }
    if constexpr (NTMAX >= 64) {
      if (ntc == 64) { consume<NCW, RW, 64, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0); continue; }
    }
    if (ntc == 32) consume<NCW, RW, 32, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0);
    else consume<NCW, RW, 16, NTMAX, S, GATED>(a, sbase, full0, empty0, s, ph, dead, e, cn, start, rbt0);
  }
}

// K1 activations in position order: xg[pos] = x[xrow[pos]] for pos < total (= start + count of local expert 31)
__global__ void ckw2_gather(const int* __restrict__ xrow, const int* __restrict__ pe, const uint4* __restrict__ x,
                            uint4* __restrict__ xg, int P) {
  const int pos = blockIdx.x;
  const int total = pe[31] + pe[63];
  if (pos >= total || pos >= P) return;
  const uint4* src = x + (size_t)xrow[pos] * (HD / 8);
  uint4* dst = xg + (size_t)pos * (HD / 8);
  for (int i = threadIdx.x; i < HD / 8; i += blockDim.x) dst[i] = src[i];
}
}  // namespace ckw2

typedef void (*Ckw2Fn)(const CUtensorMap, const CUtensorMap, const CUtensorMap, const CUtensorMap, const CUtensorMap,
                       ckw2::Args2);
struct Ckw2Variant { Ckw2Fn fn; int ncw, rw, nt, s, gated; };
static const Ckw2Variant CKW2_VARIANTS[] = {
@@CKW2_VARIANTS@@
};
static const int CKW2_NVAR = sizeof(CKW2_VARIANTS) / sizeof(CKW2_VARIANTS[0]);

typedef CUresult (*Ckw2EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static Ckw2EncodeFn ckw2_encode_fn() {
  static Ckw2EncodeFn fn = nullptr;
  if (!fn) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess &&
        q == cudaDriverEntryPointSuccess)
      fn = (Ckw2EncodeFn)p;
    else
      cudaGetLastError();
  }
  return fn;
}
// bf16 [rows, 4096] row-major, box {64, box_rows}, 128B swizzle, rows past the end read as 0
static int ckw2_map(CUtensorMap* m, const void* ptr, uint64_t rows, uint32_t box_rows) {
  Ckw2EncodeFn enc = ckw2_encode_fn();
  if (!enc) return -1;
  cuuint64_t dims[2] = {(cuuint64_t)4096, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)(4096 * 2)};
  cuuint32_t box[2] = {(cuuint32_t)64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {(cuuint32_t)1, (cuuint32_t)1};
  return (int)enc(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int ckw2_smem(int vi) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  const int rbc = v.ncw * v.rw * 4;
  const int stb = ((v.nt * 128 + rbc * 576 + 1023) / 1024) * 1024;
  return v.s * stb + 1024;
}
int ckw2_num_variants() { return CKW2_NVAR; }
std::vector<int64_t> ckw2_variant_info(int64_t vi) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  cudaFuncAttributes at;
  cudaFuncGetAttributes(&at, (const void*)v.fn);
  return {(int64_t)v.ncw, (int64_t)v.rw, (int64_t)v.nt, (int64_t)v.s, (int64_t)v.gated, (int64_t)ckw2_smem((int)vi),
          (int64_t)at.numRegs, (int64_t)at.localSizeBytes};
}
int ckw2_prepare_variant(int64_t vi) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  const int sm = ckw2_smem((int)vi);
  if (cudaFuncSetAttribute((const void*)v.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)v.fn, v.ncw * 128 + 32, sm) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return nb;
}
void ckw2_gather(torch::Tensor xrow, torch::Tensor pe, torch::Tensor x, torch::Tensor xg) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int P = (int)xg.size(0);
  ckw2::ckw2_gather<<<P, 128, 0, st>>>(xrow.data_ptr<int>(), pe.data_ptr<int>(),
                                       reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint4*>(xg.data_ptr()), P);
}
int64_t ckw2_gemm(int64_t vi, int64_t grid, torch::Tensor plan, torch::Tensor x, torch::Tensor wq, torch::Tensor wsf,
                  torch::Tensor gsc, torch::Tensor out, torch::Tensor ctr, torch::Tensor err, int64_t nrb) {
  const Ckw2Variant& v = CKW2_VARIANTS[vi];
  CUtensorMap mp[5];
  const int boxes[5] = {16, 32, 64, 128, 256};
  for (int i = 0; i < 5; i++) {
    const int r = ckw2_map(&mp[i], x.data_ptr(), (uint64_t)x.size(0), (uint32_t)(boxes[i] <= v.nt ? boxes[i] : 16));
    if (r) return 1000 + r;
  }
  ckw2::Args2 a;
  a.plan = plan.data_ptr<int>();
  a.wq = reinterpret_cast<const uint8_t*>(wq.data_ptr());
  a.wsf = reinterpret_cast<const uint8_t*>(wsf.data_ptr());
  a.gsc = gsc.data_ptr<float>();
  a.out = out.data_ptr();
  a.ctr = ctr.data_ptr<int>();
  a.err = err.data_ptr<int>();
  a.nrb = (int)nrb;
  auto st = at::cuda::getCurrentCUDAStream();
  v.fn<<<(int)grid, v.ncw * 128 + 32, ckw2_smem((int)vi), st>>>(mp[0], mp[1], mp[2], mp[3], mp[4], a);
  return 0;
}
"""
_CKW2_PYBIND = r"""
m.def("ckw2_num_variants", &ckw2_num_variants);
m.def("ckw2_variant_info", &ckw2_variant_info);
m.def("ckw2_prepare_variant", &ckw2_prepare_variant);
m.def("ckw2_gather", &ckw2_gather);
m.def("ckw2_gemm", &ckw2_gemm);
"""
# (ncw consumer warpgroups, rw 64-row blocks per warpgroup, ntmax tokens per task, stages, gated); ncw * rw even
CKW2_VARIANTS = [(2, 1, 128, 8, 1), (2, 1, 128, 8, 0), (2, 2, 128, 6, 1), (2, 2, 128, 6, 0),
                 (2, 1, 256, 5, 1), (2, 1, 256, 5, 0)]


def _ckw2_source():
    lines = []
    for ncw, rw, nt, s, gated in CKW2_VARIANTS:
        lines.append(f"  {{(Ckw2Fn)ckw2::ckw2_gemm<{ncw},{rw},{nt},{s},{'true' if gated else 'false'}>, {ncw}, {rw}, "
                     f"{nt}, {s}, {gated}}},")
    return _CKW2_CUDA.replace("@@CKW2_VARIANTS@@", "\n".join(lines))


def _ckw2_layout(q, s):
    """natural repack (codes int32 [nrb, 64, 32, 4], scales uint8 [nrb, 64, 64]) -> bulk-group layout
    (codes [nrb / 8, 64, 8 * 512 B], scales [nrb / 8, 64, 8 * 64 B]): one contiguous chunk per (8 row blocks, k64)."""
    nrb = q.shape[0]
    qb = q.view(nrb // 8, 8, 64, 32, 4).permute(0, 2, 1, 3, 4).contiguous()
    sb = s.view(nrb // 8, 8, 64, 64).permute(0, 2, 1, 3).contiguous()
    return qb, sb


def _ckw2_y(x, lidc, state, thr, v1, v2, nsm=0):
    """_ckw_y on the warp-specialized pair: K1 reads a position-ordered gather of x (TMA), K2 reads inter (TMA)."""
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
    xg = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, D_EXPERT), dtype=torch.float32, device=dev)
    ext.setup(state["cnt"], thr, plan, pe, cur, ctr)
    ext.scatter(lidc, pe, cur, xrow, posc)
    ext.ckw2_gather(xrow, pe, x, xg)
    nsm = nsm or _num_sms(dev)
    occ = _CKW["occ2"]
    r1 = ext.ckw2_gemm(v1, nsm * max(1, occ[v1]), plan, xg, state["kw2_w13_q"], state["kw2_w13_s"],
                       state["fx_w13_gs"], inter, ctr[0:1], state["kw2_err"], state["kw_w13_nrb"])
    r2 = ext.ckw2_gemm(v2, nsm * max(1, occ[v2]), plan, inter, state["kw2_w2_q"], state["kw2_w2_s"],
                       state["fx_w2_gs"], y, ctr[1:2], state["kw2_err"], state["kw_w2_nrb"])
    if r1 or r2:
        raise RuntimeError(f"ckw2 launch: tensor map error {r1} {r2}")
    return y, posc
