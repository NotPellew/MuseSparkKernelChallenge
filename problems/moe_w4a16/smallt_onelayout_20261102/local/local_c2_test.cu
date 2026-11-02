
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
// harness context for the verbatim cuts (values as in the decode file's WGS build: NW 16, MMAX 384, FT_T 64, SK_T 8)
#define OKC_RLOAD 1
#define OKC_WGS 1
#define OKC_SPLIT 0
constexpr int HD = 4096, NW = 16, NT = NW * 32, MMAX = 384, EMAX = MMAX * 8, SK_T = 8, FT_T = 64;
constexpr int JMAX = 32 + EMAX / FT_T + 8;
#define WARP_IDX(t) ((t) >> 5)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
struct Params { const int* topk_ids; int M, lo, nloc; const __nv_bfloat16* x; __nv_bfloat16* xA; int* xready; };
struct Smem {
  int wc[NW][32]; int cnt[64], off[64];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX]; int njF, njS;
  signed char eid[EMAX]; short ent[EMAX]; short pos[EMAX];
  int wcp[JMAX + 1], wcpB[JMAX + 1], jrow[JMAX + 1]; uint32_t wtot, wtotB; int wgr[4]; int fcnt[32];
};
__device__ void early_issue(const Params&, Smem&) {}  // (the WGS build returns at once)
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem&) { return p.xready; }
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
constexpr int WGS_EI_MAXM = 16;  // shape gate: every touched expert is one job (M <= FT_T); E = 8 M <= 128 (one int4 per lane)
constexpr int WGS_EI_NE = 2;     // stages issued early (wgs_wproducer's M <= 64 pacing issues 2 before its first landing wait)
struct WgsEiPlan { int n, gs0, gs1, ex0, ex1; };
__device__ __forceinline__ void wgs_ei_xtile(const Params& p, const Smem& S, int j, int st, unsigned char* dst) {
  const int lane = threadIdx.x & 31;
  const int cnt = S.jC[j], js = S.jS[j], npad = ((cnt + 7) >> 3) << 3;
  const int wo = 8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + (lane & 1);  // KPERM3 word of k8 group G = lane (wgs_gather)
  uint4* d = reinterpret_cast<uint4*>(dst);
#pragma unroll 1
  for (int r0 = 0; r0 < npad; r0 += 8) {
    uint4 v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int r = r0 + k;
      v[k] = make_uint4(0u, 0u, 0u, 0u);
      if (r < cnt) {
        const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[js + r] >> 3) * HD + st * 256) + wo;
        v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
      }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) d[((r0 >> 3) * 32 + lane) * 8 + k] = v[k];
  }
}
#define OKC_WGSU 160   // cepi: per-unit cost, phase A (zhebrak SK_CEPI)
#define OKC_WGSUB 140  // cepi: per-unit cost, phase B
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? OKC_WGSUB : OKC_WGSU; }
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);  // cepi: the unit cost sits before its stage 0
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  const int nj = S.njF + S.njS;
  // NotPellew: WGS also handles tiny batches with zero local routes.
  // No stage_at search may read jC[0] or divide by a zero job cost.
  if (nj == 0) {
    if (lane < 4) S.wgr[lane] = 0;
    if (lane == 0) { S.wtot = S.wtotB = 0; S.wcp[0] = S.wcpB[0] = 0; }
    __syncwarp();
    return;
  }
  const int G = gridDim.x, c = blockIdx.x;
  uint32_t carryA = 0, carryB = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    uint32_t ia = 0, ib = 0;
    if (j < nj) {
      ia = ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + OKC_WGSU) << 5;
      ib = ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + OKC_WGSUB) << 4;
    }
    uint32_t sa = ia, sb = ib;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);
      if (lane >= d) { sa += va; sb += vb; }
    }
    if (j < nj) { S.wcp[j] = (int)(carryA + sa - ia); S.wcpB[j] = (int)(carryB + sb - ib); }
    carryA += __shfl_sync(0xffffffffu, sa, 31);
    carryB += __shfl_sync(0xffffffffu, sb, 31);
  }
  if (lane == 0) { S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB; }
  __syncwarp();
  const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;
  const uint32_t tot = pbl ? carryB : carryA;
  int res;
  if (kk == 1 && c == G - 1) res = nj << (9 - pbl);
  else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);
  if (lane < 4) S.wgr[lane] = res;
  __syncwarp();
}
__device__ __noinline__ WgsEiPlan wgs_ei_plan(const int* __restrict__ topk_ids, int M, int lo, int nloc, int c, int G, int* fcnt) {
  const int lane = threadIdx.x & 31;
  const int E = M * 8;  // <= 128: one int4 per lane (the launcher checks the 16 B alignment)
  fcnt[lane] = 0;
  __syncwarp();
  const int4 v = 4 * lane < E ? __ldg(reinterpret_cast<const int4*>(topk_ids) + lane) : make_int4(-1, -1, -1, -1);
  const int ev[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int r = 0; r < 4; ++r) {  // per-expert entry counts (route(): local id = id - lo in [0, nloc))
    const int d = ev[r] - lo;
    const int e = (4 * lane + r < E && d >= 0 && d < nloc) ? d : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) fcnt[e] += __popc(peers);
    __syncwarp();
  }
  const int cnt = lane < nloc ? fcnt[lane] : 0;  // lane = local expert
  const bool fat = cnt > SK_T, skinny = cnt > 0 && cnt <= SK_T;
  const unsigned fm = __ballot_sync(0xffffffffu, fat), sm = __ballot_sync(0xffffffffu, skinny), below = (1u << lane) - 1u;
  const int nF = __popc(fm), nj = nF + __popc(sm);
  const int jx = fat ? __popc(fm & below) : skinny ? nF + __popc(sm & below) : -1;  // this expert's job
  WgsEiPlan r{0, 0, 0, 0, 0};
  if (nj == 0) return r;
  const uint32_t ca = jx >= 0 ? ((uint32_t)wgs_cost(0, cnt) * 16u + OKC_WGSU) << 5 : 0u;  // wgs_ranges' phase-A job cost
  uint32_t fa = fat ? ca : 0u, sa = skinny ? ca : 0u;  // inclusive scans over lanes (expert order inside each class)
#pragma unroll
  for (int dd = 1; dd < 32; dd <<= 1) {
    const uint32_t a = __shfl_up_sync(0xffffffffu, fa, dd), b = __shfl_up_sync(0xffffffffu, sa, dd);
    if (lane >= dd) { fa += a; sa += b; }
  }
  const uint32_t fatTot = __shfl_sync(0xffffffffu, fa, 31), tot = fatTot + __shfl_sync(0xffffffffu, sa, 31);
  const uint32_t pre = fat ? fa - ca : fatTot + sa - ca;  // job prefix (wgs_ranges' S.wcp[jx])
  const auto stage_at = [&](uint32_t x) {  // wgs_stage_at: the job whose cost interval holds x, then its unit and stage
    const unsigned own = __ballot_sync(0xffffffffu, jx >= 0 && pre <= x && x - pre < ca);
    if (own == 0u) return nj << 9;  // (x >= tot: never for x = tot * c / G with c < G)
    const int ol = __ffs(own) - 1;
    int s = 0;
    if (lane == ol) {
      const uint32_t cs = (uint32_t)wgs_cost(0, cnt), U = (uint32_t)OKC_WGSU, cu = 16u * cs + U;
      const uint32_t rr = x - pre, un = rr / cu, rem = rr - un * cu;
      const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
      s = (jx << 9) + (int)(un * 16u + st);
    }
    return __shfl_sync(0xffffffffu, s, ol);
  };
  const int g0 = stage_at(tot * (uint32_t)c / (uint32_t)G);
  const int g1 = c == G - 1 ? (nj << 9) : stage_at(tot * (uint32_t)(c + 1) / (uint32_t)G);
  if (g1 <= g0) return r;
  const int sp = wgs_split(0, g0, g1);
  r.n = min(WGS_EI_NE, g1 - g0);
  r.gs0 = sp;
  r.gs1 = sp + 1 < g1 ? sp + 1 : g0;  // [sp, g1) then [g0, sp)
  r.ex0 = __ffs(__ballot_sync(0xffffffffu, jx == (r.gs0 >> 9))) - 1;
  r.ex1 = __ffs(__ballot_sync(0xffffffffu, jx == (r.gs1 >> 9))) - 1;
  return r;
}
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  asm volatile("fence.proxy.async.global;\n" ::: "memory");  // every xA writer, before CTA publication
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}

// P1: route() + wgs_ranges (verbatim, as the consumers / x producer run them) vs wgs_ei_plan (verbatim)
__global__ void __launch_bounds__(NT + 32, 1) kplan(Params p, int* out) {
  __shared__ Smem S;
  const int tid = threadIdx.x;
  if (tid < NT) {
    route(p, S);
    if (tid < 32) wgs_ranges(p, S);
  } else {
    const WgsEiPlan e = wgs_ei_plan(p.topk_ids, p.M, p.lo, p.nloc, blockIdx.x, gridDim.x, S.fcnt);
    if (tid == NT) { int* o = out + blockIdx.x * 16; o[0] = e.n; o[1] = e.gs0; o[2] = e.gs1; o[3] = e.ex0; o[4] = e.ex1; }
  }
  __syncthreads();
  if (tid == 0) {  // wgs_wproducer's loop, phase A: its first WGS_EI_NE stages and their experts
    const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
    int n = 0, gsv[2] = {0, 0}, exv[2] = {0, 0};
    for (int i = 0, gs = sp; i < g1 - g0 && n < WGS_EI_NE; ++i, ++gs) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, j = u >> 5;
      gsv[n] = gs; exv[n] = S.jE[j]; ++n;
    }
    int* o = out + blockIdx.x * 16;
    o[5] = n; o[6] = gsv[0]; o[7] = gsv[1]; o[8] = exv[0]; o[9] = exv[1];
    o[10] = g0; o[11] = g1; o[12] = S.njF; o[13] = S.njS;
  }
}
// P2: route() + jrow scan + wgs_gather (verbatim; one CTA gathers every row) vs wgs_ei_xtile (verbatim)
__global__ void __launch_bounds__(NT + 32, 1) kx(Params p, int* meta, uint4* tiles) {
  __shared__ Smem S;
  __shared__ __align__(128) uint4 tile[2 * 32 * 8];  // npad <= 16 at M <= 16
  const int tid = threadIdx.x;
  if (tid < NT) {
    route(p, S);
      if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
        const int nj = S.njF + S.njS;
        int carry = 0;
        for (int j0 = 0; j0 < nj; j0 += 32) {
          const int j = j0 + tid;
          const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
          int incl = v;
    #pragma unroll
          for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
          if (j < nj) S.jrow[j] = carry + incl - v;
          carry += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (tid == 0) S.jrow[nj] = carry;
      }
    
    CTA_SYNC();
    wgs_gather(p, S);
  }
  __syncthreads();
  const int nj = S.njF + S.njS;
  if (tid == 0) {
    meta[0] = nj;
    for (int j = 0; j < nj; ++j) { meta[1 + 4 * j] = S.jrow[j]; meta[2 + 4 * j] = S.jC[j]; meta[3 + 4 * j] = S.jS[j]; meta[4 + 4 * j] = S.jE[j]; }
  }
  if (tid >= NT) {
    for (int j = 0; j < nj; ++j)
      for (int st = 0; st < 16; ++st) {
        for (int q = tid - NT; q < 2 * 32 * 8; q += 32) tile[q] = make_uint4(0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu);
        __syncwarp();
        wgs_ei_xtile(p, S, j, st, reinterpret_cast<unsigned char*>(tile));
        __syncwarp();
        for (int q = tid - NT; q < 2 * 32 * 8; q += 32) tiles[((size_t)j * 16 + st) * 512 + q] = tile[q];
        __syncwarp();
      }
  }
}
void run_plan(torch::Tensor ids, int64_t M, int64_t lo, int64_t nloc, int64_t G, torch::Tensor out) {
  Params p{(const int*)ids.data_ptr(), (int)M, (int)lo, (int)nloc, nullptr, nullptr, nullptr};
  kplan<<<(unsigned)G, NT + 32, 0, at::cuda::getCurrentCUDAStream()>>>(p, (int*)out.data_ptr());
}
void run_x(torch::Tensor ids, int64_t M, int64_t lo, int64_t nloc, torch::Tensor x, torch::Tensor xA, torch::Tensor xready,
           torch::Tensor meta, torch::Tensor tiles) {
  Params p{(const int*)ids.data_ptr(), (int)M, (int)lo, (int)nloc, (const __nv_bfloat16*)x.data_ptr(),
           (__nv_bfloat16*)xA.data_ptr(), (int*)xready.data_ptr()};
  kx<<<1, NT + 32, 0, at::cuda::getCurrentCUDAStream()>>>(p, (int*)meta.data_ptr(), (uint4*)tiles.data_ptr());
}
