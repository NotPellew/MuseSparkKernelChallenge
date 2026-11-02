"""keell/cand_keell_p3_sow5.py = keell/cand_keell_p3_sow4b.py (e561aaf4) + one exact-once patch C2. Deterministic.

  C2  (OKC_WGSEI, compiled only into the WGS b4 build, which C1 runs at 4 <= T <= 32; active only at M <= 16, a shape
      gate inside the kernel; T = 17..32 run the unchanged logic of that build)
      (1) early weights: right after griddepcontrol.wait the weight-producer warp initializes the weight-ring barriers
          itself, derives its CTA's first 2 phase-A stages from the routing alone (wgs_ei_plan: route()'s jobs, fat
          first then skinny, expert order; wgs_ranges' cost prefix / stage_at arithmetic; wgs_split's start and
          wgs_wproducer's order) and issues them (same copy as wgs_wproducer). Before: the first weight request waited
          for route() + the x gather + the CTA join (MEASURED 4.3 us after start at bs16, box 0547). Its main loop
          re-derives those stages from the shared ranges and executes __trap() on any difference (never on legal
          inputs: local_c2_test.py runs the verbatim route() + wgs_ranges against wgs_ei_plan over all routing classes).
      (2) direct x (C2x): phase A's x tiles are built by the whole x-producer warp straight from p.x (wgs_ei_xtile: xA's
          per-stage wgmma layout with wgs_gather's KPERM3 words; padding rows zero; generic stores, then
          fence.proxy.async.shared::cta, __syncwarp, one arrive on the x-full barrier). The consumers skip the gather;
          nothing waits on xready in phase A. Phase B (xB by TMA after doneAs), the consumers' wgmma loop, the
          slot releases (consume before arrive), the epilogues and the final pass are unchanged. No new atomics.
      Barrier init at M <= 16: the weight barriers (0 .. BX_F - 1) by the weight producer (it issues before route()),
      the x barriers by tid 0 as before (both before any other use: the x producer starts after bar 7 / the join).

Usage: python3 -I make_p3_sow5.py [--skip C2] [--out NAME]
"""
import argparse
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
DEC = HERE.parents[1] / "decode_layer" / "pubbase_20261102" / "keell"
BASE = DEC / "cand_keell_p3_sow4b.py"
BASE_MD5 = "e561aaf435a21443cf14ff5c2bfb2474"

P = {}
P["C2"] = [
    # ---- declarations and helpers, before the weight producer
    (r'''__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
''',
     r'''__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
// ---- NotPellew C2 (OKC_WGSEI, b4 build only; make_p3_sow5.py). At M <= WGS_EI_MAXM: (1) the weight-producer warp issues its
// CTA's first WGS_EI_NE phase-A stages right after griddepcontrol.wait, from its own routing pass (wgs_ei_plan: route()'s
// jobs, wgs_ranges' cost split, wgs_split's order) instead of after route + gather + join, and initializes the weight-ring
// barriers itself; its main loop re-derives those stages from the shared ranges and traps on any difference (never on
// legal inputs: verbatim route() + wgs_ranges vs wgs_ei_plan, tested over all routing classes); (2) the x producer builds
// phase A's x tiles straight from p.x (wgs_ei_xtile: xA's per-stage layout, wgs_gather's KPERM3 words; generic stores +
// fence.proxy.async.shared::cta before the full-barrier arrive); no gather / xready on phase A's path. Phase B, the
// consumers, the slot releases and the epilogues are unchanged.
#ifndef OKC_WGSEI
#define OKC_WGSEI 0
#endif
constexpr int WGS_EI_MAXM = 16;  // shape gate: every touched expert is one job (M <= FT_T); E = 8 M <= 128 (one int4 per lane)
constexpr int WGS_EI_NE = 2;     // stages issued early (wgs_wproducer's M <= 64 pacing issues 2 before its first landing wait)
static_assert(WGS_EI_MAXM <= FT_T && WGS_EI_MAXM * 8 <= 128 && WGS_EI_NE <= 2 && WGS_EI_NE < WGS_NS, "C2 shape gate");
struct WgsEiPlan { int n, gs0, gs1, ex0, ex1; };
__device__ __noinline__ WgsEiPlan wgs_ei_plan(const int* __restrict__ topk_ids, int M, int lo, int nloc, int c, int G, int* fcnt);  // below
// one early phase-A weight stage into ring slot ws (lane 0): exactly wgs_wproducer's copy of stage gs of local expert ex
__device__ __forceinline__ void wgs_ei_issue(const Params& p, unsigned char* ring, uint64_t* bars, int ws, int gs, int ex) {
  const int u = gs >> 4, st = gs & 15, ub = u & 31;
  uint64_t* bar = bars + BW_F + ws;
  const unsigned char* src = p.wAs + ((size_t)(((ex << 5) + ub) * 16 + st)) * (size_t)WGS_STG;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
// phase A's x slice of job j for K stage st straight from p.x, in xA's per-stage wgmma layout [n-tile][k8 group G = lane]
// [row & 7][16 B] with wgs_gather's KPERM3 words; padding rows zero. Whole warp; 8 rows per batch, loads before stores.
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
''', 1),
    # ---- weight producer: early plan + issue before the join
    (r'''__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
''',
     r'''__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSEI
  WgsEiPlan ep{0, 0, 0, 0, 0};
  if (p.M <= WGS_EI_MAXM) {  // NotPellew C2: this warp owns the weight barriers and issues the first stages now
    if ((threadIdx.x & 31) == 0) {
      for (int k = 0; k < BX_F; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : NW);  // weights full (TMA tx) / empty (NW warps)
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncwarp();
    ep = wgs_ei_plan(p.topk_ids, p.M, p.lo, p.nloc, blockIdx.x, gridDim.x, S.fcnt);
    if ((threadIdx.x & 31) == 0) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      if (ep.n > 0) wgs_ei_issue(p, ring, S.bars, 0, ep.gs0, ep.ex0);
      if (ep.n > 1) wgs_ei_issue(p, ring, S.bars, 1, ep.gs1, ep.ex1);
    }
  }
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
''', 1),
    (r'''    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
''',
     r'''    const unsigned char* base = pb ? p.wBs : p.wAs;
#if OKC_WGSEI
    if (pb == 0 && ep.n > g1 - g0) __trap();  // NotPellew C2: never more early stages than the shared range holds
#endif
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
''', 1),
    (r'''      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
''',
     r'''      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
#if OKC_WGSEI
      const int ej = S.jE[j];  // this stage's expert, read once before the waits (the copy source below uses it)
      if (pb == 0 && i < ep.n) {  // NotPellew C2: issued before route(); the shared ranges must name the same stage
        if (gs != (i ? ep.gs1 : ep.gs0) || ej != (i ? ep.ex1 : ep.ex0)) __trap();
        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
        continue;
      }
#endif
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
''', 1),
    (r'''      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
''',
     r'''#if OKC_WGSEI
      const unsigned char* src = base + ((size_t)(((ej << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
#else
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
#endif
''', 1),
    # ---- x producer: direct phase-A x tiles by the whole warp at M <= 16
    (r'''__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges(p, S);  // all 32 lanes (warp-parallel)
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // acquired xA/xB publication -> TMA
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
''',
     r'''#if OKC_WGSEI
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges(p, S);  // all 32 lanes (warp-parallel)
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  const int lane = threadIdx.x & 31;
  const bool ei = OKC_WGSEI && p.M <= WGS_EI_MAXM;  // NotPellew C2: phase A's x tiles from p.x, whole warp
  if (!ei && lane != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (ei && pb == 0) {  // NotPellew C2x: every lane waits for the slot, stores its share of the tile, fences
        if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
        wgs_ei_xtile(p, S, j, st, xring + xs * WGS_XS);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic tile stores -> wgmma (async proxy)
        __syncwarp();
        if (lane == 0) mbar_arrive1(S.bars + BX_F + xs);
      } else if (lane == 0) {
        if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
        if (j != curj) {
          curj = j;
          npad = ((S.jC[j] + 7) >> 3) << 3;
          jb = xsrc + (size_t)S.jrow[j] * HD;
          if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }  // every row gathered
        }
        // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
        if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
        asm volatile("fence.proxy.async.global;\n" ::: "memory");  // acquired xA/xB publication -> TMA
        uint64_t* bar = S.bars + BX_F + xs;
        const uint32_t bytes = (uint32_t)npad * 512u;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      }
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
#else
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges(p, S);  // all 32 lanes (warp-parallel)
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // acquired xA/xB publication -> TMA
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
#endif
''', 1),
    # ---- wgs_ei_plan definition (after the cost model)
    (r'''// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
''',
     r'''// NotPellew C2: this CTA's first WGS_EI_NE phase-A stages from the routing alone (one warp, right after
// griddepcontrol.wait): route()'s jobs (fat jobs, tot > SK_T, first, then skinny jobs, expert order within each; at
// M <= WGS_EI_MAXM <= FT_T every touched expert is one job), wgs_ranges' 32-bit cost prefix and stage_at arithmetic,
// wgs_split's start and wgs_wproducer's order. fcnt: 32 ints of shared scratch (Smem::fcnt, unused by the WGS builds).
// Every lane returns the same plan; n = 0 when the CTA has no phase-A stage.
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
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
''', 1),
    # ---- kernel body: weight barriers owned by the producer at M <= 16; no gather at M <= 16
    (r'''    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
''',
     r'''#if OKC_WGSEI
    // NotPellew C2: at M <= WGS_EI_MAXM the weight-producer warp initializes the weight barriers (0 .. BX_F - 1) itself
    for (int k = p.M <= WGS_EI_MAXM ? BX_F : 0; k < BX_E + WGS_NX; ++k)
      mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#endif
''', 1),
    (r'''  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
''',
     r'''  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
#if OKC_WGSEI
  if (p.M > WGS_EI_MAXM) wgs_gather(p, S);  // NotPellew C2: at M <= WGS_EI_MAXM the x producer reads p.x itself
#else
  wgs_gather(p, S);
#endif
''', 1),
    # ---- the b4 build carries C2
    ("""        defs = tuple(MOE_DEFINES) + (('-DOKC_B4FIN=1',) if key == 'b4' else ())
""",
     """        # NotPellew C2 (make_p3_sow5.py): the b4 build carries OKC_WGSEI (early weights + direct x, active at T <= 16)
        defs = tuple(MOE_DEFINES) + (('-DOKC_B4FIN=1', '-DOKC_WGSEI=1') if key == 'b4' else ())
""", 1),
]
ORDER = ["C2"]
HEADER = [
    "NotPellew p3_sow5 (generator problems/moe_w4a16/smallt_onelayout_20261102/make_p3_sow5.py, 2026-11-02): parent",
    "keell/cand_keell_p3_sow4b.py (md5 e561aaf4) + exact-once patch {applied}: the WGS b4 build (4 <= T <= 32) gets",
    "OKC_WGSEI; at T <= 16 its weight producer issues the first phase-A stages before routing finishes (trap-checked",
    "against the shared ranges) and phase A's x comes straight from the input (no gather). Details: the generator docstring.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", default="")
    ap.add_argument("--out", default="cand_keell_p3_sow5.py")
    args = ap.parse_args()
    skip = {s for s in args.skip.split(",") if s}
    bad = skip - set(ORDER)
    if bad:
        sys.exit(f"unknown patch names {bad}")
    raw = BASE.read_bytes()
    if hashlib.md5(raw).hexdigest() != BASE_MD5:
        sys.exit("base md5 mismatch")
    s = raw.decode()
    applied = []
    for name in ORDER:
        if name in skip:
            continue
        for old, new, want in P[name]:
            n = s.count(old)
            if n != want:
                sys.exit(f"patch {name}: anchor matched {n} times (want {want}): {old[:70]!r}")
            s = s.replace(old, new)
        applied.append(name)
    first, rest = s.split("\n", 1)
    assert first == "# okc: problem=muse_decode_layer"
    hdr = "".join("# " + h.format(applied=",".join(applied) or "(none)") + "\n" for h in HEADER)
    out_text = first + "\n" + hdr + rest
    out = DEC / args.out
    if out.exists() and out.read_text() != out_text:
        sys.exit(f"{out} exists with different content; refusing to overwrite")
    out.write_text(out_text)
    print(out.name, hashlib.md5(out_text.encode()).hexdigest(), len(out_text.encode()), "patches:", ",".join(applied))


if __name__ == "__main__":
    main()
