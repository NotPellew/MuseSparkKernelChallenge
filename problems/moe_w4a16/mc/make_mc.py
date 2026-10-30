#!/usr/bin/env python3
"""KernelLab zzg (2026-10-29): lever (a), cluster-pair TMA multicast for split MoE experts. Measurement candidate only.

Generated from c1b (unitready/cand_push_c1b.py, md5 832a2eae asserted) by asserted string edits. Every device edit sits
under `#if OKC_WGSMC` (default 0), so a build without the define has c1b's device code.

  cand_mc.py      MAIN_DEFINES + -DOKC_WGSMC=1 (WGS build, M > 16): pair every two 64-token chunks of a split expert
  cand_mc_m5.py   same with -DOKC_WGSMCMIN=5: an even-count expert keeps its last pair unpaired when the tail chunk has
                  < 5 n-tiles (< 33 tokens; a pair runs in lockstep, so a short partner idles its CTA)

Design (see dev/research/GROKBOT_answer_2026-10-29zzg_*.md):
  routing   job order [unpaired fat | skinny | paired fat]; per expert with nfj >= 2 chunks, chunks 0..npj-1 are paired
            (q, q+1); njP = number of paired jobs (even). Only the WGS build reads the order (gather, ranges, jrow).
  phase A   pair units (pair pp, unit ub) first: cluster k (CTAs 2k, 2k+1) runs [PU k / C, PU (k+1) / C) of the PU =
            32 njP / 2 pair units, CTA rank r takes job njA + 2 pp + r. Both CTAs walk the same weight stages in
            lockstep; each loads half of every 36 KB stage and multicasts it to both (mask 3): the expert's A weights
            are read once per pair instead of twice. The rest of phase A is c1b's stream-K over the njA unpaired jobs
            with per-CTA boundaries S.wgb[c] = clamp(floor(W c / G) - pair cost before c) (W = unpaired + pair cost),
            = floor(tot c / G) when njP == 0 (c1b's ranges exactly). Phase B unchanged (pairs are ordinary jobs).
  ring      a pair stage's slot is free when BOTH CTAs' consumers released it: each producer waits its own BW_E, then
            arrives on the partner's BW_P (remote, release.cluster) and waits its own BW_P (acquire.cluster). The
            consumers are c1b's (a pair unit is an ordinary whole unit for them).
  start     after WS_JOIN every thread of a CTA with njP > 0 runs one cluster barrier (barrier init visible cluster-wide
            before any remote arrive / multicast). End: the existing grid barrier keeps every CTA alive.
  host      cooperative launch + cluster dim 2 (grid even: 132 on H200).

    python3 problems/moe_w4a16/mc/make_mc.py
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(HERE, "..", "unitready", "cand_push_c1b.py")
BASE_MD5 = "832a2eaefea0f102a92c17009a3010a7"


def rep(s, old, new, count=1):
    n = s.count(old)
    assert n == count, (n, count, old[:120])
    return s.replace(old, new)


def build():
    src = open(BASE).read()
    assert hashlib.md5(src.encode()).hexdigest() == BASE_MD5, "base is not c1b 832a2eae"
    s = src
    # 0. own extension name prefix (no module sharing with c1b)
    s = rep(s, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_mc_{tag}_sm{arch}"')
    # 1. macro defaults (before Smem)
    s = rep(s, "struct Smem {\n", """#ifndef OKC_WGSMC
#define OKC_WGSMC 0     // KernelLab zzg: WGS cluster-pair TMA multicast of split experts' phase-A weights
#endif
#ifndef OKC_WGSMCMIN
#define OKC_WGSMCMIN 1  // WGSMC: an even-count expert's last pair stays unpaired if its tail chunk has < this many n-tiles
#endif
struct Smem {
""")
    # 2. Smem fields
    s = rep(s, "  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n",
            """  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#if OKC_WGSMC
  int wgb[161];       // WGSMC: phase-A cost boundary of CTA c (unpaired jobs), c = 0..G (G <= WGS_SLOTS = 160)
  int wmc[2];         // WGSMC: this cluster's pair-unit range
  int wsg[16];        // WGSMC: phase-A stage segments of this CTA, in order (start, end); pair segments first
  int nsg;            // WGSMC: segments in wsg (<= 8: a cluster's pair units span <= 6 jobs at G >= 24)
  int wcs0;           // WGSMC: owner CTA (fixup slot) of the phase-A unit holding stage wgr[0]
  int njP;            // WGSMC: paired fat jobs (the last njP jobs; pair pp = jobs njA + 2 pp, njA + 2 pp + 1)
#endif
""")
    # 3. routing: job order [unpaired fat | skinny | paired fat]
    old_route = """    int fi = nfj, si = nsj;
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
"""
    new_route = """#if OKC_WGSMC && OKC_WGS && !OKC_SPLIT
    // WGSMC: chunks 0..npj-1 of an expert with >= 2 chunks are paired (q, q + 1) and go last
    int npj = nfj & ~1;
    if (npj > 0 && npj == nfj && ((tot - (nfj - 1) * FT_T + 7) >> 3) < OKC_WGSMCMIN) npj -= 2;
    int fi = nfj - npj, si = nsj, pi = npj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d), v3 = __shfl_up_sync(0xffffffffu, pi, d);
      if (lane >= d) { fi += v1; si += v2; pi += v3; }
    }
    const int nuTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    const int npTot = __shfl_sync(0xffffffffu, pi, 31), nfTot = nuTot + npTot;
    const int fj = fi - (nfj - npj) - npj, sj = nuTot + si - nsj, pj = nuTot + nsTot + pi - npj;
    for (int q = 0; q < nfj; ++q) {
      const int jj = q < npj ? pj + q : fj + q;
      S.jE[jj] = lane; S.jS[jj] = off + q * FT_T; S.jC[jj] = min(FT_T, tot - q * FT_T);
    }
    if (lane == 0) S.njP = npTot;
#else
""" + old_route + "#endif\n"
    s = rep(s, old_route, new_route)
    # 4. barrier index + init
    s = rep(s, "constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices\n",
            """constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices
#if OKC_WGSMC
constexpr int BW_P = BX_E + WGS_NX;  // WGSMC: the partner's producer saw its consumers release this pair-stage slot (count 1)
static_assert(WGS_NS == 3 && BW_P + WGS_NS <= 24, "WGSMC barrier layout");
#endif
""")
    s = rep(s, "    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n",
            """    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#if OKC_WGSMC
    for (int k = BW_P; k < BW_P + WGS_NS; ++k) mbar_init(S.bars + k, 1);
#endif
""")
    # 5. cluster helpers (after mbar_wait)
    s = rep(s, "\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue(", """
#if OKC_WGSMC
// WGSMC cluster helpers (cluster of 2 along x: rank = blockIdx.x & 1)
__device__ __forceinline__ void mc_arrive_peer(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t ra;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\\n" : "=r"(ra) : "r"(smem_u32(bar)), "r"((blockIdx.x & 1u) ^ 1u));
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\\n" ::"r"(ra) : "memory");
#endif
}
__device__ __forceinline__ void mc_wait_cl(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void mc_cluster_sync() {  // all threads of the CTA (warp-uniform), once per launch
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("barrier.cluster.arrive.release.aligned;\\nbarrier.cluster.wait.acquire.aligned;\\n" ::: "memory");
#endif
}
#define MC_JOIN() do { if (S.njP) mc_cluster_sync(); } while (0)
#endif

template <bool PB>
__device__ __forceinline__ void ring_issue(""")
    # 6. weight producer: cluster sync + pair prefix (multicast halves)
    s = rep(s, """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
""", """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_WGSMC
  MC_JOIN();
#endif
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#if OKC_WGSMC
  {  // pair units: this CTA loads half of each stage and multicasts it into both CTAs' slot
    const uint32_t rk = blockIdx.x & 1u;
    const int njA = S.njF + S.njS - S.njP;
#pragma unroll 1
    for (int pu = S.wmc[0]; pu < S.wmc[1]; ++pu) {
      const int j = njA + 2 * (pu >> 5);
      const unsigned char* usrc = p.wAs + ((size_t)(((S.jE[j] << 5) + (pu & 31)) * 16)) * (size_t)UNIT_BYTES + rk * (UNIT_BYTES / 2);
#pragma unroll 1
      for (int st = 0; st < 16; ++st, ++n) {
        if (n >= WGS_NS) {  // own consumers released the slot: tell the partner's producer, then wait for its consumers
          wgs_wait(S.bars + BW_E + ws, wph ^ 1, 5000000 + n);
          mc_arrive_peer(S.bars + BW_P + ws);
          mc_wait_cl(S.bars + BW_P + ws, wph ^ 1);
        }
        uint64_t* bar = S.bars + BW_F + ws;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;\\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES + rk * (UNIT_BYTES / 2))), "l"(usrc + (size_t)st * UNIT_BYTES),
                       "r"(UNIT_BYTES / 2), "r"(smem_u32(bar)), "h"((unsigned short)3) : "memory");
        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
    }
  }
#endif
""")
    # 7. x producer: cluster sync + pair prefix (own x, as c1b)
    s = rep(s, """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
""", """  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_WGSMC
  MC_JOIN();
#endif
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#if OKC_WGSMC
  {  // pair units first (this CTA's job of each pair), same per-stage body as phase A below
    const int njA = S.njF + S.njS - S.njP;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = p.xA;
#pragma unroll 1
    for (int pu = S.wmc[0]; pu < S.wmc[1]; ++pu) {
      const int j = njA + 2 * (pu >> 5) + (int)(blockIdx.x & 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = p.xA + (size_t)S.jrow[j] * HD;
        if (!(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
      }
#pragma unroll 1
      for (int st = 0; st < 16; ++st, ++n) {
        if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 6000000 + n);
        uint64_t* bar = S.bars + BX_F + xs;
        const uint32_t bytes = (uint32_t)npad * 512u;
        NP_GLOBAL_PROXY_FENCE();
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
      }
    }
  }
#endif
""")
    # 9. wgs_phase: c1b's loop; only its segment switch (cold path) reads phase A's segment list from smem
    old_wrap = """    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
"""
    new_wrap = """    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
#if OKC_WGSMC
      if (!PB) {  // WGSMC phase A: next segment of S.wsg (pair units, [sp, g1), [g0, sp)): the one after the one ending at ge
        int k = 0;
        while (k < S.nsg && S.wsg[2 * k + 1] != ge) ++k;
        if (k + 1 >= S.nsg) break;
        gs = S.wsg[2 * k + 2]; ge = S.wsg[2 * k + 3];
      } else
#endif
      {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
      }
    }
"""
    s = rep(s, old_wrap, new_wrap)
    s = rep(s, "    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);\n",
            """#if OKC_WGSMC
    if (S.nsg) wgs_phase<false>(p, S, ring, S.wsg[0], S.wsg[1], seq);  // (a segment is non-empty; wgs_split keeps its start)
#else
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
#endif
""")
    # 10. ranges: phase-A boundaries net of this cluster's pair work
    old_rg = """  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
"""
    new_rg = """  wgs_prefix(S, nj);
#if OKC_WGSMC
  {
    // pair units round-robin by cluster (PU k / C); the unpaired phase-A work fills each CTA up to floor(W c / G)
    // (W = unpaired + pair cost): boundary b(c) = clamp(floor(W c / G) - pair cost of CTAs < c, 0, Ws), running max.
    // njP == 0: b(c) = floor(Ws c / G), c1b's boundaries. All 32-bit, incremental (no divide in the loop).
    const int njA = nj - S.njP, G = gridDim.x, C = G >> 1, k0 = blockIdx.x >> 1;
    const uint32_t Ws = (uint32_t)S.wcp[njA];
    const uint32_t PU = (uint32_t)(S.njP >> 1) << 5, cpu = (uint32_t)wgs_cost(0, FT_T) << 4;
    const uint32_t W = Ws + 2u * PU * cpu;
    static_assert(WGS_SLOTS + 1 <= 161, "WGSMC: S.wgb holds G + 1 boundaries");
    const uint32_t wq = W / (uint32_t)G, wr = W % (uint32_t)G, pq = PU / (uint32_t)C, pr = PU % (uint32_t)C;
    uint32_t aq = 0, ar = 0, bq = 0, br = 0, pl = 0, mx = 0, uc = 0;
    for (int c = 0; c <= G; ++c) {
      if ((c & 1) == 0 && c < G) {  // cluster c / 2: pair units [bq, bq + uc)
        uint32_t nq = bq + pq, nr = br + pr;
        if (nr >= (uint32_t)C) { nr -= C; ++nq; }
        uc = nq - bq;
        if ((c >> 1) == k0) { S.wmc[0] = (int)bq; S.wmc[1] = (int)nq; }
        bq = nq; br = nr;
      }
      const uint32_t b = min(Ws, aq > pl ? aq - pl : 0u);
      mx = max(mx, b);
      S.wgb[c] = (int)mx;
      aq += wq; ar += wr;
      if (ar >= (uint32_t)G) { ar -= G; ++aq; }
      pl += cpu * uc;
    }
    S.wgb[G] = (int)Ws;
    S.wtot = Ws;
    const int c = blockIdx.x;
    if (njA == 0) { S.wgr[0] = S.wgr[1] = 0; }
    else {
      S.wgr[0] = wgs_stage_at(S, njA, 0, (uint32_t)S.wgb[c]);
      S.wgr[1] = c == G - 1 ? (njA << 9) : wgs_stage_at(S, njA, 0, (uint32_t)S.wgb[c + 1]);
    }
    {  // owner of the unit holding stage wgr[0]: largest c' with wgb[c'] < xe(its first stage) (wgb nondecreasing)
      const int s0u = S.wgr[0] & ~15, j0 = s0u >> 9;
      int lo = 0;
      if (S.wgr[0] < S.wgr[1] && (S.wgr[0] & 15)) {
        const uint32_t xe = (uint32_t)S.wcp[j0] + (uint32_t)((s0u & 511) + 1) * (uint32_t)wgs_cost(0, S.jC[j0]);
        int hi = G - 1;
        while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if ((uint32_t)S.wgb[mid] < xe) lo = mid; else hi = mid - 1; }
      }
      S.wcs0 = lo;
    }
    {  // phase-A segment list: this CTA's pair units (rank r: job njA + 2 pp + r), then [sp, g1), then [g0, sp)
      int ns = 0;
      const int r = blockIdx.x & 1;
      for (int pu = S.wmc[0]; pu < S.wmc[1];) {
        const int pp = pu >> 5, e = min(S.wmc[1], (pp + 1) << 5), jb = (njA + 2 * pp + r) << 9;
        S.wsg[2 * ns] = jb + ((pu & 31) << 4); S.wsg[2 * ns + 1] = jb + (((e - 1) & 31) + 1) * 16; ++ns;
        pu = e;
        if (ns > 6) __trap();  // S.wsg holds 6 pair segments + 2 (never at G >= 24)
      }
      const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
      if (sp < g1) { S.wsg[2 * ns] = sp; S.wsg[2 * ns + 1] = g1; ++ns; }
      if (g0 < sp) { S.wsg[2 * ns] = g0; S.wsg[2 * ns + 1] = sp; ++ns; }
      S.nsg = ns;
    }
  }
#else
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
#endif
"""
    s = rep(s, old_rg, new_rg)
    old_cta = """  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
"""
    s = rep(s, """__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
""", """__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
#if OKC_WGSMC
  // phase A: the only split unit a CTA joins mid-way is the one holding its first stage wgr[0] (every other segment
  // starts on a unit boundary), so its owner is precomputed in wgs_ranges (S.wcs0); an inline search here costs the
  // consumer loop 164 spill stores (preflight)
  if (!pb) return S.wcs0;
#endif
""")
    new_cta = """""" + old_cta
    s = rep(s, old_cta, new_cta)
    # 11. consumers: cluster sync after WS_JOIN (before the first pair stage)
    s = rep(s, """  WS_JOIN();
#if !OKC_WGSFIT
  DBG(6);
#endif
""", """  WS_JOIN();
#if OKC_WGSMC
  MC_JOIN();
#endif
#if !OKC_WGSFIT
  DBG(6);
#endif
""")
    # 12. host: cluster dimension 2 on the cooperative launch
    s = rep(s, """    cudaLaunchAttribute at[2];
    int na = 0;
""", """    cudaLaunchAttribute at[3];
    int na = 0;
#if OKC_WGSMC
    TORCH_CHECK((grid & 1) == 0, "OKC_WGSMC: the grid must be even (clusters of 2)");
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = 2; at[na].val.clusterDim.y = 1; at[na].val.clusterDim.z = 1;
    ++na;
#endif
""")
    return s


def main():
    s = build()
    out = {}
    for name, extra in (("cand_mc.py", '"-DOKC_WGSMC=1"'), ("cand_mc_m5.py", '"-DOKC_WGSMC=1", "-DOKC_WGSMCMIN=5"')):
        t = rep(s, 'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")',
                'MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", ' + extra + ')')
        path = os.path.join(HERE, name)
        open(path, "w").write(t)
        out[name] = hashlib.md5(t.encode()).hexdigest()
    dormant = os.path.join(HERE, "mc_dormant.py")  # MC macro present but off: device code must equal c1b's
    open(dormant, "w").write(s)
    out["mc_dormant.py"] = hashlib.md5(s.encode()).hexdigest()
    for k, v in out.items():
        print(f"{v}  {k}")


if __name__ == "__main__":
    main()
