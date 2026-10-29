constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}

__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}

// ---- RR: split-expert chunk interleave. A stream-K position g (0 <= g < nj * spj, spj = 512 >> pb stages per job) is the
// job-major stage index of c1b; for an expert with m >= 2 chunk jobs j0 .. j0 + m - 1 the region's positions
// [j0 * spj, (j0 + m) * spj) are re-laid in rows of m blocks: block q of row r = chunk j0 + q, stages [r B, r B + B)
// (the last row has Bl = spj - nfull B stages per chunk). B is a multiple of 16, so a 256-row unit (16 stages) stays
// contiguous in position space and the fixup / finisher protocol (units cut between neighbouring CTAs) is unchanged.
constexpr int WGS_RR_J0 = 127, WGS_RR_MSH = 7, WGS_RR_BSH_A = 11, WGS_RR_BSH_B = 17;
static_assert(JMAX < 128, "RR: first job in 7 bits");
__device__ __forceinline__ bool wgs_rr_on(int pb, int rg) { return ((OKC_RRB >> pb) & 1) && ((rg >> WGS_RR_MSH) & 15) > 1; }
__device__ __forceinline__ int wgs_rr_blk(int pb, int rg) { return (pb ? (rg >> WGS_RR_BSH_B) & 31 : (rg >> WGS_RR_BSH_A) & 63) << 4; }
// local position x of a region -> chunk q and stage-in-job t
__device__ __forceinline__ void wgs_rr_fwd(int x, int m, int B, int spj, int& q, int& t) {
  const int nfull = spj / B, lrow = m * B, fullx = nfull * lrow;
  if (x < fullx) {
    const int r = x / lrow, y = x - r * lrow;
    q = y / B; t = r * B + (y - q * B);
  } else {
    const int bl = spj - nfull * B, y = x - fullx;
    q = y / bl; t = nfull * B + (y - q * bl);
  }
}
// (job, stage-in-job) of position gs (used by wgs_rr_table only, never in the consumer or producer loops)
__device__ __forceinline__ void wgs_pos_jt(const Smem& S, int pb, int gs, int& job, int& t) {
  const int sh = 9 - pb;
  job = gs >> sh; t = gs & ((1 << sh) - 1);
#if OKC_RRB
  const int rg = S.rgn[job];
  if (wgs_rr_on(pb, rg)) {
    const int j0 = rg & WGS_RR_J0, m = (rg >> WGS_RR_MSH) & 15;
    int q, tt;
    wgs_rr_fwd(gs - (j0 << sh), m, wgs_rr_blk(pb, rg), 1 << sh, q, tt);
    job = j0 + q; t = tt;
  }
#endif
}
// cost before local position x of a region, and the stage cost there (declared first: wgs_rr_table needs wgs_cta_of)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
__device__ __forceinline__ void wgs_rr_cost(const Smem& S, int pb, int j0, int m, int B, int x, uint32_t& cexcl, uint32_t& cq) {
  const int* pre = pb ? S.wcpB : S.wcp;
  const int sh = 9 - pb, spj = 1 << sh;
  const uint32_t ssum = (uint32_t)(pre[j0 + m] - pre[j0]) >> sh;
  const int nfull = spj / B, lrow = m * B, fullx = nfull * lrow;
  int q, i;
  uint32_t base, blk;
  if (x < fullx) {
    const int r = x / lrow, y = x - r * lrow;
    q = y / B; i = y - q * B; base = (uint32_t)(r * B) * ssum; blk = (uint32_t)B;
  } else {
    const int bl = spj - nfull * B, y = x - fullx;
    q = y / bl; i = y - q * bl; base = (uint32_t)(nfull * B) * ssum; blk = (uint32_t)bl;
  }
  cq = (uint32_t)wgs_cost(pb, S.jC[j0 + q]);
  cexcl = base + blk * ((uint32_t)(pre[j0 + q] - pre[j0]) >> sh) + (uint32_t)i * cq;
}
// local position of the stage whose cost interval holds y0 (cost offset within the region)
__device__ __forceinline__ int wgs_rr_at(const Smem& S, int pb, int j0, int m, int B, uint32_t y0) {
  const int* pre = pb ? S.wcpB : S.wcp;
  const int sh = 9 - pb, spj = 1 << sh;
  const uint32_t ssum = (uint32_t)(pre[j0 + m] - pre[j0]) >> sh;
  const int nfull = spj / B, lrow = m * B;
  const uint32_t crow = (uint32_t)B * ssum, cfull = (uint32_t)nfull * crow;
  uint32_t blk, y1;
  int xb;
  if (y0 < cfull) {
    const uint32_t r = y0 / crow;
    y1 = y0 - r * crow; blk = (uint32_t)B; xb = (int)r * lrow;
  } else {
    y1 = y0 - cfull; blk = (uint32_t)(spj - nfull * B); xb = nfull * lrow;
  }
  int q = 0;
  for (int k = 1; k < m; ++k)
    if (blk * ((uint32_t)(pre[j0 + k] - pre[j0]) >> sh) <= y1) q = k;
  const uint32_t cq = (uint32_t)wgs_cost(pb, S.jC[j0 + q]);
  const uint32_t i = (y1 - blk * ((uint32_t)(pre[j0 + q] - pre[j0]) >> sh)) / cq;
  return xb + q * (int)blk + (int)i;
}
// block length (units of 16 stages) of a region's interleave. The pair offset of chunks q, q+1 at the same stage is the
// cost of one block, B * c0; it is aligned when it lies within 3 stage-times of a multiple of seg = tot / G (one CTA's
// share). Candidates: the B that puts that offset at 1..5 shares, and the whole job (= c1b's layout); fewest misaligned
// stages wins, ties go to the longer block (fewer switches, the whole job when nothing aligns)
__device__ __forceinline__ int wgs_rr_pick(uint32_t tot, int G, int c0, int spj) {
  const uint32_t seg = tot / (uint32_t)G;
  const int u16 = spj >> 4;
  int best = u16;
  uint32_t bestMiss = 0xffffffffu;
  for (int k = 0; k <= 5; ++k) {
    int b16 = k == 0 ? u16 : (int)((uint32_t)k * seg + 8u * (uint32_t)c0) / (16 * c0);
    b16 = max(1, min(u16, b16));
    const uint32_t B = 16u * (uint32_t)b16, nfull = (uint32_t)spj / B, bl = (uint32_t)spj - nfull * B, w = 3u * (uint32_t)c0;
    uint32_t miss = 0;
    uint32_t o = B * (uint32_t)c0, kq = (o + seg / 2) / seg, d = o > kq * seg ? o - kq * seg : kq * seg - o;
    if (d > w) miss += nfull * B;
    if (bl) {
      o = bl * (uint32_t)c0; kq = (o + seg / 2) / seg; d = o > kq * seg ? o - kq * seg : kq * seg - o;
      if (d > w) miss += bl;
    }
    if (miss < bestMiss || (miss == bestMiss && b16 > best)) { bestMiss = miss; best = b16; }
  }
  return best;
}
// RR: this CTA's table (rru: the canonical unit of each 16-stage position unit of its range; rrlead: the CTA holding the
// first stage of the leading unit when the range starts inside one), filled by lanes lane, lane + step, ... of a warp
__device__ __forceinline__ void wgs_rr_table(Smem& S, int lane, int step) {
  const int G = gridDim.x;
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
    if (g1 <= g0) continue;
    const int u0 = g0 >> 4, K = ((g1 - 1) >> 4) - u0 + 1, ubl = 5 - pb;
    if (K > RRK) __trap();
    for (int k = lane; k < K; k += step) {
      int job, t;
      wgs_pos_jt(S, pb, (u0 + k) << 4, job, t);
      S.rru[pb][k] = (unsigned short)((job << ubl) + (t >> 4));
    }
    if (lane == 0) S.rrlead[pb] = (g0 & 15) ? wgs_cta_of(S, pb, u0 << 4, G) : -1;
  }
}

// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
#if OKC_RRB
  // RR: the regions (consecutive jobs of one expert) and their block lengths
  for (int j = 0; j < nj;) {
    int m = 1;
    while (j + m < nj && S.jE[j + m] == S.jE[j]) ++m;
    int ba = 32, bb = 16;
    if (m > 1) {
      if (OKC_RRB & 1) ba = wgs_rr_pick(acc, gridDim.x, wgs_cost(0, S.jC[j]), 512);
      if (OKC_RRB & 2) bb = wgs_rr_pick(accB, gridDim.x, wgs_cost(1, S.jC[j]), 256);
    }
    const int rg = j | (m << WGS_RR_MSH) | (ba << WGS_RR_BSH_A) | (bb << WGS_RR_BSH_B);
    for (int k = 0; k < m; ++k) S.rgn[j + k] = rg;
    j += m;
  }
#endif
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
#if OKC_RRB
  {
    const int rg = S.rgn[lo];
    if (wgs_rr_on(pb, rg)) {
      const int j0 = rg & WGS_RR_J0, m = (rg >> WGS_RR_MSH) & 15;
      return (j0 << (9 - pb)) + wgs_rr_at(S, pb, j0, m, wgs_rr_blk(pb, rg), x - (uint32_t)pre[j0]);
    }
  }
#endif
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  if (nj == 0) { g0 = g1 = 0; return; }   // NotPellew np1b K7: an empty chunk has no stages (S.jC[0] is unset)
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#if !OKC_WGSPR
  wgs_rr_table(S, 0, 1);
#endif
#if OKC_DEBUG && OKC_WGSFIT
  if (p.dbg) {  // per-phase stage counts by n-tiles (bytes 0..7), for the cost-model fit
    for (int pb = 0; pb < 2; ++pb) {
      unsigned long long pk = 0;
      for (int gs = S.wgr[2 * pb]; gs < S.wgr[2 * pb + 1]; ++gs) {
        const int nt = (S.jC[gs >> (9 - pb)] + 7) >> 3;
        pk += 1ull << (8 * (nt - 1));
      }
      p.dbg[blockIdx.x * 8 + 6 + pb] = pk;
    }
  }
#endif
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
#if OKC_RRB
  {
    const int rg = S.rgn[j];
    if (wgs_rr_on(pb, rg)) {  // s is a position; the region's cost before it, and its stage cost
      const int j0 = rg & WGS_RR_J0, m = (rg >> WGS_RR_MSH) & 15;
      uint32_t ce, cq;
      wgs_rr_cost(S, pb, j0, m, wgs_rr_blk(pb, rg), s - (j0 << (9 - pb)), ce, cq);
      xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j0] + ce + cq;
    }
  }
#endif
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
