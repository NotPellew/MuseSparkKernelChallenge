#!/usr/bin/env python3
"""Generate cand_reread_sonnet.py from the MoE board file c1b (unitready/cand_push_c1b.py, md5 832a2eae).
Every edit is an exact-string replace that must match once. Run from anywhere:
  python3 problems/moe_w4a16/reread_sonnet/make_rr.py
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "unitready", "cand_push_c1b.py")
V = os.environ.get("RR_V", "")  # "" = cand_reread_sonnet.py; "2" = v2 (32-bit wgs_cta_of); "2z" = v2 with OKC_RRB 0 (table only)
DST = os.path.join(HERE, "cand_reread_sonnet%s.py" % V)
BASE_MD5 = "832a2eaefea0f102a92c17009a3010a7"

text = open(SRC, encoding="utf-8").read()
assert hashlib.md5(text.encode()).hexdigest() == BASE_MD5, "base is not c1b"


def sub(old, new, count=1):
    global text
    n = text.count(old)
    assert n == count, f"anchor count {n} != {count}: {old[:70]!r}"
    text = text.replace(old, new)


# ---- header
sub("""# okc: problem=muse_moe_w4a16
# MoE push c1 (""", """# okc: problem=muse_moe_w4a16
# RR (split-expert re-read reorder), problems/moe_w4a16/reread_sonnet/make_rr.py: c1b (md5 832a2eae) plus
#   (1) WGS builds: an expert of n > FT_T tokens is cut into m = ceil(n / FT_T) chunks of ceil(n / m) tokens (was FT_T, FT_T, ..., rest),
#   (2) WGS stream-K positions: the m chunk jobs of one expert are interleaved in blocks of B stages (B a multiple of 16,
#       chosen per expert and phase so a block's cost B * c is ~ one CTA's cost share): chunk q+1 reads a stage ~ one CTA
#       range after chunk q, so the two CTAs stream the same weight stage at the same time and the second read is an L2 hit.
#   Non-split routings and the TINY / TINY2 / MID builds are unchanged. OKC_RRB (bit0 phase A, bit1 phase B; 0 = c1b) selects it.
# MoE push c1 (""")

# ---- the knob, before the routing code that reads it
sub("""#ifndef OKC_SPLIT
#define OKC_SPLIT 0  //""", """#ifndef OKC_RRB
#define OKC_RRB 3  // RR split-expert re-read layout (WGS builds): bit0 phase A, bit1 phase B; 0 = c1b
#endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  //""")

# ---- Smem: per-job region info
sub("""  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
""", """  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  int rgn[JMAX];      // WGS RR: per job, its expert's region: bits 0-6 first job, 7-10 chunks, 11-16 / 17-21 block (x16 stages) A / B
  unsigned short rru[2][RRK];  // WGS RR: per phase, the canonical unit (job << UBL | unit) of each 16-stage position unit of this CTA's range
  int rrlead[2];      // WGS RR: per phase, the CTA holding the first stage of the range's leading unit (if the range starts inside one)
""")
sub("""constexpr int MMAX = 384,""", """constexpr int RRK = 56;  // RR: position units (16 stages) one CTA range can span: <= 42 at 132 CTAs, JMAX jobs
constexpr int MMAX = 384,""")

# ---- even chunks (WGS builds only)
CSZ_DIV = "const int csz = nfj > 0 ? (tot + nfj - 1) / nfj : FT_T;"
CSZ_NODIV = """int csz = tot;  // v3: ceil(tot / nfj) without an integer divide (a subroutine call from a cold instruction cache): float reciprocal + exact fix-up
    if (nfj > 1) {
      const int pp = tot + nfj - 1;
      csz = __float2int_rz((float)pp * __frcp_rn((float)nfj));
      if (csz * nfj > pp) --csz;
      else if ((csz + 1) * nfj <= pp) ++csz;
    }"""
if V != "3b":   # v3b keeps c1b's 64 + rest chunks (no equal-chunk arithmetic at all)
    sub("""    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
""", """#if OKC_WGS && OKC_RRB
    // RR: equal chunks (ceil(tot / nfj) tokens), so the chunks of a split expert cost the same per stage and their
    // interleaved blocks stay aligned over a whole block; nfj == 1 is the whole job as before
    """ + (CSZ_NODIV if V == "3" else CSZ_DIV) + """
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * csz; S.jC[fj + q] = min(csz, tot - q * csz);
    }
#else
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#endif
""")

# ---- RR helpers, before the producers
sub("""__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
""", r"""__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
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
""")

# ---- producers: decode the position
sub("""      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);""", """      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = S.rru[pb][(gs >> 4) - (g0 >> 4)], st = gs & 15;  // RR: canonical unit of this position unit
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);""")
sub("""      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);""", """      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = S.rru[pb][(gs >> 4) - (g0 >> 4)], st = gs & 15;  // RR: canonical unit of this position unit
      const int j = u >> ubl;
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);""")

# ---- consumers
sub("""    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));""", """    const int s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int u = S.rru[PB][(gs >> 4) - (g0 >> 4)];  // RR: canonical unit of this position unit (filled by wgs_ranges)
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage (only the range's leading unit starts before it)
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : S.rrlead[PB]);""")

# ---- prefix / stage_at / cta_of
sub("""  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}""", """  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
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
}""")
sub("""  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);""", """  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
#if OKC_RRB
  {
    const int rg = S.rgn[lo];
    if (wgs_rr_on(pb, rg)) {
      const int j0 = rg & WGS_RR_J0, m = (rg >> WGS_RR_MSH) & 15;
      return (j0 << (9 - pb)) + wgs_rr_at(S, pb, j0, m, wgs_rr_blk(pb, rg), x - (uint32_t)pre[j0]);
    }
  }
#endif
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);""")
sub("""  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);""", """  const int j = s >> (9 - pb);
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
#endif""")


# ---- wgs_ranges fills the table; the x-producer warp fills it in parallel over its lanes
sub("""  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
""", """  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#if !OKC_WGSPR
  wgs_rr_table(S, 0, 1);
#endif
""")
sub("""  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#endif""", """  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  wgs_rr_table(S, threadIdx.x & 31, 32);  // RR: this CTA's position units -> canonical units, lanes in parallel
  __syncwarp();
#endif""")

# ---- extension name (once)
if V.startswith("2") or V.startswith("3"):
    # v2: wgs_cta_of now runs on the x-producer warp before the join (the box A/B 0590: every WGS shape lost 2-6 %, non-split too):
    # its 64-bit divide is a subroutine call from a cold instruction cache; the loops below fix any estimate, so a float one does
    sub("  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);", "  int c = (int)((float)(xe - 1) * (float)G / (float)tot);")
if V == "2z":
    sub("#define OKC_RRB 3  //", "#define OKC_RRB 0  //")
sub('name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_rrs%s_{tag}_sm{arch}"' % V)

open(DST, "w", encoding="utf-8").write(text)
print("wrote", DST, hashlib.md5(text.encode()).hexdigest())
