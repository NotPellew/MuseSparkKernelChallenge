// Host test of the shipped RR stream-K code (rr_extract.inc, cut out of cand_reread_sonnet.py by rr_extract.py).
// Input (stdin): one case per line: 32 per-expert token counts [, G]. Checks per phase:
//  1 ranges tile [0, nj*spj) in order;  2 positions <-> (job, stage) is a bijection, units contiguous;
//  3 wgs_rr_cost matches the direct cost sum; wgs_stage_at(X) matches brute force;  4 wgs_cta_of(p) = the CTA whose range holds p.
// With RR_DUMP=path: appends "CASE", "RANGES pb c g0 g1" and "MAP pb job*1000+t ..." lines for the python L2 model.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using std::min; using std::max;
#define __device__
#define __forceinline__ inline
#define __noinline__
#ifndef RR_FT64
#define RR_FT64 0
#endif
#ifndef OKC_RRB
#define OKC_RRB 3
#endif
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
#define OKC_WGSREORD 1
#define OKC_DEBUG 0
#define OKC_WGSFIT 0
constexpr int JMAX = 32 + 3072 / 64 + 8;
constexpr int RRK = 56;
#define __trap() abort()
struct Dim { int x; } gridDim, blockIdx, threadIdx;
struct Params { unsigned long long* dbg; };
struct Smem {
  int wcp[JMAX + 1], wcpB[JMAX + 1], jrow[JMAX + 1], rgn[JMAX];
  uint32_t wtot, wtotB;
  int wgr[4];
  int jE[JMAX], jS[JMAX], jC[JMAX];
  int njF, njS;
  unsigned short rru[2][RRK]; int rrlead[2];
};
#include "rr_extract.inc"

static int fails = 0, nreg = 0, ninter = 0, worstK = 0;
#define CHECK(c, ...) do { if (!(c)) { if (fails++ < 20) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

int main() {
  const char* dump = getenv("RR_DUMP");
  FILE* df = dump ? fopen(dump, "w") : nullptr;
  static Smem S;
  char line[4096];
  int ncase = 0;
  while (fgets(line, sizeof line, stdin)) {
    int cnt[32], G = 132, n = 0;
    char* p = line;
    for (; n < 32; ++n) { char* e; long v = strtol(p, &e, 10); if (e == p) break; cnt[n] = (int)v; p = e; }
    if (n < 32) continue;
    { char* e; long v = strtol(p, &e, 10); if (e != p) G = (int)v; }
    gridDim.x = G;
    // jobs as the kernel builds them: fat (cnt > 8) first in expert order, then skinny (cnt <= 8)
    int nj = 0;
    for (int e = 0; e < 32; ++e) if (cnt[e] > 8) {
      const int m = (cnt[e] + 63) / 64, cs = (OKC_RRB && !RR_FT64 ? (cnt[e] + m - 1) / m : 64);
      for (int q = 0; q < m; ++q) { S.jE[nj] = e; S.jC[nj] = min(cs, cnt[e] - q * cs); ++nj; }
    }
    S.njF = nj;
    for (int e = 0; e < 32; ++e) if (cnt[e] > 0 && cnt[e] <= 8) { S.jE[nj] = e; S.jC[nj] = cnt[e]; ++nj; }
    S.njS = nj - S.njF;
    if (nj == 0) continue;
    ++ncase;
    wgs_prefix(S, nj);
    for (int j = 0; j < nj;) { const int rg = S.rgn[j]; const int m = (rg >> WGS_RR_MSH) & 15; if (m > 1) { ++nreg; if (wgs_rr_blk(0, rg) < 512 || wgs_rr_blk(1, rg) < 256) ++ninter; } j += m; }
    if (df) fprintf(df, "CASE %d nj %d G %d\n", ncase, nj, G);
    for (int pb = 0; pb < 2; ++pb) {
      const int sh = 9 - pb, spj = 1 << sh, N = nj << sh;
      const int* pre = pb ? S.wcpB : S.wcp;
      std::vector<int> g0(G), g1(G);
      for (int c = 0; c < G; ++c) wgs_range(S, nj, pb, c, G, g0[c], g1[c]);
      CHECK(g0[0] == 0 && g1[G - 1] == N, "ranges ends pb%d case%d", pb, ncase);
      for (int c = 0; c + 1 < G; ++c) CHECK(g1[c] == g0[c + 1] && g0[c] <= g1[c], "tile c%d pb%d case%d %d %d %d", c, pb, ncase, g0[c], g1[c], g0[c + 1]);
      // bijection + unit contiguity + direct cost prefix
      std::vector<char> seen(N, 0);
      std::vector<uint32_t> cdir(N + 1, 0);
      std::vector<int> mj(N), mt(N);
      for (int g = 0; g < N; ++g) {
        int j, t; wgs_pos_jt(S, pb, g, j, t);
        CHECK(j >= 0 && j < nj && t >= 0 && t < spj, "range pb%d g%d j%d t%d", pb, g, j, t);
        if (j < 0 || j >= nj || t < 0 || t >= spj) break;
        CHECK(!seen[j * spj + t], "dup pb%d g%d job%d t%d case%d", pb, g, j, t, ncase);
        seen[j * spj + t] = 1; mj[g] = j; mt[g] = t;
        CHECK((g & 15) == (t & 15), "stage phase pb%d g%d t%d", pb, g, t);
        if (g & 15) CHECK(mj[g] == mj[g - 1] && mt[g] == mt[g - 1] + 1, "unit contiguity pb%d g%d", pb, g);
        cdir[g + 1] = cdir[g] + (uint32_t)wgs_cost(pb, S.jC[j]);
      }
      for (int i = 0; i < N; ++i) CHECK(seen[i], "uncovered pb%d idx%d case%d", pb, i, ncase);
      CHECK(cdir[N] == (uint32_t)(pb ? S.wtotB : S.wtot), "total cost pb%d %u vs %u", pb, cdir[N], pb ? S.wtotB : S.wtot);
      // wgs_rr_cost vs direct, per position
      for (int g = 0; g < N; ++g) {
        const int rg = S.rgn[g >> sh];
        if (!wgs_rr_on(pb, rg)) continue;
        const int j0 = rg & WGS_RR_J0, m = (rg >> WGS_RR_MSH) & 15;
        uint32_t ce, cq;
        wgs_rr_cost(S, pb, j0, m, wgs_rr_blk(pb, rg), g - (j0 << sh), ce, cq);
        CHECK(pre[j0] + ce == cdir[g] && cq == (uint32_t)wgs_cost(pb, S.jC[mj[g]]), "rr_cost pb%d g%d got %u want %u", pb, g, pre[j0] + ce, cdir[g]);
      }
      // stage_at vs brute force, at random cost points and all CTA cut points
      const uint32_t tot = cdir[N];
      auto brute = [&](uint32_t X) { int lo = 0, hi = N - 1; while (lo < hi) { int mid = (lo + hi + 1) / 2; if (cdir[mid] <= X) lo = mid; else hi = mid - 1; } return lo; };
      for (int c = 0; c < G; ++c) {
        const uint32_t X = tot * (uint32_t)c / (uint32_t)G;
        CHECK(wgs_stage_at(S, nj, pb, X) == brute(X), "stage_at pb%d c%d X%u got %d want %d case%d", pb, c, X, wgs_stage_at(S, nj, pb, X), brute(X), ncase);
      }
      for (int k = 0; k < 400; ++k) { const uint32_t X = (uint32_t)(((uint64_t)rand() * 7919u + rand()) % tot); CHECK(wgs_stage_at(S, nj, pb, X) == brute(X), "stage_at rnd pb%d X%u", pb, X); }
      // wgs_cta_of for every position
      int c = 0;
      for (int g = 0; g < N; ++g) {
        while (c + 1 < G && g1[c] <= g) ++c;
        CHECK(wgs_cta_of(S, pb, g, G) == c, "cta_of pb%d g%d got %d want %d case%d", pb, g, wgs_cta_of(S, pb, g, G), c, ncase);
      }
      // table + consumer-style walk: every CTA's segments (u, s0..s1, slot) reproduce the position -> (job, stage) map
      {
        std::vector<int> cover(nj * spj, 0);
        int maxK = 0;
        for (int cc = 0; cc < G; ++cc) {
          S.wgr[2 * pb] = g0[cc]; S.wgr[2 * pb + 1] = g1[cc];
          S.wgr[2 * (1 - pb)] = 0; S.wgr[2 * (1 - pb) + 1] = 0;
          wgs_rr_table(S, 0, 1);
          const int a = g0[cc], b = g1[cc];
          if (b <= a) continue;
          maxK = max(maxK, ((b - 1) >> 4) - (a >> 4) + 1);
          // lane-parallel fill must give the same table
          unsigned short t1[RRK]; memcpy(t1, S.rru[pb], sizeof t1);
          for (int lane = 0; lane < 32; ++lane) wgs_rr_table(S, lane, 32);
          CHECK(!memcmp(t1, S.rru[pb], sizeof t1), "lane-parallel table differs pb%d cc%d", pb, cc);
          const int sp = wgs_split(pb, a, b);
          int gs = sp, ge = b;
          for (;;) {
            if (gs >= ge) { if (ge == b && sp > a) { gs = a; ge = sp; } else break; }
            const int s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
            const int u = S.rru[pb][(gs >> 4) - (a >> 4)];
            const int ubl = 5 - pb;
            const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? cc : S.rrlead[pb]);
            for (int s = s0; s < s1; ++s) {
              const int pg = gs + (s - s0);
              CHECK(mj[pg] == (u >> ubl) && mt[pg] == (((u & ((1 << ubl) - 1)) << 4) + s), "walk pb%d cc%d pg%d u%d s%d want job%d t%d", pb, cc, pg, u, s, mj[pg], mt[pg]);
              ++cover[(u >> ubl) * spj + (((u & ((1 << ubl) - 1)) << 4) + s)];
            }
            if (s1 - s0 != 16) {  // a unit cut between CTAs: slot must be the CTA holding the unit's first stage position
              const int ps = gs - s0;
              int want = 0; while (want + 1 < G && g1[want] <= ps) ++want;
              CHECK(slot == want, "slot pb%d cc%d gs%d got %d want %d case%d", pb, cc, gs, slot, want, ncase);
            }
            gs += s1 - s0;
          }
        }
        for (int i = 0; i < nj * spj; ++i) CHECK(cover[i] == 1, "cover pb%d idx%d = %d case%d", pb, i, cover[i], ncase);
        CHECK(maxK <= RRK, "table K %d", maxK);
        if (maxK > worstK) worstK = maxK;
      }
      if (df) {
        for (int cc = 0; cc < G; ++cc) fprintf(df, "RANGES %d %d %d %d\n", pb, cc, g0[cc], g1[cc]);
        fprintf(df, "MAP %d", pb);
        for (int g = 0; g < N; ++g) fprintf(df, " %d", mj[g] * 1000 + mt[g]);
        fprintf(df, "\n");
        for (int j = 0; j < nj; ++j) fprintf(df, "JOB %d %d %d\n", j, S.jE[j], S.jC[j]);
      }
    }
  }
  if (df) fclose(df);
  printf("RR_TEST cases %d fails %d split-regions %d interleaved %d worstK %d\n", ncase, fails, nreg, ninter, worstK);
  return fails ? 1 : 0;
}
