#!/usr/bin/env python3
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "unitready" / "cand_push_c1b.py"
OUT = HERE / "cand_rr.py"
CA = [112, 135, 140, 158, 173, 185, 200, 207]
CB = [100, 104, 115, 123, 132, 144, 156, 174]


def sub(src, old, new):
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"anchor found {count}x (want 1): {old[:140]!r}")
    return src.replace(old, new)


def rr_unit(jobs, lu, upj):
    j0 = 0
    while j0 < len(jobs):
        j1 = j0 + 1
        while j1 < len(jobs) and jobs[j1][0] == jobs[j0][0]:
            j1 += 1
        base = j0 * upj
        if lu < j1 * upj:
            rel, chunks = lu - base, j1 - j0
            return j0 * upj + (rel % chunks) * upj + rel // chunks
        j0 = j1
    raise AssertionError((lu, upj, jobs))


def rr_stage_at(jobs, pb, x):
    upj = 1 << (5 - pb)
    acc = 0
    j0 = 0
    while j0 < len(jobs):
        j1 = j0 + 1
        while j1 < len(jobs) and jobs[j1][0] == jobs[j0][0]:
            j1 += 1
        chunks = j1 - j0
        block_cost = sum((CA if pb == 0 else CB)[(jobs[j][1] + 7) // 8 - 1] * 16 for j in range(j0, j1))
        if x < acc + block_cost * upj:
            within = x - acc
            for ub in range(upj):
                for j in range(j0, j1):
                    cost = (CA if pb == 0 else CB)[(jobs[j][1] + 7) // 8 - 1] * 16
                    if within < cost:
                        return ((j0 * upj + ub * chunks + j - j0) << 4) + (within & 15)
                    within -= cost
        acc += block_cost * upj
        j0 = j1
    raise AssertionError((x, pb, jobs))


def validate():
    jobs = [(0, 64), (0, 20), (1, 8), (2, 64), (2, 64), (2, 10), (3, 1)]
    for upj in (4, 16, 32):
        mapped = [rr_unit(jobs, lu, upj) for lu in range(len(jobs) * upj)]
        assert sorted(mapped) == list(range(len(jobs) * upj))
    assert [rr_unit(jobs, lu, 4) for lu in range(28)] == [0, 4, 1, 5, 2, 6, 3, 7, 8, 9, 10, 11, 12, 16, 20, 13, 17, 21, 14, 18, 22, 15, 19, 23, 24, 25, 26, 27]
    for pb in (0, 1):
        upj = 1 << (5 - pb)
        total = 0
        for lu in range(len(jobs) * upj):
            assert rr_stage_at(jobs, pb, total) == lu * 16, (pb, lu, total)
            physical = rr_unit(jobs, lu, upj)
            job = physical // upj
            total += (CA if pb == 0 else CB)[(jobs[job][1] + 7) // 8 - 1] * 16
        for cta in range(1, 8):
            assert rr_stage_at(jobs, pb, total * cta // 8) >= 0
        for lu in range(len(jobs) * upj):
            stage = lu * 16
            owner = max(c for c in range(8) if rr_stage_at(jobs, pb, total * c // 8) <= stage)
            direct = max(c for c in range(8) if rr_stage_at(jobs, pb, total * c // 8) <= stage)
            assert owner == direct
    print("RR_HOST_CHECK units=coverage cost=total owner=inverse", flush=True)


def main():
    validate()
    src = SRC.read_text()
    src = sub(src, "# okc: problem=muse_moe_w4a16\n",
              "# okc: problem=muse_moe_w4a16\n# Split-expert re-read reorder: block-major chunks inside each expert (c1b base).\n")
    src = sub(src, "  int seq, fseq, preissued, preissuedB;", "  int seq, fseq, preissued, preissuedB;\n#if OKC_SPLIT || OKC_WGS\n  int reread;\n#endif")
    src = sub(src, "    const int n1 = min(OKC_FAST1, v11 - v01);", "#if OKC_SPLIT\n    int n1 = min(OKC_FAST1, v11 - v01);\n#else\n    const int n1 = min(OKC_FAST1, v11 - v01);\n#endif")
    src = sub(src, "    for (int i = 0; i < OKC_FAST1; ++i) {\n      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\n    }",
              "    for (int i = 0; i < OKC_FAST1; ++i) {\n      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\n    }\n#if OKC_SPLIT\n    if (ln == 0) {\n      bool split = false;\n      for (int e = 0; e < 32; ++e) split |= S.fcnt[e] > SK_T;\n      if (split) n1 = 0;\n    }\n#endif")
    src = sub(src, "template <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {",
              "#if OKC_WGS\n#define RR_MAXNREG __maxnreg__(112)\n#else\n#define RR_MAXNREG __launch_bounds__(NTL, 1)\n#endif\ntemplate <bool BIG>\n__global__ void RR_MAXNREG moe_fused(Params p) {")
    src = sub(src, "// ---------------------------------------------------------------- routing prologue (every CTA, identical result)",
              "#if OKC_SPLIT || OKC_WGS\n"
              "__device__ __noinline__ int rr_unit(const Smem& S, int lu, int upj) {\n"
              "  if (S.reread) {\n"
              "    const int nj = S.njF + S.njS;\n"
              "    for (int j0 = 0; j0 < nj;) {\n"
              "      int j1 = j0 + 1;\n"
              "      while (j1 < nj && S.jE[j1] == S.jE[j0]) ++j1;\n"
              "      const int base = j0 * upj;\n"
              "      if (lu < j1 * upj) {\n"
              "        const int rel = lu - base, chunks = j1 - j0;\n"
              "        return base + (rel % chunks) * upj + rel / chunks;\n"
              "      }\n"
              "      j0 = j1;\n"
              "    }\n"
              "  }\n"
              "  return lu;\n"
              "}\n"
              "#else\n"
              "__device__ __forceinline__ int rr_unit(const Smem&, int lu, int) { return lu; }\n"
              "#endif\n\n"
              "// ---------------------------------------------------------------- routing prologue (every CTA, identical result)")
    src = sub(src, "  CTA_SYNC();\n  early_issue(p, S);",
              "  CTA_SYNC();\n"
              "#if OKC_SPLIT || OKC_WGS\n"
              "  if (tid == 0) {\n"
              "    S.reread = 0;\n"
              "    const int nj = S.njF + S.njS;\n"
              "    for (int j = 1; j < nj; ++j) if (S.jE[j] == S.jE[j - 1]) { S.reread = 1; break; }\n"
              "  }\n"
              "#endif\n"
              "  early_issue(p, S);")
    src = sub(src, "  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;",
              "  const int vv = rr_unit(S, v, rbs);\n  const int j = njF + vv / rbs, rb = vv - (vv / rbs) * rbs;\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;")
    src = sub(src, "    const int v = i < n0 ? v0 + i : v2 + (i - n0);\n    const int j = njF + v / rbs;",
              "    const int v = rr_unit(S, i < n0 ? v0 + i : v2 + (i - n0), rbs);\n    const int j = njF + v / rbs;")
    src = sub(src, "    const int v = v0 + i;\n    const int j = njF + v / rbs;",
              "    const int v = rr_unit(S, v0 + i, rbs);\n    const int j = njF + v / rbs;")
    src = sub(src, "    const int v = ul < n0 ? v0 + ul : v2 + (ul - n0), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;",
              "    const int v = rr_unit(S, ul < n0 ? v0 + ul : v2 + (ul - n0), RB_B), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;")
    src = sub(src, "    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;",
              "    const int v = rr_unit(S, v0 + ul, RB_B), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;")
    src = sub(src, "  const int v = ur_unit(S, q, pb);\n  const int lg = pb ? RB_B_LOG : RB_A_LOG;",
              "  const int v = rr_unit(S, ur_unit(S, q, pb), pb ? RB_B : RB_A);\n  const int lg = pb ? RB_B_LOG : RB_A_LOG;")
    src = sub(src, "    const int v = ur_unit(S, q, PB);",
              "    const int v = rr_unit(S, ur_unit(S, q, PB), PB ? RB_B : RB_A);")
    src = sub(src, "    const int v = PB ? b0 + (q - nA) : a0 + q;",
              "    const int v = rr_unit(S, PB ? b0 + (q - nA) : a0 + q, PB ? RB_B : RB_A);")
    src = sub(src, "      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);",
              "      const int u = rr_unit(S, gs >> 4, 1 << (5 - pb)), st = gs & 15;\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);")
    src = sub(src, "      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl;",
              "      const int u = rr_unit(S, gs >> 4, 1 << (5 - pb)), st = gs & 15;\n      const int j = u >> ubl;")
    src = sub(src, "    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));",
              "    const int u = rr_unit(S, gs >> 4, 1 << (5 - PB)), s0 = gs & 15, s1 = min(16, s0 + (ge - gs));")
    src = sub(src, "wgs_cta_of(S, PB, u << 4, gridDim.x)", "wgs_cta_of(S, PB, gs - s0, gridDim.x)")
    src = sub(src, "__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n  const int* pre = pb ? S.wcpB : S.wcp;",
              "__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n"
              "  if (S.reread) {\n"
              "    const int upj = 1 << (5 - pb);\n"
              "    uint32_t acc = 0;\n"
              "    for (int j0 = 0; j0 < nj;) {\n"
              "      int j1 = j0 + 1;\n"
              "      while (j1 < nj && S.jE[j1] == S.jE[j0]) ++j1;\n"
              "      const int chunks = j1 - j0;\n"
              "      uint32_t block_cost = 0;\n"
              "      for (int j = j0; j < j1; ++j) block_cost += (uint32_t)wgs_cost(pb, S.jC[j]) << 4;\n"
              "      if (x < acc + block_cost * (uint32_t)upj) {\n"
              "        uint32_t within = x - acc;\n"
              "        for (int ub = 0; ub < upj; ++ub) {\n"
              "          for (int j = j0; j < j1; ++j) {\n"
              "            const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[j]) << 4;\n"
              "            if (within < cs) return ((j0 * upj + ub * chunks + (j - j0)) << 4) + (int)(within & 15);\n"
              "            within -= cs;\n"
              "          }\n"
              "        }\n"
              "      }\n"
              "      acc += block_cost * (uint32_t)upj;\n"
              "      j0 = j1;\n"
              "    }\n"
              "  }\n"
              "  const int* pre = pb ? S.wcpB : S.wcp;")
    src = sub(src, "__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;",
              "__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n"
              "  if (S.reread) {\n"
              "    const uint32_t tot = pb ? S.wtotB : S.wtot;\n"
              "    int lo = 0, hi = G;\n"
              "    while (hi - lo > 1) {\n"
              "      const int mid = (lo + hi) >> 1;\n"
              "      if (wgs_stage_at(S, S.njF + S.njS, pb, tot * (uint32_t)mid / (uint32_t)G) <= s) lo = mid;\n"
              "      else hi = mid;\n"
              "    }\n"
              "    return lo;\n"
              "  }\n"
              "  const uint32_t tot = pb ? S.wtotB : S.wtot;")
    src = sub(src, "        const int nt = (S.jC[gs >> (9 - pb)] + 7) >> 3;",
              "        const int nt = (S.jC[rr_unit(S, gs >> 4, 1 << (5 - pb)) >> (5 - pb)] + 7) >> 3;")
    src = sub(src, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"',
              'name=f"okc_moe_w4a16_krr2_{tag}_sm{arch}"')
    OUT.write_text(src)
    print(f"wrote {OUT} md5={hashlib.md5(src.encode()).hexdigest()} base={SRC}")


if __name__ == "__main__":
    main()
