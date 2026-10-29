#!/usr/bin/env python3
"""MoE bs256 lab: hard5 (rebase/cand_vj_hard5.py, md5 b5569bc7) -> cand_l2r.py (L2 reuse of split experts' weights).

  python3 make_l2r.py -> cand_l2r.py

WGS (bs >= 17) splits an expert with more than FT_T = 64 tokens into consecutive jobs of <= 64 tokens (route(): fat
chunks fj + q), and every job streams the expert's weights again. hard5 loads every weight stage with the EVICT_FIRST
L2 policy, so the later chunk misses L2: MEASURED ncu over-read 1.06x at bs 256 (690.8 MB vs 651.1 modelled,
dev/research/ROOFLINE_moe_attn_2026-10-28.md 3.2), = the ~1.5 extra chunks of the judge's routing (ESTIMATED).
OKC_L2R (default 1): the weight producer loads the stages of a job whose NEXT job is the same expert with EVICT_LAST,
so the next chunk's reads can hit L2; every other stage keeps EVICT_FIRST. Phase A (w13) and B (w2). A cache-policy
operand only: no change to what is computed. TINY / TINY2 / MID / fallback: unchanged code.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "rebase", "cand_vj_hard5.py")
BASE_MD5 = "b5569bc70a0da5ef1d3fef82457d7996"


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:120])
    return t.replace(old, new)


def make_es(t):
    """ES (on L2R): the WGS weight producer starts streaming as soon as this CTA's stage ranges exist (the x-producer
    warp computes them right after routing), instead of at the CTA-wide join that also waits for the x gather. The weight
    ring is not touched before the phases, and the weights do not depend on the gather. Barrier 8 (64 threads) hands the
    ranges from the x producer to the weight producer; barrier 2 then counts NT + 32 (consumers + x producer)."""
    t = rep(t, "# bs256 lab L2R (problems/moe_w4a16/bs256/make_l2r.py)", "# bs256 lab L2R+ES (problems/moe_w4a16/bs256/make_l2r.py es)")
    t = rep(t, 'name=f"okc_moe_w4a16_l2r_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_l2res_{tag}_sm{arch}"')
    t = rep(t, """#define WS_JOIN() asm volatile("barrier.sync 2, %0;\\n" ::"n"(NTL) : "memory")""",
            """#define WS_JOIN() asm volatile("barrier.sync 2, %0;\\n" ::"n"(NTL) : "memory")
// bs256 ES (WGS): the weight-producer warp leaves barrier 2; the consumers and the x producer join without it
#define WGS_JOIN_ES() asm volatile("barrier.sync 2, %0;\\n" ::"n"(NT + 32) : "memory")""")
    t = rep(t, """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready""",
            """__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  static_assert(OKC_WGSPR, "bs256 ES: the x producer computes the stage ranges");
  // bs256 ES: routing tables and this CTA's stage ranges are ready (the x producer's barrier-8 arrive, right after
  // wgs_ranges); not the CTA-wide join, which also waits for the consumers' x gather
  asm volatile("barrier.sync 8, 64;\\n" ::: "memory");""")
    t = rep(t, """  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready""",
            """  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  // bs256 ES: hand the ranges (and, cumulatively, the routing tables seen through barrier 7) to the weight producer
  __threadfence_block();
  asm volatile("barrier.arrive 8, 64;\\n" ::: "memory");
#endif
  WGS_JOIN_ES();  // routing tables and this CTA's stage ranges are ready, and this CTA's x gather is done""")
    t = rep(t, """#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
  WS_JOIN();""", """#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
  WGS_JOIN_ES();  // bs256 ES: the weight producer is not in this join""")
    return t


def main():
    t = open(SRC, encoding="utf-8").read()
    assert hashlib.md5(t.encode()).hexdigest() == BASE_MD5
    t = rep(t, "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.",
            "# bs256 lab L2R (problems/moe_w4a16/bs256/make_l2r.py): hard5 + EVICT_LAST weight loads for the earlier chunks of a\n"
            "# split WGS expert (its next job re-reads the same weights). Base rebase/cand_vj_hard5.py md5 b5569bc7. Do not submit from here.\n"
            "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.")
    t = rep(t, 'name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_l2r_{tag}_sm{arch}"')
    t = rep(t, """#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0""", """#ifndef OKC_L2R
#define OKC_L2R 1  // WGS: weight stages of a job whose next job is the same expert (a split > FT_T expert) load EVICT_LAST
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0""")
    t = rep(t, """    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");""",
            """    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#if OKC_L2R
    const int njt = S.njF + S.njS;
    int lj = -1, ej = 0;           // bs256 L2R: job of the last stage, its expert
    uint64_t pol = 0x12F0000000000000ull;
    uint32_t dep = 0u;
#endif
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
#if OKC_L2R
      // bs256 L2R: the next job is the same expert (a chunk of a > FT_T-token expert): keep these lines for its re-read.
      // Both job-table values feed the expect_tx arrive's address through the opaque zero (p.zero == 0): their loads
      // complete before the arrive (the np2w data-dependency pattern; preflight war stays at hard5's)
      if (j != lj) {  // job change: the policy and the dependency term, once per job
        lj = j;
        ej = S.jE[j];
        const int en = j + 1 < njt ? S.jE[j + 1] : -1;
        pol = en == ej ? 0x14F0000000000000ull : 0x12F0000000000000ull;
        dep = (uint32_t)(ej ^ en) & p.zero;
      }
      const unsigned char* src = base + ((size_t)(((ej << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar) + dep), "r"(UNIT_BYTES) : "memory");
#else
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
#endif
#if OKC_L2R
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(pol) : "memory");
#else
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif""")
    name = "cand_l2r.py"
    if len(sys.argv) > 1 and sys.argv[1] == "es":
        t, name = make_es(t), "cand_l2r_es.py"
    out = os.path.join(HERE, name)
    open(out, "w", encoding="utf-8").write(t)
    print(name, hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
