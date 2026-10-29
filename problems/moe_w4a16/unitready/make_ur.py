#!/usr/bin/env python3
"""MoE unitready lab: hard5 (rebase/cand_vj_hard5.py, md5 b5569bc7) -> two-group phase order in the WS builds.

  python3 make_ur.py tg       -> cand_ur_tg.py      (the candidate)
  python3 make_ur.py base_dbg -> cand_ur_basedbg.py (hard5 + the OKC_DEBUG-only B-wait stamps; phase runs only)

TG (OKC_UR, the TINY / TINY2 / MID builds: OKC_WS = 1, bs 1..16). The jobs split into group 0 = the first
ceil(J / 2) jobs and group 1 = the rest. Every CTA runs A(G0 share), A(G1 share), B(G0 share), B(G1 share), each
share an equal muldiv split of its group, and credits doneA once per group segment, as soon as that segment's
epilogues are stored. Group 0 is ready everywhere while the CTAs still run A(G1), so B(G0) starts at the CTA's own
phase-A end, and B(G0) hides group 1's finish spread and handoff. hard5 instead credits all of a CTA's units at
the end of its whole phase A, and every phase-B unit waits for its job's slowest owner CTA.
Per-unit math, the units themselves, and every fence are unchanged. Only the unit -> CTA order and the credit time change.
WGS (bs >= 17) and the fallback build are not touched.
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


def rep_gate(t, old, new, n=1):
    """rep, but keeps hard5's text under #else: the hunk must start and end on line boundaries."""
    c = t.count(old)
    assert c == n == 1, (c, old[:120])
    i = t.index(old)
    assert (i == 0 or t[i - 1] == "\n") and t[i + len(old)] == "\n", ("not a whole-line hunk", old[:120])
    for s in (old, new):  # each branch must be balanced in #if / #endif
        ls = [x.strip() for x in s.split("\n")]
        assert sum(x.startswith("#if") for x in ls) == sum(x.startswith("#endif") for x in ls), ("unbalanced #if", s[:160])
    return t.replace(old, "#if OKC_UR\n" + new + "\n#else\n" + old + "\n#endif")


def stamps(t, R=None):
    R = R or rep
    # OKC_DEBUG only: per CTA and phase-B segment s, the time before / after the first doneA wait
    # (dbg[G * 8 + 4 * cta + 2 * s + {0, 1}]); the release builds compile none of it
    t = R(t, """      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;""", """      if (PB) {
#if OKC_DEBUG
        const bool ur_st = (i == 0 || i == UR_N0) && warp == 0 && lane == 0 && p.dbg;
        const int UR_SEG = i == 0 ? 0 : 1;
        if (ur_st) p.dbg[gridDim.x * 8 + blockIdx.x * 4 + 2 * UR_SEG + 0] = gtimer();
#endif
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
#if OKC_DEBUG
        if (ur_st) p.dbg[gridDim.x * 8 + blockIdx.x * 4 + 2 * UR_SEG + 1] = gtimer();
#endif
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;""")
    return t


def make_base_dbg(t):
    t = rep(t, "load_inline name occurs once)", "load_inline name occurs once; unitready base_dbg: + OKC_DEBUG B-wait stamps)")
    t = rep(t, 'name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_urbd_{tag}_sm{arch}"')
    t = rep(t, "__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {",
            "__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {\n  constexpr int UR_N0 = 0;  // unitready base_dbg: one segment")
    return stamps(t)


def make_tg(t, gate=False):
    R = rep_gate if gate else rep  # gate: every CUDA hunk becomes #if OKC_UR / TG / #else / hard5 / #endif
    t = rep(t, "# Rebase hardX. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.".replace("hardX", "hard5"),
            "# unitready TG (lab, problems/moe_w4a16/unitready/make_ur.py tg): hard5 + two-group phase order in the WS builds.\n"
            "# Base: rebase/cand_vj_hard5.py md5 b5569bc7. Do not submit from here.\n"
            "# Rebase hard5. Upstream MoE host plus decode np1b's MoE CUDA, fences kept.")
    t = rep(t, 'name=f"okc_moe_w4a16_v216h5_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_urtg_{tag}_sm{arch}"')

    # ---- macro: group 0 = the first ceil(J / 2) jobs
    t = rep(t, "#define WS_JOIN() asm volatile(\"barrier.sync 2, %0;\\n\" ::\"n\"(NTL) : \"memory\")",
            "#define WS_JOIN() asm volatile(\"barrier.sync 2, %0;\\n\" ::\"n\"(NTL) : \"memory\")\n"
            "// unitready TG: phase order A(G0) A(G1) B(G0) B(G1) per CTA, G0 = the first ceil(J / 2) skinny jobs (WS builds)\n"
            "#define UR_J0(J) (((J) + 1) >> 1)")

    # ---- smem: four unit segments
    t = R(t, "  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges",
            "  int wsr[8];                          // WS (unitready TG): this CTA's A(G0), A(G1), B(G0), B(G1) unit ranges")

    # ---- FAST1 preissue: the CTA's first units are its group-0 share
    t = R(t, "    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);",
            "    static_assert(!SKDYN, \"unitready TG: no dynamic pool in the WS builds\");\n"
            "    const int nS1 = UR_J0(njob) * RB_A;  // unitready TG: the first units are this CTA's group-0 share")
    t = R(t, "      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)",
            "      const int nS = UR_J0(__popc(m)) * RB_A;  // unitready TG: the first units are this CTA's group-0 share")

    # ---- the four segments (thread 0, before WS_JOIN; the helper and the compute warps both read S.wsr)
    t = R(t, """    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);""",
            """    const int J = S.njS, J0 = UR_J0(J);
    const int nA0 = J0 * RB_A, nA1 = (J - J0) * RB_A, nB0 = J0 * RB_B, nB1 = (J - J0) * RB_B;
    S.wsr[0] = muldiv_g(nA0, c, G, rG); S.wsr[1] = muldiv_g(nA0, c + 1, G, rG);
    S.wsr[2] = nA0 + muldiv_g(nA1, c, G, rG); S.wsr[3] = nA0 + muldiv_g(nA1, c + 1, G, rG);
    S.wsr[4] = muldiv_g(nB0, c, G, rG); S.wsr[5] = muldiv_g(nB0, c + 1, G, rG);
    S.wsr[6] = nB0 + muldiv_g(nB1, c, G, rG); S.wsr[7] = nB0 + muldiv_g(nB1, c + 1, G, rG);""")

    # ---- run_phase: two segments per phase
    t = R(t, """  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);""",
            """  (void)cpf; (void)cBn; (void)v0; (void)v1;
  {  // unitready TG: this CTA's group-0 segment, then its group-1 segment (S.wsr, the helper's order)
    const int* r = S.wsr + (PB ? 4 : 0);
    skinny_ring_ws<PB>(p, S, r[0], r[1], r[2], r[3], reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
  }""")

    # ---- ws_issue: ring sequence q -> (phase, unit) through the four segments
    t = R(t, "__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);\ntemplate <bool PB>\n__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {",
            "__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring);\n"
            "// unitready TG: one loop over this CTA's two segments of the phase, [v0, v1) then [v2, v3) (one code copy)\n"
            "template <bool PB>\n"
            "__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, int v2, int v3, unsigned char* ring, uint64_t* bars, int& seq) {")
    t = R(t, """      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1""",
            """      const int N = (S.wsr[1] - S.wsr[0]) + (S.wsr[3] - S.wsr[2]) + (S.wsr[5] - S.wsr[4]) + (S.wsr[7] - S.wsr[6]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1""")
    t = R(t, """      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1)); ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring); }""",
            """      const int N = (S.wsr[1] - S.wsr[0]) + (S.wsr[3] - S.wsr[2]) + (S.wsr[5] - S.wsr[4]) + (S.wsr[7] - S.wsr[6]);
      if (q + OKC_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1)); ws_issue(p, S, q + OKC_NS, ring); }""")
    t = R(t, """  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];""", """  const int n0 = v1 - v0, nU = n0 + (v3 - v2);
  const int seq0 = seq;
  uint4 x0[2 * NCH];""")
    t = R(t, """  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;""", """  for (int i = 0; i < nU; ++i) {
    const int v = i < n0 ? v0 + i : v2 + (i - n0);
    const int j = njF + v / rbs;""")
    t = R(t, """    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;""", """    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = ul < n0 ? v0 + ul : v2 + (ul - n0), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;""")
    t = stamps(t, R)
    t = rep(t, "  const int n0 = v1 - v0, nU = n0 + (v3 - v2);", "  const int n0 = v1 - v0, nU = n0 + (v3 - v2);\n  const int UR_N0 = n0;  // (OKC_DEBUG stamps: segment 1 starts at i == n0)")

    t = R(t, """__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}""", """// unitready TG: ring sequence q -> unit: A(G0) [wsr0, wsr1), A(G1) [wsr2, wsr3), B(G0) [wsr4, wsr5), B(G1) [wsr6, wsr7)
__device__ __forceinline__ int ur_unit(const Smem& S, int q, bool& pb) {
  const int nA0 = S.wsr[1] - S.wsr[0], nA = nA0 + (S.wsr[3] - S.wsr[2]);
  pb = q >= nA;
  if (!pb) return q < nA0 ? S.wsr[0] + q : S.wsr[2] + (q - nA0);
  const int r = q - nA, nB0 = S.wsr[5] - S.wsr[4];
  return r < nB0 ? S.wsr[4] + r : S.wsr[6] + (r - nB0);
}
// one TMA issue site for both phases (ring_issue with the phase chosen at run time; RB_A / RB_B are powers of two)
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring) {
  const int sl = q % OKC_NS;
  bool pb;
  const int v = ur_unit(S, q, pb);
  const int lg = pb ? RB_B_LOG : RB_A_LOG;
  const int j = S.njF + (v >> lg), rb = v & ((1 << lg) - 1);
  const size_t blk = ((size_t)S.jE[j] << lg) + rb;
  const unsigned char* src = (pb ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  unsigned char* slot = ring + sl * UNIT_BYTES;
  uint64_t* bar = S.bars + sl;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
// unitready TG: credit the A units [s0, s1) to their jobs' doneA (lane 0, after this warp's epilogue stores)
__device__ __forceinline__ void ur_credit(const Params& p, int njF, int s0, int s1) {
  const int jf = njF + s0 / RB_A, jl = njF + (s1 - 1) / RB_A;
  for (int jj = jf; jj <= jl; ++jj) {
    const int a = max(s0, (jj - njF) * RB_A), b = min(s1, (jj - njF + 1) * RB_A);
    atomicAdd(p.doneA + jj, b - a);
  }
}""")

    # ---- the helper: same mapping, a credit at the end of each phase-A segment
    t = R(t, """  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;""",
            """  const int nA0 = S.wsr[1] - S.wsr[0], nA1 = S.wsr[3] - S.wsr[2], nB0 = S.wsr[5] - S.wsr[4], nB1 = S.wsr[7] - S.wsr[6];
  const int nA = nA0 + nA1, N = nA + nB0 + nB1;
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nB0 + nB1) : N;""")
    t = R(t, """      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);""", """      ws_issue(p, S, q + OKC_NS, ring);""")
    t = R(t, """    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;""", """    bool PB;
    const int v = ur_unit(S, q, PB);""")
    t = R(t, """      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }""", """      // unitready TG: a phase-A segment is done: credit its units to the jobs' counters (group 0 mid-phase-A)
      if (q == nA0 - 1 || (q == nA - 1 && nA1 > 0)) {
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          if (q == nA0 - 1) ur_credit(p, njF, S.wsr[0], S.wsr[1]);
          else ur_credit(p, njF, S.wsr[2], S.wsr[3]);
        }
      }""")
    return t


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "tg"
    t = open(SRC, encoding="utf-8").read()
    md5 = hashlib.md5(t.encode()).hexdigest()
    assert md5 == BASE_MD5, md5
    if mode == "tg":
        out, t = "cand_ur_tg.py", make_tg(t)
    elif mode == "base_dbg":
        out, t = "cand_ur_basedbg.py", make_base_dbg(t)
    else:
        raise SystemExit("mode: tg | base_dbg")
    path = os.path.join(HERE, out)
    open(path, "w", encoding="utf-8").write(t)
    print(out, hashlib.md5(t.encode()).hexdigest())


if __name__ == "__main__":
    main()
