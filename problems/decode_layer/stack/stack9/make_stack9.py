#!/usr/bin/env python3
"""stack9 = stack8d (cand_stack8d.py 1c738817, md5-checked) + lever A2 + V3 (Yannic / orchestrator GO, 2026-10-29).

The fused pooler + router's routing tail (stamp run 0662: the ONE CTA that finalizes the last router tile routes all
T tokens, 4 routing warps x T/4 tokens, ~2.1 us per token; it ends last in 100 % of replays, D 3.84 / 3.07 us at T8 / T16):

A2 (token spread over CTAs, T >= 2 with routing armed):
  - the top CTA (it finalized the last of the 32 router tiles) routes token 0 at once, plus its own token if it is
    one of CTAs 1..T-1;
  - every other CTA c in 1..T-1 routes token c after a poll: its routing warp 0 spins (ld.acquire.gpu, all lanes, lane
    0's value broadcast) until the all-tiles counter reaches this launch's target.
  - Epoch, deadlock-free and launch-shape independent: every fused launch adds exactly 4 to each tile's quarter counter
    rcnt[rt] (unchanged) and, in stack9, exactly 32 to rcnt[32] (the tile finalizers' increment is now unconditional;
    stack8d skipped it when routing was not armed). A CTA's own quarter arrival returns q, so this launch's index is
    q / 4 and the target is 32 (q / 4 + 1) (unsigned, compared as a signed difference: wrap-safe).
  - A waiter has already done its own quarter arrival before it polls, and all 128 CTAs (1 per SM) are resident before
    any of them passes griddepcontrol.wait, so the 32 finalizers always arrive.
  - T == 1, or routing not armed: exactly stack8d (the top CTA routes).
  - A waiter that spins ~2^24 polls (~0.3-1.7 s) traps: a broken invariant fails loudly instead of hanging.
  - Data: the waiters read the logits with __ldcg after their acquire (never .nc); ids / lids / wts go to the MoE
    behind its griddepcontrol.wait (full grid completion), as before.
V3 (np_rr_route_warp, bit-identical by construction and by test):
  - 1.f / y in the sigmoid: the compiler's own fast path (MUFU.RCP + 2 FFMA) for all 8 elements branch-free, behind
    one warp-uniform exponent check (else 1.f / y per element), replacing 8 serialized branch-to-slow-path blocks;
  - the per-lane max: a 3-level tree carrying (key, j, score), with the left (lower j) side winning ties, which is the
    original linear scan's choice.
  - stack9/rr_variants.cu: 0 mismatches on 524,288 routed experts incl. exact ties; the reciprocal matched 1.f / y on
    all 4.23e9 fast-path float inputs (sm_120); -11..13 % cycles per token.
Values: each token is routed by the same function on the same logits, so ids / lids / wts are bit-identical to stack8d.
bfp extension name s9b_ (stack8d: rw8e_), so both load in one process (bit-identity check); MoE / attention builds =
stack8d's.
usage: python3 problems/decode_layer/stack/stack9/make_stack9.py   ->  stack9/cand_stack9.py
"""
import hashlib
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parent / "cand_stack8d.py"
BASE_MD5 = "1c73881733467fb67222300e3d266b92"
OUT = HERE / "cand_stack9.py"

V3_HELPERS = r'''
// NotPellew stack9 V3: the compiler's own fast path of 1.f / y (MUFU.RCP + 2 FFMA), taken when y's exponent is in range
__device__ __forceinline__ bool np_rcp_fast_ok(float y) {
  return ((__float_as_uint(y) + 0x1800000u) & 0x7f800000u) > 0x1ffffffu;
}
__device__ __forceinline__ float np_rcp_fast(float y) {
  float r, e, n;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
  asm("fma.rn.f32 %0, %1, %2, 0fBF800000;" : "=f"(e) : "f"(y), "f"(r));
  asm("neg.ftz.f32 %0, %1;" : "=f"(n) : "f"(e));
  asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(r) : "f"(r), "f"(n));
  return r;
}
'''

OLD_SEL = r'''    float sc[8];
    unsigned k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      sc[j] = 1.f / (1.f + __expf(-cur[j] * 0.1767766952966369f));
      k[j] = np_rr_key(sc[j] + bj[j]);
    }
    int myid = 0;
    float myw = 0.f;
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
      unsigned b = k[0];
      int jb = 0;
#pragma unroll
      for (int j = 1; j < 8; ++j) if (k[j] > b) { b = k[j]; jb = j; }
      const unsigned m = __reduce_max_sync(0xffffffffu, b);
      const unsigned e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
      float sv = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == jb) sv = sc[j];
      const float val = __shfl_sync(0xffffffffu, sv, (int)(e & 31u));
#pragma unroll
      for (int j = 0; j < 8; ++j) if ((unsigned)(j * 32 + lane) == e) k[j] = 0u;
      if (lane == kk) { myid = (int)e; myw = val; }
    }
'''
NEW_SEL = r'''    float sc[8];
    unsigned k[8];
    // NotPellew stack9 V3: y = 1 + exp(-x / sqrt(32)) for all 8, then 1 / y on the fast path in one go (bit-identical)
    bool fok = true;
#pragma unroll
    for (int j = 0; j < 8; ++j) { sc[j] = 1.f + __expf(-cur[j] * 0.1767766952966369f); fok &= np_rcp_fast_ok(sc[j]); }
    if (__all_sync(0xffffffffu, fok)) {
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[j] = np_rcp_fast(sc[j]);
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) sc[j] = 1.f / sc[j];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = np_rr_key(sc[j] + bj[j]);
    int myid = 0;
    float myw = 0.f;
#pragma unroll 1
    for (int kk = 0; kk < 8; ++kk) {
      // tree max over (key, j, score): the left (lower j) side wins unless the right key is strictly larger
      unsigned k01, k23, k45, k67, k03, k47, b;
      int j01, j23, j45, j67, j03, j47, jb;
      float s01, s23, s45, s67, s03, s47, sv;
#define NP_T(ka, ja, sa, kb, jb_, sb, ko, jo, so) { const bool r_ = (kb) > (ka); ko = r_ ? (kb) : (ka); jo = r_ ? (jb_) : (ja); so = r_ ? (sb) : (sa); }
      NP_T(k[0], 0, sc[0], k[1], 1, sc[1], k01, j01, s01) NP_T(k[2], 2, sc[2], k[3], 3, sc[3], k23, j23, s23)
      NP_T(k[4], 4, sc[4], k[5], 5, sc[5], k45, j45, s45) NP_T(k[6], 6, sc[6], k[7], 7, sc[7], k67, j67, s67)
      NP_T(k01, j01, s01, k23, j23, s23, k03, j03, s03) NP_T(k45, j45, s45, k67, j67, s67, k47, j47, s47)
      NP_T(k03, j03, s03, k47, j47, s47, b, jb, sv)
#undef NP_T
      const unsigned m = __reduce_max_sync(0xffffffffu, b);
      const unsigned e = __reduce_min_sync(0xffffffffu, b == m ? (unsigned)(jb * 32 + lane) : 0xffffu);
      const float val = __shfl_sync(0xffffffffu, sv, (int)(e & 31u));
      const bool win = e == (unsigned)(jb * 32 + lane);
#pragma unroll
      for (int j = 0; j < 8; ++j) if (win && j == jb) k[j] = 0u;
      if (lane == kk) { myid = (int)e; myw = val; }
    }
'''

S9_ROUTE = r'''
// NotPellew stack9 A2: CTA c (1 <= c < M) routes token c; the top CTA (it finalized the last router tile) routes token 0
// at once (and token c if it is one of CTAs 1..M-1). The others wait for THIS launch's 32 tiles: every fused launch adds
// 4 to each tile's quarter counter and 32 to the all-tiles counter, so this CTA's own quarter arrival (old value qold)
// gives the launch index qold / 4 and the target 32 (qold / 4 + 1). M == 1 or routing not armed: as stack8d.
__device__ __forceinline__ void np_s9_route(const float* __restrict__ logits, const float* __restrict__ bias,
                                            const int* __restrict__ ls_p, int M, int rw, int cta, int top, int qold,
                                            const int* rcnt, int* __restrict__ ids, int* __restrict__ lids,
                                            float* __restrict__ wts) {
  int t0 = rw, dt = NP_RRW;   // M == 1 or routing not armed: as stack8d (the top CTA's 4 warps, tokens rw, rw + 4, ...)
  bool go = top;
  if (M > 1 && ids != nullptr) {
    const bool mine = cta >= 1 && cta < M;
    dt = M;   // one token per warp
    if (top) {
      go = rw == 0 || (rw == 1 && mine);
      t0 = rw == 0 ? 0 : cta;
    } else {
      go = mine && rw == 0;
      t0 = cta;
      if (go) {
        const unsigned tgt = ((unsigned)qold / 4u + 1u) * 32u;
        unsigned spins = 0;
        for (;;) {
          int v;
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(rcnt + 32) : "memory");
          v = __shfl_sync(0xffffffffu, v, 0);
          if ((int)((unsigned)v - tgt) >= 0) break;
          if (++spins > (1u << 24)) __trap();   // the epoch invariant broke: fail loudly instead of hanging
          __nanosleep(20);
        }
      }
    }
  }
  if (go) np_rr_route_warp(logits, bias, __ldg(ls_p), M, t0, dt, ids, lids, wts);   // one inlined copy per call site
}
'''

OLD_ROUTE_O1 = ("      if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);\n"
                "      } else {   // rw8: O1 off or 9..16 tokens: as v2bw4 (the consumers finalize, verdict on named barrier 2)\n")
NEW_ROUTE_O1 = ("      np_s9_route(outr, rr_bias, rr_ls, M, warp - (NW + 1 + NESC), cta, np_rtop, np_qold, rcnt, rr_ids, rr_lids, rr_wts);   // stack9\n"
                "      } else {   // rw8: O1 off or 9..16 tokens: as v2bw4 (the consumers finalize, verdict on named barrier 2)\n")
OLD_ROUTE_C = ("        asm volatile(\"bar.sync 2, %0;\" :: \"n\"(NC + NP_RRW * 32) : \"memory\");\n"
               "        if (np_rtop) np_rr_route_warp(outr, rr_bias, __ldg(rr_ls), M, warp - (NW + 1 + NESC), NP_RRW, rr_ids, rr_lids, rr_wts);\n"
               "      }\n")
NEW_ROUTE_C = ("        asm volatile(\"bar.sync 2, %0;\" :: \"n\"(NC + NP_RRW * 32) : \"memory\");\n"
               "        np_s9_route(outr, rr_bias, rr_ls, M, warp - (NW + 1 + NESC), cta, np_rtop, np_qold, rcnt, rr_ids, rr_lids, rr_wts);   // stack9\n"
               "      }\n")

PATCHES = [
    # bfp build name
    ('name=f"rw8e_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"s9b_dl_okc_bf16proj_v86y4_{arch}"'),
    # V3 helpers after np_rr_key, V3 selection inside np_rr_route_warp
    ("  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);\n}\n#define NP_RRW 4",
     "  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);\n}\n" + V3_HELPERS.lstrip("\n") + "#define NP_RRW 4"),
    (OLD_SEL, NEW_SEL),
    # np_s9_route after np_rr_route_warp (just before the SK2_DIAG default)
    ("#ifndef SK2_DIAG\n#define SK2_DIAG 0\n#endif\n", S9_ROUTE.lstrip("\n") + "#ifndef SK2_DIAG\n#define SK2_DIAG 0\n#endif\n"),
    # shared: this CTA's quarter-counter old value
    ("  __shared__ int np_rtop;   // NotPellew np2rr v2b: this CTA finalized the last router tile (read by the routing warps)\n",
     "  __shared__ int np_rtop;   // NotPellew np2rr v2b: this CTA finalized the last router tile (read by the routing warps)\n"
     "  __shared__ int np_qold;   // NotPellew stack9: this CTA's quarter-counter old value (the launch epoch of the A2 waiters)\n"),
    # rw8 (O1) path: publish qold; unconditional all-tiles increment
    ("        asm volatile(\"atom.add.release.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + rt) : \"memory\");\n"
     "        np_rlast = (old & 3) == 3;\n",
     "        asm volatile(\"atom.add.release.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + rt) : \"memory\");\n"
     "        np_rlast = (old & 3) == 3;\n"
     "        np_qold = old;   // stack9\n"),
    ("        if (rr_ids != nullptr && np_rlast) {   // release them; the CTA that finalized the LAST of the 32 tiles routes\n"
     "          int old;\n"
     "          asm volatile(\"atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + 32) : \"memory\");\n"
     "          top = (old & 31) == 31;\n",
     "        if (np_rlast) {   // release them; the CTA that finalized the LAST of the 32 tiles routes (stack9: counts always)\n"
     "          int old;\n"
     "          asm volatile(\"atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + 32) : \"memory\");\n"
     "          top = rr_ids != nullptr && (old & 31) == 31;\n"),
    (OLD_ROUTE_O1, NEW_ROUTE_O1),
    # consumer path (O1 off, T 9..16, 32-token instances): publish qold; unconditional all-tiles increment
    ("      asm volatile(\"atom.add.release.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + rt) : \"memory\");\n"
     "      s_rlast = (old & 3) == 3;\n",
     "      asm volatile(\"atom.add.release.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + rt) : \"memory\");\n"
     "      s_rlast = (old & 3) == 3;\n"
     "      np_qold = old;   // stack9\n"),
    ("    if (rr_ids != nullptr) {   // NotPellew np2rr: the CTA that finalized the LAST of the 32 router tiles routes\n"
     "      __shared__ int s_rtop;\n"
     "      if (tid == 0) {\n"
     "        int top = 0;\n"
     "        if (s_rlast) {   // this CTA wrote tile rt's logits (all threads, then the barrier above): release them\n"
     "          int old;\n"
     "          asm volatile(\"atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + 32) : \"memory\");\n"
     "          top = (old & 31) == 31;\n"
     "        }\n"
     "        s_rtop = top;\n"
     "      }\n"
     "      if (tid == 0) np_rtop = s_rtop;\n"
     "    } else if (tid == 0) {\n"
     "      np_rtop = 0;\n"
     "    }\n",
     "    {   // NotPellew np2rr: the CTA that finalized the LAST of the 32 router tiles routes (stack9: the all-tiles counter\n"
     "        // advances on EVERY launch, 32 per launch, so the A2 waiters can derive their epoch)\n"
     "      __shared__ int s_rtop;\n"
     "      if (tid == 0) {\n"
     "        int top = 0;\n"
     "        if (s_rlast) {   // this CTA wrote tile rt's logits (all threads, then the barrier above): release them\n"
     "          int old;\n"
     "          asm volatile(\"atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\" : \"=r\"(old) : \"l\"(rcnt + 32) : \"memory\");\n"
     "          top = rr_ids != nullptr && (old & 31) == 31;\n"
     "        }\n"
     "        s_rtop = top;\n"
     "      }\n"
     "      if (tid == 0) np_rtop = s_rtop;\n"
     "    }\n"),
    (OLD_ROUTE_C, NEW_ROUTE_C),
]


def main():
    s = BASE.read_text()
    assert hashlib.md5(s.encode()).hexdigest() == BASE_MD5, "cand_stack8d.py is not the expected base"
    head, rest = s.split("\n", 1)
    assert head.startswith("# okc: problem=muse_decode_layer")
    s = (head + "\n# stack9 = stack8d + lever A2 (routing spread over CTAs at T >= 2) + V3 (faster bit-identical selection)"
         " (problems/decode_layer/stack/stack9/make_stack9.py)\n" + rest)
    for old, new in PATCHES:
        n = s.count(old)
        assert n == 1, (n, old[:100])
        s = s.replace(old, new)
    OUT.write_text(s)
    print(f"wrote {OUT} ({len(PATCHES)} patches) md5 {hashlib.md5(s.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
