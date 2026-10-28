# elect-sync — `elect.sync` vs `if (lane == 0)` for the TMA issue

**Hypothesis (CLAIMED, doc #9):** DeepEP/TRT-LLM use `elect.sync` to pick the single thread that issues a TMA;
"unquantified; replaces `if(threadIdx.x==0)`". It is strictly better as an idiom (it survives a partially exited warp,
which `lane == 0` does not), so the only question is whether the instruction itself costs anything.

Shape: 1 producer warp (4-stage ring, 1 KB stages) + 4 consumer warps that read each stage and release it, 2048
iterations — issue-dominated on purpose, so the issue path is the largest per-iteration cost it can be in our pattern.
The two arms differ in one instruction: `S2R SR_LANEID + ISETP + @P` vs `ELECT`.

**What result changes our plan.** If `elect_vs_lane0` ≈ 1.00, use `elect.sync` everywhere a single thread issues a
TMA or arms a barrier, and say so in reviews (correctness, not speed). If it is ≥ 3 % either way, the choice becomes a
performance decision and needs a per-kernel measurement before shipping.

**MEASURED locally (sm_120, 3 blocks × 12 reps):** 274.4 µs vs 274.4 µs → 1.005, NOISE; that is 134 ns per ring
iteration, so the issue path is nowhere near the critical path even in this deliberately issue-heavy ring. Expected to
stay NOISE on H200 (the ring round-trip is dominated by the mbarrier/TMA latency, not by two ALU ops).

**CLAIMED, not measured here:** that `elect.sync` is *required* for correctness in a partially exited warp (a PTX
contract, not a timing claim).
