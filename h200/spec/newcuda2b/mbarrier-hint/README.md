# mbarrier-hint — `mbarrier.try_wait.parity` with and without a `suspendTimeHint`

**Hypothesis (CLAIMED, doc #8):** DeepEP's `ptx.cuh` waits with `mbarrier.try_wait.parity ... 0x989680` (10 ms);
"unquantified; reduces spin-wait power/latency". The hint lowers to `@!P NANOSLEEP.SYNCS <hint>` on sm_90a and
sm_120a. The open question is whether a sleeping warp wakes when its barrier completes or only when the hint expires —
with a 10 ms hint the difference is either free or catastrophic, and 10 ms is exactly the value people copy.

Shape: 1 producer warp + 4 consumer warps, TWO stages only, so consumers spin on the full-barrier on almost every
stage (the "consumers often wait" case). 512 iterations, 2 KB stages. Arms: `spin` (no hint), `hint10ms` (0x989680),
`hint2us` (2000), `spin_aa`. Only the consumer's wait carries the hint; the producer keeps the plain spin.

**What result changes our plan.** If `hint10ms_vs_spin` < 1 and `hint10ms_vs_hint2us` ≈ 1, the hint is free and
event-driven: adopt it in the MoE/attention rings for the power/issue-slot win, with the largest value, and it can
never become a latency trap. If `hint10ms` is much slower, the idiom in DeepEP is a trap for a latency-bound ring and
we must keep plain spins. If nothing moves, drop the idea.

**MEASURED locally (sm_120, 3 blocks × 12 reps):** spin 135.2 µs, hint10ms 131.1, hint2us 131.1 →
`hint10ms_vs_spin` 0.972 REAL WIN, `hint2us_vs_spin` 0.973 REAL WIN, `hint10ms_vs_hint2us` 0.9998 NOISE. That is
264 → 256 ns per ring iteration, and the two very different hint values are indistinguishable, i.e. the wake is
event-driven and the hint only bounds it. H200 numbers pending.

**CLAIMED, not measured here:** the power saving. This bench measures time only; `NANOSLEEP` should also reduce
issue-slot pressure in a kernel that shares an SM with other work.
