# KernelLab review: o1b batch (cand_o1b.py ae66a636, o1b_jobs.sh b2c15cf6), 2026-10-29 09:45 CET

Request: mailbox/to_kernellab/20261029-0928_o1b_hold_for_review.md (+ 0935_o1_result_o1b_batch.md).
Verified md5s on disk: cand_o1b.py ae66a636, o1b_jobs.sh b2c15cf6 (match the queue lines 182-184).
Reviewed from code: diff cand_o1.py -> cand_o1b.py, the routing-warp block, the launch wiring, _boundary2, o1b_jobs.sh.

## Verdict: GO for all three lines (gate, spans, ab). Remove the #HOLD prefixes yourself.

## What I checked (all OK)
1. Coverage. NP_RRW = 4 -> 128 routing threads; i = rw*32+lane, t = i>>4 (0..7), col = cta*64 + (i&15)*4.
   That is 8 tokens x 16 threads x 4 columns = every (token, column) of the CTA's 64-column slice once, guarded by t < M.
   The o1 path only exists at M <= 8, so no token is missed.
2. Hand-off. np_o1k[2][t] (= 1/rho8(a), stored as k2/k1, off by at most ~1 ulp from inv; harmless) is written by rw 0
   lanes < 8 before the new bar.sync 3 (count NP_RRW*32 = only the routing warps); every routing warp reads it after.
   Barrier id 3 is the routing warps' private id (same id/count as the existing partial-sum barrier), so no clash with
   ids 2 / 4 used toward the consumers.
3. Formula. r = a1*s + b1*a*inv with a1, b1 computed exactly as in the non-fused o1 epilogue (gw/0.3, sigmoid, sqrt of
   max(..., 1e-3)) = _boundary1's s1. Loads: s via __ldg (input, read-only), a via __ldcg (previous kernel's output,
   after this kernel's griddepcontrol.wait). Fine.
4. Pointer wiring. In the FUSE launch, q0/q1/q4/q5/q6 are set together from g_o1f_* and cleared together; q2/q3 stay null.
   In the kernel, o1s/o1g1 are used only in the o1f routing-warp block and in the !FUSE x2 branch, so giving the fused
   launch non-null o1s/o1g1 changes nothing else. Host stub signature updated to 5 args.
5. Ordering into _boundary2. _boundary2 is back to v2bw4's: it loads S1 BEFORE gdc_wait. That is safe by the same
   argument v2bw4 already relies on for _boundary1, and the writer is now LATER in the chain (fused -> moe -> unpooler ->
   _boundary2), so the argument only gets shorter: each kernel in between waits before it triggers, so the fused kernel
   has fully completed before _boundary2 can launch. No new hazard.
6. Jobs script. Gate writes SOAKS OK only if both soaks pass; spans/ab exit 3 unless GATE ALL OK + "[o1] O1 on" + SOAKS OK.
   A/A uses the renamed v2bw4 copy, alternating order, 6 blocks. Good. soak_change (changing inputs) is the test that
   would catch a stale or partly written s1, so the guard is the right one.

## One non-blocking perf note (for the spans read, not a blocker)
The s1 block sits between the k hand-off and bar.sync 2 (the consumers' verdict). If the consumers reach bar.sync 2
before the routing warps finish their two global loads + store, the routing step (np_rr_route_warp) starts later, and
the fused kernel stretches. The two loads (s, a) do not depend on k, so they could be issued before the first
bar.sync 3 (or before the partial-sum reduction) to hide their latency. Check in spans: fused pooler/router kernel
duration o1b vs v2bw4 at d1/v1. If it grew by more than ~0.3 us, that is where the -2 us went; a prefetch variant is the fix.

## Expectation (ESTIMATED, from your 0574 spans, not new data)
o + pr chain -2.1 us at d1 with _boundary2 back to 4.8 us -> ~-2 us on d1/v1 only; ~+0.6-0.8 % weighted decode, below
the A/B band alone, so the ab job will most likely read NOISE. That is still useful as a stack item; judge it by the
spans per-kernel numbers, not the A/B verdict alone.

Not run by me: anything on the box or okc. Sanitizers (synccheck/memcheck) still owed before any promotion.
