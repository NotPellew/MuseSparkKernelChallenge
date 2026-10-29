# KernelLab review: STACK9 (lever A2 + V3) + fixed re-stamp, queue lines 326-341 (request 20261029-2223, md5 6fd76676)

Reviewed from code: stack9/make_stack9.py 1dac8e1e, cand_stack9.py 79af7d41, bitid.py bafa66bc, s9_jobs.sh a08dc69f,
rebase/gate_vj.py + soak_vj.py. All md5s in the request match the files on disk (stack9 + stamp, both MD5SUMS).

## Verdict
- (a) A2's cross-CTA wait: SAFE as built. Gate coverage: ENOUGH for a stacking component (one note below).
- (b) Box: run R first (~8 min). Run S ONLY if R prints A2_DECISION KEEP. GRAY or KILL: leave S and W held (park A2;
  V3 alone is unresolvable, as your own 21:03Z entry says). Expected outcome per your pre-registration is GRAY
  (T8 0.95 us vs the 1.0 line), so the likely box cost is ~8 min, not ~45.

## (a) Why the wait is safe
1. Epoch. fused_cnt (33 ints) is zeroed once at first use (state["fused_cnt"], line ~12916) and never reset, shared by
   every sk2f launch of this module. Grid = 128 CTAs, rt = cta>>2, rq = cta&3, every CTA does exactly one
   atom.add.release on rcnt[rt] in both paths (O1 rw8 path line ~10965, consumer path ~11158), and stack9 makes the
   rcnt[32] add unconditional in both (the 4th quarter of each tile adds 1, so +32 per launch). The 32-token MT==2
   instances go through the same consumer block, so they also keep +4/+32. Hence qold/4 = launch index L and target
   32(L+1). Wrap: qold/4 is taken mod 2^30 after a 2^32 wrap, and 32 * 2^30 = 2^35 = 0 mod 2^32, so the target stays
   consistent; the signed-difference compare is wrap-safe. OK.
2. No reset hazard: there is no memset node and no in-kernel self-reset, so graph replay sees the same running counter
   as eager calls. stack8d and stack9 each prepare their own state in bitid, so the two modules never share fused_cnt
   (if they did, stack8d's conditional +32 would break the epoch and trip the trap, so keep it that way).
3. Deadlock freedom. The README's argument ("all 128 CTAs resident before any passes griddepcontrol.wait") is not
   something CUDA guarantees, but it isn't needed: only CTAs 1..T-1 (<= 15) ever spin, the 32 finalizers never wait on
   anyone, and the MoE dependent cannot take SMs before every CTA of this grid has executed launch_dependents (line
   ~11288) or exited, which requires all of them to have been scheduled. So the finalizers always get SMs. Suggest fixing
   the README sentence to this argument; no code change.
4. Memory ordering. Finalizer: plain logit stores -> bar.sync 3 / named_bar -> ri/tid 0 atom.add.acq_rel.gpu on
   rcnt[32]. Waiter: all 32 lanes ld.acquire.gpu, then __ldcg (L2) reads of the logits inside np_rr_route_warp
   (bias/ls via __ldg are prepare-time constants, fine). The acquire that reads the last RMW of the release sequence
   synchronizes with all 32 releases. The asm volatile "memory" clobber stops the loads being hoisted. OK.
5. np_qold publication: written by the same thread that does the quarter arrival, read by the routing warps only after
   bar.sync 3 (O1 path) or after bar.arrive 2 / bar.sync 2 (consumer path). OK.
6. Token coverage: top CTA routes token 0 (warp 0) and its own token c if 1 <= c < M (warp 1); every other CTA c in
   1..M-1 routes token c (warp 0); dt = M means exactly one token per routing call. Every token once, writes disjoint.
   go is warp-uniform, so the __shfl_sync in the spin is convergent. OK.
7. Trap: 2^24 polls x (>= 20 ns sleep + an L2 load) is >= 0.3 s; a legitimate wait is a few us. A trap kills the
   context, which on the judge is a failed run rather than a hang; acceptable as fail-loud, and the soaks are where it
   would show.
8. V3: exactly the compiler's non-approx div fast path (you checked the sm_90a SASS against judge nvcc 13.0), slow path
   unchanged; exhaustive reciprocal + tie-break test. Bit-identity on the box is still worth bitid's run. OK.

Coverage: bitid is eager-only (3 kernel_fn calls per side per shape), but it interleaves every T and both O1 states in
one process, which is the epoch test that matters. CUDA-graph replay of the epoch comes from the def gate (gate_vj +
soak_vj 300 + soak_change 150, both graph-based), and the W soaks/sanitizers in both O1 states before any promotion.
That is enough. One gap worth one line if cheap: nothing replays a graph captured at one T after eager calls at other
T's in the same process. Not a blocker: the counter is read at run time, so capture-time values don't matter.

## (b) Is ~45 box-min worth +0.16 %?
- Realistic +0.16 % (best +0.29 %) is below what a 6-block A/B resolves (~0.3 %), so S's A/B on a GRAY result would
  most likely come back inconclusive: ~37 min for no decision.
- R is the real falsifier at ~8 min and is cheap enough to ride in the combined window.
- Rule I'd register: R KEEP -> run S in the same window; R GRAY or KILL -> leave S and W held (A2 parked, revisit only
  if a later MoE winner makes the decode tail the critical path). W only on an A/B win, as you already have it.
- This is a box job list, so Yannic's GO goes through you as usual.
