# KernelLab review: U01 V3p falsifier (C4), 2026-10-30 ~20:20 CET

Reviewed from the code and logs, not from the notes files: `dev/probes/v3p_2026-10-30/` (v3p_stream.py a552fd7a, v3p_run.py 7e0e882e,
v3p_jobs.sh 706ebc2e, warm_v3p.py da1b8593, test_decide.py 1633c010), results_local/*.json, /tmp/v3p_b_*.log and h200/next_window/queue.txt.
Nothing was run on the box, no okc, no commits, no edits to T3's files.

**Overall: OK-with-fixes. Not ready to queue yet, for two file-state reasons (see 8): the queue line is missing, and the shipped kernel
has never run.** The design and the decision code are sound.

## 1. V3 unchanged, control fair: OK-with-fixes
- V3 = `fp_stream.fp_stream_run`, and fp_stream.py md5 is 97e6ea4a (checked). It is asserted in v3p_stream.py:37 and in v3p_run.py PINS.
  v3p_jobs.sh only **prints** md5s; it does not assert them (HANDOFF says it asserts). That's harmless, because the python asserts run first.
- The pool-off control Q0/Q0s uses the same addresses in the same order (`pack_table` of the full lists), the same grid/ns/l2h/sink and the same
  flush. That is fair **for the pool effect (Q0s - Ps)**.
- V3s vs Ps is **not equally instrumented.** All three v3p stamped arms (Q0s/Ps/Xs) also store one `ulog` address per issued unit from
  the producer lane, plus extra `gtm()` stamps with memory clobbers. stp_stream (V3s) does neither. So the stamped structure gap is bigger
  than the unstamped one. Locally, V3s - Q0s was -1.02 us at both shapes (p1), while event-time V3 - Q0 was only -0.26 (bs8) / -0.98 (bs16).
  Fix (optional, but it cleans up point 6): give the kernel an ST=2 mode = stamps without ulog for the decision arm Ps (and Q0s). Keep a
  separate ulog-checked arm Pc for the per-replay multiset check. The units-consumed and claims-per-replay checks still come from the
  stamps in Ps.

## 2. Pool exactly-once / reset / per-replay check: OK-with-fixes (test_decide 20/20 run here on CPU)
- Logic checked. Each participant makes exactly one failing claim, so the failing claims return size..size+nc-1. The holder of size+nc-1
  issues the last atomic of that pool and its plain store `ctr[job]=0` is safe. Claims never block. Pool tables come by cp.async.bulk
  (2176 B, 16 B aligned src/dst, ok). Host side asserts static + pool == trace, pool ≤ 270 entries (phase pool at 132 CTAs = 264, ok).
- Per-replay (count, sum, sumsq) mod 2^64 on Q0s/Ps/Xs, units consumed (slot 23) and claims (21+22) on every replay: correct, and
  int64 wraparound is consistent with `checksum_ref`.
- **Gap:** the counter self-heals. If it starts at k ≤ size, the last failing claim is still size+nc-1, so it resets anyway, and only k
  units are lost in that one replay. So the end-of-run `ctr_reset` check is almost vacuous. A lost unit in the **unchecked P arm** (event
  time only) is never seen. The mutation test is caught only when a checked arm (Ps) happens to replay first after the bump, which depends
  on the rotation order. It was also run on an old kernel (18ef8332, /tmp/v3p_b_corrupt.log 19:30), not the shipped one.
  Fix (cheap): after **every** replay of P/Ps/Xs (and Q0/Q0s), read `ctr[mode]` on the device (`chk_ctr[a][r] = ctr[m].abs().sum()`) and
  make it INVALID if it is ever nonzero. Also give P a units-consumed counter (one int atomicAdd per CTA at exit into a small tensor, or
  count via the sink), so P's event times can't silently lose units.
- The test case "NaN difference is INVALID" actually feeds `None`, not NaN. g() handles NaN (`v != v`), but that path isn't tested. Nit.

## 3. Flush / interleave / graphs / events: OK
- The flush is `torch.sum(flush, dim=0, out=fsink)` over a 256 MB `ones` tensor: **read only**, so the prefill write-flush bug is not repeated.
  The dbg/ulog `zero_()` writes happen before the flush, so their dirty lines are evicted outside the timed region.
- The arm order rotates every round. Each arm has one CUDA graph per shape, captured lambdas use stable tensors, and the events bracket
  `graphs[a].replay()` only. Checksum ops and the hist copy come after e1.

## 4. decide() vs the pre-registration: OK
- GO needs bs16 ≥ 0.6 **and** bs8 ≥ 0.4 on V3s - Ps exit_max. FAIL is bs16 ≤ 0.2. Anything else is INCONCLUSIVE. This matches
  GROKBOT_answer_2026-10-30i_action_plan_kernellab.md K5 / 30k C4 / Sonnet.md Idea 1.
- Any check failure gives INVALID before any verdict. agree() ranks INCOMPLETE/INVALID > FAIL > INCONCLUSIVE, and GO needs every process
  to say GO. Both rules are tested.
- Reading note (no change): box stamps are quantized to 0.256 us (Sonnet.md:18). The median of 120 replays therefore moves in 0.128 us
  steps, so the effective rule is: GO needs bs16 ≥ 0.640 and bs8 ≥ 0.512, and FAIL means bs16 ≤ 0.128. Please print the **mean** of the
  per-replay paired exit_max difference beside it, because the mean dithers below one tick.

## 5. 15 min slot and timeouts: OK-with-fixes
- Inner budget = 540 + 240 s + agree + nvidia-smi ≈ 13.2 min, under the 15 min line (remote_dev wraps it in `timeout -k 10 15m`). Unlike
  the first C7, the inner timeouts are consistent with the line timeout.
- **The warm cache is stale.** `~/okc_v3p_ext` holds `okc_v3p_stream4_sm90a` (built 19:45), but the code now loads `okc_v3p_stream5`
  (v3p_stream.py edited 20:08). The HANDOFF's "built already ... stream5" and its sm_90a figures (52 regs, 12 UBLKCP, 6 ATOMG) describe an
  older kernel. The localwarm push has to be **re-run** after the code is frozen.
- Estimate:
  - With a fresh push: ~4-5 box-min (2 processes, about 1.5-2 min each, plus overhead).
  - Without the push: process 1 compiles stream5 (12 instantiations), plus any trace/stream build missing from the box cache, giving
    ~8-11 min. If p1 is killed mid-build, torch's `lock` file stays in the box cache dir, and p2 waits on it until its 240 s run out.
    That is INCOMPLETE with ~13 min burnt.
- Fixes:
  - (a) Push first; that's the default plan.
  - (b) In v3p_jobs.sh, skip p2 when p1's rc is 124/137/143.
  - (c) Use `timeout -k 10 $tmo` (a process stuck behind a hung kernel may ignore TERM).
  - (d) Optionally, run `python3 warm_v3p.py` as step 0 with its own timeout, so a compile overrun can't eat p1's measuring time.

## 6. V3P_CONFOUND and time moved: OK-with-fixes (read rule to fix before data)
- The decision quantity can be split as V3s - Ps = (V3s - Q0s) + (Q0s - Ps). The structure term is negative locally (about -1 us stamped),
  so it works **against** GO:
  - **A GO is robust**, since the structure penalty can only hide gain. It could be an artefact only if the new structure were faster than V3
    on the box. The flag (|V3s - Q0s| > 0.3) catches that.
  - **A FAIL or INCONCLUSIVE can be an artefact.** Local p1 shows exactly this: bs16 V3s - Ps = 0.77 and bs8 = 0.00 give INCONCLUSIVE,
    while the structure-held Q0s - Ps = 1.79 / 1.02 would be GO.
- Keep V3s - Ps as the pre-registered decision. Please write the reading into README now, before any box number:
  - FAIL plus the flag plus Q0s - Ps meeting GO in both processes reads as "FAIL of this implementation; the pool effect is positive".
    That closes nothing (rule 5). The next step is to remove the structure overhead (the ST=2 / no-ulog fix from point 1 and the stream
    prologue), not to close U01.
  - Only a FAIL where Q0s - Ps ≤ 0.2 as well counts as a feed-side FAIL of the idea.
- **Time moved (Yannic's rule):** the data are there. Stamps 15-18 give the failing-claim RTT, plus the pool phase length and
  pool_b_after_last_b. But no line states "moved vs removed", and `time_moved_us_V3s_minus_Ps` is only computed against the confounded V3s.
  - Local p1 bs16 already shows the pattern: exit_max is 0.77 us **earlier**, while exit_median is 3.2 us **later** and last_b_median
    1.8 us **later**, with pool_b_phase_median ≈ 5.6 us. So the pool moves work from the slowest CTA onto the median CTAs. That is expected
    for stealing, but it has to be reported.
  - Fix: add a `V3P_MOVED` line per shape for both Q0s - Ps and V3s - Ps, with Δexit_max, Δexit_median, Δmean exit, Δlast_b_spread,
    Δfirst_a_median, pool_a/b_phase_median and fail_claim_rtt_a/b_median.
  - Nit: when the early claim (issued at k == k1-1) is itself the failing one, its "RTT" also includes the last static unit's slot wait and
    TMA issue. Stamp tret right after the atomic's result is first needed, or mark it, or that RTT is overstated.

## 7. NS = 3 / 132 CTAs never executed, hang guard: OK-with-fixes
- Risk is low. The ring parity math is generic in NS and NS = 2 exercises the wrap. fp_stream's own NS = 3 ran on the H200. Claims never
  block. Pool capacity at 132 CTAs is asserted on the host.
- NS = 3 can't run locally: it needs ~118 KB smem against the 5070 Ti's 99 KB.
- A hang can still cost 540 + 240 s. Cheap box-side guard:
  - Right after the graphs are built, replay each arm once and poll `e1.query()` with a 10 s deadline. If it hasn't finished, print
    `V3P_INVALID hang <arm> bs<k>` and `os._exit(3)`.
  - Then have jobs.sh skip p2 when p1 returns 3/124/137/143.
- That caps a hang at the build time plus ~10 s, with no change to the timed kernel.

## 8. Builder / file state: unfinished
- The HANDOFF says the job is the last line of queue.txt. **It is not.** No `v3p` or `u01` line is anywhere in h200/next_window/
  (queue.txt mtime 19:45, its last line is t3-v1zpad-a).
- The "table at the end of this file" is missing; the HANDOFF ends at "Box job".
- v3p_stream.py (a552fd7a, 20:08) is newer than every local run. The local logs are 18ef8332 (19:30), 85ac4f26 (19:34/19:47) and
  3b9eb4bc (19:48). The shipped kernel has never executed, and there is no mutation test for it.
- A local stress run (`V3P_ROUNDS=4000`, NS 1, started 20:15 via dev/gpurun) is in progress and hasn't produced output yet. The builder
  looks like it is still working.
- Before queuing, I need: a NS 1 and a NS 2 run plus the V3P_CORRUPT run on the shipped md5, the local table filled in, the queue line
  added, and the localwarm push redone for stream5.

## Box minutes
- About 4-5 min with a fresh push.
- About 8-11 min cold.
- Line budget: 15 min.
- Worst case today with a hang: ~13 min. With the guard from point 7: about build time + 10 s.
