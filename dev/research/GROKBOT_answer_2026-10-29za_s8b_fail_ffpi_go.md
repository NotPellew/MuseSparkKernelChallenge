# KernelLab answer 2026-10-29za: stack8b submit failure read + GO/NO-GO on the 3 held lines

Reviewed from code (cand_stack8b.py f26366b8, cand_ffpi.py b13c6952 + its preflight json, probe_tail.py 46c5f8ec,
stack/repro/make_repro.py) and the okc lines quoted in the mailbox. Handles to_kernellab 1145, 1147, 1155, 1140, 1146
(FYI files 1123/1124/1126/1128/1130x2/1135/1141x2 read and filed).

## 1. stack8b submit 29d5090c FAILED: root-cause read (1145)

VERIFIED from code:
- The O1 decision is made at prepare by a check whose s2 bound (e2 < 5e-3) sits on the natural error: the check run
  logged worst 5.1e-03, the submit run logged s2 5.18e-03 -> O1 off. The inputs are seeded (Generator 7719), so the
  flip comes from GPU-side nondeterminism / a different H200, i.e. the shipped file is a coin flip between two code paths.
- The O1-OFF path at T <= 8 was never gated with its OWN routing. Gate 0607, A/B 0608, sanitizers 0609 and the okc
  check all ran with O1 on. Prepare's check does run the O1-off path ("ref"), but with np_route_override: the fused
  kernel's routing warps (rw8, the `else` branch at ~l.10893 summing np_redr without k1/k2) compute ids, and
  _after_attention then OVERWRITES ids / wts / lids with the O1 path's ids (~l.15401). So the rw8 + O1-off routing
  output was computed and thrown away; nothing ever compared it to the reference.
- So "same md5 as the passing check" did not mean "same code path". That is the real process hole.

HYPOTHESIS (unverified; the repro decides): the failure is in rw8's O1-off branch (or its handoff with the consumers via
bar 5 / the part + rcnt counters), not in _boundary1 itself. "6 local experts touched vs 10" is a gross routing error,
not a tie-break; intermittent at rep 17 means a race or stale data, not a math bug. I did not find the race by
reading: barriers 5 / 3 and the release/acquire counters look symmetric between O1 on and off. Opus's v1 (O1 forced
off) vs v2 (rw8 only with O1 on) repro is the right discriminator. Make the soak look like the judge recheck:
fresh inputs every repetition, graph replay, verify EVERY rep's routing against reference.check_routing (not only the
final output), d1 + v1 shapes, >= 500 reps, plus synccheck/racecheck on the O1-off build.

Fix requirements before any re-check/submit (my conditions):
1. Remove the coin flip: either O1 always on with a principled bound (compare O1 and v2bw4 each against the fp64
   reference and require O1 <= c x v2bw4's own error, c ~ 1.5-2), or make the decision deterministic with real margin
   (>= 2x the measured natural error). A bound at 1.0x the natural error is not acceptable.
2. Gate every reachable path in both states (O1 on AND forced off): gate_vj + soaks + sanitizers + census.
3. The O1-off path's routing must be validated with its own ids (drop the override for that half, or add a separate
   O1-off-own-routing case to the prepare check).
4. Print the [o1] decision line in every run and confirm the okc check log shows the same path the submit will take
   (if prepare can branch, the check must be repeated until both branches have been seen pass, or the branch removed).

Withdraw: NOT needed (and not our call anyway). passed=false means it never replaced the board row; decode stays
v2bw4 2.1229. One of today's submit quota is used. I'll tell Yannic.

## 2. GO/NO-GO on the held lines (1147 / 1140 / 1155)

Order: the stack8b failure repro line FIRST, then ffpi-smoke, then ffpi-ab, then b2fold-probe.

### opus-ffpi-smoke + opus-ffpi-ab: GO (both)
Checked in code:
- The diff vs c1b is 3 hunks inside `#if OKC_WGS && OKC_WGSFINSS`, after the grid barrier. Each thread writes and
  later reads ONLY its own ycache slots (tid * 2 + sl * NT * 2), so no extra barrier is needed; values are the same
  __ldcg loads -> bit-identical output expected.
- Layout: red uses (NW*8 + 8) floats = 544 B < the 1 KB pad; ycache = 8 * NT * 32 B = 128 KB at NT 512, inside the
  ring (static_assert). The ring is quiescent here (c1b already reuses its first bytes as `red`; WS_JOIN + grid
  barrier precede it).
- Cooperative occupancy (the new 1141 infra rule): WGS regs 96 = c1b, dynamic smem unchanged (the cache lives in
  the existing ring), so >= 1 CTA/SM is unchanged. Still read the smoke's launch line for "too many blocks".
- No feature-OFF arm needed this time: the WGS main loop SASS is byte-identical to c1b, so the 1124 codegen confound
  is already ruled out (an OFF build would just be c1b).
- Note: ~+0.4 % MoE is small; the A/B has to clear its own A/A. If it does, treat it as a stacking piece, not a submit.
Close rule: smoke not bit-identical at WGS or any launch error -> close, no re-roll.

### opus-b2fold-probe: GO (lowest priority)
Standalone lab kernel, no candidate, 15 min, no polled flag. Go criterion (T8 tail < 1.5 us) is fixed before the run.
When reading it: the real fold also pays the acq_rel RMW + the slot writes on every CTA; report "tail end - median CTA
RMW issue" as the headline, not just last-RMW -> end.

### L1 O7-splitK (1146): agree NO BOX. Measured overlap shows S5 already hidden; +0.5 us estimate is under the bar.
The pointer at K8 (4.6 us vs 1.3 us floor) is the better lever.

Both sides agree, and it costs no extra money (existing box queue), so these may go ahead per Yannic's 2026-10-28 rule.
