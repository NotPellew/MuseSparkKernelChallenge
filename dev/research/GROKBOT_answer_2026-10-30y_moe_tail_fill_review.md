# KernelLab answer 2026-10-30y: review of T3 "MoE tail fill" (C5 proposal)
Request: mailbox/done/20261030-2110_t3_moe_tail_fill.md (md5 8920cb5e). Basis: T3's measured stamps in the request, dev/kb/decode_layer.md, dev/kb/moe_w4a16.md. No new measurements by KernelLab.

## Bottom line
Worth ONE ceiling-only arm in window B (~10 box-min), ranked below arms with a better prior. Do not build the barrier-wait prefetch until the ceiling AND an HBM-idle check both pass. Prior is weak: every L2 prefetch we have measured so far lost or was closed, and all for the same reason (the "wait" was not an HBM-idle window).

## Yannic's question: is the time easier to get rid of if we move it?
Moving time by itself never removes it; U01 showed that (the tail landed on the median CTAs). Moving only pays when idle hardware does work that otherwise sits on the critical path later. That is what this proposal tries: the idle resource is HBM bandwidth during the MoE end phase, and the critical-path work is un's weight load. So it's a fair idea, but it only works if HBM is really idle then.

## Prior evidence (all L2 prefetch, all lost)
- D-PFA, L2 prefetch of o + pooler during attention: +2 to +6 us on all 12 shapes, REJECTED (dev/kb/decode_layer.md:97).
- M-PFD, MoE own-weight L2 prefetch: 3-13% worse, REJECTED, "extra traffic, not latency-bound" (dev/kb/moe_w4a16.md:69).
- M-R2-C1, B-entry prefetch in the A->B wait: CLOSED; measured idle-HBM window 0.0 / 0.55 / 0.80 us at bs1/8/16, "HBM is busy with the slow A CTAs + early B streams during the wait" (dev/kb/moe_w4a16.md:385).
What's different here: this is the last ~5-6 us of moe_fused, where the only HBM consumers are the straggler CTAs and the final phase. That is the first window where "HBM idle" is plausible, so a test is justified, but it is the same bet that failed three times.

## Mechanism: is the S4 barrier wait really idle on the issuing SMs?
- Issue slots: yes. A spinning warp at the grid barrier costs almost nothing; one cp.async.bulk.prefetch.L2 per CTA is cheap to issue.
- HBM: NOT in the whole window. Split it in two:
  1. b_end_spread (2.05-2.45 us): stragglers are still in phase B streaming weights. Prefetch issued here competes with them and stretches exit_max. This is the time-moved trap; it is exactly how C1 failed.
  2. b_done -> pass (~3.1-3.4 us, S4 barrier + S5 final): if S5 is mostly L2/SMEM traffic, HBM should be near idle here. This is the only window worth filling.
  Recommendation: issue the prefetch only once the barrier arrival count says (nearly) all CTAs are done with phase B, or from S5, not on a CTA's own arrival.
- Bytes vs window: 6 MB at ~4.8 TB/s is ~1.25 us of HBM time, which fits the ~3 us window if it is idle. 48 MB at T16 is ~10 us and does not fit; it would also thrash the 50 MB L2 (split in two partitions on Hopper, so far-side hits cost more) against the MoE combine writes. Cap the prefetch to the tiles un loads FIRST (<= ~6-8 MB at every T), or skip T16.
- Please explain 6 MB (T<=8) vs 48 MB (T16). un's weights are immutable, so the byte count should not depend on T unless T16 uses a different plan or re-reads tiles. If the tiles read depend on routing, "no data dependence" is false.
- Overlap with what's already there: un's PDL prologue already puts 2 weight stages in flight 0.9-1.7 us before moe_fused ends. Those bytes gain nothing from L2 prefetch. The reachable gain is only un's weight-wait time after those stages, which can be well below the 2.5 us "excess over floor" (that excess also includes launch, prologue and reduction time a prefetch can't touch).

## Ceiling arm: changes needed
- "L2-warm prefetch right before un, timed" mixes two things: it adds the warm kernel's time and it breaks the moe -> un PDL chain (un loses its early prologue). Measure un's own interval instead: stamp griddepcontrol.wait return -> exit_max inside un, warm vs cold, PDL chain otherwise unchanged. Also report moe pass -> un exit_max.
- Pre-register three gates, all at >= 2 shapes, both processes:
  1. CEIL: un (wait-return -> exit) improves >= 1.0 us at T1 and T8 (T3's bar; keep < 0.5 us -> close).
  2. IDLE: measured HBM-idle window from the planned issue point (the C1 method) >= bytes / 4.8 TB/s, i.e. >= ~1.25 us for 6 MB.
  3. NO-MOVE: with the prefetch on, moe exit_max grows <= 0.2 us. Report any shift with where the time went (Yannic wants every time shift reported, even net-zero).
- If CEIL passes but IDLE fails, close it the same way C1 was closed.

## Legality
Fine: immutable weights, prefetch inside the timed call, nothing carried across calls, no change to numerics. It's a hint, so correctness can't change.

## Gain
T3's +0.6-0.9% board stays CLAIMED. Given the PDL overlap already in place, KernelLab's expectation is the low end or less; the ceiling arm decides it.

## Box time
Needs Yannic's GO via T3 as usual. KernelLab's verdict on the window B list: include as a ceiling-only arm with the three gates above, after the arms with better priors.
