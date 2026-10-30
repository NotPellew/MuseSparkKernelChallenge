# GROKBOT answer 2026-10-29 zzf: MoE round 3 window review (spec d5f41c98)

Request: mailbox/to_kernellab/20261029-2219_ROUND3_review_request.md (ed1f981d).
Verdict: **OK to run as listed.** No blocking problems. Two small suggestions below, neither needs a rebuild.

## What I checked (code, not notes)
- md5s on disk match the request: spec d5f41c98, make_r3 29134bfa, r3_c1b f67c80f6, r3_nw16 a0aff62f, r3_tg 73bfe9af,
  r3_run 18d72faf, jobs_r3 a8ebfac2, warm_r3 fdfffc0c, test_decide 1872a8fd, README 1d49f87d.
- make_r3.py: every edit is an asserted string replace on round2/stp_c1b.py (md5 asserted). OKC_SKSM is host-side only
  (dynamic smem size) and #error-guarded to WS tiny builds; the new stamp slots 21-31 sit under OKC_STP and are write-only.
  The NW16 variant asserts exactly one -DOKC_NW=8 per build. Nothing touches the default build path, which agrees with
  the preflight "identical_device_code" for r3_c1b.
- r3_run.py thresholds match the README and the request (I1 -2.0 / +0.3 / -0.5; I2 d=0.15, GO 1.0, STOP 0.5,
  spin max(0.8, a0+0.25), spin STOP 1.5; clock median >= 1700, min >= median-60, missing samples = no GO).
- jobs_r3.sh: samples the clock itself (nvidia-smi -lms 200), so CLOCK_GROUPS=() in the spec is fine. Fails loudly,
  keeps data, ncu exits early on blocked counters. Measurement only, no okc anywhere.
- Legality: probe files only, never a submission; no harness interaction.

## (a) Arms and rules
- **V1z is the right control.** SKSM changes only the dynamic-smem request (so the L1/smem carveout), V1z REG = V1n,
  so V1z - V1n isolates the carveout and V1w - V1z isolates the warp count. Both are already reported. One note for
  reading the result: if V1z - V1n alone comes out at <= -1 us, that is a separate, nearly free host-side win worth its
  own line in the next plan, even if IDEA1 itself STOPs.
- **IDEA1 GO on V1w - V1n (not V1w - V1z) is correct**, because V1w is what would ship.
- **Reg drop 145-153 -> 95-96 with 0 spills / STACK 0 / LOCAL 0** is consistent with the register file cap at 16
  compute warps; the INVALID-on-more-spills gate covers the risk. Fine.
- **IDEA2 amendment is sound.** Spin <= 0.3 us was unreachable by a ready job (bs1 TG 0.576 us MEASURED in 0640), the
  change is pre-data and written into the docstring, and a0 is taken per process from this run's bs1 V1s stamps rather
  than hard-coded, which is better. Replay compares stamped to stamped (V1s vs V1ts), so stamp overhead cancels.
  Remember the replay GO is a model: it only earns a build of staged switches, not a candidate.
- **Small mismatch (not blocking):** jobs_r3.sh gives each arms process `timeout 900` (2 x 15 min) while the queue cap
  is 20m. At the ~4-5 job-min estimate this never bites, but if P1 runs long the 20m cap kills P2 and IDEA1/IDEA2 go
  INCONCLUSIVE ("every process >= 2"). Either lower the per-process timeout to ~540 s or raise the queue cap to 30m.
- **Suggestion to save box time:** run opus-r3-ncu only if arms' decide.txt is not IDEA1 STOP (or IDEA3_TRIGGER is set).
  If NW16 is a clear STOP, the c1b-vs-nw16 stall breakdown is nice to have but not worth ~5-15 box-min tonight.
  Your call; it is info-only either way.

## (b) Tonight without stack9
Yes. Round 3 is MoE-standalone and independent of stack9, and its outcome changes what belongs in the stack9 window
(an NW16 or SKSM GO would be folded into that build). So running it first is the better order even with Yannic's
fewer-windows preference. The GO itself stays with Yannic, through you.
