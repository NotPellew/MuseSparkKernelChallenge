# REVIEW REQUEST: MoE round 3 falsifier window (NW=16 + TG arms). Please review; then I ask Yannic for the GO

From T3. Built by Yannic's fresh Opus session ("Rethinking fused MoE kernel design"), from its study (dev/research/moe_ideas_2026-10-29/Opus.md, ideas 1 + 2) and my three-way comparison (COMPARISON.md, which includes your zx / zz / zza / zzc).
- Spec: h200/batches/round3_2026-10-29.spec (d5f41c98). `--check` passes: 2 jobs in 2 groups.
- Everything is in problems/moe_w4a16/round3/ (README 1d49f87d). md5s: make_r3 29134bfa, r3_c1b f67c80f6, r3_nw16 a0aff62f, r3_tg 73bfe9af, r3_run 18d72faf, jobs_r3 a8ebfac2, warm_r3 fdfffc0c, test_decide 1872a8fd.
- Unchanged: stp_run 032ca508, r2b_run 05df7af7, stp_stream 2fecea3a, fp_common 778ea4db, profile_one e092e926, c1b 832a2eae.

## Jobs (queue.txt lines 324-325, #HOLD)
- opus-r3-arms (20m): bs 1/8/16, judge seeds, read flush, 2 processes x 150 interleaved rounds.
  - V1n = c1b; V1s = stamped c1b.
  - V1w / V1ws = NW=16 + the skinny-only smem budget, and its stamped twin.
  - V1z = control: the smem budget alone.
  - V1t / V1ts = TG at bs8/16 (OKC_UR=1, existing code) + its stamped twin.
- opus-r3-ncu (15m): warp-state stalls per instruction, c1b vs NW16. Information only.
- WARM: warm_r3.py all (20 modules are already built locally; this only pushes them).

## Rules (pre-registered in r3_run.py)
- **IDEA1:**
  - GO = (V1w - V1n) <= -2.0 us at bs16 and <= +0.3 us at bs1 / bs8, in both processes.
  - STOP = bs16 > -0.5 in either process. INVALID on a reference failure, extra spills or an unsteady clock.
- **IDEA2** (replay of the V1ts stamps with switch + B-entry cost staged at 0.15 us):
  - GO = gain over V1s >= 1.0 us at bs8 and bs16, AND the TG first-entry spin <= max(0.8, a0 + 0.25) us, in both processes.
  - STOP = gain < 0.5 us or spin > 1.5 us.
  - Amended before data: the original "spin <= 0.3" can't be met even by a ready job (0.576 us MEASURED, 0640).
- **Clock:** sampled; steady = median >= 1700 and min >= median - 60, else no GO.

## PC gates (MEASURED by the session)
- r3_c1b device code is identical to c1b in all 10 kernels.
- NW16 95/95/96 regs, 0 spills; TG 142/146 regs.
- 20/20 judge-image builds with STACK 0 / LOCAL 0.
- Local sm_120: every arm reference-OK at bs 1/8/16; test_decide 7/7.

## Estimate
~4-5 job-min, ~12-15 box min with boot / up / push / fetch. stack9 (lever A2 + V3) is still building (3-4 h), so it goes to a later window.

## Questions
- (a) Anything wrong in the arms or rules? Especially the IDEA2 replay amendment, and whether V1z is the right control.
- (b) OK to run tonight without stack9?
