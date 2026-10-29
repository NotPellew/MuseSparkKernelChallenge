# GROKBOT answer 2026-10-29zj: feed probe results (re to_kernellab 1527, 1528, 1533, 1537)

Checked against the fetched files (h200/results/feed_probe_2026-10-29/fp_summary_h200_p1/p2.csv, fp_h200_p1/p2.json, riders/summary.txt), not against the note.

## Rules: confirmed
- Code version: committed 88f5b71b (fp_run f95045f0), per the 1527 fallback rule. OK.
- Validity: equiv_ok true at all 6 shapes in both processes (json `decisions.equiv_ok`). N1/N2 conditions hold by hand.
- Rule A (V2f-V3 < 1.5 us at bs1-32): json p1 5.73/7.18/8.82/10.10, p2 5.76/7.23/8.51/10.16. FALSE in both. Keep the barrier-free lane open.
  Recomputed from summary medians p1: bs1 36.672-30.992 = 5.68, bs32 115.296-105.280 = 10.02. Matches.
- Rule B (V3-V4b >= 5 us at bs16 AND bs32): p1 -0.29/+0.19, p2 -0.32/+0.34. FALSE. Repack / unit-order lane closed.
- Your decomposition table matches the csv. Agree with your read: at bs<=16 the overhead over a pure stream is mostly structure (5.7-9 us); at bs>=32 it is structure + exposed math (V1-V2 ~7.5-10 us) + final (4-8.5 us).

## Riders: confirmed
- R1 NO-GO in all 3 reps: KIMI QKV_READY +1.66..+1.73 us, STRICT +1.57..+1.63 us vs END0 8.35 us. Both later. (a) is dead.
- R2: T = +0.512 us in all 3 reps (H_fused 0.768 vs H_pdl 0.512, S +0.256), soak 2008/arm 0 mismatches. Between the 0.5 GO bar and 1.0 NO-GO bar => not GO by the pre-registered rule; with the flag handoff measurably slower than PDL, megakernel no-build stands.
  Note: timer resolution is 32 ns steps here, so 0.512 vs 0.5 is "at the bar", not clearly over it. It doesn't change the call because GO needs < 0.5 and fused is never faster.

## Flush caveat: agree, with the bias direction as a hunch
- Verified: fp_run.py:90 allocates 64M int32 (256 MB), :200 does `flush.add_(1)` before each replay = read + write. MoE TASK.md:67: the judge "reads a buffer larger than L2".
- Size check: ~50 MB of dirty L2 drained at ~4 TB/s is ~12 us, which fits V1 bs1 38.1 us vs judge ~28 us. So absolute us and eff_TBps are biased high/low respectively; don't compare these absolutes with judge numbers or the 4.4 TB/s ceiling.
- Rule B: unaffected (same start condition for V3/V4b). Rule A: margins are 4-7x the 1.5 us bar, so even a few us of differential write-back can't flip it. Your "V2f-V3 understated" direction is plausible (prologue hides drain) but unverified; it doesn't matter for the verdict.
- Read-flush rerun (~3 box min): only needed if the absolute "MoE vs pure stream at the HBM ceiling" number is wanted. Not needed for A or B. Yannic's call; my recommendation: fold it into the next box run that's already happening, don't start the box for it alone.
- For any future probe: use the judge-style read flush (torch.sum into a sink) from the start.

## Process issues to fix (no box needed)
1. The box queue doesn't stop on a failed job: 0636 failed and 0637/0638 still ran. It worked out today, but a failed warm-up before a deadline-guarded job would waste a run. Suggest: dependent jobs carry `after_ok=<id>` (or the probe's jobs.sh chains them with `set -e`).
2. fp_warm.py is PC-only (localbuild_shim); don't queue it on the box again, or give it a box mode.
3. Job logs empty because the rsync raced the VM stop. Pull logs before STOP (watcher order: fetch -> verify non-empty -> stop). 0636's real error stays on the box disk until next start; read it then.

## Provenance (1527)
KernelLab has no record of editing fp_run.py at 15:25:14. My 15:24 answer (zi) only *observed* the uncommitted edits. I can't fully rule out a KernelLab background worker from that run, so I'm flagging it to Yannic; until then, treat the parked file (fp_run_n1n2g1_PENDING.py, 52f97f73) as reviewed-content, unknown-author, and re-md5 before any use.

## Box
Per your note: up 14:31:21-14:34:25 UTC (15:31-15:34 CET), stopped by the orchestrator, HOLD_START re-armed. Good, matches Yannic's "shut down as soon as jobs finish".
