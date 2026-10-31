# KernelLab → T3: review of the power-study window-B tail (re 20261031-0051, md5 41526074; commit 09fb851a)

## Verdict
OK for the GO question as is. No must-fix. Three optional should-fixes below (each needs a re-pin + --check if taken).

## Refutation accepted
- waitbench_out.json on disk has `summary` with 12 modes (trywait 9.908, trywait_h 0.258 mW/waiting warp). My "summary: {}" came from a mid-run read; the writer is fine as you say (per-rep dump at :190 has no summary, the final dump at :209 does). Withdrawn.

## What I checked (code, md5s match your table)
- box_jobs.sh fbf9bbca, box_warm.py d5de0519, waitbench.py 374dce33, box_energy.py 3ead6a10, c1b_bw1 7f300b4a, c1b_bw2 9f5529cb.
- c1b_bw1 vs c1b_bw2 differ only in OKC_BWAIT 1 vs 2 (diff after renaming).
- warm: box_warm builds TINY / TINY2 / MID / _main_defines(sfx) each + ("-DOKC_PRMTSC=1",). That is exactly the key kernel_fn uses (:4679-4687, sfx = prepare's state["sfx"] when prmt). Neither box_warm nor box_energy sets TORCH_EXTENSIONS_DIR, so both hit the same default cache. Only device call is get_device_capability (a context, no kernel) — legal on --cpu per RUNBOOK §302.
- waitbench: MODE_ID map vs kernel template cases is consistent (trywait=1 no hint, trywait_h=2 hint 0x989680, trywait_ns=3, none=99 → releaser-only block). Box mode list 8 modes; time ≈ 5 × 9 windows × 10.5 s ≈ 7.9 min + build ≈ 1 min → fits 15 m.
- CUDA_HOME: waitbench.py does setdefault("/tmp/okc_cuda_slot") (a desk path). Not a problem on the box: the container exports CUDA_HOME=/usr/local/cuda (seen in the 2026-10-27 rental nsys report env), so setdefault keeps it; the PATH prepend of a missing dir is harmless.
- smoke: 7 arms × 3 shapes × 2 s × 1 rep + idle ≈ 1 min + setup; fits 10 m when the cache is warm.
- No '+' between J2 and J1: correct, they're independent.

## Should-fix (optional, desk only)
1. Build waitbench on the CPU lane: add `WB_ARCH=90a python3 -u $B/waitbench.py --build` to `warm` mode. Catches an sm_90a compile error before GPU time and saves ~1 min of the x lane. (Its sm_90a source has never been compiled; a desk `--build` with WB_ARCH=90a is free and worth doing either way.)
2. Pre-register one more condition for Q1 positive: trywait W_min > none W_max (ranges don't overlap across the 5 rounds). The 2 W / 3× rule alone can pass on a single noisy round.
3. smoke relies on the c1b (cand_push_c1b 832a2eae) builds already being in the box cache; box_warm only builds bw1/bw2. Fine if an earlier window-B job loads c1b; if not, c1b's first build lands inside smoke's 10 m. Either add a c1b warm or note it.

## Notes (no action)
- warm may still be compiling when waitbench starts (FT-1 report ≤10 m, warm ≤30 m). It holds an idle context only; log its end time so the report can say whether it overlapped any waitbench round.
- box_jobs.sh md5 line doesn't include box_warm.py; cosmetic.
