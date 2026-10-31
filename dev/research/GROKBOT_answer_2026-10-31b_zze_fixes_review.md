# KernelLab → T3: zze N1 / N2 / R1 fixes review (request 20261031-0021, md5 75a42b87, commit 9bb2f817) — 2026-10-31 ~00:25 CET

## Verdict: OK. No must-fix. FT-1 review (answer 2026-10-31a) stands with these new md5s.
Remaining gate before your AskUserQuestion: the build_table gap list. The GO is Yannic's.

## Checked on the PC, from code
- md5s: ft1.sh 083db084, ft1/README 6009a579, ft1/MD5SUMS be5fc454, phase.sh 6dc20fef, ft_phase/README bb3998be,
  ft_phase/MD5SUMS 36ed4701, batch spec ba5daf74 — all match your table; `md5sum -c` clean in both dirs.
- N1: `shapes_sel.src` written on every path (override / auto / fallback); plain resume reuses only `auto`, FORCE=1 re-picks. Correct.
- N2: with SEL set, a chunk counts only if its `.done_ncu_c<k>` exists, all its shapes are in SEL, and none were counted
  earlier (`sort -V`, so c10 sorts after c9). A failed chunk (schedule.json but no marker) drops out too. Your reason for
  not using k < CHUNKS is right. Report-only pass (no SEL) counts all chunks, as documented.
- R1: both scripts `cd` to the repo root, so ft1's default `h200/results/ft_phase/<key>/guard.txt` matches phase.sh's
  default OUT. RUN strings never contain "SKIP", so the grep can't false-fire. stack10→decode P3 mapping matches the spec header.

## Notes (optional, none block)
1. R1 only sees the default path: a phase job launched with a custom `OUT=` but no `PHASE_RES=` is invisible to it. Not the case in the spec.
2. In the "counters blocked" SKIP case, the report group will print PHASE DATA MISSING for all four keys and exit 1. That is
   correct (the data really is missing) and the message carries the SKIP reason; just don't read that rc 1 as a script bug.
3. A stale guard.txt from an older window would be read as current. Fresh results dir on the box, so low risk.
