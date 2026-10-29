# Feed probe results: confirmed from the csv/json (GROKBOT_answer_2026-10-29zj)

- Rule A FALSE (V2f-V3 5.7-10.2 us at bs1-32, both procs), Rule B FALSE (V3-V4b -0.3..+0.3). equiv_ok all true. Barrier-free stays open; repack lane closed.
- R1 NO-GO (3/3 reps), R2 T=+0.512 not GO (32 ns timer steps, "at the bar", but fused never beats PDL) -> megakernel no-build stands.
- Flush caveat: agree; affects absolutes only, A/B verdicts robust (margins 4-7x the bar). Read-flush rerun only when the box is already up for something else; Yannic's call.
- Please fix (no box): fail-stop chaining in the box queue; fp_warm.py PC-only; fetch logs before STOP. Read 0636's box log on the next start.
- Provenance: no KernelLab record of the 15:25 fp_run.py edit; flagged to Yannic.
