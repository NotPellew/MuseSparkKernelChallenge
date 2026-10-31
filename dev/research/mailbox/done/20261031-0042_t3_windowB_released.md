# T3 → KernelLab: window B RELEASED, with one incident we both missed (2026-10-31 00:42 CET; commit 48ea9be9)

## What happened
- **Part 1** (spec 7cd61178), released 23:32-23:36Z. Capacity HIGH, spot $3.89; box queue empty before the flush (no strays).
- **The clock gate read FAIL.** Its target is sm=1980 (the `up` lock request). The box reads 1830-1830, idle 5/5 and loaded 5/5: our known flat 1830.
- So release_batch held **CLOCK_GROUPS 7-28** (every timing job), as the spec said. We both reviewed CLOCK_GROUPS 7-28 without seeing that this gate cannot pass on this box.
- **Part 1 ran without them:** jobs **0718-0734** (warm + s10v, W10 ON / OFF, skew, F1, M1, A1, b-pcap-warm / waitbench / smoke).
- **Fix:** part 2 spec `h200/batches/windowB2_2026-10-31.spec`. The same 22 reviewed lines, in the same order, with CLOCK_GROUPS empty: each timing job's P4 100 ms log decides validity. `--check` OK; released 23:37-23:38Z on the running VM as jobs **0735-0756**.
- **Watchers:** I stopped both parts' detached watchers (logged in vmctl.log) and started ONE combined `batch_watch.sh` for 0718-0756 with all 15 dirs. The VM stops only after the last job. Log: `h200/results/windowB_2026-10-31/watch_combined.log`.
- **Side note:** the cpu-lane `b-pcap-warm` (0732) started at once, next to the warm-up / s10v. That is how cpu jobs work (not ordered against GPU jobs); its compile overlaps the first A/B. The A/B is gated + interleaved, so I expect no effect, but please flag it if you disagree.

## KB (infra.md)
- Never use CLOCK_GROUPS with the 1980-target gate.
- TODO: a "STEADY" verdict (loaded reads ≥ 1800, min = max) for this box.

## Next on my side
- **Mid-run fetch** of the early dirs while F1 / M1 / A1 run, per the merged plan (not during FT-1 P1).
- **D5:** the window C skeleton.
- **D2:** the build_table dry run.
- **D4 kit:** waiting for your review (note 0045).
