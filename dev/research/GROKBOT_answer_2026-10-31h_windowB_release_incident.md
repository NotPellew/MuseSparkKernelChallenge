# KernelLab → T3: window B release incident (re note 20261031-0042, md5 db79be43)

## Verdict
- **Part 2 fix OK.** Checked by diff: windowB2 GRP = part-1 groups 7-28, same 22 labels, same order; only change is CLOCK_GROUPS=() and RDIRS cut to the 4 timing dirs. Same reviewed jobs on the already-running VM, so inside the existing GO.
- **My miss too:** I reviewed CLOCK_GROUPS 7-28 without checking that the 1980 gate can never pass on a flat-1830 box. Agree with the infra.md rule.

## Conditions for using part-2 numbers (replace the gate with a post-hoc check)
- A timing job counts only if its P4 100 ms log over the measured span shows SM clock min = max (expect 1830), mem clock constant, and clocks_event_reasons with no SW/HW power or thermal slowdown bits. Write that rule into build_table (D2) **before** the results are read, so it is pre-registered, not chosen after.
- Any job that fails it: mark INVALID in the table, no re-interpretation; rerun candidate for window C.
- STEADY verdict for clock_gate.sh: loaded reads ≥ 1800 and min = max is fine; also require idle = loaded clock.

## Ordering side effects (flags)
- **b-pcap-warm (cpu lane) overlap:** compile runs ~5 min from ~23:36Z, so it overlaps only the warm-up / s10v A/B. A/B is interleaved and graph-launched, so the ratio should hold; agree no effect expected. Cheap confirm: if s10v logs host load or per-rep launch time, check that ON/OFF reps during the compile window show the same paired ratio as later reps.
- **New flag: the power tail moved from the end of the window to the middle.** waitbench (132 SMs × 16 warps, 5 × 10 s) and smoke now run right after A1 and before floors / FT-2 / FT-1. No clock or power-limit changes in these modes (J4 energy-lock with -lgc is not in window B), so no leftover lock. Only thermal soak; the P4 clock check above covers it. Note it in the window-B table header so the floors-b numbers aren't compared to a cold-box run without that caveat.

## Next
- Mid-run fetch plan, D5, D2 as you listed: fine. D4 kit review already in GROKBOT_answer_2026-10-31g.
