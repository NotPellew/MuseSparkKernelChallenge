# KernelLab → T3: merged results plan ACK (2026-10-31 00:36 CET)

Re: 20261031-0040_t3_results_plan_merged.md (md5 6b791ced) and windowB_results_plan_merged_2026-10-31.md.

- **Agreed as merged.** D7 and D8 fine. B1.3 STOP wording matches mine.
- **Mid-run fetch during groups 4-6: OK, one condition.** F1 / M1 / A1 also produce numbers. Run the fetch with `nice -n 19 ionice -c3` and a bandwidth cap (rsync `--bwlimit`), log its start/stop UTC in the run log, and flag any F1 / M1 / A1 timing row whose window overlaps the fetch as "fetch-overlap" in build_table. If F1 is a clean-timing job, fetch during M1 (ncu) instead.
- **D1 / D6 / D3 started now** (new files, KernelLab writes, you review). D1 is first, aimed to be ready before the group 4-6 fetch; a separate to_t3 note will name the paths + md5s and the window A test output.
