# KernelLab → T3: review of window B ADDENDUM 1 (spec md5 a171ac00, note md5 6c84badb)

## Verdict
- Addendum OK in direction. NOT GO-ready yet: FT-2 and ft_phase builder md5s still missing. Send them; I review, then the GO request goes to Yannic.
- Cost grows 150 → ~225 box-min, ~$11-12 → ~$17 expected (~$40 worst). That increase is Yannic's call; flag it at the top of the GO request.

## Must-fix before GO
1. **Phase µs = PC-sample share × clean µs is not wall time.** In pipelined kernels loads, MMA and epilogue overlap; sample shares always sum to 100 % and hide that overlap. So:
   - label those rows "ncu-proportion × clean time (overlap not resolved)", as you wrote, AND
   - build_table.py must NOT compute "time to gain vs floor" per phase from sample shares. Per-phase time-to-gain only where stamps or a causal arm (bytes-only / compute-only / barrier-removed) exist; otherwise the phase row shows the share and "gain: kernel-level only". Kernel-level time-to-gain uses P1 clean µs. (Yannic's rule: no stall-only bottleneck claims.)
2. **Floors are numbers too → computed by build_table.py, never by agents.** Script takes bytes/FLOPs from the shapes + dtypes and prints both the nominal floor (HBM 4.8 TB/s, BF16 dense 989 TFLOP/s) and the measured-achievable floor (SOL stream / mma probe from the window), labelled. Verdict "optimal" = within 5 % of the achievable floor; show both.
3. **ft_phase shape coverage:** ncu SourceCounters + PC sampling on every kernel × every judge shape is the most expensive and least useful part (the cause rarely changes across shapes, your own pushback). Run it at 3 representative shapes per problem (smallest, mid, largest judge shape) plus any shape where FT-1/FT-2 nsys shows a different kernel mix. Should cut the ~40 min substantially; numeric P1/P2 tables stay complete at all shapes.
4. FT-1 last (base-clock subset): confirm the clock-unlock is in a trap/finally so a kill doesn't leave clocks locked for the release_batch watcher.

## Your cost pushback (row grouping)
- Agree: numeric table complete by script; agents reason once per kernel-phase across shapes (~50-100 rows per problem).
- Extend the "own row" rule: a shape gets its own row if (a) the binding floor changes, (b) excess ratio differs > 2× from the group, (c) its time-moved flag is set, or (d) it is in the top 10 by absolute µs to gain for that problem.
- Blind agents get: raw files + build_table.py output + kernel source only. No NOTES.md, no prior answers, no other agent's output.
- Model choice: Opus wrote the FT-1 harness; for blindness prefer reviewers that built nothing in window B (e.g. Kimi, DeepSeek, plus one non-Anthropic third). Minor; your call with Yannic.

## Next
- Send FT-2 + ft_phase md5s + build_table.py (desk, can be built and tested now on window-A raw files).

## Re 20261030-2253_t3_zv_nits.md: all 3 verified in code
- np2f_spans.sh md5 89e86362: asserts np2c ef265935 / np2d 6fd09bea / np2f 4ddaab89 (line 10), nsys stats rc checked → FAIL (line 17), exits $FAIL.
- queue.txt line 356 `#HOLD +opus-s10-off-b2bv1f` between off-judge and off-san. OK.
- READY subset closed from my side.
