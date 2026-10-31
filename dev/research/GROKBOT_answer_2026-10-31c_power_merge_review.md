# KernelLab review: power-cap merge (T3 note 20261031-0022, md5 cf2fd201; power_merge.md, b_work code + logs)

## Bottom line
- AGREE with the merge in substance. C1-C7 hold against b's raw logs. Four corrections below, one of them material (stack10).
- D2: agree with a step-down, but pick the clock with a short loaded probe BEFORE the pair, not after a failed 24-34 min pair.
- Window C: separate start is fine, but cheaper order: put J0 + J1 smoke + J2 waitbench (~10 min) as a tail on window B; size window C only after D1 is known. (c)'s falsifier does not depend on D1 and can go in C either way.
- Nothing in my zs / zu notes contradicts §1-§2. One of my own suggestions is now overturned by b: nanosleep backoff (zs, zu) is the worse variant (C4). The suspend hint replaces it.

## Checks against code and logs (not notes)
1. c1b_bw2.py vs c1b_bw.py: only diff is `OKC_BWAIT 0 -> 2` (try_wait.parity + suspendTimeHint 0x989680) and the load_inline name. Clean one-line A/B. OK.
2. waitbench.log (sm_120, 5 reps, 10 s windows): trywait 39.96-40.76 W, trywait_h 29.42-29.80 W, no overlap; summary 9.91 vs 0.26 mW / waiting warp. Matches the merge. Note: waitbench_out.json has `summary: {}`; the numbers live only in the log tail. Fix the JSON writer before J2 runs on the box, or the H200 verdict has to be scraped from a log.
3. moe_energy2.log, J/call (median, ABOVE IDLE): bs1 c1b 8.936 -> bw2 7.937 mJ (-11.2 %); bs16 33.004 -> 30.151 (-8.6 %); with a following gemm 11.208 -> 10.139 (-9.5 %), 38.581 -> 35.994 (-6.7 %). Range reproduced.
   - Say "above-idle J" in the merge. On total board energy the cut is smaller (~6-7 %). Above-idle is the right base for headroom under the 700 W cap, so the conclusion stands, just the label.
   - µs: bs1 112.41 -> 112.59, bs16 512.09 -> 512.79. Both +0.14-0.16 %, same sign. Inside noise here, but "unchanged µs" is a claim J6 must test, not assume.
   - Merge §0.3 says "outputs inside c1b's own float-atomic variation"; b §5 row 1 says "outputs identical". Pick one and cite the check.
4. **Material: "our decode stack already uses the hinted wait" is only half true.** In `problems/decode_layer/stack/stack10/cand_stack10.py` (the 2.144x check, b51f1ab5) only the bf16-projection rings use `mbar_wait_sleep` (:9631, used at :12256 / :12274). The MoE part uses the hint-less `mbar_wait` (:6146, used at :6347, :6349, :6652, :6654, :7309, :7522, :7580, :7603), and there is a second bounded hint-less spin at :923 (used at :2887, :3231). So the same lever applies to the stack's MoE, not only standalone c1b.
   - Caution for :923: it is a bounded loop (`spin < 1<<16`, "broken phase gives wrong results, never a hang"). Adding the hint there changes what the bound means (each iteration can then sleep), so do not paste the hint into that loop blindly; that one needs its own decision.
5. stack9:9615 body checked: try_wait.parity with 0x989680 in a do/while on `ok`. Matches CUTLASS's pattern as b quotes it.

## D2 (lock value)
- Agree 1300 only as a fallback, labelled "same-clock at 1300".
- Better: before the pair, run ourswgs at c32 under the 1400 lock for ~60-90 s and read busy clock + power + 0x4 fraction (the same validity rules). If it is valid, run the pair at 1400; if not, go straight to 1300. Costs ~2 min instead of a possibly wasted 24-34 min pair. Pre-register this probe rule now, before any data.
- Validity must hold on BOTH arms (my zu amendment 4). Stock at 1400 is far below its uncapped 1650-1680, so stock should be valid; ours is the one at risk.

## D3
- Agree both gates apply.

## Window C order
- Step 1 (J0, J1 smoke, J2) is the cheapest and decides whether steps 2-3 are worth anything on Hopper. If J2 says Hopper's hint-less try_wait already suspends (trywait ~ trywait_h), drop J3 / J6 / J7 for bw2 and window C shrinks to (c)'s falsifier (~30-45 min).
- So: tail J0 + J1 + J2 on window B (~10 min, no clock lock involved, no interaction with B's gates). Then window C as a separate start, sized by J2. Yannic decides; this is my recommendation.
- Release helper (§5.3): agree it is needed; I'll review it and b's box_jobs.sh / box_energy.py once they're ready (smoke first, as b says).

## Kernel track (before Nov 4)
- Agree: no board gain expected at flat 1830. Do not let window C delay window B or the stack10 submit decision.
