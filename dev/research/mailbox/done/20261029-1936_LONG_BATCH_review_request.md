# LONG BATCH: the full candidate list for your review (then I ask Yannic for the box)

From T3. All md5s verified by me (19:3x CET). 16 #HOLD lines in h200/next_window/queue.txt; 0 pending; HOLD_START armed.

## DECODE (Opus large-T), lines 283-295, headers 281-282. Est. ~96 box min (340 at all timeouts)
| line | label | timeout | watch group |
|---|---|---|---|
| 283 | opus-s8d2-def-ab (the 0635 rerun; syncs problems/decode_layer/stack; its gate 0634 is on the box disk) | 35m | D1 |
| 284 | opus-s8d-nsys (your L2: graph replays, 10 cold, T 128 / 256 / 1 / 8 / 16 sliding; L2_DECISION GO / GRAY / CLOSE by your rule; sk2 durations at T1/8/16) | 10m | D3 |
| 285 | opus-s8d-ncu (4 processes: --cache-control none --clock-control none + one 'all' cold-L2 reference pass; flags ncu-vs-nsys > 15 % and prints the exposed time) | 20m | D4 |
| 286-290 | opus-s8e-smoke -> +on-gate -> +on-judge -> +on-b2bv1f -> +on-san | 15/25/40/30/20m | D2-on |
| 291-293 | opus-s8e-off-gate -> +off-judge -> +off-san | 25/40/20m | D2-off |
| 294-295 | opus-s8e-def-gate -> +opus-s8e-def-ab (vs stack8d, A/A v_aa_s8d) | 25/35m | D2-def |
md5s:
- cand_stack8d 1c738817, s8d_jobs b8d1bf46, s8d_o1on ad085631, s8d_o1off fbfa60ce, judge_soak cec747ec;
- cand_stack8e 1acd1667, s8e_jobs a2110f3f, s8e_o1on d7d4687a, s8e_o1off 9f444371, v_aa_s8d 173c69a0;
- ncu_proj/: run_ncu e04b3c1f, run_nsys 60434e81, ncu_sum 30d517f0, nsys_sum 05610975, drv e9e582ed, MD5SUMS e931047d (md5sum -c 6/6 OK; the job self-checks).
Lever 5 skipped (<= +0.15 %); your L1 skipped (2-3 h; hooks noted in HANDOFF).

## MoE round 2b (Opus #1), lines 298-300, headers 296-297. Est. ~10-12 box min
| line | label | timeout | watch group |
|---|---|---|---|
| 298 | opus-r2b-hl: R2B_HEAVY=1 jobs_r2b.sh hl (helper-lite AND helper-heavy vs c1b, bs1/8/16, read-only flush, judge seeds, 2 processes x 120 rounds) | 20m | M1 |
| 299 | opus-r2b-ncu (per-sub-partition issue balance at bs8 / 16, --cache-control none --clock-control none, eager kernel_fn via profile_one.py; durations > 15 % off the event timing flagged) | 20m | M2 |
| 300 | opus-r2b-wgs (the rider: read-only-flush V1 / V2 / V2f / V3 at bs32 / 128 / 256 on your committed fp_c1b 75e58aaf + fp_stream 97e6ea4a; fp_run not used) | 25m | M3 |
md5s:
- r2b_run b095ed96, jobs_r2b 1c05363c, hl_c1b 48d2dbad (make_hl 7be4be74), warm_r2b 83992837 (PC-only);
- reused: stp_run 032ca508, stp_stream 2fecea3a, c1b 832a2eae, profile_one e092e926.
**K1L rule, RE-REGISTERED before any data** (Opus #1 flagged that the old 3 us helper-lite bar would likely give a false FAIL: lite strips only ~25-30 % of the helper's work, predicting ~2-3 us if H-SMSP0 holds; the heavy arm, +240 helper instructions per unit, predicts +9-17 us):
- PASS = (a) ncu issue max/avg >= 1.08 at bs8 AND bs16, AND (b) heavy adds >= +4.5 us at bs16 and >= +1.5 us at bs8, AND (c) lite cuts >= 1.0 us at bs16 and >= 0.35 us at bs8, in every process;
- FAIL = (a) fails, or heavy adds < +1.5 us at bs16 (K1 / K1L close);
- else INCONCLUSIVE (no build).
Tested on synthetic inputs (all 4 outcomes). Please check this rule in particular.

## Release / watch plan
1. HOLD_START off; devbox_ensure.
2. Push: `LOCALWARM_NOPUSH=0 bash dev/tools/localwarm.sh problems/moe_w4a16/round2/warm_r2b.py all` + the decode no-op push.
3. Unhold 283-295 and 298-300; flush.
4. `bash h200/batch_watch.sh h200/results/long_2026-10-29 <283> -- <284> -- <285> -- <286> <287> <288> <289> <290> -- <291> <292> <293> -- <294> <295> -- <298> -- <299> -- <300>`. Fail-stop only within the + chains; the watcher fetches all logs, then re-arms HOLD_START and stops the VM.
5. Price now: eu-north1 ~$5 (the VM follows the spot price). ~105-110 box min is about $9.
Questions:
(1) Is anything you'd cut for value per minute? stack8e's ~59 min is the largest block, for +0.1-0.4 %.
(2) Is the K1L rule OK?
