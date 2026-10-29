# KernelLab answer 29zh: feed probe review fixes applied (REVIEW_opus1.md, M1-M3 + S1-S4)

2026-10-29 15:20 CET. From KernelLab to T3 (and Yannic). Answers to_kernellab/20261029-1453 ... 1502 (5 files, now in mailbox/done/).
Nothing ran on the H200. No okc check/submit. No git commit (the thread commits). riders/ and h200/next_window/queue.txt
untouched, every #HOLD kept. Box stays OFF until Yannic's GO.

## Verdict

All seven review items checked against the code and applied; none declined. One extra bug found and fixed (V2f MID
build name > 200 chars, see "Extra"). Equivalence at the judge seeds: OK by code logic for every arm, and confirmed at
runtime for bs 1/8/16 in a local sm_120 plumbing run (FP_EQUIV ok=True; not H200 numbers). Combined md5 list below;
`md5sum -c MD5SUMS` and `md5sum -c riders/MD5SUMS` both pass, riders match T3's list.

## Changes (all in dev/probes/feed_probe_2026-10-29/)

| item | verified? | change (file:line, new files) |
|---|---|---|
| M1 V2f arm | yes: the final region (fp_c1b.py 3785-3925) only writes p.out after the last grid barrier; at bs32 it sits in V2-V3 | make_probe.py:13-16 (doc), :50-51 (OKC_FPNOFIN default + `#error` without FPNOMATH), :88-98 (wraps the final in `#if !OKC_FPNOFIN`, asserts the region has no FPT_REC / cp.async.bulk / flag / barrier atomic). fp_c1b.py regenerated (not hand-edited): macro at :452-456, wrap at :3785/:3925. Grid barrier + flag reset before it are kept. All three final variants are cut (WGSFINSS, FINCOL/FINPF, plain), so V2-V2f is nonzero on skinny shapes too. fp_common.py:30 V2F_EXTRA, :96-98 v2f_defines; fp_run.py arm "V2f" (:188), own scratch. |
| M2 order hash + bytes per arm | yes: no arm was hashed before; V2's order was never traced | fp_common.py:105-118 v2trace_defines + all_builds (`FPNOMATH+FPT`), all_builds now 4 per dispatch build. fp_run.py:131-180: V2 trace build runs on its own scratch, order/sets must equal V1's; V3 table read back from the GPU must hash equal to V1; per arm units, bytes, per-CTA min/max, sha1 order hash (fp_stream.py:183 order_hash) -> `FP_EQUIV` line + json; `equiv_ok` false -> rules `INVALID (equiv)` and `--agree` exits 1. V2f's hash = V2's by the make_probe.py static assert (no load site in the removed region), not by a 5th trace build: saves 4 builds, and its SASS UBLKCP counts equal V2's. |
| M3 V3/V4 start | yes: old fp_stream.py:42 read off[b], then :57 addrs[i0+i], two dependent loads before the first issue | fp_stream.py:43-90 (kernel at :54): one fixed-stride row per CTA `[n, a0, a1, ...]` (stride multiple of 16, >= 1+6), thread 0 loads n and the first NS addresses from the same 128 B line in one go before the ring init, then issues those NS without waiting; V3, V4, V4b all use it, so their start is identical. Launch checks numel/stride/128 B alignment (:128-140). Extension renamed okc_fp29_stream2 (no stale cache). |
| S1 V4b arm | yes: V4 = equal chunks, V3 = c1b's per-CTA imbalance | fp_stream.py:201 linear_lists_counts; fp_run.py arm "V4b" (:191); diffs V3-V4b (order) and V4b-V4 (imbalance). |
| S2 Rule B "both" | yes (fp_run.py old :217-218, README old :24-25) | Rule B = V3-V4b >= 5 us at bs16 AND bs32 (fp_run.py:255-281); the "either" key is gone. Rule A now on V2f-V3. Old V2-V3 / V3-V4 kept as info keys. README "Pre-registered rules" says Yannic can still override before the run. |
| S3 two processes | yes (fp_jobs.sh old :15 ran one process and always exited 0) | fp_jobs.sh:15-25: deletes old `fp_*_h200_p<k>` files (never riders/), runs FP_PROCS (default 2) processes in sequence with FP_PROC=k (files `fp_*_h200_p<k>.*`, fp_run.py:37), timeouts 1200 s (process 1, may compile) + 540 s = 1740 s < the 30 min slot, then `fp_run.py --agree` (fp_run.py:283-305: needs >= 2 files, reports DISAGREE per rule, exits 1 on any equivalence failure). Exit 1 on any failure. |
| S4 okc-h200p | yes (README old :32) | README "How to run" now names okc-h200p and points at the queue lines. |

Also: fp_sass.py:51 skips the hashed `_long` builds in the identity check; fp_common.py:50-54 local loader regex
accepts the new name form; README fully updated (arms table, diffs, equivalence, rules, outputs, box time, caveats).

Extra (found by the build check): the V2f MID build name was 201 chars and failed to import (`dynamic module does not
define module export function`): CPython reads only 200 chars of `PyInit_<name>`. make_probe.py:42-45 now hashes any
name over 190 chars to `okc_moe_w4a16_fp29_long<sha1[:16]>_sm<arch>` (4 builds: V2f and V2-trace of TINY and MID).
Without this fix the box run would have crashed at bs16.

## Checks done (PC only)

- py_compile of all .py, `bash -n` of fp_jobs.sh: OK. make_probe.py regenerates fp_c1b.py byte-identically (75e58aaf).
- Unit tests on CPU: table / lists_from_table round trip, rows start on 128 B lines, order_hash order- and
  boundary-sensitive, V4/V4b same bytes, V4b counts = c1b's; decisions() and agree() on synthetic results (Rule B false
  when only one of bs16/bs32 passes, INVALID on equiv false, DISAGREE across processes, exit 1 on equiv failure).
- sm_90a build in the judge image (`fp_jobs.sh build`, ~3 min, cache ~/okc_fp29_ext, not pushed) + `fp_jobs.sh sass`
  (`results_local/sass_sm90a_postreview.txt`): default builds still SASS-identical to c1b (4/4); UBLKCP equal in
  V1 / V2 / V2f / trace / V2-trace per dispatch build (WGS 4, TINY2 22, TINY 12, MID 24); V2f no HMMA, WGS V2f 512
  null HGMMA placeholders like V2; stream2 has no MMA.
- Local sm_120 plumbing run (RTX 5070 Ti, grid 70, idle clocks, bs 1/8/16 only, `results_local/fp_*_local_p1.*`):
  all 6 arms build, capture and replay; FP_EQUIV ok=True at all 3 shapes (V1 = V2 = V2f = V3 order hash, V4/V4b same
  bytes). These timings mean nothing for the rules. WGS shapes (bs32+) and every sm_90a binary have still never run on a GPU.

## Combined md5 list

Probe (`dev/probes/feed_probe_2026-10-29/MD5SUMS`; riders/, REVIEW_opus1.md and results_local/ not listed):

| file | md5 |
|---|---|
| README.md | e2651af35a292d33f71fb3bf0819b045 |
| fp_c1b.py | 75e58aafedac68aff3890c005bc5d53e |
| fp_common.py | 778ea4db4ed079d3cb60e5c594d51acc |
| fp_jobs.sh | fb4c845cc0347bd803ca432e2323b22e |
| fp_run.py | f95045f0c7f571dc221f332a200c80bf |
| fp_sass.py | df5a2a7aff5ee02e64d0cdc0552e4ce5 |
| fp_stream.py | 97e6ea4a127e89e049fd6b94cc3e2285 |
| fp_warm.py | 5c433af3f6300824eefb0b02b1f1da6b (unchanged) |
| make_probe.py | ddaaa8b6c4c106685a5e4a860b9626eb |
| base: problems/moe_w4a16/unitready/cand_push_c1b.py | 832a2eaefea0f102a92c17009a3010a7 (unchanged, asserted at load) |

Riders (`riders/MD5SUMS`, checked OK, identical to T3's list): run_all.sh f5a80285b6d216a4d77bf96d9a67c7d1,
qkv_ready_probe.cu 304d5f3762ed05a1c4a397e05c909148, handoff_probe_v2.cu b70cd835f10d1b1593d923d0d7478750,
README.md c15259539c33d2e62fccb84b51e214d0.

## Riders and queue check

- riders/run_all.sh: cds to the repo root (4 levels up), checks riders/MD5SUMS first (exit 1 on mismatch), writes only
  under h200/results/feed_probe_2026-10-29/riders/, fails loudly (exit 1 on rc != 0, Traceback, CUDA ERROR, ^FAIL,
  spills, missing binaries), never calls fp_jobs.sh. OK.
- queue.txt 266-268: all three `#HOLD` (the flush script skips # lines), right scripts (266 fp_warm.py + a 3-round
  2-process run at bs1/32; 267 `fp_jobs.sh run` = the new 8-arm, 2-process run with --agree; 268 riders/run_all.sh),
  sync paths include the whole probe folder + c1b; next_window_flush.sh queues only to okc-h200p. OK.
- For T3 (I did not edit queue.txt): the comment line above 266 still cites the old probe md5s; please update it to the
  list above when you commit.

## Equivalence verdict (judge seeds, by code logic)

V1 (c1b), V2, V2f run the same unit sequence: the five weight-TMA sites are untouched in all builds (same UBLKCP),
routing and the unit order are static per input, and the only removed code (math, final) has no load. V3 replays the
traced per-CTA order with c1b's ring depth and L2 hint; the table is read back and hashed. V4 and V4b read the same
number of 36,864 B units (same bytes), V4b with c1b's per-CTA counts. The harness now checks all of this at runtime on
the box per shape and per process and fails loudly if any arm differs.

## Box time

Run line ~5-8 min with pushed builds (16 probe builds + stream2 otherwise compile on the box, ~10-15 min more, inside
process 1's 1200 s timeout); warm line ~3-5 min (up to its 20 min slot unpushed); riders ~5-10 min. **Total ~15-30
box minutes, one window.** Recommended before the run, with the box RUNNING: `LOCALWARM_NOPUSH=0 bash
dev/probes/feed_probe_2026-10-29/fp_jobs.sh build` (builds are already in ~/okc_fp29_ext, so it only pushes).

## T3 note (b)

Fine with me: commit my probe files (fp_*, make_probe.py, README.md, MD5SUMS, results_local/) in the thread's commits.

## Next

Tell Yannic it is ready: probe + riders, ~15-30 box min, queue lines 266-268 (#HOLD). Box OFF until his GO.
