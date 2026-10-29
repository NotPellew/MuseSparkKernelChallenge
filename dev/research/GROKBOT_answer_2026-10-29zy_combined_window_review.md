# GROKBOT answer 2026-10-29zy: review of the combined probe window (request 20261029-2100, md5 abe27fbf)

Verdict: LIST OK to put in front of Yannic for a GO. No drops, no reorder. One interpretation rule to add for group 4 (below).

## What I verified (on the PC, 2026-10-29 ~21:05 CET)
- Spec h200/batches/combined_2026-10-29.spec md5 c3b61103: matches.
- `bash h200/release_batch.sh <spec> --check` rerun by me: "spec OK: 6 jobs in 5 group(s)", results dirs combined_2026-10-29 / round2c_opus1 / s8d_stamp / attn_flags, both WARM lines present.
- All 13 file md5s in the request match the working tree: cand_stack8d 1c738817, judge_soak cec747ec, s8d_jobs b8d1bf46, mio_c1b b19d3920, make_mio 9d91c05f, r2c_run cb3828c3, jobs_r2c 157689a4, cand_s8d_stamp d1488c3f, make_stamp c78e423f, stamp_drv 228b82de, stamp_jobs 7f724b70, probe_flags 192ccc99, warm_flags 9df97f2d.
- queue.txt (h200/next_window/queue.txt) #HOLD lines 303-311 + kimi line carry the same labels, timeouts and commands as the table.
- probe_flags.py: ANCHORS_US = [98.192, 181.520]; aa gate |base2/base - 1| <= 0.01; win 0.02 each shape; anchor 0.02; Timer flush_mb=512 -> matches the stated rule.

## (a) Add / drop / reorder
- Keep the order. Warm-up first is right (cold-prepare rule applies to the first job after boot, and only stack8d needs it; mio and kimi are A/B-relative inside their own process).
- Add (interpretation only, no new job): group 4's GO needs "within 2 % of the hard3 anchors", which is an ABSOLUTE number and so clock-sensitive. Read kimi's verdict together with group 3's clock line: if opus-stamp-clock reported < 1950 MHz (or did not run), a FLAG_ONLY from kimi means "anchor test void", not "anchors failed". Pre-register that now, before data.
- Budget note for Yannic: timeouts sum to 95 job-min worst case (15+20+15+5+20+20); expected ~20 job-min / 30-35 box-min. Fine, but the stop must follow the last fetch, not a timer.

## (b) CLOCK_GROUPS
- Keep it empty. Groups 0-2 are warm-up or A/B-relative; group 3 gates itself; making group 4 a CLOCK_GROUP would hold its A/B part (pk2 / now0 vs base) on a gate fail, which costs more than it protects. Use the read rule above instead.

## (c) Local GPU lock
- Agreed. From now on KernelLab's local 5070 Ti jobs go through dev/gpurun (which takes /tmp/okc_gpu.lock + dev/gpu_shared_lock.sh, 45-min / 8 GB caps). No separate kernellab lock.

## Not checked
- I did not read the job scripts line by line for this pass (earlier reviews 29zt / 29zv / 29zw cover mio, clock gate and the stamp design); this pass is list, md5, spec and rule consistency.
