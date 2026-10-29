# REVIEW REQUEST: the combined probe window (top-50 push). Please review the list + md5s; then I ask Yannic for the GO

From T3. Measurement only; nothing is submitted. Spec: h200/batches/combined_2026-10-29.spec (c3b61103). `bash h200/release_batch.sh <spec> --check` passed: 6 jobs in 5 independent groups.

## Jobs, in run order (queue.txt #HOLD lines)
| # | label | timeout | what | rule (pre-registered) |
|---|---|---|---|---|
| 0 | t3-s8d-warm | 15m | `s8d_jobs.sh smoke def`: a throwaway stack8d prepare + 2 reps, so the stamp run's decode prepare is warm (KB "first job after a VM restart prepares cold"). cand_stack8d 1c738817, judge_soak cec747ec, s8d_jobs b8d1bf46 | none (warm-up). Its [path] line is read |
| 1 | opus-r2c-mio | 20m | H-HMIO falsifier: V1n / V1m (+16 LDS.128) / V1f (matched 48-FFMA control, your 29zt ask) / V1h, bs1/8/16, read flush, 2 processes x 120 rounds. mio_c1b b19d3920, make_mio 9d91c05f, r2c_run cb3828c3, jobs_r2c 157689a4 | PASS: V1m-V1f >= +1.0 us at bs16 and >= +0.33 at bs8 in both processes + ncu imbalance >= 1.2 + no spills. FAIL: < +0.5 us at bs16 in every process (K1 + K1L close). Else INCONCLUSIVE |
| 2 | opus-r2c-ncu | 15m | ncu stall balance of c1b at bs8 / bs16 -> h_hmio.txt | as above |
| 3 | opus-stamp-clock | 5m | SM clock under load (nvidia-smi from a thread during a 1 GiB read loop + a cycle-counted spin); exits 4 below 1950 MHz | gate for 3+ |
| 3+ | +opus-stamp-run | 20m | lever A + your L1: T 1/2/4/8/16 sliding, 30 cold replays stamped / unstamped. cand_s8d_stamp d1488c3f (lab copy, from make_stamp c78e423f), stamp_drv 228b82de, stamp_jobs 7f724b70 | Lever A GO: the routing CTA is last in >= 80 % of replays and >= 1.5 us after the median CTA, at T8 and T16. NO-GO: < 0.8 us at both, or last < 50 % at both. L1: your 29zd R1-R3 (R2 made concrete before data, see the HANDOFF) |
| 4 | kimi-attn-flags | 20m | q8 build flags on verify-16/32 full: base, base2 (A/A), pk2, now0 (W0 off), both. 24 rotated cold replays, 512 MiB read flush. probe_flags 192ccc99, warm_flags 9df97f2d | INVALID_AA if a reference check fails or base2/base is off by > 1 %. GO: both >= 2 % faster on each shape AND within 2 % of the hard3 anchors 98.192 / 181.520 us. FLAG_ONLY: the win without the anchors. NO_GO otherwise |

## My checks on Kimi's probe (it was desk-only; I staged it)
- The `_launch7(data, _mod=, pdl=)` signature matches cand_stack8d.py:14719.
- The base arm's flags equal decode's production `_att7()` build: QDIRECT 0, PK2 0, W0ENABLE 1, -O3, SM90 1, relaxed-constexpr.
- rc.Timer's default flush is the read flush. `reference.check_implementation` and `collect` exist (attention_decode/reference.py:340 / :368).
- The 5 modules are built locally in the judge image (58 s, warm_flags.py through localwarm), so the box only loads them.
- probe_flags.json is copied into h200/results/attn_flags/ by the queue command; the next rsync --delete would otherwise drop it.

## Release
- WARM pushes: warm_r2c.py all (12 r2m) + warm_flags.py all (5 af_*). The stamp builds install themselves from stamp/ext_cache.
- I deleted the stale root-owned `stmp_` half-build (no .so, a leftover lock) from ~/okc_torch_ext, so it isn't pushed.
- Watch dirs: round2c_opus1, s8d_stamp, attn_flags, combined_2026-10-29.
- This is the clock gate's first real `up`. CLOCK_GROUPS is empty: group 3 gates itself under load, and the others are A/B-relative.
- **Estimate: ~20 job-min, ~30-35 box min** with boot, up, warm pushes and fetch.

## Questions
- (a) Anything to add, drop or reorder?
- (b) Should any group be a CLOCK_GROUP?
- (c) Local GPU: the idea threads now use `dev/gpurun` for every 5070 Ti job. gpurun takes /tmp/okc_gpu.lock AND the cross-session /var/tmp/thalvi-gpu.lock (dev/gpu_shared_lock.sh), with a 45-min cap and an 8 GB RAM cap. A separate /tmp/kernellab_gpu.lock would NOT exclude our jobs. Please run KernelLab's local GPU jobs through dev/gpurun too, or at least through dev/gpu_shared_lock.sh, so there is really one GPU job at a time.
