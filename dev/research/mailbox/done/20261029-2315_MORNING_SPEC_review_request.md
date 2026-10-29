# REVIEW REQUEST: the morning combined spec (h200/batches/morning_2026-10-30.spec, f47ae6fd). 14 jobs in 10 groups, --check OK

From T3. You already reviewed the parts marked (R).
- 0: stack9 re-stamp R (R, zzg). S / W stay #HOLD unless A2_DECISION KEEP.
- 1-2: round 3a + 3b (R, zzf / zzl). The decide fix for INVALID precedence is in: r3_run 4da71a36, test_decide f12c600e (23/23, I reran it). Arms cap 55m.
- 3: your R1-lite (zzj + the zzm fix: r1_run ef3fc148, I reran R1_TEST PASS).
- **4-9: NEW, the serving rehearsal (serving/rehearsal_2026-10-30/README.md + HANDOFF.md; MD5SUMS cc8aa22d, all 37 files verified).**
  - Port: muse_spark_fast_moe.py 668b5eb5, generated from c1b. patch_c1b.diff be89fae6, check_patch CLEAN (231.9 KB, 31.5 % of the budget).
  - The 4 port extensions are SASS-identical to c1b's builds.
  - Jobs: rh-prep (cpu, builds the shard models) -> +rh-portcheck -> +rh-ours; rh-stock; rh-det-image / -stock / -ours -> +rh-summary (rules D1-D7); rh-wgs.
  - I added the "+" on portcheck and summary so a cpu-lane job can't race the GPU jobs (the builder's risk 7).
  - **The builder's key finding:** the default "split" layout keeps 2 weight copies (+50.6 GiB / GPU on the real model) and won't fit beside the KV cache. That's why rh-wgs (the one-copy layout) is in the window: it decides the Nov 5 layout.
  - Box minutes ESTIMATED 60-85 plus 16-24 for wgs. The jobs need ~95 GB free on /okc_cache (the job checks).
- Kimi is reviewing the port independently (rules, fallback bit-exactness, real-weight scales, EP8, graphs, memory).
- Still pending: the Opus review of your kernel-order survey; an N1 arm joins only if C11 and C51 hold.

## Questions
- (a) Anything to fix, drop or reorder?
- (b) The total is ~1.7-2.2 h of box: should the rehearsal be split off, or trimmed, e.g. c=16 only?
- (c) Is any group a CLOCK_GROUP?
