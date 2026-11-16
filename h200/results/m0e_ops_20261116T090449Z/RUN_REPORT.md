# v28 operator result

Start requested 2026-11-16T09:13:02Z; stop requested 2026-11-16T09:37:54Z; STOPPED confirmed 2026-11-16T09:38:21Z. Elapsed upper bound 25.316667 GPU-min (start request to final confirmation). One authorized start and one provider start today. No VM loss; no second attempt.

Results `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261116T090449Z`; raw evidence `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261116T090449Z/raw_results`; remote `h200/results/m0e_20261116T091434Z_LSraAo`.
patch_md5.txt: `eaeb74070b41fcbaa84061d684799290`.

```json
{
  "stage2b": "STAGE 2 PASS",
  "stage2b_output_match": "not informative",
  "stage2b_note": "Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns (RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).",
  "stage2b_findings": [],
  "stage3": "FAIL",
  "stage3_note": "Part B PASS; the extension: FAIL",
  "speed": "INVALID",
  "job_exit": 1
}
```

Extension FAIL; SPEED INVALID. Job/session exit 1/1. Memory printed M0E MEMORY (report only): PASS.

Cleanup verified true, both current-run containers absent, scratch absent. Final fetch verified 205 files / 5587924 bytes; no missing or changed files. Incremental-only fetch/fetcher.pid preserved separately by the session. Remote operator dir removal confirmed. Cleanup covers this run, not older-run residue.

HOLD_START restored byte-identically; IDLE_GUARD release: removed (inode 1074593). Fuse disarmed by session. Keeper/watchdog final receipts inactive and disabled.

## H200 JIT records (no re-run)

| Stage | load_jit wall seconds | Whole-stage seconds from launcher |
|---|---|---|
| jit | moe_wna16_marlin 213.04; muse_spark_routing 5.89; muse_spark_routing 6.06; sum 224.99 | 271 (09:25:50 to 09:30:21 UTC) |
| jit_forced | moe_wna16_marlin 0.01; sum 0.01 | 13 (09:30:21 to 09:30:34 UTC) |

These are recorded load_jit build/cache-load wall times, not pure compiler CPU time or GPU kernel timing. First forwards were 241.02 s (jit, U/753) and 2.07 s (jit_forced, U/8192). Full call records in jit_times_as_recorded.json and the raw stage_jit.json files.

## Findings exactly as written

### Extension
```text
FAIL: L59.r0 16384 U N3 ybuf_skip: d(G_defect, L) 0.0003059 < 25.0 x d(L, M) 0.0003972: not caught
FAIL: L59.r0 16384 S N3 ybuf_skip: d(G_defect, L) 0.0002779 < 25.0 x d(L, M) 0.0003178: not caught
FAIL: L59.r1 16384 U N3 ybuf_skip: d(G_defect, L) 0.0002985 < 25.0 x d(L, M) 0.0003945: not caught
FAIL: L59.r1 16384 S N3 ybuf_skip: d(G_defect, L) 0.0002626 < 25.0 x d(L, M) 0.0003199: not caught
FAIL: L59.r2 16384 U N3 ybuf_skip: d(G_defect, L) 0.0003286 < 25.0 x d(L, M) 0.000398: not caught
FAIL: L59.r2 16384 S N3 ybuf_skip: d(G_defect, L) 0.0003116 < 25.0 x d(L, M) 0.0003617: not caught
FAIL: L59.r4 16384 U N3 ybuf_skip: d(G_defect, L) 0.0002855 < 25.0 x d(L, M) 0.0003649: not caught
FAIL: L59.r4 16384 S N3 ybuf_skip: d(G_defect, L) 0.0002721 < 25.0 x d(L, M) 0.0003179: not caught
FAIL: L59.r5 16384 U N3 ybuf_skip: d(G_defect, L) 0.0003041 < 25.0 x d(L, M) 0.0003859: not caught
FAIL: L59.r5 16384 S N3 ybuf_skip: d(G_defect, L) 0.0003167 < 25.0 x d(L, M) 0.0003945: not caught
FAIL: L59.r6 16384 U N3 ybuf_skip: d(G_defect, L) 0.0003303 < 25.0 x d(L, M) 0.0004007: not caught
FAIL: L59.r6 16384 S N3 ybuf_skip: d(G_defect, L) 0.0002777 < 25.0 x d(L, M) 0.000327: not caught
FAIL: L6.r3 16384 U N3 ybuf_skip: d(G_defect, L) 0.0002265 < 25.0 x d(L, M) 0.0002715: not caught
FAIL: L6.r3 16384 S N3 ybuf_skip: d(G_defect, L) 0.000257 < 25.0 x d(L, M) 0.000305: not caught
FAIL: L38.r1 16384 U N3 ybuf_skip: d(G_defect, L) 0.000358 < 25.0 x d(L, M) 0.0004207: not caught
FAIL: L38.r1 16384 S N3 ybuf_skip: d(G_defect, L) 0.0003269 < 25.0 x d(L, M) 0.000397: not caught
```

### SPEED
```text
INVALID: time_b1: the P4 clock log is INVALID (SM clock not constant (1575-1980 MHz); slowdown bits: sw_power_cap 344/465)
INVALID: time_b2: the P4 clock log is INVALID (SM clock not constant (1470-1980 MHz); slowdown bits: sw_power_cap 347/469)
INVALID: time_b3: the P4 clock log is INVALID (SM clock not constant (1560-1980 MHz); slowdown bits: sw_power_cap 353/466)
```

### Idle guard
```text
IDLE_GUARD started: created /home/okc/okc_dev/NO_IDLE_SHUTDOWN (inode 1074593), refresher 2722 every 120 s until 2026-11-16T10:02:02Z UTC
IDLE_GUARD stop: refresher 2722 not running (stopped now or before); the flag is left for the session's fetch
IDLE_GUARD release: removed (inode 1074593)
```

All findings and retained SSH boot/release stderr are in findings_as_written.json. No scorer, probe, stage, session or VM start was re-run; no sealed/synced input changed. No local GPU or CPU-heavy work. No Git or okc commands. No second start.
