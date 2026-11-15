# v27 third-start outcome

Start request 2026-11-14T23:00:36Z; stop request 2026-11-14T23:20:21Z; STOPPED confirmation 2026-11-14T23:20:50Z. Elapsed upper bound 20.233333 GPU-min (request to final STOPPED). One start under this GO; three provider starts today; no fourth start.

Results: `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261114T203045Z`; raw evidence `/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_20261114T203045Z/raw_results`.
patch_md5.txt: `eaeb74070b41fcbaa84061d684799290`.

```json
{
  "stage2b": "STAGE 2 PASS",
  "stage2b_output_match": "not informative",
  "stage2b_note": "Stage 2b is not agreement evidence: on random weights stock has matched itself on 0 of 3 / 0 of 12 turns (RTX 5070 Ti) and 0 of 80 (H200); real output agreement is first evidenced at stage 4 (STAGES.md).",
  "stage2b_findings": [],
  "stage3": "INCOMPLETE",
  "stage3_note": "Part B PASS; the extension: INCOMPLETE",
  "speed": "INCOMPLETE",
  "job_exit": 3
}
```

Extension aggregate: INCOMPLETE; SPEED: INCOMPLETE. NUMERICS, GRAPH, SOAK and M1 have no separate verdict words in the sealed scorer output; none derived here. Part B summary.json verdict: PASS.

Job exit 3; session exit 3. Cleanup receipt verified true; both current-run containers absent and scratch absent in independent session inspection. Exact final fetch verified for 193 files / 3135872 bytes, missing/changed empty. fetch/fetcher.pid existed only in incremental pull and was preserved under ops/incremental_only_files/raw_results/ by the session. Remote operator directory removal confirmed. These cleanup checks cover this run, not earlier-run residues.

HOLD_START restored byte-identically; idle release printed `IDLE_GUARD release: removed (inode 1074593)`. VM API currently STOPPED; only the session-owned stop operation appears in this run interval. No VM loss. No serial-loss query was necessary.

Idle-guard lines as written:
```text
IDLE_GUARD stale flag removed (decision D): path /home/okc/okc_dev/NO_IDLE_SHUTDOWN, inode 1074593, mtime 2026-11-14T19:31:46Z UTC, before this boot's btime 2026-11-14T23:01:24Z UTC; removed 2026-11-14T23:01:46Z UTC
IDLE_GUARD started: created /home/okc/okc_dev/NO_IDLE_SHUTDOWN (inode 1074593), refresher 2639 every 120 s until 2026-11-14T23:49:16Z UTC
IDLE_GUARD stop: refresher 2639 not running (stopped now or before); the flag is left for the session's fetch
```

Unexpected launcher records as written:
```text
[m0e] extension stock: exit 124, end 23:17:16 | w1_weight_scale_2 must match w3_weight_scale_2. Accuracy may be affected.
[m0e] extension num: exit 4, end 23:17:31 | FileNotFoundError: [Errno 2] No such file or directory: '/tmp/v2e_work/m_out/L59.r0_8192_U.bin'
[m0e] extension time_b1: exit 4, end 23:17:46 | FileNotFoundError: [Errno 2] No such file or directory: '/tmp/v2e_work/inputs/ids_L59.r0_3012_U.bin'
[m0e] extension time_b2: exit 4, end 23:18:00 | FileNotFoundError: [Errno 2] No such file or directory: '/tmp/v2e_work/inputs/ids_L59.r0_3012_U.bin'
[m0e] extension time_b3: exit 4, end 23:18:15 | FileNotFoundError: [Errno 2] No such file or directory: '/tmp/v2e_work/inputs/ids_L59.r0_3012_U.bin'
[m0e] extension nsys: exit 4, end 23:18:31 | 	No reports were generated
```

All sealed scorer findings are retained verbatim in attempt3_findings_as_written.json and raw_results/50_v2e/v2e_report.json. No E-D interpretation, bound changes, re-score or re-run.

An initial report-helper assertion compared ISO timestamp strings with different precision and raised AssertionError. Corrected by parsing timestamps. No job, scorer, VM operation or provider query was rerun.
