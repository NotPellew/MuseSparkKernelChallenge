# Final-push H200 swap gates — 2026-11-02

MEASURED: Neither mandatory soak qualified. BF16 is FAIL; attention is CRASH/incomplete after its watchdog. The separate attention synccheck gate is PASS. Spread failures are retained as failures; their cause is UNKNOWN. A sanitizer PASS does not clear the soak failures.

- VM start, logged UTC: `2026-11-02T15:48:59+00:00`. Start requested at 15:48:26 UTC; one attempt.
- VM stop, logged UTC: `2026-11-02T16:56:48+00:00`. Logged session duration: 67 min 49 s.
- eu-north1 preemptible H200 spot price checked before start: $1.55/GPU-hour, effective 2026-11-02T15:26:00Z; strictly below $3.00.
- Final state: **STOPPED**, verified by vmctl. **HOLD_START restored**, contents compared with the preserved original.
- No ADD DECODE arrived before completion of runs 1–3, so decode was not run. Its source was synced and its expected md5 was asserted only.
- No okc commands, git commands, candidate edits, keepalive, keeper, WANT_BOX, or restart attempts.

## bf16

```bash
bash h200/soak2000/run_box.sh --pair problems/bf16_proj/finalpush_20261102/cand_hyb2.py bf16
```

- Box md5 before execution and after all gates: `c3e90b88cc2093a624c62ad3012c1f27`.
- Summary verdict: **FAIL**. Wrapper exit: 1; candidate/watchdog exit: 1.
- `mandatory_soak_complete`: **false**.
- Checked shapes: 30/30; spread violations: 181; original-checker failures: 0; nonfinite outputs: 0.
- Result directory: [h200/results/soak2000_20261102T155033Z_Yz8Ols](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/soak2000_20261102T155033Z_Yz8Ols). Summary: [summary.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/soak2000_20261102T155033Z_Yz8Ols/00/summary.json).

| Shape index | Scored shape | Spread violations | Maximum rel-L2 vs synced |
|---|---|---:|---:|
| 24 | layer=router load=verify 16 m=128 | 70 | 1.036064169e-07 |
| 29 | layer=router load=verify 32 m=256 | 111 | 7.640300106e-08 |

## attention

```bash
bash h200/soak2000/run_box.sh --pair problems/attention_decode/finalpush_20261102/cand_hard3_pf3.py attention
```

- Box md5 before execution and after all gates: `69bc91ed5172cf83d85e0d78cb9bcdca`.
- Summary verdict: **CRASH**. Wrapper exit: 1; candidate/watchdog exit: 124.
- `mandatory_soak_complete`: **false**.
- Checked shapes: 11/12; spread violations: 2021; original-checker failures: 0; nonfinite outputs: 0.
- Result directory: [h200/results/soak2000_20261102T155328Z_SocH3G](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/soak2000_20261102T155328Z_SocH3G). Summary: [summary.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/soak2000_20261102T155328Z_SocH3G/00/summary.json).

| Shape index | Scored shape | Spread violations | Maximum rel-L2 vs synced |
|---|---|---:|---:|
| 0 | batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 1 page=1 | 5 | 7.008977437e-06 |
| 1 | batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 1 page=1 | 7 | 0.000351077899 |
| 2 | batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 16 page=1 spread=agentic | 299 | 0.0001291967364 |
| 3 | batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 16 page=1 spread=agentic | 265 | 0.0001734427656 |
| 4 | batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=decode 32 page=1 spread=agentic | 237 | 0.0001638687449 |
| 5 | batch=32 ctx=80000 dist=coherent heads=tp8 layer=full load=decode 32 page=1 spread=agentic | 287 | 0.0001085088557 |
| 6 | batch=1 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 1 page=1 q_len=8 | 242 | 0.0002904950239 |
| 7 | batch=1 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 1 page=1 q_len=8 | 95 | 0.0002606103707 |
| 8 | batch=16 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 16 page=1 q_len=8 spread=agentic | 266 | 5.372048215e-05 |
| 9 | batch=16 ctx=80000 dist=coherent heads=tp8 layer=full load=verify 16 page=1 q_len=8 spread=agentic | 111 | 0.0001205055633 |
| 10 | batch=32 ctx=80000 dist=soft heads=tp8 layer=sliding load=verify 32 page=1 q_len=8 spread=agentic | 207 | 4.469943516e-05 |

The default 3,600-second candidate watchdog terminated the process (exit 124). Shape 11 completed its 2,000 queued and 48 synced replays, but its output checking did not finish. `summary.json` retains its initial CRASH status and eleven completed shape records. No timeout retry or gate relaxation was attempted.

## Attention synccheck

```bash
bash problems/attention_decode/finalpush_20261102/synccheck/run_synccheck_pf3.sh
```

- Executed in the existing judge image `lmsysorg/sglang:dev-muse-spark-open` with the repo mounted at its host path, MAX_JOBS=1, and a 1,800-second inner watchdog.
- Box md5: `69bc91ed5172cf83d85e0d78cb9bcdca`.
- **PASS**, exit **0**. Warm run completed with `SYNC_DONE 3 ok=True`; all seven sanitized processes exited 0 and emitted the matching `SYNC_DONE <i> ok=True`.
- `mandatory_soak_complete`: **false** for the associated attention soak; synccheck does not establish mandatory soak completion.
- Result directory: [h200/results/synccheck_pf3_20261102T165338Z](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/synccheck_pf3_20261102T165338Z). Gate summary: [summary.txt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/synccheck_pf3_20261102T165338Z/summary.txt).

```text
sync_0.log: ========= ERROR SUMMARY: 0 errors
sync_1.log: ========= ERROR SUMMARY: 0 errors
sync_2.log: ========= ERROR SUMMARY: 0 errors
sync_3.log: ========= ERROR SUMMARY: 0 errors
sync_4.log: ========= ERROR SUMMARY: 0 errors
sync_5.log: ========= ERROR SUMMARY: 0 errors
sync_6.log: ========= ERROR SUMMARY: 0 errors
```

## Retrieval and operational notes

- All three complete result-directory inventories were fetched, including partial/failing evidence and output blobs. Local file counts and byte totals match the remote inventories; rsync completed successfully.
- Initial non-sudo rsync returned permission errors for pre-existing root-owned box directories. The same explicit allowlist then synced successfully using `--rsync-path="sudo -n rsync"`. No full-repo or secret sync was used.
- Local and box md5 assertions match all three expected pins, including the unexecuted decode pin `4e4c9541bdf50fb8f78a99012efc4465`.
- Machine-readable report: [h200/results/box_swaps_20261102T154819Z/report.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/box_swaps_20261102T154819Z/report.json). Retrieval inventory: [h200/results/box_swaps_20261102T154819Z/fetch_inventory.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/box_swaps_20261102T154819Z/fetch_inventory.json). Power log: [h200/results/box_swaps_20261102T154819Z/vmctl_session.log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/box_swaps_20261102T154819Z/vmctl_session.log).
