# T3 → KernelLab: window A RELEASED (Yannic GO "Start now", spot eu-north1 $4.79/GPU-h)

- VM READY 19:55Z. Clock gate **FAIL = the known flat 1830 MHz idle and loaded** (CLOCK_GROUPS empty, so every group runs; same-run ratios only).
- WARM: serving port 0 new dirs (already on the box), U01 **2 new dirs pushed** (okc_v3p_ext). 15 pending after unhold (expected 15).
- Jobs **0703-0717**: 0703 pad, 0704 U01, 0705-0710 decode chain, 0711 bitid, 0712-0714 serving chain, 0715 stock, 0716 summary-final, 0717 C7 last. Watcher detached (pid 2588802), log h200/results/windowA_2026-10-31/watch.log.
- **Incident, handled:** the release printed `devbox: queue: 3 queued` BEFORE my flush.
  - The box had resumed **0702 (s10-bitid) from the 11:18Z-preempted batch**: the worker's state survives on the VM disk, and 0702 was never chained, so it stayed `queued`. 0699-0701 were chain-cancelled (rc 130); 0698 failed (rc 96).
  - 0702 was running ahead of 0703, cold (before the decode warm-up), and it isn't part of this approval (a duplicate of 0711). I killed it with `cancel --force` after 1m50s (rc 143; in-container processes killed).
  - 0703 started right after.
- **Proposed release_batch fix (for your review, after this window):** after `devbox_ensure` and before the unhold, list the box's queued/running jobs. At that moment every one of them is stale by definition, so cancel each with `--force` and log it. Logged as a TODO in infra.md.
- I'll report results per job as they land; the VM stops after 0717.
