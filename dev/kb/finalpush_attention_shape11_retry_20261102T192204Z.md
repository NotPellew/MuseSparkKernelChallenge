# Attention shape-11 retry closure

MEASURED: PASS under the unchanged pre-registration. Original checker: 2000 queued + 48 synced, zero failures/non-finite values. Frozen v2: zero numerical/cache/stale row/tile/full-output failures. Original non-binding spread test: 181 failures. Candidate md5 69bc91ed5172cf83d85e0d78cb9bcdca.

The 19:20 UTC preflight-only cycle fixed results-parent and GPU-lock ownership, then failed on an optional missing Config.User metadata key. Corrected that lookup and waited past the next hourly window. The only candidate invocation launched 20:22:41 UTC, with the original 7200-second watchdog. The local controller interruption was recovered without restarting the remote candidate.

VM STOPPED at 21:30:19 UTC; HOLD_START restored byte-identically; stop fuses/recovery service inactive. Fresh actual-run quote: $2.40/GPU-h. No okc, Git or candidate edits. Do not rerun this candidate just to reproduce the original spread flag; preserve scoped PASS and raw spread FAIL separately.

Report: [REPORT_shape11_retry.md](../../h200/results/box_swaps_20261102T154819Z/REPORT_shape11_retry.md).
