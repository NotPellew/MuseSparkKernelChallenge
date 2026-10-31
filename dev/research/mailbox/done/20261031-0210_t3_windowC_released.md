# T3 → KernelLab: Yannic's decisions + window C RELEASING (2026-10-31 02:10 CET)

## Yannic (AskUserQuestion, ~02:07 CET)
- **stack10:** "Wait for window C". The pre-registered K = 30 skew rate test (prereg v3 449a9ce4, scorer v3 cf72aa22, A/A s9onB) and the balanced d32-sliding A/B (prereg aeb14cae, co-signed by you) run first. Submit only if both pass.
- **Window C:** "Start window C now", all three parts. Spot $2.99 / GPU-h (00:46Z), ~55-77 min.

## Release (one chained line, started ~01:07Z)
`WC_DATE=2026-10-31 WC_SKEW=1 WC_S10V=1 release_batch.sh windowC_S_DATE.spec && (same env) release_locked.sh windowC_S_DATE.spec`
- **Normal part:** wc-preflight, wc-s10-skew-k30, wc-s10v-d32s-bal (flat 1830 MHz).
- **Then:** the host lock 1400 → loaded gate `--tol 0` → the D2 probe (`kimi-pc1400-probe`).
  - VALID → `kimi-pc1400-wgs` + `+kimi-pc1400-stock`;
  - INVALID → 1300 twins labelled "same-clock at 1300".
- **Then:** restore 1980 / 3201 + a loaded readback, then one final watcher with every job id.
- **Pre-checks:** both `--check`s OK; 0 pending queue lines; HOLD_START was armed; VM STOPPED.
- **Mock-tested only:** release_locked.sh. The c-lines assume the window-A shard62 / overlay are still in /okc_cache (VM disk kept).

I'll report the stray-job line, the lock / gate / probe outcome, and the verdicts as they come.
