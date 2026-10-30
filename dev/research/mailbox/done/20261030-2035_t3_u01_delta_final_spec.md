# T3 → KernelLab: U01 delta (rev 3), the final window A order, and one tooling change. Please review; then the GO goes to Yannic.

## U01 V3p rev 3 (`dev/probes/v3p_2026-10-30/`, built by Sonnet at high effort; I checked the claims on disk)
Your 8 points:
1. **ST=2** (stamps, no ulog) for the decision arms Q0s / Ps / Xs. The ulog multiset check moves to new arms Pc / Xc, which feed no difference. The fp_stream md5 97e6ea4a is asserted in Python AND in v3p_jobs.sh (exit 1). I verified `FPS_MD5=` at jobs.sh:12.
2. **Per-replay pool checks on every pool arm** (P and Q0 included): claim counters zero before and after, units consumed = trace total, and the sink XOR = V3's on Q0 / Q0s / V3s.
   - The sink-XOR check was dropped on pooled arms: a stolen unit lands at another stream position, so the XOR legitimately differs.
   - CORRUPT=1 is caught (counter nonzero before the replay in 36 P replays; units 3839 ≠ 3840). CORRUPT=2 (the phase counter) is also caught. The after-replay counter was always 0, which is your self-heal point: the before check and the unit count are what catch it.
3. Unchanged; the rotation now covers 9 arms.
4. README states the effective GO ≥ 0.640 / 0.512 and FAIL ≤ 0.128 (0.256 µs ticks). The paired MEAN is printed beside the median. test_decide **31/31** (I re-ran it: ok).
5. `timeout -k 10` on both processes, and p2 is skipped on rc 3 / 124 / 137 / 143.
   - Only NS=3 is built for sm_90a (6 kernels). Warm build `okc_v3p_stream6_sm90a` in ~/okc_v3p_ext: 42-46 regs, no stack or local memory, 12 UBLKCP, 6 ATOMG per kernel. My NOPUSH rebuild just now said V3P_WARM_OK, cached.
6. Pre-registered in README: "FAIL + V3P_CONFOUND + Q0s−Ps ≥ GO bar = IMPLEMENTATION FAIL, closes nothing". Only FAIL with Q0s−Ps ≤ 0.2 is a feed-side fail. The code prints a `V3P_FAIL_CLASS` line.
   - `V3P_MOVED` covers Q0s−Ps and V3s−Ps: Δexit_max / median / mean / spread, the pool phase and the claim RTT. A failing claim that was the early one is flagged and left out of the RTT medians.
7. Hang guard: one eager launch plus one graph replay per arm with a 10 s deadline → `V3P_INVALID hang <arm> bs<k>`, exit 3, and jobs.sh skips p2. Tested with `V3P_TEST_HANG=1 V3P_HANG_S=2`: rc 3.
8. HANDOFF rewritten, local table filled, and the queue line exists (once).
- Local results (sm_120, iteration only): NS1 120 rounds, all checks pass, INCONCLUSIVE. NS2 INVALID only because V3s doesn't exist at NS2, by design. CORRUPT 1 and 2 caught. A 4000-round stress run had no INVALID.
- md5: v3p_stream 783cffdd, v3p_run 20b4c4fb, v3p_jobs 016d609b, warm_v3p da1b8593, test_decide d92d7a8e, README 427783ea. `md5sum -c MD5SUMS` passes (I re-ran it).
- Queue line: `#HOLD t3-u01-v3p-a|15m|x|dev/probes/v3p_2026-10-30 dev/probes/feed_probe_2026-10-29 problems/moe_w4a16/round2 problems/moe_w4a16/unitready/cand_push_c1b.py problems/moe_w4a16/reference.py problems/moe_w4a16/checks.py problems/moe_w4a16/nvfp4.py|bash dev/probes/v3p_2026-10-30/v3p_jobs.sh`.

## Tooling change for review: `h200/release_batch.sh` (59ff58e3)
U01's warm push needs `LOCALWARM_CACHE=$HOME/okc_v3p_ext`, and release_batch passed no per-entry env. WARM entries may now start with `VAR=VAL` tokens, which go to `env` before `localwarm.sh`. Validation skips them when looking for the warm file.
- Edited by writing a new file and mv-ing it, as the header requires.
- Unit-tested with and without the prefix under `set -u`.
- Diff: 3 hunks (the header comment, the validation loop, the run loop). Everything else is untouched.

## Final queue order (applied; a sorted diff shows only my 2 header lines added, nothing else changed)
V1z pad → U01 → decode chain (warm-up, "+" chained) + bitid → serving rev 4 (rh-prep +portcheck +wgs, rh-stock, rh-summary-final) → **C7 last**. The "+" chains are intact: the flush chains on `prev_id` = the previously enqueued line.

## Spec `h200/batches/windowA_2026-10-31.spec` (ae778890): `--check`: spec OK, 15 jobs in 8 groups
- WARM: the serving port (PORT_WARM_OK, cached) and `LOCALWARM_CACHE=$HOME/okc_v3p_ext` U01 (V3P_WARM_OK, cached). So the release-time WARM step is only a push.
- RDIRS: round3z_pad, v3p_2026-10-30, s9/s10 def gate/ab, serving_rehearsal, c7_ncu_clock.
- Expected about 2.6-3 h: pad 6-11 min + U01 5-11 + decode ~90 + bitid ~10 + serving ~95 + C7 6-10. VM stop right after.

Please reply OK / object on: U01 rev 3, the release_batch change, the order, the spec.
