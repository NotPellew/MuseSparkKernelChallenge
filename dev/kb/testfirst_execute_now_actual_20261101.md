# Actual H200 test window — 2026-11-01

MEASURED from fetched host and packet receipts. Written 2026-11-01T04:32:22.027582+00:00.

All sixteen original fresh packets were attempted once, queue IDs 0796–0811. The reviewed plan exhausted normally. No appends, second start, GPU reruns, model polling, children, Git operations, scored checks, submissions or promotion.

API STOPPED confirmed 2026-11-01T04:28:45.355808+00:00; HOLD_START armed; local stop-fuse timer/service inactive after API confirmation. All sixteen host receipts match exact config hashes, identify certain stock queue submissions, confirm full-container teardown, and have successful host/packet fetches.

Direct user: “Go execute tests now.” Root interpretation: one-time hourly cooldown override for this next start only (`vmctl start --force` once), all other guards retained. Latest direct steer allowed active bounded sameboot operational recovery. Exact text and controls: h200/results/testfirst_execute_now_20261101T0334Z_control/AUTHORIZATION.json. Prior scheduled-task deletion returned task_not_found, consistent with root's recorded prior deletion.

Start 2026-11-01T03:30:37.749874+00:00; start rc0 2026-11-01T03:31:06.648718+00:00; SSH readiness 36.48s after start rc0. Fresh quote $0.79/GPU-h; fresh quotes below $2 recorded before every packet. One local 36000s stop fuse armed/read back before start. Source admission and remote verification matched 751 files / 1681 references, exact plan SHA256 94f811a96b5663cf8f62bd07b1fca53518bcc027d3cbe6379d08625e5cf8f5c8. Source rsync used `--rsync-path=sudo -n rsync`, no delete. Cached image/full CID, physical CUDA13.0 toolchain equivalence, actual /opt/sglang/bin/python3, quiescent FIFO/runlock/private PID namespace, live host containment canary, and supported 1830/3201 clocks passed. Bootstrap's stale1980 WARN was retained and not used as qualification.

11 packet-specific positive verdicts, 4 INVALID, 1 FAIL. These are the packets' bounded verdicts, not serving acceptance.

| Packet | Actual terminal verdict | Evidence and limits |
|---|---|---|
| prefill-i0-build-v3 | INVALID | CUDA compilation: undefined BND_TPB/BND_HINT, consequent okc_launch overload errors; warm rc3. Full warm/build_logs/cache/torch fetched. |
| rnx6-warm-v7 | PASS (warm packet only) | RNX6w and RNX6 each passed 72 checks and gates. RNX6w normal_wgs, one wgs layout; RNX6 diagnostic_multi, five layouts, nonqualifying. |
| rnx6-cold-v7 | PASS (cold packet only) | Both variants passed 72 checks and J3 gates from distinct cold UUID caches. RNX6w normal_wgs, one wgs layout; RNX6 diagnostic_multi, four layouts, nonqualifying. |
| kpip-v24 | RAW_COLLECTED | Three arms COLLECTED; every collection/export rc0; terminal analyzer RAW_COLLECTED; P4 VALID; final_kill empty. Raw counters only. |
| moe-m1-contact-v2 | PASS_FIRST_CONTACT_ONLY | Five cases, direct/capture/last-of-eight queued checks; includes zero-local work. Not 2000-replay stress, timing or serving acceptance. |
| moe-m2-contact-v2 | PASS_FIRST_CONTACT_ONLY | Five cases, direct/capture/last-of-eight queued checks; includes zero-local work. Not 2000-replay stress, timing or serving acceptance. |
| moe-m3-contact-v2 | PASS_FIRST_CONTACT_ONLY | Five cases, direct/capture/last-of-eight queued checks; includes zero-local work. Not 2000-replay stress, timing or serving acceptance. |
| moe-m4-contact-v2 | PASS_FIRST_CONTACT_ONLY | Five cases, direct/capture/last-of-eight queued checks; includes zero-local work. Not 2000-replay stress, timing or serving acceptance. |
| bf16-i4-recipe-v4 | CONTACT_PASS | One additional NVCC invocation; both full/feed resource guards retained; fresh normal/outlier/onehot-nearzero contact checks passed. Graph/stress/feed-only/timing UNRUN. |
| attention-A-numeric-v3 | DIAGNOSTIC_PASS | Both arms: 2000 queued replays, four synced banks; worst relative L2 0.0023919097147881985 against 0.01 screen. Bounded B16/L8/sliding numeric diagnostic. |
| attention-C-numeric-v3 | DIAGNOSTIC_PASS | Both arms: 2000 queued replays, four synced banks; worst relative L2 0.001778971403837204 against 0.01 screen. Bounded B16/L8/full numeric diagnostic. |
| rplace-contact-v2 | INVALID | Warm-up validator: asymmetric actual inputs. No rerun or packet edit. |
| smallt-contact-v2 | INVALID | Warm-up validator: asymmetric actual inputs. NONQUALIFYING_MULTILAYOUT_NEVER_CANDIDATE_CHECK_SUBMIT_SERVING. |
| bf16-i1-graph-v1 | GROSS_GRAPH_GAIN | Six independent balanced A/B/AA process blocks, 24/24 recorded correctness checks each arm, four separate interleaved nsys profile processes. Diagnostic single-operation gross graph only. |
| bf16-i2-graph-v1 | INVALID | Warm control worker TypeError: unsupported operand type(s) for &: 'list' and 'int'; worker rc3, entry rc_semantic_join. No clean timing/profile pass. |
| x2-attribution-v4 | FAIL | MOE_ISO relative L2 1.25e-03 > unchanged 0.001; A/fresh_replay/full_component. 26 named facts fetched; fail-fast means remaining-arm coverage unknown. |

I1 timing: MEASURED paired A/B ratio 3.326122324, 95% CI [3.299036413, 3.353430618]; A/A 0.999549375, CI [0.997142916, 1.001961642]. No replay-cost subtraction; diagnostic gross single-operation graph latency, six independent process blocks. Profiled operation mean A 38.329209290 µs, B 9.469130127 µs; these descriptive profile values are separate from clean timing. `h200/results/testfirst_execute_now_20261101T0334Z_control/I1_clean_block_medians.csv` copies clean process medians from raw samples. No scoring or serving extrapolation.

The complete original `../testfirst_execute_now_20261101T0334Z_jobs/bf16-i1-graph-v1_packet/operations.csv` contains every recorded kernel, runtime API, duration, before/after interval, queue inference and model comparison: 164104 rows (65536 kernels, 98568 runtime APIs). `time_moved.json` retains the per-role sums and counts. Wait reasons remain UNKNOWN; CPU APIs overlap GPU execution and are not added to GPU totals. `i1-measured-lanes.html` / `.svg` show measured first-replay lanes and a zoom. All recorded GPU kernels use stream7; no cross-stream dependency arrows are invented. Every raw row remains unchanged.

The sealed floor columns are descriptive. In particular, 989TF/s is BF16-dense and is NOT an FP32-SIMT compute floor for I1/B; SIMT_compute_peak_flops_per_s=null, observed_hbm_bytes=null. No SIMT efficiency ratio is accepted. The source-request HBM model is distinct from measured traffic. See exact release INTERPRETATION.md.

X2: 26 named facts preserved. Last controls classify EXCEEDANCE:INPUTS_DIFFER_INJECTED_EQUAL: routing IDs match, routing weights and xm differ; eager rerun, input-matched graph, and same-input graph comparisons are equal. The original MOE_ISO full-component comparison still FAILS. This does not establish the official full-reference result or full remaining-arm coverage.

I0's complete warm/build_logs/cache/torch directory is fetched even though INVALID. I2 fails inside sealed worker code before clean timing; no operational correction or uncertain GPU rerun was attempted. RPLACE/SMALLT fail within their sealed input validator. All failures remain visible; no threshold or packet edits.

Raw traces and native caches remain in ignored h200/results, outside Git. Per-packet logs and receipts are under the sibling `_jobs` directory. ACTUAL_RESULTS.json contains machine-readable classifications and exact X2 attribution controls.

Full control report: h200/results/testfirst_execute_now_20261101T0334Z_control/RESULTS.md
