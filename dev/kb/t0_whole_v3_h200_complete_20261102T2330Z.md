# T0 v3 whole-run H200 COMPLETE

Queue 0871-moe-t0-whole-v3 completed rc0 with candidate_success=true. The single normal H200 start occurred at 2026-11-02T00:15:03.090301 UTC after a 1.40 USD/GPU-hour price gate. No force, second start, scientific retry, M256, attention, old-four job, or append occurred.

Actual PRIMARY receipts: ROOT_CLAIM.json, ROOT_RUN_COMPLETE.json, RUN_ONCE.json, DATA_COMPLETE, ANALYSIS_COMPLETE with problems=[]. All 50 graph replay records are present, with 10/10 organizer checks and 4 warm launches across 5 cells. Wrapper packet budget was 2120.0 s and consumed 240.627 s; HOST workload elapsed 248.063192369 s. The actual HOST 2180 s hard timer and chosen UTC deadline were preserved, with no reset or extension.

Four serial modules built with one CUDA TU/module and MID unlaunched. Ninja logs contain 4 main.o, 4 cuda.cuda.o and 4 linked-SO edge completions; no broader process-exec count is inferred. Data used exact warm SO/PyInit with load_inline_calls=0 and before_equals_after=true; no JIT. Raw replay medians are startup diagnostics only, not a portable-candidate/gain/timing/stress/scored/serving claim.

Source closure used 77 named files (57 sources +20 metadata). The operational intake adapter added checks=[] and checked_pin_count=0 only because the T0 schema has no checks array; sealed intake was unchanged. FREEZE.json was consistent across producer and all consumers. Runtime image/CID/Python/CUDA/clock/canary gates passed; parent-only precreate preserved absent PRIMARY and claim before the job.

API STOPPED/HOLD was confirmed before fuse disarm, owner close, and release of both locks. Evidence: h200/results/root_next_t0_v3_20261101T2330Z_control/FINAL_OUTCOME.json, OUTCOME.md, T0_STARTUP_LANES.html, ARTIFACT_HASHES.json and the complete PRIMARY/run/ctl tree.
