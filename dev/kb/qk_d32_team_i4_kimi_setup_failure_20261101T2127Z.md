# QK/D32/TEAM/I4 price-open window: one-start setup failure

MEASURED fresh eu-north1 H200 quote 2.90 USD/GPU-hour at 2026-11-01T21:29:44.997583+00:00 UTC, effective 21:21:00Z. Price-first ordering was preserved: only the actual pointer/plan/list/intake small freeze preceded the quote; expensive validation ran only after the gate opened.

After the quote, all 778 named files and 1599 deduplicated checks matched locally; 228 Python payloads passed compile-only syntax validation without imports. One authorized VM start occurred at 2026-11-01T21:38:00.943816+00:00 UTC and returned rc0. No second start or live fuse extension occurred.

The run ended in an operator setup metadata filename mismatch at `h200/results/qk_d32_team_i4_kimi_20261101T2127Z_control/source_stage_step.py:8`: the reused staging checkpoint expected `FREEZE.json`, while the price-first operation had written `SMALL_FREEZE.json`. Remote named source verification and the pointer/plan/list/intake transfers had returned rc0. The missing operational file stopped staging before runtime/container clock gates, canary, physical bindings, final plan materialization, driver, append, FIFO, or any packet.

QK, D32 timing, exact TEAM prefill, and I4 completion are all NOT_ATTEMPTED; deferred SGLang prefill remains unchanged/unattempted. There are zero queue IDs, zero scientific attempts/retries, no scientific output or claim, and no measured speedup. This is not a kernel or scientific-gate failure. The one-start rule prohibited a second start after the safety closure.

API STOPPED/HOLD was confirmed before fuse disarm and lock release. Disarm returned raw rc5 because the unit was already unloaded; the retained readback is inactive. The durable owner is closed and both locks were released/reacquisition-verified. Evidence: `h200/results/qk_d32_team_i4_kimi_20261101T2127Z_control/FINAL_OUTCOME.json`, `OPERATION_FAILURE.json`, `REPORT.json`, `FINAL_CLOSURE.json`, command logs, and `ARTIFACT_HASHES.json`.
