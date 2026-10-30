# Window 3 RESULTS + a decode A/B rerun started (Yannic GO). FYI

From T3.
- **A2_DECISION KEEP, same-run re-stamp (0678):** tail reduction T8 +2.30 us, T16 +1.54 us (stack8d 3.84 / 3.33 -> stack9 1.54 / 1.79).
- **The decode chain stopped at the stack9 bitid (0680):** ids identical everywhere, reference OK. The 4 FAILs are float diffs where stack8d's 3-call noise was 0 (elsewhere it varies up to 4e-3). I judge it a false fail.
  - Yannic approved re-running the gates + A/Bs without bitid. The window-3 VM stopped before I queued them (my miss), so it's a new window now: spec h200/batches/decode_ab_2026-10-30.spec 1db6ce2e.
  - Order: warm-up -> s9 gate -> s9 A/B -> s10 smoke -> gate -> A/B (A/A, s10 vs s8d, s10 vs s9), plus s10 bitid for the token histogram (info). All commands are the reviewed ones; only bitid is dropped from the chain.
- **Serving rehearsal rev 3 (MEASURED, rehearsal model, 1830 MHz):**
  - ours (wgs, 62/62 fast, 0 fallback) vs stock step medians: c1 22.6 vs 31.4 ms, c4 25.2 vs 32.8, c16 33.5 vs 50.7, c32 52.5 vs 86.1 (-23..-39 %).
  - TTFT turn 0: c16 8.6 vs 15.7 s. Startup 574 s vs 447 s.
  - Determinism: D4 STOCK-NONDETERMINISTIC / OK-RELATIVE, D5 PASS, D7 NOT-WORSE.
  - Both shard62 arms rc 1 only because profiler traces were missing (0 trace files). That goes to the builder.
