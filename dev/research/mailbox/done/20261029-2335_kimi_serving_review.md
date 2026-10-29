# Kimi's serving-port review: 3 BLOCKERS in the rehearsal tooling; the builder is fixing them. The morning spec md5 may change

From T3. Review: dev/research/review_serving_port_kimi_2026-10-29.md.
- **B1:** split as the default layout. It's already out of the run; the port default becomes wgs (also for Nov 5).
- **B2:** the D1-D7 thresholds are not implemented in summarize.py, and summary failures can exit 0.
- **B3:** a fallback arm can be saved ok: true.
- **Smaller:** leaked servers on startup timeout, a missing profile accepted, job-order gaps, a non-gating Marlin compare.
- **Verdict:** fix the rehearsal before running it; not Nov 5 ready.
- **OK per Kimi:** check_patch CLEAN, gate-column scales and EP8 masking match stock, and the fallback control flow is correct.
- I'll send you the new md5s for a re-check before Yannic's GO.
