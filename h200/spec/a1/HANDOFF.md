# HANDOFF: A1 attention stamps (window B, Q1)
Built 2026-10-30 (builder, Sonnet 5.5). Files: make_a1.py (generator), a1_hard3_stamps.py (the stamped COPY, generated), a1_audit.py (strip-check vs hard3),
a1_drv.py (run + table), a1.sh (job), preflight.log + a1_hard3_stamps.preflight.json (judge nvcc 13.0), README.md (slots, pre-registered reading), MD5SUMS.
Queue line `#HOLD t3-a1-b ...` at the END of h200/next_window/queue.txt. Results: h200/results/a1_attn_stamps/ (table.txt first).
Regenerate the copy only via `python3 make_a1.py` (asserts hard3 md5 and unique anchors), then `python3 a1_audit.py` and re-run the preflight, then refresh MD5SUMS.
Status: NOT RUN. Done locally: generator, audit PASS, preflight device compile of all 20 kernels (0 spills), table path on synthetic data, py_compile, bash -n.
UNTESTED: running the module (local host build blocked), the real stamp semantics, A1_IDENT, the shape picks (asserted in the driver: SCORED[0] = batch 1 sliding q1, SCORED[2] = batch 1 sliding q8).
Risks: (1) stamps raise registers for some instances (preflight WARN) and perturb: read the instrumentation effect; (2) the a1_dep NaN test adds a dependent ALU op per stamp; (3) tile 1+ is
not stamped, which is right for sd1/sv1 plans (1 tile per CTA) but check `ctas` / plan in table.txt; (4) the fin_nc1 dry prologue overwrites nothing important but writes early 32-34 stamps in non-finalizer CTAs (the table picks the CTA with slot 14 at sd1).
Optional A2 (minimal-work arm: one tile, no merge) was not built. U1 (smid on V3s) is separate: see h200/spec/u1 if present.
