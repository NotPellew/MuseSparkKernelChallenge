# PREREG KPERM3 v2 ADDENDUM (Sonnet 5.5 implementation sub-agent, 2026-10-31, written BEFORE any gate or A/B run)

`PREREG_KPERM3.md` (md5 f0a648962314e61ed5755d363a18b09b) and `h200_pkg/gate1_h200.sh`, `gate2_prejudge.sh`, `make_ab_manifest.sh` and `receipts/` stay as
delivered and are SUPERSEDED, not edited: the independent review `dev/research/kperm3_portable_review_sol_2026-10-31.md` (F1-F9) found them not run-ready.
Nothing was ever run under them; no outcome is reinterpreted. Everything below is prospective and lives in `h200_pkg/v2/`.

## Contract
- One sealed release contract (`seal_v2.py`) lists the full closure (scripts, helpers, generator v1+v2, checker chain, fixtures, policy, base qualification
  and expect files, this addendum) and every sealed parameter. Its md5 is passed on every command line (external anchor) and printed in the queue line.
  The closure is re-hashed before every stage, inside every child before any import, and at the end. A change = a new contract = a new run.
- Candidate admissibility (F1): B needs a candidate-role generator manifest, a base listed in the root-approved policy (`ALLOWED_BASES.json`, EMPTY until root
  approves a reviewed + runtime-qualified successor) with a qualification receipt (2 PASS reviews from distinct vendors, one layout per layer, FP32 router
  T<=8, BF16 boundaries), and byte-identical regeneration under the candidate policy. Fixtures, renamed fixtures and `--role fixture` regeneration are refused
  at Gate 1, Gate 2 and the A/B adapter.
- Same-process state policy (F4): every runner prepares, gates the FINAL state (owner expect: state keys, per-T build, bad phrases, mandatory phases present
  and under their limit, finite prepare time under budget), then re-gates after every capture/execution and at the end; late extension builds or threads,
  a changed state or an unvalidated mismatch is INVALID. Warm-up failure is fatal. Every stage and the whole gate have timeouts; timeout = INVALID.
- Gate 1 (correctness; no timing/A-A/nsys/P4): warm A,B; 28 CPU layout checks; 32 judge/scored/nearby cases eager+graph for A and B; exact-fallback state
  (scale bytes 0x07 / 0x80 injected into EVERY expert) for A and B; build receipt from the modules those processes loaded (SASS: no LDL/STL, STACK=LOCAL=0).
  Output: sealed `gate1_receipt.json` (digest on the verdict line).
- Gate 2 (stress; no timing): consumes the sealed Gate 1 receipt (identity and every stage file verified); strict queued soak (2000 replays/scored shape,
  queue depth 25, pool 3, tolerance 1e-3, every deviation independently reference-validated, budget exhaustion = INVALID), genuinely queued changing-input
  soak (300 replays, depth 25), compute-sanitizer memcheck + synccheck with `--error-exitcode 99` and a positive control per tool; the sanitizer shapes run a
  trimmed-prepare DIAGNOSTIC (production_valid=false) and do not replace the production-path stages.
- A/B (F5/F7): `ab_adapter.py` refuses unless the J2v2 harness has its own reviewed + resealed qualification receipt covering REQUIRED_PINS and the SOL closure,
  the A/A keep list is exactly muse_cublaslt_v1,gld_cublaslt_f32_v1, the three Lt nodes are byte-identical in A and B, and Gate 1/2 receipts verify. It only
  builds a manifest (pins extended with the KPERM3 closure). J2v2's estimator, 1 % decode floor, A/A rule and verdict labels are unchanged.
- Report (F9): `bandwidth_report2.py` is strict (missing/zero/inconsistent traces = INVALID) and reports the distinct-expert logical minimum and the dispatched
  (job re-read) bytes separately, with the chunk size as a labelled assumption; DRAM counters stay UNAVAILABLE without a counter pass; MoE rates are profile rates.
- Honest scope: the CLAIMED ~0.6 % effect is below the 1 % floor; UNRESOLVED/EQUIVALENT is the expected valid outcome and is not a speedup.
