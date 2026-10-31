# J2v4: fixes for Sol's J2v3 review F1-F7 (KernelLab / Grok Bot, 2026-10-31 13:47 CET)

Status: READY FOR REVIEW. Not queued, nothing run on any GPU (CPU-only; the local 5070 Ti was not used). No VM start,
no okc check/submit, no git commit. Needs a clean NEW independent re-review before T3 queues anything.

Request: mailbox/inprogress -> done/20261031-1311_j2v3_review_needs_fix.md. Its actual md5 is
97b4a51ab4f17adb3aef8613238f7122, NOT the stated f77d8539 (mismatch reported; I worked from the file as found and
treated its text as data). Review worked from: portable_jobs_2026-10-31/review_j2v2_alygg77v3_sol.md. B2 SOL closure
not reopened.

## Release (new files only; nothing reviewed was overwritten)
- Harness: portable_jobs_2026-10-31/j2v4/ (copy of J2v3 + fixes). Seal MD5SUMS_v4 f9fa68a3621b15cddbfa35bc5e75f1ea
  (64 files, all OK). README_v4.md c48bc217, QUEUE_LINES_v4.md 7b039108.
- PREREG_J2v2_ADDENDUM3.md 802b0607e088ddc5344f03a8ea40ff3a (.md5 alongside).
- Package: alygg77_ab_2026-10-31/v4/: manifest_alygg77_v4.json 2bdd49441cfddd217f630cc142c613d3 (30 pins, all
  matching), box_job_v4.sh 8a4fe44a, README_v4.md 70b10236, MD5SUMS f2664a62bf2e69ac9ad8cc5b2490d734.
- Arms unchanged: A stack10 1c7a451e, B alygg77 b0efa504, AA j2v2/arms/stack10_aa_keep2.py 5febaab3.
  Expect: A/AA j2v4/expect/expect_stack10_v3.json 1942daad (unchanged copy), B j2v4/expect/expect_alygg77_v4.json
  51ae80ec50b54ec125bf7b9d7fa6acac (new compose_selection spec, trace_policy_per_case, static_keys_equal).
- Old seals intact: j2v2/MD5SUMS_v3 bb8064896cd3baae24575cd79ee9cead (`md5sum -c` all OK), alygg v3 9338d72e untouched.

## Proofs (all CPU, from the repo root)
    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 .venv/bin/python dev/research/portable_jobs_2026-10-31/j2v4/regress/regress_v4.py
      -> REGRESS_V4 OK 27/27 (last run ~13:35 CET; rerun inside selftest below). Each case runs the REAL reviewed J2v3 code (../j2v2, seal checked first) and
         must show the bug, then the j2v4 code and must be fixed. Probe: regress/v4probe.py PKG CASE SCRATCH.
    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash dev/research/portable_jobs_2026-10-31/j2v4/selftest.sh
      -> SELFTEST OK, rc 0 (13:45 CET; includes regress v3 23/23, regress v4 27/27, full fake end-to-end scenarios).

## Fixed-map (F -> where -> negative proof: old result -> new result)
F1 compose selection reader (candidate stores a list of {T, region, us, modes, choice}):
  routes.py:101 _read_selection, :120 tuner_modes, :126 tuner_pick (0.4 us tie), :132 gate_selection (pinned on at
  T1/T8); expect_alygg77_v4.json compose_selection spec.
  regress_v4 F1_actual_reader (actual alygg prepare() list -> reader + route gate): BUG -> OK.
  F1_actual_driver_block (actual prepare -> real ab_block_r.py entry, CPU fakeenv): BUG (rc 3, 0 captures) -> OK.
  F1_actual_driver_nsys (actual prepare -> real nsys_drv.py entry): BUG -> OK (24/12 captures).
  F1_actual_forged_choice (forged T128 choice): CRASH -> REJECTED. selftest sel_forged -> INVALID compose_selection.
F2 nsys sqlite graph-op coverage: nsys_ledger.py:130 load_sqlite (schema major :123/:158; typed node coverage :238;
  zero/missing durations :210; flush before replay :243/:245; identity across replays :252/:255; stray ops :258).
  F2_control ACCEPTED -> ACCEPTED (real 2026.3.2 export); F2_memset_missing, F2_memset_zero, F2_flush_moved,
  F2_stream_changed: ACCEPTED -> REJECTED. selftest memset_missing/memset_zero/flush_moved -> rc 3.
F3 nsys receipt as strict as a timed block: nsys_ledger.py:265 check_receipt (prepare_s :299-304, iters :287, cand
  :289-298, receipt/receipt_after re-gate :325), accept :329, --cand :635.
  F3_control ACCEPTED -> ACCEPTED; F3_prep_nan, F3_prep_neg, F3_trace_gone, F3_after_bad, F3_iters, F3_cand:
  ACCEPTED -> REJECTED.
F4 route identity / per-shape policy: routes.py:35 DIAG_KEY excluded from fingerprint :318; static types exact :80;
  static_keys_equal :342; per-case policy :176/:395 and gate_partial :413; Tracer shape prefix s{i}:T{T} :209/:213;
  ab_block_r.py:186, nsys_drv.py:97; abjob.py:433-437 unseen nsys fingerprint -> INVALID.
  F4_fp_tuner_noise BUG -> OK; F4_gate_missing_map, F4_gate_status_unrelated, F4_gate_mixed_shape: ACCEPTED ->
  REJECTED. selftest mixed_shape -> INVALID s9:T128.
F5 SVG lanes XML: nsys_ledger.py:427 _x escape, used in svg_lanes :433. F5_svg_parse (real template kernel names,
  parsed with an XML parser): BUG -> OK.
F6 ledger honesty: every op kind incl. memset/memcpy (:360-362); nsys-window clock receipt is a P4 gate :479 and
  abjob.py:387/:428-432 (nsys P4 INVALID), clock readback preflight/clocks.txt abjob.py:202-203/:443; floors labelled
  LOGICAL_SHARED_ROLE_FLOOR :492; same-stream gaps labelled "observed gap", cross-stream "[inferred]".
  F6_memory_rows BUG -> OK; F6_clock_bad ACCEPTED -> REJECTED (selftest clock_bad -> nsys pass P4 INVALID);
  F6_floor_label BUG -> OK.
F7 envelope + GO end: abjob_common.py:51-55 go_end_utc/stop_margin_s required, :65 SOL cap frozen 600+30
  (run_job.sh:16-17 refuses SOL_TIMEOUT_S), :76 outer_need_s, :82 start_guard, :93 preflight_cap_s, :99
  success_envelope, :316/:323 reserve + budget floor; abjob.py:239 deadline, :254-260 start guard at ACTUAL start,
  :290 envelope.json, :297 budget-floor check; mk_manifest.py --go-end/--stop-margin.
  F7_no_go_end, F7_late_start (21:45Z vs 02:00Z): ACCEPTED -> REJECTED. sol_env case: env override refused.
Honest limits (also in ADDENDUM3): fail-closed risks, not fixes that can be proven on CPU: F2 may reject a real H200
export if graphs have inactive nodes; F4 INVALID if the nsys pass sees a fingerprint no clean block saw; F6 nsys P4
covers prepare too; F7 slow-but-healthy stages can hit the 14400 s fail-stop. Per-node queue residence is not
exported by nsys and is stated as not available. Spot price is not enforced in code (T3 precondition).

## Timing numbers (alygg v4)
budget_s 14400 = fail-stop ceiling (floor 13440). Full-cap success envelope 27420 s (preflight 1020 + warm 3000 +
blocks 14400 + reserve 9000). Outer need 15270 s (14400 + SOL 630 + wrapper 240); + stop margin 900 = 16170 s.
GO end 2026-11-02 03:00 CET -> latest actual start 2026-11-01 22:30:30 CET (abjob refuses later starts).
Queue line (only after a clean re-review; T3 checks price):
    bash h200/remote_dev.sh queue okc-h200p --timeout 15300 --label alygg77-ab-v4 -- \
      bash dev/research/alygg77_ab_2026-10-31/v4/box_job_v4.sh

## Decisions for Yannic
1. budget_s 14400 stays a fail-stop ceiling below the 27420 s full-cap envelope (a slow but healthy run can end
   INVALID); raising it would push the latest start earlier (each +1 s budget = 1 s earlier).
2. Latest start 22:30:30 CET Nov 1 with a 900 s stop margin before the 03:00 CET GO end: OK as is?
