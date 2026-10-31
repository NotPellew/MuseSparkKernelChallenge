# KPERM3 package v2 (follow-up to review F1-F9) - READY FOR REVIEW, NOT approved, NOT run-ready until the blockers below are closed

Read `PREREG_KPERM3_V2_ADDENDUM.md` and `dev/kb/kperm3_portable_2026-10-31.md` (v2 section). v1 files are superseded and untouched. `ALLOWED_BASES.json` is EMPTY.

## What root runs, in order (nothing here runs until the blockers are closed and a fresh GO exists)
0. Root approves a corrected, reviewed, runtime-qualified WGS-only successor A: adds its entry to `ALLOWED_BASES.json`
   `{"bases": {"<A md5>": {"path": ..., "qualification": {"path","md5"}, "expect": {"path","md5"}}}}` (schemas: `k3lib.validate_qualification`, `k3lib.validate_expect`).
1. `.venv/bin/python h200_pkg/v2/make_kperm3_v2.py --base A.py --base-md5 <A md5> --family decode --out cand_X.py --role candidate --allowed-bases ALLOWED_BASES.json --contract-policy-md5 <md5 of that file>`
2. `.venv/bin/python h200_pkg/v2/seal_v2.py --out RELEASE_CONTRACT.json --policy problems/decode_layer/kperm3_portable/ALLOWED_BASES.json --prereg problems/decode_layer/kperm3_portable/PREREG_KPERM3_V2_ADDENDUM.md`
   -> prints the contract md5 = the EXTERNAL ANCHOR for every command below (put it in the queue line).
3. Gate 1 (correctness; ~1.5-2.5 h CLAIMED on a warm box: 6 prepare processes + 2x32 cases + CPU layout + fallback state; hard caps in the contract, outer 4 h):
   `python3 h200_pkg/v2/gate1.py --contract RELEASE_CONTRACT.json --contract-md5 <M> --cand cand_X.py --base A.py --out h200/results/kperm3_gate1_<ts>`
   -> one line `KPERM3_GATE1 VERDICT PASS_CORRECTNESS ... receipt=... digest=<D1>` or `VERDICT INVALID reason=...` (exit 0 / 3).
4. Gate 2 (stress; CLAIMED 1-2.5 h; caps: soak 5400 s, change 2400 s, sanitizers 4 x 3000 s + controls; outer 4.8 h):
   `python3 h200_pkg/v2/gate2.py ... --gate1-receipt <gate1 out>/gate1_receipt.json --gate1-digest <D1> --out h200/results/kperm3_gate2_<ts>` -> `PASS_PREJUDGE ... digest=<D2>`.
5. A/B manifest: `python3 h200_pkg/v2/ab_adapter.py ... --gate1-digest <D1> --gate2-digest <D2> --j2-qual J2_QUAL.json --j2-qual-md5 <Q> --out-dir <fresh>` (add `--dry-run` first).
   It builds a manifest only, and only if the J2v2 harness has its own reviewed+resealed qualification (`k3lib.validate_j2_qualification`).
6. After the (separately qualified) J2 run: `experts_per_shape2.py OUT.json` (any GPU) then `bandwidth_report2.py --experts OUT.json --a A1.sqlite A2.sqlite --b B1.sqlite B2.sqlite --iters <N>`.
Correctness gates 1-2 need no performance A/A, nsys or P4; the A/B (step 5-6) needs all of them (J2v2).

## Local evidence (all MEASURED here; receipts_v2/)
- `selftest/selftest.py`: fabricated worlds through the real launchers / runner / helpers, local GPU + real compute-sanitizer: see `receipts_v2/selftest.log` (every reviewer-demonstrated bypass rejected, valid controls accepted).
- `selftest/prod_env_smoke.py`: the production environment helpers against the real reference.

## Open dependencies (explicit)
1. Corrected, reviewed, runtime-qualified successor of rnx2/rnx2w + root approval (ALLOWED_BASES) + owner expect file with `moe_build_of`, `routes`, `variants.badscale`. KernelLab owns this.
2. The qualification-receipt schema (`base-qualification-v1`) and the expect schema are PROPOSED by this package; root/KernelLab must confirm or replace them (then the validators change and the contract reseals).
3. J2v2 harness: independent review + reseal + a `j2v2-qualification-v1` receipt (all REQUIRED_PINS + SOL closure). The adapter refuses without it. The per-operation ledger / lane diagram come from the fixed J2v2 analysis, not from this package.
4. Production-path gates need H200 time: the production environment (`ProdEnv`) is smoke-tested on the local GPU against the real reference, but prepare of a real candidate, `_np_moe_build_of`, `okc_run`, `_check_guards`
   names and extension module names (`moe_w4a16`, `_kp3_`) are assumptions taken from the rnx2w snapshot; a mismatch fails closed (INVALID), never passes.
5. The sanitizer stage is a trimmed-prepare DIAGNOSTIC (production prepare under the sanitizer did not finish in 900 s on stack10, KB). Per-kernel-instance sanitizer coverage is not available from compute-sanitizer;
   coverage evidence = positive-control canary per tool + host-launch counts per case + T coverage. Racecheck not used.
6. Sealed parameters (reps 2000/300, depth 25, pool 3, tol 1e-3, budgets 300/150, timeouts) are PROPOSALS in `seal_v2.params()`; root can change them BEFORE sealing.
