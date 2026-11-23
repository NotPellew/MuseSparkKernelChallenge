# KPERM3 (portable WGS scale sharing): generator, checks, H200 package (Sonnet 5.5 implementation sub-agent, 2026-10-31)

Everything lives in `problems/decode_layer/kperm3_portable/` (MD5SUMS there lists every file). Status: **experimental, partial evidence, NO H200 result, NO candidate.**
The only generated files are `fixtures/FIXTURE_*` (compile / unit receipts; never timed, queued or submitted). The generator refuses `--role candidate` until the
corrected WGS-only successor of rnx2w is pinned in `ALLOWED_BASES.json` (now empty). rnx2/rnx2w (6e47bc19 / ae0e81fb) are review-NEED-FIX snapshots, used as fixtures only.

## What KPERM3 is here
Inside each 256-K WGS stage the K columns are permuted so that, for one lane quad t and k16 step j, all four load groups use scale block 4t+j: one 8-byte scale load
per stage, the scale pair is built once and reused 4x. It is one coupled mapping: (1) nibble order of the w13 and w2 codes, (2) scale bytes stored [warp][g][t][j][h],
(3) phase-A x gather (four 4-byte pair loads per 16-byte chunk instead of one 16-byte load), (4) gate/up row order of w13 so the phase-A epilogue (which stores at its
usual position) writes the intermediate in exactly the K order phase B reads. Norm weights/gains are attached to w2 output rows (unchanged); the SwiGLU pairs
gate/up of the SAME logical column. Credit: design and instruction-count result from alygg77/okc-muse-spark-kernels @ 6cae49a (Apache-2.0); reimplemented against our
audited source; our fences (global-proxy fence after the xA/xB stores, WAR fence + __syncwarp before the weight-slot release), zero-job handling, FP32 router, BF16
boundaries and the one-WGS-layout rule are not touched. Same packed size as before (no extra storage, no second layout).

## Artifacts (full md5 in MD5SUMS)
- `make_kperm3.py` df0a2f6eeb01ca4795c40e2942400ead + `kperm3_ast.py` f28fe042b04428143654b286db7aeda8: deterministic generator; AST extraction (never imports a candidate);
  every anchor must match exactly once inside the node it names; post-conditions; handles 1 or 2 w13 `_wgs_copy` call sites; own MoE extension cache name `_kp3_`.
  `st["kperm3"]` (decode-stack bases) = path-gate key, 1 only when the layer takes the wgs_only layout.
- `check_cpu.py` 3a8b3f4e562c5257795f06fa9dbdd547, `fx_decode.py` c20b8c56eceff59e46dae4451c90b9ad, `run_receipts.sh`, `receipts/`.
- Fixtures (experimental): rnx2w -> `FIXTURE_cand_stack10rnx2w_kperm3.py` 55bf2f5e558b5e23ad86f328352cba82 (sha256 735c6b385a4b2e7b2b9105b17c9922deddc58489aa442e2443ef65de339cffb7),
  also from stack10, rnx, rnx2, c1b (c1b = the serving-port body, standalone MoE).
- H200 package (`h200_pkg/`, nothing run): `PREREG_KPERM3.md` f0a648962314e61ed5755d363a18b09b, `gate1_h200.sh`, `probe_states.py`, `build_receipt.py`, `gate2_prejudge.sh`,
  `make_expect_b.py`, `make_ab_manifest.sh`, `bandwidth_report.py`, `experts_per_shape.py`, `seal.py`, `PINS_gate{1,2}.json`.

## Evidence (all MEASURED locally; label = what it does NOT show)
- CPU (`receipts/cpu_{rnx2w,stack10,c1b}.json`, 28/28 each): permutation bijection; scale-block property for all (t, j, load group); CUDA gather formula == python map at all 256 positions;
  bitwise code and scale roundtrip of the packed stream read exactly as the stage loop reads it (transcribed decoder validated on the BASE packer first); every element sees
  sf[row, col//16]; full two-phase pipeline (gather, permuted rows, SwiGLU at position, permuted-K phase B) equals the logical expert to 1e-15 relative; one-hot on all 4096 inputs and all 4096
  phase-B positions bitwise; adversarial scales/codes; 4 mutations (no row perm, no gather perm, base scale layout, base packers) all detected. Layout level only.
- Device decode (`receipts/fx_decode_rnx2w.json`, sm_120 ALU only): the real load/dq4/scale-build/bmul2 statements of both stage loops, line-pinned from the CUDA strings:
  KPERM3-on-KPERM3-pack == BASE-on-BASE-pack in all 2,097,152 bf16 bits; both equal e2m1*e4m3*2^-62 (the epilogue's TWO62) with exact zeros. Does not cover wgmma, barriers, fences, timing.
- sm_90a compile (`receipts/preflight_*.log`, judge nvcc 13.0, preflight.py PASS, flags []): moe_fused (rnx2w fixture vs base) regs 96/96, spill 0/0, stack 0, MBAR 145, FENCE 53, BAR 61,
  ARR 66, HGMMA 512 unchanged; instr 24556 -> 23423, LDS 602 -> 506, LDG 269 -> 293 (+24: the gather), lds-after-arrive 64 -> 32. stack10: 23638 -> 22431; c1b: 23568 -> 22361.
  Instruction counts are compiler evidence, not time (a stage that is HBM-bound can hide them; the A/B reports effective bandwidth vs the byte floor for that reason).
  Opus's separate static census (ours 325 vs upstream 295 stage-loop instructions) is a diagnostic; exact-295 parity is not a goal and not a correctness argument.

## Not done / blockers
- Corrected base: KernelLab's repairs for rnx2/rnx2w (review `stack10rnx2_review_kimi_2026-10-31.md`) pending; then pin it in ALLOWED_BASES.json, regenerate with `--role candidate`, run gate 1.
- Nothing ran on an H200. Gate 1 / gate 2 / A/B need a fresh Yannic GO and independent review of the package (not claimed here).
- The decode estimate (~0.6 %, CLAIMED for the old path) is below the 1 % decode band: the J2v2 rule will most likely give UNRESOLVED/EQUIVALENT; pre-registered, valid result.
- J2v2 `routes` section / expect for the corrected successor must come from its owner; `make_expect_b.py` refuses templates.
- Not covered by this change and still needed for a serving port: c1b-based `make_port.py` must regenerate with the same deltas (the c1b fixture shows the anchors apply unchanged).

## Serving-portability argument
The change is weights-only relayout in prepare (lossless permutation of existing NVFP4 nibbles and scale bytes, same bytes, one WGS layout) plus an in-kernel gather of the same bf16 activations
in permuted order; no precision change, no new layout copy, no harness-only input, no state across calls. SGLang's `prepare_layer` of the port builds the same WGS copy via `_wgs_copy` / `_kperm_*`.
Router FP32 T<=8, no norm before TP allreduce and the BF16 boundaries are outside the touched code. Fallback (scale bytes outside the PRMT range) keeps the base's exact fallback and st['kperm3']=0.

## Do not
Use `FIXTURE_*` anywhere as a candidate; claim the instruction count as a speedup; promote exact-295 parity; edit the base files; relax any gate after outcomes.

## v2 follow-up (2026-10-31 later): review F1-F9 fixed in a NEW versioned package; READY FOR REVIEW, not approved, not run-ready
Source: `dev/research/kperm3_portable_review_sol_2026-10-31.md` (mapping/gather/ordering PASS; all gates NOT RUN-READY). v1 gates/prereg/receipts stay untouched
(only 3 incidental `__pycache__/*.pyc` of v1 MD5SUMS were deleted by cleanup); everything new is in `problems/decode_layer/kperm3_portable/h200_pkg/v2/`, `README_V2.md`,
`PREREG_KPERM3_V2_ADDENDUM.md`, `receipts_v2/`, `MD5SUMS_V2`. `ALLOWED_BASES.json` stays EMPTY; no fixture/candidate promoted; no change to any base, J2v2, shared soak/sanitizer helper.
- F1: `k3lib.check_candidate` (before any import, at Gate 1, Gate 2, A/B adapter): FIXTURE_ names, missing/fixture-role manifest, tool md5, base in the root-approved policy with a qualification
  receipt, regeneration under the CANDIDATE policy (`make_kperm3_v2.py --role candidate`, byte equality + edit report). Fixture and candidate bytes are legitimately identical for one base (no role header), so the barrier is
  manifest role + policy approval, not byte comparison (a first draft that rejected fixture-identical bytes also rejected genuine candidates; fixed).
- F2: scoped `soak2.py`: every deviation independently reference-validated, sealed budget (exhaustion = INVALID), NaN/KV = fail, synced expectations reference-checked, exact coverage, queue depth counted,
  true queued changing-input arm, eager failure / shape mismatch = INVALID; ambient SOAK_* env ignored.
- F3: Gate 2 consumes the sealed Gate 1 receipt (digest on the command line; every stage file verified); sanitizer rc must be 0 with `--error-exitcode 99`, a positive control per tool must give rc 99, T and launch
  coverage; trimmed-prepare sanitizer result is labelled diagnostic.
- F4: `runner.py` = same-process prepare + FINAL-state policy gate (owner expect: state keys, per-T build, bad phrases, mandatory phases, finite prepare budget) + re-gate after every capture/execution + late-load/thread guard;
  warm-up fail-stop; per-stage and outer timeouts with process-group kill.
- F5: release contract (`seal_v2.py`), external md5 anchor, full closure re-hashed before every stage, in every child before import, and at the end; launch manifest digest; runtime identities recorded.
- F6: `build_receipt2.py`: only the modules the processes loaded, tool rc, function coverage, STACK/LOCAL 0 and no LDL/STL in SASS (parser checked against real cuobjdump output).
- F7: strict expect schema (`validate_expect`), `derive_expect_b`, exact A/A keep list, Lt node identity, J2v2 qualification receipt required by the adapter.
- F8: `make_kperm3_v2.py`: family-bound optional marker (decode: exactly once; standalone: absent), AST Call/JoinedStr/Assign node binding, C++ function binding; output byte-identical to the 5 delivered fixtures.
- F9: `bandwidth_report2.py` strict; logical-minimum vs dispatched (re-read) bytes separately (chunk size an ASSUMPTION), DRAM UNAVAILABLE, '!' flag above the byte floor.
Evidence: `receipts_v2/selftest.log` (see README_V2.md). Dependencies still open: README_V2.md "Open dependencies". Do not treat any of this as a review or as qualification.

## v3 follow-up (2026-10-31 12:00-13:40 UTC): independent v2 review R1-R10 fixed in a NEW package; READY FOR REVIEW, not approved, not hardware-ready
Source: `dev/research/kperm3_portable_v2_review_sol_2026-10-31.md` (md5 cde65e89212c875a1f5b332dd4a1e391, NEEDS FIX). New: `problems/decode_layer/kperm3_portable/h200_pkg/v3/`, `README_V3.md`,
`OWNER_HANDSHAKE_V3.md`, `PREREG_KPERM3_V3_ADDENDUM.md`, `fixtures_v3/` (rnx3w fixture, NOT a candidate), `proposals/` (NOT-approved owner expect draft), `receipts_v3/`, `MD5SUMS_V3`.
v1 and v2 untouched. Accurate v1 audit: MD5SUMS still 52 lines (digest 8e8e7fc89bb5b6ce5a879339f12694cf), 3 incidental .pyc entries absent, 49 match - not recreated, not edited (my earlier "removed the
entries" wording was wrong: the FILES were deleted, the manifest lines remain). ALLOWED_BASES stays empty; no real candidate promoted; no hardware.
Reviewer cases reproduced at the ACTUAL boundaries (old v2 module loaded by path vs v3): residual-update 1000+1 vs +0.5 at the real `reference.check_implementation` (old judge ok / 0 reference calls;
v3 bad); 777 KV corruption in the real run_c_arm (old 150/150 ok; v3 fails); second synced replay with different ids (old accepts); alarm-parent descendant (old run_cmd alive; v3 dead); build alias
(old accepts); duplicate `_ma_ext` (old generator accepts; v3 rejects); stage-reuse Gate-1 / rc-only Gate-2 receipts (old verifiers accept; v3 refuse); the fallback marker (old derive requires kperm3=0 where it
is absent; v3 generator initializes it at the always-reached plan boundary, verified by AST on the rnx3w fixture); real rnx3w `_np_moe_backend` route mutation agent->marlin that the old 3-label gate cannot see.
Real finding while building the corrected-base test: for the marlin_only layer the per-T build KIND is T-dependent (tiny/tiny2/mid/main, real `_moe_kind`), and `moe_route` has one entry per kind - an owner expect
must list them (the proposal does); a naive {main: marlin} state makes the real `_np_moe_backend` raise for T <= 16.
Evidence: `receipts_v3/selftest.log` 149/149 (CPU-first; tiny fake graphs on the local GPU, real compute-sanitizer canaries), `receipts_v3/cpu_rnx3w.*` 28/28 layout checks on the rnx3w fixture,
`receipts_v3/preflight_rnx3w.log` (sm_90a compile only: regs 96, spill 0, instr 24556->23423 unchanged by the marker move). None of it is production qualification of anything.
Held dependencies: corrected-base base-only qualification + owner expect + root approval (KernelLab/root); J2 route policy consuming the backend/trace schema + J2 qualification + approval; production sanitizer
record or reviewed equivalence bridge; real profiler receipts; runtime pin; the real (non-dry) adapter path with J2's make_aa/mk_manifest is not exercised.
