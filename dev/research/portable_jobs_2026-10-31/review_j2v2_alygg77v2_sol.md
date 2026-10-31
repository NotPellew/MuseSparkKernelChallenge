# Sol re-review: J2v2 and alygg77 A/B v2

Read-only implementation/spec review; only this report is a repository write. CPU fixtures are under `/tmp/review_j2v2_sol_cpu/`; the supplied selftest retained `/tmp/j2v2_selftest.S7is/`. No GPU, SSH, queue, okc, git, install, external message, subagent, implementation edit, or live box operation was performed. Others' work was preserved.

Review timestamp: **2026-10-31 10:45:57 UTC / 11:45:57 CET**, from `date -u` during this review.

## Earliest next-job verdict

| Package | Harness verdict | Release verdict |
| --- | --- | --- |
| Shared `portable_jobs_2026-10-31/j2v2/` | **NEEDS FIX**, findings B1–B3 below. The CPU failure chain is substantially repaired; keep2 A/A identity passes the reviewed CPU loader test. | **NOT RUN-READY**. The stack10-vs-rnx2 manifest is an intentionally rejected **TBD placeholder**, not a runnable candidate comparison. |
| `alygg77_ab_2026-10-31/v2/` | **NEEDS FIX**, because it uses that same harness and its B gate has the additional B1 compose-policy gap. | **NOT RUN-READY**, despite complete matching top-level pins. After fixes/reseal and release prerequisites, it can be a **full-source diagnostic comparison only**. |
| J2' rnx2-vs-rnx2w | Recipe only; no reviewed concrete manifest or A/A artifact for that A. | **NOT RUN-READY**. Build/review/seal the complete manifest before outcomes; do not substitute paths or expectations afterward. |

Root need not wait on unrelated candidate builds to act on this verdict. The shared fixes below are independently reviewable. The scoped weekend GO already exists under the price guard; this report adds **no new user-permission requirement**. It grants no D1 waiver, judge check, withdrawal or submit.

## Identity and supplied material

Read `TASK.md`, decode `TASK.md` including Rules, root/decode `AGENTS.md`, `h200/spec/RUN_TEMPLATE.md`, `dev/kb/recovery_box0762_0765_2026-10-31.md`, both original Sol reviews, the 1137 trigger note and full 1136 handoff. The recovery evidence was used with its stated warm-SGLang, numerics-only and unexecuted-integrity boundaries; it supplies no new performance or portability qualification.

**MEASURED CPU hashes:**

| File / closure | Full MD5 / result |
| --- | --- |
| 1136 full handoff | `d7a3a12c4c78166e95b996aaa5356ab4` |
| Original portable-jobs review | `3b2db55139e792a5eb0487d0889068b1` |
| Original alygg77 review, `alygg77_ab_2026-10-31/review_sol.md` | `2c3328a33194b4669a29cd63c3364dc3` |
| J2v2 `MD5SUMS` | `b88deb0d2d47310cc09a0d8ddc868707`; **22/22 listed files match** |
| `PREREG_J2v2.md` | `50f287190157f71b963ad51e669caaed` |
| `PREREG_J2v2_ADDENDUM1.md` | `c6e4afb6a7cccb7a052680b345cb4a66` |
| alygg v2 `MD5SUMS` | `b1dd0ede3d9cb278f29f887107ae44d9`; **4/4 listed files match** |
| alygg v2 `box_job_v2.sh` | `8624f58a43d18dff62b60e67ec8292df` |
| alygg v2 manifest | `424f820e2a73a22e7e67cd188a55e405`; **all 22 combined manifest pins match** |
| A stack10 / B alygg77 / AA keep2 | `1c7a451ee56156b7d8ca58f37b3cdf97` / `b0efa5047bf805ee423581472309ba7c` / `5febaab3df91a884a819969066130d1b` |
| J2v2 stack10-vs-rnx2 placeholder | `8f72118a507d8e940b3d86be1ab943d6`; actual `load_manifest` rejects B's `TBD` hash before GPU work |

These are filesystem/source identities, not H200 execution attestations. A passing listed manifest does not establish complete source closure; see B2.

## Severity-ranked findings

### B1 — HIGH / BLOCKER: final-state gates still admit different actual projection/compose routes

**Locations:** `j2v2/expect/expect_stack10.json:2-3`, `j2v2/expect/expect_alygg77.json:2-5`, `j2v2/abjob_common.py:98-105,112-125,137-164`; stack10 candidate `:16120-16151`, `:16759-16775`, `:13596-13609`. Paths prefixed `j2v2/` here are relative to `dev/research/portable_jobs_2026-10-31/`.

The repaired driver does gate immediately after the **complete** prepare, separately for A/B/AA (`ab_block_r.py:109-130`). However, the selected keys do not fully certify its designed backend. `v18_ok=[o,qkv,un]` certifies numerical acceptance of the v18 wrapper, whose own fallback is SGLang GEMM. `tt_lt_prepare_cublaslt` silently skips an un-restorable plan (`:16131-16132`); `_np2b_v18_kernel_fn` calls `sglang_gemm` when the plan lookup declines. That can leave `v18_ok` correct and every current expect key satisfied while the timed implementation changes. `receipt_of` summarizes the `(kernel_fn, s18)` v18 tuple as `<tuple len 2>`, so even the full receipt conceals its nested plan set. The current gate catches an extension exception / gld loss; it does not catch every valid-numerics fallback inside v18.

**MEASURED CPU cheap proof:** `lt_fallback_probe.py` extracts and executes the unchanged `tt_lt_run_cublaslt` and `_np2b_v18_kernel_fn` with CPU sentinels. At unpooler T=128 and `new_lt.configs={}`, the actual wrapper returns `SGLANG_FALLBACK`; the current stack10 gate returns `[]` with its other prerequisites held fixed. This is a control-flow proof, not a measured H200 failure or GPU numerical result.

Alygg's expect checks presence of modules/router weights and equal nonzero Lt-plan/status **counts**, but no actual plan-key set, status values, `mm_pick`, `compose_graft_enabled`, or `compose_boundary_warps`. Its pinned prepare explicitly chooses compose variants (`cand_alygg77_decode.py:12316-12347`), and dispatch consumes those choices (`:12733`, `:12938`, `:13745-13747`). Different allowed tuner outcomes can therefore be compared without any hard check that their captured routes match the experiment's intended ones. A fabricated one-plan receipt with changed/missing compose fields also passes `gate_receipt`; that fixture demonstrates the gate's scope, not that pinned prepare naturally produces every fabricated state.

**Fix direction:** expose and assert the nested v18 route/config identities for every affected T/layer, not just wrapper correctness; seal the intended alygg plan keys/status and compose/router policy, or an explicit predeclared allowed-policy contract. Validate the same route receipts after capture/timing and in analysis/profiling. In `nsys_drv.py:47-68`, reject a failed prepare gate immediately rather than capturing all graphs first; recheck actual state after capture as the clean driver does. Do not edit candidate math to make the control pass.

### B2 — HIGH / BLOCKER: the SOL correctness closure is still not sealed before loading

**Locations:** `j2v2/abjob.py:24-42,224-232`; alygg v2 manifest `:45-63`; `h200/sol_check.py:35-53`; `dev/tools/sol_gate.py:44-48,109-143`; `h200/replica_core.py:216-235,327-331`.

The new manifest seals the direct driver/checker/reference files, but not `h200/replica_core.py` or decode `TASK.md`, both used to derive SOL acceptance. `sol_check` checks its three immediate dependency pins only **at the end of the job**, not before candidate loading; those assertions also omit `replica_core.py` and TASK. Thus a changed floor implementation can pass every asserted manifest pin and weaken the final semantic gate.

**MEASURED CPU mutation proof:** `sol_closure_probe.py` copies the small SOL/reference closure into `/tmp/.../sol_mirror/`. With all timed samples set to 1 us, the unchanged mirror returns **FLAG, rc 1, 24 SUSPECT_FLOOR rows**. Changing **only the unpinned mirror `h200/replica_core.py`** to return tiny nominal floors yields **SOL_GATE PASS, rc 0**. Every copied file covered by the existing declared pins remains byte-identical; no repository file was mutated. `sol_closure_probe.log` retains the result.

**Fix direction:** add the complete local SOL dependency closure, including `replica_core.py`, the three existing SOL pins and the decode TASK floor contract, to mandatory pre-load and final manifest checks. `replica_core.py` observed hash is `bd3aaa325945d730d6f1e399477ead6d`; decode TASK is `3963fc44f76d1c066e966264b472f938`. Rebuild/reseal manifests after the harness changes. Hash match alone does not replace semantic review.

### B3 — HIGH / BLOCKER: mandatory profile acceptance allows semantically empty/invalid evidence

**Locations:** `j2v2/abjob.py:329-343`; `j2v2/nsys_diff.py:9-24,27-39`.

The orchestration requires a nonempty kern-sum CSV and an existing sqlite path, but does not require the promised NVTX CSV, a nonempty/valid sqlite database, the expected shape/replay coverage, or positive finite kernel durations. `nsys_diff.load` accepts float zero, negative and NaN values; any nonempty map satisfies its sole data guard. The job then sets `nsys=OK`. `sol_check` validates clean timing rows, not these profile totals, so it cannot repair that acceptance gap.

**MEASURED CPU cheap proof:** four CSVs containing the single row `noop,0`, then `noop,nan`, then `noop,-1`, each make the unchanged `nsys_diff.py` return **rc 0**, respectively printing zero, NaN and negative total times. See `source_and_gate_probe.log` and `kern_*.csv`. This is a fabricated export-boundary test, not a claim that the installed H200 nsys currently emits those rows. A truly header-only kern CSV correctly returns 2.

**Fix direction:** reject malformed/non-finite/non-positive profile measurements and validate the sqlite tables plus expected captured graph/range counts and both CSVs before accepting profiling. Keep failed/missing exports INVALID. Test those paths with CPU export fixtures, and reseal the changed code/manifest.

### S1 — MEDIUM / standing deliverable missing: per-operation time, waits and floors are not produced

**Locations:** `j2v2/nsys_drv.py:69-77`; `j2v2/nsys_diff.py:1-4,25-38`; `j2v2/abjob.py:265-299,329-343`; `h200/spec/RUN_TEMPLATE.md:17-19` and the user's AGENTS timing-report rule.

The mandatory separate **A1 B1 A2 B2** profiler structure is present, without an inner torch profiler. However, `nsys_diff` pools all 12 shapes and all 20 replays, includes the read-only flush reductions inside each range, groups by kernel name, truncates the report to 60 names, and never reads sqlite/NVTX output. It provides no per-shape/per-replay operation time, stream/queue identity, waits before/after with reasons, memory/compute floor, or lane diagram. No P4 sampler covers the profiling passes; only the clean blocks have `smi_timed.csv`. The rule “both B runs differ from both A runs by 2%” alone is descriptive repeat agreement, not a causal attribution of time moved.

**Fix direction:** consume the ranged sqlite activity to isolate replay kernels from flushes, retain all operations and stream/event dependencies, normalize by shape/replay count, derive floor comparisons with explicit missing/unknown causes, and generate the scripted time/wait/floor ledger and measured lane view. Record/gate profile clocks separately. The template calls attribution SHOULD-FIX; Yannic's stricter standing delivery requirement remains outstanding before treating these packages as fully ready. Raw sqlite availability is useful preparation, not the delivered analysis.

### S2 — MEDIUM: analysis trusts `gate=PASS` rather than rechecking side receipts

**Locations:** `j2v2/abjob_common.py:174-203`; `j2v2/abjob.py:283-285`; `ab_block_r.py:120-130,187-199`.

The clean pinned producer does reject its normal bad prepared-state paths. The independent validator nevertheless checks only the scalar gate/late-load fields; it does not require receipts, empty `gate_why`, prepare limits, or reevaluate the sealed per-side expectations. **MEASURED CPU:** otherwise-valid raw blocks with `gate=PASS`, empty receipts and a nonempty A or B `gate_why` are accepted. This is a fabricated raw-artifact inconsistency test; it does not establish that the unchanged driver naturally writes this inconsistency.

**Fix direction:** make analysis validate the actual side receipts/prepare facts against the pinned expects, preserving before/after route information. That completes the template's independent compare/analysis path check, rather than depending entirely on the producer's assertion. Add mismatched-receipt fixtures.

### S3 — MEDIUM: the bounded deadline is improved, but the profile reserve is not its cap sum

**Locations:** `j2v2/abjob.py:85-109,161-182,247-257,318-341`; `j2v2/run_job.sh:30`; `j2v2/QUEUE_LINES.md:5-11`.

**CLAIMED arithmetic from sealed caps, not runtime:** 2 warmups + 12 blocks + 4 profiles + 8 stats/exports + 4 analysis commands sum to **24,600 s**, excluding up to 840 s of the listed preflight caps, setup and termination grace. The internal deadline is 10,800 s; the proposed exclusive queue timeout is 11,700 s, including 900 s for SOL/finalization. Unlike the old scripts, `run()` clips stages to remaining budget and returns INVALID on exhaustion. Therefore the cap sum does **not** imply this script will run 24,600 s or silently pass beyond its deadline.

Still, `nsys_reserve=2400 s` reserves less than the **6000 s** sum of four profile+stats+export caps. Successful slow blocks may leave insufficient time for mandatory profiling. `nvidia-smi -L` and wrapper SOL have no individual timeout; the outer queue limit remains their final bound. A queue line is supplied, but there is no actual release spec supplied here to validate.

**Fix direction:** use an explicit supported success budget/reserve (or document that slow work intentionally makes this one attempt INVALID), bound preflight/SOL, and have root validate the concrete release spec/timeout. No retry is implied. The historical 0710 runtime is author-supplied context, not a measured runtime of these packages.

## Each original blocker / related condition

| Original item | Current disposition |
| --- | --- |
| Alygg B1: `b<i>.json` ignored by `block_*.json` merger | **Fixed.** `abjob.py:273` writes matching names; selftest verifies 6+6 files; `decide` rejects wrong merged block counts. |
| Portable B1 / alygg B2: failed stages or scorer crash finish rc 0 | **Fixed for exercised chain failures.** Mandatory child return codes are checked; missing/crashed/invalid analysis becomes one INVALID line, rc 3. Signals have cleanup. Profile semantic acceptance still needs B3. |
| Portable B2 / alygg B5: missing decode 1% floor | **Fixed.** `abjob_common.py:225-236` requires both raw and A/A-corrected CIs beyond 0.99/1.01 for a win/loss; separate A/A-center validity; explicit EQUIVALENT/UNRESOLVED. Synthetic 0.5% win no longer becomes B_FASTER. |
| Portable B3 / alygg B6: early/combined path strings | **Partly fixed.** Complete, side-specific prepare gates and post-timing checks are real improvements; designed dispatch coverage remains B1 and independent analysis remains S2. |
| Portable B4 / alygg B5: incomplete correctness/source sealing | **Partly fixed.** Direct local checker/reference/checks/nvfp4, harness/scorer/prereg/expect/candidates match and are asserted before preflight. SOL transitive closure remains B2. |
| Portable B5 / alygg B3: invalid raw blocks accepted | **Fixed for numerical/schema cases exercised.** Exact 12 shapes, identity/index/order/reps/run/arm hashes, true `ok` and `ok_after`, positive finite equal-length arrays, gate/late-load scalar checks. Rechecking actual receipts remains S2. No empty merged-result PASS was found. |
| Portable B6: failed late extension attempts invisible | **Fixed in this runner.** `_count` appends before invoking the original (`ab_block_r.py:30-38`); torch load/load_inline and tvm load_inline/build_inline covered, also in profiler capture. This is not a universal interception of every possible JIT API. |
| Alygg B4: reusable/overwritten results | **Fixed.** Wrapper refuses existing OUT; orchestrator atomically `os.mkdir`s it; outputs use exclusive creation. No deletion/reuse. |
| Alygg B7: P4 missing | **Fixed for clean blocks.** Supervised 100 ms sampler; pinned validator must exit VALID; INVALID/INSUFFICIENT rejected. No clock lock is requested and no 1980 target is used. Live supported-step readback remains root's box prerequisite; profile-clock gap is S1. |
| Alygg B8 / portable S4: timeout envelope | **Improved, conditional**, S3. Explicit exclusive 11,700 s proposal, internal 10,800 s deadline and child kill/cleanup; concrete release validation still belongs to root. |
| Portable S1 / alygg S2: optional, contaminated nsys | **Structurally fixed:** preflight mandatory, both arms fresh/interleaved, cudaProfilerApi ranges after prepare/reference/capture, no inner profiler; acceptance/attribution gaps B3/S1 remain. |
| Portable S3: no unchanged rnx2 / WGS-only parameterization | **Fixed as architecture**, not as delivered runnable comparisons. Manifest A/B/AA/expects allow side-specific policy; J2 is TBD and J2' still needs a new complete seal. |
| Portable S5: fake hooks look production-valid | **Fixed in exercised cases.** Fake without TEST is INVALID; test lines and pending verdicts are TEST-ONLY, output confined under `/tmp/`. |
| Portable J1-only B3/B4/B6, S2/S6 | **Not repaired/qualified by this J2 review.** This package does not rewrite the old J1 cold/receipt contract or establish any candidate prerequisite. Recovery's scoped J1b evidence remains scoped. |
| Alygg S1: full judge tests / multiple fresh seeds / graph suite | **Still not added, explicitly disclosed.** Checks cover 12 scored shapes with fixed per-shape seeds and graph outputs before/after timing, not the 13-test suite/nearby/fresh-input/long-soak matrix. Not sufficient candidate qualification. |
| Alygg S3: promised dependency install | **Resolved by explicit fail-stop preflight**, not installation: `tvm_ffi.cpp`, `sgl_kernel`. No shared-environment edit/install is present or authorized here. |
| N1: FREE / ratio / board formula | **Improved.** Explicit equivalence/unresolved rule; PREREG says B/A shape-geo statistic, not the decoder board's weighted time-sum formula. Final `geo` must be read with that B/A definition. |

## keep2: actual loader/cache path and A/A identity

**PASS, with H200 boundary retained.** Regenerating `make_aa.generate()` from pinned A produces the pinned AA **byte-for-byte**. Undoing the sealed header/trailer and seven loader-name replacements yields exact A bytes; no device math or guardrail was removed. The other two calls stay at the original names with identical complete source/flags: `tt_lt__lt_build` at stack10 `:16101`, `_gld_lt_prepare` at `:16706-16707`. Neither A, AA nor this driver sets side-specific extension directories/build_directory. They use the same default per-name cache. Renaming the other seven extensions supplies control isolation; sharing these two type-registering modules avoids double registration while each side still prepares its own weights/workspaces/plans.

Inspected installed torch's actual `load_inline -> _jit_compile -> _import_module_from_library` path, including `JIT_EXTENSION_VERSIONER`: source bytes, build arguments and build directory affect versioning (`.venv/.../torch/utils/cpp_extension.py:2110-2118,2155-2174,2217-2234,2805-2817`; `_cpp_extension_versioner.py:35-60`). It is not enough to preserve just the string name if the source/flags change.

**MEASURED CPU native-extension test:** `loader_probe.py` uses actual installed `torch.utils.cpp_extension.load_inline` on a tiny CPU-only pybind Context fixture, single-worker builds entirely under `/tmp/`. Same name+source loaded twice gives identical Context class and version 0. A renamed module with the same C++ class raises `generic_type: type "Context" is already registered!`. Same name with changed source bumps version to 1 and raises the same collision. No CUDA compilation or GPU work occurred. This validates the local loader mechanism, not the H200's uninspected installed torch/cache state or actual cuBLASLt preparation.

Source snapshots of present rnx2/w files (`6e47bc19e6871d9d35e0a66f95344e15`, `ae0e81fbe59dafdd818c769df12174a2`) have identical ASTs for the full `tt_lt__LT_CPP` assignment, `tt_lt__lt_build`, and `_gld_lt_prepare` versus A. These files are **outside this package's sealed candidate contract**; their existence is not delivery/qualification of J2. The runnable alygg manifest pins a different B and cannot enforce future rnx2/w source equality. The placeholder refuses B=TBD. A future sealed mismatch would normally version/re-register and hit the exception/bad-phrase/gld gate; there is no pre-load automatic source-equivalence check for these B extensions. Require the same source/flags/cache identity comparison on the final sealed candidates (or review an explicit module-local/renamed-type alternative), and verify successful actual H200 receipts. Do not silently alias changed source under a shared name.

## Interpretation and release dependencies

The full-source alygg-vs-stack10 arm changes attention, projections/glue/router policies, MoE code/layout, and prepare tuning together. After repair, valid output can establish a **whole-file diagnostic latency difference under the recorded prepared states**, scored shapes and clean A/A/noise protocol; profiling can describe associated operation differences. It cannot isolate KPERM's contribution, establish serving portability, prove a TP8/EP8 deployment gain, or imply a board-equivalent score. Nonportable shortcuts in board/upstream comparators remain diagnostic liabilities; they are not newly approved serving candidates or judge-check inputs.

An isolated **KPERM causal arm** needs the same portable parent, identical non-KPERM code/activation boundaries/router/layout count/dispatch, and only the matched lossless packing + kernel permutation changed, with exact source-delta review and A/A controls. A renamed extension alone does not create such an arm. If full-source alygg is faster, report it as a lead for isolation/porting, not as “KPERM wins.”

Root may release each concrete package only after: shared findings repaired and resealed; full executed pin closure checked before load; correct per-side route expects; applicable candidate reviews/qualification receipts for the exact hashes; complete manifest/A/A validation; local template prerequisites and concrete exclusive release/timeout validation; fresh result location; supported-step clock readback (never historical 1980 CLOCK_GROUPS), successful required warmup and ongoing weekend price guard. A diagnostic comparator's known nonportability must remain explicit. The stub-GPU check, H200 prepare/routes/clocks, full correctness suite, forced switch-state coverage and any applicable 2,000 queued-replay soak were **not run here**. This report does not invent passing candidate gates from the old recovery jobs or from on-disk rnx2/w files.

For J2': generate the A/A from the **sealed rnx2 A**, validate its reversible identity and kept-source contract, confirm separate rnx2/rnx2w expects including WGS-only layout receipt, create and review the entire new manifest/prereg contract and fresh OUT, then seal it before any data. New outcomes cannot justify editing that contract in place. All D1 conditions and separate authority for okc actions remain intact.

## Checks actually run

- `md5sum -c` on both package manifests; full supplied handoff/review hashes; actual combined alygg run-manifest pin check; actual J2 TBD rejection; byte-exact A/A regeneration/reversal.
- Supplied CPU `selftest.sh`: **rc 0, SELFTEST OK**. Syntax/py_compile, abstat selftest, faster/slower/equivalent/sub-percent control, A/A drift, false correctness, missing block, wrong order, negative/short samples, path gate failure, late load, child crash, bad P4, bad manifest/pin, existing OUT, TBD, A/A-rule mismatch, fake-without-TEST, 6+6 merge files and `sol_check PASS` covered. No production candidate was imported by those fakes.
- `bash -n` on alygg wrapper; shared wrapper covered by selftest. All bytecode/probe artifacts were directed under `/tmp/` or disabled.
- Focused additional CPU fixtures: actual pybind loader/versioner control; unchanged Lt fallback dispatch; weak alygg/analysis receipts; zero/NaN/negative nsys totals; isolated SOL closure mutation, as described above. Each CPU job was awaited through completion.
- No resource-heavy numerical rerun, GPU stub, live release check or box measurement. No kernel performance number is MEASURED by this review; fixture ratios/times are synthetic and all budget numbers are explicitly arithmetic/CLAIMED.

**Final: J2v2 harness NEEDS FIX; J2 placeholder INVALID/not executable; alygg77 v2 NEEDS FIX/not release-ready; J2' recipe not release-ready. keep2 A/A source/CPU-loader check PASS, subject to actual H200 path receipts.**
