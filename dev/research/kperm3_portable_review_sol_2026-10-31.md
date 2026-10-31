# Independent KPERM3 portable implementation review — Sol, 2026-10-31

Reviewed at 11:26 UTC (12:26 CET), with CPU-only fixtures. **Generator/layout delta: no mapping defect found in the delivered snapshots; guard hardening needed. Gate 1: NEEDS FIX. Gate 2: NEEDS FIX. A/B adapter: NEEDS FIX / dependent on a repaired, independently reviewed and resealed J2v2. Release: NOT RUN-READY.**

The empty `ALLOWED_BASES.json` and absence of a corrected, reviewed/qualified WGS-only base are intentional external blockers, not implementation defects. No complete candidate is delivered. The VM is STOPPED; weekend GO is revoked; every future batch needs fresh Yannic GO. This review neither requests that GO nor authorizes a batch. Ready for review does not mean ready to run.

Only this report was written in the repository. All CPU probes/results are under `/tmp/kperm3_sol_review.obeFl2/`. No GPU access, CUDA compilation, H200/SSH/queue, okc invocation, git command, installation, external message, candidate-module import or subagent was used. CPU g++ compiled extracted gather statements with host stubs; those are not CUDA compiler receipts. Existing source/fixture/package files were preserved.

## Severity-ranked findings

### F1 — HIGH / release blocker: the gates bypass the deliberate candidate/base qualification barrier

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/gate1_h200.sh:26-38`; `h200_pkg/gate2_prejudge.sh:18-28`; `h200_pkg/make_ab_manifest.sh:4-5,10-24`; contrast `make_kperm3.py:281-305` and `ALLOWED_BASES.json:1` (all paths under the same package unless fully qualified).

The generator's candidate CLI correctly refuses the current base. Gate 1 instead regenerates **with `--role fixture`**, compares only source bytes, and never reads B's manifest role, its `NOT_A_CANDIDATE_NEVER_TIME` flag or the approved-base policy. Gate 2 checks a supplied source hash and a log substring. The A/B adapter documents eligibility/gate prerequisites but does not enforce any of them. A `FIXTURE_*` input, or a renamed byte-identical copy of one, is therefore accepted by the Gate 1 pre-load boundary despite the empty policy. Filename filtering alone would not fix this because fixture and candidate source bytes deliberately have no role header (`make_kperm3.py:296-305`).

**MEASURED CPU proof:** `controls2/control.json` records the actual Gate 1 prefix through line 39 on a `/tmp` mirror with only line 24's hardware query omitted. With the sealed rnx2w base and fixture, all ten pins and regeneration equality pass and it prints `PRELOAD_ACCEPTED_FIXTURE`. No prepare or GPU stage ran. Separately, the actual generator `--role candidate` rejects that same base (`probe.json`).

**Fix direction:** validate a sealed candidate manifest, exact source/base/tool/diff identities, role and qualification receipts against the root-approved, pinned allowed-policy file before loading either arm. Regenerate under candidate policy; verify that A is the exact reviewed/qualified base and B is its exact delta. Gate 2 and A/B must consume structured, sealed prerequisites for those same identities. Do not add an allowed-policy entry as part of this review or treat current fixtures as candidates.

### F2 — HIGH / release blocker: Gate 2's delegated soaks can certify unchecked failures

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/gate2_prejudge.sh:29-35`; `problems/decode_layer/rebase/soak_vj.py:27-30,63-99,113-149`; `problems/decode_layer/rebase/lab/soak_change.py:49-61,77-108`.

These are inherited helper defects, newly relied upon by this package; they are not KPERM mapping defects.

- `soak_vj.run_queue` initializes `bad = not kv_ok`, then reference-checks mismatching outputs only while `nref < 40`. Once forty mismatches have passed the reference, every subsequent numerical/routing mismatch with matching KV slots is accepted, including arbitrarily wrong outputs and NaNs. It does not mark the remaining comparisons incomplete.
- `soak_change` prints an eager reference failure without adding it to `total_bad`. Its expected output can therefore be a consistently wrong candidate output. It also skips shape mismatches without invalidating coverage. After forty fallback reference checks, a wrong expert ID with small numerical error is accepted solely because `rr <= 0.02`; that is an unapproved routing/numerical relaxation. This changing-input loop synchronizes after each replay; it is not a changing-input queued stress test.
- Gate 2 forces `SOAK_REPS=2000` and `SOAK_SHAPES=scored`, but leaves `SOAK_SYNC`, `SOAK_POOL` and `SOAK_TOL` ambient. `SOAK_SYNC=1` turns the principal stress into synchronized replays and can still produce PASS. Shape-line count and an `ALL OK` token do not establish the required queue depth/comparison coverage.

**MEASURED CPU proofs:** `probe.json` executes the unchanged extracted `run_queue` with CPU tensors and a graph stub. Forty stub-reference-accepted mismatches followed by two outputs that would fail that checker return **zero failures, 42 ID flips, worst relative error 1.0, only 40 checker calls**. `change_fake.log` executes the actual complete changing-input driver with CPU fake modules: it prints **56 eager `FAILS reference` lines and then `CHANGE SOAK ALL OK`**. These are explicitly synthetic helper-boundary proofs; no production candidate was loaded.

**Fix direction:** fail or declare INVALID when a comparison cannot be validated; never grant unchecked mismatches or introduce a post-budget tolerance. Count every eager error/skip and require exact shape/replay coverage. Seal and hard-check queue depth, pool size and unchanged tolerances; record actual queued/synchronized counts. Establish independently checked synced expectations from fresh/reset workspace and output state, then retain inputs/outputs for the queued comparison while preserving the shared-workspace concurrency being tested. Add a genuinely queued changing-input arm if that is the gate's promised condition. No retry or poll-to-pass follows from a failure.

### F3 — HIGH / release blocker: the same-B Gate 1 prerequisite and sanitizer acceptance are not hard validated

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/gate2_prejudge.sh:27-28,36-45`; `problems/decode_layer/np2rr_v2b/san_w4.py:18-35`.

Gate 2 accepts any log containing `KPERM3_GATE1 VERDICT PASS_CORRECTNESS B=<hash>`: it does not validate a unique terminal verdict, stage results, gate/prereg/pin identities, A identity, candidate role, final closure, or a hash-bound receipt. A stale, concatenated or hand-written line is sufficient. This fails the explicit prerequisite of a valid Gate 1 result for exactly this B and package revision.

The sanitizer stage stores `r=$?` and never tests it. It omits `--error-exitcode`, accepts an arbitrary zero-error substring plus nine PASS lines, and does not establish that `moe_fused` was actually instrumented on all intended routes. `san_w4.py` monkey-patches four prepare functions to no-ops, runs only eager cases, records only an RR hint, and has no final failing exit for semantic FAIL. It is a diagnostic altered-prepare driver; its result cannot stand in for production path qualification. Existing shell FAIL-line rejection is useful but does not repair the return-code or route gaps.

**MEASURED CPU proof:** `controls2/control.json` runs the unchanged shell acceptance segment with a synthetic nine-PASS/zero-error log and **`r=124`** (timeout). It accepts and prints `synccheck: 0 errors, 9 PASS`. No sanitizer or GPU ran.

**Fix direction:** consume a structured Gate 1 receipt sealed to B, A, policy, prereg and full dependency closure, and verify every mandatory stage and terminal status. Require sanitizer rc 0 with a verified nonzero error-exit code, exact case counts, expected kernel-instance coverage and final route/module receipts for T=1,2,3,5,8,12,16,128,256. Keep any trimmed-prepare/test-hook result explicitly diagnostic and ensure those hooks cannot yield a production-valid receipt. A killed/failed tool is INVALID even if earlier output looked clean.

### F4 — HIGH / release blocker: path/prepare qualification is detached from the correctness and soak processes

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/probe_states.py:54-85`; `h200_pkg/gate1_h200.sh:40-67`; `h200_pkg/gate2_prejudge.sh:29-43`; `problems/decode_layer/local_check.py:211-238`.

The separate four state probes check only `kperm3`, `moe_layout`, and `ma_ok`, **before** their shape captures. They record elapsed prepare time without a finite/budget bound. They do not inspect actual per-T backend/build, bank/layout lifetimes, checked build/T coverage, late/error builds, imports/JIT activity or post-capture state. The two full 32-case correctness processes, all soak processes and sanitizer processes have no corresponding final path gate. A later process can silently use Marlin or another fallback and pass numerics while the earlier probe's `wgs_only` marker remains true in a different process.

Warm-up return codes are expressly ignored. Gate 1 has no timeout on any prepare/check/build stage or total job; “~35–45 min” is an estimate, not an envelope. Gate 2's stated child caps sum to **12,600 s = 210 min** (CLAIMED cap arithmetic: 5,400 + 2,400 + 2×2,400), before setup/finalization; no concrete outer release/budget is delivered. These correctness gates do not need performance A/A, nsys or P4, but they do need the intended condition, bounded attempt and INVALID semantics.

**Cheapest proof:** follow the actual subprocess boundaries at the cited lines. No `probe_*.json` is consumed by `local_check`, `soak_vj`, `soak_change` or `san_w4`; none of those calls receives a sealed route policy. An ordinary inherited prepare fallback is a concrete false-qualification scenario without any malicious source mutation.

**Fix direction:** apply the corrected base owner's explicit allowed-policy contract to the **same process and final state** that captures/checks each shape; reject unexpected paths immediately and recheck after capture/execution and in independent receipt analysis. Require measured finite prepare/budget facts, completed mandatory validation, empty late/error compiler activity and no late imports/builds. Fail-stop on required warm-up failures. Supply stage and outer timeouts covering the entire one-attempt chain and finalization, with honest runtime estimates; timeout means INVALID.

### F5 — HIGH / release blocker: package closure is checked once and is not anchored by the gate launcher

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/seal.py:13-23`; `h200_pkg/gate1_h200.sh:25-35,68`; `h200_pkg/gate2_prejudge.sh:18-28,45`; `h200_pkg/make_ab_manifest.sh:22-24`.

The ten-entry gate pin sets correctly include the direct checker/reference/checks/nvfp4 chain and generator/AST helper. Both sets match the current files. But the scripts trust the current `PINS_gate*.json` without an expected pin-set hash, do not pin their own launcher, allowed policy or qualification/expect receipts, and never recheck candidate/dependency bytes at the end or before later subprocess loads. The prereg checksum is read from another mutable adjacent file. `MD5SUMS` is valuable review closure, but neither job verifies it against an externally fixed package digest. Thus editing dependencies and updating their local pin entries, or changing B between the initial check and a later import, is not rejected by the promised sealed contract.

The A/B adapter adds no KPERM generator/policy/prereg/analysis pin closure or gate prerequisites to the J2 manifest. Its current J2v2 dependency is actively evolving and remains outside this review's approval; do not infer acceptance of inherited SOL/route/profile changes from the KPERM source seal. SOL is an A/B dependency, not something missing from a numerics-only Gate 1 check.

**Cheapest proof:** compare the lists in `seal.py` with the files each wrapper opens/executes, then inspect the absence of final verification. **MEASURED CPU:** all currently declared entries match (`probe.json`); the defect is omitted/unanchored closure, not a detected hash mismatch.

**Fix direction:** seal a complete launch manifest before data, pass/assert its digest from the release contract, and check its mandatory dependency membership plus hashes before loading and at finalization. Include scripts, policy, candidate/base manifests/qualification, expects, generator/helper and analysis dependencies. For A/B, include the fixed/resealed J2v2 and full local SOL transitive closure (including `h200/replica_core.py`, decode TASK and SOL implementation/registry), plus the bandwidth/expert analysis inputs. Record external runtime/toolchain/module identities where relevant; do not simply re-hash whatever happens to exist after outcomes.

### F6 — HIGH for the advertised build gate: scanner accepts stale/unrelated objects and does not prove no spills

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/build_receipt.py:12-37`; caller `h200_pkg/gate1_h200.sh:66-68`.

The scanner searches an entire shared cache by glob, labels B by `_kp3_`, and passes when **any** matching B function has `STACK:0`. It has no association with A/B source hashes, effective defines, loaded module path or this run; A need not be present. It ignores cuobjdump's return code and `LOCAL`/actual spill evidence, and only gates stack for objects whose path contains `_kp3_`. Stale successful objects can therefore satisfy the receipt when the intended build is absent, misidentified or failed. Stack frame size alone is not the stated spill-load/store gate.

**MEASURED CPU proof:** `controls2/build_scan.json` was produced by the unchanged scanner on one empty, unrelated stale-named `.so`, with a mocked cuobjdump result **rc 1**, `STACK:0`, `LOCAL:64`. The scanner exits **0**. This tests parser/control flow, not the installed H200 cuobjdump or a real binary's spill behavior.

**Fix direction:** take exact loaded module paths and source/flags/architecture hashes from each arm's final prepare receipt; inspect only those artifacts, require successful tools and complete expected function coverage, and gate actual spill loads/stores/local allocation with an appropriate verified compiler/SASS receipt. Report registers separately. Reject stale/missing/ambiguous/failed evidence.

### F7 — MEDIUM / adapter policy defect: “owner-confirmed expect” is not checked

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/make_expect_b.py:10-20`; `h200_pkg/make_ab_manifest.sh:10-24`.

The expect helper rejects certain uppercase words, but accepts `{"state":{}}`, a missing routes section or arbitrary unconfirmed policy. It then fabricates `kperm3=1, moe_layout=wgs_only`. The adapter accepts any `KEEP_EXT_LIST`, and its comments are the only linkage to the corrected base owner, Gate 1/2 or the intended two shared Lt extensions. A future sealed manifest can faithfully seal an insufficient policy.

**MEASURED CPU proof:** the actual helper accepted `{"state":{}}` and wrote `controls2/made_expect.json`. This is a policy-boundary proof; no J2 job was executed.

**Fix direction:** require a reviewed, hash-bound expect schema with explicit per-T allowed routing/build/dispatch and layout/fallback/prepare facts; validate all mandatory sections and bind it to the exact approved base. For stack10-family A/A require precisely `muse_cublaslt_v1,gld_cublaslt_f32_v1`, reversible A/AA identity, and byte-identical complete Lt source/flags/cache identity across A/B/AA. The delta leaves `tt_lt__LT_CPP`, `tt_lt__lt_build` and `_gld_lt_prepare` unchanged in these snapshots, but the final regenerated candidate and A/A still need that exact check and H200 receipts.

### F8 — MEDIUM / generator guard defect: duplicated optional anchor is silently skipped; some Python edits have no expected node

**Sites:** `problems/decode_layer/kperm3_portable/make_kperm3.py:194-217,219-239`; `kperm3_ast.py:49-89`.

Mandatory anchors do reject duplicates, and `_wgs_copy` code/scale edits validate the function name. The optional state-marker edit, however, handles **both zero and multiple** occurrences as “anchor absent,” allowing generation without the advertised marker. The w13 callsite guard requires only “some one function,” not the expected function for the selected base; helper/name edits similarly do not bind a specific expected Python node. The CUDA edits are constrained to the unique source-string AST node but do not independently identify a C++ function node. This is weaker than “each anchor exactly once inside the expected node.”

**MEASURED CPU proof:** duplicating the real rnx2w state-marker anchor in `/tmp` yields a successful generation with `py_state_marker` marked skipped. Renaming c1b's actual `prepare` to `wrong_expected_node` still generates successfully. Duplicating the mandatory code-pack anchor correctly raises `anchor matched 2 times`; renaming rnx2w `_ma_prepare` without removing its optional marker is correctly rejected. See `probe.json` and `controls2/control.json`.

**Fix direction:** make optional applicability explicit per approved base family; permit zero only for the designated standalone family and reject duplicates everywhere. Bind callsites/helper/name replacements to exact AST nodes and genuine call/string syntax rather than unrestricted text inside a function. Preserve support for rnx2w's two legitimate w13 callsites. These are guard failures; no delivered fixture mapping is shown wrong by them.

### F9 — MEDIUM / evidence defect: bandwidth readout omits re-read accounting and accepts missing coverage

**Sites:** `problems/decode_layer/kperm3_portable/h200_pkg/bandwidth_report.py:30-55,66-95`; `h200_pkg/experts_per_shape.py:18-24`; `PREREG_KPERM3.md:35-41`.

The constant **28,311,552 B/expert** is the correct one-layout logical weight payload. The code clearly labels DRAM counters unavailable and does not invent gather-only time, which is good. But it multiplies reference distinct experts by that constant for **both arms**, omitting effective per-arm expert/job/split/chunk re-read accounting. Legal near-tie routing may differ; the helper explicitly calls equality CLAIMED. Missing shapes/kernels become zero/NaN or are averaged as zero across missing runs, arbitrary `--iters` controls normalization, and none of these conditions invalidates the report. A >4.8 TB/s logical-rate flag is called a data error in the prereg, although reuse/cache residency or an incomplete byte model must also be considered.

**Cheapest proof:** `mean_runs` unions shapes and supplies zero for absent entries; `main` prints NaN when `moe_fused` is missing and returns success. No trace fabrication is needed to see the acceptance gap.

**Fix direction:** validate both arms' range/replay/kernel/stream coverage and positive finite measurements; bind normalization to trace receipts. Report distinct-expert logical minimum separately from actual dispatched logical/re-read bytes (and their assumptions), per arm. Keep actual DRAM **UNAVAILABLE** without separately collected counters. Label profile-based MoE rates as such; clean graph timings remain the runtime comparison. A rate above a nominal floor warrants checking the model/trace/cache condition, not an unsupported conclusion. Keep aggregate `moe_fused` delta as aggregate: no gather-only time is identifiable here. The mandatory per-operation execution/wait/reason/floor ledger and measured lane diagram still depend on the fixed J2v2 analysis; this adapter does not deliver them.

## Generator, layout and synchronization evidence verdict

**PASS within the source/CPU delta scope, subject to F8; not a complete candidate approval.**

- **MEASURED CPU:** applying the actual generator twice to every delivered base gives deterministic bytes/edit reports and reproduces all five fixtures byte-for-byte. rnx2/w each rewrite two w13 callsites; stack10/rnx/c1b each rewrite one. Mandatory duplicate-code-anchor rejection and empty-policy candidate rejection pass. AST parsing/extraction never imports a candidate.
- **MEASURED CPU:** the full supplied rnx2w suite was rerun and awaited: **28/28, zero failures, 68 s** (`/tmp/kperm3_sol_review.obeFl2/cpu_rnx2w.{log,json}`). The sealed existing stack10/c1b receipts each record 28/28 and zero failures (`receipts/cpu_{stack10,c1b}.json:153`); those two numerical suites were inspected, not rerun here. The decoder validates its transcription against the base first. Its hardcoded CUDA-gather formula is not an actual gather-source test; the independent check below fills that review gap.
- **MEASURED independent CPU source proof:** `gather_probe.py` extracts the actual emitted `kperm3_woff` and both `wgs_gather` bodies, compiling their load/store loops as ordinary host C++ with thread/grid/load stubs. Publication instructions are deliberately outside this CPU address test. Both `OKC_GATHB=0` and `4` pass **144 cases and 55,148,544 scalar checks each**, with grid sizes 1/3/132, zero/one/two jobs, row counts 0/1/7/8/9/31/32/33/63/64/65/127/128/255/256/384, all stage/input columns and padding-sentinel checks. An actual emitted address mutation `xs32 + 96 -> +95` fails at row 0, position 6. `gather.json` retains results. This includes one expert/job and empty job sets at address level; it does not claim the full device kernel's zero-expert routing was run.
- The independent expected mapping uses fragment/scale-block coordinates: for position `p=16s+c`, `k=16*(4*((c>>1)&3)+(s&3))+4*(s>>2)+(c&1)+2*(c>>3)`. It agrees with the actual packer map. For each `(t,j)`, every load group has `k//16=4t+j`. The 8-byte scale read spans offsets 8192..9215 within each 9216-byte piece; all four groups reuse the same logical scale pair. Code reads remain in their original 8192-byte area. Temporary repack tensors are prepare temporaries; the delta creates no extra retained full layout.
- **MEASURED CPU:** actual extracted `_kperm_codes` preserves nibble identities at K=256/512/4096/4352, rejects non-stage-aligned K=2/254/258. The complete `_wgs_copy` is still specialized to the fixed 4096 expert width; nearby **token** counts do not imply arbitrary expert widths. Actual `_ma_prepare` executed with tiny CPU spy packers confirms both branches issue all 32 w13 calls with the coupled permuted rows and all 32 w2 calls with unchanged rows; post-norm tensor identity is retained. This is callsite/lifetime tracing, not a 32-expert allocation or device test.
- W13 gate/up rows stay paired for the same logical intermediate column. Phase A's unchanged epilogue writes that column at the corresponding permuted position; phase B's permuted codes read the same intermediate. Output rows, global-scale selection and post-expert norm weights remain unchanged. A CPU test with nonuniform gate/up data and three nontrivial expert scales confirms permutation commutes with gate/up GEMM BF16 rounding, SwiGLU and BF16 intermediate rounding. The existing two-phase FP64/mutation/onehot suite supplies the larger packed-data proof. Those tests are layout evidence, not a substitute for actual BF16 WGMMA numerics.

**Actual ordering, not fence counts:** in `fixtures/FIXTURE_cand_stack10rnx2w_kperm3.py`, changed gather reads at **8182-8184 and 8202-8203** still feed the same per-thread xA stores at **8191/8204**. Those stores precede every writer's global-proxy fence **8209**, CTA synchronization **8210** and release publication **8216**. The unchanged x producer acquires `xready` / `doneAs` at **8130/8133**, issues its global-proxy fence **8136**, then bulk-copies at **8137-8139**. Phase-A BF16 xB stores remain **8238-8241**, followed through unchanged `wgs_flush` by each writer's global fence and warpgroup barrier **8271-8272**, then doneAs release **8276** (split-fixup epilogue publication **8325-8327** also unchanged).

The changed shared scale load **8371**, generic code loads **8368/8377** and their register copies remain after weight-full wait **8355** and before **each reader's** WAR fence **8379**, warp synchronization **8380**, then lane-0 weight-empty arrival **8381**. Hoisted scales remain in registers across all four groups; no shared read was moved after slot release. X slots are released only through the unchanged WGMMA wait/empty sequence **8415-8418,8433-8434**. `wgs_xproducer`, `wgs_epi_tile`, `wgs_flush`, `wgs_range`, `wgs_phase` and fallback pack/build/dispatch functions compare byte-identically against the base (`preservation.json`). The zero-job range guard remains **8507**; an empty gather has R=0 and never dereferences a job. The source delta leaves the global/shared storage states and publication/consumer ordering intact. **This establishes preservation of the audited source protocol, not a new formal synchronization proof, race-safety certificate or H200 result.** No uncertain new PTX guarantee is used to replace a missing fence.

Generic non-PRMT decoding/packing and suffix selection are byte-identical; only WGS buffers change. The layer keeps `ma_sfx` and `(kind,suffix)` lookup, and the new `_kp3_` extension namespace separates the changed MoE source from A. No new cross-layer cache-key defect was found. Concurrent/reentrant preparation, ambient module globals and the known base fallback/layout problems are not newly qualified. In particular, old rnx2w can still retain multiple layouts/bank as described by `dev/research/stack10rnx2_review_kimi_2026-10-31.md`; preserving that fallback exactly does **not** satisfy the one-layout rule. The corrected successor must repair and qualify it in both PRMT states. Do not force its future contract to retain an obsolete multi-layout implementation merely to match the current probe's `rnx` label.

## Existing ALU/compiler receipts

**Existing MEASURED receipts, inspected and hash-verified, not rerun:** `receipts/fx_decode_rnx2w.log:7` records **2,097,152 equal BF16 logical elements** between base-on-base-pack and KPERM-on-KPERM-pack; `receipts/fx_decode_rnx2w.json:2-4` records reference success and the `2^-62` constant. `fx_decode.py:35-51,82-137` extracts/pins the real dequant/scale ALU statements into a separate kernel. This is useful sm120 dequant/packing evidence, not actual sm90a WGMMA/gather/barrier execution.

`receipts/preflight_rnx2w.log:34-40` and its preflight JSON identify nvcc 13.0, flags `[]`, WGS regs **96**, spill loads/stores **0/0**, stack **0**, instructions **24,556 -> 23,423**, LDS **602 -> 506**, LDG **269 -> 293**. The higher LDG count reflects the changed gather; the schedule and critical-path/resource effects remain unmeasured. Identical barrier/fence counts are only a census; the ordering analysis above is the relevant source check. C1b and stack10 compilation receipts remain fixture-specific. No speed, HBM bandwidth or H200 correctness follows from these numbers.

## Gate and release disposition

Gate 1 has useful structure: fresh output refusal, actual byte regeneration, declared direct pins, both scale-switch conditions and the full 13 judge + 12 scored + 7 nearby shape list. `local_check.py:224-229` does eager plus fresh-input graph checks; 32 outer PASS lines plus `ALL OK` and rc 0 are consistent with its implementation. Graph failure leaves an outer PASS prefix but also causes rc 1 / `SOME FAILED`, which the wrapper rejects. The scale-byte mutation at `probe_states.py:55-61` modifies an actual newly generated weight tensor before prepare; both candidate and independently implemented reference receive those same logical weights. No routing/precision tolerance is relaxed there and no second original weight layout is supplied to the candidate. Its limitation is route/layout qualification and lack of evidence that the perturbed expert/scale contributes materially to checked outputs, not use of mismatched logical reference weights. A future boundary test should include both lower/upper PRMT edges and ensure an exercised expert/column, using independently checked expectations. F1/F4/F5/F6 prevent the advertised Gate 1 PASS from qualifying a candidate now.

Gate 2 retains input/output tensors in its principal pool and tests shared-workspace interleaving; synced initial outputs are checked against the reference. It has fresh output refusal and fixed principal replay count. F2/F3/F4/F5 nevertheless make the claimed pre-judge qualification invalid. Fix and reseal the actual helper closure; do not merely strengthen the grep tokens. Correctness failures, missing conditions, failed tools or exhausted budgets cannot become a valid performance/numerics result.

The A/B adapter is a **recipe**, not a released comparison. Depend explicitly on a corrected, reviewed/qualified WGS-only A; exact candidate regeneration/role/policy; valid exact-hash Gate 1/2 receipts; a repaired, independently reviewed and resealed J2v2 including SOL/route/profile/analysis closure; exact allowed-policy expects after final prepare/capture; A/AA reversible loader identity and both shared Lt sources/flags; fresh directories and a concrete bounded release contract. The prior J2v2 review remains NEEDS FIX; this report does not duplicate it or certify subsequent in-progress changes. No new J2 manifest/job was generated here.

Retain the preregistered **1% decode floor**, A/A validity and raw plus A/A-corrected CI tests. The adapter requests 8 balanced blocks and 30 reps; it must not silently change the inherited estimator/thresholds. A claimed ~0.6% effect is below that floor. `EQUIVALENT` means the valid predeclared evidence lies within the equivalence band; `UNRESOLVED` means neither superiority/inferiority nor equivalence was established. Neither means a speedup. No after-outcome resealing, reroll or renamed extra draw is authorized.

## Reviewed identities and final closure

| Artifact | Actual MD5 |
| --- | --- |
| `MD5SUMS` | `8e8e7fc89bb5b6ce5a879339f12694cf` |
| `make_kperm3.py` | `df0a2f6eeb01ca4795c40e2942400ead` |
| `kperm3_ast.py` | `f28fe042b04428143654b286db7aeda8` |
| `check_cpu.py` | `3a8b3f4e562c5257795f06fa9dbdd547` |
| `PREREG_KPERM3.md` | `f0a648962314e61ed5755d363a18b09b` |
| `ALLOWED_BASES.json` (empty `bases`) | `433bf202dc1b1aa39dc32d5a68477a30` |
| `gate1_h200.sh` | `fd91af30250e2b349f543af55b96ca61` |
| `gate2_prejudge.sh` | `805cc388e52876f91ac527b825209f4a` |
| `PINS_gate1.json` | `8d0af2fd126f8a2fc33853c5917b4f08` |
| `PINS_gate2.json` | `044f97f224881c32aa6cb0893ede5c21` |
| rnx2w base | `ae0e81fbe59dafdd818c769df12174a2` |
| rnx2w KPERM fixture | `55bf2f5e558b5e23ad86f328352cba82` |
| rnx2 KPERM fixture | `8b2471dc40969903e0b13c68bbb01088` |
| stack10 KPERM fixture | `585e935d066169b618607fd205337cf7` |
| rnx KPERM fixture | `4b1a79da23dd78c844660cdde7777094` |
| c1b KPERM fixture | `0ef0cb0f26b2263fbd11950b0115ce36` |

Rnx2w fixture SHA256: `735c6b385a4b2e7b2b9105b17c9922deddc58489aa442e2443ef65de339cffb7`. All held Python and shell scripts parse. All own CPU jobs were awaited. Package `md5sum -c MD5SUMS` passed before review; final recheck is recorded below. No allowed base was enabled, candidate promoted, base problem repaired or job released.

**Final verification:** `md5sum -c MD5SUMS` passed again for all **52 entries**; the manifest digest remains `8e8e7fc89bb5b6ce5a879339f12694cf`. `/tmp/kperm3_sol_review.obeFl2/md5_after.log` records the check. The package closure was unchanged throughout this review.
