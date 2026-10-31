# Independent KPERM3 portable v2 review — Sol, 2026-10-31

**NEEDS FIX / NOT HARDWARE-READY.** The source transformation reproduces the accepted mapping delta, and v2 closes several concrete v1 bypasses. It still cannot establish production/prejudge qualification. Gate 2 has independently reproduced correctness false passes; Gate 1 has a corrected-base fallback integration blocker; dispatch, artifact identity, cleanup, and prerequisite analysis need repairs. The empty approved-base policy and absent base/J2 qualification remain deliberate external blockers. They must stay closed.

Review timestamp: 2026-10-31 12:06 UTC / 13:06 CET (from `date -u` during review). This is a NEW review, not continuation of the old review thread. Read TASK.md, AGENTS.md, the relevant infrastructure KB entries, the KPERM KB, old F1–F9, root README_V2/addendum, all v2 production files, the pinned corrected-base interfaces and author handoff. The old report's revoked-GO/VM-state paragraph is historical, not today's authorization evidence. Per this task, the standing GO ends **2026-11-02 02:00 UTC**; no repeated permission request is needed. This review starts no hardware work and does not claim current VM state.

Only this report is written in the repository. CPU scratch: `/tmp/kperm3_v2_sol_review.ui1m_ggs/`. Every CPU command used `CUDA_VISIBLE_DEVICES=""`; Python probes used `-B`. No git, GPU, compilation, SSH, VM, queue, H200, okc, installation/download, external message, candidate-module import or subagent was used. Only selected pure functions were extracted from base source for CPU interface proofs. All own CPU jobs completed. No base, policy, candidate, gate, J2, receipt or KB was modified.

Paths below are repository-relative. Unless expanded, `v2/` means `problems/decode_layer/kperm3_portable/h200_pkg/v2/`; `pkg/` means `problems/decode_layer/kperm3_portable/`; `A` means `problems/decode_layer/stack/stack10r/cand_stack10rnx3w.py` at **d9f6ed5e3b1bc4e093e32eff4a319453**. A exists and is under separate Kimi review, but is NOT runtime-qualified or approved. I did not duplicate its base review or implement its fixes.

## Severity-ranked findings

### R1 — HIGH: the soak's numerical shortcut is weaker than the official residual-update check (old F2)

**Sites:** `v2/soak2.py:32-34,47-63`; actual reference `problems/decode_layer/reference.py:640-671`, especially **653-662**; shared checker `problems/decode_layer/checks.py:37-67`.

`judge` returns `ok` without an independent reference call whenever routing IDs match and the WHOLE hidden/stream relative L2 errors are <=1e-3. The official checker removes the carried residual before comparing the stream update, uses a case-dependent bound and per-row checks, and validates caches. Closeness to a previously valid candidate output is not a proof of official acceptance, even for the hidden output when that expectation is near its allowed boundary. The stream denominator is a concrete, much larger gap.

**MEASURED independent CPU mutation:** `extra_proof.py` invokes the actual unchanged `reference.check_implementation`, with small synthetic front/back results substituted at its expensive numerical dependency boundary. Its valid control passes at bound 0.030. Adding 0.5 to an update of 1 carried on a stream of about 1000 produces **official FAIL: residual update relative L2 0.500 > 0.030**, while actual `soak2.judge` returns **`ok`, zero reference calls**, because whole-stream relative error is about 0.0004995. `extra_results.json` records both acceptance decisions. The simpler `proof.py` also exercises the unchanged shared comparator. This is a comparator counterexample, not a full-decode hardware/input-distribution result.

**Fix:** reference-check every nonidentical output/routing deviation, or supply and independently prove an acceptance shortcut that preserves the official residual normalization, row limits and remaining headroom. Bit-identical outputs plus identical checked KV can reuse a checked expectation. Exhausted reference budget must remain INVALID. Do not accept tol=1e-3 as a replacement official comparator or relax it to reduce reference costs. Also validate the second synced replay's routing: `_synced_expect` at **92-100** checks numeric outputs/KV but never compares or reference-validates its second IDs.

### R2 — HIGH: changing-input replay drops KV correctness and lacks the data needed to validate a historical replay (old F2)

**Sites:** `v2/soak2.py:185-206,228-246`; `v2/runner.py:82-89`; reference `reference.py:575-587,667-671`.

C-arm retains only `(input index, cloned output tuple)` after replay and calls `judge(..., True, ...)`. It neither snapshots nor compares that replay's new key/value slots. All hidden/stream/ID-perfect replays can corrupt caches and PASS. If output deviation triggers the independent reference, it passes `inputs[k]`, a clone retained BEFORE the eager call, whose caches still contain the pre-write slots; that is not the replay's historical cache state. `ProdEnv.ref_check` calls `collect(data, out)`, so this is the wrong boundary even though input activations match.

**MEASURED CPU mutation:** `proof.py` runs the actual complete `run_c_arm` with CPU tensors and a small synchronous stream/graph simulator written for this review, not the supplied fake_env. Four eager expectations are independently checked. Every graph replay writes **777** to a cache whose valid value is **1**, while returning exact expected output tensors. Result: **150/150 comparisons `ok`, zero bad, zero replay reference checks, depth counter 25, six chunks**. The remaining cache is 777. See `proof_results.json:change_KV_corruption`. This proves the missing comparison/control flow, not GPU scheduling.

**Fix:** retain new KV slots alongside each replay's output before refilling static tensors; compare them against the checked input-specific expectation and construct independent reference checks from that replay's exact input/cache snapshot (or an equivalent raw output including those slots). Require finite outputs/caches and complete replay coverage. No skipped shape or hardcoded successful KV flag.

### R3 — HIGH integration blocker: corrected-base fallback necessarily lacks B's required `kperm3=0` marker (old F1/F4/F7)

**Sites:** `v2/k3lib.py:367-378` (unconditionally adds fallback `kperm3=0`), `v2/runner.py:191,200-221`; emitted marker text `pkg/make_kperm3.py:140-143`; corrected A **14718-14743**, **15238-15247**, **13431**.

Corrected A's rejected-PRMT path is `marlin_only`, builds no agent layout and does not call `_ma_prepare`. The only generated `st['kperm3']` assignment is INSIDE `_ma_prepare`, after the scratch assignment. Thus B's badscale state has no such key, but `derive_expect_b` requires its value to equal integer zero. `gate_state` treats absent as `<absent>`, not zero. Editing the owner's A expect cannot remove the forced B condition. This is a safe INVALID, but still blocks the mandatory fallback gate.

**MEASURED CPU/source proof:** generation against pinned A succeeds; `extra_results.json:badscale_integration` demonstrates the actual derive/receipt/gate functions returning `state kperm3 = '<absent>', want 0` for this fallback state. The skipped call/marker lifetime follows the cited corrected-base branches; no production prepare was executed.

**Fix:** agree a source-compatible KPERM fact on both paths: either emit an explicit initialized marker at a prepare boundary always reached, or normalize marker absence only when independently verified final backend/layout proves that the KPERM agent layout is absent. Do not require an obsolete `rnx` multi-layout fallback. Qualify `marlin_only` with one bank, released/absent agent weights, and actual terminal backend. Do not modify/promote A in this review.

### R4 — HIGH: state labels/build selection are still not actual per-T dispatch gates (old F4/F7)

**Sites:** `v2/k3lib.py:192-216,252-277`; `v2/runner.py:220-241,274-279`; `v2/soak2.py:145-160,167-181,218-255`. Corrected A **15281-15291**, **15374-15378**, **15964**.

The same-process redesign is real and useful. But `receipt_of` calls `_np_moe_build_of`, which reports a build KIND; A now makes the terminal agent/Marlin choice in `_np_moe_backend(state,T)`. Runner never calls that selector or traces the dispatched extension. `routes` only needs a `family` string to pass validation and is then unused by runner. State projection can be as weak as three labels. A robust future owner expect can check more state, but the current schema does not require those facts and the runner supplies no actual dispatch observation.

Checkpoints occur after eager AND graph checks together, or after a group of captures/replays, not before/after EACH promised capture/execution. A transient route switch restored before the checkpoint is invisible. Required Ts also omit some actual check-case counts (e.g. 7,9,24,33,40,96,160); graph replay uses captured dispatch, so the essential observation is the exact capture route per case, linked to its subsequent replay count, not a Python selector called once per device replay.

**MEASURED CPU proof:** selected REAL A `_moe_kind`, `_np_moe_build_of`, `_np_moe_backend` functions were extracted without importing A. Changing its terminal route and available layout changes the actual selector **agent -> marlin**, while all currently monitored three-label keys plus `moe_build_of` remain equal and both actual `gate_state` calls return no reasons. `proof_results.json:real_base_route` records this. This is an admissible weak-policy mutation, not a claim that a strong owner policy already exists or that unmodified A silently takes that path.

**Fix:** gate owner-confirmed projected prepare facts, actual per-T backend/build/module/config and layout tensor inventory, and collect dispatch traces around the real capture/execution entrypoints. Reject absent coverage/unknown family; recheck before and after each boundary. Read `prep_receipt`'s qualifying/coverage/bank facts through stable field projection rather than comparing its variable time fields literally. Capture-time tracing plus the exact graph/node identity is a defensible replay dispatch proof; labels alone are not.

### R5 — HIGH: the child alarm can leave descendant work alive; claimed outer/build bounds are incomplete (old F4)

**Sites:** `v2/runner.py:127-142` (`finish -> os._exit`), `v2/launchlib.py:41-54`; `v2/gate1.py:46-62,106-119`; `v2/build_receipt2.py:15-17,62-69`; `v2/gate2.py:46-62,75-85`; `v2/seal_v2.py:51-52`.

On a parent-side wait timeout, `run_cmd` correctly kills the process group. On the runner's EARLIER own alarm, however, runner exits and `p.wait` returns normally. `run_cmd` then returns without cleaning the group. A compiler subprocess spawned while prepare is running can survive an INVALID stage. Python thread snapshots do not solve surviving subprocesses.

**MEASURED CPU proof:** `timeout_proof.py` launches a CPU parent in the actual helper's new process group; parent forks one idle child and exits with code 3 on its own alarm. Actual `run_cmd` returns **rc=3, timeout=False, descendant_alive=True**. The review explicitly kills that child immediately afterward. `timeout_result.json` records the result. No compiler or GPU process was created.

The deadline object starts AFTER admissibility/regeneration. Gate 1's in-process `BR.analyze` ignores sealed `timeouts.build=300`: every module has TWO tool calls, EACH with its own 300-second cap. No outer alarm or final deadline check bounds this section. There is no actual hard 4h envelope around the entire gate. See bounded-attempt corrections below.

**Fix:** central supervisor owns deadline and descendant cleanup on every exit/error/signal, including runner-alarm exit; wait/reap and verify no live work remains. Put all stages, preflight, build analysis and finalization under the same monotonic deadline with a final reserve. Do not retry a failed preflight or reduce required coverage to fit.

### R6 — HIGH qualification overclaim: diagnostic sanitizer evidence still produces PASS_PREJUDGE and adapter eligibility (old F3)

**Sites:** `v2/runner.py:203-221,247-287`; `v2/gate2.py:105-123`; `v2/k3lib.py:435-454`; `v2/ab_adapter.py:58-60`.

Sanitizer rc=0/error99 controls are a substantive repair. The runner marks trimmed prepare `production_valid=false`, and Gate 2 explicitly REQUIRES that diagnostic label. It then emits **PASS_PREJUDGE**, ending with “sanitizers on the gated production path,” and the adapter accepts precisely that status without any production-valid sanitizer prerequisite. The label does not prevent promotion; it becomes part of the successful promotion recipe. Correctness/soak evidence from production prepare is useful but does not convert a changed-prepare sanitizer run into production sanitizer qualification.

**Proof:** direct acceptance path at the cited lines. No sanitizer was run here. The supplied local controls are author evidence only and are not H200 qualification. The production module name and exported function exist in A (see integration verdict), so the gap cannot be dismissed as merely an unavailable function name.

**Fix:** issue a narrower stress-plus-diagnostic status that cannot alone satisfy pre-judge/adapter eligibility. Obtain a separately accepted production sanitizer receipt, or a reviewed equivalence bridge binding the exact production-loaded binary/source/flags, selected instantiations, cooperative/PDL configuration, workspace/launch arguments and covered cases to the diagnostic. This bridge must be external evidence, not another boolean in this receipt. Keep diagnostic and production preparation facts separate.

Per-instance instrumentation data need not be invented. A defensible coverage alternative is successful clean/error99 canaries under the EXACT filter/tool/version, supported tool invocation/log completion, and host launch records tied to exact binary/function/configuration and T, cross-checked against an independently observed launch inventory; using an unfiltered bounded test can remove filter ambiguity. Current counters only count `okc_run` calls in every matching `sys.modules` entry; they do not establish that those calls launched the intended instrumented instantiations. `T_covered` is parsed from case text. Record observed T/build/function/module/launch success, not just case labels. Racecheck is neither supplied nor required as proof of unsupported TMA ordering.

### R7 — HIGH for build qualification: exact loaded source/flags/architecture and cache identity are still missing (old F5/F6)

**Sites:** `v2/runner.py:194-197,336-338`; `v2/build_receipt2.py:47-88`; `v2/k3lib.py:306-323`.

Scanning only modules named by the check processes fixes the old whole-cache glob. Tool rc, function presence, STACK/LOCAL and LDL/STL now gate cleanly. But runner records only module NAME and FILE PATH. It does not seal the binary bytes while loaded, capture source/defines/flags/arch or associate each callable with its build/capture route. Parent hashes whatever now occupies that shared-cache path AFTER those processes exit. Its stored hash is truncated to 16 SHA256 characters and function names to 100 characters. Two functions whose names contain `moe_fused` satisfy coverage regardless of intended specialization/architecture. Runtime strings are merely recorded (even an identity-query error is nonfatal), not checked against a pinned runtime/container/toolchain policy.

**MEASURED CPU mutation:** actual `BR.analyze` accepts A/B module records pointing to the SAME unrelated file, with the required respective name markers, when successful synthetic tool output contains two clean functions. No source/flags/arch evidence is asked for. Nonzero tool rc and LOCAL=64 controls correctly reject. `proof_results.json:build_alias_accepted`, `build_nonzero_rejected`, `build_local_rejected`. This is a parser/identity-boundary proof, not execution of cuobjdump or a fake ELF on hardware.

**Fix:** capture full binary digest, canonical loaded path/inode and exact build source/headers/defines/compiler flags/target in the child; bind them to the selected callables and run. Inspect an immutable per-run artifact or verify same bytes throughout, reject A/B aliases and stale source/cache associations, retain full names/digests and exact expected instantiation/arch coverage. Gate compiler/container and cuobjdump identity. Parent resource analysis must consume those bound artifacts, including all layouts actually qualified, rather than trusting a name marker. Report register counts separately; no timing follows from them.

### R8 — MEDIUM: structured receipt verification is incomplete at semantic stage and transitive closure boundaries (old F3/F5)

**Sites:** `v2/k3lib.py:399-454`; `v2/seal_v2.py:77-97`; `v2/ab_adapter.py:60,71-105`; `v2/gate1.py:23-27,49-53`; `v2/runner.py:144-157`.

Gate 1 now has a structured externally supplied receipt digest and verifies referenced files. It rejects edited stage bytes. But its verifier does not require distinct/correct stage mode, role, candidate, variant, launch identity or counts; cpu/build unsealed JSON is only byte-hashed. Gate 2 verification lets ANY mandatory stage omit `file`; even soak/change/sanitizer-case records can be just `{"rc":0}`. It does not independently re-evaluate production validity, counts, tool rc or stage contract identity. Final runtime/resource/module evidence is not part of the claimed source-only closure.

**MEASURED CPU schema mutations:** a synthetic Gate 1 receipt assigning all eight stage names to ONE foreign-candidate base-warm result is accepted; editing that stage without resealing is correctly rejected. A synthetic Gate 2 receipt with only rc entries and NO stage result files is accepted. These use newly computed SYNTHETIC anchors to test validators; they do NOT forge or defeat an existing externally trusted digest. See `gate1_wrong_stage_roles`, `gate1_tamper`, `gate2_empty_stage_evidence` in `proof_results.json`.

Sealer includes its enumerated source chain and policy receipts, but not the candidate role manifest/diff, referenced review/runtime evidence, or external runtime/build identity. J2 qualification defaults to REQUIRED_PINS+SOL; the adapter ALSO executes `make_aa.py` and `mk_manifest.py`, which are not in REQUIRED_PINS. Its validation runs once before those calls; there is no repeated full closure check or finalization check afterward. The extended J2 pins add top-level Gate 1/2 receipts, not their stage files/logs/launch manifests. A trusted root decision can approve evidence externally, but claims of automatic complete closure/revalidation are stronger than this implementation.

**Fix:** define stage-specific mandatory schemas and independently validate all same-run identities, counts and terminal statuses; bind tool controls/log completion too. Seal all consumed evidence and helper membership, including executed AA/manifest builders, all referenced stages and candidate manifest. Validate before each import/stage and finalization using the externally approved release, not a mutable adjacent list. Bootstrap module verification must happen before executing unverified helpers; use a trusted launcher/immutable runtime snapshot rather than claiming a Python module authenticates its own earlier import. Record resolved checker/helper/module paths and version/artifact identity, and reject stale imports/cache aliases. A root-pinned container/runtime plus reviewed resolved imports is a practical dependency boundary; hashing every installed Python package ad hoc is not required.

### R9 — MEDIUM generator guard: a second extension-builder definition is accepted (old F8)

**Sites:** `v2/make_kperm3_v2.py:66-72,101-103,125-134`; `pkg/kperm3_ast.py:61-75,81-90`.

Marker duplicates and wrong family/prepare/call anchors now reject correctly, and CUDA edits are function-span bounded. However extension-name validation checks only the enclosing FUNCTION NAME. It does not assert exactly one expected `_ma_ext`/`_ext` definition at the correct module scope. Appending `def _ma_ext(defines=None): return None` to A leaves the genuine anchor in the first definition, passes generation and postconditions, then replaces the runtime builder when Python loads the module.

**MEASURED CPU mutation:** `generator_duplicate_ext` is ACCEPTED on corrected A. Duplicate marker, renamed prepare, and duplicate `_wgs_copy` mutations reject. All five delivered fixture transformations reproduce exactly, twice. Source-only A->KPERM scratch output md5 is **e20d8bb81c226e1b7bd7054404490e8d**; this is a FIXTURE in isolated scratch, not an approved/generated-role candidate.

**Fix:** resolve unique expected module-level FunctionDef nodes for every named enclosing function, including the extension builder; require anchors to lie in those exact spans. Retain real Call/JoinedStr/Assign matching and the explicit optional-family rules. Brace counting is useful but not a C++ lexer: do not interpret signatures/braces in comments or strings as function definitions. No delivered mapping defect was found; the old accepted emitted-gather/packed-mapping proof need not be rerun exhaustively because all five emitted fixture bytes are unchanged.

### R10 — MEDIUM evidence: bandwidth report still accepts incomplete traces and arbitrary replay normalization (old F9)

**Sites:** `v2/bandwidth_report2.py:29-50,56-66,80-104`; `v2/experts_per_shape2.py:16-27`; actual A **5518-5519**, **5951-5969**, **16009-16013**.

Logical minimum versus assumed job re-reads and the UNAVAILABLE DRAM label improve v1. However the same REFERENCE routing/counts feed both arms; these are not actual dispatched per-arm bytes. Default chunk64 matches A's source default FT_T=64, but must be bound to effective defines/dispatch, routing, and outer 384-token partitioning (relevant to extra changing/nearby counts above 384). Legal near-tie route changes can change both expert counts and re-reads.

`cnt % --iters == 0` is not binding to the actual profiler driver's replay count. A trace with two MoE instances can be interpreted as either two kernels/replay or two replays of one kernel, with a factor-two time difference. Range names/count alone do not establish exact shape identity, stream/kernel set or replay completion. Missing non-MoE kernels are still averaged as zero. Durations of other kernels are not required positive/finite; duplicate shape ranges collapse in a dictionary. The optional DRAM JSON is read but no counter/schema/provenance validation or numerical DRAM readout occurs.

**MEASURED synthetic SQLite mutations:** actual `arm` accepts one run missing `required_other_kernel` and reports half its other-kernel time. The SAME database accepts `iters=1` and `iters=2`, halving time under the latter. `proof_results.json:trace_missing_kernel,trace_wrong_iters_divides`. No real trace or timing was fabricated/presented as measurement.

**Fix:** consume sealed profiler-driver receipts, exact replay/node/function/stream/range inventory and positive durations; reject missing required coverage rather than averaging zero. Use per-arm observed routing/job counts and effective chunk/partition settings, or label BOTH byte estimates as conditional reference-model estimates instead of “actual dispatched.” A reuse/cache-aware logical rate above 4.8 TB/s is a reason to inspect model/counters/trace, not proof of physical DRAM bandwidth or corrupted data. Preserve DRAM UNAVAILABLE until validated counters exist. The required per-operation wait/reason/floor ledger and lane diagram remain separate qualified J2 deliverables; summed profiled kernel durations are not a clean whole-layer runtime or isolated gather time.

## Old F1–F9 closure table

| Old finding | New boundary and CPU evidence | Disposition |
|---|---|---|
| F1 candidate/base barrier | `check_candidate` validates role/flag/source/base/tool/edit identities, approved policy and qualification, then candidate-policy regeneration BEFORE candidate import. All three launchers use it. Real empty policy rejects corrected A candidate generation. Actual `check_candidate` rejects a renamed fixture both without a manifest and with its fixture-role manifest (`candidate_barrier_results.json`), before regeneration/import. Identical candidate/fixture bytes are legitimate. | **Core bypass CLOSED conditionally on root trust.** No candidate currently admissible. Qualification evidence/closure and corrected fallback integration still open (R3/R8). |
| F2 unchecked soak failures | Scoped helper replaces inherited helpers. Budget exhaustion now INVALID; NaN and Q-arm KV controls reject; ambient SOAK_* is not read; exact scored coverage and compare counts exist. | **OPEN:** official comparator and C-arm KV/historical-input false passes (R1/R2). |
| F3 prerequisites/sanitizers | Anchored structured Gate 1 receipt, file digest checks, rc=0/error99 clean/bad tool controls, host launch counts and T labels. | **PARTIAL:** semantic prerequisite validation and diagnostic promotion remain open (R6/R8). No sanitizer qualification here. |
| F4 process/path/bounds | Production prepare/check/soak share a process; warm failures stop Gate 1; finite prepare time checked; state compared afterward; parent timeout group kill implemented. | **OPEN:** actual dispatch, pre/post granularity, late activity and child-alarm cleanup/bounds (R3–R5). |
| F5 closure/trust | External contract md5, policy/prereg pins, child pre-import and end rehashes plus parent stage rehashes. | **PARTIAL:** evidence/runtime/module/builder closure and final adapter checks (R7/R8). |
| F6 build gate | Exact process-supplied module paths replace glob; tools must succeed; function count, STACK=LOCAL=0 and no LDL/STL enforced. | **PARTIAL:** no source/flags/arch/loaded-bytes/instantiation binding; alias CPU mutation accepted (R7). |
| F7 owner expect/AA/J2 | Weak expect now refused; base and derived B expects pinned; exact keep SET and three Lt AST nodes checked; J2 qualification required. | **PARTIAL:** nontrivial schema is not final-state semantics; owner handshake/fallback and actual dispatch unresolved (R3/R4/R8). |
| F8 anchor guards | Explicit families, unique marker, actual Call/f-string/Assign, gather/segment spans; all five fixture bytes identical; duplicate marker/wrong prepare reject. | **PARTIAL:** duplicate extension builder accepted (R9). Mapping/gather preservation PASS in unchanged-source scope only. |
| F9 bandwidth evidence | Logical minimum and assumed re-read estimate separated; missing MoE/ranges reject; counter label/profile label/floor warning improved. | **OPEN:** actual per-arm dispatch bytes, normalization and complete trace coverage (R10). |

## Concrete owner handshake and acyclic qualification evidence

These are implementable schema directions, not newly invented production receipts. **A file with `qualified=true`, two vendor strings and arbitrary 32-character report digests is not evidence of reviews or runtime success.** `validate_qualification` at **115-130** and `validate_j2_qualification` at **472-490** perform structural checks; they do not open the review reports or base runtime results. Their output is trustworthy ONLY when a separate trusted root decision approves that exact policy/receipt/evidence set. Printing a self-created policy/contract hash does not supply that decision. Do not infer approval from this review's synthetic validator worlds.

1. **Base owner (KernelLab) + root:** retain `base-qualification-v1` as an envelope if desired, with mandatory exact base `{path,md5,sha256}`, owner-expect `{path,md5}`, rules/portability version, and existing true invariants `runtime_qualified`, `one_layout_per_layer`, `fp32_router_t_le_8`, `bf16_boundaries`. Add `evidence_files:{path:digest}`, `reviews:[{vendor,report:{path,digest},verdict,scope}]`, `runtime:[{condition,contract_digest,result:{path,digest},status,production_valid}]`, and `approved_by` referring to an EXTERNALLY recorded root approval of the exact receipt/policy digest. Require two nonempty actual vendor identities, pinned available reports and their reviewed scope, and all required runtime conditions. Include no-pre-TP-norm and one-layout tensor-lifetime evidence. The validator should consume that scope/evidence, not count arbitrary strings.

   Produce this evidence through the separately reviewed base-only J1b_v2/J3/appropriate fallback correctness and graph-stress qualification paths, pinned to A, WITHOUT using KPERM Gate 1 or requiring KPERM B. The existing J1b owner expect is a useful basis, not runtime evidence. PRMT-normal and rejected-PRMT `marlin_only` must both be covered; cold/admission qualification must be stated honestly. Root then approves A in ALLOWED_BASES and seals the KPERM release. This removes the circular dependency in which Gate 1 would be needed to create the base qualification that Gate 1 itself requires.

2. **Owner expect + KPERM gate owner:** use a semantic owner policy with explicit `normal` and `badscale` conditions, exact referenced base, projected prepare receipt, tensor layout inventory, mandatory validation coverage, per-T selectors/backend/configuration, and capture-trace constraints. Current fields `state`, `bad_phrases`, `phase_max_s`, `prepare_max_s`, `moe_build_of`, `routes`, `variants.badscale` can remain an adapter format, but validation must enforce meaning.

   For normal corrected A, facts include `moe_layout=wgs_only`, `layout_policy=one_layout`, `ma_ok/ma_held=true`, `ma_released=false`, held layouts `[wgs]`, no Marlin bank/attempt, terminal `moe_route={main:agent}`, complete planned/checked MoE coverage, empty bad/late/error/live-thread sets, final `prep_receipt.qualifying=true`, required admitted phases, gluev2 hard-disabled, FP32 router present, O1 disabled, and owner-approved RR/dense/Lt policy. `_np_moe_build_of(T,ma_sfx)` is **main**, NOT “wgs”, for all normal Ts. Inspect the actual selected binary/configuration too. For badscale require one Marlin layout, no agent weights/scratch, terminal `marlin` for each reachable build kind and exercised T, required independent reference and bank success. The layout-plan label `marlin_only` alone is not the final tensor/backend inventory.

   Do not copy J1b expect verbatim: K3 receipt uses `has:r_router32=true` and `mod:R_FP32_MAX_T=8`, whereas its raw tensor summary is `<tensor>`; J1b has different normalized fields. K3 does not currently emit computed `o1_T`, `gld_lt_T` or backend selectors. Add explicit stable projections (including selected nested `prep_receipt` fields), require completed coverage and parsed-log receipt equality, and render one semantic policy into source-compatible K3/J2 expects. Never require exact floating prepare timestamps. Validate fallback-specific fields rather than only normal-state sections. Negative/nonmonotone phase times must invalidate; current phase subtraction gate rejects only nonfinite or >=max, so a negative phase can pass.

   J2's current `routes.py` supports `stack10_v18` and `alygg77_compose` at **20,41-84**. A stock `stack10_v18` policy can describe inherited dense routes, but does not on its own qualify corrected-rnx3 MoE backend/layout. Extend the separately reviewed harness or consume the same owner backend/trace schema explicitly. K3's `routes:{family:...}` acceptance is insufficient. This is an integration requirement, not a duplicate J2 review or approval.

3. **J2 owner + independent reviewers + root:** retain `j2v2-qualification-v1` only with actual review report references, `harness_files` covering current REQUIRED_PINS + SOL_REQUIRED + EXECUTED `make_aa.py`/`mk_manifest.py` + analysis imports, resealed prereg/contract, scope/families, and evidence of meaningful positive/negative controls for estimator, exact routes, AA identity, clock gates, both-arm profiling and ledger/coverage analysis. Root approves that exact qualification digest independently of this KPERM adapter or any KPERM win. No J2 qualification receipt currently exists. Separate review remains necessary; I make no verdict on that review's pending fixes.

   Keep `muse_cublaslt_v1,gld_cublaslt_f32_v1` as the exact AA keep list. The adapter's set comparison is suitable for set identity (duplicate spelling should be normalized/rejected for a canonical record). Require pinned reversible AA rule, actual A/AA restoration identity and shared Lt source/flags/module identity. `lt_identical` presently verifies the three A/B AST nodes, not the emitted AA result or runtime Lt identity. That remaining assurance belongs in the qualified J2 handshake. No performance result is needed to issue harness qualification; no qualification should depend on this candidate winning.

## Proposed parameters and bounded attempt

| Proposal | Verdict before resealing |
|---|---|
| 2000 Q replays per scored shape | **ACCEPT minimum**, with all 12 exact scored shapes, checked outputs/KV and synced baseline. No reduction to fit time. Require actual reached queue depth and complete replay/compare receipts. |
| 300 changing-input replays, four retained inputs | **ACCEPT count provisionally**, >=150 checked changing-input replays for EVERY promised shape; four distinct inputs are four, not 150 distinct inputs. Repair R1/R2; keep 14 declared changing shapes including T392/512, not just convenient shapes. |
| Depth25, pool3; same prepared state/workspace | **ACCEPT design**, pending hardware proof of stream/graph behavior and no hidden sync. Q pool graphs share the same external `state` scratch; C uses one graph plus stream-ordered refill of retained inputs. Clones/refills are intervening GPU work, so counters prove enqueue batches, not simultaneous execution on 25 streams. No need to demand multiple streams if one-queue replay races are the promised condition. CPU simulator does not establish device overlap/allocator semantics. |
| tol1e-3 | **REVISE acceptance logic**, not merely the numeric value. It may be an advisory deviation metric, never a substitute official tolerance. Preserve reference.py residual, per-row, routing and KV checks exactly. |
| Reference budgets300/150 | **ACCEPT bounded fail-closed budgets** once every required deviation uses the right input/KV snapshot. Exhaustion = INVALID. These caps can invalidate a naturally nondeterministic run; they cannot excuse remaining comparisons. No post-outcome tolerance/budget change or skipped shape. |
| PRMT scale injection0x07/0x80, every expert | **ACCEPT deliberate fallback boundary test**, plus owner-confirmed actual fallback and meaningful reference-checked contribution coverage. Every-expert row0/block0 injection alone is not proof each altered value contributes materially. |
| Sanitizer memcheck/synccheck rc0 + error99 controls | **ACCEPT controls**, retain tool/version/filter/launch evidence and strict timeout handling; diagnostic status only until R6 is closed. No invented per-instance counters. |
| Gate1 outer14400, Gate2 outer17400 seconds | **REVISE enforcement and estimate**, preserve a bounded attempt that may end INVALID; caps are not an assurance all stages fit. |

**Source-derived cap arithmetic (CLAIMED bounds, not measured durations):** Gate 1 child caps total `2*1500 + 900 + 2*3000 + 2*1800 = 13500 s`, before admissibility, build analysis and finalization. `build=300` is UNUSED; with one module per arm, four cuobjdump calls can each consume 300 s, so that section alone can reach 1200 s. The declared 14400 s is not an enclosing supervisor timeout.

Gate 2 actually invokes **TWO** 3000-second case stages (memcheck and synccheck), not the README's four, plus FOUR 900-second controls. Its declared child-cap sum is `5400 + 2400 + 2*3000 + 4*900 = 17400 s` = **4 h 50 min**, before setup/finalization; “4.8h” is approximate. If a genuine four-case-stage plan is intended, `5400+2400+4*3000=19800 s` already exceeds it before controls. Deadline.cap clips later stages using remaining budget/reserve, so exhausting early caps can mean a later INVALID, not an impossible guarantee or automatic coverage skip. Provide a sealed order, one global monotonic deadline, setup/cleanup/finalization reserves and child caps that honor it, then record actual elapsed/counters. No timing estimate here is measured H200 evidence.

`LoadGuard` only hooks torch extension load/load_inline and inspects currently alive Python threads. A post-prepare thread that starts and joins is invisible (**MEASURED** `transient_thread` returns empty late lists); arbitrary imports, subprocesses and non-torch JIT entries are not monitored. Add bounded event hooks/resolved-import records for relevant compilation paths (including the corrected base's SGLang interface), not a claim that an alive-thread snapshot records every start. Keep test contracts marked test-only in the contract itself: currently `--param-override` is guarded by K3_TEST at sealing, but its output lacks a persistent test-only flag; later launch test status comes from ambient K3_TEST. Production must enforce minimum counts/shape lists and reject a test override contract even with K3_TEST unset.

Correctness-only Gate 1/2 need **no artificial performance A/A, nsys or P4**. A/B requires independently qualified J2, balanced A/A and A/B, clean CUDA graphs and separate per-kernel nsys on BOTH arms plus the required clock/run-template evidence. The **CLAIMED ~0.6%** estimate remains below the 1% decode band; neither EQUIVALENT nor UNRESOLVED is a speedup. CPU fake controls, ALU receipts, compiler instruction counts and passing source generation make no performance claim.

## Separate readiness and qualification verdicts

| Component | Verdict |
|---|---|
| Generator/layout delta | **Mapping preservation PASS in source/CPU scope; guard NEEDS FIX (R9).** Applies to corrected A source without importing it; candidate mode correctly refuses empty policy. No candidate promotion or hardware qualification. |
| Gate 1 | **NOT READY.** Corrected-base fallback marker blocks it; dispatch, loaded-artifact identity, cleanup/global bound and independently checkable stage evidence need R3–R5/R7/R8. Root/base qualification absent. |
| Gate 2 | **NOT READY.** R1/R2 false-pass acceptance, R4/R5 gaps and diagnostic promotion R6; semantic prerequisite analysis R8. No true PASS_PREJUDGE justified. |
| A/B adapter | **NOT READY.** Inherits invalid gate qualification and incomplete evidence closure; needs source-compatible owner/J2 schema, actual AA/Lt identity assurance, and separately reviewed/resealed J2 qualification. Exact keep-set and AST-node checks are useful but insufficient. |
| Production/prejudge qualification | **NOT QUALIFIED / NO HARDWARE-READY PACKAGE.** Corrected A exists but is unapproved and not runtime-qualified. ALLOWED_BASES remains empty. No J2 qualification receipt exists. No new GPU/sanitizer/soak/timing result is claimed. |

## Independent CPU evidence and limits

`proof.py`, `proof.log`, `proof_results.json`, `extra_proof.py`, `extra_results.json`, `timeout_proof.py`, `timeout_result.json`, `candidate_barrier_results.json` are isolated review artifacts in the scratch directory. They test actual v2 helper/generator/validator boundaries and selected real corrected-base selectors, using tiny CPU tensors, controlled checker front/back substitutions, synthetic tool transcripts/SQLite tables, and one cleaned-up CPU descendant. They are independent of the author's 119 fake-environment controls. Their controls establish algorithm/acceptance/identity gaps and repaired rejection behavior, not GPU launch, WGMMA, barrier, TMA, cache, sanitizer, physical bandwidth, actual prepare latency or hardware race outcomes. Full mapping/gather enumeration from the old accepted report was not redone; byte-identical emission on all five accepted fixtures is the justified preservation check. Existing GPU/compiler receipts were only closure-checked, not rerun or upgraded into qualification.

## Before/after pinned closure

Before snapshot: `before.json` in scratch, containing hashes of all package files plus corrected A. Final snapshot: `after.json`. All package files and corrected A present at review start remain byte-identical at final verification; no new package files were created by these probes. V2 manifest checks all **21/21** entries before and after.

| Artifact | Before and after MD5 |
|---|---|
| pkg/MD5SUMS_V2 | c5d60a3daea15026b22bf993cf2fc8fd |
| pkg/PREREG_KPERM3_V2_ADDENDUM.md | 6aba68cf8659ec438ec77e0f8ab03c41 |
| v2/make_kperm3_v2.py | b8a3a5de79215e339b1388e27bb54e98 |
| v2/k3lib.py | 84bc08594a18023a6de3d6c1094e9b83 |
| v2/runner.py | 48c2dc943c340cbda08833f7a0fdb69f |
| v2/soak2.py | 887a99f83a081cfd641a48a85a62879d |
| v2/gate1.py | 776c5a4f657ae6cf0a0b49a3c94c8b66 |
| v2/gate2.py | 8cf857150e5304af36d98bdc7ed6ab0c |
| v2/ab_adapter.py | 74de6a94cb9aea4d6554d1a514a96a1a |
| pkg/ALLOWED_BASES.json | 433bf202dc1b1aa39dc32d5a68477a30 (empty bases) |
| pkg/MD5SUMS (v1) | 8e8e7fc89bb5b6ce5a879339f12694cf |
| corrected A | d9f6ed5e3b1bc4e093e32eff4a319453 |

**Accurate v1 audit:** its manifest has NOT changed to remove the pyc entries. It still has **52 lines**, with three absent files at **MD5SUMS:21-23** (`fixtures/__pycache__/...cpython-312.pyc`). Consequently literal full v1 verification fails on exactly those THREE missing incidental pyc files before AND after; the other **49/49 source/fixture/receipt entries match** their old pinned hashes. Its digest is exactly the one in the old review. The author/KB description of removed incidental pyc files is consistent with disk; a claim that their manifest entries were removed is not. This is housekeeping/receipt accuracy, not a new kernel source defect. I neither recreated pyc files nor edited the manifest. No source/receipt drift was found in the v1 declared closure.
