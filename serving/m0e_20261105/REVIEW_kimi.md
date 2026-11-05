# Independent review of M0e and its sealed box plan

Written 2026-11-05 22:29 UTC after `date -u`. Reviewer: Kimi. CPU-only, `CUDA_VISIBLE_DEVICES=''`; no GPU, VM, Docker, `okc`, network fetch, compiler, Git write, or child agent. The only repository write is this report. I did not use the other vendor's M0e review.

**BOX PLAN: FIX FIRST.**  
**PATCH: FIX FIRST.**

These are stage judgments, not a claim that the direction is unsound. M0e is materially better organized than M0d, its six default compiled-input captures match, and its CPU fixtures are useful. The current patch still needs the corrections below; the current scorer can also certify an invalid run as PASS, so the sealed plan must not start unchanged.

## Evidence conventions and artifacts

- **MEASURED** means read from source/retained records or recomputed here by the named command. **CLAIMED** marks an inference, hypothetical failure mechanism, or estimate. Source line references below are to the post-image exported from `a55ab7d5`, not the overlaid SGLang working tree.
- M0e patch: MD5 `9e74599126d94fee9a000ff19b72415e`, SHA256 `fab1860838f3a8941ee8c479a5d5013fc69a554ca1943053f57912b99dbef1a8`, 243,246 bytes (**MEASURED**: `md5sum`, `sha256sum`, `wc -c`). It applies with `git apply --whitespace=error-all` to a fresh archive (**MEASURED**: my `/tmp` reconstruction).
- `PINS_m0e.md5` verifies all 18 inputs and `MD5SUMS_m0e` all 27 listed files (**MEASURED**: `md5sum -c`). The prereg/pins/sums MD5s also match the report.
- I made one `/tmp` work directory, exported `python/sglang` twice, and applied M0e and M0d separately. M0d required its already-documented six NOTICE whitespace warnings; M0e applied without warnings. Scratch stayed below 2 GB (**MEASURED**: 145,187,937 bytes before cleanup).

## 1. Required changes, ranked

### 1.1 Box plan blockers

**B1 — Make the scorer actually fail closed.**  
`box/m0e_score.py` never reads `01_warm`; accepts only `fetch_state.status == "aborted"` or `FETCH_ABORT.json`, not `"refused"`; trusts `path.ok` without checking names, defines, or launch counts; checks only the lengths of four hook fields; and accepts `inf` for every mixed mutant without a rejection witness. This contradicts `PREREG_m0e.md:78-87` and RUN_TEMPLATE's analysis-time path gate.

- **Failure scenario (CLAIMED):** a warm-up crash, refused fetch, wrong kernel path, or incomplete hook is followed by plausible Part A/B records and yields PASS; those bounds can then be shipped as though the intended path had been qualified.
- **Cheapest proof (MEASURED):** starting from the supplied complete fabricated fixture, each of these independent mutations returned exit 0 / `PASS`: a `01_warm` CRASH record; `fetch_state.status="refused"`; swapped main/small launch-count arrays with `path.ok=true`; four wrong native names, five wrong buffer names, and four T=999 hook forwards; and three infinite mutant values with no rejection reason. The command was a standard-library driver importing `tests/fixtures_scorer.py` and `box/m0e_score.py`.
- **Required fix:** score warm-up existence/exit/verdict/path; refuse missing/refused/aborted fetch states; recompute expected names, define states, `[384,384,256]` and `32 x [32]`; require exact native/buffer names and T={1,8,33,400}; require finite mutant statistics or an explicit `AdmissionRejected` witness. Add each fabricated case to `fixtures_scorer.py` and reseal.

**B2 — Calibrate the small build in the same call order used for admission.**  
Production `_check_blocks` runs 32 small-build calls first and the main build second (`selftest.py:165-174`). `path_check` in the probe evaluates main first and small second (`box/m0e_probe.py:174-177`), and Part A derives the small bounds in that latter order. Part B's independent clean records repeat main-first rather than recording the production order.

- **Failure scenario (CLAIMED):** a state-dependent small-build result separates under main->small but fails or passes differently under production's small->main, causing a false fallback or invalid calibration. Unchanged GPU code does not make host call order irrelevant.
- **Cheapest proof (MEASURED):** source traces give production `32 x [32] -> [384,384,256]` versus probe `[384,384,256] -> 32 x [32]`. A `CountingExt` around `run_selftest` can assert this without new GPU work.
- **Required fix:** make Part A and the clean Part B measurement use exactly the production sequence (or change production and requalify that choice). Keep the explicit launch-count assertions on that sequence.

**B3 — Warm the complete production path and record GPU memory.**  
`stage_warm` calls `build_fast`, `path_check`, and one FP64 reference (`box/m0e_probe.py:282-313`). It never runs `prepare_layer`, either inverse, the norm known answer, empty-route checks, the mixed check, or the real hook. Thus the first production admission in Part B still executes cold framework paths, exactly what RUN_TEMPLATE item 4 is meant to prevent. No box script samples NVML, `memory_allocated`, or `memory_reserved`; only host RAM is sampled. The prior design requirement to measure temporary/reserved peak memory was dropped.

- **Failure scenario (CLAIMED):** cold inverse/norm/mixed operations reject the first held-out layer, producing a harness-caused false negative; alternatively new FP64/inverse temporaries cause an avoidable OOM with no peak evidence for the 60-layer decision.
- **Cheapest proof (MEASURED):** the warm function contains no admission call, and a search of `box/` finds `nvidia-smi` only for H200 identity/total memory, not a sampler. B1's fabricated warm CRASH already returns PASS.
- **Required fix:** in the throwaway process, set explicitly synthetic-only bounds, run full production admission and the real hook, restore `SMALL_BLOCK_BOUNDS=None` afterward, and score that record. Add a bounded NVML sampler and per-item torch allocated/reserved peaks. Missing warm or memory records must be INCOMPLETE, never PASS.

**B4 — Define and review the path from smoke results to final bytes.**  
The run monkey-patches `SMALL_BLOCK_BOUNDS` only inside Part B (`box/m0e_probe.py:439-443`). The shipped source currently has `None` and rejects every layer (`selftest.py:43-45,69-72`). There is no finalizer, no final patch identity, and `small_bounds.json` contains no patch/CUDA identity. Manually inserting two numbers after the run would create new, unreviewed bytes.

- **Failure scenario (CLAIMED):** a wrong tuple, unrelated host edit, or bounds from another tree is copied into the release while the smoke PASS is cited as covering it. The current patch itself is all-stock, not a runnable fast release.
- **Cheapest proof (MEASURED):** source search finds only the Part B assignment; no tool emits a final patch or binds the threshold artifact to `9e745991...`.
- **Required fix:** add a deterministic finalizer that verifies the artifact hash and original patch hash, changes only the `None` line to the exact tuple, emits a new patch/tree/seals, and records both identities in the artifact. Rerun source/ABI and CPU checks and independently review that exact diff. Preserve the pre-run patch and results unchanged.

### 1.2 Patch blockers

**P1 — Implement the owner's “exactly once” mixed-check policy and stop presenting its bound as derived.**  
`_MIXED_PASSED` is set only after the entire self-test succeeds (`admission.py:134-146`). If `_check_mixed` itself rejects, the next layer runs it again; it can run and fail on every layer. This is not once per build pair per process. The derivation is also invalid as written: `2^-7 + 2^-7 + 2^-9 = 0.017578125`, greater than the claimed `2^-6 = 0.015625` (**MEASURED**: arithmetic command). Cancellation and norm propagation are not bounded by the subsequent “4x” statement.

The retained realprobe maximum `row_vs_oracle = 0.0075202606` is a different statistic: error divided by the reference row norm, not M0e's error divided by `sqrt(H) x local route weight sum` (**MEASURED**: 182 oracle rows in `Q3_rank_cases.csv`). It does not validate the shipped mixed statistic or its real scale tails.

- **Failure scenario (CLAIMED):** a legitimate first layer exceeds 0.0625, so it falls back; every later layer repeats the expensive check and can also fall back, violating the chosen policy and potentially making the whole model stock. Conversely, calling 0.0625 proven overstates coverage.
- **Cheapest proof (MEASURED):** two `prepare_layer` calls with a mixed rejection leave `_MIXED_PASSED` empty and pass `mixed=True` twice. The arithmetic and metric definitions above need no GPU.
- **Required fix:** add an attempted/done latch with an explicit fail-safe disposition (later layers cannot silently skip a failed global check; earlier admitted layers may follow the accepted fault policy), and a two-layer fault-injection fixture. Relabel 0.0625 as a heuristic smoke threshold, correct the arithmetic/rationale, and evaluate the exact mixed statistic on real weights before calling it validated.

**P2 — Make online-update refusal rank-uniform.**  
Only admitted fast layers receive `_derived_weight_cache_error` (`admission.py:170-181`). SGLang explicitly requires these constraints to be rank-uniform so all workers reject together (`model_runner_components/weight_updater.py:43-50,66-72`). M0e deliberately permits different fast/stock decisions on different ranks. `restore_weights_before_loading` has the same per-layer selectivity.

- **Failure scenario (CLAIMED):** a rank with one fast layer rejects an online update while a rank where that layer is stock proceeds, leaving partial/divergent weights or a distributed hang. Non-persistent buffers do not solve this coordination problem.
- **Cheapest proof (MEASURED):** a two-layer/two-rank CPU model with `_derived_weight_cache_error` on only one rank produces different `_unsupported_derived_weight_cache_error` results; no GPU is needed.
- **Required fix:** cheapest safe option: whenever the master fast-MoE switch is enabled, mark every affected Marlin experts layer/rank as refusing online updates, regardless of admission. Alternatively implement a rank-uniform admission vote and restore protocol. Test mixed fast/stock ranks and every update entry point.

## 2. Part A: the patch

### 2.1 Device inputs and fast-path ABI are equal within the tested scope

I independently loaded the M0d and M0e host modules, faked only `torch.cuda.get_device_capability() == (9,0)`, and captured every `load_inline` keyword without compiling.

| Check | Result |
|---|---|
| CUDA/C++ text | **MEASURED:** exact equality. CUDA SHA256 `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`; C++ SHA256 `bf9238761276c88ea043a8ebf161b30d912de2b4418b1b379273fb757d9b230d`. |
| Reachable scale/build families | **MEASURED:** LUT, PRMT, PRMT+SC6, each main/small: six of six define tuples, names, both sources, bound functions, ordered CUDA flags, verbosity, and PDL=0 match M0d defaults. |
| Build child | **MEASURED:** `_CHILD_SRC` exact; extension prefix remains `sgl_msfm_m0d`, so build directory and `TORCH_EXTENSION_NAME` inputs match. |
| Launch ABI | **MEASURED:** 27 cases at T={0,1,3,4,8,32,33,384,385,400,768,769,784,1024}, including deliberately 4-mod-16 ID pointers. Weight-list/scratch identity, tensor shapes/strides/dtypes/devices, ID conversion/cloning, FP32 weights, output views, local offset/count/grid, chunking, and main/small choice match M0d. |
| Packing | **MEASURED:** M0e bank bytes match M0d for gate/up and down, in SC6 and 1-KB-scale bank formats (fixture B2). Weight slots and global-scale/norm binding are in the same order and dtypes. |

Scope qualification: M0d's nondefault Arm-A environment knobs were deliberately removed. The claim above covers M0e's six production-reachable builds and M0d's corresponding defaults, not deleted nondefault configurations. It is a compiled-input proof, not a newly compiled SASS/binary proof.

One real host difference is allocation order: M0d creates shared scratch before bank packing; M0e creates it in `_weight_slots` after packing and the first inverse. Scratch sizes, initial sentinel contents, alias slots, and allocator alignment contracts are unchanged. I found no fast-path argument mutation caused by this reorder, but its memory peak must be measured on the box.

### 2.2 New host behavior and weight lifecycle

- **Inverse independence:** the inverse is separately written and does not call the forward packer. Its literal bit table and permutation formulas nevertheless implement the same documented layout, and B1 explicitly compares them with the packer. Therefore it is independent enough to catch many packing implementation mistakes, not a shared layout/decoder misunderstanding. This limitation belongs in the claim. Full 32-expert round trips passed for both formats, and bit, scale, unit, word, expert-swap, truncation, and checkpoint-change mutants were detected (**MEASURED**: fixtures B2-B6).
- **Fault policy:** import and timer construction/start are protected. Numeric rejection still has native parameters for stock Marlin; the post-kernel inverse runs even after rejection. Build/deadline failures latch later layers stock; earlier admitted layers remain fast. Detected mismatch or `torch.AcceleratorError` stops model loading. These match the documented policy (**MEASURED**: source and F1-F17). A launcher `TORCH_CHECK` raised as an ordinary `RuntimeError` is not guaranteed to be an `AcceleratorError`; the wording should not imply every possible CUDA failure has one Python type.
- **Buffer traversal:** five derived tensors are registered non-persistently, appear in `named_buffers`, are absent from `state_dict`, and initially alias `FastMoe.weights` without a copy (**MEASURED**: G1). `post_load.py:181-188` deliberately keeps newly created non-persistent buffers on the process device. Initial Muse loading is safe because these buffers do not yet exist when `MuseSpark.load_weights` builds its parameter/buffer map. Restore/update is refused rather than silently rebinding stale data.
- **Unresolved traversal cases:** parameter-only exporters omit the banks; `state_dict` export also omits them. A later cross-device `Module._apply` could replace buffer tensors while `FastMoe.weights` keeps the old objects; the fixed judge load path does not perform such a move after admission, but no general rebinding guard exists. CUDA-graph capture is sound only while stable-device/no-update assumptions hold. These modes should be explicitly refused or documented, not called universally compatible.
- **Memory:** registration itself adds no copy. The fixture's SC6 gate/up bank is 587,202,560 bytes; source shapes give a 293,601,280-byte down bank (**MEASURED**). The shared scratch formula is unchanged from M0d's measured 0.1534 GiB. Per-expert inverse and FP64 temporaries, caching-allocator peaks, and 60-layer startup remain unmeasured.

### 2.3 What the self-test does and does not establish

- **Block gates:** finite inputs/references and nonzero reference energy are checked, strict comparisons reject NaN, and zero blocks reject. The accepted four-step dominant-channel and balanced one-step counterexamples really pass (**MEASURED**: C3). This is a statistical screen, not an element/row correctness proof.
- **Norm known answer:** it uses the actual stock finalize's FP32 torch path below 32 tokens and the actual effective BF16 gain. Zero, sub-epsilon, peaked, sparse, two-slot, and dead-slot rows are present. In addition to the fixtures, 1,041 randomized representable effective-gain vectors passed with zero false rejections on CPU (**MEASURED**: my stress script). This does not prove GPU behavior, but I found no deterministic all-stock norm failure.
- **Empty routes:** both T8 small and T40 main must return exact zero. Empty tensors are not used, so `amax()` is defined. Zero route-weight handling in the mixed statistic fails closed through infinity/strict comparison.
- **Mixed bound:** not derived, for the reasons in P1. The CPU synthetic controls are useful but do not establish real-weight margins.
- **Mutants:** Q-expert and O-group16 modify outputs and validate the statistic, not a kernel fault. K-expert changes a route weight through the real kernel. K-scale16 rebuilds a bank from altered scales and runs it, so it exercises arithmetic with a valid same-build bank. Mixed mutants alter real kernel IDs/weights. These are meaningful but narrow controls, not an exhaustive fault model.
- **Current deterministic behavior:** `SMALL_BLOCK_BOUNDS=None` deliberately rejects every layer at `run_selftest` entry, after build/repack and the first inverse but before the custom-kernel arithmetic checks. That is correct for this staged artifact and must not be shipped as the final fast path. Apart from that intentional state and P1/P2, I found no new unconditional all-stock host bug.

### 2.4 Mergeability measured

| Quantity | M0d | M0e | Evidence |
|---|---:|---:|---|
| Added lines | 4,218 | 4,743 | **MEASURED:** independent patch count / `check_patch.py` |
| Package host Python physical lines | 1,114 | 1,598 | **MEASURED:** AST/tokenize line-count run |
| Host Python code lines | 665 | 1,160 | **MEASURED:** same |
| Native physical files | embedded strings | 982 + 1,534 + 438 + 126 + 9 | **MEASURED:** post-image files |
| Largest host function | — | 59 lines | **MEASURED:** AST over M0e |

The file split is a material maintainer improvement: real CUDA files, cohesive host modules, no file over 2,000 lines, dead host helpers/env knobs removed, and readable fault/lifecycle structure. It is not a size reduction and not merge-ready: host code grows by 495 lines, custom JIT remains, 609 inactive CUDA code lines and `OKC_*` names remain, upstream tests are absent, and load-shaped tuning remains.

There is no large honest cut left that both preserves the accepted startup checks and guarantees unchanged build inputs. Safe editorial cuts are only tens of lines (source headers, stale change-list prose). Meaningful further cuts require moving to common JIT, pruning/renaming CUDA, or relaxing the accepted self-test—each a later requalification decision.

`SMALL_T=(4,32)` is truthful: its comment explicitly says no serving measurement supports it. It is also still special-cased to the kernel decode range and splits judge verify widths 8/32 from 128/256. The fitted `OKC_WGSA/B` comments retain tuner provenance. REPORT's UNKNOWN organizer judgment is appropriate; this is not resolved by M0e.

Two comment problems are cheap to fix: `__init__.py:8` says “no synthetic tests” despite the new synthetic admission suite, and new M0e change bullets at lines 44-47 interrupt the NathenFernandes attribution sentence at lines 43/48. The attribution lines exist, but their placement is careless.

The statement that upstream tests “cannot be done in this diff” is too broad. Top-level `test/registered/` is forbidden, but the pinned tree already contains tests under allowed `python/sglang/test/`. A permitted in-package regression test or a companion PR is possible; the current absence remains a maintainer issue.

### 2.5 Rule table recheck

`check_patch.py --json` returns CLEAN: 14 files, +4,743/-0, longest added line 367. Its self-test passes the 409,600/409,601/424,365-byte cases and 400/401-character cases (**MEASURED**: my run).

| Rule | Status | Evidence |
|---|---|---|
| Unified diff against `a55ab7d5`, only `python/sglang/` | MET | **MEASURED:** clean archive application and 14 paths |
| Allowed source/JSON suffixes; no model_loader, rename, mode, binary | MET | **MEASURED:** checker and diff headers |
| <=409,600 B; no added line >400 | MET | **MEASURED:** 243,246 B; longest 367 |
| No prebuilt sgl-kernel rebuild; readable source only | MET in source | **MEASURED:** plain `.cu/.cuh/.h` assembled without encoded payload |
| Eight routed experts, full window, every norm | MET in source | **MEASURED:** routing/attention untouched; post-expert norm fused and guarded |
| Parameter names/shapes; post-load repack allowed | MET under the repack reading; lifecycle caveat | **MEASURED:** `create_weights` unchanged; buffers registered; P2 remains |
| BF16 activations; FP8 KV | MET in source | **MEASURED:** fast forward BF16; attention/KV untouched |
| DFlash unchanged | MET | **MEASURED:** no drafter change |
| Output agreement, exactly 220 tokens, TTFT <=2x | UNKNOWN | **MEASURED:** no serving run exists |
| No workload/load-level special-casing; other models/GPUs; reviewable PR | UNKNOWN / adverse risk | **MEASURED:** SMALL_T and fitted tables; SM90/model gates; 4,743 lines and no tests |
| Apache-2.0/attribution | MET on visible notices, editorial fix advised | **MEASURED:** retained notice text; placement issue above |
| Default-on decision | IMPLEMENTED | **MEASURED:** `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)` |

The residual-risk statement is strong on the accepted block-gate blind spots, missing serving agreement, and smoke-test limits. It is not complete/honest enough on the mixed “derived” bound, rank-nonuniform updates, calibration order, and absent GPU-memory evidence.

### 2.6 Prior findings: actual disposition

| Prior finding | Disposition |
|---|---|
| Real-weight 9/32 fallback | Replaced row gates, but calibration is pending and current bytes intentionally reject all. Not yet evidence of a fix on real layers. |
| Monolith/embedded CUDA | Materially improved split; custom location/JIT and native dead code remain. |
| No upstream tests | Still absent; “cannot” is overstated as explained above. |
| Import and Timer.start escape | Fixed in caller/admission; F1/F2/F12-F14 pass. |
| Plain-object weight lifecycle | Buffers, restore refusal, and update guard added; P2 means it is not fully fixed. |
| Shared per-device scratch/private globals | Accepted mode guards remain; arbitrary multi-engine/stream safety is not proven. |
| Dead helpers, overwritten variants, two env knobs, stale host history | Mostly fixed. CUDA pruning/renaming/custom JIT are deferred, not closed. |
| Unreadable fallback inventory | Per-rank summary added and F15 passes. |
| `_SMALL_T` board provenance | Kept with truthful comment; rule risk remains open. |
| Checker 720 KB and stale rules file | Checker fixed and boundary self-test passes; new report supersedes the old file. |
| `os._exit(70)` | Deliberately retained. |
| Mixed routes/slots/chunk handoffs | A T784 all-slot check exists, but P1 retry semantics and heuristic bound need correction. |
| Wider block blind spot | Explicitly disclosed in design and PR; matches the accepted owner decision. |
| Blanket safe fallback | Replaced by a concrete fault policy; fixtures pass. |
| X1 inverse overclaim | Narrowed, but shared-misunderstanding limitation remains; device decode is offline/unrun. |
| X2 hard-coded EP metadata | Derived from EP group/layer with rank/size/offset/map checks; H1-H7 pass. |
| X3/X5/X6/X8 and soak/checksum concerns | Moved offline and explicitly NOT RUN; no coverage should be inferred. |
| X4 wrong norm dtype path | Corrected to stock's FP32 finalize; fixture and 1,041-case stress pass. |
| Empty routes only small | Both builds covered. |
| Nonfinite handling | Production checks fail closed; scorer's unwitnessed-infinity hole remains under B1. |
| Width/NTT, global-scale, device-decode coverage | Offline placeholders only, not handled by evidence. |
| Path-specific Part A before B, frozen artifact | Sequence and SHA checks exist; B2 call-order mismatch and B4 final-byte gap remain. |
| Twenty pairs overclaimed | Clearly labeled smoke; 13.9% IID upper bound is stated. |
| New seals/fresh results/path checks/scorer fixtures | Seals and fresh-dir logic pass; path/scorer implementation has B1 holes. |
| Agreement probe precondition | Dropped as documented; stock agreement remains UNKNOWN. |
| New phase cost and temporary/reserved memory | Admission seconds planned; GPU peak measurement is missing (B3). |
| New dominant disagreement retained as witness | Not implemented in the probe; only aggregate statistics are retained. Remove the claim or add the witness. |

## 3. Part B: the box plan

### 3.1 CPU fixtures: results and limitations

- Full `fixtures_cpu.py`: **78/78 PASS in 72 s** (**MEASURED**: temporary-mirror run; output and JSON stayed outside the repo). SC6 full-bank repack+verify took 19 s and generic 42 s in this run.
- `fixtures_scorer.py`: **25/25 PASS** (**MEASURED**: my run). These expected outcomes are fabricated independently of the scorer's `final()` function, but they do not cover B1's counterexamples.
- `check_patch.py` and its self-test: CLEAN and PASS (**MEASURED**: my run).

Some fixtures are regression/equivalence tests rather than independent semantic proofs:

- B1/B2 take expected tables and bank bytes from the forward packer or M0d. They cannot catch a shared layout misunderstanding.
- F fixtures stub the banks, extensions, scratch, and synchronization; they prove control flow, not real CUDA fallback.
- D uses a separate FP32 clean model, but production `_reference` supplies mutant expectations; it proves mutant construction/statistic behavior on CPU, not GPU detection.
- C1 correctly anchors `block_stats` to the separately sealed `gate_lib`; C3 confirms known-pass blind spots rather than pretending they are failures.
- J3 scans Python host text, not all CUDA tuner history. J4 checks attribution-line membership, not sentence placement.

### 3.2 Probe coverage on the box

Positive source evidence:

- It constructs the real `MuseSpark1xFp4Experts`, real `create_weights`, official quant config, real norm, and checkpoint-shaped tensors. My independent manifest check found **141 ranges / 21,743,400,960 B**, correct dtype-size products, exact rank slices, tensor bounds, and file bounds with zero errors (**MEASURED**).
- EP emulation overrides only `get_parallel().moe_ep_size/rank` during admission/hook; offset/map and routing masks use the selected rank. It does not claim to test collectives.
- Both actual main/small libraries are built and invoked. The launch-count instrumentation is real; B1 is the missing independent scorer validation.
- The hook checks actual parameter deletion/buffer registration and real `_forward_marlin` dispatch at four widths. Fetching is content-addressed and capped; fresh scratch, disk checks, root-write preflight, detached launch, incremental pulls, host-RAM sampling, and cleanup receipts follow the working sessions.

Important limitations are real tensor arithmetic on one emulated rank, no real activations/routing, no TP8/EP8 collective, no 60-layer startup, and B2/B3. The operator `SESSION_DIFF.md` is complete against gate start 2: my direct diff shows only its documented M0e renames/paths and the new guarded start window. The gate document also records how those lines descend from the working realprobe2 recovery.

### 3.3 Verdict mechanics

Part A finishes and is scored before Part B starts. The bounds file is SHA256-hashed, Part B checks that hash and `separable`, and final recomputation compares raw Part A records. Missing/duplicate/unplanned items, invalid dose, clean fallback, missed required defects, and cleanup failure have explicit outcomes. The final summary correctly calls PASS a smoke result and disclaims low fallback rate, token agreement, real activations, collectives, and full startup.

That sound structure is defeated by B1's unvalidated channels and B2's different call order. A fabricated warm crash or refused fetch currently produces PASS (**MEASURED**). No PASS from these exact scripts should be accepted until those cases are fixed and added to the fixture suite.

### 3.4 Evidence applicable to final bytes

The clean handoff is narrow but feasible: if the only source edit is replacing `None` with the exact consumed tuple, Part B's assignment is the same runtime operation and its numerical evidence remains relevant to those constants. It does not cover any other host change, new patch identity, or new environment. B4's deterministic finalizer and exact-diff review are therefore required; a smoke PASS alone never approves release, agreement, TTFT, or all-fast coverage.

### 3.5 Budget and stop controls

| Quantity | Assessment |
|---|---|
| Expected ~8.6 GPU-min | **CLAIMED, plausible but not validated.** Basis: gate start 2 took 63 s to SSH, launcher 366 s, and M0d's two builds took 168.2 s (**MEASURED**: retained report/stage JSON). The new per-item allowances are not measured. |
| Item time | Gate's 21 items sum to 64.4 s, mean 3.0667, median 2.7, range 2.6-10.7 s (**MEASURED**: my aggregation). M0e's 6 s Part A and 5 s Part B estimates are **CLAIMED** and include unmeasured inverse/FP64 work. |
| Fetch | 21.7434 GB at the retained 283.53 MB/s gives roughly 77 s; at 91.52 MB/s roughly 238 s (**MEASURED** rates from gate/realprobe; projection **CLAIMED**). |
| Normal worst case 20.0 GPU-min | **CLAIMED, credible as a cap:** launcher `HARD_END=start+960 s`, clipped stages/cleanup, plus startup/sync/fetch-back allowances. |
| Fuse ~22.5 GPU-min | **CLAIMED approximate:** independent systemd-user stop is armed before start at +22 min. Actual stop latency is not a guaranteed exact billable bound. |
| Approved accounting | 11.7167 used + 20.0 = 31.7167 of 45 GPU-min; fuse arithmetic also fits (**MEASURED** prior receipts; arithmetic here). |
| Operational limits | **MEASURED in source:** fresh strictly-under-$3 quote, <=20 s freshness, one start attempt/hour, one detached launch, HOLD_START restore, STOPPED verification, fuse disarm only afterward. |

The expected number should not be treated as a guarantee; the launcher/fuse, not the estimate, enforces spend.

### 3.6 RUN_TEMPLATE compliance

| Item | Status |
|---|---|
| Pre-registration, seals, fixed rules/items/thresholds | Present and verified; must be resealed after B1-B4 fixes. |
| Fresh nonempty-refusing results directory | Present. |
| Warm-up after restart | Not sufficient: B3, and warm failure is ignored by the scorer. |
| Per-side path gate in execution and analysis | Execution exists; analysis is not independent (B1). |
| Detached execution, incremental evidence, cleanup/fuse receipts | Present and consistent with working sessions. |
| CPU tests/fabricated scorer results | Present, but missing the new negative cases. |
| A/A and balanced order | Not applicable to this numerics-only smoke, but the prereg should say so explicitly. |
| P4 clock log, clean CUDA-graph timing, separate nsys/time-moved ledger | No comparative timing is claimed; a numerics-only exemption is reasonable, but the job header should explicitly state it and why nsys is not cheap/useful here. Admission seconds must not be promoted to an A/B performance result. |
| Determinism comparator | No stock bit-identity gate is used. FP64/statistical comparisons and same-fast-runner bit checks are appropriate to their limited claims. |
| Reviews and owner GO/price | This is one review; exact corrected bytes need fresh reviews and separate owner authorization. |

## Final determination

M0e is a real improvement in structure and its default GPU/launch inputs are well supported by independent CPU comparison. It is not yet safe to call the patch stage-complete: mixed-check policy/rationale and distributed update behavior need correction, and the calibration sequence must match production. The box plan has a credible operational stop envelope and useful real-weight coverage, but its scorer can produce false PASS results and its warm-up/resource evidence is incomplete.

**BOX PLAN: FIX FIRST.**  
**PATCH: FIX FIRST.**
