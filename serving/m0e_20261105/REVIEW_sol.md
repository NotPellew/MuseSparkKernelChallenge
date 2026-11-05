# Independent review of M0e and its sealed box plan

Written 2026-11-05 22:02:49 UTC after `date -u`. Reviewer: Sol, acting as the review sub-agent.

**Box plan: FIX FIRST.**

**Patch: FIX FIRST.**

These are source/CPU review verdicts for the proposed smoke-test stage, not organizer rulings or GPU qualification. The required changes below do not reopen the owner's decisions about unchanged GPU code, the accepted block-gate blind spots, no eight-GPU planted-defect test, or default-on challenge activation.

Evidence convention: **MEASURED** covers inspected source literals/line references, CPU recomputations, and named retained receipts; it does not imply GPU execution in this review. Unless marked CLAIMED, all counts, sizes, thresholds and source behavior below are MEASURED. Predictions, estimates and recommendations are **CLAIMED**. No GPU, VM, Docker, OKC, compiler, network, Git mutation or delegated agent was used. I did not open `serving/m0e_20261105/REVIEW_kimi.md`. All scratch artifacts were confined to one directory created with `mktemp` under `/tmp`; the only repository write is this report.

References: `D:n` = M0e `patch.diff` line n. `P:file:n` = the patched file under `python/sglang/srt/layers/moe/muse_spark_wgs/`, exported from `a55ab7d5` and patched in scratch. `B:path:n` = archived SGLang base, never the old overlaid working tree. Other references are repository-relative.

## Required changes, ranked

### R1 — P1, box: the scorer can report PASS despite missing or contradictory required evidence

`box/m0e_score.py:98-111,136-164,170-207`; `box/run_m0e.sh:175-178`; `box/m0e_probe.py:305-312`.

**Failure scenarios and CPU proof:** starting with the supplied scorer fixture's fabricated complete run, I made each change independently and ran the real `S.final(results)`:

| Fabricated evidence change | Observed verdict / exit |
|---|---|
| Warm stage exit is `137`, with no successful warm record | PASS / 0 |
| Every item has `path={"ok":true,"main_calls":[],"small_calls":[]}` | PASS / 0 |
| Remove every Part B `clean` record | PASS / 0 |
| Put NaN in Part B's main-build clean bias | PASS / 0 |
| Set every Part B mixed clean statistic to `100` | PASS / 0 |
| No Part B `bounds_sha256` field | PASS / 0 |
| Hook record repeats fictitious native/buffer names and width `999` | PASS / 0 |

The supplied baseline fixture itself contains no warm stage. The launcher explicitly proceeds after warm failure, claiming the scorer reads that record; the scorer never does. The warm producer also emits `DONE` without asserting its recorded path/finiteness fields. This is an actual launcher path to an invalid run being scored positively, not merely resistance to malicious JSON.

Part B admission's first successful layer runs the mixed check; later layers skip it. Therefore a later layer's recomputed mixed clean error above the bound can reach the scorer even with a truthful `admission.outcome="fast"`. It is currently ignored. This can certify an untested false-admission case as clean. `path.ok` is also a producer conclusion, not a mechanical recomputation of launch/build identity.

**Cheapest fix/proof (CLAIMED):** require successful warm exit, record, both-build launches and finite throwaway results before Part A; have final scoring independently require these. Validate exact expected defines/names/counts, the complete clean block inventories and bounds for both builds, mixed clean `< MIXED_BOUND`, the consumed threshold hash, and exact hook names/widths. Reject duplicate/unplanned defect records rather than collapsing them into a dictionary. Add independent negative scorer fixtures for the rows above. Preserve the deliberate, reason-bearing representation of detected nonfinite mutants, rather than accepting arbitrary infinity as unexplained evidence. Seal a new packet; do not edit the old seal in place.

Reproduction method: import `tests/fixtures_scorer.py`, call `part_a_items()`, `part_b_items()`, mutate the records, call its `write()` into a private directory, and call its real scorer's `final()`. No GPU is involved. These tests add missing assertions to the supplied 25 passing fixture cases.

### R2 — P1, patch: online-update rejection is not rank-uniform

`P:admission.py:146-181` (`D:252-287`); `B:srt/model_executor/model_runner_components/weight_updater.py:40-75,178-182,328-350,418-423`.

The base explicitly requires `_derived_weight_cache_error` constraints to be startup-determined **and rank-uniform**. M0e sets this marker only after successful local numerical admission. A rank with an early build failure can keep every layer stock, while another rank admits fast layers. The first rank then has no marker and accepts a weight update; the second refuses before loading anything. The result can be a model with new weights on one rank and old weights on another. The per-layer `restore_weights_before_loading` refusal cannot protect the all-stock rank.

**CPU proof:** I extracted and executed the actual base `_unsupported_derived_weight_cache_error` with the optional HPC backend disabled. A module carrying M0e's marker returned its error; the otherwise identical unmarked module returned `None`. This is exactly the two states allowed by `_GIVE_UP` plus per-layer admission. G2 only searches the marker string and does not exercise this distributed contract.

**Cheapest fix/proof (CLAIMED):** establish the refusal from a rank-uniform startup decision before local admission, including the import/build-fallback path, or provide a collective-safe agreement mechanism before any update. CPU-test fast, partial-stock and all-stock simulated ranks through the real base guard and require identical refusal. This is host-only and need not alter compiled inputs or add an eight-GPU test.

### R3 — P2, patch: “exactly once per build per process” is implemented as “until a layer passes”

`P:admission.py:134-146` (`D:240-252`). `_MIXED_PASSED` is populated only after the complete self-test and post-call inverse succeed. If the mixed check rejects one intact layer, the next layer of the same build pair runs the mixed check again. If it repeatedly rejects, it can run on every layer.

**CPU proof:** two calls to the real `prepare_layer`, with packing/build/CUDA activity stubbed and the self-test injecting a mixed-route `AdmissionRejected`, returned `None, None` and received `mixed=True, True`. No cache entry was consumed. This contradicts decision 2, even though the successful path is cached correctly.

**Cheapest fix/proof (CLAIMED):** distinguish not attempted, passed and failed mixed checks; never repeat an attempted check for that build pair. A failed build-level check must keep later affected layers stock, not allow them to bypass it. Keep per-layer block failures separate. Add a CPU fixture for failed-first-layer followed by another layer, and for a per-layer failure before the mixed check has actually been attempted.

### R4 — P2, box: the declared worst-case VM time is not enforced by the stop fuse

`PREREG_m0e.md:124-131`; `box/operator/session.py:129-156,196-206,217-244`; `h200/vmctl.sh` stop branch.

The fuse **requests** a stop at start plus 22 minutes. Its script permits 180 seconds for that stop command and another 60 seconds for status. It does not enforce observed STOPPED at 22.5 minutes. For example, a successful stop taking 120 seconds already exceeds the claimed fuse-case total. A refused/timed-out cloud request has no demonstrated absolute STOPPED bound. The normal-path 20-minute calculation also assumes the historical startup/sync times, although launch is permitted up to start plus five minutes and transport recovery consumes separate time.

**Cheapest fix/proof (CLAIMED):** distinguish expected latency, bounded command attempts and confirmed VM-stop time. Recompute a conservative operational envelope from the actual launch/recovery/stop deadlines, schedule stop attempts early enough for that envelope, and describe the cloud-failure contingency explicitly. If 20.0/22.5 minutes are to remain hard limits, implement and test the corresponding enforcement; otherwise remove the hard-worst-case claim and obtain GO on the corrected envelope. Use a fake clock/slow or failing `vmctl` in a private CPU fixture. No live VM is needed to expose or fix this discrepancy.

The remaining approved-budget arithmetic leaves room for a larger honest envelope; that does not turn the current claim into a stop guarantee.

## Patch: compiled inputs and runtime ABI

**Proved at source/input level, not by compiling:** I independently parsed M0d's literal assignments with Python AST and concatenated the bodies of M0e's source fragments without calling its assembler. CUDA and C++ text equal M0d byte-for-byte. CUDA SHA256 is `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527`; C++ SHA256 is `bf9238761276c88ea043a8ebf161b30d912de2b4418b1b379273fb757d9b230d`. There are 27 stripped header lines. The line-count helper's derived header count of 24 is an accounting error concerning assembled trailing lines; REPORT's 27 is correct.

I also reran and inspected `tests/prove_device_code.py`: every `load_inline` keyword, source, function binding list, extension name, flags, build-child text and PDL setting matches for all six reachable builds: LUT, PRMT, PRMT+SC6, each main/small. These are the old default schedules. Removing the two env knobs narrows the configuration surface; it does not create an additional build. The public admission path requires SM90; SC6 implies PRMT. The impossible public combination SC6 without PRMT is not another reachable build. Under the same toolchain/environment this preserves the requested compiled inputs. No claim of a newly rebuilt binary/SASS comparison is made.

**Independent runtime input trace:** recording extensions intercepted both actual runners on 174 CPU cases: token widths zero through 69, boundary/large widths through 16,384, contiguous and noncontiguous route weights, and deliberately misaligned contiguous int32 ids. Calls matched in build choice, argument order, chunk sizes, storage offsets/strides/dtypes, repaired id alignment, weight-list/scratch identity, rank offset, local count and grid. Output contents were stand-ins; this is ABI/dispatch evidence only.

Scratch tensors have identical shapes and **bytes**, including the BF16 `0xffff` NaN sentinel (ordinary floating-point equality is inappropriate here). Their combined allocation is 164,685,344 bytes. Bank slots remain `[wa,wa,gs13,wb,wb,gs2,no_lut,norm,wa,wb,wa,wb,wa,wb]`. The global scales retain stock's BF16 gate-column/down conversion; norm binding and BF16 effective gain are unchanged. CPU packing fixtures compare old/new bank bytes for both SC6 and ordinary scale layouts, independently of their round-trip checks. New buffer registration introduces no copy at registration. Allocator-aligned banks and chunk strides retain the launcher's vector alignment; no guard offset was added.

Thus I found no fast-path argument, alias, scratch, chunking, dispatch or norm-binding regression for the fixed serving launch. Admission and lifecycle are changed host behavior and require the separate fixes above.

## Host ownership, faults, ordering and memory

The inverse is independently implemented code, with its own bit table and permutation calculations. Its full-layer round trips and real byte mutations pass. Nevertheless, its tables implement the same documented layout as the forward packer, and fixtures B1 explicitly compare one to the other. A shared wrong interpretation of the decoder can pass both. It proves a lossless bijection back to checkpoint bytes, not correct GPU interpretation; the unchanged GPU/packer identity and independent arithmetic qualification are separate evidence.

The protected import and protected timer creation/start fix the earlier availability bugs. On numeric rejection the checkpoint parameters still exist, so the caller can perform the normal Marlin transform. The post-call inverse executes even when the self-test rejects. A detected mismatch or `torch.AcceleratorError` stops loading; a deadline/build failure latches subsequent layers stock; ordinary numerical failures leave previously admitted layers active. The watchdog exits the process on a hang. These dispositions are materially better than the old blanket fallback promise. I did not observe an unconditional new failure inside the fixed-environment calibrated happy path. **The shipped patch itself deliberately rejects every layer because `SMALL_BLOCK_BOUNDS=None` (`D:4405,4431`); this must never be presented as a runnable final fast release.**

The fatal-CUDA wording should be scoped carefully: unchanged launcher `TORCH_CHECK` failures are ordinary RuntimeErrors, not necessarily `torch.AcceleratorError`. A cooperative launch refusal with a subsequently healthy context can therefore fall back. Async context faults observed by the final synchronization are escalated. This is not proof that all possible CUDA failures are represented by one Python exception class.

For the default loader, the model is populated and norm effective weights precomputed before `DefaultModelLoader.postprocess_weights` walks quant methods (`B:srt/models/muse_spark.py:1695-1720`; loader `1075-1096`). That is the required norm-before-admission order. The synthetic real-layer constructor used by the probe follows it. Earlier fast layers and shared scratch remain resident during later admission; failure does not revoke them unless loading terminates.

**Actual registered-state consumers traced from the archive:**

| Consumer | Effect of the new non-persistent buffers |
|---|---|
| `model_loader/post_load.py:28-40,109-220` | Walks both registries, including non-persistent buffers. Newly created non-persistent slots stay on the processing device; same-device restoration does not copy banks. This supports default post-load staging. |
| `model_executor/.../weight_updater.py:40-75` and update entry points | Sees the marker on any module; refusal is before writes locally. Rank-uniformity defect is R2. Restore hook refuses a fast layer. |
| `startup_weight_load.py:188-208` | Storage manifests include buffers, so replacement/pointer changes are observable. This does not refresh `FastMoe.weights`. |
| `utils/weight_checker.py:247-250` | Hash/check iteration includes new banks and derived buffers. This can scan the full resident banks and differs from stock's parameter inventory. |
| `model_loader/loader.py:1873-1908` | Meta structural signature uses state_dict, excluding these new non-persistent buffers. Allocation/loading names remain unchanged; post-load replacement still has a different interface. |
| `model_loader/expert_pack_loader.py:270-309` | Coverage check is Kimi-specific, not the Muse load path. Its parameter-plus-buffer accounting would include banks; no such new Muse check was found. |
| Default memory accounting / graph capture | Uses CUDA availability/allocator usage; buffers are still resident allocations. Graphs capture the tensors actually in the runner list. Registration does not duplicate them. |
| `utils/offloader.py:85-94,150-202` | State-dict transfer omits these non-persistent banks; they remain resident. This is not support for freeing/offloading the bank. |
| Whole-module `.to()` / dtype conversion | PyTorch can replace buffer tensor objects, while the plain `FastMoe.weights` list retains the old ones. CPU proof: after `.to('meta')`, the registered bank is meta but `fast.weights[0]` is still CPU and a different object. No such post-admission move was found in the fixed default loader path. General device-move/offload support must be rejected explicitly or implemented before claiming it. |
| Weight export / remote-instance transfer | Paths enumerating only `named_parameters` omit banks. They are not a supported save/transfer contract for the fast representation. |

Memory sizes from source arithmetic: native codes plus block scales are 905,969,664 bytes per layer/rank; SC6 banks are 587,202,560 + 293,601,280 bytes. Sixty SC6 layers therefore retain 49.21875 GiB of banks, plus shared scratch and tiny scale/norm state. During preparation, native and packed tensors coexist, and the per-expert inverse/FP64 dequantization have substantial temporaries. In the probe, K-scale16 adds another complete bank pair while clean banks/natives are alive; the first hook also creates a second real layer. CLAIMED: this is comfortably below a single H200's retained 143,771-MiB capacity, but it is not a measured M0e peak. Host mappings/page cache for the 21.74-GB fetch fit the retained roughly 201-GB host; new peak measurements are absent. Do not infer full-node memory or startup latency from these one-item calculations.

The summary ledger is process-global and depends on all layer constructors having incremented `num_marlin_layers` before preparation. This holds in the normal full-model construction. Import/timer escape paths caught by the caller bypass the admission ledger, and layered/repeated model construction can affect summary completeness. Treat the summary as logging, not a coverage certificate.

## Self-test soundness and residual risk

The production checks are narrower and clearer. Norm known answers use the real stock finalize's FP32 torch path, BF16 weight, zero/sub-epsilon/sparse/two-slot/dead-slot cases. Empty-route launches cover both builds. Block metrics match the retained gate definitions; nonfinite inputs/statistics and zero reference energy reject. Exact zero layers therefore safely fall back rather than proving a general nonzero-energy guarantee. The fixed mixed batch has both empty and nonempty rows; nonfinite outputs/references reject. The all-empty generic mixed statistic has an unhandled reduction, discussed below under offline work, but the production T784 batch cannot take that branch.

The arithmetic reference shares global-scale selection and stock-rounding semantics with the kernel. It cannot establish their independence. The accepted four-step dominant-channel and balanced-step blind spots are correctly disclosed; no new eight-GPU planted-defect requirement is imposed.

**The 2^-4 threshold is an engineering margin, not an unconditional first-principles bound.** A one-BF16-step perturbation at completed GEMM2, with exact positive norm weights, permits a small relative normalized-output perturbation. But earlier GEMM/SiLU changes can be amplified by cancellation, and “every rounding point differs by at most one step” is an assumption, not a property proved for this kernel. Retained Q3's maximum `row_vs_oracle` is 0.007520260603516935 on L1/r3, T128 (182 directly present FAST-item cases). Those rows concern other inputs/widths, not the new T784 seed or every scale tail. They support plausibility, not transfer or a false-fallback guarantee.

Moreover, a normalized route has norm **at most** sqrt(H), not **at least** sqrt(H). Dropping a 0.25-weight route does not universally imply D >= 0.25; epsilon-dominated or zero expert outputs can make its signal arbitrarily small. The correlation formula for rotated weights also assumes route energies. Correct the “by construction / at least” wording to a measured required negative control. Do not change the owner's fixed threshold on this argument alone. Part B must measure clean margins and actual mutant detection, including the clean values the scorer currently ignores.

The three mixed mutants do change the real kernel inputs in the box probe: the second-largest local route is made nonlocal, local weights are rotated without changing ids, and one local expert is shifted by 16. They are real semantic tests there. The CPU fixture instead computes these mutants through the same FP64 reference and the clean model reuses its decode/rounding helpers; that proves batch/statistic plumbing and synthetic signal, not independent kernel/oracle semantics. Q-expert/O-group16 remain output-statistic mutants; K-expert and K-scale16 run changed inputs/banks through the kernel. The plan states their roles reasonably.

## Mechanical rules and maintainability

Both `check_patch.py patch.diff` and `check_patch.py --selftest` passed. The archive/application also passed `git apply --whitespace=error-all`. Both seals verified: `PINS_m0e.md5` and the 27-file `MD5SUMS_m0e`. Patch MD5 is `9e74599126d94fee9a000ff19b72415e`; size 243,246 bytes; +4,743/-0 across 14 files; maximum added line 367 characters. The checker now matches the snapshot's 409,600-byte ceiling, allowed suffixes/prefixes and forbidden words.

REPORT section 2 is substantially faithful to the supplied snapshot. Eight routed experts, all norms/BF16 boundaries, attention/window/KV and DFlash behavior are preserved in source. Allocation/loading parameter names/shapes remain unchanged and repacking is explicitly permitted. Buffer registration improves ownership, but does not by itself settle the organizer's post-load interface interpretation or the lifecycle bugs above. Stock agreement, exactly 220 tokens and per-load TTFT remain UNKNOWN. The PR/readability/special-casing judgment remains UNKNOWN; a mechanical CLEAN cannot answer it. I used the supplied snapshot as data, not live opening-time rules.

Independent AST/tokenize counts reproduce REPORT's package totals: old host 1,114 physical / 665 code lines; new package host 1,598 physical / 1,160 code lines. These exclude changed existing integration files, so they are not total host footprint across the whole patch. The new package has 109 comment, 125 docstring and 204 blank lines. Native files total 3,089 lines; the largest is 1,534. Separation of packing, admission, build, runner and self-test is materially better for a maintainer, even though the total artifact grew.

With GPU text unchanged, remaining realistic cuts are host repetition, excess bookkeeping/formatting, and a narrower/factored admission/reference implementation. Those are not automatically semantics-free deletions. Compaction alone does not fix the private JIT, absent registered tests or inactive CUDA. Moving the common loader can preserve CUDA source but changes build inputs and requires separate qualification; pruning/renaming CUDA violates the current identity decision and is deferred. `SMALL_T=(4,32)` is still a load-shaped inherited scheduling policy; its new comment truthfully admits no serving basis. There is no direct prompt/load-level detector, but no new causal justification for this range or the native fitted tables. Do not call those resolved.

## Prior findings: disposition of REPORT section 3

| Prior finding(s) | Independent disposition |
|---|---|
| Real-layer row-gate false fallback | Replaced in design, **not demonstrated fixed**. Small-build calibration and all new GPU admission remain unmeasured; current patch keeps stock everywhere. |
| Monolith / embedded CUDA / separation | Materially addressed; host/GPU responsibilities separated. Native fragments still form one translation unit, bespoke JIT remains. |
| Registered upstream tests / benchmarks | Not supplied. Challenge path restriction explains a companion PR; it does not satisfy upstream CI. |
| Import/timer escape and “never raises” | Addressed by protected import/start and explicit fatal policy. Caller escape paths still limit ledger completeness. |
| Banks outside registered state / online updates / restore | Partially addressed. Registration and local restore refusal work; R2 and stale references after moves remain. “Fixed” is too strong. |
| Shared scratch / concurrency / globals | Explicitly retained with mode guards. Fixed launch has one lane; arbitrary future concurrency/multi-model execution is not established. |
| Dead host helpers/overwritten variants/stale knobs/history/whitespace | Addressed in host source; `_ext` correctly retained for the child. Native dead/debug branches intentionally remain. |
| Two eager env switches | Removed with original default build inputs preserved. |
| Coverage inventory / summary | Improved logging; not a machine-readable all-rank coverage proof. |
| SMALL_T / fitted tables / challenge names / common JIT / inactive CUDA | Explicitly deferred, not fixed. Default-on remains the owner's decision. |
| Stale checker and old rule table | Ceiling fixed; old frozen table superseded, not rewritten. Current judgment caveats remain appropriate. |
| X1 inverse overclaim | Narrowed appropriately, but shared layout interpretation still needs an independent decoder answer. |
| X2 EP rank/size/map | Correctly derived from the layer/group with CPU negative cases; no hard-coded rank spoof in production. |
| X4 norm dtype and dead slots | Addressed using stock's actual FP32 finalize path. |
| X7 empty / nonfinite | Both builds tested; production block/nonfinite handling is conservative. Generic all-empty mixed handling is incomplete offline. |
| Mixed routes / slots / chunk handoff | Added real arithmetic check and mutants, but R3 breaks the exact-once policy and the claimed universal mutant lower bound is false. |
| Blind-spot disclosure / memory-damage policy | Substantially addressed, with the owner's accepted residual risk preserved. |
| X3/X5/X6/X8, other widths, independent global-scale/decode | Moved to **unqualified, defective offline code**, not completed coverage; see below. |
| Separate Part A, hash, no-separation stop, held-out smoke label | Implemented in process order; scorer has R1 gaps. Sample-size language is appropriately modest. |
| New pins, warm-up, path/scorer fixtures | New seals and fixtures exist and pass. Warm/path evidence is not actually enforced end to end (R1). |
| Agreement prerequisite | Explicitly dropped, with the information sacrificed stated. No agreement claim is made for this smoke run. |

## Offline code: required before relying on the deferred coverage, not extra work in this smoke session

`offline/qualify_offline.py` must not yet be described as discharging the moved findings:

- `synthetic_layer:54-58` never initializes `norm.weight`; the archived norm constructor uses `torch.empty` (`muse_spark_layers.py:72`). Its effective gain is uninitialized, potentially nonfinite or not representable under the kernel norm contract.
- `build_fast/reference:75,83` hard-code local offset 64, including for real items at other offsets. `check_global_scale:238` passes `fast.weights[7]` (w' = effective gain minus one) to `B.ref_models`, whose argument is the effective gain itself. A legitimate unit gain becomes zero in the independent reference. This is a deterministic harness false negative, not evidence against the kernel. It also assumes a serialized norm object can load with `weights_only=True`, without specifying that artifact contract.
- `check_widths` starts at T1; `mixed_batch(1,...)` has only an empty row. CPU execution of the real statistic on exact-zero outputs raises `RuntimeError: max(): Expected reduction dim ... input.numel() == 0`. The planned width campaign cannot finish as written.
- `check_library_id:147-151` accepts two empty library inventories as PASS (CPU reproduced). It needs a complete independently expected build/rank inventory, valid hashes and actual identities.
- `check_soak:207-217` queues eager Python calls, never captures/replays a CUDA graph; defaults to 100, not the established queued-graph qualification. It cannot replace the retained graph soak.
- The “shared global-scale semantics” mutant uses equal synthetic gate/up scale columns and changes only the kernel slot while leaving the reference untouched. That no-op cannot demonstrate a shared wrong-column blind spot. Width docstrings also promise iso block gates that `check_widths` does not execute.

Cheapest proofs are CPU/static inspection and small stand-ins; fix these before scheduling any separate offline qualification. The current box smoke does not invoke this file, so adding those GPU campaigns to this run is not requested. Claims should say “scaffolding, not validated coverage.”

## Box execution path, data and session

Part A intentionally bypasses admission but uses the real build/pack/ABI/runner. Part B calls real `admission.prepare_layer`, and once calls the real quantization hook and `_forward_marlin`. Real layer construction invokes the original `create_weights`; CPU mmap tensors are copied into the device-created native parameters. Rank emulation overrides `runtime_context.get_parallel` for admission/hook, supplying exactly the EP fields that new admission reads. Construction occurs outside that override and gets the published single-GPU expert-TP-size-one context. The forward does not consult the fake group. This is adequate for a **single-rank EP8-local emulation**, not EP8 collectives or a full model. The helper's namespace does not proxy arbitrary parallel fields; broadening its use would be unsafe.

The hard path producer expects main launches `[384,384,256]` and small `[32]` repeated 32 times, plus actual extension names from define tuples/source hash. These are real paths, not local kernel stubs. R1 concerns independent enforcement of the records, not absence of the producer checks. Only real observed scale families are qualified by this run; it does not prove all six source-equal builds run on real weights.

I independently checked all fetch entries against the pinned tensor map: **141 ranges / 21,743,400,960 bytes**, correct file/dtype/shape byte lengths, in-tensor bounds and rank-slice offsets. The cap is 25e9 bytes. Remote preflight actually demands 50e9 free bytes on `/var/tmp`, plus space in repo and `/tmp`; this is stronger than the launcher's standalone 25-GB check. The reused range fetcher/pins and metadata-only result transfer preserve the no-weight-egress design. No real data was fetched here.

`SESSION_DIFF.md` is accurate for the session source: names/patterns, start-window handling, launcher target and cleanup identities are the changes. The host sampler is byte-identical to the working gate session; preflight changes only probe names. The successful gate start-2 and realprobe2 chain supports detached launch, elevated root-owned-tree rsync, transient SSH recovery, incremental transfer and quarantine of deleted PID files. The new hash/sync manifests must still be materialized and checked before GO. The old SGLang overlay cannot be uploaded as a clean base: existing base-tree verification must pass against the selected exported/base input; do not repair it on the box under this review.

Price is gated strictly below three USD/GPU-hour; hourly start spacing is checked both by the session and vmctl; no retry of the start/ambiguous launcher is implemented. HOLD_START is restored byte-for-byte in normal/exception cleanup and the fuse; STOPPED is observed before fuse disarm. These are sound operational controls, subject to the distinction in R4 between requesting and confirming stop. SESSION_DIFF describes inherited code accurately, not a measured M0e execution.

Part A precedes Part B in separate processes. Only successful `part-a` scoring starts Part B; the probe checks the artifact SHA256 and separability before setting bounds. Final scoring recomputes the artifact and verifies its hash. These are useful controls, despite the missing consumption-hash assertion in the final scorer and its other R1 omissions. At exactly zero clean noise the scorer substitutes D/R for the preregistered sqrt(N*D); explicitly specify that edge case in the next prereg rather than claiming literal formula equivalence.

Expected **about 8.6 GPU-minutes is CLAIMED and plausible**, not measured: retained gate builds were 168.2 seconds, its 21 items averaged 3.0667 seconds, and its fetch warm-up overlapped work. M0e adds inverse passes, repeated repacks, additional FP64 mixed references and a real hook; old per-item timing is a weak predictor. The expected total is not proof of a 20-minute worst case. The independent host sampler exists; the probe has no dedicated CUDA peak-memory sampler or per-phase inverse/reference timing, so admission seconds alone will not establish the new peak or explain its components.

## RUN_TEMPLATE and final-byte handoff

| Template requirement | Assessment |
|---|---|
| Sealed rule, candidates, scorer; fresh result directory | Present and verified locally. Preserve old packet; fixes require new seals/version. |
| Throwaway warm load in its own process | Present structurally, but not enforced on failure: R1. |
| Hard per-side path gate | Producer records real builds; final recomputation is missing: R1. |
| A/A, balanced order, P4 clock gates, unprofiled graph timing | No performance A/B is proposed, so not necessary for numerical smoke. Reported seconds must remain operational observations, not speed claims. |
| Separate both-arm nsys / time-moved report | Skipped; the launcher header/prereg do not explicitly give the numerics-only exception required by item 8. State that exception in the replacement packet. |
| Determinism comparator | Hook-vs-runner identity compares the same code/input and is an integration assertion; it is not stock equivalence or an A/A-free accuracy claim. No new determinism qualification follows. |
| Local CPU/stub/fabricated chain checks | CPU and scorer rerun passed; stub covers selected measurement helpers, not the whole operator/real-loader lifecycle. No local GPU was run or required by this review. |
| Final verdict / exits | Explicit verdicts exist, but fail-closed implementation needs R1. Custom documented exits are broader than the generic template. |
| Reviews and GO | This is one independent review; the other vendor and owner's separate start GO remain external gates. |

**Final bytes are not yet qualified.** A clean handoff is possible but must be made explicit: preserve the pre-run patch/seals, preserve and independently recompute the Part A artifact and consumed hash, derive a new final patch by changing only `SMALL_BLOCK_BOUNDS=None` to exactly the artifact tuple, and create fresh tree/patch/package seals. Review that exact diff and rerun CPU/source/ABI checks. Part B's runtime assignment can then support numerical evidence for those same constants, not arbitrary later host changes. R2/R3 and any other pre-run code corrections need review before their own run; they cannot silently inherit results from these bytes. Full real-model fast coverage, token agreement, TTFT and all-rank startup remain later gates even after a smoke PASS.

## Reproduction and scope of the CPU results

Full `tests/fixtures_cpu.py` (no `--quick`) passed **78/78** in **130 seconds** on this review's CPU; scorer fixtures passed **25/25**. The device-input proof returned IDENTICAL. I ran inspected scripts through an import wrapper retaining their original REPO inputs but redirecting their module-level HERE output destination into the private work directory; `TMPDIR` was also inside it. `CUDA_VISIBLE_DEVICES=''`, `-I -B`, and CPU thread limits were used. This avoids the scripts' otherwise hard-coded repository output writes. Both complete-bank configurations and mutants ran.

Important limits of these green fixtures: B1 compares inverse constants with the forward packer's, G2 tests only a string, F-series faults stub the actual packer/self-test/build, and mixed clean/mutant CPU models share reference helpers. Scorer fixtures fabricate the expected outputs but omit entire mandatory evidence classes, as R1 proves. They are useful unit tests, not GPU or fail-closed certification.

The independent checks additionally covered source assembly, 174 ABI traces, scratch byte equality, all fetch ranges, actual base update-guard rank asymmetry, repeated failed mixed-check flags, all-empty mixed failure, empty library-inventory false PASS, and the adverse scorer cases above. The private directory remained below 2 GB; its measured size before final cleanup was approximately 74 MB. No retained raw result or sealed file was modified. The directory is deleted after completing this report; reproduction methods and decisive outputs are retained here.
