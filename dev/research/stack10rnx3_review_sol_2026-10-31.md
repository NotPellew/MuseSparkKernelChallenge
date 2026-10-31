# Independent Sol review: stack10rnx3w base and J1b/J3 v2

Review snapshot: 2026-10-31 12:16:31 UTC. **NEEDS FIX; neither qualification job is release-ready.** The corrected one-layout and terminal-backend design passes the source/CPU checks described below, but compiler cleanup and qualification acceptance still have reproducible gaps. This is not a second-vendor source PASS and cannot authorize base promotion, an H200 release, a judge check, or submission.

I read TASK.md, AGENTS.md, problems/decode_layer/TASK.md, the relevant portability/infra/serving KB notes and RUN_TEMPLATE, the explicitly requested old rnx2 Kimi F1–F6 report, and the author's fix handoff. I did not read another current rnx3 review or contact another reviewer. No comparison was performed before sealing this report. The old findings and the author's 85/85 and KEEP checks were leads; the conclusions below use source tracing and additional probes.

Only this report and isolated CPU scratch under `/tmp/stack10rnx3_sol_Owd8S3/` were written. No candidate/generator/gate edit, git command, GPU/build, SSH/VM/H200/queue, okc, install/download, external message, or subagent was used. Candidate imports were CPU-only with `CUDA_VISIBLE_DEVICES=''`, bytecode writes disabled, and heavy operations replaced by CPU fixtures. The scratch probes' simulated compiler threads were released and joined; every probe process completed.

## Severity-ranked findings

### R1 — HIGH / F3 unresolved: compiler cleanup is absent on exception paths, and budget exhaustion raises while the compiler is alive

**Sites:** `problems/decode_layer/stack/stack10r/cand_stack10rnx3w.py:14734-14742` starts/temporarily joins compiler threads; `:14779-14783` raises from `_np_fail` without joining; `:14841-14854` puts final cleanup after warm-up/self-test/guards/optional prepares; `:15341-15347` only joins until the budget end. Same behavior in rnx3.

**Trigger:** a late compiler is still running when guard checking raises, mandatory bank construction fails, or the final join reaches the budget end. The latter deliberately raises instead of returning a state, but it still leaves the live thread behind. Earlier exceptions bypass the final join entirely. This matters to a caller that catches prepare failure and retries/falls back in the same process: old `load_inline`/nvcc work and extension-cache mutation can continue after failure was reported.

**MEASURED CPU proof:** the actual `prepare()` was run with an Event holding the initial `_moe` build. With `NP_BUILD_S=0`, an injected exception at the real `_check_guards` boundary returned control with `_moe` alive (`probe.jsonl:11`). Separate runs of the explicit mandatory-bank failure and budget-exhaustion branches also raised with `_moe` alive (`more.jsonl:1-2`). This uses deterministic Events, not a timing race; the probe then releases and joins its own thread (`probe.jsonl:12`). No compiler was really started.

The successful-return property is improved: a live thread prevents `return st`. Late/error flags also make a returned state nonqualifying. That narrower property does not satisfy the requested cleanup on **all exception/late paths**. The author's hung-build test at `test_stack10r3_cpu.py:310-312` only requires a raise/no returned state; it does not require no live compiler after the raise.

**Fix direction:** use exception-safe ownership of every started thread, including partial thread-start failure and `_np_fail`. Join before either returning or propagating failure. Because an in-process compiler cannot safely be killed, exceptional cleanup may need to wait beyond the admission budget; the external job timeout can terminate the job. Keep the honest admission-only contract and add no candidate watchdog/process. Add deterministic probes requiring no live owned thread after every exit, not merely no qualifying state.

### R2 — HIGH / F4–F5 unresolved: both job tails ignore a failed driver after valid output has been written

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b_v2/j1b_job.sh:52-58`; `dev/research/portable_jobs_2026-10-31/j3_cold_v2/j3_job.sh:45-53`.

**Trigger:** the driver writes its result/artifacts and then hangs, times out or crashes during teardown. J1b records `PIPESTATUS[0]` but consults it only if no verdict text exists. J3 merely prints that status, then independently accepts the artifacts. Neither path gates `tee` or the scorer process status against the parsed verdict. A complete-looking output directory is not evidence the launched process finished successfully.

**MEASURED CPU proof:** executed the exact final shell stanzas in scratch, with `timeout` replaced by a shell fixture that emits PASS and returns 124. Warm produced `RC=0 VER=x=PASS`. Cold printed `driver rc 124`, ran the unchanged real J3 parser on a complete fixture, then produced `RC=0 VER=x=PASS` (`more.jsonl:5-6`). No top-level job or git command ran.

**Fix direction:** enforce the allowed driver rc/verdict mapping and all pipeline/scorer statuses. In particular, a PASS needs driver rc 0, a complete scorer run, and successful output capture; timeout/signal/unexpected rc is INVALID even if PASS text exists. Keep ordinary numerical FAIL distinct from infrastructure INVALID. Test PASS-then-124/139 and scorer/tee failure at the actual shell boundary. The warm-up rc checks at J1b `:45-47` and J3 `:40-42` are already real checks and should remain.

### R3 — HIGH / F4 unresolved: incompatible SGLang lookup patterns are certified as an installed hook

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b_v2/j1b_driver.py:82-108`, especially `:106-108`; job closures at `j1b_job.sh:16-24` and `j3_job.sh:15-24` do not pin the effective SGLang loader/ninja files.

**Trigger:** an installed SGLang version has callable `ninja.build` and `loader._build_lock`, but `load_jit` uses previously imported/captured aliases instead of those module attributes. The installer wraps the attributes, performs a vacuous `if ...: pass`, and returns `installed` even when `loader.ninja` is absent/different. Compilation can then happen with zero records. Missing callables do become INVALID; incompatible call patterns do not.

**MEASURED CPU proof:** a compatible fake loader using `_build_lock` and `ninja.build` through the module globals recorded both entries (`probe.jsonl:16`). A fake loader using `build` and `saved_lock` aliases performed the build, recorded nothing, and still returned `hook='installed'` (`:17`). These exercise the actual installer, not a copy of its predicates.

For the **vendored source inspected here**, the intended hook locations are correct: `serving/sglang/python/sglang/kernels/jit/utils/compile/loader.py:18` imports the ninja module, `:147` looks up `_build_lock`, and `:178` looks up `ninja.build`. The crash flag raises before either at `:140-145`. This is a source result for that version, not proof of the package actually loaded on the H200. The job launches plain `python3` and does not force/hash that effective loader closure.

**Fix direction:** fail INVALID unless the effective loader version and both runtime lookup sites are verified; bind their source identities to the release. An actual hook positive control must prove the paths being monitored are those the loader calls. A nonzero observed build must continue to fail cold qualification, including failed builds leaving no `.so`. Do not rely on the post-run artifact scan alone. The author's handoff statement that direct-import versions become “hook absent” is disproved by this fixture.

### R4 — HIGH / F4 unresolved: J3 promotes the driver's explicit TEST-ONLY output into production PASS

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b_v2/j1b_driver.py:283-292`, `:388-405`; `dev/research/portable_jobs_2026-10-31/j3_cold_v2/j3_gate.py:37-48`; `j3_job.sh:37-49` inherits the test environment.

**Trigger:** `J1B_TEST=1` reaches J3's child. The driver fabricates its state/results, marks `device='FAKE'`, `test_only=true`, and prints `J1B TEST-ONLY RESULT PASS`. J3 ignores those fields and the driver's result class. Its own final line is nevertheless `J3 RESULT PASS`. Warm's grep excludes the TEST-ONLY result label; cold's postprocessor removes that separation.

**MEASURED actual entry/parser proof, CPU only:**

```text
J1B_TEST=1 ... j1b_driver.py X --expect .../expect_j3_rnx3w.json --out <scratch>/cold_actual_test_only --mode cold
  J1B TEST-ONLY RESULT PASS budget OK 123.0s
... j3_gate.py <scratch>/cold_actual_test_only .../expect_j3_rnx3w.json
  J3 RESULT PASS
```

Both real CLI processes exited 0. Artifacts: `cold_test_only_driver.log`, `cold_test_only_gate.log`, and `cold_actual_test_only/j1b_info.json` under the scratch directory. The printed seconds are **synthetic fixture values**, not GPU or prepare measurements.

**Fix direction:** production job and parser must reject test mode, test-only receipts, fake devices, and a nonproduction driver result. Keep a separate test-only parsing API/label for CPU tests. A synthetic run must never become a qualifying base receipt.

### R5 — HIGH / F3–F5 unresolved: receipt checks accept contradictions, incomplete coverage evidence, and an over-budget warm draw

**Sites:** `dev/research/portable_jobs_2026-10-31/j1b_v2/j1b_driver.py:115-161`, `:189-233`, `:353-363`, `:386-406`; `dev/research/portable_jobs_2026-10-31/j3_cold_v2/j3_gate.py:51-63`.

The driver records independently observed `bank`, `layouts_held`, BFP/v18/Lt/RR state and per-T facts. The receipt gate checks many fields inside `rec['receipt']`, but does not cross-check the independently observed layout/bank against that receipt. Warm also counts receipt lines without parsing/equating their JSON. MoE coverage accepts `{ran:true, complete:true}` with no planned/checked/unchecked sets. A finite `t_s=900` passes if `within_budget=true`; that boolean is never recomputed from time/budget. Warm's separately measured `prepare_full_s` only selects an “OVER” label, not a failing verdict.

**MEASURED CPU mutations through the real gates:**

| Mutation of an otherwise passing fixture | Actual verdict | Evidence |
|---|---|---|
| J3 final `layouts_held=['wgs','marlin']`, receipt still WGS only | PASS | `probe.jsonl:23` |
| J3 final `bank=true`, receipt says false | PASS | `:24` |
| J3 receipt `t_s=900`, `within_budget=true`, outer prepare 123 | PASS | `:25` |
| J3 missing planned/checked coverage, `ran=complete=true` | PASS | `:26` |
| Warm receipt log `{}`, state receipt otherwise valid | PASS | `:39` |
| Warm actual layout disagrees with receipt | PASS | `:40` |
| Warm receipt `t_s=900`, `within_budget=true` | PASS | `:41` |
| Warm missing planned/checked coverage | PASS | `:42` |
| Warm state RR true, receipt RR false | PASS | `:43` |

The actual warm `main()` with the fake boundary supplying `prepare_full_s=901` exited 0 and printed `TEST-ONLY RESULT PASS budget OVER 901.0s` (`more.jsonl:7`). This proves the real verdict logic is missing the gate; it is not a claim that the candidate actually took that long.

**What is fixed:** J3 outer `prepare_full_s` and receipt `t_s` reject NaN, Inf and negative values; wrong `moe_layout` fails; an ordinary driver INVALID remains INVALID; an observed SGLang build fails; missing hooks are INVALID. J3 catches differing **log versus state receipt** JSON. Missing receipt lines cannot pass (currently FAIL rather than INVALID). See `probe.jsonl:19-22,30-37`. Those improvements do not cover receipt-versus-independent-state contradictions above.

**Fix direction:** validate a strict receipt schema and full planned/checked coverage against the pinned candidate's plan; recompute completion/unchecked, finite budget inequalities and admission consistency. Compare receipt facts to independently observed final state, and compare printed/stored JSON in both modes. Gate actual full prepare elapsed in warm as well as cold (the receipt's rounded timer and outer synchronize timer differ legitimately, so permit only documented rounding/synchronization differences). Gate the actual per-T dense/RR/O1 paths if the expectation claims them; the current per-T table covers MoE only. Re-observe/re-gate after checks/capture if the result is to attest the state actually exercised.

### R6 — MEDIUM / F4 unresolved: J3's prefix waiver and result-count checks are broader than the specified evidence

**Sites:** `dev/research/portable_jobs_2026-10-31/j3_cold_v2/j3_gate.py:27,64-66`; `dev/research/portable_jobs_2026-10-31/j1b_v2/j1b_driver.py:191-201`.

**Triggers/proofs:** a driver INVALID reason `P moe vs Marlin check took corrupt receipt; INVALID OTHER` is discarded by `startswith(WAIVED)` and passes. Replacing the result file by duplicates of one eager and one graph case, preserving the total counts, passes. Replacing every status with `SKIPPED` also passes (`probe.jsonl:27-29`). The parser counts modes and looks only for ERROR/FAIL; it does not require the exact seed/case/mode set or status PASS. This is a parser evidence gap, not an allegation that the current driver normally emits these values.

**Fix direction:** the v2 driver already omits warm P in cold mode, so remove the obsolete waiver, or use a typed, exact reason with validated numeric fields. Validate the unique expected result key set and status enum, requiring PASS for every required key. Treat missing/unknown/malformed evidence as INVALID. Add these mutations at the actual disk-parser boundary.

## Original F1–F6 disposition

| Original finding | Disposition for these exact pins | Basis / remaining gap |
|---|---|---|
| F1: one retained MoE representation | **RESOLVED in source/CPU returned-state paths** | Healthy warm/cold WGS has no bank; all agent failure/rejected-PRMT branches commit Marlin only; diagnostic rnx3 remains nonportable. Lifetime details below. |
| F2: terminal lawful backend; no revival | **RESOLVED in source/CPU dispatch** | All T 1..512 use one validated route; missing bank/route raises. No partial/unvalidated or known-bad agent is revived. Actual consumer boundary exercised. |
| F3: honest budget, joins, coverage | **PARTIAL / UNRESOLVED** | Admission-only wording and fail-closed coverage selection fixed; exception/late cleanup R1 and gate consistency R5 remain. No hard bound or hardware duration established. |
| F4: cold J3 actual build entry/parser | **PARTIAL / UNRESOLVED** | Vendored lookup is hookable and many original mutations now reject; R2–R6 still prevent qualification. |
| F5: candidate-specific warm gates/launch | **PARTIAL / UNRESOLVED** | Separate expectations, no eager WGS bank, isolated throwaway warm-up and warm-up rc checks fixed. R2/R3/R5 remain; full runtime switch coverage absent. |
| F6: gluev2/B2/N1/N2/N3/Lt | **RESOLVED at reviewed source scope** | Disabled alternatives cannot run, precision boundaries and per-layer suffix retained; source identity/CPU checks below. Hardware numerical/race/serving qualification remains unperformed. |

## Independent source and CPU evidence for the resolved portions

All candidate line references below use `cand_stack10rnx3w.py`; corresponding bodies in rnx3 are identical except the variant/layout flags.

**F1 storage and consumers.** `:13387-13432` stores one physical WGS code-plus-scale stream per w13/w2 in `ma_w[12:14]`. Slots 0/1/3/4/8/9/10/11 alias one 16-byte placeholder; 2/5 are original tiny FP32 global-scale tensors, 6 the decode LUT, 7 the original BF16 norm. The host launcher fills alias pointers at `:9092-9103`, but `OKC_WGS`'s producer reads `p.wAs/p.wBs` at `:8084-8093`; setting `wAn` to the same address creates no second storage. Main's WGS build is selected for every T with the accepted PRMT suffix (`:9300-9310`). The non-WGS producer bodies are compile-time alternative paths, not consumers of the placeholder in this build.

`_np_layout_plan` at `:15238-15246` chooses **marlin_only** on PRMT rejection in the one-layout file; prepare then builds no MoE agent and never calls the multi-layout branch (`:14722-14748`). Any bad/incomplete/not-admitted/sweep/build case sends all builds to Marlin. Before building that mandatory bank, `:14816-14823` releases `ma_w`, scratch and its guards via `:15315-15327`. `_GUARDS` owns the scratch allocation, not a hidden expert-weight copy; its matching entries are removed. `ma_w` has no separate module-global weight owner. On a successful check, the prepare reference's dequantized expert cache is cleared at `:15421`; its temporary tensors and `_wgs_copy` temporaries are not in returned state.

`_marlin_bank` at `:14381-14407` clones checkpoint tensors transiently, then returns only the SGLang-repacked bank; no closure retaining the layer/checkpoint copies is returned. Its live consumer is `_marlin_experts` at `:14410-14459`. The vendored stock conversion at `serving/sglang/python/sglang/srt/layers/quantization/marlin_utils_fp4.py:468-568` is the ordinary baseline NVFP4 Marlin path, including its standard scale handling. This is a lawful supported fallback, not the disabled agent under another name. It may cold-JIT and exceed admission estimates; qualification correctly must not treat it as the intended WGS route.

**MEASURED CPU:** actual prepare with fake build/launch boundaries returned WGS only with zero bank calls for healthy warm and cold, and Marlin only for sweep failure, known-bad warm/cold, rejected PRMT, build failure, partial validation and unadmitted check. The released-agent cases had no retained MoE scratch guards; mandatory bank failure raised (`probe.jsonl:1-10`). Caller-owned checkpoint tensors are outside returned state; the serving integration must drop checkpoint parameter aliases after successful repack, as `serving/PORT_PLAN_moe.md:10-28` describes. This candidate is not a completed serving integration or a whole-model memory measurement.

**F2 actual call boundary.** `_np_moe_routes` at `:15272-15278` accepts agent only after every planned check for that build passed and its layout remains held. `_np_moe_backend` at `:15281-15291` never toggles. `_after_attention:15964` reads that terminal choice; `:16003-16017` sends the selected layout to the actual agent/Marlin call. Unknown exceptions propagate; mandatory missing bank raises during prepare. The check loop `:15385-15427` records checked T only after the launch/reference comparison, marks nonfinite comparison failure bad, and leaves unvisited T unvalidated. Dispatch family coverage is not a claim of numerical validation at every T.

**MEASURED CPU:** beyond querying the helper, the actual `_after_attention` body was executed to its expert consumer, with CPU tensors and fake dense/Triton launch boundaries. Across T 1..512, each agent call reached the agent consumer with the exact `ma_w/ma_scratch` aliases; each Marlin call reached Marlin; each missing route raised (`probe.jsonl:13-15`). This proves dispatch, not GPU math or graph safety.

**F6 boundaries and portability.** `NP_TUNE=False`, `NP_GLUEV2` all false, `NP_O1=False` (`:325,338,15594`). `_np_hard_disabled_check:15330-15338` rejects nondefault enablement at prepare; `_after_attention:15890-15894` rejects a forced/state-injected v2 path and fixes v2 false; every residual v2 branch starts with a raise. The old compiled gluev2 bodies are consequently unreachable. Hard-disabled switch states are rejected, not alternate qualified paths.

| Boundary | Source checked |
|---|---|
| Completed qkv/gate GEMM before QK norm/RoPE/gate | Kernel dispatch produces BF16; fallback `_qk_prep:13745-13750` explicitly rounds all completed components before nonlinear consumers. |
| Completed attention PV before norm/gate | `pr8:1057-1062`; every embedded finalize use at `:1785,1946,4177,4235,4353` rounds before norm statistics. FA3 returns BF16; Triton combine is called with `NORMGATE=False` at `:15588-15590`, stores BF16, then norm/gate consumes it. |
| o GEMM before post-attention norm | `_boundary1:14096` rounds before statistics. O1/pre-TP statistics and gluev2 remain unreachable. |
| Pooler GEMM before pre-expert norm | `_route:14125` rounds pooled output only; split BFP output is already BF16. Router logits remain FP32. |
| MoE gate/up before SiLU; completed w2 before norm | `yb16:6045`, generic epilogues `:6062-6079`, skinny/fat variants `:6469-6479,6510-6520,6544-6554,6777-6787,6818-6828,6852-6862,7658-7662,7779-7817`, WGS `:8225-8242`. Intermediate/output BF16 stores preserved. Marlin's activation/output buffers are BF16. |
| Unpooler GEMM before post-FFN norm | `_boundary2:14370` rounds before gain/norm. |

The prepare-only `_np_moe_ref` intentionally uses FP32 reference math; it is not an enabled timed implementation. Router T<=8 uses the original FP32 tensor at `:14690`, normalization before the dot at `_r_rstd_k/_r_logits_k:15802-15837`, and the final FP32 override at `:15993-15995`. BF16 checkpoint norm weights are retained; gain is formed in FP32 at use. Router hi/lo is used above that boundary as allowed. No new norm of an o partial before TP all-reduce was found. Required real collectives still belong between the same producer/consumer stages as in the baseline; harness identity collectives do not prove a serving port. The existing sliced-unpooler policy is unchanged; no new zero-tail dependency was introduced.

N3 remains fixed for serialized per-layer prepare: `_moe_get:9313-9334` keys the cache by `(kind,sfx)` and real sweep/check/runtime lookups pass this layer's stored suffix. Concurrent/reentrant prepare and unrelated ambient extension mutation are not certified.

**Losslessness, independently checked:** the actual `_wgs_copy/_pack_codes_nat` were run on CPU with a full pair of 256-row units, all code/scale byte ranges represented, and interleaved gate/up row order. An independent inverse recovered both code nibbles and scale bytes bitwise with identical total byte count (`probe.jsonl:47`). The PRMT domain guard is checked before layout/build selection; excluded scale bytes go to stock Marlin, not PRMT decode. The BF16 codec source at `:12810-12840` retains low bits/sign/exponent offsets plus exact escape deltas and rejects unsuitable inputs; an independent inverse of the actual packer, including one escape, was bit-exact (`more.jsonl:4`). Dense raw/v18 weights remain BF16; the FP32 router remains available. These are CPU packing/source proofs, not WGMMA/HMUL2 hardware qualification.

**Lt closure versus BOARD:** independently compared 18 AST nodes covering the full `tt_lt_*` sources, builders, loaders, `_gld_lt_prepare`, and v18 loader/glue to `problems/decode_layer/stack/stack10/cand_stack10.py`: no difference. Full `tt_lt__LT_CPP` SHA-256 is `8b47136b8cfbaf5dc634084a70147edb63078961b4b70aedaea754e8160c7e60` (`more.jsonl:3`). This includes the complete source, not a short excerpt or retained function name.

## Source, gate and hardware readiness are separate

**Source:** F1/F2/F6 have the scoped PASS evidence above; R1 prevents an overall source PASS. `cand_stack10rnx3.py` is explicitly `multi_diagnostic`, cannot be a serving candidate, and cannot gain eligibility from its diagnostic checks passing. Nothing here measures the small-T WGS performance cost or closes that direction.

**Gates:** NOT RUN-READY as qualification. The packages do correctly refuse an existing output directory, verify the candidate before import, assert their own manifests and local checker/reference/checks/nvfp4 pins, and make per-candidate fresh extension/Triton caches. J1b copies its warm SGLang cache separately for warm-up and the checked process; J3 uses three empty caches for the checked process. Both warm-ups use the same file in a separate process, gate its rc, and remove only their own temporary cache directory. R2 concerns the subsequent driver/scorer chain. Timeout wrappers are per child, not a sealed whole-job release timeout, and do not themselves attest process-tree/compiler cleanup. A root release still needs a total deadline covering all warm-ups, candidates and analysis plus the exact launch/environment/loader closure. No release command/spec was supplied or run here.

The warm default cache `h200/results/j1_portable/rnx/sgl` is absent in this checkout; no conclusion about its presence, contents or compatibility on the VM is possible without a later authorized root preflight. Bare `python3`, effective package identity, and JIT cache-key compatibility must be recorded there. Merely finding three `.so` names is not compatibility proof; the instrumented probe must establish warm hits.

These jobs call `local_check.SCORED` across three seeds in eager and graph modes; `graph_check(..., False)` does not collect performance timing (`local_check.py:114-139`). **They are correctness/prepare-state diagnostics**, so no performance A/A or per-kernel timing report is required for this scope. They do not exercise the entire conformance/nearby suite, queued replay soak, sanitizers, or guaranteed both states of every prepare-time switch. A cold draw may omit an optional feature, but that is not proof all switch states were exercised. Warm expects optional features on; cold only gates whichever admissions happened. Additional runtime variant/switch coverage must be explicit before broader qualification or D1 acceptance.

RR needs honest owner expectations: WGS-only selects main at every T, and `_np_rr_use:15735-15748` returns false for main. Thus warm `np_rr_ok=true` and the “[path] RR ON” text do not mean actual RR execution. `_np_rr_check` can compare two non-RR calls and finish with `used=[]` (`:15750-15788`). This is not a newly reachable bad RR implementation, but the base/KPERM3 route contract must say actual RR is off for WGS-only. Do not require an impossible RR-on WGS execution or use that flag as proof of it.

**Hardware:** UNTESTED by this review. No H200 compile/prepare, correct-output observation, cold/no-build observation, timing, replay-race qualification or sanitizer ran. Source PASS would only support later root-released qualification. The user's current operational instruction says VM off/no job ready and the existing GO window ends **2026-11-02 02:00 UTC**; no new GO question was asked and nothing was started. This is not a live VM-state inspection. No judge check/submit is authorized. `ALLOWED_BASES.json` remains empty and was not edited.

## KPERM3 owner handshake needed; no package edits

After these source/gate fixes and independent review of the new exact pin, root/KernelLab must supply a base-owner expectation and a genuinely runtime-qualified receipt. The proposed consumer schema is visible in `problems/decode_layer/kperm3_portable/h200_pkg/v2/k3lib.py:115-129,192-215` and `README_V2.md:6-8,26-28`; confirming that handshake does not constitute a review of the v3 A/B harness.

The expectation must bind the final base md5; main/agent at every supported T on the accepted-scale WGS path; one WGS layout/no bank or bank attempt; actual dense/v18/Lt and RR/O1 execution facts; complete checks; finite elapsed/phase limits; no live/late/failed compiler or post-prepare build; and a **separate bad-scale variant** that selects Marlin-only with no agent repack, expected mandatory-bank/nonqualifying metadata, and an explicitly supported warm/cold compilation policy. That fallback variant must not inherit normal-path `qualifying=true` or the main/agent expectation. Runtime evidence must cover the exact pin and both feature/fallback states, plus relevant graph/soak requirements.

Only after runtime qualification and two actual distinct-vendor PASS reports may root accept a `base-qualification-v1` receipt with the required true fields and review hashes, resolve/confirm the proposed schema, and populate ALLOWED_BASES. This report supplies no PASS entry. Root can route R1–R6 to KernelLab; no fixes or messages were implemented here. prepare_fast future changes and the separately reviewed v3 A/B harness are outside scope.

## Before/after pin closure and reproducibility

All requested entries matched their manifests before source/probe work and again after it; no reviewed bytes changed. The first manifest invocation used the repository cwd for relative entries and failed to locate files; it was immediately rerun in each manifest's directory, where every entry matched. This was a path-resolution error, not a pin mismatch. Independent in-memory generator replay against parent `6e47bc19e6871d9d35e0a66f95344e15` reproduced both candidate files byte-for-byte (`probe.jsonl:44-46`); no generator output was written to the repo.

| Artifact | Verified MD5 before and after |
|---|---|
| cand_stack10rnx3w.py | `d9f6ed5e3b1bc4e093e32eff4a319453` |
| cand_stack10rnx3.py (diagnostic only) | `e4a5e63147b2b72db74016f9ed676997` |
| make_stack10r3.py | `41dbdc89b3dd49cbc9a23df3c5ccde3a` |
| test_stack10r3_cpu.py | `f22844c4f2c264dc4a4785f77aa612cb` |
| MD5SUMS_stack10r3 (4 members) | `4f9b20c25324c55cd307cb700691afd7` |
| j1b_v2/MD5SUMS (5 members) | `6333f3522b41f030e1e3fd3613fc1d6e` |
| j3_cold_v2/MD5SUMS (4 members) | `961914efdf36cbea66f81d0d68928010` |

Full per-member after evidence: `/tmp/stack10rnx3_sol_Owd8S3/closure_after.json`. The hard-pinned local checker/reference/checks/nvfp4 dependencies also match the job's expected md5s. The manifest closure currently excludes the effective SGLang loader noted in R3.

CPU evidence commands, all with `CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1` and scratch TMPDIR:

```text
.venv/bin/python -B problems/decode_layer/stack/stack10r/test_stack10r3_cpu.py
  author_regression.log: RESULT PASS: 85/85 as expected
.venv/bin/python -B /tmp/stack10rnx3_sol_Owd8S3/probe.py
  probe.jsonl: actual prepare/consumer/packer probes and real parser mutations
.venv/bin/python -B /tmp/stack10rnx3_sol_Owd8S3/probe_more.py
  more.jsonl: explicit cleanup paths, Lt identity, BF16 inverse, real shell tail and warm-main proofs
```

The regression was rerun successfully, but its fake boundaries do not establish real preparation time, SGLang compatibility, GPU correctness or readiness. The additional failures above are why that green result is insufficient. This report is sealed by hashing the completed file externally; the hash is returned to root without embedding a self-referential digest here.
