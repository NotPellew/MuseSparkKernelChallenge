# R-S / Sol — M0b round-2 delta review

Review written **2026-11-03 03:10:43 UTC**, after running `date -u`. Paths below are relative to `serving/m0_20261103/` unless prefixed otherwise. Reviewer worked independently; no child agents.

| Scope | Verdict |
|---|---|
| **M0b candidate**, module `7af36a5da90cd6a4e7c3a1116cf182cd`, patch `6688354c97e3bca2e1c7dcb0437f6799` | **CLEAN-WITH-RISKS — source admission only. Round-1 B1 is closed.** |
| **Single-H200 box batch**, `box/run_m0_qual.sh` `5bb837afddb1cf3f5d5db109e418404e`, driver `606af3ab972a568e7b73aec612566c42` | **BLOCKED — B-R2-1 through B-R2-4 below.** |

No new candidate source blocker was established. This does **not** qualify native WGS execution, numerical agreement with Marlin, race safety, performance, full-model agreement, or an official serving check. M0 remains a control, not an endorsed serving candidate.

**Evidence:** MEASURED(source/CPU) means independently inspected or executed here; MEASURED(retained) means a builder receipt read and authenticated here, not rerun; CLAIMED means a proposed measurement, calculation or unproved runtime behavior. Numeric limits described as configured are MEASURED(source), not measured runtime outcomes. Only this report was written in the repository. All reviewer fixtures and extracted trees are under `/tmp/rs_m0_r2_jwp74jlu/`. No git, okc, Docker, compiler, GPU, box/VM, install, or network operation was run. CPU tensor fixtures used the existing `.venv/bin/python -I` with CUDA devices hidden, and inert replacements for all CUDA dependencies.

## Box blockers

### B-R2-1 — failed stages return success; correctness failure does not stop timing

**MEASURED(source/CPU):** `box/m0_box.py:1376` explicitly maps `FAIL` to exit status zero. The actual `main()` AST, executed with an inert build stage returning `FAIL`, wrote its failing JSON and returned **MEASURED(CPU) rc=0** (`cpu_checks_r2.log`). Consequently `box/run_m0_qual.sh:187` does not stop after a failed build gate, and `:189-193` proceeds through later stages. Even changing FAIL's exit code alone would leave the latter block running timing after a numerics/soak failure: its outer `STATUS == 0` is evaluated only once.

`box/m0_box.py:1302-1328,1361-1363` also makes summary success independent of failed/missing stage verdicts and ignores P4 subprocess exit statuses. Thus the launcher can end with `status=0` despite a FAIL, or publish timing as REPORT alongside invalid clocks without invalidating that timing record.

**Concrete fix:** return nonzero for FAIL; stop dependent GPU stages after build/numerics/soak failure while still writing a CPU summary. Make the summary authenticate the requested-stage inventory, stage exit codes and verdicts, mandatory soak completion, and timing P4 validity. Propagate a failing overall status; label invalid-clock timing INVALID. Preserve the original failing receipts. Continuing independent diagnostic controls is fine if clearly separated from qualification.

### B-R2-2 — nsys graphs lose routing-input ownership before replay

**MEASURED(source/CPU):** `box/m0_box.py:1034-1037` retains `(graph, sx)` for every arm/size, but drops `sids` and `stw` when advancing to the next size. The replay occurs later at `:1045`. The candidate's `_run` receives contiguous int32 IDs and FP32 routing weights, so its conversions can return those same input tensors; capture does not make their ordinary pre-capture allocations graph-owned. Native graph nodes retain device addresses, not Python ownership of arbitrary inputs. Freed routing storage can be reused while earlier graphs still reference it.

An inert weak-reference capture fixture executing the actual `stage_nsys()` AST confirms that the earlier size's input objects **MEASURED(CPU) indices 1 and 2** have been released before replay (`cpu_checks_r2.log`). This proves the ownership defect, not an observed H200 illegal access.

**Concrete fix:** retain every graph's complete static input tuple `(sx, sids, stw)` and output until its final replay, plus the existing arm state. Gate its captured output before profiling. Add a CPU lifetime fixture and recheck the exact updated batch pins. Do not use the present nsys pass as a workload-faithful trace.

### B-R2-3 — the soak can PASS with a non-finite synchronized control

**MEASURED(source/CPU):** `box/m0_box.py:767-770` compares only `synced[j][0]` with the oracle for nonempty inputs. The non-finite counter at `:785-792` covers queued outputs only. The synchronized spread is merely reported and is absent from the PASS condition at `:800`. Python `max()` can discard a later NaN comparison, so even the printed spread need not expose the fault.

`soak_negative.py` executes the actual `soak_one()` AST with CPU tensors, inert streams and a graph that inserts a NaN into a later synchronized control, then produces good queued outputs. Result: **MEASURED(CPU) `pass=True`, `nonfinite=0`, `synced_spread_max=0.0`** despite that NaN (`soak_negative.log`). This violates `box/README.md:124-126`'s all-controls-finite rule.

There is also no explicit happens-before edge between `out.clone()` on the default stream at `:760` and the next overwrite on the replay stream. The large intervening flush may mask this in practice; it is not ownership/synchronization proof.

**Concrete fix:** clone synchronized observations on the replay stream before synchronizing; validate finiteness and oracle error for **every** synchronized repetition and every queued output. Check that reference tensors and all derived metrics are finite, and use fail-closed comparisons. In particular, `numerics_verdict()` at `:709-724` currently also permits NaN error metrics because `NaN > limit` is false; an inert CPU verdict fixture returned PASS for those metrics. Gate the registered A/A/spread policy rather than only printing spread, and retain failure witnesses. Include this NaN fixture as a negative control.

### B-R2-4 — the accepted per-case stock bound has an exemption

**MEASURED(source/CPU):** the constants at `box/m0_box.py:56-58` match T3's accepted stock comparison bounds. However, `:606` labels the tiny-activation case `x2^-20_T32` as `report`, and `:707-708` skips its stock error gate entirely. `:716-717` excludes it from the medians too. `box/README.md:111` documents this exemption, but the review brief's accepted decision says **per case**, without that exemption.

Executing the actual `numerics_verdict()` with a good normal case and a report-class M0b case whose stock relative error is **MEASURED(CPU fixture) 1.0** returns `('PASS', [])`. This is a policy-implementation discrepancy, not a request to change the accepted numerical constants or a measured WGS error.

**Concrete fix:** enforce the accepted per-case stock bound on every M0b case compared with stock, including the tiny-activation case. If that boundary case fails, preserve and report the failure; it must not contribute to an unconditional qualification PASS. Any narrower qualification scope needs an explicit recorded T3 decision before the run. Plain/LUT cases without a stock comparator must likewise be labeled oracle-only, not stock-qualified.

## Candidate delta checks

### Round-1 B1 is closed

**MEASURED(source):** `port_tail_m0.py:126-150` performs the JIT only in the bounded child and reports its imported module name/path. `:153-164` checks the source-hash/variant prefix and basename, requires `ExtensionFileLoader`, imports by path and initializes PDL. `:175-182` inserts that handle into `_EXTS` under the DQ7-normalized key. `FastMoe` retains the handles; forward calls them directly. There is no parent `load_inline`, ninja or build-lock traversal on this admitted path. The unchanged helper `_ext` still contains JIT code, but preparation/forward do not miss into it.

The name check is a source/variant consistency check, **not** a cryptographic hash of the shared-library bytes or a separate validation of every define. Under the actual trusted child flow, `_ext(defines)` constructs the define-qualified name and path consistently; no wrong-build path was found. MEASURED(CPU): normalized-key registration/reuse and no-JIT forward controls passed.

**MEASURED(source/retained):** `tests/b1_import_check.py` really obtains an exclusive `fcntl.flock` on the returned library's build-directory `lock` before the parent's import, checks a second file descriptor cannot take it, poisons parent `load_inline`, and runs a separate `_ext` control on the same cache. This is an actual held-lock fixture, not a mock lock. The retained M0/M0b JSONs report the parent import succeeded, the old-path control remained blocked, DQ7/PDL initialization passed and the timed-out child's group had no live members. I did not rerun this compiler/GPU fixture. Its CUDA source is a stub, so these receipts do not establish native sm_90a loading or execution.

### Deadline and watchdog

**MEASURED(source/CPU):** the configured layer deadline is **1,500 s**, shared by both builds, repack and self-test (`port_tail_m0.py:27-33,178,351-354,425-426,515-516,574-585`). The child gets at most the remaining budget and is process-group killed on timeout. A completed `_StartupDeadline` latches later layers to stock; the CPU injection confirmed no later build attempt. Numerical failures remain per-layer refusals, as intended.

This is a **cooperative** deadline around in-process calls, with a Python-thread watchdog configured to exit at deadline plus **300 s**. It is not an external hard wall-clock interruption. A slow, finite startup call can fire it: my accelerated CPU fixture made the real watchdog exit **MEASURED(CPU) code 70** while an inert finite call was merely sleeping. It detects duration, not proof of a device hang. The final synchronization/logging after the self-test's last time check can also overrun the logical deadline before returning; add a final `_check_time` before commitment for literal coverage.

I found no prohibition in `serving/RULES.md` against failing startup this way. A server that exits cannot satisfy the serving check; exit 70 is a failed startup, never a correctness fallback or accepted result. This is acceptable fail-fast behavior for a genuinely wedged initialization. Whether a healthy cold multi-rank start stays below the bound remains **UNKNOWN**; do not claim the watchdog cannot fire during a healthy but slow start. Logging/GIL availability also limits this in-process watchdog's guarantees.

### Gates, Arm A and the hot path

**MEASURED(source/CPU):** the accepted self-test bounds are implemented at `port_tail_m0.py:22-24,468-485`. They require finite outputs, batch and every-row relative error below their limits, and an additional isolated-expert block limit. A zero-reference row cannot hide a nonzero output. Both isolation batches route each row to exactly one local expert, with distinct nonlocal remaining slots; every expert has its own equal-sized block (`:444-452`). CPU checks covered every EP8 offset. A bad expert with **MEASURED(CPU fixture) 4e-3** error passed the batch/row bounds but was rejected by the expert gate; a **6e-3** bad row hidden by the aggregate was rejected by the row gate. This closes the aggregation hole on the tested inputs; finite probes cannot prove arbitrary expert correctness on all activations.

Both Arm A states are exercised by isolation sizes in the small/main chunk ranges. Defaults are main ON / small OFF; dispatch uses each chunk's actual length, inclusive **4..32**, and both handles receive the same weight-bank list (`:75-98,230-247`). CPU boundary/chunk-tail controls passed. No b4 kernel/layout was introduced.

The overlap/config guard is load-only (`:101-114,524`): two-batch overlap, single-batch overlap and PD multiplexing refuse, as does unreadable config. CPU controls passed. The pinned runtime config exposes the fields used. Forward has metadata checks, tensor conversions/allocation and fixed chunk iteration; it adds no `.item()`, synchronization, environment read, config read or input-value host branch. Shared scratch remains valid only under the admitted serialized-forward configuration.

### Every artifact delta and pinned-base application

**MEASURED(CPU):** `diff -r` was saved as `r1_r2.diff`. All **92** `MD5SUMS_ALL` entries, all **23** frozen `MD5SUMS_R1` entries, and all **15** box pins matched. Current/frozen manifests were rechecked at the end and still matched.

For **both** variants, CUDA_SRC and CPP_SRC are byte-identical to round 1; all pre-tail constants and copied helper definitions are unchanged. The generated module differences are the import list and reviewed tail. The two integration hook files are unchanged; environ changes only comments and the small-T Arm A switch. Generator changes match those additions. Both modules regenerate exactly in memory with a read-only authenticated base reader.

I authenticated the pinned commit `a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f` and tree `3707be17130277401c015a167b37829160a98bd1` directly from object bytes without git. Both patches applied in separate `/tmp` trees with `patch --batch --fuzz=0 -p1`, with no offsets/fuzz, and reproduced every overlay byte. `serving/tools/check_patch.py --json` returned CLEAN for both: **MEASURED(CPU) M0b 219,629 bytes; M0 218,605 bytes; four allowed Python files; longest added line 367 characters**. Syntax checks passed. No new model-loader, router, attention, drafter, collective or precision-boundary edit appeared.

The test deltas add real contract/negative fixtures, and retained compiler receipts cover both Arm A states in SC6, plain and LUT paths. In LUT reports the `moe_main_wgs` entry is PRMT, but the additional `moe_main_fallback` entry actually omits PRMT; do not infer missing LUT coverage from the first row alone. These are retained compile-only receipts, not native completion. Local preflight logs use a stub and relaxed bounds; they establish plumbing only. Its shell script executes GPU stubs and is not itself a compile-only check, so I did not run it.

## Box coverage and residual risks (seven)

1. **Native qualification remains open.** No H200 run was performed here. Compile/stub/CPU results do not establish cooperative residency, native module ABI, graph execution, queued lifetime, actual Marlin agreement, or serving acceptance. Both Arm A states and selected scale layouts still need those observations after the box blockers are fixed.
2. **Kimi item 1 is only partially covered.** Stage build measures cold cache contention through concurrent clients, extra builds, imports and stock first calls; stage controls covers the hook/off/refusal/build-failure paths. It is a single-device contention model, not actual eight-rank loading. The single-GPU launcher has writable-host/container probes, atomic fresh results/cache/tree directories, inner container time caps and cleanup, `--pull=never`, no VM actions and no explicit installs/network fetches/secrets. Its whole copied SGLang tree is not independently base-authenticated by the launcher; pins protect the overlays/dependencies listed, not every copied file. It relies on the operator supplying the pinned tree and exclusive authorized host.
3. **Kimi item 2 remains synthetic and lacks intermediates.** Numerics spans EP offsets, sizes, route patterns, scale regimes and activation ranges, with the accepted constants for gated cases. There is no retained real-weight shard on this box, no intermediate gate/up/SiLU/down observation, and no maximum elementwise error measurement. These omissions are acknowledged in the README and must remain UNKNOWN; scale-range scans do not replace numerical tests on actual layer weights.
4. **Kimi item 3 has limited witnesses beyond B-R2-3.** The main shape/config runs request the required queued count and changing inputs; the mixed run exercises graph/eager and bucket transitions plus independent copy-stream traffic. But its two layers are clones of the same `w` at different offsets (`box/m0_box.py:899-928`), so stale cross-layer weight selection can be invisible. Use genuinely different layer contents. Raw queued/synced tensors are not persisted; only summary errors/examples survive. The mixed test also omits a small-range chunk tail such as the self-test's T=400. Side-stream copies do not qualify real NCCL progress.
5. **Kimi item 4 is a bank/startup proxy.** Startup prepares the configured synthetic layer count and records aggregate allocated/reserved peaks plus post-graph memory. It does not build the actual model with BF16 endpoint layers, KV allocation, full attention/communication, or a stock memory/startup baseline. First/subsequent preparation times are available; separate full-model cold-to-healthy time and KV capacity are not. The internal watchdog's healthy-start risk remains as described above.
6. **Kimi item 6 supplies partial performance evidence only.** Timing uses graph replays, reversal of arm order, independently prepared M0b A/A, and a separate per-kernel nsys pass on all arms. It uses cold-cache timing only; records replay overhead without applying it to reported ratios; supplies descriptive per-round quantiles rather than independent-block confidence intervals. The scripts do not extract the required per-operation waits/reasons, memory/compute floors or lane diagrams, and do not measure serving-chain TTFT/throughput or real communication critical paths. These omissions cannot be described as completion of item 6. Repair B-R2-2 before collecting its traces.
7. **The new optional eight-GPU helper is outside this batch verdict.** `full_depth_8gpu.sh` is not invoked by the single-GPU launcher. I do not endorse it as an output-agreement gate: `full_depth_client.py:71-84` does not propagate worker-thread exceptions or enforce the expected request inventory, and `:115-120` compares only intersecting keys, omitting missing requests. Its comparison can therefore overstate agreement. Add complete key/count enforcement and fail on worker errors before future use. No eight-GPU action is authorized by this review.

The box batch is blocked on its harness/gate defects; they are separate from the candidate source verdict. Keep all original hashes/receipts and regenerate new pins after fixes. Reviewer fixtures: `cpu_checks_r2.py/.log`, `startup_cpu.py/.log`, `soak_negative.py/.log`, `r1_r2.diff`, manifest snapshots and authenticated scratch trees under `/tmp/rs_m0_r2_jwp74jlu/`.
