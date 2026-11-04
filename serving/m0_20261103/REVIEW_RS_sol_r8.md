# R-S (Sol), Round 8 delta review

Written after `date -u`: 2026-11-03 11:17 UTC.

**M0c: CLEAN-WITH-RISKS. Single-H200 qualification batch: BLOCKED.**

One box blocker, B-R8-1: the captured stock output is never validated. A failed stock capture can therefore produce REPORT, timing ratios and even QUALIFICATION PASS. The candidate's small-T implementation and the requested launcher-chain change pass the source/CPU review.

Scope: current release against frozen `reviewed_r7/`; the supplied Round-8 documentation, analysis and receipts; the prior operator report. Read-only on the repo except this report, scratch in `/tmp`. No Git commands, OKC, box/VM actions, installs, GPU execution, compiler launches or child agents. No parallel reviewer output was read. All fresh executable tests below were CPU-only with CUDA hidden, isolated Python and bytecode writes disabled. These verdicts do not authorize a VM start or establish serving acceptance.

## Blocker

### B-R8-1 — P1: failed stock capture is accepted as a valid timing/profile arm

**Locations:** `box/m0_box.py:1557-1558`, `:1560-1575`; consumers `:1755`, `:1778-1802`, `:1842`, `:1856`; summary `:2196-2214`. Paths in this report are relative to `serving/m0_20261103/` unless explicitly qualified.

`gate_captured` computes candidate/control distances from `outs["stock"]`, but those fields are report-only. It iterates only `names[1:]`, and its admission decisions use each fast arm's own oracle. Stock has no finite, shape/nonempty or correctness gate. The UNAVAILABLE branch correctly distinguishes M0/M0b from M0c, but it does not establish the requested invariant that a stock failure invalidates timing.

**Trigger:** numerics and soak have passed in their earlier processes; a later stock graph capture returns a nonfinite or broken output on the timing/profile input, while the candidate agrees with its oracle. The stage still times/profiles stock. A numerical pass in a previous process is not validation of this captured output.

**MEASURED fresh CPU proof:** `/tmp/rs_r8_stock_probe.py`, receipt `/tmp/rs_r8_stock_probe.log`. This executes the real `stage_timing`, `stage_nsys` and `main`, replacing CUDA graphs, clocks and timers with inert stand-ins. Captured outputs have the requested `[T, 4096]` shape and BF16 dtype; all required serving buckets are present. The clean candidate and its oracle return ones.

- Correct stock: REPORT, exit 0, as the positive control.
- Stock with one NaN: timing **REPORT, exit 0**, with an `m0c/stock` paired ratio for every required serving bucket; the recorded candidate/stock distance is NaN. Nsys also **REPORT, exit 0**.
- Stock entirely zero: the same REPORT/exit-0 outcome despite a gross disagreement with the correct candidate/oracle.
- Replacing timing/nsys records in an otherwise clean synthetic complete qualification inventory with the NaN-stock records makes the real summary return **QUALIFICATION PASS, exit 0**. Receipt tree: `/tmp/m0fix_results_qgcjvw1a`.

The emitted unit ratios are **inert CPU fixture results, not performance measurements**. Timing evidence is `/tmp/rs_r8_stock_w1vpisob/run/stage_timing.json`; nsys evidence is `/tmp/rs_r8_stock_05lbu83m/run/stage_nsys.json`.

**Concrete fix:** validate the mandatory stock capture before timing/profiling: require the expected shape/dtype, nonempty finite output, and a pre-registered correctness comparison for this exact input against an independent reference or known-good expected result. Use the intended small-T policy without routing stock through the control-arm UNAVAILABLE branch. A failed mandatory arm must raise a `[path] gate` error and produce INVALID/exit 3, retaining the clock/preparation evidence and collecting no ratios for that input. Add real-stage must-FAIL fixtures for NaN stock and a gross finite stock error, plus the clean positive control. Make the summary reject invalid/missing mandatory-arm gate evidence rather than accepting a clock-valid record alone.

This is an **inherited gap in the function modified by Round 8**, not a regression caused by removing unavailable controls. It remains a blocker because item (c) explicitly requires stock failure to fail closed.

## Small-T rule: implementation and limits

**Source/CPU verdict: sound for the stated policy.** Module locations below refer to `out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`.

- `:3503` enumerates each T from 1 through 7 exactly once. `:3987-4004` accumulates only those batches. Fresh instrumentation on all three generated modules measured pool membership `[1, 2, 3, 4, 5, 6, 7]`, exactly **28 output rows and the matching 28 reference rows**.
- `:3972-3974` concatenates the actual outputs/references and computes `norm(out-ref)/norm(ref)`. This is the energy-weighted L2 of the complete pool, not the arithmetic mean of row errors or an average of batch ratios. `_run` allocates a distinct output per call; retained small-batch tensors do not alias its shared scratch.
- `_gate`, `_row_rel`, `_rel_l2`, `_ISOLATION_SIZES` and the original batch/row/expert bounds are unchanged. At T >= 8 the same `_gate` is called on the same inputs. Isolation batches still take the same per-expert gate (`:4005-4008`); later-layer tests still use T16/T128. No r7 rejection at T >= 8, or from a row/expert threshold, was weakened.
- New `_gate_rows` rejects nonfinite output and uses the unchanged worst-row bound. NaN/Inf references also fail through the row metric. Empty-row input and an empty pool raise; zero-reference rows accept exactly zero and reject nonzero output. The production fixed full-size inventory cannot silently omit the pool. The later-layer path intentionally has no small-T pool because it contains no small-T cases.
- The pre-timing/profile gate applies the documented **row-only check below 8**, and the unchanged batch check from 8 upward. It does **not** pool the captured timing inputs; the pooled 28-row requirement belongs to the full prepare self-test. Numerics-stage per-case gates are unchanged.

**MEASURED fresh CPU:** the builder's supplied must-FAIL cases and observed-T1 positive control pass the fixture assertions. Additional tests on **all three modules** reject NaN/Inf, a T256 row error of **6e-3** with aggregate only **3.71e-4**, and an isolated expert error of **3e-3** that stays below the batch/row gates. Thus row/expert preservation was tested independently of a batch failure. Additional receipt: `/tmp/rs_r8_extra_cpu.log`.

The policy is not a setwise strengthening of r7 at small T. **MEASURED CPU counterexample:** an injected error of **4e-3 only at T1**, with all other tested rows at **1e-4**, fails r7 but passes r8 with pooled error about **7.4e-4**. It violates neither the new row bound nor the new aggregate bound. This is the expressly chosen small-T trade-off, not an unintended implementation bypass. Documentation should not generalize the supplied must-FAIL fixtures into a claim that every genuinely wrong small-T kernel remains detectable.

## Delta completeness, patches and device identity

**MEASURED fresh source checks:** the three module diffs contain only the shared tail changes: the small-T constants/comment, expanded full-size tuple, two new gate helpers, and the corresponding `_self_test` edit. AST comparison finds `_self_test` as the only changed existing function/class in each module. All three `CUDA_SRC` and `CPP_SRC` strings are byte-identical to their frozen r7 versions. The generator and existing hook overlays are unchanged; no launch, packing, synchronization or kernel arithmetic change is hidden here. `tests/m0c_token_proof.py` passes on the current generated modules.

Other executable deltas are intended: box module pins; local-only tolerances/size adjustment; control-unavailability bookkeeping; per-size captured gate; partial-record preservation; report text; launcher's performance-stage exception to GATE; preflight run D; added CPU fixtures/analysis/compile adapters. The changed preflight JSON files are refreshed receipts, not source changes. Manifests and documentation account for the remaining changed files.

**MEASURED retained compiler receipts, independently compared:** each current SC6 preflight JSON records the same two kernel SASS hashes as its frozen r7 counterpart; each `*.vs.compile_r7_*.r8.preflight.log:17` reports device code IDENTICAL. The retained full-build matrix has **18 distinct successful builds**, covering the three variants, SC6/plain/LUT, and both Arm A states. No compilation was repeated for this review.

**MEASURED fresh generation/application:** regenerated all three artifacts in memory using reconstructed, authenticated retained base preimages instead of the generator's Git-backed reader. Every generated module, hook, patch and manifest equals the shipped file. The retained prior r7 applied tree first matched the sealed r7 overlay; reversing that patch with zero fuzz recovered preimages with Git blob IDs `e6cf0ddf8a36bcac3aa43041e76ea5b0bcf2b2a0`, `97b1474bc2aa7916e9a63cfa844495ce5f4f9ce5` and `f6d450acf758519d8361e3a96cf23b5537c53fb9`, the recorded a55ab7d preimages. Each current patch then applied with `patch --forward --fuzz=0` in a new `/tmp` directory, and all results matched its overlay byte-for-byte.

Patch-rule checks pass: each changes only the intended **four Python source files** under `python/sglang/`, outside model loading; no binary/rename/mode-change payload; longest added line **367 characters**. Patch sizes are **221,038 B (M0)**, **222,062 B (M0b)** and **224,265 B (M0c)**. Source inspection finds no new precision, activation-boundary, expert-count or serving-portability violation in this delta.

## Controls, partial evidence, chain and box safety

Apart from B-R8-1, control handling is correct. `box/m0_box.py:1537-1549` maps only the named M0/M0b arms to CONTROLS; every default/A-A/on/off/swapped M0c arm remains candidate-gated. Candidate prepare failure raises. Captured control failures remove only that control from the persistent active-name list; candidate failure raises instead. `timing_stats` builds pairs only when both operands exist in the measured arm dictionary. It neither synthesizes missing controls nor substitutes another candidate/control. Earlier valid per-size control measurements may remain; the failed and later sizes have no corresponding pair. Nsys likewise profiles only surviving names.

**MEASURED fresh fixtures:** failing M0b capture leaves candidate/stock timing available and emits no M0b/stock ratio; failing M0c capture returns INVALID/exit 3 with NVML expected-clock metadata retained. `_PARTIAL` plus the exception merge (`:2422-2426`) keeps accumulated result fields. Raw timing CSVs remain separate evidence. Completed timing blocks are only converted to JSON `shapes` after capture/timing finishes, so a later capture exception can still leave earlier rows only in the CSVs; do not interpret an empty partial JSON shape list as proof that no earlier timing occurred.

**Chain verified:** `box/run_m0_qual.sh:203-209` always latches STATUS on failure, but only correctness-stage failures set GATE; both stage entry points honor GATE (`:216`, `:232`). The stage order remains build -> numerics -> soak -> timing -> nsys -> controls -> startup. A build/numerics/soak failure cannot be followed by timing. Timing/nsys failure cannot erase the failed qualification and does not skip controls/startup. Nsys has its own captured-output gate before profiled replay; it does not consume a timing result.

**MEASURED fresh CPU shell test:** executed the exact launcher chain functions with inert external commands and fresh `/tmp` result directories. Clean plus injected failures at each stage produced the intended invocation sequence and STATUS in all **eight scenarios**. Build/numerics/soak failures skipped every later stage; timing/nsys failures ran the remaining controls/startup and left STATUS=1. Fixture log: `/tmp/rs_r8_extra_cpu.log`.

**MEASURED retained local receipt:** `box/local_preflight_r8.log:576-584` shows run D's injected timing FAIL, nsys REPORT, controls/startup PASS, qualification FAIL and nonzero exit. The same log contains a **No space left on device** message at `:541`; it is not a pristine log. The later verdict artifacts and fresh inert chain test support the chain claim, but this local plumbing receipt is not hardware correctness/performance qualification. Existing free-space admission remains unchanged.

**Box safety delta: unchanged.** Fresh result/cache/tree creation, nonrecursive permission repair, container/GPU locking, per-stage caps, no implicit image pull, process cleanup and no VM/price/release actions remain intact. `bash -n` passes both changed shell scripts. The shell diffs outside comments contain only the intended GATE policy and local preflight run D. Operational price, authorization, one-start limit, budget, HOLD_START and teardown still belong to the operator; this review took none of those actions.

## Analysis receipts and residual risks

**MEASURED CPU recomputation from retained H200 data:** the pooled analysis reproduces **0.000097** bootstrap exceedance of 1e-3 for 28 sampled rows. The clock script reproduces the stated **p10 simulated clean share 0.94-1.00** across the seven logs. Receipts: `/tmp/rs_r8_pooled.log`, `/tmp/rs_r8_clock.log`. These are resampling/simulation outputs, not observed prepare failure rates or new timing rounds. The clock rule itself is byte-for-byte unchanged in this delta.

Residual risks, beyond the blocker:

1. The pooled rule trades small-T batch sensitivity for row protection plus aggregate sensitivity. The targeted-T1 counterexample above is admitted by policy. Bootstrap probabilities assume resampled rows and approximately equal norms; they do not establish serving failure probabilities across real layers, routes and correlated rows.
2. Stock-grid emulation remains conditional on accumulator semantics. The r7 near-tie/earlier-FP32-rounding limitation remains; unchanged device code and an independent candidate oracle do not prove full-depth token agreement.
3. The prior H200 build/numerics/soak receipts remain synthetic single-GPU evidence. Real weights, TP8/EP8 collectives, full-depth agreement, serving timing and TTFT remain UNKNOWN. The earlier timing INVALID is not reclassified by this review.
4. No valid H200 timing rounds or speedup are established here. Simulated clock cleanliness cannot resolve the applications-clock anchor on a new run, unsampled dips or a persistently capped host; keep the reviewed expected-clock rule fail-closed.
5. Failure evidence is improved, but late timing exceptions can retain earlier measurements only in raw CSVs, as noted above. Preserve the entire result directory, not just the stage JSON.

## Verification and pinned identity

**MEASURED fresh:** **130/130 CPU fixture assertions passed**, excluding the four unchanged Docker-CLI no-pull assertions to keep this review CPU-only and free of container operations. The retained builder log reports **134/134**. Fresh log: `/tmp/rs_r8_fixtures.log`. Token proof, source/AST checks, scratch patch application, generation identity, additional all-variant checks, mandatory-stock counterexamples, chain tests and shell syntax checks completed as described above.

**MEASURED fresh manifest checks:**

```text
MD5SUMS_ALL             1c414191460d64a95b121a15c63d4581   275/275 match
reviewed_r7/MD5SUMS_R7   c1507a20c39a87595f47fd1e73ba1466   227/227 match
box/PINS.md5            c5d7c00816b724131110c5c6e0626cbe    17/17 match
M0c module              52478b9e2cb8161ff7a35a3ddf0698f2
M0c patch               e5e50ca09275fbea44f8acd5ab5e54a3
M0b module / patch      bd7e7e948ad5f02ce33ad3707b19d6b6 / 53163bcbef4da818cc0a957b7e1dffe4
M0 module / patch       76df71b3c0562e147f51eee0a17da80d / b433c2148718e565c8dba6953a7d44a4
port_tail_m0.py         28f4d634 (prefix)
box/m0_box.py           67963ca9372ca00d4ff549dedc572d48
box/run_m0_qual.sh      ebedb8d8f9cc485e7996d1d414291a82
box/local_preflight.sh  fb4373ee20435c0126e22b8c11a3d2e1
```

B-R8-1 must be fixed and the resulting release re-pinned/rechecked before the batch verdict can become OK TO RUN.
