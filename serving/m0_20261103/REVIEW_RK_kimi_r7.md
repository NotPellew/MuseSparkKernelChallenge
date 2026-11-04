# Independent delta review R-K (Kimi), round 7: M0c and the single-H200 qualification batch

Review time: **2026-11-03T09:58:43Z**, after `date -u`. Paths are relative to `serving/m0_20261103/` unless stated otherwise. I did not read the parallel Sol review.

Evidence labels: **MEASURED(source/CPU)** means independently inspected source or an independently executed CPU-only check by this reviewer. **MEASURED(retained)** means a supplied sm_120/H200 receipt or prior real-weight scan, not a GPU execution by this reviewer. Native M0c behavior and builder performance predictions remain **UNKNOWN** or **CLAIMED** as marked.

No OKC, Git command, box/VM action, install, network request, child agent, GPU execution, CUDA compilation, or repository write other than this report was used. Checks used Python `-I -B` with CUDA hidden, JSON/MD5 inspection, and the shipped inert fixtures.

## Verdicts — blockers first

| Item | Verdict | Basis |
|---|---|---|
| **M0c** | **CLEAN-WITH-RISKS** | The R7 delta reproduces stock's own first BF16 rounding in the serving checkpoint domain; it is not a new lower-precision boundary. Native H200 output, soak and speed remain unmeasured. |
| **Single-H200 qualification batch** | **OK TO RUN** | All three R6 blockers are closed. The evidence is adequate to justify this qualification run, and the run is still needed to test the actual M0c kernel. |
| **Blockers** | **NONE** | The remaining findings below are fail-closed behavior, bounded-evidence limitations, documentation drift, or out-of-target-model hardening. |

A single-GPU PASS would be synthetic qualification only. It would not establish real-weight/full-depth stock output match, TP8/EP8 behavior, TTFT <= 2x stock, or serving admission.

## Independent checks and artifact identity

- **MEASURED(CPU):** `tests/m0c_token_proof.py` passed: M0c minus the helper, two epilogue branches and seven listed Python edits is byte-identical to M0b; the MRND=1 device-code identity receipt is at `preflight/compile_m0c_mrnd1_sc6.vs.compile_m0b_sc6.r7.preflight.log:18`.
- **MEASURED(CPU):** the current box fixtures passed **118/118** and the numerics-capture fixtures passed **27/27**.
- **MEASURED(CPU):** the local-evidence JSON is internally consistent: real-stock crafted equality **65,536/65,536**, helper/reference equality **4,194,313/4,194,313**, unchanged-R5 oracle gates **116/116**, independent-reference identity **120/120** against each module oracle, and no M0c/M0b difference on a case with zero below-2^-7 GEMM outputs.
- **MEASURED(CPU):** current `MD5SUMS_ALL` is `101f50094a89de16087e3444f9ab7020`; frozen `reviewed_r6/MD5SUMS_R6` is `c591709ea329db93d2bb08ab0f85c564`. Both manifests and all 17 `box/PINS.md5` entries authenticate. The requested identities match: M0c module `cf8bebca0f0ba05462bff52e7be01e15`, patch `085e63c607f817b5d412fbd3e7787a0f`, box driver `845adf089e3d21585638abc94495a71c`, PINS `da23ae0830af62cc403e8d931701ccf8`, box fixtures `c2093e9af04ad8861da1d036e2805c32`.

## 1. R6 blockers are closed

### B-R6-1 — the unscoped bit-floor relaxation is gone

**MEASURED(source):** `stock_bounds()` again returns exactly `stock_A/A_bit - BIT_MARGIN` (`box/m0_box.py:974-978`), and the candidate verdict applies that floor directly at `box/m0_box.py:1235-1236`. This is the same predicate as frozen R5 (`reviewed_r5/box/m0_box.py:776-780,983-984`), with the stricter `share_ok()` range check added. R6's `stock_bit_floor` is absent. Exact/stock-scale model comparisons are explicitly report-only at `box/m0_box.py:1040-1042` and feed no verdict.

The independent-reference identity is mandatory for every candidate case (`box/m0_box.py:1186-1187,1212-1214`). The permanent fixtures exercise the shared-decoder mutation, the no-subnormal 0.89 case, the old H200 0.8846 case, missing/NaN identity, and the report-only status of M0b (`tests/out/box_fixtures_cpu_r7.log:82-100`). I reproduced all of them.

### B-R6-2 — a persistent off-mode clock can no longer be VALID

**MEASURED(source/CPU):** the anchor is independently read from the NVML applications clock, with the NVML maximum as fallback (`box/m0_box.py:1572-1574,1591-1603`). Every differing read is dirty (`:1631`); the observed mode is only reported. All four serving buckets must occur exactly once (`:1623-1626`), and the summary independently rechecks bucket count, VALID state and clean-round counts (`:1661-1676`). Persistent-1965, majority-low, missing and duplicate-bucket fixtures are INVALID, as are missing expected-clock metadata and missing reads (`tests/out/box_fixtures_cpu_r7.log:101-113`).

### B-R6-3 — NVML failures now produce INVALID, not CRASH

**MEASURED(source/CPU):** initialization failure returns INVALID before timing (`box/m0_box.py:1704-1713`); per-round read exceptions are caught and recorded (`:1650-1658`), then force INVALID (`:1755-1759,1790-1792`). The real stage fixtures produced exit 3 for both init and mid-run failures, retained partial rounds, and did not produce CRASH (`tests/out/box_fixtures_cpu_r7.log:114-118`). I reproduced those results.

## 2. M0c implements stock's rounding, not a coarser-than-stock serving boundary

Stock casts the BF16 global scale by `2^119` (`serving/sglang/python/sglang/srt/layers/quantization/marlin_utils_fp4.py:47-59`). Its `write()` first converts the FP32 accumulator to BF16 and then applies that prepared scale with `__hmul2` (`serving/sglang/python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1533-1550`). M0c's helper at `out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:1953-1961` implements the corresponding operation at its `d4 = acc * 2^-62` scale:

- `|d4| = 2^-69` is exactly `|acc| = 2^-7`, the BF16 normal/subnormal boundary at stock's scale.
- Below it, `rint(d4 * 2^76) * 2^-76` is round-half-even on the true-unit `2^-14` grid. Above and at it, the ordinary BF16 conversion commutes with the exact power-of-two scaling.
- The two epilogues then apply the BF16 global scale and round to BF16 (`...muse_spark_fast_moe.py:2214-2216,2243-2245`). No other CUDA computation changes, as the token proof establishes.

**MEASURED(CPU, this review):** I compared the complete conversion chain, including BF16 rounding of the original global scale and of Marlin's prepared `gs * 2^119`, on **1,000,822 finite values per scale** spanning `2^-140..2^120`, both sides of the `2^-69` edge, subnormal-grid ties, zeros and overflow cases. Across seven scales (`1`, `0.75`, `1.5`, `2^-7`, `1e-5`, `1.3e-4`, `448`), there were **0 mismatches in 7,005,754 finite comparisons**. Signed `+0/-0`, exact boundary values and the tested NaN/Inf patterns also matched in this CPU model. This complements, rather than replaces, the real-Marlin sm_120 receipt.

**MEASURED(retained sm_120):** real stock Marlin equals M0c's epilogue on **65,536/65,536** crafted outputs (`tests/out/m0c_local_evidence.json:6-85`). The M0c oracle passes the unchanged R5 rule on **116/116** stock-gated cases, minimum bit margin **+0.0663696**; at the prior H200 failing case its stock bit share is **0.9931793213**, versus M0b's **0.8735046387** (`tests/out/m0c_local_evidence.log:127-130`).

### Domain limits, explicitly

- I found **no serving-checkpoint-domain accumulator range** with a different rounding rule: the boundary, nearby ties, signed zero and tested overflow behavior agree. NaN payload equivalence on every CUDA input is not claimed; non-finite candidate/oracle output fails the box, and non-finite stock A/A fails the stock comparison.
- Extremely small `d4` can itself be FP32-subnormal, despite the helper comment's broad “no subnormal operand” wording. That is below half of stock's `2^-14` output quantum in the regime where both final results are zero, so it does not create an output mismatch.
- The retained real-weight scan reports global scales **8.856e-6..1.301e-4** (`serving/REAL_WEIGHTS_2026-10-27.md:204-213`). Marlin's prepared scales are normal BF16 throughout that range, so there is no additional prepared-scale subnormal rounding to reproduce.
- Artificially huge positive global scales can overflow Marlin's prepared BF16 scale while M0c's `gs * 2^62` remains finite. **MEASURED(CPU):** at `gs=512`, the prepared scale is Inf; sample M0c outputs were finite/zero while stock outputs were Inf/NaN. This is outside the Muse Spark checkpoint and is not lower precision in M0c, but it is an output mismatch. For a generic fast path, add a prepare-time guard at `...muse_spark_fast_moe.py:3745-3747` requiring the prepared scale to remain finite and otherwise fall back to stock. It is not a blocker for this fixed-model candidate.

Thus M0c moves the affected outputs **toward stock**. Its remaining accumulation-order differences are inherited from M0b, not a newly permitted precision reduction.

## 3. Evidence is adequate for the single-GPU run, but not for serving admission

The strongest evidence is the combination of real-Marlin crafted equality, the epilogue-only token proof, the R5-gated oracle case set, the independent reference, the full build matrix and the R6 regression fixes. It justifies spending the single-H200 qualification run.

It does not prove the native M0c kernel passes: the sm_120 case set measures oracles against stock, while M0c itself is sm_90a-only. In particular, oracle margin does not bound M0c's H200 accumulation-order noise. Stage 2 must still measure the real kernel, and stages 3/4 must exercise the new epilogue under queued graphs and timing.

**CLAIMED speed:** <= about 1% at serving T is not yet measured. **MEASURED(retained preflight):** serving SC6 static SASS rises **25,391 -> 27,191 (+7.08%)**, with 96 registers and zero spills (`preflight/compile_m0c_sc6.vs.compile_m0b_sc6.r7.preflight.log:19-25`). Static instruction count is not a runtime prediction; use the M0c/M0b box pair.

The LUT spill WARN is acceptable for this run: default LUT fallback spills rise **4/24 -> 8/28**, while WGS remains at 96 registers with no spills (`preflight/compile_m0c_lut.vs.compile_m0b_lut.r7.preflight.log:22-34`). The affected non-PRMT layout is oracle-only here and not selected by the measured real-weight format. This does not weaken the real-weight WGS result.

## 4. Clock trade-off: keep fail-closed for this qualification

**Recommendation: retain the current fail-closed rule.** It is safe and is not a blocker. A persistent uniform 1830 MHz cap would not inherently invalidate interleaved paired ratios, but this host's actual clock disagreed with both NVML application/max metadata (`dev/kb/infra.md:402-405`). Treating that anomaly as an ordinary VALID timing host would weaken the independent-anchor fix and make absolute microseconds non-comparable.

If preserving such a run is later desired, add a separately pre-registered **REPORT-CAPPED / VALID-CAPPED diagnostic**, never a qualification PASS: require a uniform observed cap, no slowdown bits, all four buckets, adequate clean rounds and paired A/A noise analysis; report only paired ratios and suppress absolute-time claims. Controls/startup could then run for diagnostic value without relabelling the timing host VALID. That is an optional future mode, not a required R7 change.

## 5. Stage-1 controls and capture plan

### Stage-1 candidate gating is safe; one report-only scope nit remains

The three M0c prepares gate and all eight extra builds are required (`box/m0_box.py:896-902`). However, `all(f["finite"] for f in res["forwards"])` at `:900` also gates M0/M0b forwards, despite the text saying controls are reported. A control non-finite output can therefore stop the batch. This is fail-closed, not a false PASS. Non-blocking fix: use `cand_fwd` in that final predicate. The analogous report-only scope issue exists for control non-finite outputs at `:1208-1210`; move the variant check before that gate if controls are intended to be purely diagnostic.

### The 8-GPU capture is sound for sampled real-regime measurement

The hook applies pre-norm once, captures the actual post-norm `x`, route ids/weights and local output (`box/numerics_capture/capture_hook.py:194-219,248-256`), and records raw checkpoint-tensor checksums before repack/free (`:149-173`). Offline analysis verifies those weights and independently computes both GEMM accumulator distributions and O/Os (`box/numerics_capture/analyze.py:161-179,227-273`). Thus it measures the right down-GEMM quantity, not merely a gate/up proxy. Replay rebuilds stock and M0c on the captured values (`box/numerics_capture/replay.py:55-87`). The 27 CPU fixtures cover the arithmetic, checksum refusal, hook output identity, byte bound and launcher plumbing.

It remains **bounded, report-only evidence**, with three non-blocking limitations:

1. Defaults are four sampled calls and 64 rows per layer, plus 2,000 RMS-summary calls (`capture_hook.py:39-44,194-219`). A zero observed below-2^-7 share must not be presented as proof that real serving never enters the regime. Report the sampled-row counts prominently and expand calls/layers if the first capture is sparse.
2. Byte-limit skips increment an in-memory counter (`capture_hook.py:113-124`) but that counter is not persisted in `meta.json` or the analysis. Missing samples are visible, but silent truncation is not explicitly quantified. Persist skipped-write/error totals at shutdown and include them in coverage problems.
3. Replay concatenates sampled calls into one batch (`analyze.py:275-277`; `replay.py:80-84`). This preserves input values but changes original call boundaries and can change batch-dependent accumulation order, so `*_replay_vs_captured` is not a strict same-call replay. Keep the sample list and replay each original call separately. The default replay covers layers 2/31/59 only (`analyze.py:295`); record that coverage in the conclusion.

These limitations do not block the single-H200 batch, which does not execute the 8-GPU capture.

## Residual risks and documentation cleanup

- Native M0c numerics, async/mixed-soak behavior, startup and timing are **UNKNOWN** until this run. The new helper is ordinary epilogue ALU work, but the pre-registered soak remains necessary.
- Synthetic single-GPU evidence does not cover real activations, real-weight full-depth behavior, TP8/EP8 collectives, exact served text or TTFT. The 8-GPU agreement run remains the admission evidence; its server/replay capture path has never executed.
- Several older sections still say M0b where code now selects M0c, notably `box/README.md:460,485,498-505,524,543-549,564-588`; timing's A/A pair is `m0c_aa/m0c` in code (`box/m0_box.py:1512-1517`). This is documentation drift, not a functional blocker.
- `run_m0_qual.sh` comments still say “round 6” at `:11-14,187,194`, although the implemented per-round rule is R7. No behavior depends on those comments.

**Bottom line:** M0c is **CLEAN-WITH-RISKS**; the single-H200 batch is **OK TO RUN**. There are **no R7 blockers**. Keep timing fail-closed on an off-mode host, and do not interpret either a synthetic PASS or a zero sampled capture share as serving admission.
