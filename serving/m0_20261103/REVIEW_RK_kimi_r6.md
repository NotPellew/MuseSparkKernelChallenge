# Independent delta review R-K (Kimi), round 6: stock-subnormal numerics rule and clock rules

Review time: **2026-11-03T08:29:53Z**, after `date -u`. Scope: the R5-to-R6 delta, the failed H200 rerun's retained evidence, the stock-subnormal probe, the CPU fixtures, and the later full-depth evidence requirements. Paths are relative to `serving/m0_20261103/` unless stated otherwise. I did not read the parallel Sol review.

Evidence labels: **MEASURED(source/CPU)** means independently inspected source or an independently executed CPU-only check by this reviewer. **MEASURED(retained)** means a supplied H200 or sm_120 receipt, not a GPU execution by this reviewer. **UNKNOWN** means not established by the available evidence. Builder predictions and unexecuted native behavior are **CLAIMED** where mentioned.

No OKC, Git command, box/VM action, install, network request, child agent, GPU execution, CUDA compilation, or repository write other than this report was used. Checks were CPU-only Python `-I -B`, JSON/MD5 inspection, and the shipped inert fixture suite.

## Verdicts — blockers first

| Item | Verdict | Reason |
|---|---|---|
| **Rule A (`stock_bit_floor`)** | **UNSOUND as written** | The stock-rounding diagnosis is convincing, but B-R6-1: the relaxation also lowers the floor where the exact and stock-scale models are identical and no subnormal mechanism is implicated. |
| **Single-H200 qualification batch rerun** | **BLOCKED** | Fix B-R6-1 through B-R6-3 and add their negative regressions before spending another rerun. |
| **Round-6 clock rules** | **UNSOUND** | B-R6-2 is a demonstrated false-VALID timing path; B-R6-3 violates the required NVML-failure-to-INVALID contract. Not gating correctness verdicts on clocks is otherwise reasonable. |
| **R5 nits** | **N2 and N3 CLOSED; N1 unchanged** | The matrix receipts are retained and authenticated, and build failure logs now come from the original child without a rebuild. N1 remains the previously accepted non-blocking NW=8 source-order nit. |

A batch PASS would still be synthetic single-GPU qualification, not serving admission. The official stock-output-match question remains for real-weight, full-depth TP8/EP8 evidence.

## B-R6-1 — the new floor is not scoped to the diagnosed mechanism

**MEASURED(source):** `box/m0_box.py:581-597` lowers the floor using only stock A/A, exact-model/stock bit share, stock-scale-model/stock bit share, and oracle-reimplementation identity. It never requires a subnormal share, a difference between the exact and stock-scale models, or per-element evidence that the added rounding explains the exact model's disagreement with stock. The inventory likewise requires only the three fields at `box/m0_box.py:1121-1126`; the subnormal and model-difference fields recorded at `:978-984` do not enter the decision.

Consequently, an ordinary case with `O == Os` receives `min(A/A, O-vs-stock) - 0.10`, below the R5 floor whenever the exact model is less bit-identical to stock than A/A is. That is a general relaxation of the direct stock-output-match screen, not an exception justified by stock's subnormal rounding.

**MEASURED(CPU, this review):** I constructed an otherwise-clean ordinary case with stock A/A = 1.0, exact-model/stock = stock-scale-model/stock = 0.98, M0b/stock = 0.89, and no subnormal fields. The current driver returns **PASS**; the frozen R5 driver returns **FAIL** (`0.890 < 0.900`). Separately, evaluating the retained probe cases with the implemented predicate finds **48** relaxed cases where `O` and `Os` are bit-identical; **30** of those have exactly zero subnormal share at both GEMMs. Thus this is not merely a missing-field corner case.

The unchanged oracle/L2/row/expert gates remain valuable defect screens, but they do not restore the bit-share evidence deliberately removed in cases with no diagnosed stock defect. This weakens, rather than clarifies, the evidence toward stock output match.

**Concrete fix:** keep the R5 floor unless the stock-scale rounding is causally implicated. In addition to the existing oracle identity and `Os`-vs-stock admissibility checks:

1. Record per-element counts for `O != M` and for `O != M AND Os == M` on the box, as the probe already does at `tests/stock_subnormal_probe.py:156-168`.
2. Require a pre-registered conditional recovery fraction, for example `(O != M AND Os == M) / (O != M) >= 0.90`, with finite fields and a nonzero denominator. Also require `Os` to improve on `O` against stock (`stock_model_marlin_bit_equal > oracle_marlin_bit_equal`); if `O == Os`, use R5. The retained late case's recovery is **0.951568** (`tests/out/stock_subnormal_probe.json:5331-5339`), so this targets the observed mechanism rather than every ordinary accumulation-order difference.
3. Require the recorded subnormal/model-difference evidence to be present and fail closed if absent or NaN. Keep every existing oracle and stock L2/row/expert bound unchanged.
4. Add a zero-subnormal, `O == Os`, M0b/stock = 0.89 must-FAIL fixture, plus the native H200 failing-case fixture driven by its newly measured conditional counts. Do not backfill the old H200 JSON with sm_120 values: native admissibility is **UNKNOWN** until the rerun measures it.

If the intent is instead a general exact-model-based floor for every case, that is a different rule and needs a general justification against the stock-output-match objective; it should not be presented as a subnormal-only correction.

## B-R6-2 — a persistent off-mode clock becomes the accepted modal clock

**MEASURED(source):** `box/m0_box.py:1525-1529` infers the reference clock as the majority value of the same timing reads and marks only deviations from that mode dirty. If every read is low, there are no dirty reads; `:1539-1546` can then return VALID. The independently read maximum/application clocks at `:1503-1512` are not used by the rule.

**MEASURED(CPU, this review):** four serving buckets, 20 rounds each, with every read at **1965 MHz** and no slowdown bits, returns:

```
verdict=VALID, modal_sm_mhz=1965, dirty_reads=0, reads=160, why=[]
```

This is a false-valid timing path. The existing fixture only makes 1965 MHz a minority at one bucket (`tests/box_fixtures_cpu.py:753-757`), so it misses the persistent and majority-low cases.

**Concrete fix:** pass an independently supported expected SM clock into `clock_rule` (the validated application clock, with the maximum/supported-clock readback as the documented fallback), and mark every other value dirty. Unavailable or inconsistent expected-clock metadata must be INVALID on the box, not silently replaced by the observed majority. Require exactly the four serving buckets, not merely any one of them. Add persistent-all-low and majority-low must-be-INVALID fixtures and recompute the summary from the same rule.

## B-R6-3 — an NVML read failure becomes CRASH, not INVALID

**MEASURED(source):** initialization failure is handled and leads to no reads / INVALID (`box/m0_box.py:1577-1581`), but the per-round reads at `:1605` and `:1610` are uncaught. The generic exception handler at `:2232-2234` maps such a failure to **CRASH**, exit 4, rather than the required **INVALID**.

**MEASURED(CPU, this review):** injecting an NVML-style timing failure into the real `main()` produced `rc=4`, `verdict=CRASH`. This fails closed, so it is not another false PASS, but it does not meet the stated Round-6 clock contract.

**Concrete fix:** catch clock-read exceptions at the timing stage, preserve the error and any raw rounds already collected, stop that stage, and emit `verdict=INVALID` with no REPORT/timing acceptance. Add initialization-failure and mid-run-read-failure fixtures; both must produce INVALID and stop the chain.

## 1. The stock-subnormal diagnosis itself is convincing

The diagnosis does not rest on one convenient threshold:

- **MEASURED(retained H200):** both Arm A configurations at `late@96 x2^-8_T32` have M0b/stock bit share **0.8846435546875**, M0b/oracle bit share **0.9808197021484375**, M0b/stock batch L2 **8.863864897947995e-4**, and oracle/stock batch L2 **8.758148305889863e-4** (`h200/results/m0qual_20261103T065326Z/02_numerics/run/stage_numerics.json:19811-19828,20953-20970`). The recorded failure is the R5 bit floor, not an L2 miss.
- **MEASURED(CPU from those box shares):** at least `0.9808197 - 0.8846436 = 0.0961761` of all outputs are where M0b differs from stock but equals the exact model. That is at least **83.37%** of M0b's 11.5356% stock disagreements, by set inclusion.
- **MEASURED(retained sm_120 probe):** at the matching case, down-GEMM subnormal share is **0.3012408088**, exact-model/stock bit share **0.8735046387**, stock-scale-model/stock **0.9931869507**, and the flushing alternative only **0.6112976074** (`tests/out/stock_subnormal_probe.json:3507-3554`). Of 16,580 exact-model/stock disagreements, the added stock-scale rounding reproduces stock on **15,777 = 95.1568%** (`:5331-5339`).
- **MEASURED(CPU from the retained per-row vectors):** Spearman correlation is **0.934264** between box M0b/stock row error and local exact-model/stock row error, versus **0.289754** against box M0b/oracle row error. This independently reproduces the builder's row-level discrimination.
- **MEASURED(retained probe dose-response):** as down-GEMM subnormal share rises through roughly 1.9%, 7.9%, 30.1%, 79%, 99.8%, and 100%, exact-model/stock bit share falls through about 0.984, 0.970, 0.874, 0.564, 0.271, and 0.125, while the stock-scale model remains near stock (`tests/out/stock_subnormal_probe.json:4963-5297`). The mechanism also explains the all-zero tiny cases.
- **MEASURED(source):** stock's BF16 global-scale preparation multiplies by `2^(126-7) = 2^-119` (`serving/sglang/python/sglang/srt/layers/quantization/marlin_utils_fp4.py:47-59`), and Marlin converts the FP32 accumulator to the output type before applying that scale (`.../kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1533-1550`). The box model changes only that first rounding (`box/m0_box.py:523-578`); the module's ordinary oracle rounds at full scale (`out_m0b/.../muse_spark_fast_moe.py:3836-3854`).

Thus the builder's explanation is supported by source arithmetic, element-level recovery, row-level agreement, and dose-response. Revising an incorrect bit-floor heuristic can be principled; the blocker is the implemented relaxation's excessive scope, not a claim that M0b is wrong at this case.

The 102/102 shipped fixtures, including the H200-case rule fixture and the 200,008-value stock-rounding check, also passed independently here. They do not cover B-R6-1 through B-R6-3.

## 2. Real serving can plausibly reach the regime; it is not established either way

**MEASURED(source):** pre-expert RMS normalization is applied before both stock and fast Marlin (`serving/sglang/python/sglang/srt/layers/muse_spark_fp4_moe.py:578-608`), and the norm multiplies by learned effective weight after RMS normalization (`.../layers/muse_spark_layers.py:86-117`). Ignoring epsilon, output row RMS is therefore governed by the learned gain, not by residual-stream magnitude alone. Small trained gains can produce small expert inputs; ordinary residual growth cannot by itself rule them out.

More importantly, the failing regime concerns **down-GEMM outputs**, not merely expert-input RMS. SiLU(gate) × up, weight scales, and cancellation can produce small down accumulators even with ordinary post-norm rows. The synthetic normal-scale late cases having essentially zero such outputs does not prove that all real layers, experts, and rare tokens do so. No real checkpoint was mounted for this evidence, so actual reachability is **UNKNOWN**. Stock's served quality is supporting context, not a proof of per-element agreement or of regime absence.

The existing report-only real scan is insufficient for this new question: it uses random normalized rows and computes only gate/up accumulators at `box/m0_box.py:1909-1977`, not the down-GEMM that failed. The 8-GPU helper records final text, one logprob per token, TTFT, throughput, and fallback counts (`box/full_depth_client.py:83-105,225-287`), but no per-layer activations or output comparisons.

### What the full-depth diagnostic run must log

Keep this out of the clean timing arm, keyed by unique layer index, EP rank/offset, request, token, and routed expert:

1. **Norm/input regime:** every layer's effective-gain absolute quantiles and RMS, RMS epsilon, and actual post-norm row-RMS min/p0.1/p50/p99/max plus counts below the absolute scales where the probe changes behavior. Cover decode and prefill, especially late layers and rare rows.
2. **The actual failing mechanism:** on real routed inputs, gate/up pre-global-scale accumulators, SiLU-product magnitudes, and **down-GEMM pre-first-BF16 accumulators in true units**. Record absolute quantiles and the fraction below `2^-7` per layer/expert, with special retention around late-layer and first-divergence tokens. A gate/up-only scan does not answer this failure.
3. **Paired numerical outcomes:** for identical captured inputs, stock A/A, M0b, exact model `O`, and stock-scale model `Os`: per-layer output bit shares, batch/worst-row/expert L2, the conditional recovery count `O != M AND Os == M`, and the corresponding final token/logprob and first text divergence. Preserve enough raw witness tensors to attribute a divergence to a layer rather than inferring it from final text alone.
4. **Coverage and controls:** all 60 unique layer indices on every EP rank, no fallback, stock A/A final-text agreement, and the existing teacher-forced 220-token exact-text comparisons. These remain necessary even with perfect internal diagnostics.

If real activations enter the affected regime and M0b differs from stock there, calling stock “defective” does not satisfy an output-match-to-stock admission gate. That result must trigger a reviewed design decision—potentially reproducing stock's subnormal rounding or not using the fast path in that regime—not another automatic exemption. The full-depth exact-text result remains the decisive tested-workload check; the additional logs show whether that workload actually exercises the risk.

## 3. Round-5 nits and artifact authentication

- **R5-N2 CLOSED — MEASURED(source/CPU):** R5 and R6 matrix JSONs plus all 12 logs per set are now retained and listed in `MD5SUMS_ALL:121-148`. The R6 JSON has 12 successful build records (`tests/out/build_matrix_r6/build_matrix.json:1-170`), and the README correctly calls it a superset of the box's eight builds.
- **R5-N3 CLOSED — MEASURED(source/CPU):** `ChildOutputs` records the original build child's complete output (`box/m0_box.py:715-746`), and failure reporting consumes it without a second build (`:749-768`). The independent fixture confirms one child, the compiler diagnostic, and all 5,000 stdout characters.
- **R5-N1 unchanged:** the module and patch were not altered for the accepted NW=8 source-order nit. No new serving semantic issue was introduced in this delta.
- **MEASURED(CPU):** current `MD5SUMS_ALL` is `cc928c8ef792733e58132bd6feda1f46`; all 169 entries and all 15 `box/PINS.md5` entries authenticate. Frozen `reviewed_r5/MD5SUMS_R5` is `830c6a20c921c8cd6b7b380a2c7bbf2a`. M0b module / patch remain `b3c522868335d0232812f2584137616b` / `3697f3f7ac2b1b3960c317d26235c69b`.

## Residual risks after the fixes

- Native H200 `O`, `Os`, and conditional-recovery values for the amended rule are **UNKNOWN** until measured. The sm_120 probe must not be treated as an H200 pass receipt.
- No timing stage ran in the failed qualification, so the revised clock filtering and all timing claims remain unmeasured natively.
- Synthetic single-GPU evidence does not cover real weights, real activation distributions, TP8/EP8 collectives, 60-layer token agreement, serving-step timing, TTFT, or the complete scored serving window.
- The T=1 startup self-test has limited margin on some synthetic layers; a real-layer miss should fall back to stock, which is safe for output match but can affect coverage and speed.
- A narrow documentation cleanup follows the rule fix: `stock_bounds` at `box/m0_box.py:930-934` still describes only the R5 bit floor. Keep the recorded R5 baseline distinct from the actual amended floor.

**Bottom line:** the mechanism analysis is good and worth preserving, but the current rule relaxes unrelated cases and the new timing clock rule has a demonstrated false VALID. **Rule A: UNSOUND. Box batch rerun: BLOCKED pending B-R6-1 through B-R6-3.**
