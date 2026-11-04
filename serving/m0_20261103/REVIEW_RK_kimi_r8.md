# Independent delta review R-K (Kimi), round 8: M0c small-T startup rule and single-H200 qualification batch

Review time: **2026-11-03T11:24:51Z**, after `date -u`. Paths are relative to `serving/m0_20261103/` unless stated otherwise. I did not read the parallel Sol review.

Evidence labels: **MEASURED(source/CPU)** means independently inspected source or an independently executed CPU-only check by this reviewer. **MEASURED(retained)** means a supplied H200/sm_120 receipt, not a GPU execution by this reviewer. Statistical extrapolations and native behavior not covered by those receipts are **CLAIMED**, **ESTIMATED**, or **UNKNOWN** as marked.

No OKC, Git command, box/VM action, install, network request, child agent, GPU execution, CUDA compilation, or repository write other than this report was used. Checks used Python `-I` with bytecode writing disabled and CUDA hidden, source/diff/MD5 inspection, and the shipped inert fixtures.

## Verdicts — blockers first

| Item | Verdict | Basis |
|---|---|---|
| **M0c** | **CLEAN-WITH-RISKS** | The R8 module delta is host-only and makes a defensible small-T trade: the existing 5.2e-3 row bound plus a tighter 1.0e-3 pooled aggregate. Device code is unchanged. The estimate comes from synthetic, mostly large-T rows and the rule deliberately admits localized small-T errors that R7 rejected. |
| **Single-H200 qualification batch** | **BLOCKED** | B-R8-1: stock NaN output and missing/invalid candidate-stock timing evidence can still produce REPORT and QUALIFICATION PASS. B-R8-2: the pre-timing path omits the pooled half of the advertised small-T rule and passes the 1.1e-3 broad-error case. |
| **M0c blockers** | **NONE found in the R8 module delta** | Full-depth real-weight output agreement remains unproven; that is a residual admission risk, not a new device-code defect. |
| **Box blockers** | **B-R8-1, B-R8-2** | Both have direct CPU reproductions on the real driver and concrete host-only fixes below. |

A single-GPU PASS, after these fixes, would still be synthetic qualification only. It would not establish real-weight/full-depth stock output match, TP8/EP8 behavior, exact served text, TTFT <= 2x stock, or serving admission.

## B-R8-1 — stock failure and missing timing evidence fail open

**Files:** `box/m0_box.py:1553-1575`, `:1702-1717`, `:1791-1817`, `:2184-2218`.

`gate_captured()` computes each arm's relative error against `outs["stock"]` at `:1557`, but never requires the stock output to be finite. Its accept/reject decision uses only each fast arm against its own oracle (`:1560-1567`). A non-finite stock output therefore leaves a valid candidate gate and valid timings untouched.

The timing path also lacks a required-result check. `timing_stats()` simply omits a pair when no positive denominator exists (`:1712-1716`). The stage verdict at `:1815` requires only the clock rule and serving-shape inventory. The summary at `:2196-2214` checks verdict, exit code, clocks and round counts, but not finite positive durations or the existence of `m0c/stock` ratios.

**MEASURED(CPU, this review), on the real functions/stage:**

1. With one NaN in stock output and a candidate exactly equal to its oracle, `gate_captured()` returned normally with `m0c = NaN`, `m0c:oracle = 0.0`, and both arms retained.
2. Running the real `stage_timing()` through `main()` with that stock output returned **rc 0 / REPORT** on all four serving shapes. Every shape had a finite `m0c/stock` timing ratio (1.0 in the inert timer) while its recorded candidate-vs-stock output gate was NaN.
3. With finite outputs but every stock duration zero, the real stage returned **rc 0 / REPORT** on all four serving shapes, with stock median 0.0 and **no `m0c/stock` ratio on any shape**.
4. The real summary, given the fixture's otherwise-complete seven-stage inventory with four clock-valid serving shapes but **zero shapes carrying timing medians or candidate/stock ratios**, returned **rc 0 / QUALIFICATION PASS**.

This violates the R8 contract that an M0c or stock failure makes timing/nsys INVALID, and it permits a qualification PASS without the principal timing evidence. Control-arm UNAVAILABLE handling is not the cause; the missing checks are on stock and required candidate/stock results.

**Concrete fix:**

1. At the start of `gate_captured()`, require every stock output element to be finite; otherwise raise a `[path] gate` error naming stock and T so timing and nsys become INVALID. Keep the existing candidate/oracle checks.
2. Before timing can REPORT, require finite positive stock and M0c median durations and a finite `m0c/stock` paired ratio for every required serving shape (and reject non-finite raw durations rather than silently median-filtering them). Apply the same independent check in `stage_status()` so missing or malformed JSON evidence cannot pass the summary.
3. Add end-to-end must-FAIL fixtures for NaN/Inf stock output, zero/NaN stock or candidate durations, absent `m0c/stock` ratios, and a summary whose serving shapes have clocks but no timing medians/ratios. The first two must be INVALID, never REPORT; the summary cases must never print PASS.

## B-R8-2 — pre-timing does not implement the pooled small-T rule

**Files:** `box/m0_box.py:1553-1575`, `:1750-1756`, `:1836-1843`; compare `out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:3970-4004`.

The module accumulates all T=1..7 outputs/references and calls `_gate_pooled()` at 1.0e-3. The box's `gate_captured()` has no pooled state: below eight rows it checks only the 5.2e-3 row bound (`:1563-1564`), and each timing/nsys size is gated independently. It never applies `_POOLED_SMALL_TOL` or an equivalent 1.0e-3 aggregate.

**MEASURED(CPU, this review):** with every candidate row at 1.1e-3 from its oracle, the real pre-timing gate **PASSED at both T=1 and T=4**. The real R8 module self-test's corresponding all-28-small-T-rows case **FAILS** the pooled 1.0e-3 gate, while frozen R7 passes it; the shipped fixture also confirms that distinction (`tests/out/box_fixtures_cpu_r8.log:125`).

Thus the statement that the same small-T rule is used pre-timing is not true for the tighter aggregate, and the R8 broad-small-T-error must-FAIL case does not bite there. A candidate/control with this error on the captured serving inputs remains available for timing rather than becoming INVALID/UNAVAILABLE.

**Concrete fix:** before any timed/profiled round, retain each arm's small-T captured outputs and oracles and apply the pooled 1.0e-3 aggregate. To implement the exact reviewed rule, capture the T=1..7 gate inputs (28 rows) even if only T=1 and T=4 receive timing rounds. A candidate pool failure must be INVALID; a control pool failure must be UNAVAILABLE. Add the all-rows-1.1e-3 negative fixture and retain the observed single-1.24e-3-row positive fixture. If a different five-row pre-timing rule is intended instead, it needs an explicit reviewed rule and corrected documentation; it is not the claimed same 28-row rule.

## 1. The module's small-T trade is principled, with a deliberate false-pass window

### What changed and what did not

**MEASURED(source/CPU):** all three modules contain the same R8 tail change. `_FULL_SIZES` now covers T=1..7, `_gate_rows()` applies the existing 5.2e-3 row bound, and `_gate_pooled()` gates the concatenated 28 rows at 1.0e-3. T>=8 retains the 1.2e-3 batch and 5.2e-3 row gates; numerics-stage per-case gates are untouched by the box diff.

I independently AST-extracted `CUDA_SRC` from current and frozen-R7 M0, M0b and M0c: **all three are byte-identical to R7**. Their current CUDA-text MD5s are respectively `6076191f07dd5f0975aeec9081775229`, `712a07a3f137e427ded3dc2c7dd244fb`, and `a711afe9653c616789adb2c76f7ceb48`. The retained R8 M0c SC6 preflight also reports device code IDENTICAL (`preflight/compile_m0c_sc6.vs.compile_r7_m0c_sc6.r8.preflight.log:17-19`). No new device numerics or async behavior is introduced by this delta.

The rule was fixed before an R8 qualification run, but it was designed after seeing R7's 1.24e-3 failure. It is therefore a post-R7, pre-R8 preregistration, not independent validation of the threshold on fresh data.

### False-pass comparison

R7 applied both the 1.2e-3 batch bound and 5.2e-3 row bound at T=1 and T=4. R8 intentionally allows a localized small-T error above 1.2e-3 if it stays within the row bound and the pooled aggregate stays below 1.0e-3.

**MEASURED(CPU, real `_self_test` with inert inputs/oracle):**

| Injected T=1 row error (other rows 5e-4) | R8 | frozen R7 |
|---|---|---|
| 1.24e-3 | PASS | FAIL |
| 2.0e-3 | PASS | FAIL |
| 5.0e-3 | FAIL (pooled 1.039e-3) | FAIL |
| 5.3e-3 | FAIL (row) | FAIL |

So there is a real new false-pass window for a hypothetical localized defect, not merely a wording change. What makes the trade defensible is that 5.2e-3 was already the accepted per-row admission bound at every larger T, and the H200 data contain ordinary correct-kernel rows above 1.2e-3. A 2e-3 row is not evidence of a wrong kernel by itself. Conversely, a broad 1.1e-3 small-T error that R7 accepted now fails the pooled gate, and the tested 1e-2 localized bug still fails. This is a reasoned rebalancing, not an unrestricted relaxation.

### False-fail comparison and limits of the statistics

**MEASURED(retained H200 / builder analysis):** among 82,719 normal-scale M0c rows, 6.228% exceed 1.2e-3, with late-scale rows at 8.561%; the maximum is 2.968e-3. The builder's independent-row, equal-norm bootstrap gives pooled-28 P(>1.0e-3) about 0.0001 and T=8 P(>1.2e-3) about 0.0010 (`tests/out/r8_small_t_rows.json:13-36,63-133`).

**MEASURED(CPU, my resampling of the same vectors, 300,000 draws per cell):**

| Row population | P(pooled 28 > 1.0e-3) | P(T=8 aggregate > 1.2e-3) |
|---|---:|---:|
| board | 0.000053 | 0.000870 |
| early | 0.000237 | 0.001233 |
| late | 0.001320 | 0.002643 |
| all | 0.000073 | 0.000973 |

These are bootstrap estimates, not measured serving failure rates. They assume independent rows and equal reference-row norms; actual `_rel_l2` is norm-weighted. On the retained cases, actual batch L2 divided by unweighted row-RMS had p10/p50/p90 about **0.968/1.022/1.064**, so equal norm is a reasonable approximation there, not a proof for new layers. More importantly, only **15 T=1 rows and 40 T=4 rows** exist in this data; **81,123 of 82,719 rows are T>=127**. The large row count does not directly validate a small-T self-test distribution, although the small-T sample has lower, not higher, observed errors.

Under the same independence model, R7's T=1-or-T=4 first-attempt failure probability is about **7.2%**, versus about **0.11%** for R8's pooled-plus-T=8 gates on the mixed rows and **0.40%** on late-scale rows. T=8 is unchanged, so not all of the residual is new-rule risk. Other unchanged self-test gates can add failures.

## 2. Serving fallback, TTFT/throughput and output match

Only the first layer per `(device, main defines, small defines)` runs the full small-T sweep; later layers run T=16 and T=128 (`...muse_spark_fast_moe.py:3503-3506,4048-4052`). Therefore the percentages above are **first-attempt estimates**, not the share of all 60 real layers.

**ESTIMATED from those bootstrap probabilities:** a failed full test keeps that layer stock and retries on the next layer. The small-T/T=8 contribution is consequently on the order of **0.001 stock layers per rank** on the mixed synthetic population and **0.004 per rank** for the late-scale population, versus roughly **0.08 per rank** under R7. As a fraction of 60 layers, the R8 figures are roughly **0.002%** and **0.007%**, respectively. These are not real-weight guarantees; actual scale/layout/routing distributions and all unchanged-gate failures remain UNKNOWN.

A false fail is safe for numerical output: that layer stays on stock. It can still have disproportionate serving costs:

- The failed prepare/self-test work is wasted startup time, and the next layer repeats the full sweep.
- One stock layer can reintroduce the stock Marlin JIT/first-call path into an otherwise fast server. **MEASURED(retained R7 H200):** the cold stock T=1 first call took **226.156 s** in stage 1 (`h200/results/m0qual_20261103T101323Z/OPERATOR_REPORT.md:108`). Whether official server warmup hides that cost is UNKNOWN, so even a rare fallback can dominate cold TTFT rather than merely cost 1/60 of steady-state throughput.
- Throughput should lose approximately one layer's fast-path benefit per fallback, but no R8 timing exists; the amount is UNKNOWN. There is no intrinsic last-layer/output-only bias in the rule, although harder weight populations can make fallbacks cluster by layer type.

Mixed stock/fast output agreement is not established by this single-GPU batch. The full-depth helper explicitly rejects any stock fallback and requires 60 fast-path layers on every EP rank (`box/full_depth_client.py:264-288`), so a fallback cannot silently become a full-depth admission PASS. That helper's real-weight exact-text run remains necessary.

## 3. Control arms and chain behavior apart from the blockers

**MEASURED(source/CPU):** the intended UNAVAILABLE mechanics are otherwise sound:

- A control prepare/gate failure is recorded and removed from `names`; candidate arms do not get that exemption (`box/m0_box.py:1543-1549,1567-1574`).
- Pair generation is name-driven, so an unavailable control produces no pairs while M0c/stock remains (`:1702-1717`). I reproduced only `m0c/stock` and `m0c_aa/m0c` when controls were absent.
- Candidate prepare/gate failures raise and produce INVALID; unrelated candidate/stock exceptions become CRASH, which also fails qualification. Neither should be relabelled UNAVAILABLE.
- Timing/nsys failure sets the launcher status but not the correctness GATE, so controls/startup still run; build/numerics/soak/controls failure sets GATE and skips later work (`box/run_m0_qual.sh:175-209,213-256`). The summary still requires every requested stage, so this chain change does not create a PASS.
- The R8 local-preflight run D and the current **134/134 CPU fixtures** pass. I independently reran the 134 fixtures. They do not cover B-R8-1 or B-R8-2.

The clock analysis is report-only and does not add a blocker. Its p10 clean-share 0.94-1.00 is **MEASURED(retained logs) / SIMULATED**, not a timing-run success rate. A flat-off-mode next host can still make timing INVALID; the new chain at least preserves nsys/controls/startup evidence instead of wasting those stages.

## 4. Artifact identity and remaining box-session risks

- **MEASURED(CPU):** current `MD5SUMS_ALL` is `1c414191460d64a95b121a15c63d4581`; all 17 `box/PINS.md5` entries authenticate. Requested identities match: M0c module `52478b9e2cb8161ff7a35a3ddf0698f2`, patch `e5e50ca09275fbea44f8acd5ab5e54a3`, box driver `67963ca9372ca00d4ff549dedc572d48`, and fixtures `1c9b700cfe621522c0c879d60acbab29`.
- **MEASURED(retained R7 H200):** native build, 453/453 numerics and 28,000 queued + 672 synced soak checks passed; no R8 device-code change invalidates those particular receipts. Timing, nsys, controls and 60-layer startup remain unmeasured natively because R7 skipped them.
- **MEASURED(retained log):** the R8 local preflight has a `/tmp` `No space left on device` line at `box/local_preflight_r8.log:541` despite eventually reporting OK. This did not invalidate its readable run-D assertions, and my current read-only `df` shows 7 GiB available on `/tmp` versus the launcher's 5 GiB preflight requirement. Keep the host disk probe mandatory; it is not a code blocker.
- Older README sections still say M0b in places where code selects M0c. This is documentation drift, not a functional blocker. The R8 claim of an identical pooled pre-timing rule is different: B-R8-2 is executable behavior and must be fixed or explicitly re-approved.

**Bottom line:** M0c is **CLEAN-WITH-RISKS**. The box batch is **BLOCKED** pending B-R8-1 and B-R8-2. Both fixes are host-side and small; regenerate/authenticate the affected MD5/PINS artifacts and rerun the expanded CPU negative fixtures before another H200 session.
