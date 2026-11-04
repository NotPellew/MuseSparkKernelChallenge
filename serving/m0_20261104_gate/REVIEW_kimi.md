# Independent review: M0d gate measurement batch (Kimi)

Written 2026-11-04T17:44:34Z after `date -u`. Scope: the frozen diagnosis and retained realprobe receipts, every file in
`serving/m0_20261104_gate/`, and the pinned call paths through `realprobe.py`, `rp_lib.sh`, `hfrange.py`, `m0_box.py`
and the frozen M0d module. No VM, box, `okc`, install, network fetch, GPU execution, child agent or git write was used.
Only this review file was written.

**Verdict: BLOCKED — do not start this batch.** One producer/consumer mismatch makes the final verdict
`DOES NOT SUPPORT (not reproduced)` certain on every real item, independently of the H200 measurements. A second,
separate issue violates the stated weight-data handling rule. Both are cheap to correct, but the changed packet and
seals must be reviewed again.

Evidence labels:

- **MEASURED (review)** means source inspected or a command executed by this reviewer on CPU, or a value independently
  recomputed from a named retained record.
- **MEASURED (retained)** means an H200 / earlier CPU receipt, not a native rerun by this reviewer.
- **CLAIMED** means inference, extrapolation or an unexecuted estimate.

## Findings, ranked by severity

1. **BLOCKER B1 — R is guaranteed to fail: 147 required small-T batch values are never produced.** MEASURED (review).
2. **BLOCKER B2 under the stated data limit — real weight scale bytes are written into the results.** MEASURED (review).
3. **HIGH R1 — the diagnosis supports unsound gates, not yet M0d correctness or the dominant-flip cause of every row.**
   MEASURED (review/retained); the causal conclusion remains CLAIMED.
4. **HIGH R2 — the five required defects do not represent several important startup failure classes.** MEASURED
   (review). The verdict must remain a narrow numerical-fixture screen.
5. **HIGH R3 — `SUPPORTS` and especially `future_bounds` do not generalize statistically to 480 pairs.** MEASURED
   (review) for the sampling and algebra; CLAIMED for any extrapolation.
6. **MEDIUM R4 — the claim tests and defect-dose checks are weaker than their prose suggests.** MEASURED (review).
7. **MEDIUM R5 — native time and memory are plausible but not measured for this exact workload.** MEASURED (retained)
   for the envelope, CLAIMED for this batch's per-item cost.

## B1 — certain false `DOES NOT SUPPORT` verdict

**MEASURED (review), source evidence:**

- The original replay computes and records `batch` for **every** T, including T1..T7:
  `serving/m0_20261104_realprobe/box/realprobe.py:345-355`. The sealed expectations therefore contain, for example,
  L1 r0 T1 batch `0.0003328543904301153`: `manifest/expected_gates.json:8-11`.
- The new producer deliberately omits `batch` whenever `T < 8`:
  `serving/m0_20261104_gate/box/gate_probe.py:97-107`. Those incomplete values are stored for reproduction at
  `box/gate_probe.py:175-180`.
- `reproduce()` requires every key in the sealed expectation and turns a missing value into a mismatch:
  `box/gate_probe.py:110-121`. Seven missing batch values per item times 21 items gives **147 certain mismatches**.
- Any one such item makes the summary return `DOES NOT SUPPORT ... did not reproduce`, exit 1:
  `box/gate_summary.py:193-205`, implementing `PREREG.md:148-149,171-173`.

**MEASURED (review), exact-function CPU reproduction:** I imported the actual `gate_probe.py`, made its stand-in
module return each sealed T1..T7 row value exactly, and called the actual `module_values()` and `reproduce()`. Result:

```text
small-T expected labels: 7
reproduction mismatches with row values made exactly correct: 7
mismatch kinds: ['batch']
all mismatches: [
 ['T1', 'batch', 0.0003328543904301153, None],
 ['T2', 'batch', 0.0002048339952738332, None],
 ['T3', 'batch', 0.00011368743964236411, None],
 ['T4', 'batch', 0.00011915788535878905, None],
 ['T5', 'batch', 0.00017864604871387587, None],
 ['T6', 'batch', 0.00011882705506904757, None],
 ['T7', 'batch', 0.00011161230340590855, None]]
```

A separate count over all 21 sealed item records gave 147 absent fields in 21 items.

The shipped suite does not catch this. It manufactures its expected gates from the same incomplete producer's
`rec["cases"][...]["m0d"]["module"]` at `tests/fixtures_cpu.py:289-303`, rather than using the real sealed
expectations. I independently ran:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -I -B serving/m0_20261104_gate/tests/fixtures_cpu.py
# GATE_FIXTURES 40/40 OK
```

**Realistic failure scenario:** the VM downloads 19.03 GB, all 21 measurements succeed, the statistics look useful,
and the launcher still returns the preregistered stop verdict on all 21 items. The session is spent on a script bug,
not reality.

**Required correction:** compute and store the informational batch metric for T1..T7 exactly as
`replay_selftest()` does, while continuing not to apply the small-T per-case batch gate. Add a regression using the
real `expected_gates.json` (not producer-derived expectations), then re-seal and review the changed files.

## B2 — results are not weight-byte-free as promised

**MEASURED (review), source evidence:**

- `scale_bytes_defect()` returns the actual input scale bytes as `before: row.tolist()` and their modified values as
  `after: new.tolist()`: `box/gate_lib.py:159-166`.
- `planted()` puts that dictionary in every K-scale16, K-scale1 and K-scale16-mid defect record:
  `box/gate_probe.py:259-265`. `measure_item()` then serializes all defect records into the item JSON at
  `box/gate_probe.py:223-224,324-326`.
- That is 16 + 1 + 16 = **33 genuine input scale-byte values**, plus 33 modified values, per item; across 21 items,
  693 input values and 693 modified values. They land under `03_measure/run/items/` in the results fetched back to
  `h200/results/`.
- `README.md:42-48` explicitly says of the results: “No weight byte is written there.” `PREREG.md:186-190` confines
  the weights to `/var/tmp/gate_weights_*` pending deletion.

**Realistic failure scenario:** a successful run leaves raw checkpoint scale bytes in retained, fetched result JSON,
contrary to the packet's data-handling contract and the team's weight-exclusion practice.

**Required correction:** retain only the channel, k-block count, transformation and build identity, not the before /
after byte arrays. Re-seal and review. This correction does not reduce the numerical evidence.

## 1. Is the diagnosis right?

### What the arithmetic establishes

**MEASURED (review): the BF16 arithmetic and concentration mechanism are real and can explain the gate failures.**

For a normal BF16 value in a binade, `2^-8 < ulp(v)/|v| <= 2^-7`; hence a one-step disagreement of the largest
element contributes `ulp(v_max)/||row|| = (ulp(v_max)/|v_max|) sqrt(dominant_share)`. If every element differs by
at most one step, relative L2 cannot exceed `2^-7 = 0.0078125`. This is a worst-case bound, not a measured per-row
explanation.

The retained real-weight emulation has L1 gain max / median 14.875 / 0.8046875
(`diagnosis/emulate_cpu.json:13-22`) and L59 max 5.53125 (`:1540-1551`). Its median dominant-energy shares are
0.94018 (`:1521-1525`) and 0.63568 (`:3050-3054`). Thus approximate one-dominant-step ranges are:

- L1: `sqrt(.94) x [0.00390625, 0.0078125] = [0.00379, 0.00757]`, covering several observed row failures.
- L59: `sqrt(.64) x [0.00390625, 0.0078125] = [0.003125, 0.00625]`, covering the T128 value 0.00578993.

The operation that creates the peak is explicit at frozen module
`.../muse_spark_fast_moe.py:3979-3987`: `z = y * eff`, followed by RMS normalization. The retained channel census
finds the same channel in 30/32 L1 and 29/32 L59 isolation experts (`diagnosis/dominant_channel.json:1-40`).

The iso32 interpretation in the diagnosis is correct: `_isolation()` assigns one row to each of 32 local experts at
T=32 (`.../muse_spark_fast_moe.py:4017-4025`). Its per-expert L2 is therefore just another, tighter single-row L2;
it does not demonstrate a systematic expert defect. Iso1024 is the first case here with 32 rows per expert.

### What remains unproven or was overlooked

**MEASURED (review):** `2^-7` being above every observed row error does **not** show that the errors consist of at
most one ULP per element. A mixture of larger and smaller element errors can have any row L2 below that ceiling.
The retained report did not save the actual failing vectors (`DIAGNOSIS_fallback.md:96-101`). Deterministic replay
rules out a simple race, but not a localized arithmetic, scale or oracle error.

The oracle itself rounds its FP64 result to BF16 at `.../muse_spark_fast_moe.py:3990-4005`. A one-step disagreement
can therefore be the oracle, rather than the kernel, landing on the other side of a rounding boundary. C1/C2's
counterfactual can show that one-step disagreements explain a failed **gate**; it cannot assign which side was wrong
or prove kernel correctness. The shared-oracle limitation already mattered in round 6 and remains relevant.

L31 expert 13 is a concrete reason not to overstate the diagnosis. Its retained median dominant share is only
0.05909 and median one-ULP floor 0.001717 (`diagnosis/emulate_cpu.json:3164-3175`), below the observed iso32 error
0.00377178. A peakier actual row or additional flips could explain it, as the author notes, but those are hypotheses
until the actual vector is inspected.

**Stock on Q3 proxies — MEASURED (review), independently recomputed from
`rerun_results/03_q3/run/stage_q3.json`:**

- 26 FAST ranks, 182 oracle-carrying cases.
- Stock row median / max: `0.0008504106768 / 0.0056325315501`; batch median / max:
  `0.0002380301436 / 0.0008913024475`.
- Stock crosses a row or one-row iso32 bound on 2/26 ranks: L2 r4 iso32R `0.0041774412656`
  (`stage_q3.json:18449`) and L31 r7 R256 `0.0056325315501` (`:32723`).
- M0d crosses such bounds on 6/26 ranks; its row median / max is `0.0012307443015 / 0.0075202606035`
  (maximum at `:3960`), and batch median / max `0.0004025575763 / 0.0009447619755`.

So “stock can fail these gates on real weights” is supported **on Q3 proxy inputs**. “Stock fails the same actual
self-test rows” is not yet supported: Q3 uses `front_end()` proxies and a different case set
(`realprobe.py:981-1016,1215-1230`), while stock never ran the self-test inputs (`DIAGNOSIS_fallback.md:99-101`).
This batch is the right way to answer that narrower question.

**Bottom line:** the claim “the current gates are arithmetically unsound on peaked real-weight rows” is credible
and supported. “M0d is correct and each failure is a dominant-element one-ULP flip” is not established before the
new vectors are measured. Plain widening remains unsound: the retained planted-defect emulation shows sub-ULP
expert defects with zero beyond-one-ULP error (`diagnosis/emulate_excused.json:78-86,186-194`), so a different
statistic is needed rather than merely a higher L2 threshold.

## 2. The purpose of the self-test and realistic startup faults

A startup self-test should prevent an incorrectly integrated fast path from silently serving wrong outputs. It must
check the exact layer/rank, loaded build, lossless repack, expert mapping, scales, norm and scratch state before the
checkpoint tensors are freed and the fast path is admitted, with safe stock fallback on failure
(`.../muse_spark_fast_moe.py:4121-4160,4163-4184`). It is not a proof of real-activation agreement, throughput or
full-model TP8/EP8 correctness; those need separate tests.

**MEASURED (review), coverage assessment:**

| Startup fault | Representation in required defects | Would the candidate statistics catch it? | Simpler, more robust check |
|---|---|---|---|
| Wrong repack | Only one localized W2 scale corruption (K-scale16). No nibble, row, scale-layout or expert-bank permutation. K-expert changes a routing weight, not packed weights. | Large numerical errors via `ulpmax` / `excess` / batch; dense signed shifts via bias. A small unbiased permutation near one ULP can pass. | Independently invert the lossless repack and compare canonical quantized bytes / scales, or compare an independently computed bank hash. Exact, no statistical false fallback. |
| Wrong expert map | None. | A gross swap should give large block errors, but this is unmeasured here; a subtle mapping error need not resemble the planted scale defects. | Exact contiguous-map identity plus one-hot response per local expert. The existing `_check_ep()` already does the former at module `:3858-3873`. |
| Wrong norm | None. | A dense gain error can create signed bias; wrong epsilon / reduction or a small unbiased norm error may be invisible. | Directly verify epsilon, gain centre and effective BF16 weights, then evaluate one known-answer norm independently of the kernel. Existing guards are at `:3876-3906`. |
| Wrong scale | K-scale16 is a genuine modified-weight-path defect; K/Q-expert are output-scale-like fixtures. No global scale, gate/up scale or negative sub-ULP scale fixture. | Dense away-from-zero scale shifts via positive bias; gross localized errors via `ulpmax` / `excess`. Negative subtle shifts are not covered by the rule as written (R4 below). | Compare original and repacked scale bytes exactly; independently decode a known block. |
| Wrong build or defines | None. `same_build` only compares two define tuples after an intentional repack; no wrong-library arm. | Statistics cannot reliably distinguish a legal alternate build from numerical noise, and a correct different build should pass anyway. | Loaded-library path and device-code digest, plus an exact define allowlist. Deterministic provenance, not a tolerance. |
| Memory corruption / stale scratch | O-group16 modifies one output row after the kernel; O-elem4 is report only. No guard-byte, stale-scratch or race fixture. | Gross or multi-ULP corruption is caught; an unbiased sparse one-ULP change can be missed. | Guard bytes / canaries around bank and scratch, bank hashes, nonfinite checks, and repeated known-answer calls. |
| Offset error across EP ranks | None; every item uses its correct `lo = 32 * rank`. | A large wrong offset likely causes gross output errors, but no measurement demonstrates it. | Assert rank / offset / contiguous map exactly, and retain the no-local-routes exact-zero check. |

K-expert does represent a **routing/finalize weight** defect (`tw` x 1.0038 at `box/gate_probe.py:255-258`), which is
useful, but it should not be described as a wrong-expert-repack test.

**Conclusion:** deterministic provenance and inverse-repack checks are simpler and more robust for most integration
faults. Statistical output gates are still needed for functional kernel arithmetic, but this batch validates only
its five numerical fixtures, not comprehensive startup safety.

## 3. The decision rule

### Sampling and noise

**MEASURED (review):** the sample contains all 17 items selected because they failed somewhere and only four passing
controls, from just four layers (`manifest/items.json:6-368`). Two of those failing items were also used to develop
the CPU candidate statistics (`DIAGNOSIS_fallback.md:212-237`). The H200 measurement is therefore a useful
preregistered screen on those items, not independent validation of a 480-pair bound.

The actual sample sizes are 103,068 legitimate row-arm entries and 1,344 iso1024 block-arm entries; full coverage
would have 2,355,840 and 30,720 respectively. The block-side `sqrt(2 ln N)` ratio used in `PREREG.md:124-133` does
recompute to 1.1977. That model assumes suitably independent one-step events; it is not a demonstrated tail bound
for systematic bias, correlated kernel errors or new layer distributions.

Selecting raw-L2 failures can enrich ULP-related noise and be conservative for M0d statistics correlated with that
selection. It is not guaranteed conservative for stock, for systematic per-expert bias, or for the 56 unsampled
layers. The four controls are also chosen by passing, not randomly. Unsampled pairs therefore still have an unknown
false-fallback rate.

### Defect side and the future formula

The defect-side factor 2 covers the BF16 `ulp/|v|` mantissa range, but not every weight-dependent change in defect
strength: energy concentration, significant-element count, cancellation and systematic hardware bias can also vary.
Using the weakest of 21 fixed instances is conservative within this fixture set, not a lower bound over all defects
at 480 pairs.

**MEASURED (review), algebra:** when `D >= 4N`, `B = sqrt(ND)` does satisfy `B >= 2N` and `B <= D/2`, as
`PREREG.md:135-137` states. That algebra does not supply the missing distributional evidence. Treat reported
`future_bounds` as exploratory values for a later review, not deployable global thresholds.

### Which error is costlier, and does the rule reflect it?

A missed defect can silently serve a wrong model and is the costlier correctness failure. A false fallback is safe
but loses the fast path; at the observed rates it can erase most of the serving gain. The max-noise / min-defect
rule is appropriately conservative about missing the five planted defects, but it supplies neither a false-fallback
budget across 480 pairs nor coverage of unplanted defects. The geometric midpoint alone does not encode that
asymmetric operational cost. A later re-probe remains necessary.

### Left open by the current statistics

**MEASURED (review):** `N(bias)` uses absolute bias, but the defect rule requires raw `bias > 0`
(`PREREG.md:112-121`; `box/gate_summary.py:147-154`). Thus a toward-zero, sub-ULP expert or row scale defect gets no
credit even when its absolute bias is large. Gross scale defects may still be caught by another statistic, but the
subtle defect detection is one-sided. A future self-test must specify and validate both signs rather than inherit
this silently.

Also, no gate checks that Q-expert / Q-row actually achieved their intended doses. Completeness checks only defect
names (`box/gate_summary.py:65-76`), and separation consumes whatever strength was produced. `achieved_rel` is
recorded, so T3 should inspect it near 0.00382 and 0.0078 respectively rather than accepting an accidentally much
stronger fixture as validation.

## 4. Can an honest run finish with a verdict?

### Sealed inventory and claim tests

**MEASURED (review):** the item list has 9 fallbacks, 8 forced failures, 4 controls and 25 failing instances, matching
the raw Q1 record. The forced L31 r7 entry correctly uses T8 **batch** 0.0015706323, not the report's formatting-slip
row value. The four controls satisfy the full-sweep-pass rule. Row counts are internally consistent: 2,454 rows per
arm per item, 4,908 CSV lines per item and 192 block rows per item (`box/gate_summary.py:23-27,60-77`). All sealed
MD5s verify, and the independent fixture run passed 40/40.

C1 checks only that the 25 previous failures disappear when all one-step differences are removed. It does not require
those differences to be on the dominant channel. C3 requires only one stock row across the entire sample with a
dominant one-step difference (`box/gate_summary.py:80-104`). Consequently a `SUPPORTS` verdict would not by itself
prove the per-failing-row dominant-channel diagnosis or a stock failure rate. T3 must inspect `failing_dumps`,
`dom_n`, `share`, the ULP histograms and stock counts in the raw tables.

Most importantly, **the current run cannot reach an honest data-dependent verdict**: B1 forces the not-reproduced
branch before C1-C3 or separation can support the fix. After B1 is corrected, exact 1e-9 reproduction is reasonable
only because the inputs are seeded and M0d is intended to be bit-repeatable; native reproduction was not tested by
this review.

### Time and memory against the last box run

**MEASURED (retained) / CLAIMED (this workload):**

- Transfer is 19,025,420,288 B in 104 slices (`manifest/fetch_plan.json:15-18`), about 208 s at the last measured
  91.5 MB/s. Stock warm-up measured 229.62 s (`rerun_results/01b_stockwarm/run/stage_stockwarm.json:23-80`), so the
  download and warm-up should overlap rather than add.
- Q1 took about 80 s for 32 items including its replays (`rerun_results/02_q1/q1.log:1-66`). Warm Q3 items took
  1.05-1.19 s for 46 cases; the 141.6 s first item coincided with stock warm-up still running and is not a warm
  per-item estimate (`stage_q3.json:1753,3428-43644`; stock warm-up ended at 15:11:05).
- The new iso1024 oracle, two stock calls, statistics and three extra repacks per item make 6-12 s/item plausible
  but unmeasured. At the expected warm-up boundary, the launcher leaves roughly 535 s of internal measurement budget,
  about 25 s/item. Even if warm-up consumes its full 360 s cap, roughly 400 s remains, about 19 s/item. Thus the
  claimed 21 x 6-12 = 126-252 s fits the 16-minute hard end with margin; an actual overrun becomes INCOMPLETE, not a
  false SUPPORTS.
- The last concurrent eight-rank build plus stock warm-up peaked at 33.55 GiB device memory and 16.7 GiB sampled
  host memory (`OPERATOR_REPORT.md:89-100,188-190`). This batch has one measurement process and sequential defective
  rebuilds, so OOM is not the expected failure mode, but its exact FP64 iso1024 / three-bank peak was not measured.
- The stated expected ~11 and worst ~20 GPU-minutes fit the 45-minute two-start envelope. Price gating, one start
  attempt and VM STOPPED remain operator responsibilities outside these scripts and were not verified here.

## What I could not verify

- No H200 execution: actual self-test vectors, stock behavior on those exact inputs, C1-C3, true noise / defect
  separation, native 1e-9 reproduction, exact runtime / memory and detached VM behavior remain unknown.
- The original real-weight slices used by the CPU diagnosis were deleted. I inspected and recomputed summaries from
  the retained scripts and JSON but did not independently recompute the oracle on those weight bytes. The CPU
  generator rows are statistically similar, not the CUDA self-test rows (`DIAGNOSIS_fallback.md:115-117`).
- The retained 40/40 fixture log was independently reproduced on the host CPU, but its stand-in kernel is not M0d and
  its generated expectations miss B1.
- I did not assess the spot price or stop the VM; both are explicitly outside this review's authority.

## Minimum path to a runnable packet

1. Correct B1 and B2, add the real-expectation regression, re-seal all changed identities and review the delta.
2. Keep the verdict's meaning narrow: five fixtures on 21 failure-enriched items. Do not deploy `future_bounds` from
   this batch without the later independent layer/rank re-probe.
3. When reading results, inspect actual dominant-element evidence, both bias signs and Q-defect achieved doses in the
   raw tables; do not rely on C1/C3 or `SUPPORTS` alone to establish correctness or startup-fault coverage.
