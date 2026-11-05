# DIAGNOSIS: why frozen M0d fell back on 9 of 32 real-weight items (written 2026-11-04 15:45 UTC, `date -u`)

Diagnosis only. No patch, module, seal or prior result was changed; nothing ran on a GPU (no sm_90a kernel anywhere).
Inputs:
- the batch `h200/results/realprobe2_20261104T141417Z/` (stage records `rerun_results/0*_*/run/stage_*.json`,
  `OPERATOR_REPORT.md`, the CSVs);
- `serving/m0_20261103/README.md` (bounds basis, planted defects, M0b -> M0c history);
- `dev/kb/serving.md`;
- a CPU emulation on real weights (section 7).

Labels: MEASURED = from a named record, or computed on this PC from real weights with the frozen module's own code.
CLAIMED = inference or estimate, with its basis.

## 0. Bottom line

- **Cause: a rounding effect, not a kernel or real-weight defect** (confidence: high that the gates are unsound on these
  weights; medium-high that each of M0d's failing rows is a one-ULP flip of a dominant element).
- **The mechanism.**
  - On the real layers, the post-expert-norm gain has one huge channel: 14.875 against a median of 0.805 on layer 1, and
    5.53 against 0.54 on layer 59 (MEASURED).
  - After the norm, that one channel holds most of each output row's energy. The median share is 94 % on layer 1 rank 0
    and 64 % on layer 59 rank 6 (MEASURED, FP64 oracle on real weights).
  - A single legitimate one-ULP BF16 disagreement on that element moves the row by `ulp/||row||`, which lies between
    3.9e-3 and 7.6e-3.
- **Why that fails the gates.** The self-test's single-row gates sit inside that band:
  - the row bound, 5.2e-3;
  - the iso32 "expert" bound, 2.8e-3, which is computed on ONE row (32 tokens / 32 experts);
  - the T8 batch gate (8 rows) and the pooled T<8 gate (28 rows), which act as single-row gates with diluted bounds.

  The bounds were derived as 2x stock's worst on the board's synthetic weights, which have no such channel.
- **Stock fails these gates too** against the same oracle on real weights: on 2 of 26 ranks in the Q3 proxy cases
  (MEASURED). So does an IEEE FP32 emulation of the arithmetic (MEASURED, CPU).
- **What separates M0d from stock:** M0d sits about 1.5x further from the FP64 oracle than stock (MEASURED, Q3: row
  median 1.23e-3 vs 8.5e-4, batch median 4.0e-4 vs 2.4e-4). That is a modest accumulation-order difference, not a
  defect signature.
- **Consequence:** no widening of these bounds is sound on its own. It would also hide the planted defects the gates were
  validated with, because on these weights those defects are themselves at or below one BF16 ULP of the dominant
  element (section 3).
- **The fix is a different statistic.** CPU emulation points at a rounding-aware set: the error beyond one ULP, a per-expert
  signed bias over 32 or more rows, and the batch error only at T >= 128. Its legitimate noise on M0d must first be
  measured once on a box (section 2.4).

## 1. What failed (MEASURED, `rerun_results/02_q1/run/stage_q1.json`)

Each fallback item's FastMoe was rebuilt and its full sweep recomputed. Every failing value equals the module's logged
reason to all printed digits. The six Q3 fallbacks are the same (layer, rank) items failing the same gate with the same
value in a separate process. So **the failures are deterministic and reproducible** (MEASURED), which rules out a race or
nondeterminism.

**The 9 fallbacks** (serving's own sweep):

| item | sweep | failing gate | value | bound | same gate's batch (T rows) |
|---|---|---|---|---|---|
| L1 r0 | full | T128 row | 5.477e-3 | 5.2e-3 | 4.66e-4 |
| L1 r3 | full | T400 row | 6.573e-3 | 5.2e-3 | 3.50e-4 |
| L1 r6 | full | T400 row | 6.761e-3 | 5.2e-3 | 3.82e-4 |
| L2 r0 | full (L1 fell back on r0) | T400 row | 5.978e-3 | 5.2e-3 | 5.34e-4 |
| L2 r1 | short | T128 row | 5.673e-3 | 5.2e-3 | 8.54e-4 |
| L31 r3 | short | iso32 expert, local 26 (one row) | 3.539e-3 | 2.8e-3 | 7.98e-4 |
| L31 r6 | short | iso32 expert, local 13 (one row) | 3.772e-3 | 2.8e-3 | 8.24e-4 |
| L59 r2 | short | iso32 expert, local 17 (one row) | 4.225e-3 | 2.8e-3 | 8.88e-4 |
| L59 r6 | short | T128 row | 5.790e-3 | 5.2e-3 | 7.33e-4 |

**The 8 forced-full-sweep failures on FAST items** (report only in the batch):
- L2 r4: T400 row 5.671e-3
- L2 r7: T385 row 6.222e-3
- L31 r1: T32 row 5.226e-3 (2.6e-5 over the bound)
- L31 r4: T256 row 6.515e-3; T400 row 6.052e-3
- **L31 r7: T8 *batch* 1.571e-3 > 1.2e-3** (its row was 4.72e-3 < 5.2e-3). The batch report's line printed the row value;
  that was a formatting slip in `rp_summary.py`'s report line, not a different result.
- L59 r0: T385 row 5.252e-3
- L59 r4: T5 row 6.434e-3; T385 6.182e-3; T400 6.462e-3; pooled T<8 1.785e-3 > 1e-3
- L59 r5: T385 5.615e-3; T400 6.235e-3

Fallback items also fail further full-sweep gates: L2 r1 T256 6.646e-3; L31 r3 T385 6.020e-3 and T400 6.557e-3.

**What the retained records say about the failing rows and experts (MEASURED):**
- **Every failure is a single-row event.**
  - At T >= 128, every batch error passes, at 1.5e-4 to 8.5e-4 against 1.2e-3.
  - All failures are row-level gates, or gates that degenerate to one row (iso32, T8 batch, pooled).
  - The worst row's share of the batch error energy, `(row/sqrt(T))^2 / batch^2` assuming equal row norms, is 0.16 to
    1.13 (median 0.31) in failing gates and median 0.21 (q90 0.58) in passing ones. That is a weak discriminator; the
    per-row evidence below is what counts.
- **No expert is systematically wrong.** The iso32-failing experts pass on other inputs:
  - L59 r2 expert 17 fails iso32 at 4.23e-3, while iso128 (4 rows per expert, other tokens) has its worst expert at
    7.6e-4, and that is expert 25.
  - Likewise L31 r3 (iso128 worst 1.1e-3, expert 19) and L31 r6 (1.6e-3, expert 29).
  - The same items pass T16, T256 and others by wide margins (for example L1 r0: T256 row 1.0e-3).
- **M0d's largest row error anywhere is 7.52e-3** (Q3, L1 r3 R128) or 6.76e-3 (Q1). Both lie below `2^-7 = 7.81e-3`, the
  ceiling for disagreements of at most one ULP per element (section 3).
- **The M0d-vs-stock `max_abs` values of 0.03125 and 0.0625 are exactly one BF16 ULP of a value in [4, 8) and in [8, 16)**
  (CLAIMED inference). With row error 7.52e-3 and max_abs 0.0625 on the same case, one flipped element alone implies a
  row norm of about 8.3 with that element at least 8: about 93 % of the row's energy. That matches the emulation's 94 %
  median (section 2).

**What the retained data cannot show:**
- the failing row's index and the element that differs;
- how many elements differ in that row, and by how many ULPs;
- M0d's or stock's raw outputs on the self-test inputs. Those inputs come from the CUDA generator, and neither the inputs
  nor the outputs were kept;
- whether stock fails the same self-test rows. Stock never ran on the self-test inputs; it ran only on the Q3 proxy inputs.

## 2. Why: rounding, not a defect

### 2.1 The arithmetic floor (exact)
The oracle and the kernel round at the same BF16 points.

- A defect-free kernel whose FP32 accumulation differs from the FP64 oracle can land on the other side of a rounding
  boundary at any point. At the final output that costs exactly one ULP, `ulp(v) <= 2^-7 |v|` for a normal BF16 value.
- If **every** element is within one ULP, then for any row or block, `||out - ref|| / ||ref|| <= max_j ulp_j / |v_j| <=
  2^-7 = 7.81e-3`. This is tight when the differing element dominates the row and sits just above a power of two.
- One flip of the dominant element gives `ulp(v_max) / ||row||`, the row's **one-ULP floor**. It lies in
  `[3.9e-3, 7.8e-3] x sqrt(dominant share)`.

### 2.2 Real-weight rows (MEASURED, CPU, the frozen module's own `_reference` in FP64 on real slices)
Inputs: the self-test's own constructions with the CPU generator, 5 seeds per size. These rows are statistically like the
box's, not the same rows.

| (layer, rank) | rows | dominant-element share median / q90 | one-ULP floor median / q99 / max | rows with floor >= 5.2e-3 | rows with floor >= 2.8e-3 |
|---|---|---|---|---|---|
| L1 r0 | 7,150 | 0.94 / 0.97 | 4.71e-3 / 7.34e-3 / 7.63e-3 | **2,522 (35 %)** | 6,971 (97 %) |
| L59 r6 | 7,150 | 0.64 / 0.80 | 3.95e-3 / 6.63e-3 / 6.98e-3 | **1,953 (27 %)** | 6,216 (87 %) |

On the module's own seeds alone, T128 has 45 (L1 r0) / 39 (L59 r6) rows and T400 has 141 / 129 rows where **one
legitimate flip fails the row gate by itself**.

The three iso32-failing experts, as single-expert rows (288 inputs each):

| expert | rows whose floor exceeds the 2.8e-3 expert bound | share median |
|---|---|---|
| L59 e17 (r2) | 75 % | 0.38 |
| L31 e26 (r3) | 93 % | 0.45 |
| L31 e13 (r6) | 15 % | 0.06 |

L31 e13 is the weakest of the three cases: its box row must have been one of the peakier ones, or had more than one flip.

**Where the peak comes from** (MEASURED, `diagnosis/dominant_channel.json`):
- The dominant element is the channel with the largest post-expert-norm gain: L1 channel 1591 (gain 14.875) in 30 of
  32 experts' isolation rows; L59 channel 401 (gain 5.53) in 29 of 32.
- Before the gain, the GEMM2 output is not peaky: the maximum element holds 1.3 % / 0.5 % of the energy (median).
- After `y x eff` and the RMS norm it holds 82 % / 28 %. On mixed rows (about 8 local routes each) it holds 94 % / 64 %,
  because every expert puts its peak in the same channel.
- The board's synthetic weights have no such channel, so the qualification could not see this (CLAIMED, from the
  qualification's 453/453 PASS on board weights).

### 2.3 Does stock fail the same gates against the same oracle?
- **Q3 proxies** (MEASURED; 26 FAST ranks x 7 cases carrying the oracle, which are R1/8/32/128/256, iso32R and iso128R):
  - Stock vs the module oracle crosses the module's bounds on **2 of 26 ranks**: L2 r4 iso32 single row 4.18e-3
    (bound 2.8e-3); L31 r7 R256 row 5.63e-3.
  - M0d crosses them on 6 of 26.
  - Neither crosses a batch bound.
  - Medians, stock vs M0d: row 8.5e-4 vs 1.23e-3; batch 2.4e-4 vs 4.0e-4. Maxima: row 5.63e-3 vs 7.52e-3; batch 8.9e-4 vs
    9.5e-4.
  - In 34 of 182 cases both kernels have the **same** worst-row error to 1 %. There the oracle, not the kernel, is on the
    other side of the boundary.
  - Caveat: these 26 are the ranks where M0d's self-test passed; the 6 fallback ranks are excluded.
- **IEEE FP32 emulation** (MEASURED, CPU: the module's oracle with `_ORACLE_DTYPE = float32`, i.e. the same rounding
  points with FP32 accumulation):
  - It fails the module's row gate once in 85 cases on L59 r6 (T385, row 6.23e-3, the dominant element flipped) and 0 of
    85 on L1 r0.
  - It fails the iso32 expert gate for L59 e17 on 1 of 288 inputs.
  - It differs from FP64 at 0.32 % / 0.56 % of elements. M0d differs from **stock** at a median 1.0 % (Q3 bit share 0.990).
  - Its batch error is 5e-5 to 2.7e-4 against M0d's MEASURED 1.5e-4 to 8.5e-4.
  - So tensor-core FP32 accumulation, in both M0d and stock, departs from FP64 more often than CPU FP32 does (CLAIMED
    cause: the MMA adder's alignment and truncation, not modelled here). The emulation is therefore a **lower bound** on
    the flip rate.
- **Answer:** yes. Stock itself fails these gates on real weights at a lower but non-zero rate (MEASURED on proxies). How
  often stock would fail the full self-test sweep (19 gates; T385 and T400 add 785 rows) is **not measured**: stock cannot
  run on the CPU.

### 2.4 What is not settled locally, and the minimal box measurement that settles it
- **Not settled:** that M0d's actual failing rows are dominant-element flips of at most one ULP each, rather than a small
  localized kernel error that happens to look like one. Also not settled: how often stock fails the self-test inputs.
- **The measurement** (CLAIMED cost; the design is NOT drafted, per T3, until asked). One H200, about 15 GPU-min (about
  $0.60 at the last MEASURED $2.258/GPU-h):
  1. Fetch only the 17 failing (layer, rank) slices: 9 fallbacks plus the 8 forced items, 14.7 GB, about 2.7 min at the
     MEASURED 91.5 MB/s.
  2. On the module's own CUDA self-test inputs, run M0d's FastMoe (rebuilt as `realprobe.rebuild_fast` does) and stock
     Marlin.
  3. Per failing gate, save the worst row's three BF16 vectors (M0d, stock, oracle; 24 KB) and, for every row: the
     differing-element count, the ULP histogram, the dominant-element flip flag, the signed ULP bias and the error beyond
     one ULP.
  4. Run the same on 2 FAST items as controls.
- **Settles it if:** each failing row's excess comes from the dominant element at one ULP, and stock shows the same
  pattern (on these or other rows).
- **Refutes it if:** any element sits more than 2 ULP off with a large absolute error, or errors repeat at fixed positions
  across inputs.
- The same data calibrates M0d's legitimate noise for the statistics in section 3.

## 3. What a sound bound would be

- **No single-row L2 bound below `2^-7 = 7.81e-3` is sound** for BF16 outputs on these weights. A row whose energy sits in
  one element fails on one legitimate flip (section 2.1). The current single-row thresholds are all below it:
  - row 5.2e-3;
  - iso32 expert 2.8e-3 (one row);
  - T8 batch 1.2e-3, about 3.4e-3 on one row;
  - pooled 1e-3 over 28 rows, about 5.3e-3 on one row.

  Intermediate flips (h and a feeding GEMM2) add a small propagated spread. In the emulation the error beyond one ULP
  reaches up to 8.2e-4 per row, so a single-row bound needs about `2^-7 + margin`, around 1e-2.
- **Widening alone would hide the defects the gates were validated with.** The qualification's planted defects (README
  "C": one expert scaled by 3.8e-3, one row by 7.8e-3) were chosen to sit between the bounds on synthetic weights. On
  these real weights they are at the BF16 resolution of the dominant element (`2^-8` = 3.9e-3).
  - Applied to the real-weight oracle output and re-rounded (MEASURED, CPU, `diagnosis/emulate_excused.json`), the
    planted 3.8e-3 expert defect gives a raw expert rel L2 of 1.7e-3 to 7.2e-3. The current 2.8e-3 gate would sometimes
    miss it.
  - The planted 7.8e-3 row defect gives 5.6e-3 to 1.0e-2.
  - So widening the bounds above the rounding floor (row about 1e-2, iso about 8e-3) would make **both planted defects
    invisible**. That is the shape of round 6's rejected rule A: a relaxation that hides a defect class.

  **I would reject any plain widening.**
- **A rounding-aware statistic instead** (CPU emulation on real weights, 2 ranks x 4 seeds x T128 / 256 / 400 and iso32 /
  iso128 / iso1024; 7,872 rows and 384 expert blocks per rank). Legitimate values are FP32 emulation vs the FP64 oracle;
  planted values are 12 per kind, applied to the oracle output and re-rounded to BF16:

| statistic | legitimate max (L1 r0 / L59 r6) | planted defects (min to max) | separates? |
|---|---|---|---|
| raw row rel L2 (today's row gate) | 1.35e-3 / 4.88e-3 | row x(1+7.8e-3): 5.6e-3 to 1.0e-2 | no (overlap at M0d's real noise: 7.5e-3 MEASURED) |
| error beyond one ULP, per row | 5.9e-4 / 8.2e-4 | row 7.8e-3: 6.7e-4 to 5.0e-3; one element 4 ULP off: 9.9e-3 to 2.0e-2; a 16-wide group x2: 7.2e-3 to 0.81 | catches gross and element errors; **misses** the sub-ULP planted row and expert defects (expert: 0.0) |
| **signed mean ULP bias per expert block** | 3.1e-3 / 1.6e-2 ULP | expert x(1+3.8e-3): **0.95 to 0.98 ULP** | yes, by 60x or more |
| signed mean ULP bias per row | q99 3.4e-3 / 4.5e-3 ULP; max 0.05 / 0.51 (rows with 1 to 2 large elements) | row 7.8e-3: 1.32 to 1.52 ULP | yes by quantiles, but needs a minimum element count per row |
| batch rel L2 (T >= 128) | 7.4e-5 / 2.7e-4 (M0d MEASURED: up to 8.5e-4) | a single-expert sub-ULP defect is diluted by 1/32 | no for one expert; yes for dense defects |

- **Why the signed bias works.** Rounding disagreements are two-sided: round-to-nearest ties fall either way. A scale,
  dequant or epilogue defect is one-sided across thousands of elements.
- **Candidate gate set** (a direction, not a design):
  1. error beyond one ULP, per row, against a gross-error bound set from measured legitimate noise;
  2. a per-expert signed ULP bias over 32 or more rows per expert (an iso1024 batch) and per row over its non-tiny elements;
  3. the batch rel L2 only where it averages over 128 or more rows;
  4. the per-row raw L2 gate kept only as a gross-error catch at about 1e-2 or more.
- **What it would still catch:** in the emulation, the planted expert and row defects (by bias), a wrong 16-group scale,
  any element 2 or more ULP off beyond the noise, and wrong rows or experts (order 1).
- **What it cannot catch:** a defect of at most about 1 ULP that is unbiased and touches only a few elements. Any test
  that compares BF16 outputs to one FP64 oracle shares that limit; no bound can see below the arithmetic's own resolution.
- **Its main risk** (CLAIMED): tensor-core truncation could give M0d (and stock) a small **systematic** bias toward zero
  that CPU FP32 does not have. The bias bound must be calibrated on the box (section 2.4) and validated with planted
  defects on M0d itself before any use.
- **Two limits that do not change** with the statistic:
  - A shared kernel-and-oracle bug passes any oracle gate. The qualification's independent reference covers that class,
    not the self-test.
  - Real weights now differ from the board. The redesign's planted-defect fixtures must run on real-weight slices (or a
    synthetic layer with a peaked gain channel), never on board weights alone.

## 4. What the fallback costs in serving (CLAIMED unless marked)

- **Mechanism** (MEASURED by source and in Q1):
  - fallback is per (layer, rank) process, with no cross-rank vote;
  - a layer-1 fallback caches nothing, so that rank runs the **full** sweep again on the next layers until one passes.
    In Q1, L2 r0, r3 and r6 ran full because L1 fell back on those ranks, and L2 r0 then failed again (T400, a full-only
    gate);
  - over the 32 sampled items, the full sweep passes 15 / 32 and the short sweep 26 / 32 (MEASURED).
- **Coverage over 60 layers x 8 ranks** (simulation, CLAIMED: independence, those pass rates, serving's caching): about
  **20 % of (layer, rank) fall back, and only about 18 % of layers have all 8 ranks fast**. The rough estimate 0.81^8 =
  0.19 agrees. MEASURED: no sampled layer had all 8 ranks fast (5, 6, 6, 6 of 8).
- **Gain kept:** each layer's EP all-reduce waits for its slowest rank, so a layer with any stock rank runs at stock speed.
  - MoE time ratio = `0.18 x r + 0.82`, using M0d / stock MEASURED in qualification: r = 0.529 / 0.608 / 0.367 / 0.335 at
    T8 / 32 / 128 / 256.
  - That gives 0.92 / 0.93 / 0.89 / 0.88. **About 18 % of the MoE saving survives.**
  - With the EP8-corrected MoE share of the step (31 % at c1, 46 to 47 % at c16 / 32, `dev/kb/serving.md`), the step gain
    is about 3 to 6 % instead of about 20 to 30 %.
- **Startup** (MEASURED hook times: about 0.5 s for a short sweep and 1.1 to 1.3 s for a full one; 5.8 s for one first
  layer): 60 self-tests add about 0.5 to 1.3 min per rank. Ranks run in parallel, and this does not count toward TTFT.
- **What a check of frozen M0d could measure:**
  - Speed: nothing useful about the fast path. About 82 % of layers would run at stock speed. The check also reports one
    load only (c=16), and per-rank fallback counts are not known to be returned.
  - Correctness: something useful. About 80 % of (layer, rank) would compute M0d's numerics, so the judge's agreement
    verdict on that mixture is a real, if partial, datum for Kimi's K1 question.
  - It cannot show which layers were fast. Mixed fast / stock states are untested; the fallback itself is safe by source
    (release review).

## 5. Kimi K1: what stays different from stock (no agreement estimate; PREREG_v3 forbids it)

**Structural differences that remain** (CLAIMED from source; M0d by design matches stock's rounding **points**):
- GEMM accumulation **order and hardware**: M0d uses sm_90a `wgmma` with its own k-order and stream-K splits, merged in a
  fixed order. Stock Marlin uses `mma.sync` m16n8k16 with its own tile, k-order and slice reduction. Different FP32
  partial sums give BF16 flips at GEMM1, silu-mul and GEMM2.
- The activation's `exp` and division implementation (SGLang's `silu_and_mul` kernel vs M0d's epilogue).
- The post-expert norm: the mean-of-squares reduction order and the rsqrt, and the top-k weighted-sum order (stock's
  separate finalize kernel vs M0d's fused epilogue).

**Is a kernel bit-identical to stock feasible?** Only by reproducing stock's arithmetic sequence element for element:
Marlin's MMA instruction and k-order (including `mma.sync`'s internal accumulation behaviour), its split and reduction
order, `silu_and_mul`'s math, and the finalize kernel's reduction order. In effect, Marlin's GEMM core with only the glue
fused (CLAIMED).

**What that would cost:** most of M0d's speed. The measured MoE ratios are 0.34 to 0.61 (T256 to T32). Most of that
comes from `wgmma` throughput, stream-K load balance and one fused pass (CLAIMED from the board history; `dev/kb/serving.md`
credits the port with deleting `moe_align_block_size` and the finalize kernel). A Marlin-order kernel keeps only the
fusion savings, perhaps 10 to 25 % of MoE time at small T and less at large T (CLAIMED, unmeasured).

**Could bound changes alone ever be enough?**
- For **admission**: yes. A rounding-sound statistic would admit M0d where it is correct (section 3).
- For **agreement**: no. Bounds decide only whether M0d runs; they do not change one output bit. M0d's distance from stock
  (bit share median 0.990, min 0.892 on proxies, MEASURED) and from the oracle (about 1.5x stock's, MEASURED) stays.
  Whether that passes the judge's bar is unknown, and only a check or a kernel-arithmetic change can move it.

## 6. Options, ranked

Time now: 2026-11-04 15:45 UTC. Opening: Nov 5, 20:00 UTC. The track runs to Nov 18 / 19, so there is no reason to check
at opening.

1. **(Recommended) Hold the first check; settle the cause on a box; then redesign the self-test statistic.**
   - Step 1: the measurement in section 2.4.
     - Needs a diagnostic stage script with no patch or module change, 1 review (test packet), and one H200 session of
       about 15 GPU-min (about $0.60).
     - About 3 to 4 h including the review.
   - Step 2: the new self-test.
     - **Patch bytes:** only the module's Python self-test changes: gate functions, an iso1024 batch, bias and
       beyond-one-ULP statistics. The CUDA text stays byte-identical, provable by device-code equality as before.
     - New module md5, patch and release package.
     - Planted-defect fixtures rerun on real-weight slices (CPU) and on M0d on the box.
     - 2 reviews from different vendors.
     - A real-weight re-probe on the box (the Q1 / Q3 / Q4 stages, ideally more than 4 layers): about 20 to 30 GPU-min,
       about $1.
     - About 1.5 to 2 days (CLAIMED), so a first check around Nov 6 to 7.
   - Basis: it keeps real defect detection and restores coverage. It fixes the class (an unsound statistic on peaked
     rows), not the 9 cases.
2. **(Optional, in parallel) One unscored `okc serve check` of frozen M0d, as an agreement probe only.**
   - Needs: no build; 1 of the 3 daily checks; Yannic's yes (the BLOCKER rule sends this decision to him).
   - Gives: the judge's agreement verdict on an about 80 % M0d mixture. This decides early whether the redesign can pay
     off at all: if agreement already fails, more coverage makes it worse.
   - Does not give: any speed signal.
   - Risks: untested mixed states, and a check spent on a known-degraded patch.
3. **Run frozen M0d anyway as the release (scored).** About 3 to 6 % step gain at best (section 4), unknown agreement, and
   a scored run spent. Not recommended.
4. **Hold the first check and wait.** Safe but learns nothing. Only if box time or reviews are unavailable.

**Rejected:**
- **A plain bound widening** (row about 1e-2, iso about 8e-3, small-T batch / pooled removed). It is arithmetic-motivated
  for single rows, but it makes the planted expert and row defects invisible on real weights (section 3), the same
  failure as round 6's rule A.
- **Shipping M0c instead.** Same numerics and self-test, so the same fallbacks, and it failed the determinism chain test.
- **A bit-identical-to-stock kernel in this window.** Large, and it gives up most of the speed (section 5).
- **Tuning M0d's accumulation toward the oracle.** Stock itself fails the gates, so this cannot fix admission.

## 7. What was done (data handling and reproducibility)

All scripts and results are in `serving/m0_20261104_realprobe/diagnosis/` (new files; no sealed file touched).

- **`fetch_official.py`**
  - What it read: 1,896,907,776 B (1.90 GB, under the 3 GB limit) of real-weight slices from the **official** gated repo
    at `4239e4db…`:
    - L1 r0 and L59 r6, the whole 32-expert slices;
    - L59 e81, L31 e122 and L31 e205, one expert each;
    - the L1, L31 and L59 global scales and norm gains.
  - Checks: every request went through `box/hfrange.py`'s own content-address checks (49 resolves, 49 GETs, 0 resets,
    0 HTTP errors, MEASURED).
  - The token: read from `~/.cache/huggingface/token` into memory and sent only on the HEAD resolve to `huggingface.co`.
    Never printed or logged; the logs contain no `Bearer` or `Authorization` string (checked).
  - Storage and deletion: the slices lived only in `/var/tmp/rp_diag_w_bBfaLl` and were **deleted at 15:42 UTC**
    (1,896,913,169 B; the path is absent, checked).
- **`emulate_cpu.py`** (→ `emulate_cpu.json`): gates, floors and shares (section 2.2).
- **`emulate_excused.py`** (→ `emulate_excused.json`): the statistics table (section 3).
- **`dominant_channel.py`** (→ `dominant_channel.json`): where the peak comes from.

All three ran on the CPU with the frozen module (md5 `36e9d2b9…`) imported by path, under `dev/gpurun` with
`OKC_NOLOCK=1` and a 10 GB cap: about 70 s, 140 s and 30 s.

Not done: any GPU execution, any VM, `okc` or git write.
