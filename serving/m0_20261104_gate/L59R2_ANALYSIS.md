# L59.r2: why layer 59, rank 2 is the one REFUTES instance (written 2026-11-04 20:30 UTC, `date -u`)

This document is analysis only. It runs no box, uses no `okc` and makes no git write. It changes no patch, module, seal
or result.

**The sealed verdict stands:** exit 1, DOES NOT SUPPORT, with C1 and C2 false. Under the predeclared PREREG_v2 classes this
instance is REFUTES, and nothing below reclassifies it. The document explains the mechanism behind it.

**Labels:**
- MEASURED: computed from the retained gate results, or on this PC (CPU) from real weights with the frozen module's own
  code.
- CLAIMED: inference or model.

## 0. Bottom line

**The cause.** A legitimate GEMM1 near-tie, carried by the dominant gain channel and the RMS norm. It is not an M0d
defect, and both kernels have it. Confidence: **high**.

**The chain**, all MEASURED on CPU with the exact box inputs, except where marked:

1. GEMM1 gate output 1535 has an FP64 accumulator 1.24e-4 of a BF16 step away from a rounding midpoint.
   - That distance is 0.08 of an FP32 accumulator's round-off scale, because the sum cancels about 100-fold.
   - Every FP32 accumulation model rounds it the other way. The kernels do the same (CLAIMED inference, from the output
     match in section 2).
2. The one-step change in `a[1535]` moves channel 401's GEMM2 accumulator by +0.0293. That crosses its own midpoint, which
   was 0.0224 away.
3. `y[401]` therefore drops one BF16 step. Because `y` sits at the bottom of its binade, that step is 0.78 %.
4. At the output, where one step is 0.52 %, this becomes **2 steps** on the dominant element (−3.015625 becomes
   −2.984375).
5. The RMS norm's compensation shifts about 650 other elements one step away from zero.

**What the iso32 gate sees.** It is a single-row gate. The 2-step element alone (3.53e-3) exceeds its 2.8e-3 bound.

**The kernels' row is reproduced without any kernel.** Three defect-free FP32 models of the oracle's own rounding points
match M0d's row on 4092 to 4094 of 4096 elements and stock's on 4093 to 4094. The FP64 oracle matches them on only 3325.

## 1. Data and method

**Retained data (MEASURED, gate batch `h200/results/gate_20261104T190317Z/`):**
- `L59.r2.json` `failing_dumps`: the full oracle, M0d and stock BF16 rows of iso32 row 17;
- `failing_facts`;
- the row and block CSVs of all 21 items.

**Inputs.** The self-test inputs come from PyTorch's CUDA generator (`_isolation(32, 256, 64, 7032)`). `l59r2/philox.py`
emulates them on the CPU:
- Philox4x32-10, which passes the Random123 known-answer vectors;
- PyTorch's grid-stride layout;
- curand's Box-Muller.

The device's `__sincosf` is approximate, so 14 of the row's 4096 inputs were ambiguous at BF16. Results (MEASURED):
- Nearest rounding for all 14 reproduces the retained oracle row on **4096 / 4096 elements, bit for bit**, on the first
  try.
- Flipping 11 of the 14, one at a time, breaks the match (2623 to 4089 of 4096 equal). The other 3 do not matter.
- The slot-0 weight is 0.138179 under every sum order tried.
- The module's own `_oracle_expert` equals the step-by-step trace.

**Weights.**
- `l59r2/fetch_e81.py` read layer 59's norm gain and global scales, plus global expert 81 (rank 2, local 17), from the
  official repo through the pinned `hfrange.py` client: 28,322,816 B, 7 requests, 0 errors.
- The token was sent only on the HEAD resolve to huggingface.co. The log and request file contain 0 "Bearer" or
  "Authorization" strings (checked).
- Deleted at 20:24:33 UTC; the path is absent (checked).

## 2. The failing row (MEASURED, `l59r2/row_facts.json`)

| fact | value |
|---|---|
| row norm (oracle) / dominant element / its share of the energy | 8.843 / channel 401 (the layer's largest gain) / 0.116 |
| dominant: oracle vs M0d vs stock | −3.015625 vs **−2.984375** vs **−2.984375**: 2 steps toward zero in both kernels |
| M0d vs stock, bit-equal elements | **4092 / 4096** (they differ at channels 509, 1090, 1835, 2185 only) |
| other significant elements that differ (M0d) | 674: **652 one step away from zero**, 22 toward |
| mean relative shift of those others | +0.093 % (the norm-compensation estimate is +0.12 %) |
| gate value 4.225e-3 = dominant part ⊕ others | 3.534e-3 ⊕ 2.316e-3 (bound 2.8e-3; one-step floor 1.767e-3) |
| gate value, stock | 4.2255e-3 (M0d 4.2254e-3) |

## 3. The cause chain (MEASURED, `l59r2/trace_l59r2.json`, `trace_fp32.json`, `h_tie.json`)

| point | oracle (FP64 accumulation) | FP32 accumulation models | what it means |
|---|---|---|---|
| GEMM1 gate[1535] accumulator, before rounding (stock units) | −16352.0079; midpoint −16352.0 | −16351.994 (sequential, RN), −16351.998 (k16, RN), −16351.932 (k16, RZ); CPU BLAS −16352.012 | 1.24e-4 of a step from the midpoint = 0.08 x the FP32 round-off scale (2^-24 Σ\|terms\| = 0.0985); cancellation Σ\|terms\| / \|acc\| = 101 |
| a[1535] = bf16(silu(gate) x up) | −0.01117 | one step smaller in magnitude (all three models) | the only `a` element that changes in the RN models |
| GEMM2 channel 401 accumulator | −204.5224; midpoint −204.5 | −204.493 | the a-flip's lever is 0.0293 (rank 177 of 4096 levers; 273 levers exceed the 0.0224 gap); GEMM2's own FP32 error is 1/76 of the gap |
| first rounding, then x global scale, then bf16 | −205, y = −0.0157471 | −204, y = **−0.015625** | one y step = 0.78 % (y is one step above 2^-6) |
| output at 401 (x gain, RMS norm, x tw) | −3.015625 | **−2.984375** | one output step there = 0.52 %; −1.04 % net = 2 steps |

**Which GEMM causes it** (MEASURED; each model run on one GEMM, FP64 on the other):
- FP32 in GEMM1 only gives the kernels' row: 4092 / 4096 equal to M0d, 4094 to stock.
- FP32 in GEMM2 only changes nothing: 3325 equal to M0d, the same as the FP64 oracle.

So the GEMM1 near-tie alone explains the row.

**The single change, tested directly.** Setting only `y[401]` one step toward zero in the oracle reproduces the
dominant −2.984375. It also makes the oracle equal to M0d on 3980 elements and to stock on 3978, against 3325 / 3323
before the change.

## 4. Which side is the odd one out

- **The FP64 oracle's accumulation, not its stock-boundary model.** FP32 accumulation through the same rounding points
  (stock-first, the double rounding at the global scale, the BF16 points at h, a and y) reproduces both kernels. So the
  rounding-point model is right. Only the accumulation precision differs, and CPU BLAS's FP32 order happens to land on
  the oracle's side.
- **Cancellation plus a near-tie: yes.** The value is 1.24e-4 of a step from the midpoint, inside FP32 accumulation error
  because of the 101-fold cancellation.
- **Double rounding: not involved.** Both the oracle and the models round twice at the global scale. GEMM2's FP32
  accumulation alone changes 0 `y` elements (sequential) to 3 (k16, RZ), and none of them is 401. The 127 `y` changes in
  the RN models all come from the one a-flip.
- **Stock-specific FP32 effect: no.** Any FP32 order tried, except CPU BLAS, crosses. The kernels' exact accumulation
  orders (wgmma, mma.sync) are not modelled (CLAIMED).

## 5. How the iso32 gate's meaning contributes

- **The gate is effectively a single-row bound.** The iso32 "expert" gate is ONE row per expert. Its 2.8e-3 bound is
  tighter than the 5.2e-3 row bound.
- **At this row's share** (0.116, MEASURED):
  - one legitimate step on the dominant element costs 1.77e-3, which is 63 % of the bound;
  - a propagated 2-step costs 3.53e-3, which is 126 % of the bound.
- **The 770 other differing elements are not independent noise.** They are the norm's common-mode response to the same
  flip. On their own they add 2.32e-3, 83 % of the bound.
- **Such events are frequent.** On this layer, 12 of the 32 iso32 rows have 50 or more differing elements, and the rest
  have 8 or fewer (MEASURED, `noise_rows.json`). Expert 17's event was the largest.

## 6. The same effect in other items' noise (MEASURED, `l59r2/noise_rows.json`)

**Row `excess` noise.**
- The maximum, 1.78e-3, **is this row**, in both arms.
- Next is L31.r3 iso1024 row 803. Both arms give it identical statistics: 4060 of 4096 elements differ, 980 significant
  elements are 2 or more steps off, bias −1.347 steps, dominant share 0.72, dominant 1 step.
- That row is the maximum of row |bias| noise. Its block (iso1024 block 25) is the maximum of block `excess` noise
  (3.0e-4 M0d, 2.8e-4 stock).
- It has the same shape as L59.r2: a dominant-channel flip whose norm compensation shifts the whole row by more than one
  step (CLAIMED: no element dump of that row was retained; the shape fits share x step).
- **M0d-only rows of the same shape**, where stock is within 0 to 3 differing elements of the oracle:
  - L1.r0 iso1024 row 995 (bias −1.347, 3797 differing elements);
  - L1.r1 row 347 (+1.03);
  - L59.r5 row 908 (+0.98);
  - L2.r2 row 382 (+0.91).

  In these rows, M0d's order resolves a near-tie that stock's order does not (CLAIMED).

**Row `ulpmax` 49.**
- This is L1.r3 T5 row 1. **Both arms show 49**, and the dominant share is 0.018 (no peaked channel).
- Next is L2.r2 T16 row 5, at 47 in both arms.
- Rows with `ulpmax` above 10: M0d 294 and stock 154; 141 of them in both arms; 283 of M0d's 294 are mixed T rows.
- Cause (CLAIMED, no element dump retained): an element just above the significance cut (2^-8 of the row maximum) that
  is small through cancellation, either inside GEMM2 or across the routed experts' weighted sum. One intermediate step on
  a large contribution is then many of its own steps.

**Block `ulpmax` 6.**
- This is L59.r2 iso1024 block 11, at **6 in both arms**.
- The typical block `ulpmax` is 3: 586 / 672 blocks (M0d) and 551 / 672 (stock).
- So 2- to 3-step disagreements with the FP64 oracle are routine in both arms.

**Reading.**
- Multi-step output disagreements caused by single intermediate one-step flips are ordinary and shared with stock.
- The PREREG cause classes counted steps at the output only, which is why this instance classed REFUTES.

## 7. Does anything point at a defect in M0d?

**No.**

**The evidence against a defect:**
1. Stock is bit-equal to M0d on 4092 / 4096 of the row, including the dominant element. It fails the same gate with the
   same value to 1.1e-7.
2. Defect-free FP32 models of the oracle's own rounding points reproduce M0d's row on 4092 to 4094 / 4096.
3. The trigger is a near-tie at 1.24e-4 of a step.

**What this cannot exclude:**
- an M0d defect that does not show on this row;
- anything about the other 20 items beyond their retained statistics.

## 8. How sure, and what is not settled

**High confidence for the mechanism of this instance.** Every step of the chain is MEASURED on CPU, and the inputs are
proven by the bit-exact oracle reproduction.

**Not settled:**
1. **The kernels' own intermediate values** (h[1535], a[1535], y[401]) were not retained. "The kernels take the flip" is
   inferred from the 4092+ / 4096 output match (CLAIMED, strongly supported).
2. **The 2 to 4 elements** where M0d differs from the models and from stock: probably other near-ties that M0d's order
   resolves differently (CLAIMED).
3. **The `ulpmax` 47 to 49 rows and L31.r3 row 803:** the mechanism is inferred from statistics, without element dumps
   (CLAIMED).
4. **Generality:** one instance was traced.
5. **The input emulation** rests on PyTorch's CUDA kernel layout. It was verified only through this row's 4096 / 4096
   match.

## 9. Files (all new, under `l59r2/`)

| file | what |
|---|---|
| `row_facts.py` / `.json` | retained-row decomposition (no weights) |
| `philox.py` | CUDA RNG emulation (Philox4x32-10, known-answer checked) |
| `fetch_e81.py`, `fetch_e81.log`, `fetch_requests.jsonl` | the 28.3 MB real-slice read (no token in any file) |
| `trace_l59r2.py` / `.json` | input reconstruction, the 4096 / 4096 oracle match, the channel-401 trace |
| `trace_fp32.py` / `.json` | the FP32 accumulation models vs the M0d / stock rows |
| `h_tie.py` / `.json` | the GEMM1 near-ties and the lever on channel 401 |
| `noise_rows.py` / `.json` | where the row and block noise maxima come from, both arms |

**Weight values.** Three raw weight / scale values (one gain, one global scale, one dequantized weight) were removed from
two output JSONs after the run. Nothing else in them changed, and the scripts no longer write them. No other weight or
scale value is in any file.
