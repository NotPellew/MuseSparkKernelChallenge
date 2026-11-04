# R-S (Sol), Round 7 review

Written after `date -u`: 2026-11-03 09:43:30 UTC.

**M0c: CLEAN-WITH-RISKS. Single-H200 qualification batch: OK TO RUN. Blockers: none found.**

These are source/CPU review verdicts for the pinned release, not serving admission, runtime correctness, race freedom or a measured speedup. Full-depth output agreement with stock remains UNKNOWN. Keep the expected-clock rule fail-closed for this qualification run.

Scope: Round 7 against frozen `reviewed_r6/`, with the Round 5 floor checked separately. Read-only on the repository except this file; scratch work in `/tmp`. No Git commands, OKC, box/VM actions, installs, GPU execution, compiler launches or child agents. Kimi review outputs were not read. The existing builder receipts were inspected offline; fresh tests below were CPU-only with CUDA hidden and bytecode writes disabled. The report-only 8-GPU capture tooling was not independently qualified in this review.

## Blockers

None. The two R-S Round 6 blockers are fixed: the relaxed admission rule has been removed, and timing now authenticates the required serving-size inventory in both the stage and summary. The independent arithmetic reference also addresses the earlier shared-decoder counterexample.

## Kernel arithmetic and the limit of “exact write equivalence”

Locations below abbreviate `out_m0c/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py` as **module**. Stock paths are relative to `serving/sglang/python/sglang/`.

**Source check: the scale derivation is correct.** `module:497-513` decodes E2M1 at the BF16 exponent offset; scale expansion and multiplication in the WGS path restore the scale offset (`module:2370-2423`, including the PRMT/SC6 expansions, and the LUT initialization at `:2725-2733`). Thus the candidate accumulator is in true, block-scaled units times the claimed power of two. The epilogues use the complementary global multiplier (`:2208`, `:2232`). Stock's `srt/layers/quantization/marlin_utils_fp4.py:44-58` applies its global-scale exponent correction; `kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1533-1549` converts the FP32 accumulator to BF16 **before** multiplying the BF16 global scale. The inspected stock files are byte-identical to the retained base sources.

The verified arithmetic is:

- candidate `v = a * 2^-62`, stock accumulator `c = a * 2^-119`, so `v = c * 2^57`;
- stock's BF16 normal boundary maps to candidate `|v| = 2^-69`, or true `|a| = 2^-7`;
- stock's BF16 subnormal quantum maps to candidate `2^-76`, or true `2^-14`.

These are **CLAIMED source-derived relationships, independently checked**, not runtime measurements. `module:1953-1962` implements precisely that subnormal quantizer. Its selected small-value branch uses normal powers of two; every value capable of rounding to a nonzero result is normal in the candidate representation. Flushing vastly smaller operands cannot change the grid-rounded magnitude. `rintf` supplies nearest-even; signed zero is retained. The strict comparison at the normal boundary is correct, including the last subnormal tie rounding up to the normal minimum. The two new branches at `module:2214` and `:2243` retain the final BF16 global-scale product and existing activation boundaries. No lower-precision boundary, table fitted to test data, weight requantization or harness dependence was introduced by this delta.

**MEASURED fresh CPU:** exhaustively enumerated all **8,388,608 nonnegative FP32 stock accumulator encodings below the normal minimum (including positive zero)**, rescaled each exactly into candidate units, and compared the helper's arithmetic with stock's BF16 conversion rescaled back. **Zero bit mismatches.** This is a CPU scalar proof check, not execution of the CUDA helper. Negative values follow by sign symmetry; the fresh existing fixtures also check signed zeros and exact ties.

### Nonblocking finding N-R7-1: exactness is conditional on the accumulator, not the entire GEMM

Locations: `module:1955-1960`, `module:3852-3869`, `box/m0_box.py:577-588`, `tests/m0c_local_evidence.py:151-160`, `README.md:15-19`.

The helper reproduces write() when its input corresponds to the **same representable FP32 stock accumulator**. It does not reproduce every earlier FP32 rounding or underflow involved in producing that stock accumulator. Candidate accumulation retains low bits that stock's much smaller FP32 representation cannot retain. The independent reference intentionally models candidate arithmetic; it is not an independent implementation of Marlin's accumulation.

**MEASURED CPU counterexample**, true units and unit global scale:

```text
a = nextafter_float32(2^-15, +infinity)
  = 3.051758176297881e-05
M0c grid quantizer(a)                  = 2^-14 = 6.103515625e-05
BF16(FP32(a * 2^-119)) * 2^119         = +0
```

The FP32-at-stock-scale conversion first rounds to an exact BF16 tie, whereas direct grid rounding sees the value just above the tie. Negative inputs give the corresponding negative result/negative zero. **MEASURED:** testing the immediate FP32 neighbors and exact centers of every positive/negative subnormal-grid tie gave **256 differences among 768 inputs** between these two staged calculations. This is a deliberately concentrated boundary test, not an estimated disagreement rate on serving data. It does not contradict the exhaustive same-stock-accumulator result above.

The builder's A1 sweep compares the helper with `ref_stock_first`, which uses the same *direct-grid semantics*. The real-Marlin A2 construction deliberately makes partial sums exactly representable at stock's scale. Neither proves unconditional equality for this additional case. Accumulation order and earlier underflow can likewise affect final bits.

**Recommended follow-up:** narrow the documentation to “stock's output quantization grid, conditional on the accumulator”; retain the near-tie example as a permanent diagnostic fixture, and report direct-grid versus staged-FP32 results separately. Do not change either reference solely to force identity or relax the stock gates. This is not a blocker to the proposed batch: actual stock remains an independently executed comparator under the restored floor, and this batch is a qualification experiment. It does prevent treating the local proof as full serving output agreement.

**Other ranges:** NaN/Inf remain nonfinite through the helper; no useful NaN-payload equality is promised, and admission rejects nonfinite outputs/oracles. Arbitrarily huge FP32 helper inputs can overflow its BF16 conversion differently from a rescaled stock conversion. That range is outside a finite BF16-input, finite E2M1/E4M3, fixed-width GEMM's accumulator bound. **CLAIMED source-derived bound:** before global scale, candidate `|v| < 2^90` for the supported dimensions, safely below BF16 overflow. Global-scale overflow and nonfinite intermediates are not covered by an unconditional scalar equivalence claim; real checkpoint/runtime qualification remains necessary.

## Identity, generation and patch rules

**MEASURED fresh:** `tests/m0c_token_proof.py` passes. Removing the helper and exactly the two new CUDA branches restores M0b's CUDA text byte-for-byte; reverting the documented Python edits restores its entire module. No scheduler, synchronization, launch-order or packing delta is hidden in M0c.

**MEASURED retained receipts, not fresh compilation:**

- `preflight/compile_m0c_mrnd1_sc6.vs.compile_m0b_sc6.r7.preflight.log:18`: device code IDENTICAL;
- `preflight/compile_m0c_mrnd0_sc6.vs.compile_m0_sc6.r7.preflight.log:18`: device code IDENTICAL;
- `tests/out/build_matrix_r7/build_matrix.json` and `run.log`: **18 distinct successful builds**, with the intended variant/layout/Arm A defines;
- serving WGS preflight: **96 registers, zero spills**; the accepted non-PRMT fallback WARN records **8/28 spill stores/loads**, versus **4/24** for the cited M0b build. This is a fallback-layout cost, not evidence of serving-path spills.

**MEASURED fresh:** patch checker CLEAN: **222,037 bytes**, **4 files**, longest added line **367 characters**. Applying with `patch --forward --fuzz=0` to the retained base preimages in a new `/tmp` directory succeeded; all four results equal the overlay byte-for-byte. The three preimage Git blob hashes match the patch's `e6cf0dd`, `97b1474`, `f6d450a` identifiers. The live `serving/sglang` tree already carries older port edits, so it was not used as a pristine patch target.

I regenerated all three artifacts in memory, replacing only the generator's Git-backed base-file reader with those retained base files. **MEASURED:** every generated output, patch and manifest equals the shipped version, including the M0 and M0b modules. No generator output was written to the repo.

## Admission rule and independent reference

**The Round 5 floor is restored exactly.** `box/m0_box.py:974-978` derives the bit floor only from stock A/A minus the original margin; `:1235` gates on that value. The Round 6 `stock_bit_floor` function and its relaxation are absent. New exact/stock-scale/peer comparison fields are report-only. The original stock-distance, row, expert, per-configuration median, finite, zero and inventory gates remain. The pre-existing tiny-case exception remains explicitly labelled; it is not a new Round 7 relaxation.

The new `ref_*` graph at `box/m0_box.py:542-636` has its own E2M1 table/nibble handling, byte-based E4M3 decoder, integer BF16 rounding, floor-based tie handling and checkpoint global-scale reads. Inspection of imports and AST call sites found no calls to candidate `_dequant`, `_bf16`, `_stock_first`, `_reference` or other module arithmetic helpers. It uses the stock norm's effective gain rather than the candidate's transformed kernel weight. Common torch GEMM/elementary operations and operation order remain shared mathematical infrastructure, so this is independent decoding/boundary validation, not an independent tensor-library implementation.

The production path computes these references per block/case, records the semantic match at `:1014`, and **gates exact identity on every candidate case at `:1212-1214`**. Missing identities fail inventory; NaN, below-unity and above-unity shares fail. `bit_equal` now rejects wrong dtype, empty tensors and shape mismatches (`:501-506`). Cached references are confined to identical weights/offset/case inputs, independent of Arm A settings.

**MEASURED fresh CPU fixtures:** the original R-S decoder mutation fails for the stated reasons: independent-reference disagreement **and** the restored bit floor, both measured shares about **0.7998**. The visible M0c-semantic mutation also fails both checks. The original construction is correctly documented as output-invisible under M0c when stock's quantizer erases the corruption. The supplied no-subnormal metric fixture fails on its **0.89** stock share; the frozen Round 6 driver accepts that control. These checks test the actual verdict functions. They do not assert that the unchanged kernels contain those injected bugs.

**MEASURED by independently parsing the retained local evidence**, `tests/out/m0c_local_evidence.json`:

- all **120/120** cases record independent-reference identity with each module oracle;
- recalculating stock bounds from recorded distances/shares reproduces **116/116** gated passes;
- minimum bit margin **0.06636962890624998**;
- late scaled case: M0c-oracle/stock bit share **0.9931793212890625**, M0b-oracle/stock **0.873504638671875**;
- A2 crafted outputs: **65,536/65,536** M0c-epilogue/stock matches over the retained seeds.

These are retained sm_120 **stock-plus-model measurements**, not M0c WGS execution, H200 results or fresh GPU reproductions. The full H200 case set and prefill remain for the proposed batch.

## Clocks and Stage 1

The clock fixes are sound for this single-GPU batch. `ClockReader` anchors to applications SM clock, falling back to max (`box/m0_box.py:1572-1574`); the observed majority is diagnostic only. `clock_rule` requires each serving bucket exactly once and the prescribed clean-round count (`:1623-1645`). The stage validates recorded shapes again (`:1790`), and summary repeats the size/count checks (`:2185-2188`). The shared clean mask selects all arms and paired ratios together. Initialization failures and mid-run read exceptions produce INVALID/exit 3 and retain available evidence (`:1650`, `:1707`, and the timing loop/finalization).

**MEASURED fresh CPU:** the fixture suite rejects missing/duplicate/subset inventories, persistent off-clock readings and majority-low readings; both initialization and mid-run NVML failures return INVALID/exit 3. A clean inert stage over all required serving buckets returns REPORT. Summary rejects missing/duplicate buckets and insufficient clean rounds. These are driver/control tests with inert timing, not hardware-clock measurements.

**Clock trade-off recommendation: keep fail-closed for this batch.** The October flat-clock observation is recorded in `dev/kb/infra.md:402-406`: **MEASURED historical 1830 MHz**, despite applications/max **1980 MHz** and re-lock attempts. Uniform caps do not inherently invalidate interleaved paired ratios *on that capped host*. They do change the operating point, can change compute-versus-memory balance, and do not establish nominal-clock absolute timings or the same ranking at the target operating point. Preserve capped ratios as diagnostics, but do not automatically promote an observed modal clock into VALID-CAPPED qualification after seeing the data. A separately pre-registered capped-host ratio experiment would be reasonable later. The present rule can reject useful evidence conservatively; it cannot grant unsafe timing acceptance because of this cap.

**Stage 1 candidate-only prepare gating is safe for admission.** `box/m0_box.py:896-902` requires the candidate's three prepares, candidate forward inventory and successful extra builds. A failed control prepare cannot substitute for a candidate. Later timing/profile construction drops and reports control fallbacks, while candidate fallbacks abort (`:1520-1541`). Consequently a missing M0b control means the epilogue-cost pair is unavailable; do not infer that pair from another arm. One conservative detail: any control forward that does run must also be finite, so “report-only controls” does not mean control nonfiniteness is ignored. No false PASS follows from that stricter check.

## Residual risks and boundaries

1. The accumulator/tie limitation in N-R7-1 and ordinary accumulation-order differences remain; neither the helper proof nor the independent candidate reference establishes full-model token agreement.
2. M0c WGS has no execution, soak or performance evidence from this review. Static instruction growth is not a measured timing cost; keep the builder's performance estimate CLAIMED until the box pair runs.
3. Single-H200 synthetic qualification does not establish TP8/EP8 real-checkpoint, drafter, concurrent serving or full-depth agreement. Real reachability of the sensitive activation regime remains UNKNOWN.
4. Real-scale eligibility is sampled, not universal. Retained evidence shows stock preprocessing disagrees on crafted E4M3-subnormal block scales; oracle-only LUT/plain coverage cannot establish agreement with stock there. The accepted spill WARN remains a fallback cost.
5. Clock reads sample endpoints with a guard window and the P4 trace is report-only. Very short unsampled dips and capped-host rejection remain practical limitations. The summary validates generated shape records, not a separate reconstruction of the raw timing CSV.

## Verification receipts and identity

**MEASURED fresh CPU:**

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-judge/bin/python -I -B serving/m0_20261103/tests/box_fixtures_cpu.py
# 118/118 OK, exit 0; retained review log: /tmp/rs_r7_box_fixtures.log

PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv-judge/bin/python -I -B serving/m0_20261103/tests/m0c_token_proof.py
# M0C_TOKEN_PROOF OK, exit 0
```

`bash -n` passed both changed box shell scripts. Patch check, scratch application, generator identity, AST inspection, receipt recomputation and the scalar checks above also completed successfully. No retained compiler/GPU receipt was presented as a newly run measurement.

**MEASURED hashes:**

```text
MD5SUMS_ALL          101f50094a89de16087e3444f9ab7020   236/236 entries match
MD5SUMS_R6           c591709ea329db93d2bb08ab0f85c564   162/162 entries match
box/PINS.md5         da23ae0830af62cc403e8d931701ccf8    17/17 entries match
M0c module           cf8bebca0f0ba05462bff52e7be01e15
M0c patch            085e63c607f817b5d412fbd3e7787a0f
local evidence JSON  c15e638b9f4c45ccc813828daca7d3cf
```

The stock-floor and independent-reference changes support running the proposed batch; they do not reclassify any earlier failed batch as a pass.

### Minimal reproduction of N-R7-1 (CPU only)

```python
import torch

torch.set_flush_denormal(False)
a = torch.nextafter(torch.tensor([2.0 ** -15], dtype=torch.float32),
                    torch.tensor([float("inf")], dtype=torch.float32))
v = a * 2.0 ** -62
candidate = (torch.round(v * 2.0 ** 76) * 2.0 ** -76).double() * 2.0 ** 62
staged = (a.double() * 2.0 ** -119).float().bfloat16().float().double() * 2.0 ** 119
print(a.tolist(), candidate.tolist(), staged.tolist())
# MEASURED: [3.051758176297881e-05] [6.103515625e-05] [0.0]
```
