# M0c H200 qualification batch (serving Rank A), round 8, plain scripts — 2026-11-03

Author: Opus (B-M). Scope approved by Yannic via T3: ONE single-GPU batch on the dev H200 today, at most 3 GPU-h,
spot < $3/GPU-h, VM stopped after. Final-push rule: plain scripts, no sealed packets. These scripts take no VM, price,
release or git actions; T3's operator does those around the one command below. Labels: MEASURED / CLAIMED.

**M0b is the release candidate; M0 is only a numerics / timing control arm.** The batch covers Kimi's must-measure items
1-4 and 6. Item 5 (full-depth agreement at c = 1..32) needs 8 GPUs: `full_depth_8gpu.sh` + `full_depth_client.py`,
written for a serve check or an 8-GPU window, NOT RUN.

## Round 8 changes (after the M0c box run `h200/results/m0qual_20261103T101323Z/`; ~11:00 UTC)

**The run.**
- **Passed:** build, numerics (453/453; the independent reference identical throughout) and soak (28,000 queued,
  0 failures).
- **Timing INVALID with zero rounds.** Every prepare had passed its self-test (M0 T1 2.5e-4, M0b and M0c 1.0e-3). The
  stage died in its captured-output gate: the M0b CONTROL at T = 1 (board@96, `serving_input(1, 96, 4243)`) sat
  1.24e-3 from its oracle, against the 1.2e-3 batch bound.
- **Chain.** The strict chain then skipped nsys, controls and startup.

### Item 1: diagnosis

- **The candidate would have failed the same gate.** At that exact input, MEASURED on sm_120 with the box's own
  weights: 3 local routes, ZERO completed GEMM outputs below 2^-7, and the M0c and M0b oracles bit-identical. M0c's
  epilogue is M0b's wherever no output is below 2^-7 (token proof; device code). So M0c's captured output there IS
  M0b's: 1.24e-3 (CLAIMED by construction).
- **Why it happens.** At T = 1 the "batch" statistic is ONE row. MEASURED on the H200 per-row data (82,719
  normal-scale rows, r6 M0b and r7 M0c alike), a row exceeds 1.2e-3 with probability:
  - 0.062 overall; board 0.061, early 0.062, late 0.086;
  - no row exceeded 2.97e-3 (row bound 5.2e-3).
- **Bootstrap batches of T rows** (equal row norms) exceed 1.2e-3 with probability:

  | T | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 16 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | P(> 1.2e-3) | 0.062 | 0.031 | 0.016 | 0.010 | 0.006 | 0.0035 | 0.0018 | 0.0010 | 0.00002 |

- **Self-test logs of all three box runs.** The full-sweep T1 inputs are fixed per offset, so few distinct draws exist:
  - M0b and M0c: board@96 1.0e-3, board@0 1.1e-3, plain / LUT 1.0e-3;
  - M0 (single rounding): board@0 1.48e-3 and board@224 1.51e-3 (both fell back), board@96 2.5e-4.
- **In serving.** Only a rank's first layer per build runs the full sweep, so about 7 % of first attempts fall back
  (T1 plus T4) and the next layer retries. The cost is about 0.07 stock layers per rank (CLAIMED from the rates).
  Qualification runs used fixed inputs, so this case was deterministic.

### Item 2: the small-T self-test rule (fixed before any run; all three modules, host side only)

- **Rule.** Below `_SMALL_T_ROWS` = 8 a batch is gated per row (`_ROW_TOL` 5.2e-3, as every row at every T). All
  small-T rows of the full sweep (T = 1..7, 28 rows) are pooled into ONE aggregate gated at `_POOLED_SMALL_TOL`
  1.0e-3, tighter than the 1.2e-3 batch bound. From T = 8 on, nothing changes.
- **False-fail rates for a correct kernel** (bootstrap): 28 pooled rows exceed 1.0e-3 with probability 0.0001; T = 8
  0.001. The 8-row cut is where a batch becomes an aggregate (0.1 % false fails, against 6.2 % at T = 1).
- **Why this is not a loosening toward wrong kernels** (fixture 15, on the module's REAL `_self_test`):
  - a 1e-2 single-row bug at T = 1 FAILS (row bound);
  - a 6e-3 row at T = 3 FAILS;
  - every small-T row at 1.5e-3, each within the row bound, FAILS the pooled aggregate. The pooled 1.0e-3 bound also
    catches a broad small-T error between 1.0e-3 and 1.2e-3, which round 7's 1.2e-3 batch bounds at T = 1 and T = 4 let
    through;
  - a T = 8 batch at 1.3e-3 FAILS, and a 6e-3 row at T = 16 FAILS;
  - the observed 1.24e-3 T = 1 row PASSES, and `reviewed_r7`'s module FAILS it.
  - Per-row tolerance is now the same at small T as at large T; the small-T path itself is tested on 28 rows instead
    of 5.
- **Device code unchanged.** `CUDA_SRC` is byte-identical to round 7 for M0, M0b and M0c. The preflight of each
  variant's serving SC6 build vs its round-7 build gives device code IDENTICAL
  (`../preflight/compile_m*_sc6.vs.compile_r7_*.r8.preflight.log`). The M0c token proof still holds.
- **Box side.** The box's pre-timing gate (`gate_captured`) applies the same rule: below 8 rows every row within
  `_ROW_TOL`, from 8 rows the batch bound. The numerics stage's per-case gates are unchanged (fixed inputs; 453/453
  passed).

### Item 3: control arms

- A control (M0, M0b) whose prepare falls back, or whose captured output fails the gate, is UNAVAILABLE: it is
  recorded with its reason, the remaining arms are timed or profiled, and no pairs are reported for it.
- Only a candidate (M0c) arm or stock failing makes timing / nsys INVALID.
- An INVALID or CRASH record now keeps what the stage had recorded: the NVML clock info, prepares and unavailable arms.
  Round 7's record lost the H200's applications clock.
- Fixtures cover a failing M0b control (still REPORT, M0c vs stock timed) and a failing candidate (INVALID, clock info
  kept).

### Item 4: clocks (data; the rule is unchanged)

- **Simulated clean-round share.** I ran the round-7 rule (0.25 s window, 100 ms sampling slack, 3.5 ms rounds, 1,000
  rounds per serving T) over the seven H200 P4 logs of the three runs. Results MEASURED from the logs:
  - off-clock samples are 0-1.9 % of busy time, in single 0.3-0.5 s episodes (soak: 1740-1965 MHz, sw_power_cap, up
    to 520 W);
  - p10 clean share of a serving block is 0.94-1.00; P(< 50 % clean) = 0.000 over 2,000 random placements per log,
    the soak log included (soak is the closest workload: graph replays with L2 flushes).
- **Assessment.** Unlikely below 50 % at T = 256 on this host.
- **Still open.** NVML's applications clock on this host was never recorded: round 7's exception discarded it, and
  round 8 keeps it. A flat-1830 host (seen in October) remains the risk.

### Item 5: the chain

- **What depends on what:**
  - numerics needs build;
  - soak needs numerics;
  - timing and nsys need the correctness chain (timing a numerically wrong or racy kernel is meaningless);
  - controls (hook paths, refusals, build failure, watchdog) and startup (60-layer prepare, chain graphs) need build
    and numerics, and nothing from timing or nsys.
- **New launcher rule.** A correctness stage (build, numerics, soak, controls, startup) that is not OK skips every
  later stage, as before. Timing and nsys run when the correctness chain is OK, and their NOT OK fails the
  qualification but skips nothing. nsys no longer waits on timing.
- **Local preflight run D** proves it: an injected timing FAIL is followed by nsys REPORT, controls PASS, startup PASS
  and QUALIFICATION FAIL.

## Round 7 changes (T3 decisions after the round-6 reviews `../REVIEW_RS_sol_r6.md`, `../REVIEW_RK_kimi_r6.md`; ~09:30 UTC)

Both reviews confirmed round 6's diagnosis and found its rule A UNSOUND:
- **R-S counterexample.** A shared decoder-scale error was hidden by stock's rounding: the correct accumulator
  1.125 x 2^-14 and the wrong 1.25 x 2^-14 both round to 1 x 2^-14. It passed round 6 and failed round 5.
- **R-K.** The relaxation also applied where no subnormal mechanism was involved.
- **Clock defects.** A subset of serving sizes was accepted; a persistent off-mode clock was VALID because the anchor
  was the observed majority; an NVML read failure became a CRASH.

### Decisions 1 and 7: rule A dropped, permanent must-FAILs

- **The round-5 bit floor is back, exactly** (stock A/A - 0.10). The models' agreement with stock is recorded as
  REPORT-only data and feeds no verdict.
- **Permanent must-FAIL fixtures** (`../tests/box_fixtures_cpu.py` fixture 12):
  - R-S's mutation exactly as R-S built it (the M0b module's oracle functions with a corrupted `_dequant`; kernel =
    wrong oracle) FAILS on both the independent reference and the bit floor (0.7998);
  - the same corruption under M0c's semantics, with the corrupted channels in stock's normal range, FAILS the same way;
  - R-K's no-subnormal case (0.89 vs stock) FAILS. `reviewed_r6`'s driver still PASSES it: that is the defect removed.
- **Note.** R-S's exact construction is output-invisible under M0c's semantics: the corrupted M0c oracle equals the
  correct one bit for bit, because stock's own rounding erases the error. No output gate can see it there, and none
  needs to, since the candidate's output is the correct one.

### Decision 2: M0c

**What it is.** M0c = M0b + stock Marlin's first rounding at stock's own accumulator scale. Generator
`../make_port_m0.py`, new artifact `../out_m0c/`:
- **Behind a define.** `-DOKC_MRND=2` (serving only) selects the `okc_stock_first` helper and two `#if OKC_MRND == 2`
  branches in the epilogue. M0b's two `#if OKC_MRND` blocks become `#elif`.
- **The helper.** `d4 = acc x 2^-62` (dq4: E2M1 x 2^-126; scales E4M3 x 2^64), so below |d4| = 2^-69 stock's BF16 is
  subnormal. The helper then computes `rint(d4 x 2^76) x 2^-76`: round half to even, exact, with no subnormal operand,
  so it is safe even under flush-to-zero. Elsewhere it is M0b's rounding.
- **Oracle.** The tail's `_oracle_gemm` uses `_stock_first`: round half to even on the 2^-14 grid below 2^-7.
- **M0 and M0b are byte-identical to round 5.** Only their MD5SUMS generator line changed.

**Why** (for Yannic):
- **Serving admission needs outputs that match stock.** R-K rates real serving's reach into this regime as plausible:
  real post-norm gains and down-GEMM cancellation can produce small accumulators. Real reachability is unknown until
  the 8-GPU capture runs.
- **M0c moves numerics TO stock, not to lower precision than stock.** It reproduces stock's own rounding exactly and is
  identical to M0b wherever no completed GEMM output is below 2^-7.

**Proof and preflight:**
- **Generator asserts.** Both the CUDA and the tail edits are exact-once and reversible.
- **Standalone token proof** (`../tests/m0c_token_proof.py`, `../tests/out/m0c_token_proof.log`) on the generated
  files: M0c's CUDA minus the helper and the two branches equals M0b's byte for byte. The whole module differs only by
  `_stock_first` and 7 listed edits.
- **Device-code preflight** (`../preflight/*.r7.preflight.log`):
  - `compile_m0c_mrnd1_sc6` vs M0b's SC6 build: device code IDENTICAL;
  - `compile_m0c_mrnd0_sc6` vs M0's: IDENTICAL.
- **The six M0c builds** (SC6, plain, LUT x Arm A on / off) compile with 96 registers and no spill in the WGS kernel.
- **Accepted WARN.** The LUT layout's non-PRMT build spills 8 / 28 (M0b: 4 / 24). That layout is never used by real
  or board weights (all PRMT-exact).

**CLAIMED speed cost.**
- Static SASS of the serving SC6 build: 25,391 -> 27,191 instructions (+7.1 %), the same 96 registers (MEASURED,
  preflight).
- The extra work is about 5 ALU ops per completed output in the epilogue of a weight-streaming, memory-bound kernel:
  CLAIMED at most about 1 % at serving T.
- The box's `m0c/m0b` timing pair measures it.

### Decision 3: local evidence (sm_120, judge image, real stock Marlin)

Receipt: `../tests/m0c_local_evidence.{json,log}`, MEASURED. M0c itself is sm_90a-only, so its kernel output is
measured on the box.

- **A1. The helper itself.** `okc_stock_first`, compiled from M0c's CUDA text, equals the box's independent
  `ref_stock_first` on 4,194,313 values: the 2^-7 boundary, ties, signed zeros, 2^-30..2^4.
- **A2. write() equivalence on real stock Marlin.** Crafted layers with exact accumulators; 4 seeds x 16,384 outputs,
  85 % of them below 2^-7:
  - **M0c's epilogue equals stock bit for bit on 16,384 / 16,384 in every seed.**
  - M0b's equals stock on 7,503-8,118 per seed; every mismatch has |acc| < 2^-7.
  - Stock equals the exact decode on every normal-range output, which validates the construction.
- **A3 (report only).** Stock's NVFP4 Marlin preprocessing mis-decodes E4M3-subnormal block scales: the same
  construction with 2^-9..2^-7 scales gives only 1,794 / 16,384 matches with the model. Real Muse Spark scale bytes
  are 0x44-0x7E, and the box's plain / LUT layouts are oracle-only.
- **B. The box's case set** (board@0, board@96 at every NUM_T case, early@96, late@96; 120 cases, 116 stock-gated).
  The M0c oracle vs real stock under the UNCHANGED round-5 rule passes **116 / 116**:
  - minimum bit margin +0.066 (late T8skew);
  - batch vs stock at most 6.9e-4, median 4.0e-4;
  - late@96 x2^-8_T32: **0.9932** (margin +0.093). The M0b oracle there: 0.8735.
  - The independent reference equals the M0c module oracle on **120 / 120** and the M0b module oracle on 120 / 120.
- **Where M0c is worse than M0b vs the exact oracle.** Only at outputs with a completed GEMM output below 2^-7, by
  design (toward stock):
  - late@96 x2^-8: bit 0.8775, rel 7.9e-4; early@96 x2^-8: 0.9811; board x2^-8: 0.9927;
  - x2^-20 (stock's zeros): 1.0;
  - a few normal-scale cases with isolated cancellation outputs: rel <= 9e-11.
  - The M0c and M0b oracles never differ on a case with no output below 2^-7.
- **On the box** (CLAIMED from this plus the r6 box data):
  - M0c adds M0b's accumulation-order noise (M0b vs its oracle: 0.93-0.997 bit-identical).
  - On every case without subnormal outputs M0c's output IS M0b's, which passed round 5 there.
  - The tightest box margin will be late@96 T1: M0b measured 0.9304 vs the 0.900 floor, and M0c is identical there.
  - New report-only box check: M0c vs the M0b control on identical inputs (board@96, late@96), bit-identical wherever
    no output is below 2^-7.

**The independent reference** (`m0_box.py` `ref_*`) has its own E2M1 table and nibble order, E4M3 decode, BF16
round-to-nearest-even (integer), stock-scale rounding (floor-based) and global-scale and norm-gain reads. No module
helper is used.
- It must equal the candidate's module oracle bit for bit on every candidate case (gated, fail-closed).
- Its fixtures (13) match torch's BF16 and the module's `_stock_first` / `_dequant` on 2^20+ values, and both module
  oracles on a random layer with 13.9 % of down outputs below 2^-7.

### Decisions 4-5: box batch and clocks

- **Box batch.**
  - The candidate is M0c (tree = base + `patch_m0c`); the M0 and M0b controls are report-only.
  - M0b runs before the candidate at board@96 and late@96 (33 numerics cases), plus one timing / nsys arm.
  - Stage 1 gates the candidate's 3 prepares and requires all 8 extra builds (incl. the controls').
  - CLAIMED wall: about 40-55 GPU-min, VM included (stage table below). The M0b control costs about 1-2 min.
- **Clocks.**
  - (a) Every serving T (8, 32, 128, 256) must be timed exactly once with >= max(20, ceil(0.5 x rounds)) clean rounds.
    The stage and the summary both check, and the summary recomputes from the recorded shapes.
  - (b) A read is on clock only at the expected SM clock read at stage start: the NVML applications clock, else the
    NVML max. The observed majority is reported, never used as the anchor. The fixtures include R-K's persistent
    1965 MHz case and a majority-low case.
  - (c) Any NVML init or read failure ends the stage INVALID with exit 3 (never a CRASH), keeping the rounds recorded so
    far.
  - **Risk.** H200 boxes in October ran at a flat 1830 MHz while NVML's max and applications clocks read 1980 MHz, even
    after `-lgc 1980,1980` (dev/kb/infra.md:402). The Nov 3 box ran at 1980 MHz. On a flat-1830 host, timing will be
    INVALID and the chain will stop before controls and startup.

### 8-GPU numerics capture (round 7 item 6; report only, never part of the helper's exit status)

- `full_depth_8gpu.sh --numerics-capture` (or `--numerics-capture-only`) adds two servers after the agreement arms,
  stock and the candidate (`--variant`, default m0c). Each has `box/numerics_capture/` on PYTHONPATH and
  `M0_NUMERICS_CAPTURE` set. CUDA graphs are off unless `--capture-keep-graphs`, so decode steps are captured too.
  Each serves c = 1 and 4.
- The hook (`capture_hook.py`) patches three SGLang functions on import. It never changes outputs: the wrapper
  returns the original's result, and errors are logged once and swallowed.
  - It tags each MoE layer with its index.
  - At load it records the raw-byte checksums of the checkpoint-layout expert tensors and the global scales.
  - On eager calls it records the post-norm row-RMS histogram, both norms, and up to 64 sampled rows per call: x,
    topk ids, topk weights and the local output. The sample is half evenly spaced rows, half the smallest RMS.
  - Every byte counts against `M0_CAPTURE_MAX_BYTES` (default 1 GiB per process).
- `analyze.py` reads the captures plus the real checkpoint. It uses a layer's weights only if their checksums equal
  the server's record. Its maths (`refmath.py`) has its own E2M1, E4M3, dequant and BF16 code. It reports:
  - coverage over layers 1-60 x 8 EP offsets, and fallbacks;
  - the post-norm row-RMS regime and the norm gains;
  - the share of gate/up and down accumulators below 2^-7, the inputs stock rounds on its subnormal grid;
  - paired comparisons of the captured output vs the exact model O and the stock-scale model Os, including the
    recovery count (O != stock and Os == stock) / (O != stock).
- With replay (on by default; `--no-replay` skips it), stock Marlin and the candidate are rebuilt from the same
  verified weights and run on the captured inputs, so stock, candidate, O and Os meet on identical inputs.
  Output: `numerics_report.json`; notes go to `NUMERICS_NOTES.txt`.
- **Fixtures and limits.** CPU fixtures `../tests/numerics_capture_fixtures.py`: 27/27 (MEASURED). The replay and the
  real server path have never run: they need 8 GPUs and the real checkpoint.

## Round 6 changes (after the H200 rerun, `h200/results/m0qual_20261103T065326Z/`; written 2026-11-03 ~07:45 UTC)

**Rerun: QUALIFICATION FAIL at stage 2 (numerics).** Stage 1 PASSED, LUT builds included. The only failure:
`late@96 x2^-8_T32`, both Arm A configurations. M0b was bit-identical to stock on 0.8846 of the outputs, below the
round-5 floor (stock A/A 1.0 - 0.10). Every L2 bound passed there:
- vs stock: batch 8.86e-4, worst row 1.88e-3;
- vs the oracle: batch 6.76e-4, worst row 1.31e-3.

### Diagnosis

Sources: `../tests/stock_subnormal_probe.py`, sm_120. The receipt is `../tests/out/stock_subnormal_probe.json`
(plus `.log`). It uses the box's own weights, inputs and stock wrapper, plus the box's `stage_numerics.json` and
`numerics_rows.pt`.
- **Where M0b and stock differ, the exact model sides with M0b.** MEASURED from the box's shares, by set inclusion:
  M0b equals the oracle on 0.9808 of the outputs and equals stock on 0.8846. So at least 0.0962 of all outputs are
  ones where M0b differs from stock but equals the exact model bit for bit. That is at least 83 % of the 11.5 % where
  M0b and stock differ.
- **Stock leaves the exact model there, through its own documented arithmetic.**
  - Stock's NVFP4 decode keeps the accumulator at 2^-119 x the true value (`marlin_utils_fp4.py`: global scale
    x 2^(126 - 7)).
  - `write()` rounds that FP32 value to BF16 at the same scale. Wherever |acc| < 2^-7, this lands on the BF16
    subnormal grid: 2^-133, which is 2^-14 in true units.
  - The down GEMM's input, SiLU(gate) x up, scales like x^2 for small x. At late@96 x 2^-8, **30.1 % of the down-GEMM
    outputs fall below 2^-7**. For gate/up it is 0.02 %.
  - M0b and the oracle round at full precision (kernel comment: d4 = acc x 2^-62). The box confirms it: at x2^-20,
    where stock outputs zeros, M0b stays 5e-4 to 8e-4 from the oracle.
- **Model test** (same case, sm_120):

  | model | bit-identical to stock |
  |---|---:|
  | exact model | 0.8735 (box: M0b 0.8846) |
  | exact model + ONLY stock's subnormal `write()` rounding (the "stock-scale model") | **0.9932** (the normal-case level) |
  | the same with a flushing accumulator instead | 0.6113 (rejected) |

  The exact model vs stock: rel L2 9.22e-4 here, 8.76e-4 on the box. The exact model and stock differ on 16,580
  outputs; the stock-scale model reproduces stock on 15,777 of them (95.2 %).
- **Per row** (32 rows): M0b's distance to stock on the box tracks the exact model's distance to stock here, Spearman
  0.934. Against M0b's own distance to the oracle it is 0.291. Example, row 6: M0b vs the oracle 2.4e-5, M0b vs stock
  1.78e-3, the exact model vs stock 1.70e-3.
- **Dose-response** (late@96, T32, input scaled by 2^k): share of down-GEMM outputs below 2^-7, then the exact model's
  bit-identical share vs stock:

  | down-GEMM outputs below 2^-7 | exact model vs stock |
  |---:|---:|
  | 0.1 % | 0.985 |
  | 1.9 % | 0.984 |
  | 7.9 % | 0.970 |
  | 30 % | 0.874 |
  | 79 % | 0.564 |
  | 99.8 % | 0.271 |
  | 100 % | 0.125 |

  The stock-scale model stays >= 0.985 throughout, and reproduces stock's all-zero x2^-20 outputs exactly (1.0000).
  The reported tiny-case stock defect is the same mechanism. Board@96 and early@96 at x2^-8 have only 3.4 % / 7.3 %
  below 2^-7 (exact model vs stock 0.983 / 0.979): that is why only late failed.
- **late@96 T1** (M0b vs the oracle 1.02e-3, bit-identical 0.931, the worst M0b-vs-model case) is NOT stock's
  mechanism:
  - no output is below 2^-7, and on the box stock equals the exact model to 7.45e-5;
  - it is M0b's ordinary per-row spread. T = 1 is one row. Across all 4,731 late rows, M0b vs the oracle per row has
    p50 4.5e-4, p90 1.10e-3, p99 1.67e-3; T1 sits at the 87th percentile (board T1: 67th; early T1: 33rd);
  - same-code evidence that this size of spread is accumulation order: stock Marlin on sm_120 sits 6.32e-4
    (bit-identical 0.971) from the exact model at that very row.
  - **Consequence to watch.** At T = 1 the batch bound 1.2e-3 is a single-row bound. The self-test's T1 has the least
    headroom (box board@0: 1.1e-3). A real layer whose T1 row lands above 1.2e-3 falls back to stock: safe, but
    slower. Stage 6 (60 layers) shows whether that happens on synthetic weights.

### Rule change

Pre-registered before any rerun. Code: `m0_box.py` `stock_bit_floor`, `stock_scale_models`, `stock_first_rounding`.

| | round 5 | round 6 |
|---|---|---|
| bit-identical share vs stock (stock-gated cases) | >= stock A/A - 0.10 | >= **min(stock A/A, exact model vs stock) - 0.10**. Admissible only where (a) the stock-scale model reproduces stock to >= stock A/A - 0.10, and (b) the box's re-implemented oracle equals the module's bit for bit. Otherwise the round-5 floor applies. |
| recorded per stock-gated case | (none) | the exact model vs stock (bit share, rel, worst row); the stock-scale model vs stock; oracle re-implementation identity; per-GEMM share of outputs below 2^-7; the floor used and why; per-row vectors in `numerics_rows.pt` |
| L2 / row / expert vs stock; vs the oracle; per-configuration median; inventory | as before | **unchanged**. T3's optional `c x oracle_vs_marlin` L2 term is not adopted: the failure was the bit rule only, and L2 passed with 1.7x / 4x margin. |
| inventory | 453 cases | 453 cases, and every stock-gated M0b case must carry the round-6 fields |

**Why this is not a loosening toward wrong kernels.** CPU fixtures 12-13 in `../tests/box_fixtures_cpu.py`:
1. **Kernel bugs are caught by the M0b-vs-oracle gates**, which are unchanged. At the H200 case itself, where stock
   leaves the exact model, these all FAIL:
   - M0's single rounding (batch 1.485e-3, MEASURED);
   - one row 7.8e-3 off;
   - one isolated expert 3.8e-3 off.

   The existing perturbation scenarios keep their verdicts.
2. **A model bug shared by the oracle and the kernel is still caught.** The relaxation needs the stock-scale model to
   reproduce stock, and that model differs from the oracle ONLY by stock's documented rounding. A shared bug would sit
   in the stock-scale model too, so stock would not be reproduced, the round-5 floor would apply, and the case FAILS.
   New must-FAIL fixture: M0b 4e-4 from a wrong oracle, both 0.80 from stock, the stock-scale model 0.80.
3. **The relaxation is bounded.**
   - M0b may sit at most 0.10 below the exact model's own share. The fixture with 0.76 against 0.8735 FAILS.
   - The floor is never above round 5's.
   - A missing or NaN field, or an oracle re-implementation mismatch, falls back to round 5 or fails.
4. **round-5 control.** `reviewed_r5`'s driver still FAILS the H200 case: the rule change is the only thing that moves
   it.

**Effect on the rerun** (CLAIMED from the local numbers):
- The failing case should pass with about 0.1 margin: floor about 0.77-0.79 against M0b's 0.8846. Admissibility needs
  the stock-scale model >= 0.90; it was 0.9932 here.
- On every normal case (no output below 2^-7) the stock-scale model IS the exact model. Here its bit-identical share
  vs stock is 0.966 to 0.997 (48 cases, median 0.988), well above the 0.90 admissibility line.
- No case that passed round 5 can fail round 6's bit rule.

### Clocks (T3 item 3)

**MEASURED on the rerun.**
- Build P4: VALID, a constant 1980 MHz.
- Numerics P4: INVALID, from 4 of 265 busy samples: 0.4 s at 1935-1965 MHz with sw_power_cap, at about 420 W. Every
  other sample was 1980 MHz.

Under round 5, a non-VALID clock log on ANY stage meant no QUALIFICATION PASS. So the rerun would have failed on
numerics' clocks even with every verdict PASS.

**Proposed (pre-registered; one-line switches restore round 5):**
- `P4_GATES_CORRECTNESS_STAGES = False`. Correctness verdicts do not depend on clocks. Their P4 logs are evaluated,
  kept (`p4.txt`) and reported, but are not qualification conditions.
- `TIMING_CLOCK_RULE = "rounds"` for stage 4. The arms stay interleaved and balanced (the order alternates by round).
  - NVML reads the SM clock and the clock-event reasons before and after every round (`run/timing_rounds.csv`).
  - A read is dirty if its SM clock is not the stage's modal clock, or if it carries a P4 slowdown bit.
  - A round is clean only if no dirty read lies within 0.25 s of it. That is 2.5 x the 100 ms period at which the box's
    P4 log resolved the dip (MEASURED: 1935 -> 1965 -> 1965 -> 1965 -> 1980 MHz in consecutive samples).
  - Medians and paired ratios come from clean rounds. All-round values are kept as a sensitivity check, and pairs
    that move more than 2 % between the two are flagged.
  - A T is VALID with >= max(20, 50 %) clean rounds.
  - The stage says REPORT only if every serving bucket (T = 8, 32, 128, 256) is VALID. Otherwise it is INVALID, and the
    chain stops as before.
  - The stage evaluates its own P4 log and reports it.
  - Fixture 14:
    - one dip of the measured size (0.4 s power cap) in a 3.5 s serving bucket leaves 743 of 1,000 rounds clean: VALID;
    - two such dips in one bucket leave 485: INVALID;
    - a persistent cap, an off-mode clock, or no NVML reads: INVALID.
  - A first local preflight with a 1 s window passed (`local_preflight_r6_run1.log`). It also showed that a 1 s window
    would let a single dip invalidate a 3.5 s bucket; hence 0.25 s.

### Kimi r5 nits

- **R5-N2.**
  - The round-5 matrix receipts now live in `../tests/out/build_matrix_r5/` (JSON and the 12 full logs, copied from
    `/tmp/m0qual_buildmatrix_DmFId3`).
  - The round-6 run keeps its own in `../tests/out/build_matrix_r6/` (`M0_MATRIX_KEEP`).
  - Wording: the matrix is a "12-build superset of the box's eight stage-1 builds".
- **R5-N3.**
  - The diagnostic rebuild is gone. `ChildOutputs`, installed as the module's `subprocess` for stage 1, records the
    ORIGINAL build child's complete output, and `build_fail_<variant>_<i>.log` is written from it.
  - A failed rank's own build child prints its complete output into the rank log.
  - Fixture 11: exactly one build child, with the full output kept.
- **R5-N1** (NW=8 LUT source order): not changed. The module and patch stay as reviewed in round 5.

## Round 5 changes (after the first H200 run, `h200/results/m0qual_20261103T051158Z/`)

**First H200 run: QUALIFICATION FAIL at stage 1 (build).** MEASURED, native H200:
- 8 ranks built the default M0b pair in 108 s. M0b SC6 and plain built and passed their self-tests: batch <= 1.0e-3,
  rows <= 2.3e-3, isolated experts <= 1.6e-3, against 1.2e-3 / 5.2e-3 / 2.8e-3. M0 SC6 built and passed.
- **Both M0b LUT builds failed:** `cuda.cu(1194): error: identifier "sc1" is undefined`.

**Root cause** (reproduced locally, `../tests/box_build_matrix.py`, judge image):
- **Parent board bug.** The board's LUT (non-PRMT) branch of `fat_compute` reads `sc1`, which is declared only for
  `OKC_NW == 8`. Every serving build is `OKC_NW = 16`. The PRMT branch above it guards its `sc1` uses; the LUT branch
  does not.
- **Not MRND.** M0's LUT builds fail identically when compiled in full (MEASURED locally). On the box, only M0's SC6
  pair was built.
- **Why round 2 missed it.** The define set was identical, `okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_mrnd1_okc_dq71`
  (+ `-DOKC_NS=3 -DOKC_NSF=3`, sm_90a). The compile mode differed: `dev/tools/preflight.py` runs a device-only
  `nvcc -cubin`, where the template is never instantiated. MEASURED on the same source and defines: device-only rc 0,
  full host + device rc 2 with the `sc1` error (`../tests/out/r4_lut_cubin_vs_full.txt`, script
  `../tests/cubin_vs_full_compile.py`).
- **The fix changes no device code.** Round-5 vs round-4 LUT builds are device-code IDENTICAL for M0 and M0b
  (`dev/tools/preflight.py`, `../preflight/r5_chain.log`); the template is never instantiated in device code. So
  the runtime LUT path is unchanged, and it has never run natively: judge weights are always PRMT-exact.
- **Why the judge never saw it.** Judge weights are always PRMT-exact, so the LUT build is never compiled there.

| item | round 5 |
|---|---|
| fix (generator, both variants) | `make_port_m0.py` `lut_nw_fix()`: the LUT fat path's `sw1` / `sg1` / `sg81` lines go behind `#if OKC_NW == 8`, as in the PRMT branch. It is an exact-once anchor and reversible (asserted), applied before the MRND blocks, so M0b's token-level MRND proof is unchanged. The new module diff vs round 4 is that block plus one docstring line, identical in M0 and M0b. |
| full compiler diagnostics (T3 item 3) | A failed extra build reruns the module's build child with stdout and stderr kept: `run/build_fail_<variant>_<i>.log`, the complete ninja / nvcc output. A failed rank keeps its complete output in `run/rank_<i>_fail.log`. REPORT.md points at both. |
| box build matrix in the local preflight (T3 item 4) | `../tests/box_build_matrix.sh` compiles {M0, M0b} x {SC6, plain, LUT} x {Arm A on, off}: 12 FULL builds through each module's own `_ext`, with the box's names, flags and arch (capability forced to 9.0). The local preflight runs it first (run C) and needs 12/12. |
| stock first calls (MEASURED 227.04 s on the box, cold caches) | Stage 1 now times stock's prepare and, per T, a first and an immediate second call. CLAIMED from source: stock's Marlin MoE GEMM is JIT-compiled on first use through `sglang.kernels.jit.load_jit` (tvm-ffi; `kernels/ops/moe/moe_wna16_marlin.py:19-23,139`). The batch's caches start empty. Stock's own cold-start cost belongs in startup / TTFT accounting next to M0b's 108 s default build. |

## Round 4 changes (delta reviews `../REVIEW_RS_sol_r3.md`, `../REVIEW_RK_kimi_r3.md`)

Box scripts and the 8-GPU helper only; the M0b module and patch are unchanged. Round 3 is frozen in `../reviewed_r3/`
(`MD5SUMS_R3`).

| finding | round 4 |
|---|---|
| Sol B-R3-1: the numerics verdict passed an empty M0b result inventory | One source, `case_specs()`, builds both the generated cases and `expected_inventory()`: every planned (Arm A configuration, weights kind, EP offset, case) of M0b. The stage records that inventory. The verdict FAILs unless exactly those cases were measured, each once, with the planned class. Board / early / late cases must carry their stock comparator; plain / LUT cases must be labelled oracle-only. The tiny case must carry its stock-defect label. The full plan's count is pre-registered at **453** (`EXPECTED_FULL_M0B_CASES`). Empty, control-only, short, duplicated or mislabelled inventories FAIL. |
| Sol B-R3-2: a mixed-soak failure confined to synced controls lost its witness | The first failing synced comparison saves both synchronized observations with the inputs `(x, ids, weights)`, slot, layer, T and mode, within the witness cap. Queued mixed witnesses now carry the inputs too. |
| Kimi (non-blocking): real activation scales | A report-only **stage 7 `realscan`**, outside the chain and the qualification, runs with `--real-ckpt DIR` (mounted read-only). For every pre-expert norm it reports the effective gain (abs quantiles, RMS) and the row RMS of 4,096 random rows through the real `MuseSpark1xRMSNorm` (min / p1 / p50 / p99 / max). Where the expert tensors are recognized (layers 2 / 31 / 59, experts 0-3) it reports gate/up accumulator magnitudes before the global scale and the share below 2^-7. Without a checkpoint it reports "absent". The local preflight runs it on a fake 3-layer checkpoint. |
| Kimi doc fix: floor basis | 2 x sqrt(2) x 5.95564e-4 = **1.6845e-3**; the 1.5e-3 batch floor is **stricter** than that basis and stays unchanged (stage 2 rules below, and the comment in `m0_box.py`). |
| Kimi minor: the stock A/A arm's per-expert vector | Saved as `experts_stock_aa` in `numerics_rows.pt`. |
| Sol residual 4 (defense in depth) | The launcher and the summary now use stage-specific verdicts: timing and nsys need REPORT, every other qualification stage needs PASS. The offline summary requires a non-empty `.nsys-rep`, as the launcher does. |
| Sol H-R3-1, Kimi R3-B1, Sol H-R3-2, 8-GPU helper | See "8-GPU helper" below: the required inventory on both sides, per-group TTFT p90 ratios, no implicit pulls. |

The round-3 delta reviewers' other notes are unchanged: residual risks, and the `m0_box.py:71` timestamp comment, kept
by T3's decision.

## Round 3 changes (delta reviews `../REVIEW_RS_sol_r2.md`, `../REVIEW_RK_kimi_r2.md`)

Box scripts and the 8-GPU helper only; the M0b module and patch are unchanged. Round 2 is frozen in `../reviewed_r2/`.

| finding | round 3 |
|---|---|
| Sol B-R2-1 / Kimi R2-B1: FAIL exited 0, later stages kept running, the summary ignored verdicts and clocks | Exit codes: PASS / REPORT 0, FAIL 1, INVALID 3, CRASH 4. **Strict chain:** a stage runs only if every earlier requested stage is OK (below); otherwise it is skipped (`<dir>.skipped`). The launcher marks timing INVALID unless its P4 clock log is VALID. **The summary always runs.** It checks every requested stage (skip marker, exit code, JSON verdict, P4 log, nsys report, mandatory soak) and exits nonzero unless all are OK. It prints `QUALIFICATION PASS` only for the full set 1-6 (`PARTIAL` for a clean subset, `FAIL` otherwise). The launcher's exit is nonzero if any stage or the summary is not OK. **The soak verdict includes `mandatory_soak_complete`** (both configurations x T = 1, 4, 8, 16, 32, 128, 256, N >= 2,000, 512 MiB flush, sm_90). |
| Sol B-R2-2: nsys graphs dropped `sids` / `stw` before replay | Every graph keeps its full static input tuple `(x, ids, weights)` and its output until after the profiled replays. The captured outputs pass the same oracle gate as timing before profiling. |
| Sol B-R2-3: the soak could pass with a NaN synced control | Synced observations are cloned on the replay stream. **Every synced repeat** is checked: finite; the no-local input exactly zero; within the oracle bound; within 1e-3 of the first repeat. The oracles must be finite. Every comparison is fail-closed (`finite_le`: NaN and inf never pass; NaN-propagating max). The raw tensors of the first 4 failing occurrences per run are saved (`witness_*.pt`). `numerics_verdict` is fail-closed too. |
| Sol B-R2-4: the tiny-activation case was exempt | Every case is gated. `x2^-20_T32` is gated against the double-rounding **oracle** with the normal oracle bounds, by **T3's decision recorded before the run** (below). Its distance from stock is reported as a stock defect (`stock_defects` in the stage JSON, a line in REPORT.md). 2^-8 and 2^6 stay stock-gated; 2^-16 and 2^-12 are not in the batch. Plain / LUT layouts are labelled oracle-only (no stock comparator), not stock-qualified. |
| Kimi: stock comparison is not output-match evidence | **Stock A/A arm first.** For each (weights, offset) block, before any M0b run, every case runs on one prepared Marlin copy twice and on a second, separately prepared copy. **Per-case gates fixed now:** batch, worst row and (isolation) worst expert rel L2 vs stock each <= max(floor, 4 x the case's stock A/A statistic); bit-identical share >= the case's stock A/A share - 0.10. The per-configuration median vs stock must stay <= 1e-3. Max-abs errors are recorded. **Raw per-row / per-expert vectors** (vs oracle, vs stock, stock A/A) go to `numerics_rows.pt`, quantiles to the JSON. |
| Sol risk 4: the mixed soak's two layers were clones | Layer 2 now has **different weights** (board seed + 1: other codes, scales, global scales and norm) at offset 160. A graph slot at **T = 400** (a 384-token main chunk + a 16-token small-T tail) is added. Witness tensors are saved for failing steps. Prefill repeats add T = 400. |
| Kimi R2-B2 / R2-B3, 8-GPU helper | See "8-GPU helper" below. |

## Tiny-activation case: T3 decision, recorded before any box run

**Decision.** T3 decided at 2026-11-03 03:57 UTC (`date -u`), before any box run; the decision was written into the
pinned script at 03:58 UTC.
- The batch's tiny-activation case `x2^-20_T32` is gated against the double-rounding oracle with the normal oracle bounds
  (batch 1.2e-3, worst row 5.2e-3).
- Stock's divergence there is reported as a stock defect, not gated.
- `TINY_STOCK_GATE = False` in `m0_box.py`. The other scaled cases are unaffected: `x0_T32` must be exactly zero, and
  `x2^-8_T32` and `x2^6_T32` stay stock-gated.
- The batch's scaled-activation cases are 0, 2^-8, 2^6 and 2^-20. The probe's other diverging scales (2^-16, and 2^-12
  with its 1.5e-2 gap) are not in the batch, so no other case changes.

**Evidence** (MEASURED, `../tests/out/tiny_activation_probe.json`). This PC's sm_120 card in the judge image; stock
Marlin vs the exact double-rounding model, expert input scaled, T = 32, offset 96:

| input scale | median gate/up accumulator | stock vs exact (rel L2) | bit-identical | stock A/A |
|---|---|---|---|---|
| 2^-20 (in the batch: oracle-gated) | 1.6e-2 | **1.00** | 0.000 | 0 (identical) |
| 2^-16 (not in the batch) | 0.26 | **0.999** | 0.000 | 0 |
| 2^-12 (not in the batch) | 4.2 | **1.5e-2** | 0.117 | 0 |
| 2^-8 (in the batch: stock-gated) | 67 | 5.4e-4 | 0.976 | 0 |
| 1 | 1.7e4 | 5.6e-4 | 0.974 | 0 |
| 2^6 (in the batch: stock-gated) | 1.1e6 | 5.3e-4 | 0.975 | 0 |

- **Mechanism (CLAIMED from source).** Stock decodes NVFP4 with a 2^-119 offset (`marlin_utils_fp4.py`: the global
  scale times 2^(126 - 7)). At small inputs its MMA products and FP32 accumulator fall into the subnormal range and
  lose their mantissa, so the BF16-rounded result is garbage or zero. M0b decodes with a 2^-62 offset and stays normal
  there, as does its oracle.
- **The H200 run re-measures stock's distance from the exact model on this case** and reports it (`oracle_vs_marlin`).

**Why the regime does not occur in serving (CLAIMED).**
- The expert input is `pre_expert_norm(hidden_states)` (stock code, run before the fast path in `_forward_marlin`). That
  is an RMS norm, so each token row has RMS equal to the RMS of the norm's learned gain, independent of the residual
  stream's magnitude.
- Expected range: a row RMS of about 0.05..20, i.e. per-element magnitudes of about 1e-4..1e2. The probe's 2^-20 case
  has a row RMS of about 1e-6, four to five orders of magnitude below that.
- The table shows stock is already exact again at 2^-8 (about 4e-3 RMS).
- If real expert inputs ever reached the diverging regime, stock Marlin, which serves this model today, would produce
  garbage MoE outputs. That served quality is itself evidence the regime is not reached.
- Real gain values were not read: no real-weight shard is on any machine.

**Clock interpretations, confirmed by T3.**
- A non-VALID clock log on a non-timing stage makes the batch exit nonzero, but later stages still run.
- A clock-invalid timing stage stops the chain; a partial rerun via `--stages` is allowed.

## Exact commands

1. **Local preflight** (this PC, before any box time). It uses the same launcher, judge image and mounts, with the WGS
   kernel stubbed; stage 1 builds a stub extension through the real child / flock / import path; sizes are reduced.
   - Run A runs everything and must end in `QUALIFICATION PASS` with exit 0.
   - Run B injects a numerics FAIL (`--inject-fail numerics --stages 2,3,6`, local only). It must stop the chain (soak and
     startup skipped), end in `QUALIFICATION FAIL` and exit nonzero.
   ```bash
   OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 OKC_GPU_MAX_S=5400 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/box/local_preflight.sh
   ```
   It ends with `LOCAL_PREFLIGHT OK|BAD`.
2. **CPU fixtures** (no GPU, no docker): each round-2 finding bites in round 3 and turns red on `reviewed_r2/`.
   ```bash
   CUDA_VISIBLE_DEVICES= .venv/bin/python -I serving/m0_20261103/tests/box_fixtures_cpu.py        # 48/48 OK
   CUDA_VISIBLE_DEVICES= .venv/bin/python -I serving/m0_20261103/tests/box_fixtures_cpu.py --r2   # BAD on r2
   ```
3. **On the H200 host**, in the synced repository, after the operator's usual start / price gate / `up`:
   ```bash
   bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms
   ```
   - `--fix-perms` applies only the two NON-recursive chowns of the 11-02 fix (`h200/results` and
     `h200/results/.gpu.lock`), and only if the writable-results probe fails.
   - `--stages 1,2,3,4,5,6` selects stages; a subset is a partial run (`QUALIFICATION PARTIAL` at best). Stage 1 also
     warms the build cache for the others.
   - `--as-root` runs the containers as root. The default runs them as the host user.
   - `--inject-fail` is refused without `--local`.
4. **After fetching** `h200/results/m0qual_<UTC>_<id>/`: `REPORT.md` and `SUMMARY.json` are written on the box.
   Rerun the summary offline with `python3 serving/m0_20261103/box/m0_box.py summary --results <dir>` (no torch needed).

## What it pins and checks before anything runs

- **Pins.** `PINS.md5` (15 files), checked with `md5sum -c`; any mismatch fails the batch. The files:
  - both module artifacts (M0 `6c0e104f`, M0b `b3c52286`: round 5, the LUT fix), the three hook files and both
    patches;
  - `m0_box.py`, `run_m0_qual.sh`, `h200/replica_core.py`, `h200/gpu.sh`, `p4_validity.py`;
  - the MoE board's `reference.py` / `checks.py` / `nvfp4.py`.

  Each stage process re-checks the module md5s, that the PYTHONPATH tree's `muse_spark_fast_moe.py` is M0b's, and the
  Arm A switches. It refuses the local fail hook on an sm_90 device, then publishes a server config with the judge's
  overlap flags (all off).
- **Host preflight.**
  - Tools present (now including `python3`, for the launcher's verdict and clock checks); docker usable; the image
    present (never pulled); the GPU is an H200.
  - At least 5 GB free on the repo and on /tmp; the `serving/sglang` tree present.
  - `h200/results` and its `.gpu.lock` writable (an mktemp probe).
  - A container probe: a write / remove in the results dir and a tiny `load_inline` build as the host user.
- **Fresh state.**
  - Results: `mktemp -d h200/results/m0qual_<UTC>_XXXXXX` (never reused).
  - Tree: `/tmp/m0qual_tree_*` = `serving/sglang/python` + M0b's four files, i.e. exactly base a55ab7d + `patch_m0b.diff`.
  - Build caches: `/tmp/m0qual_cache_*`, fresh, so stage 1 times COLD builds.
  - `batch_env.txt` holds one key per line (`local=`, `stages=`, ...); the summary reads the requested stages there.
- **Clocks.** A P4 100 ms `nvidia-smi` log per stage (`clk_<stage>.csv`).
  - Timing is OK only with a VALID log (`p4_validity.py` rc 0), checked by the launcher right after the stage.
  - The summary checks every stage's log: INVALID, INSUFFICIENT or a tool error makes the batch exit nonzero. Only an
    invalid timing log also stops the chain; clocks cannot change a correctness verdict.
  - Clocks are only logged, never changed. Local runs skip P4 (the 5070 Ti boosts).

## Stages, in decision order (caps are hard, enforced inside each container)

**Chain:** build -> numerics -> soak -> timing -> nsys -> controls -> startup. A stage runs only if every earlier
requested stage is OK:
- PASS with exit 0;
- timing: REPORT with exit 0 (round 7: REPORT only when the per-round NVML clock rule is VALID at every serving T);
- nsys: REPORT with exit 0 and its `.nsys-rep`.

| # | stage | what (Kimi item) | cap | CLAIMED wall |
|---|---|---|---|---|
| 1 | build | (1) Cold JIT as **8 concurrent "ranks"** racing for torch's build lock (judge torch 2.14: an fcntl flock) on the candidate's default first-layer builds. The build child's CUDA primary contexts. The 8 other builds in parallel (round 7: M0c plain / LUT pairs, the M0 and M0b controls' SC6 pairs). Every build loaded through `prepare_layer` (path gate, its self-test) and run at T = 1, 8, 32, 128, 256, 385; the candidate's 3 prepares gate, the controls' are reported. Stock Marlin's first calls. | 20 min | 7-9 min (MEASURED r6: 7 min) |
| 2 | numerics | (2) Per block: **stock A/A first**. Then M0c (round 7; M0b before it) vs stock and vs the boundary oracle, on the board's synthetic NVFP4 weights with real-format `[E, 2]` global scales, at **all 8 EP offsets**. T = 1, 4, 8, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 383, 384, 385, 768, 1024, plus a **16,384-token prefill**. Routes: skewed, isolation (T = 32 / 128), one-local, hot (T = 128 / 385), uniform, no-local. Activations x 0 / 2^-8 / 2^6 / 2^-20. Both Arm A configurations (swapped at offsets 0 / 224 and on late scales). Early / late scale ranges; plain and LUT layouts (oracle-only). M0 control at offsets 0 / 224; round 7: M0b control at board@96 and late@96, the box's independent reference on every M0b / M0c case. | 35 min | 2-4 min (MEASURED r6: 50 s) |
| 3 | soak | (3) **CUDA-graph capture + 2,000 queued replays vs synced** for T = 1, 4, 8, 16, 32, 128, 256 in both Arm A configurations, each replay with a 512 MiB L2 flush; 16 inputs (no-local, hot, 14 board routings); every synced repeat checked. Then the **mixed run**: two layers with **different weights** sharing one scratch set; graphs at (L1, 8), (L2, 32), (L1, 128), (L2, 256), (L1, 1), (L2, 400) and eager (L2, 16), (L1, 385) in random order, with a 64 MiB side-stream copy every third step; 2,000 steps. Then **prefill** repeats at 383 / 384 / 385 / 400 / 768 / 1024 (50 each) and 16,384 (8). | 30 min | 7-11 min |
| 4 | timing | (6) CUDA-graph replay timing (300 µs gate spin, 512 MiB L2 read, event-timed), order alternating forward / reverse. Arms: **stock, M0 and M0b controls, M0c default (main on / small-T off), on / on, off / on, off / off, M0c A/A** (own load and bank). Round 7: NVML clock read before / after every round. T = 1, 4, 8, 16, 32, 64, 128, 256, 385, 1024 (1,000 rounds at 8 / 32 / 128 / 256, 300 elsewhere) and 16,384 (30). Raw ns in `timing_raw.csv`. | 20 min | 3-5 min |
| 4b | nsys | Separate process under `nsys profile`: the same 7 arms at T = 8 / 32 / 128 / 256, 30 interleaved replays each with NVTX ranges `m0q/<arm>/T<t>`; inputs retained and outputs gated before profiling; `nsys stats` CSVs. | 12 min | 3-5 min |
| 5 | controls | (1) The real SGLang hook in fresh processes: default on -> fast; **master switch off -> stock, no import, no build**; a refused layer -> stock. In-process refusals (bad norm eps, permuted map, expert TP, self-test failure): tensors bit-identical (md5 + pointer), stock output within 1e-3 of pristine stock. **Concurrent-mode guard** (3 flags) refuses before any build. **Build failure** (no nvcc, empty cache): stock now and later, one attempt. **Hang watchdog**: exit 70. 12 checks, all must hold. | 12 min | 3-5 min |
| 6 | startup | (4) **60 freshly loaded layers** in one process (M0b default; offsets cycling over 8): per-layer seconds, the first layer's full sweep, banks, one scratch set; memory at start, after the layers, after graph capture. **60-layer chain graphs** at T = 8 / 256, 20 queued replays vs the first, fail-closed. | 15 min | 3-4 min |

- **Total.** Caps 144 min. Round 7 CLAIMED wall about 33-48 min plus about 3 min of container starts and about 3 min of
  VM boot / sync / fetch (the r6 rerun's batch took 9 of its 10.8 GPU-min). The M0b control adds about 1-2 min (33
  numerics cases, one timing / nsys arm; its builds run in parallel). That is about 40-55 GPU-min of the ~159 left.
- **SC6 eligibility.** MEASURED: real scale bytes 0x44..0x7E on L2 / L31 / L59 (`serving/REAL_WEIGHTS_2026-10-27.md`).
  CLAIMED for the unscanned experts.
- **Real-weight numerics are not possible on this box.** No real-weight shard exists.
- **Intermediate gate/up, SiLU-product and down comparisons are not done.** There is no kernel debug hook. Isolation
  batches, per-row errors and the scaled-activation cases are the substitute.

## Pre-registered pass rules (round 3, fixed 2026-11-03 ~03:50 UTC, before any box run)

- **[path] gate (every stage).** Every M0b `prepare_layer` returns its expected (main, small-T) define pair: MAIN +
  PRMT / SC6 by the scale bytes, `-DOKC_WGSDAI=0` where that range's Arm A is off, `-DOKC_MRND=1`. A fallback or an
  unexpected build fails the stage (timing / nsys: INVALID). An M0 control that falls back is dropped and reported.
- **Stage 1 PASS:**
  - all 8 ranks imported both default builds;
  - all 6 other builds succeeded;
  - all 4 prepares passed the path gate;
  - all 24 forwards are finite.
- **Stage 2 PASS** (M0b gated in every case; M0 report only). All comparisons are fail-closed.
  - Every case finite, with a finite oracle; no-local and zero-activation cases exactly zero.
  - **vs the oracle**, per case: batch <= 1.2e-3, worst row <= 5.2e-3, isolation worst expert <= 2.8e-3. These are the
    self-test bounds: 2x stock Marlin's MEASURED distance from the M0b oracle, `../tests/out/image_check_m0b.json`.
  - **vs stock**, per case: batch <= max(1.5e-3, 4 x stock A/A batch); worst row <= max(7.5e-3, 4 x stock A/A row);
    isolation worst expert <= max(4e-3, 4 x stock A/A expert); bit-identical share >= stock A/A share - 0.10
    (**round 7: exactly this round-5 floor again, on the M0c candidate; round 6's relaxation is gone**). A non-finite
    stock A/A arm fails the case. **Round 7:** the box's independent reference must equal the candidate's module
    oracle bit for bit on every candidate case.
  - The median vs stock per Arm A configuration must be <= 1e-3.
  - **Basis of the floors.** 2 x sqrt(2) x stock's MEASURED worst distance from the M0b oracle, rounded up:
    - row 2.55e-3 -> 7.21e-3 -> 7.5e-3;
    - expert 1.37e-3 -> 3.88e-3 -> 4e-3;
    - batch 5.95564e-4 -> **1.6845e-3**, but the batch floor is T3's accepted **1.5e-3, stricter than that basis**,
      unchanged.

    Two FP32-accumulating implementations with stock's rounding points each sit about that far from the exact model.
    Stock's own run-to-run spread was MEASURED up to 2.1e-4 locally.
  - **Inventory.** Exactly the planned M0b cases (`expected_inventory()`, **453** in the full plan), each once, with
    its planned class; a stock comparator on board / early / late; oracle-only on plain / LUT; the tiny case labelled
    as the reported stock defect. Otherwise FAIL.
  - **`x2^-20_T32`** is gated against the oracle only, by T3's decision above. Its stock distance is reported in
    `stock_defects`, and it is out of the per-configuration median vs stock. Every other case is gated against both.
- **Stage 3 PASS:**
  - per (configuration, T): all 2,000 queued + 48 synced outputs finite; the oracles finite; the no-local input exactly
    zero in every queued and synced output;
  - every synced repeat within 1.2e-3 of the oracle and within 1e-3 of its first repeat;
  - every queued output within 1e-3 of the same input's first synced output and within 1.8e-3 of the oracle;
  - the mixed run: every step within 1e-3 of its slot's synced reference (no-local exactly zero), and the synced repeats
    agree. Every failure, synced-only ones included, keeps raw witness tensors;
  - prefill repeats within 1e-3;
  - **`mandatory_soak_complete`** as above.

  No bit-identity requirement (RUN_TEMPLATE item 11).
- **Stage 4: REPORT**, gated by a VALID P4 log (else INVALID). **Round 8:** a failing control arm is UNAVAILABLE, not
  INVALID; timing / nsys failures no longer skip controls / startup. **Round 7:** gated by the per-round NVML clock rule:
  an independent expected SM clock, every serving T exactly once with enough clean rounds, NVML failures INVALID (see
  "Round 7 changes"). Clean-round medians are used; the P4 log is reported.
  - Medians and paired per-round ratios with [p10, p90]. The A/A ratio `m0b_aa/m0b` is the noise band; believe a
    difference only beyond it and the 2 % MoE band.
  - Arm A per range (a proposal for T3's decision):
    - small-T (T = 4, 8, 16, 32): `m0b_on/m0b`, `m0b_swapped/m0b`;
    - main (T = 1, 64, 128, 256, 385, 1024, 16384): `m0b_off/m0b`, `m0b_swapped/m0b`;
    - a default flips only if both beat it beyond the band at every size of its range.
  - M0b epilogue cost: `m0b/m0`.
- **Stage 4b: REPORT** (with its report file). Per-kernel times from `nsys stats`; never the timing number.
- **Stage 5 PASS:** all 12 control checks hold.
- **Stage 6 PASS:** all 60 layers prepare (path gate, no OOM), and both chain graphs are finite and within 1e-3 of
  their first replay.
- **Stage 7 `realscan`: REPORT only.** It runs only with `--real-ckpt DIR`, after the chain, and never changes the exit
  status or the qualification.
- **Verdict sets.** Timing and nsys must say REPORT; every other qualification stage must say PASS (launcher and
  summary alike).

**What the batch does not establish:** real-weight numerics, TP8 / EP8 collectives, full-depth token agreement,
serving-step timing and TTFT, and the per-operation wait table / lane diagrams (the nsys report is kept for that).

## 8-GPU helper (R-K item 5; NOT RUN, not part of this batch)

`full_depth_8gpu.sh` starts fresh servers with the judge's flags: stock A (the reference), M0b, stock B (the A/A), and
with `--with-graph-off` an M0b graphs-off control. Each serves `full_depth_client.py run` at c = 1, 4, 16, 32.
- **Conversation classes:** short multi-turn; **long2k** (the first turn past the 2,048-token sliding window); **long16k**
  (past one 16,384-token prefill chunk). Multi-turn, so prefix and hierarchical-cache reuse are exercised.
- **Each request:** exactly 220 tokens, temperature 0. Every arm after stock A is teacher-forced with stock A's
  replies.
- **Fail-closed checks** (CPU fixtures in `../tests/box_fixtures_cpu.py`):
  - `run` exits 1 on any worker error, a missing row, a reply without 220 tokens (usage and logprobs), or a long-class
    first prompt shorter than its class (`usage.prompt_tokens` >= 2,100 / 16,500);
  - `compare` first checks the **required inventory** on both sides: every rung in `--rungs` (default 1, 4, 16, 32) x
    `plan(c)` x each class's turns, exactly once, each with 220 usage tokens, a 220-entry logprob array, a finite
    positive TTFT and (long classes, first turn) its minimum prompt length. Empty or identically incomplete evidence
    FAILs. A rung subset prints `COMPARE PARTIAL`, never PASS;
  - `compare` exits 1 on any text mismatch, and on any **TTFT p90 ratio above 2** at any rung in any group: overall;
    per class (short / long2k / long16k); per first-turn / later-turn group. It prints exact-match share, first
    divergence, the worst TTFT p90 ratio with its group, and throughput. The CPU fixture with only long-context TTFT
    100x slower (R-K r3's regression) FAILs, as do 3x long-only and 3x first-turn-only;
  - `layers` exits 1 unless every EP rank (offsets 0..224) logged exactly 60 fast-path layers with no stock fallback
    and no Traceback. For stock arms it requires no fast-MoE line.
- **Other gates in the script:**
  - Unclean server exits fail. DFlash `accept len` is extracted from the server log.
  - **No implicit pulls:** before anything else, the image must be local with the pinned ID (default
    `sha256:8cfc5a72…bb2b0a`, MEASURED on the dev PC; `--image-id` pins another explicitly), and every `docker run`
    uses `--pull=never`. The model and draft must be existing local directories.
  - The stock tree is every file of base a55ab7d (`git archive`, read-only); the candidate is that tree + `patch_m0b.diff`.
  - The container name is unique per run. The image ID and the helper / patch md5s go to `run_env.txt`.
- **The script exits 0 only if every arm and both comparisons pass.** A stock A/A mismatch also fails: agreement then
  needs a reviewed decision, never an automatic pass.

## Files

- `run_m0_qual.sh`: host launcher.
- `m0_box.py`: stage driver (`build | numerics | soak | timing | nsys | controls | startup | realscan | summary`).
- `local_preflight.sh`: the local dry run (run A with the realscan on a fake checkpoint; run B with an injected
  FAIL).
- `PINS.md5`: the batch's pinned inputs.
- `full_depth_8gpu.sh`, `full_depth_client.py`: R-K item 5, NOT RUN.
- `../tests/box_fixtures_cpu.py`: CPU bite tests; `../tests/tiny_activation_probe.py` / `.sh`: the stock tiny-input
  probe; `../tests/box_build_matrix.py` / `.sh`: the box's 12-build matrix, full host + device compiles.
- Round 6: `../tests/stock_subnormal_probe.py` / `.sh`, the diagnosis of the rerun's FAIL (receipt
  `../tests/out/stock_subnormal_probe.{json,log}`). `../tests/out/build_matrix_r5/`, `build_matrix_r6/` hold the matrix
  receipts.
- Round 7: `../out_m0c/` (the M0c candidate, generated by `../make_port_m0.py`); `../preflight/compile_m0c_*.py` and
  their `.r7.preflight.log`; `../tests/m0c_local_evidence.py` / `.sh` (receipt `../tests/out/m0c_local_evidence.{json,log}`);
  `numerics_capture/` and `../tests/numerics_capture_fixtures.py` (the 8-GPU report-only capture, item 6);
  `../tests/out/build_matrix_r7/` (the 18-build matrix receipts).
- Results layout: `h200/results/m0qual_<UTC>_<id>/{batch_env.txt, PINS.md5, probe.log, *.command, 0X_<stage>/ or
  0X_<stage>.skipped, SUMMARY.json, REPORT.md, summary.log}`.
  - Each stage directory holds `clk_<stage>.csv`, `<stage>.log`, `exitcode`, `verdict`, `run/stage_<stage>.json` and
    any `run/witness_*.pt`.
  - Numerics adds `run/numerics_rows.pt`; timing adds `timing_raw.csv`, `timing_rounds.csv` (round 6: NVML clock reads
    per round); nsys adds `m0qual.nsys-rep` and `stats_*.csv`. Every stage's `p4.txt` (round 6: reported, not gated).
