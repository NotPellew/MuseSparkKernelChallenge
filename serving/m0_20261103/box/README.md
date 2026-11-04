# M0d H200 qualification batch (serving Rank A), round 13, plain scripts — 2026-11-03

Author: Opus (B-M). Scope approved by Yannic via T3: ONE single-GPU batch on the dev H200 today, at most 3 GPU-h,
spot < $3/GPU-h, VM stopped after. Final-push rule: plain scripts, no sealed packets. These scripts take no VM, price,
release or git actions; T3's operator does those around the one command below. Labels: MEASURED / CLAIMED.

**M0c is the release candidate (since round 7); M0 and M0b are numerics / timing control arms only.** (Round 9 drift
fix: this line still said M0b; the reference sections below are corrected the same way.) The batch covers Kimi's
must-measure items 1-4 and 6. Item 5 (full-depth agreement at c = 1..32) needs 8 GPUs: `full_depth_8gpu.sh` + `full_depth_client.py`,
written for a serve check or an 8-GPU window, NOT RUN.

## Round 13 changes (T3's decision after the round-12 reviews: candidate M0d; written ~17:00 UTC)

T3: **M0d = M0c + full determinism**, behind the serving-only define `OKC_DET=1`; **M0c stays frozen** (module `52478b9e`,
patch `e5e50ca0`) as the fallback and becomes a control arm. Reviews read: Sol `../REVIEW_RS_sol_r12.md` (batch OK; the
r12 diagnosis does not exclude a race; the norm-atomic explanation is wrong; the calibration reused seeds) and Kimi
`../REVIEW_RK_kimi_r12.md` (B-R12-1: a 9e-4 early queued-only race passes rules A / B after amplification; B-R12-2: the
8-GPU helper has no candidate A/A arm). Round 12 is frozen in `../reviewed_r12/` (`MD5SUMS_R12` `ad5d5ead…`).
Labels: MEASURED (source) / CLAIMED (basis).

### Item 1: the fixed-order merge (`../make_port_m0d.py`, `../out_m0d/`)

- **What M0c does** (MEASURED, source; R-S r12 confirmed). A unit (256 rows x 16 stages) split between CTAs is summed by
  every share doing `red.global.add.v4.f32` into one zeroed slot (the slot of the CTA holding stage 0); the finisher
  (phase A: the share whose `atom.acq_rel` completes the stage count; phase B: the share holding stage 0) reads and
  re-zeroes it. Two shares commute bit for bit; three or more depend on arrival order.
- **What M0d does** (`OKC_DET=1`; every change is an `#if OKC_DET` block, M0c's text is the `#else` or untouched):
  - the unit's **first** share (holds stage 0) and **last** share (holds stage 15) keep M0c's `red.add` into the unit's
    slot. Two adds onto a zeroed slot are order-independent bit for bit: `(+0 + a) + b == (+0 + b) + a` under the
    hardware's round-to-nearest with flush-to-zero (MEASURED SASS: `REDG.E.ADD.F32x4.FTZ.RN`; CPU check on 200,289
    pairs incl. +-0, subnormals, +-inf, +-max, `../tests/out/r13_det_merge_emulation.log`);
  - every **middle** share (neither: its CTA's range lies strictly inside the unit, so that CTA has no other segment and
    holds no stage 0 in the phase, hence its own slot is no `red.add` target) stores its partial with plain
    `st.global.cg.v4.f32` into **its own CTA's** slot and adds a presence bit `2^(5 + k)`, `k` = its CTA minus the
    unit's first-stage CTA, to its stage count;
  - the finisher reads the unit's slot (first + last), then the marked middle slots **in share order** (k = 1 up) with
    `add.rn.ftz.f32` (the same arithmetic as `red.add.f32`), re-zeroes every slot it read and resets the counter. The
    order is fixed: `(first + last) + M_1 + M_2 + ...`. Without middle shares the merge is M0c's code (copied from M0c's
    text by the generator), so **M0d equals M0c bit for bit wherever no split unit has three or more shares**.
  - **Extra scratch: none** (middle slots are M0c's fixup slots of CTAs that hold no stage 0). A host check refuses (layer
    stays stock) more SMs than `WGS_SLOTS - 1` = 159; `okc_run` checks `grid < WGS_SLOTS` under `OKC_DET`.
- **Deviation from the literal spec, and why (MEASURED).** T3 asked that *every* share store its own slot and the
  finisher sum all of them in share order. That version spills on sm_90a (judge nvcc preflight of the SC6 serving
  build): two n-tiles x two shares in flight 296 / 516 B spill, two n-tiles x one share 64 / 328 B, one n-tile x two
  shares 40 / 164 B; only one load at a time was spill-free, which costs K serialized L2 round trips per n-tile even for
  2-share units (the majority at T >= 32). The hybrid is spill-free (below), needs no scratch and is M0c's exact code at
  <= 2 shares. It is still a fixed-order sum; the only commutation it relies on is a 2-operand one, proven above.
- **Every other reduction** (MEASURED, source and SASS, `../tests/m0d_sass_inventory.py`, `../tests/out/r13_sass_inventory.log`):
  in all 19 inventoried builds (M0c and M0d at `OKC_DET` 0 / 1 / absent, all six serving states) the only floating-point
  atomic is the stream-K `REDG.E.ADD.F32x4.FTZ.RN` (72 per kernel, both phases); the rest are integer counters / flags
  (`ATOMG.ADD.S32`, `REDG.ADD.S32`, the launch-parity `ATOMG.INC`), which are order-free. The post-expert norm
  (`OKC_WGSFINSS=1`) is per-thread sums, a fixed warp-shuffle butterfly and a fixed-order sum of the 16 warps' partials;
  the top-k sum runs in slot order; a share's own partial is one warpgroup's wgmma chain in stage order. The
  `atomicAdd(ss_cur(), ...)` sites are skinny / fat-path code a WGS build never compiles in (none in the SASS). So
  Sol is right (R12-S1): there is no norm atomic in M0c's active path.
- **Race freedom, the exact ordering** (S = a fixup slot, F = the unit's counter in `wgs_cnt`, both per phase):
  1. writer share: its 128 threads store / `red.add` their partial (W1); its deferred flush starts with `bar.sync 3+wg`
     (W2: orders every thread's W1 before thread 0); thread 0 adds `nst` (+ the presence bit) to F with
     `red.release.gpu` (phase B) or `atom.acq_rel.gpu` (phase A) (W3). Unchanged from M0c except the added bit.
  2. finisher: thread 0 `ld.acquire.gpu`-spins until F's low 5 bits reach `16 - nst` (phase B), or its own
     `atom.acq_rel` makes them 16 (phase A) (R1); it writes the middle mask to `S.wglast[wg]` (R2); `bar.sync 3+wg`
     (R3); `fence.acq_rel.gpu`; every thread `ld.global.cg`s the slots and sums, then zero-stores them (R4); thread 0
     sets F = 0 (R5).
  3. W1 -> W2 (CTA barrier) -> W3 (gpu release, cumulative) -> R1 (gpu acquire of the final value; every other access
     to F before R5 is an RMW, so it is in each share's release sequence) -> R3 -> R4: every partial happens-before
     every read of it. This is M0c's own chain for its `red.add` partials; M0d only adds plain stores into it.
  4. complete: the shares partition the 16 stages (emulated), so the count is 16 only with the last share; the
     presence bits are distinct (1 <= k <= 11 for grid < 160, MEASURED max 9 in the emulation), no carry.
  5. no slot is shared: the unit's slot is the red target of exactly one unit per phase; a middle slot gets exactly one
     store and is no red target (emulated over 241 inventories x 5 grids). Each slot is read once, after (3), then
     zeroed; nothing else touches it in the launch: no WAR.
  6. shared memory: `S.wglast[wg]` is written between the flush's two `bar.sync`s and read right after the second;
     every flush begins with `bar.sync 3+wg`, so the next write follows all reads (no smem WAR); M0c uses it the same way.
  7. async proxy: slots and counters are generic-only (no TMA reads them). The merge's epilogue is M0c's
     `wgs_epi_tile` (its `fence.proxy.async.global` after the xB stores, then M0c's `bar.sync` + release on doneAs,
     the x producer's acquire and `fence.proxy.async.global` before the TMA). The weight / x ring mbarriers
     (consume-before-arrive) are untouched: DET code runs only at a segment's end and in the flush.
  8. queued CUDA-graph replays: PDL is off (`okc_set_pdl(0)`, no programmatic-serialization attribute), so launch L+1
     starts only after launch L completed (stream order; a graph's kernel nodes and queued replays serialize). What
     carries across launches is only zeros: every F used is reset by its unit's single finisher, every slot read is
     re-zeroed, and both start zeroed (`torch.zeros`), so "all fixup slots and counters zero" holds at every launch
     start by induction. No parity / epoch is needed for them; MFIN's launch-parity flags (doneAs, xready, the
     expert counters) are unchanged. Both Arm A builds share one scratch set and are both `OKC_DET=1`.
- **Deterministic.** The partition of a unit's stages into shares is a function of the routing (`wgs_ranges`, the same
  in every CTA); each partial is a fixed-order wgmma chain; the merge order is fixed; the final pass is fixed-order;
  integer counters are order-free. So M0d's output is a function of (inputs, weights, grid) only (CLAIMED from source;
  MEASURED only by the box's bit-exact soak and chains).
- **CLAIMED cost per serving T** (basis: an L2 round trip ~0.3-0.5 us under load, not measured here; the share counts
  MEASURED by the emulation on the board's routings, 132 CTAs, `../tests/out/r13_det_merge_emulation.json`). A finisher
  with m middle shares and ntt n-tiles reads ntt x (1 + m) slots one at a time instead of M0c's ceil(ntt / 2) paired
  round trips. Units with middle shares per launch (median / max): T8 12 / 84 (K <= 5), T32 20 / 73 (K <= 4), T128 0 /
  56 (K <= 3), T256 0 / 0. Each CTA finishes at most one unit per phase on its critical path.
  - **T8: +0.3-1.5 us, <= ~2 % of 87 us; T32: +0.3-1 us, <= ~1 % of 111 us; T128: ~0 at the median routing (<= ~1 %
    with middles); T256: ~0** (only the added branch). Static code +11 % instructions (i-cache effect, sign unknown).
    The hot / one-expert inputs have more middle units (T8 48, T128 88, T256 56; K up to 9): more cost there.
  - The box's `m0d/m0c` ratio measures it; `m0d/stock` decides.

### Item 2: local evidence (sm_90a code is never executed here)

- **Token proof** (`../tests/m0d_token_proof.py`, on the generated files, its own line-level preprocessor):
  `M0D_TOKEN_PROOF OK`. With its 5 `OKC_DET` conditionals resolved for 0, M0d's CUDA_SRC equals M0c's byte for byte; no
  conditional is nested inside an `OKC_DET` group; with the CUDA reverted and the 6 listed Python edits reverted the
  module equals M0c's.
- **Device code** (MEASURED, `dev/tools/preflight.py`, judge nvcc 13.0, sm_90a, `../tests/m0d_preflight_r13.sh`,
  receipts `../preflight/compile_m0d_*.vs.compile_m0c_*.r13.preflight.log`):

  | M0d build vs M0c's same build | SC6 | plain | LUT | SC6 DAI0 | plain DAI0 | LUT DAI0 |
  |---|---|---|---|---|---|---|
  | `OKC_DET=0` | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL | IDENTICAL |
  | `OKC_DET` absent | IDENTICAL | | | | | |
  | `OKC_DET=1` (serving) | 96 regs, 0 spill | 96, 0 | 96, 0 | 96, 0 | 96, 0 | 96, 0 |

  `OKC_DET=1` vs M0c: instructions 27,191 -> 30,144 (SC6); MEMBAR / BAR / SYNCS.ARRIVE / HGMMA counts unchanged; LDS in
  flight at an arrive (`war`) 2 -> 2 (SC6), 1 -> 1 (plain). Preflight says WARN only for `FENCE.VIEW.ASYNC 89 -> 98`:
  fences added, not removed (the new merge path's inlined `wgs_epi_tile` calls carry M0c's own
  `fence.proxy.async.global`). The LUT adapters' non-serving `moe_main_fallback` build spills 20 / 20 B (M0c 8 / 28 B).
- **CPU emulation of the merge** (`../tests/r13_analysis/det_merge_emulation.py`, `DET_MERGE_EMULATION OK`): exact ports of
  the stage assignment and of `wgs_phase`'s segment loop on grids of 132, 114, 78, 144 and 159 CTAs, over 241 routings
  each (board T = 1..384, hot, one-local, adversarial): every slot a share computes is the true stage-0 holder; the
  shares partition the 16 stages; one first, one last, the rest middle shares with one segment and no red target; the
  counter is complete only with the last share, bits distinct, max middle k 9. Arithmetic: over every arrival order (all
  K! for K <= 6, 722 for K = 7..9) M0c gives up to 720 distinct FP32 sums (155 distinct after BF16 rounding), M0d
  exactly one, which is one of M0c's possible results; at K = 2 M0d equals M0c.
- **Patch** (MEASURED): `serving/tools/check_patch.py` CLEAN (229,966 B, 31.2 % of 720 KB, longest line 367);
  `patch -p1` on the a55ab7d hook files reproduces all four overlay files (`../tests/out/r13_check_patch_m0d.log`).
- **Build matrix** (run C, full host + device, sm_90a): 30 builds = {M0, M0b, M0c, M0d, M0d at `OKC_DET=0`} x {SC6,
  plain, LUT} x {Arm A on, off}; receipts `../tests/out/build_matrix_r13/`.

### Item 3: the box batch (candidate M0d; `m0_box.py`, `run_m0_qual.sh`)

- **Arms.** `CAND = "m0d"`, controls M0, M0b, **M0c** (report only; UNAVAILABLE on failure, like M0 / M0b). The
  launcher's tree carries `out_m0d`'s overlay; every module md5 is pinned (`PINS.md5`, 19 files).
- **Numerics: unchanged rules** (453 planned candidate cases, every bound and floor as round 7-12). New, report only:
  M0c runs the candidate's default case list at board@96 and every candidate case there records
  `m0c_bits_identical` / `vs_m0c` (expected: identical wherever no split unit has >= 3 shares). M0c and M0d share one
  oracle (identical `_reference`).
- **Soak: bit-exact** for the candidate, on top of every round-3 bound. Every synced repeat must equal the input's
  first synced output bit for bit, and every queued replay must too (`bits_identical`: -0 != +0, NaN never equal); the
  mixed run (synced repeat and every step vs its slot's reference) and the prefill repeats likewise. Any differing
  element FAILs. Per run: `synced_bits_differ`, `queued_bits_differ`, the worst element count.
- **Stock's determinism** (report only, never gated): stock Marlin under the same soak procedure at every soaked T
  (`stock_determinism`), and stock's 60-layer chains (`stock_chains`, one prepared copy per EP offset) in the startup
  stage. An exception there is recorded, never raised.
- **Chain** (startup stage): raw and residual chains at **T1, T8, T32, T256** (`CHAIN_T`), 20 synced + 20 queued
  replays, **gated bit-exact** (`chain_exact`): every synced and every queued replay equals synced replay 0 bit for bit
  at every layer's output and on the final output (residual: also the stream h_L). **Rules A / B are kept, computed and
  reported only** (`rules_ab`, `r12_rules_pass`; `CHAIN_RULES_AB_GATED = False`), not removed: they still show the
  amplification and locate a difference. Round 11's max-vs-first metric is still reported.
- **Timing.** Arms stock, M0, M0b, M0c, M0d in its four Arm A combinations, M0d A/A. Decision ratio `m0d/stock`;
  `m0d/m0c` = the cost of determinism, `m0c/stock` (both report only); the A/A arm kept. Mandatory arms and pairs as
  round 11 with M0d: stock, `m0d*`; `m0d/stock`, `m0d_aa/m0d`, each configuration / default.
- **Nsys:** 9 arms x 4 serving T = 36 planned ranges (local: 9).
- **Kept, unchanged:** the strict stage chain, the stock capture validation, mandatory arms, the nsys range inventory,
  the clock rules, the local-mode hardware lock, the summary's re-derivations.

### Item 4: the 8-GPU helper (Kimi B-R12-2; NOT RUN)

`full_depth_8gpu.sh` (default `--variant m0d`) now starts a **second fresh candidate server** `<variant>_2` after stock B
(order stock A / M0d-1 / stock B / M0d-2), teacher-forced from stock A like every arm, **report only** (its problems
go to `AA_NOTES.txt`). `full_depth_client.py pairs` then prints, per rung, for stock A / stock B, M0d-1 / M0d-2 and
each M0d run / stock A: exact-request agreement, token agreement, the median and earliest first divergence, and the
**flips** (requests where exactly one of the two M0d runs matches stock A) into `AA.md`. The gated comparisons (stock
B and M0d-1 vs stock A) are unchanged.

### Item 5: the r12 analysis corrections (report-only files)

- **Norm atomic (Sol R12-S1).** `../tests/r12_analysis/streamk_shares.py`'s docstring and this README's round-12 item 1(a)
  are corrected: the post-expert norm has no atomic in the active path (MEASURED SASS above). "None at T256" holds for
  the board routings only: the soak's hot input has 56 phase-B units of three shares at T256 (MEASURED CPU; rerun with
  the hot-input rows: `../tests/out/r13_streamk_shares.{json,log}`). The r12 claim "nondeterminism, not a race" is
  replaced by: consistent with stream-K nondeterminism amplified by the raw chain; an additional race was not
  excluded (and need not be any more: M0d's chains are gated bit-exact).
- **Calibration seeds (Sol R12-S2).** `flip_to` re-seeded a private generator from `gen.initial_seed()` and the
  threshold, so every layer of a replay drew the same pattern and the error was not monotone in the threshold. Fixed:
  one mask and one direction draw per call from (and advancing) the caller's generator, bisection on the threshold only
  (nested sets, monotone), the achieved error returned and now kept (`res["injected"]`). CPU check
  (`../tests/r13_analysis/flip_to_check.py`): generator advanced, two calls differ, 1.3204e-4 / 1.2982e-4 for a 1.32e-4
  target (Sol's case gave 6.80e-5 on every call). The r12 calibration receipts are kept as they were made: a
  correlated-perturbation example; the "independent pattern per layer" claim is withdrawn; not re-run (rules A / B are
  report only now).

### Item 6: fixtures (`../tests/box_fixtures_cpu.py`): 385/385 OK (`../tests/out/box_fixtures_cpu_r13.log`)

- **The 340 existing ones stay green.** Their candidate names follow the driver (`m0c` -> `m0d`; M0c added as a
  control). Checks against frozen drivers (reviewed_r6..r10) now get their inputs in those drivers' own naming
  (`to_legacy` / `legacy_tree`), so "the frozen driver accepted the defect" keeps its meaning. Expectations updated by
  design: nsys ranges 32 -> 36 (local 8 -> 9); the 4 round-12 `run_chain` checks now assert round 12's rules (reported)
  AND round 13's verdict (FAIL: their toy is nondeterministic).
- **New (45):**
  - `chain_exact`, both structures: a deterministic toy PASSes; any nondeterminism FAILs (1e-3 flips per replay, and a
    single 1-ulp event in ONE synced replay); **Kimi's 5e-4 and 9e-4 early queued-only races FAIL**, with a deterministic
    background and with his B-R12-1 background, where round 12's rules A / B PASS them (shown); a last-layer error, an
    h_L-only difference, a -0 for +0, an identical NaN in every replay, fewer than 2 synced or no queued replays FAIL;
  - the real `run_chain` (fake graph): deterministic PASS; 5e-4 / 9e-4 queued-only races FAIL; nondeterminism FAILs;
    the stock path records without gating;
  - `soak_one`: +1 ulp in one synced repeat (rel 6e-8, inside every round-3 bound) FAILs, in one queued output FAILs, a
    -0 in the no-local output FAILs; `soak_mixed` and `soak_prefill` +1 ulp FAIL; deterministic runs PASS;
  - the 8-GPU `pairs` report: a candidate-only A/A mismatch is reported (exact share, 2 flips) while the gated stock
    comparisons still PASS; a systematic candidate difference shows candidate A/A 1.0 with no flips; missing evidence
    exits 1.

### Item 7: freeze, pins, preflight

- Round 12 frozen read-only in `../reviewed_r12/` with `MD5SUMS_R12` before any change. `PINS.md5` (19 files) and
  `../MD5SUMS_ALL` re-pinned at the end.
- **Local preflight: `LOCAL_PREFLIGHT OK`** (MEASURED; plumbing only, stub kernel on the 5070 Ti).
  - Run 1 (`local_preflight_r13_run1_CAB.log`, 16:58-17:27 UTC): **run C all 30 matrix builds compile** (full host +
    device, sm_90a; receipts `../tests/out/build_matrix_r13/`); runs A and B OK; run D was stopped by the session's
    30-minute background limit during its nsys stage (partial tree `h200/results/m0qual_20261103T172515Z_3zLx5o`,
    not a result).
  - Run 2 (`local_preflight_r13.log`, 17:28-17:41 UTC; `M0_PREFLIGHT_SKIP_MATRIX=1`, matrix inputs unchanged since run
    1's run C: `../tests/out/r13_matrix_inputs.txt`): **A** every stage PASS / REPORT, QUALIFICATION PASS (LOCAL PLUMBING
    ONLY); nsys content check on all 9 planned ranges; all 8 candidate chains (T1 / T8 / T32 / T256 x raw / residual)
    bit-exact with rules A / B recorded, and 8 stock chains reported; the soak's bit-exact fields and stock
    determinism recorded (local stock Marlin, report only: bit-repeatable at T8, not at T32); M0d vs M0c recorded on 5
    identical-input cases. **B** the injected numerics FAIL stops the chain. **D** timing FAIL, nsys judged NOT OK
    from its injected content check, controls / startup PASS, QUALIFICATION FAIL.

## Round 12 changes (after the 4th box session `h200/results/m0qual_20261103T142420Z/`; ~15:00 UTC)

The session (MEASURED, `OPERATOR_REPORT.md`) failed only at startup.
- **Startup:** the 60-layer chain at T8 diverged 0.553 over 20 queued replays vs the first; T256 gave exactly 0.
- **Everything else passed or reported:** build, numerics 453/453, soak 0 failures, nsys (32 ranges), controls 12/12, 60
  prepares in 35.0 s.
- **Timing** (1,000/1,000 clean rounds at 1980 MHz), M0c/stock: T8 0.518, T32 0.597, T128 0.368, T256 0.337.

Round 11 is frozen in `../reviewed_r11/` (`MD5SUMS_R11`). The modules stay frozen; only the startup chain test changed in
the box driver.

### Item 1(a): where M0c's small-T nondeterminism comes from

- **The H200 soak** (MEASURED, this session): M0c's synced spread (3 synced repeats vs the first) per T, default / swapped
  Arm A:

  | T | 1 | 4 | 8 | 16 | 32 | 128 | 256 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | default (main DAI on, small-T off) | 4.3e-4 | 2.0e-4 | 1.3e-4 | 1.1e-4 | 6.8e-5 | 1.6e-5 | 5.5e-8 |
  | swapped (main off, small-T on) | 1.7e-9 | 1.9e-4 | 1.5e-4 | 9.7e-5 | 7.5e-5 | 1.6e-5 | 2.3e-7 |

  At T8 queued vs synced is 1.48e-4: consistent with nondeterminism (round 13 correction, Sol R12-S1: this does not
  exclude an additional rarer race; the old wording "not a queued-only race" is withdrawn). At T8, bit-identical share vs synced
  >= 0.9973.
- **The source** (CLAIMED from `CUDA_SRC`, supported below): the WGS kernel's stream-K split. A unit (256 rows x 16
  stages) cut between CTAs is merged by every share doing `red.global.add.v4.f32` of its FP32 partial into one zeroed
  fixup slot, and the finisher reads the slot.
  - Two shares commute exactly; three or more do not (FP32 addition is not associative), so the sum depends on arrival
    order.
  - After the BF16 epilogue, some outputs land on the neighbouring BF16 value.
- **Emulation** (MEASURED by an exact Python port of the kernel's stage assignment, `../tests/r12_analysis/streamk_shares.py`,
  H200 grid of 132 CTAs, board routings). Units with >= 3 shares (median of 16 routings):
  - T1: 52 phase-A + 32 phase-B; T4: 36 B; T8: 12 of 96 B; T16: 16; T32: 10;
  - T128: 0 (some routings reach 3);
  - T256: none (at most 2 shares) for these board routings; round 13 correction (Sol R12-S1): not for every soak input,
    the hot input gives 56 phase-B units of three shares at T256 (`../tests/out/r13_streamk_shares.log`).

  This tracks the measured spreads.
- **Arm A** (WGSDAI) is not the T8 source: both settings are nondeterministic at T4..32. At T1 only DAI on is (4.3e-4 vs
  1.7e-9): DAI changes the timing, hence the arrival order, of the same >= 3-share merges.
- **Round 13 correction (Sol R12-S1): the next bullet is FALSE and withdrawn.** The active path (`OKC_WGSFINSS=1`) has
  no norm atomic: the final pass sums each route's squares per thread, by a fixed warp-shuffle butterfly and a fixed
  order over the 16 warps (MEASURED SASS: the only float atomic is the stream-K `REDG.E.ADD.F32x4`). CLAIMED: the
  T256 spread comes from the stream-K merge on soak inputs that have 3-share units there (the hot input: 56). The
  withdrawn text:
- ~~**The T256 floor** (5e-8): the post-expert norm's per-row sum of squares is an FP32 `atomicAdd` over a job's 16
  phase-B units at every T.~~
- **Stock Marlin** (MEASURED, H200 numerics stock A/A: the same prepared copy twice, and a second copy):
  - bit-repeatable at T1, T4, T8 (0 of 48 cases differ), T31, T33, T127, T129, T257;
  - NOT repeatable at T16 / T17 (<= 1.4e-4), T32 (9 of 70 cases, <= 2.9e-4), T128 (20 of 50, <= 3.2e-4), T255 / T256
    (<= 2.5e-4), and T383..T16384.

  At T8, where the chain failed, stock is deterministic and M0c is not. At T >= 16 both are nondeterministic, M0c less
  than stock.

### Item 1(b): amplification (MEASURED, `../tests/r12_analysis/chain_amplification.py`)

Setup: sm_120, the M0c FP64 oracle as the MoE (deterministic, so every divergence is the injected one), the startup
chain's weights, offsets and routing, and a layer-1 perturbation at the MEASURED T8 spread (1.5e-4; +-1-ulp flips or
Gaussian).
- **Raw chain** (round 11's test): 1.42 at layer 60 at T8 and 1.34-1.41 at T256, i.e. sqrt(2), fully decorrelated.
  Per-layer gain is about 4.1 before saturation; the divergence passes 1e-2 by layer 4 and 1e-1 by layer 10. The box's
  0.553 is consistent with amplified nondeterminism (round 13 correction: "therefore" withdrawn; no per-layer witness of
  the failed chain exists, so an additional race is not excluded); the soak's single layer shows queued equal to synced.
- **Why 0.553 and not sqrt(2)** (CLAIMED): the nondeterministic events do not occur on every layer call, so a replay
  diverges from a random, often late, layer. The new test records per-layer profiles, which will show it.
- **Residual chain** (pre-norm, MoE, BF16 residual add: the model's MoE block): the same perturbation, or flips on every
  layer, gives 2.3e-2 on the MoE output and 1.5e-2 on the residual stream at layer 60 (T8). Per-layer gain is about 1.46
  at T8 and 1.18 at T256: about 60x less divergence than the raw chain.
- **Representative?** The raw chain feeds each MoE output straight into the next MoE: no norm, no residual, and the same
  map 60 times (every layer has the same weights and the same routing relative to its block). It measures that map's
  chaos, not the model. The residual variant adds the model's norm and residual structure. Attention, per-layer weights
  and trained weights are not modelled; the 8-GPU full-depth helper covers real weights.

### Item 2: the startup chain test (fixed before any run; `stage_startup`, `run_chain`)

- **Chains.** Two structures over the 60 prepared layers, each captured as one graph that keeps every layer's output: raw
  (round 11's chain) and residual (`h + MoE(RMSNorm(h))`, BF16 residual). Both run at T8 and T256.
- **Replays.** 20 synced replays (a host sync after each: the A/A baseline of the chain's own nondeterminism), then 20
  queued replays back to back (outputs copied on the stream, one sync at the end).
- **Rule A** (T3's rule, per layer): `Q_l <= 4 x max(S_l, 1e-3)`, where `S_l` / `Q_l` are the synced / queued maxima of
  rel L2 vs synced replay 0. Equal counts make the two maxima exchangeable without a race.
  - c = 4 gives room for sampling the maximum: with every replay nondeterministic, the no-race ratio was about 1.0-1.2
    on the toy and on the calibration below.
  - The floor is 1e-3, the pre-registered single-layer queued-vs-synced bound. MEASURED single-layer nondeterminism is
    <= 4.3e-4 at T1; a rare event in a queued replay but no synced one (the T256 regime: <= 2.5e-5 MEASURED) still has
    to fit.
  - **Gated on the residual chain only.** There a 2.5e-5 event amplified about 100x stays under 4e-3. The raw chain
    amplifies it to O(1), which no floor absorbs (round 11's failure mode), so rule A is reported there.
- **Rule B** (gated on both chains): for every queued replay and layer, its output vs an eager rerun of that layer on the
  replay's own layer-l input must be <= 1e-3, the single-layer bound. Amplification upstream cannot touch it, so it
  catches a race at any layer, including the last layer of the saturated raw chain, which rule A cannot see.
- **Startup PASS** needs all 60 prepares, the four chains finite, rule B on all four, and rule A on the two residual
  chains. Round 11's max-vs-first metric is still reported.
- **Round 13 correction (Sol R12-S2):** the calibration below used a `flip_to` that drew the SAME flip pattern at every
  layer of a replay and did not keep the achieved errors: it is a correlated-perturbation example, and "a fresh flip
  pattern on every layer" is withdrawn. `flip_to` is fixed (Round 13, item 5); not re-run (rules A / B are reported only).
- **Calibration** (MEASURED, `../tests/r12_analysis/chain_rule_calibration.py`, receipt
  `../tests/out/r12_chain_rule_calibration.log`). Setup: the M0c FP64 oracle chain at T8, 40 replays, each with a fresh
  1.32e-4 flip pattern on every layer, split 200 times at random into 20 synced / 20 queued; the statistic is taken on
  each layer's MoE output, as `chain_rule` does.
  - **No race:** the worst ratio over all 60 layers, `Q_l / max(S_l, 1e-3)`, reaches 1.06 (raw) and 1.13 (residual);
    1.18 with a 1e-4 floor. That leaves c = 4 with >= 3.5x margin.
  - **Power, residual chain:** a race zeroing or doubling one 256-column slice of one token row, in the queued replays
    only, gives rule A ratio 90 at layer 1, 10.5 at layer 10, 5.8 at layer 30 and 3.8 at layer 60 (just under c; rule B
    takes it there, the race being about 9e-2 against a 1e-3 bound).
  - **Power, raw chain:** ratio 90 at layer 1, about 1.0-1.3 from layer 10 on (saturated): why rule A is reported there
    and rule B is gated.
  - Synced spread of the MoE output at layers 1 / 10 / 30 / 60: residual 2.5e-4 / 9.8e-3 / 1.7e-2 / 2.5e-2; raw 2.5e-4 /
    0.11 / 1.42 / 1.43.
- **Fixtures** (`../tests/box_fixtures_cpu.py` 24; CPU toy chains: random maps with a per-layer gain, raw and residual,
  +-1-ulp nondeterminism on every layer; and the real `run_chain` with a fake graph that injects a race only into
  replays issued without a host sync):
  - PASS: pure nondeterminism amplified to O(1); a rare event of the MEASURED T256 size, in one queued replay only.
  - FAIL: a race at layer 2, at a middle layer and at the last layer; a NaN; a queued-only 5e-3 error on a deterministic
    chain; fewer than 2 synced replays; races injected into queued replays of the real `run_chain`.
  - Documented limit: a ten-times larger rare event, strongly amplified, fails rule A.

### Item 3: a deterministic small-T merge for M0c (cost only, not built)

The fix needs two changes.
- **Option F (fixed order).** Each share stores (no atomic) its FP32 partial into its own CTA's fixup slot, two per CTA
  (its head and tail unit). The designated finisher, which already waits for the unit's stage count, reads the k slots in
  CTA order and sums them in that order. CLAIMED cost: the finisher's warpgroup reads k - 1 more 2 KB tiles per n-tile
  (k <= 5 at small T), loads issued together, on the phase-end critical path. That is about +1 µs per phase, +1-3 µs per
  launch: about 2-4 % at T8 (87.0 µs) and 1-3 % at T32 (111.3 µs). Nothing changes at T >= 128, which has no >= 3-share
  units. Fixup memory: 2 slots x 132 CTAs x 4 warpgroups x 16 KB, about 17 MB per phase.
- **Option D (exact FP64).** Both merges use `red.global.add.f64` into an FP64 slot. A sum of up to 5 FP32 partials
  whose exponents span less than about 29 bits is exact in FP64, so it is order-independent: deterministic in practice,
  and provably so under that condition. CLAIMED cost: 4x more atomic instructions on the split shares (scalar f64 instead
  of v4.f32) and 2x fixup bytes; small at T8 (12 units).
- (Round 13 correction: the next bullet rests on the withdrawn norm-atomic claim; the norm is already fixed-order.)
- **Both options** also make the norm's per-row sum of squares deterministic: 16 per-unit partials per row, summed in
  unit order by the final pass (or FP64 atomics).
- **Bit-repeatable?** Yes, CLAIMED: in `CUDA_SRC` the other atomics are integer counters and flags. To be MEASURED by the
  soak: synced spread exactly 0 and bit-identical 1.0 at every T.
- **Output match.** Stock is deterministic at T <= 8 (MEASURED), so M0c's T <= 8 nondeterminism is the one property
  stock does not have there: repeated serving runs at c = 1 can differ in greedy tokens where stock's do not. Against
  stock, M0c's systematic difference (vs stock per case: median 4.8e-4, 5.2e-4 at T8; MEASURED, this session's
  numerics) is about 4x its nondeterminism (1.3e-4 at T8), so determinism would mostly fix run-to-run repeatability, not
  agreement with stock. At
  T >= 16 stock itself is nondeterministic (up to 3.2e-4).

### Local preflight and receipts

- **CPU fixtures:** `../tests/out/box_fixtures_cpu_r12.log`, 340/340 OK.
- **Startup stage on the real GPU** (MEASURED, `../tests/out/r12_startup_smoke.log`, `../tests/r12_analysis/startup_smoke.sh`):
  the real `main()` in local plumbing mode (stub kernel, 2 layers, 3 synced / 3 queued replays) gives startup PASS. All
  four chains (raw and residual, T8 and T256) are captured with every layer's output kept; rules A and B give exactly 0,
  as the deterministic stub should.
- **Local preflight A/B/D: NOT RUN.** The launcher refused (`box/local_preflight_r12_blocked.log`): only 2.6 GB were free
  on the repository's disk, and it needs 5 GB. MEASURED at 15:30 UTC: `~/.t3` holds 120 GB (worktrees 68 GB, scratch
  32 GB, userdata 19 GB). Not freed here, since it is T3's data; the check was not bypassed. Run C (build matrix): its
  inputs are unchanged since round 11 (`../tests/out/r12_matrix_inputs.txt`).

## Round 11 changes (after Sol's r10 review `../REVIEW_RS_sol_r10.md`: the r9 blockers CLOSED, one P2 left; ~13:45 UTC)

Box script only, minimal; the modules stay frozen. Round 10 is frozen read-only in `../reviewed_r10/` (`MD5SUMS_R10`).
- **B-R10-1 (Sol).** Round 10 made all five M0c arms mandatory for presence, but the timing evidence still validated only
  stock and the default arm. An invalid non-default configuration, or the A/A arm, could REPORT and PASS without
  medians or ratios.
- **Fix.** `timing_evidence_problems()` is shared by the timing stage and the summary's re-check. At every serving T, in
  the clean rounds and in all rounds (off the box: all rounds), it now requires:
  - for every MANDATORY arm (stock, `m0c`, `m0c_on`, `m0c_swapped`, `m0c_off`, `m0c_aa`): no bad durations, and finite
    positive median / p10 / p90 durations;
  - for every MANDATORY pair (`m0c/stock`, `m0c_aa/m0c`, `m0c_on/m0c`, `m0c_swapped/m0c`, `m0c_off/m0c`): finite positive
    median / p10 / p90 paired ratios.

  The control pairs (`m0/stock`, `m0b/stock`, `m0c/m0b`) stay report only. The old two-arm `MANDATORY` constant is gone.
- **Fixtures (322/322 OK, `../tests/out/box_fixtures_cpu_r11.log`).**
  - The real timing stage is INVALID, exit 3, for: zero `m0c_on`, negative `m0c_swapped`, NaN `m0c_off` and missing
    `m0c_aa` durations, and zero `m0c_aa` durations at T128 only.
  - The summary FAILs for each non-default arm with bad durations and no medians or ratios, for a missing, zero-p10 or NaN
    A/A ratio, an absent configuration ratio, a missing median and a zero p90.
  - The frozen r10 driver REPORTs, exit 0, or PASSes every one of these. Positive control: the control pairs stay
    optional.
- **Run C skipped**, MEASURED unchanged inputs (`../tests/out/r11_matrix_inputs.txt`). The matrix scripts, the three
  modules and every box-driver definition the matrix uses (`ART`, `MRND`, `CONFIGS`, `expected_defines`, `set_arm_a`)
  are byte-identical to round 10. The only changed definitions are `MANDATORY`, `MANDATORY_PAIRS` and
  `timing_evidence_problems`. `local_preflight.sh` gained `M0_PREFLIGHT_SKIP_MATRIX=1` for this, and a run-A check that
  every mandatory arm's median and every mandatory pair's ratio exist at every timed T.

**Local preflight A/B/D: `LOCAL_PREFLIGHT OK`**, MEASURED (receipt `local_preflight_r11.log`; 13:43-13:54 UTC; C
skipped by request, see above):
- **Run A** (`h200/results/m0qual_20261103T134316Z_NvwlA3`): every stage PASS / REPORT with exit 0, QUALIFICATION PASS
  (LOCAL PLUMBING ONLY). Every mandatory arm's median and every mandatory pair's ratio exist at every timed T. The nsys
  check covers the 8 planned ranges, and the small-T norms are complete.
- **Run B:** the injected numerics FAIL exits 1, skips soak and startup, and ends in QUALIFICATION FAIL.
- **Run D:** timing FAIL. Nsys was judged NOT OK from its injected content check, by the launcher and the summary.
  Controls and startup PASS; QUALIFICATION FAIL, exit 1.

## Round 10 changes (after the round-9 reviews: Sol `../REVIEW_RS_sol_r9.md` BLOCKED, Kimi `../REVIEW_RK_kimi_r9.md` OK TO RUN; ~13:00 UTC)

Kimi found no blockers; Sol found three. All three are fixed in the box scripts only; the modules stay frozen (md5s as
round 8). Changed: `m0_box.py`, `run_m0_qual.sh`, `local_preflight.sh`, `PINS.md5`, the fixtures and these notes. Round 9
is frozen read-only in `../reviewed_r9/` (`MD5SUMS_R9`).

### B-R9-1 (P1): local plumbing mode cannot run on box hardware

Local plumbing mode means the stub kernel, reduced sizes and relaxed gates. It now runs only when it is requested
(`--local` / `M0_BOX_LOCAL=1`) AND every visible GPU is verified non-box: not named H100 / H200 / GH200, and not compute
capability 9.0. Otherwise the run is refused with exit 2 before anything runs.
- **Launcher.** GPU names and compute capabilities (nvidia-smi) are read right after the pins, before the tool / docker
  checks and before any results directory exists. Refused: local mode on box hardware, local mode without a visible GPU,
  and `M0_BOX_LOCAL` other than 0 / 1. `--mode-check` prints the decision and stops. `batch_env.txt` now records
  `gpu_all`, `gpu_cc` and `mode`.
- **Every GPU stage process** (`mode_gate`, before its stage directory exists) refuses the same, from torch's view of the
  devices, and refuses the failure-injection hook outside local mode. `env_check()` refuses local mode on box hardware
  independently of FORCE_FAIL; that is the path Sol's probe passed.
- **Stubs and opened bounds** (`stub_source`, `stub_install`, the inf of `tol()`) raise `[path] gate` unless in verified
  local mode, so a direct call cannot reach them on the box either.
- **Summary and nsyscheck** take the mode from the run's records and check it against the recorded hardware:
  - local=1 only on non-box hardware, in `batch_env.txt` and in every stage's own env record;
  - local=0 only on an H200, with every stage env on SM90 and local false;
  - a stage that passed must carry its hardware record.
- **Local identity.** A local run's summary prints `QUALIFICATION PASS (LOCAL PLUMBING ONLY: stub kernel on a non-box GPU,
  not a box qualification)`; REPORT.md and SUMMARY.json carry the mode.

### B-R9-2 (P2): nsys holds exactly the planned ranges

- **`NSYS_PLAN`** fixes the profile independently of the records: on the box every serving T (8, 32, 128, 256) at 30
  replays; locally the launcher's reduced T8 at 3 replays (a fixture ties it to the launcher's `A_NSYS`).
- **Required:** every planned T x every arm. The arms are stock, M0c in its four Arm A configurations plus its A/A arm, and
  M0 / M0b unless recorded UNAVAILABLE.
  - Each range exactly once: NVTX instances = the planned replays; one JSON range record per T naming exactly these arms;
    one gate record per T.
  - The WGS kernel in every FastMoe range (controls included) and Marlin in every stock range, at least once per replay,
    and neither in the other's ranges.
  - No unplanned range or T. Only M0 / M0b may be UNAVAILABLE.
- **Mandatory arms.** Every candidate configuration is now mandatory in timing and nsys (`MANDATORY_ARMS`); `build_arms`
  already raised on any candidate failure.
- **Gate evidence** at every timed / profiled T is checked for every candidate configuration and every control measured
  there, not only the default arm.

### B-R9-3 (P2): the summary re-derives the small-T records

- **Per-row norms.** The pooled small-T record now carries 28 per-row norms (`||out - oracle||` and `||oracle||`) for
  each arm, and stock's against the candidate and against its oracle.
- **Re-derivation.** The summary and nsyscheck recompute every row's rel L2 and the pooled value from those norms, the way
  the stage computes them. They FAIL when:
  - any candidate configuration's row exceeds 5.2e-3 or its pool 1.0e-3;
  - a candidate's record is missing, has the wrong sizes or row count, has unusable norms, or records values that
    disagree with the re-derivation (Sol's recorded 2e-2 worst row over clean norms now FAILs);
  - stock's worst row exceeds 7.5e-3 or its pool 1.5e-3 (box: vs the candidate and the oracle; local: the oracle), or a
    bit share is below 0.90;
  - a control's record fails while that control is measured or not recorded UNAVAILABLE. A failing control is kept only
    when it is UNAVAILABLE and never timed or profiled.

### Sol's r9 fixture note

The r9 "6e-3 row at T = 8" fixture had a batch of 2.06e-3, so it did not isolate the row bound. Round 10's fixture lowers
that row's norm: batch 5e-4 with a 6e-3 row is INVALID on the row bound alone; 5.1e-3 is OK.

### Fixtures: 305/305 OK (`../tests/out/box_fixtures_cpu_r10.log`)

- **Launcher**, with a fake nvidia-smi: `--local` on an H200 (a real run, no `--mode-check`), inherited
  `M0_BOX_LOCAL=1`, `--local --inject-fail`, an H100 without a reported compute capability, a host with a 5070 Ti AND an
  H200, no GPU, and `M0_BOX_LOCAL=true` are all refused with exit 2 and no results directory. Positive controls: local
  on a 5070 Ti, box on an H200.
- **Stage entry and env_check:** H200, H100, no GPU, mixed hosts and the box-mode failure hook are refused before any
  stage directory; the stub (source and install) and the opened bounds are refused in box mode and on an H200.
- **Summary:** every mode / hardware contradiction FAILs; the clean box and local trees PASS, the local one with its
  label.
- **Nsys plan:** each of these FAILs in the summary and in nsyscheck alike:
  - an omitted whole T, an omitted or doubled range, Marlin in each non-default candidate range;
  - an available control omitted, or an UNAVAILABLE control still present;
  - a candidate recorded UNAVAILABLE, an unplanned T, a wrong replay count, the WGS kernel in a stock range, a missing
    `m0c_on` gate record.

  Positive control: an UNAVAILABLE M0b, absent from the profile.
- **Small-T re-derivation:** each case above FAILs in timing and nsys. The real timing stage's own record re-derives
  cleanly, with and without an UNAVAILABLE control.
- **The frozen r9 driver** PASSes Sol's reproductions (a local tree on an H200, Marlin in the `m0c_on` ranges, T256
  omitted, a recorded 2e-2 small-T row); round 10 FAILs each.

### Local preflight (A/B/C/D) and receipts

`LOCAL_PREFLIGHT OK`, MEASURED (receipt `local_preflight_r10.log`; 13:04-13:26 UTC):
- **Run C:** all 18 matrix builds compile (full host + device, sm_90a); receipts in `../tests/out/build_matrix_r10/`.
- **Run A** (`h200/results/m0qual_20261103T131510Z_E4e0k0`): every stage PASS / REPORT with exit 0.
  - The launcher derived local plumbing mode from the card (RTX 5070 Ti, compute capability 12.0), and the summary
    prints `QUALIFICATION PASS (LOCAL PLUMBING ONLY: ...)`.
  - The nsys content check is OK on all 8 planned local ranges (T8 x 8 arms).
  - The small-T records carry 28 per-row norms for every candidate configuration and for stock; stock's pool vs the
    real oracle is 3.95e-4, bit 0.9877.
  - The timing evidence is complete (all-round `m0c/stock` ratios at T8 / T32).
- **Run B:** the injected numerics FAIL exits 1, skips soak and startup, and ends in QUALIFICATION FAIL.
- **Run D:** timing FAIL. Nsys ran and was judged NOT OK from its injected content-check failure, by the launcher and by
  the summary. Controls and startup PASS; QUALIFICATION FAIL, exit 1.
- **Smoke run** of stage 4 alone, before the preflight: `h200/results/m0qual_20261103T130124Z_zteu3K` (PARTIAL, exit 0).
- **CPU fixtures:** `../tests/out/box_fixtures_cpu_r10.log`, 305/305 OK.

## Round 9 changes (after the round-8 reviews `../REVIEW_RS_sol_r8.md`, `../REVIEW_RK_kimi_r8.md`; box script only; ~12:00 UTC)

Both reviews: M0c CLEAN-WITH-RISKS, box batch BLOCKED on B-R8-1 (Sol and Kimi) and B-R8-2 (Kimi). The modules stay frozen
(md5s as round 8). Changed: `m0_box.py`, `run_m0_qual.sh`, `local_preflight.sh`, `PINS.md5`, the fixtures and these
notes. Round 8 is frozen read-only in `../reviewed_r8/` (`MD5SUMS_R8`).

### Item 1 (B-R8-1): stock and the timing evidence fail closed

- **Mandatory arms: stock and M0c** (`MANDATORY`). Neither can be UNAVAILABLE; a failure of either is INVALID (exit 3).
- **Stock capture gate** (`gate_captured`; before any timed or profiled replay; at every timed / profiled T and in the
  T = 1..7 admission of item 2):
  - a 2-D tensor of T rows, shaped and typed like the candidate's, every element finite;
  - within `STOCK_CAPTURE` of BOTH M0c's captured output and M0c's oracle: from 8 rows, batch rel L2 <= 1.5e-3 and
    bit-identical share >= 0.90; every row <= 7.5e-3 at every T; below 8 rows the aggregates are pooled over T = 1..7.
  - These are round 5's stock floors at a perfect stock A/A, fixed now: timing and nsys have no A/A arm.
  - **Basis, MEASURED** (H200 r7 numerics, 420 non-tiny M0c stock-compared cases): stock vs M0c batch max 1.03e-3
    (board@96 7.3e-4), row max 2.87e-3, bit-identical min 0.930 (board@96 0.961); stock vs the M0c oracle batch max
    6.6e-4, row max 2.97e-3, bit-identical min 0.967.
  - **Local, MEASURED** (sm_120 smoke run `h200/results/m0qual_20261103T120052Z_VoQ2u0`, real stock Marlin vs the real
    M0c oracle): batch 6.3e-4 / 4.8e-4 at T8 / T32, worst row <= 1.03e-3, bit >= 0.983; pooled T = 1..7 3.95e-4, bit
    0.988.
  - Off the box (stub kernel) only the stock-vs-oracle comparison is gated; it is real stock vs the real oracle there too.
- **Arms.** Each arm's output must also be shaped and typed like stock and finite before its oracle bounds. From 8 rows,
  its worst row must also be within `_ROW_TOL`, as the module's `_gate` does (round 8 checked only the batch there).
  A control failing any of this is UNAVAILABLE. (Round 10: this round's T8 fixture did not isolate the row bound; see
  "Round 10 changes".)
- **Durations.** `timing_stats` gives an arm with ANY non-finite or non-positive duration no statistics and no pairs; it
  records the arm in `bad_durations`. Nothing is median-filtered silently.
- **Timing evidence** (`timing_evidence_problems`, in the stage AND again in the summary). At every serving T, exactly one
  record with:
  - no bad stock or M0c durations, finite positive stock and M0c medians, and a finite positive `m0c/stock` paired ratio
    (median, p10, p90), in the clean rounds and in all rounds;
  - the gate evidence within the bounds;
  - plus the stage's pooled small-T record.

  Off the box only all rounds count. MEASURED in r8 local run A: a consumer card never runs at its expected clock, so it
  has no clean rounds; that run REPORTed with empty clean-round medians.
- **Nsys.** The launcher's `nsys stats` now also writes `nvtx_kern_sum`, the per-range kernel summary. MEASURED: nsys
  attributes CUDA-graph node kernels to the replay's NVTX range, on the local report and on H200. The H200 case is
  `h200/results/s8d_nsys/s8d_T8.sqlite`: `void okc::moe_fused<(bool)0>(okc::Params)`, a cooperative WGS launch replayed
  from a graph, lands once in each `:okc_iter_N` range. Then `m0_box.py nsyscheck` checks the stage directory. OK only
  with:
  - a non-empty report and three non-empty stats CSVs (MEASURED: an older nsys reading a newer report writes 0-byte
    CSVs);
  - at every profiled T, both mandatory ranges replayed `reps` times;
  - the WGS kernel `okc::moe_fused` (MEASURED H200 name) in every M0c range, stock Marlin in every stock range, and
    neither inside the other's range (so a stock fallback fails);
  - the stage's gate evidence and its small-T record.

  `judge()` reads `nsys_check.json`. The summary re-runs the check and also requires the launcher's check to have passed.

### Item 2 (Kimi B-R8-2): the module's pooled small-T rule before timing and nsys

- **`admit_small_t`.** Before any timed or profiled replay, every arm is captured, as timed, on the T = 1..7 serving
  inputs of the timed layer (`serving_input(t, 96, 4242 + t)`, which include the timed T1 / T4 inputs).
  - Per T, every row is gated.
  - Then all 28 rows are pooled: rel L2 vs the arm's oracle within `_POOLED_SMALL_TOL` 1.0e-3 (`gate_pooled`, as the
    module's `_gate_pooled`).
  - A candidate arm (M0c in any Arm A configuration, or its A/A arm) that fails is INVALID; a control is UNAVAILABLE.
  - Stock's 28 rows are pooled within the stock floors.
- **Nsys** runs the same admission although it profiles no T below 8, so both stages admit the same arms.
- **`MODULE_GATES`** is the box's mirror of the module's bounds (1.2e-3, 5.2e-3, 2.8e-3, 8 rows, 1.0e-3). Every loaded
  module must match it, else `[path] gate`.
- **Correction.** Round 8's "Box side" line said the box applies "the same rule"; it applied only the row half.

### Item 3: must-FAIL fixtures (`../tests/box_fixtures_cpu.py`, 208/208 OK; fixtures 16-19)

- **Gate:** NaN, +Inf, all-zero and one-row-short stock; stock 1.6e-3 off every row (batch floor), one row 8e-3 off (row
  floor), 15 % of elements off (bit share 0.84); a NaN in the candidate's output (INVALID) or a control's (UNAVAILABLE);
  a 6e-3 candidate row at T = 8 (row bound from 8 rows).
- **Real timing / nsys stages** (inert CUDA, `main()`):
  - NaN / Inf / all-zero stock at T32 / T128 / T8, NaN stock at T3 during the admission, and NaN / all-zero stock in
    nsys: each INVALID, exit 3;
  - stock durations zero / negative / NaN / missing, M0c durations zero, and a zero stock duration at T128 only (no ratio
    at one serving T): each INVALID, exit 3;
  - every candidate small-T row at 1.1e-3 (timing with T1 / T4 timed, and nsys) and every M0c A/A small-T row at 1.1e-3:
    INVALID; every M0b small-T row at 1.1e-3: UNAVAILABLE, M0c still timed;
  - the clean positive controls REPORT with an `m0c/stock` ratio at every serving T.
- **The frozen r8 driver REPORTs, exit 0** on the same inputs (the defects): NaN stock (timing and nsys), all-zero stock
  durations, a zero stock duration at T128 only, and every candidate small-T row at 1.1e-3.
- **Summary** never PASSes with:
  - clock-valid shapes without medians or ratios (Kimi's reproduction);
  - a missing ratio at T128, or a zero / negative / missing stock median;
  - recorded bad durations, or missing or out-of-bound gate evidence;
  - a missing or failing pooled record;
  - an EMPTY nsys report, empty stats CSVs, a stock-Marlin M0c range, a missing stock range, a short range count, or a
    failed or missing launcher check.

  Local trees follow the same rules on all rounds. `nsyscheck` agrees.
- **Kept:** the observed single 1.24e-3 T = 1 row passes the gate; 1.24e-3 on row 0 of every T = 1..7 batch (7 of 28
  rows) still passes the pool (7.8e-4).

### Item 4: small-T margins (report only; no rule change)

- **Every prepare record carries `small_t`**, parsed from the module's self-test summary: the worst row of each T < 8
  batch and the pooled value, next to 5.2e-3 / 1.0e-3, with headroom = bound / value (two significant digits, as the
  module prints them). The startup stage records it per layer.
- **Coverage.** Only a rank's first prepare per (device, defines) runs the module's full sweep. Later layers run its short
  sweep (T = 16, 128 and isolation), with no small T, and show "not run". Per-layer small-T margins for those layers
  would need extra GPU work per layer; not added, so the modules and the startup timing stay as reviewed.
- The timing / nsys stages also record their own pooled admission per arm (pooled value, worst row and its T) next to the
  bounds. REPORT.md prints both.
- **Not overclaimed (Sol r8).** The round-8 rule rebalances small-T errors; it does not detect every localized defect.
  MEASURED by Sol: a 4e-3 error on the T = 1 row alone (other rows 1e-4) passes, pooled 7.4e-4. Kimi: 2e-3 passes,
  5e-3 fails the pool (1.039e-3). The H200 data hold only 15 T = 1 rows and 40 T = 4 rows; the bootstrap leans on
  large-T rows.

### Local preflight (A/B/C/D) and receipts

`LOCAL_PREFLIGHT OK`, MEASURED (receipt `local_preflight_r9.log`; 12:03-12:26 UTC; /tmp had 6.4 GB free, and r8's "No
space left on device" did not recur):
- **Run C:** all 18 matrix builds compile (full host + device, sm_90a); receipts in `../tests/out/build_matrix_r9/`.
- **Run A** (`h200/results/m0qual_20261103T121424Z_hDG7Dk`): every stage PASS / REPORT with exit 0, QUALIFICATION PASS.
  - The nsys content check is OK on both mandatory ranges: `m0q/stock/T8` holds 6 x `marlin_moe::Marlin` (2 GEMMs x 3
    replays); `m0q/m0c/T8` holds the stub's kernels and no Marlin.
  - The timing evidence is complete: all-round `m0c/stock` ratios at T8 / T32. The card has no clean rounds; its clock
    rule is reported INVALID (expected 3090 MHz, observed modal 2827 MHz), never gated off the box.
  - The T = 1..7 pool has 28 rows; stock's pool vs the real M0c oracle is 3.95e-4, bit 0.9877.
  - The independent reference equals the module oracle on 20 / 20 cases.
  - Small-T margin records are written. Locally 4 of 7 numerics prepares ran the small-T sweep, whose local stub sizes
    give 3 pooled rows.
- **Run B:** the injected numerics FAIL exits 1, skips soak and startup, and ends in QUALIFICATION FAIL.
- **Run D** (`--inject-fail timing,nsyscheck --stages 4,5,6`):
  - timing FAIL with exit 1;
  - nsys ran (REPORT), and the launcher judged it NOT OK from its content check; the summary flags the same from the
    launcher's `nsys_check.json`;
  - controls and startup PASS; QUALIFICATION FAIL, exit 1.
- **Smoke run** of stage 4 alone, before the preflight: `h200/results/m0qual_20261103T120052Z_VoQ2u0` (PARTIAL, exit 0).
- **CPU fixtures:** `../tests/out/box_fixtures_cpu_r9.log`, 208/208 OK.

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
  - **Round 9 caveat (Sol r8):** this is a rebalancing, not detection of every small-T defect: a 4e-3 error on the
    T = 1 row alone passes (pooled 7.4e-4, MEASURED by Sol). The fixtures above must FAIL; they do not show that every
    wrong small-T kernel fails.
- **Device code unchanged.** `CUDA_SRC` is byte-identical to round 7 for M0, M0b and M0c. The preflight of each
  variant's serving SC6 build vs its round-7 build gives device code IDENTICAL
  (`../preflight/compile_m*_sc6.vs.compile_r7_*.r8.preflight.log`). The M0c token proof still holds.
- **Box side.** The box's pre-timing gate (`gate_captured`) applies the same rule: below 8 rows every row within
  `_ROW_TOL`, from 8 rows the batch bound. The numerics stage's per-case gates are unchanged (fixed inputs; 453/453
  passed). **Round 9 correction (Kimi B-R8-2):** this was only the row half; the pooled 1.0e-3 aggregate was missing
  before timing. Round 9 adds it (`admit_small_t`).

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
   - Run C compiles the box's build matrix (real WGS host + device builds, judge image, CPU only; round 13: 30 builds).
   - Run A runs everything and must end in `QUALIFICATION PASS` with exit 0 (round 9: also the nsys content check on
     both mandatory ranges, the timing evidence, the pooled small-T record and the small-T margin records).
   - Run B injects a numerics FAIL (`--inject-fail numerics --stages 2,3,6`, local only). It must stop the chain (soak and
     startup skipped), end in `QUALIFICATION FAIL` and exit nonzero.
   - Run D injects a timing FAIL and a failed nsys content check (`--inject-fail timing,nsyscheck --stages 4,5,6`): nsys
     must still run and be judged NOT OK from its content check, controls and startup must still PASS, and the batch
     must end in `QUALIFICATION FAIL`.
   ```bash
   M0_MATRIX_KEEP=serving/m0_20261103/tests/out/build_matrix_rN OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 \
     OKC_GPU_MAX_S=5400 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/box/local_preflight.sh
   ```
   It ends with `LOCAL_PREFLIGHT OK|BAD`.
2. **CPU fixtures** (no GPU, no docker): every review finding since round 2 as a must-FAIL plus clean positive
   controls; `--r2` / `--r3` run the old subsets against `reviewed_r2/` / `reviewed_r3/`, where they must turn red.
   ```bash
   CUDA_VISIBLE_DEVICES= .venv/bin/python -I serving/m0_20261103/tests/box_fixtures_cpu.py        # round 13: 385/385 OK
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
   - `--inject-fail` (a comma list of stages, or `nsyscheck`) is refused without `--local`.
   - Round 10: `--local` / `M0_BOX_LOCAL=1` is refused on box hardware; `--mode-check` prints the hardware-derived mode
     (or the refusal) and stops before anything is created.
4. **After fetching** `h200/results/m0qual_<UTC>_<id>/`: `REPORT.md` and `SUMMARY.json` are written on the box.
   Rerun the summary offline with `python3 serving/m0_20261103/box/m0_box.py summary --results <dir>` (no torch needed).

## What it pins and checks before anything runs

- **Pins.** `PINS.md5` (17 files; round 9; **round 13: 19 files** = the four modules M0 / M0b / M0c / M0d, M0d's three
  hook files, the four patches, then as below), checked with `md5sum -c`; any mismatch fails the batch. The round-9 files:
  - the three module artifacts (round 8: M0 `76df71b3`, M0b `bd7e7e94`, M0c `52478b9e`), M0c's three hook files and the
    three patches;
  - `m0_box.py`, `run_m0_qual.sh`, `h200/replica_core.py`, `h200/gpu.sh`, `p4_validity.py`;
  - the MoE board's `reference.py` / `checks.py` / `nvfp4.py`.

  Each stage process re-checks the module md5s, that the PYTHONPATH tree's `muse_spark_fast_moe.py` is M0c's (the
  candidate), and the Arm A switches. Round 9: every loaded module's self-test bounds must equal the box's mirror
  (`MODULE_GATES`). Round 10: before its stage directory, each stage refuses local mode on anything but verified
  non-box hardware (`mode_gate`). It refuses the local fail hook on an sm_90 device, then publishes a server config with the judge's
  overlap flags (all off).
- **Mode (round 10), right after the pins.** The GPU names and compute capabilities decide: box mode needs an H200;
  local plumbing mode is refused on box hardware or without a GPU.
- **Host preflight.**
  - Tools present (now including `python3`, for the launcher's verdict and clock checks); docker usable; the image
    present (never pulled); the GPU is an H200.
  - At least 5 GB free on the repo and on /tmp; the `serving/sglang` tree present.
  - `h200/results` and its `.gpu.lock` writable (an mktemp probe).
  - A container probe: a write / remove in the results dir and a tiny `load_inline` build as the host user.
- **Fresh state.**
  - Results: `mktemp -d h200/results/m0qual_<UTC>_XXXXXX` (never reused).
  - Tree: `/tmp/m0qual_tree_*` = `serving/sglang/python` + M0c's four files, i.e. exactly base a55ab7d + `patch_m0c.diff`
    (M0 and M0b are loaded by path as controls). **Round 13: M0d's four files (`patch_m0d.diff`); M0, M0b and M0c by path.**
  - Build caches: `/tmp/m0qual_cache_*`, fresh, so stage 1 times COLD builds.
  - `batch_env.txt` holds one key per line (`local=`, `stages=`, ...); the summary reads the requested stages there.
- **Clocks.** A P4 100 ms `nvidia-smi` log per stage (`clk_<stage>.csv`), evaluated into `p4.txt` and REPORTED, not
  gated (round 6). Timing is gated by its own per-round NVML clock rule (rounds 6 / 7: an independent expected SM clock,
  every serving T exactly once with enough clean rounds, NVML failures INVALID). Clocks are only logged, never changed.
  Local runs skip P4 (the 5070 Ti boosts); off the box the clock rule is reported only.

## Stages, in decision order (caps are hard, enforced inside each container)

**Chain:** build -> numerics -> soak -> timing -> nsys -> controls -> startup. A stage runs only if every earlier
requested stage is OK:
- PASS with exit 0;
- timing: REPORT with exit 0 (round 7: REPORT only when the per-round NVML clock rule is VALID at every serving T;
  round 9: and with finite positive stock / M0c durations, medians and an `m0c/stock` ratio at every serving T);
- nsys: REPORT with exit 0 and (round 9) a report whose content check passes (`nsys_check.json`).

Round 8: timing and nsys failures fail the batch but skip nothing; only a correctness stage that is not OK skips the
rest.

| # | stage | what (Kimi item) | cap | CLAIMED wall |
|---|---|---|---|---|
| 1 | build | (1) Cold JIT as **8 concurrent "ranks"** racing for torch's build lock (judge torch 2.14: an fcntl flock) on the candidate's default first-layer builds. The build child's CUDA primary contexts. The 8 other builds in parallel (round 7: M0c plain / LUT pairs, the M0 and M0b controls' SC6 pairs). Every build loaded through `prepare_layer` (path gate, its self-test) and run at T = 1, 8, 32, 128, 256, 385; the candidate's 3 prepares gate, the controls' are reported. Stock Marlin's first calls. | 20 min | 7-9 min (MEASURED r6: 7 min) |
| 2 | numerics | (2) Per block: **stock A/A first**. Then M0c (round 7; M0b before it) vs stock and vs the boundary oracle, on the board's synthetic NVFP4 weights with real-format `[E, 2]` global scales, at **all 8 EP offsets**. T = 1, 4, 8, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 383, 384, 385, 768, 1024, plus a **16,384-token prefill**. Routes: skewed, isolation (T = 32 / 128), one-local, hot (T = 128 / 385), uniform, no-local. Activations x 0 / 2^-8 / 2^6 / 2^-20. Both Arm A configurations (swapped at offsets 0 / 224 and on late scales). Early / late scale ranges; plain and LUT layouts (oracle-only). M0 control at offsets 0 / 224; round 7: M0b control at board@96 and late@96, the box's independent reference on every M0b / M0c case. | 35 min | 2-4 min (MEASURED r6: 50 s) |
| 3 | soak | (3) **CUDA-graph capture + 2,000 queued replays vs synced** for T = 1, 4, 8, 16, 32, 128, 256 in both Arm A configurations, each replay with a 512 MiB L2 flush; 16 inputs (no-local, hot, 14 board routings); every synced repeat checked. Then the **mixed run**: two layers with **different weights** sharing one scratch set; graphs at (L1, 8), (L2, 32), (L1, 128), (L2, 256), (L1, 1), (L2, 400) and eager (L2, 16), (L1, 385) in random order, with a 64 MiB side-stream copy every third step; 2,000 steps. Then **prefill** repeats at 383 / 384 / 385 / 400 / 768 / 1024 (50 each) and 16,384 (8). | 30 min | 7-11 min |
| 4 | timing | (6) CUDA-graph replay timing (300 µs gate spin, 512 MiB L2 read, event-timed), order alternating forward / reverse. Arms: **stock, M0 and M0b controls, M0c default (main on / small-T off), on / on, off / on, off / off, M0c A/A** (own load and bank). Round 7: NVML clock read before / after every round. T = 1, 4, 8, 16, 32, 64, 128, 256, 385, 1024 (1,000 rounds at 8 / 32 / 128 / 256, 300 elsewhere) and 16,384 (30). Raw ns in `timing_raw.csv`. Round 9: first the pooled T = 1..7 admission of every arm and the stock capture gate. | 20 min | 3-5 min |
| 4b | nsys | Separate process under `nsys profile`: the same 7 arms at T = 8 / 32 / 128 / 256, 30 interleaved replays each with NVTX ranges `m0q/<arm>/T<t>`; inputs retained and outputs gated before profiling; `nsys stats` CSVs (round 9: plus `nvtx_kern_sum`, then `m0_box.py nsyscheck`; round 10: exactly the planned ranges). | 12 min | 3-5 min |
| 5 | controls | (1) The real SGLang hook in fresh processes: default on -> fast; **master switch off -> stock, no import, no build**; a refused layer -> stock. In-process refusals (bad norm eps, permuted map, expert TP, self-test failure): tensors bit-identical (md5 + pointer), stock output within 1e-3 of pristine stock. **Concurrent-mode guard** (3 flags) refuses before any build. **Build failure** (no nvcc, empty cache): stock now and later, one attempt. **Hang watchdog**: exit 70. 12 checks, all must hold. | 12 min | 3-5 min |
| 6 | startup | (4) **60 freshly loaded layers** in one process (M0c default; offsets cycling over 8): per-layer seconds, the first layer's full sweep, banks, one scratch set; memory at start, after the layers, after graph capture. **60-layer chain graphs** at T = 8 / 256, 20 queued replays vs the first, fail-closed. | 15 min | 3-4 min |

- **Total.** Caps 144 min. Round 7 CLAIMED wall about 33-48 min plus about 3 min of container starts and about 3 min of
  VM boot / sync / fetch (the r6 rerun's batch took 9 of its 10.8 GPU-min). The M0b control adds about 1-2 min (33
  numerics cases, one timing / nsys arm; its builds run in parallel). That is about 40-55 GPU-min of the ~159 left.
- **SC6 eligibility.** MEASURED: real scale bytes 0x44..0x7E on L2 / L31 / L59 (`serving/REAL_WEIGHTS_2026-10-27.md`).
  CLAIMED for the unscanned experts.
- **Real-weight numerics are not possible on this box.** No real-weight shard exists.
- **Intermediate gate/up, SiLU-product and down comparisons are not done.** There is no kernel debug hook. Isolation
  batches, per-row errors and the scaled-activation cases are the substitute.

## Pre-registered pass rules (round 3, fixed 2026-11-03 ~03:50 UTC, before any box run)

- **[path] gate (every stage).** Every candidate (M0c) `prepare_layer` returns its expected (main, small-T) define
  pair: MAIN + PRMT / SC6 by the scale bytes, `-DOKC_WGSDAI=0` where that range's Arm A is off, `-DOKC_MRND=2` (M0b:
  `=1`, M0: absent). A fallback or an unexpected build fails the stage (timing / nsys: INVALID). A control (M0, M0b)
  that falls back is UNAVAILABLE and reported (round 8).
- **Stage 1 PASS** (round 7 counts):
  - all 8 ranks imported both default builds;
  - all 8 other builds succeeded;
  - the candidate's 3 prepares passed the path gate;
  - its 18 forwards (3 x 6 T) and every control forward are finite.
- **Stage 2 PASS** (the candidate M0c gated in every case since round 7, M0b before it; the controls report only). All
  comparisons are fail-closed.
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
  - **Inventory.** Exactly the planned candidate cases (`expected_inventory()`, **453** in the full plan), each once, with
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

  No bit-identity requirement (RUN_TEMPLATE item 11). **Round 13: superseded for the candidate M0d: every synced repeat,
  queued replay, mixed step and prefill repeat must equal its synced reference bit for bit ("Round 13 changes", item 3).**
- **Stage 4: REPORT**, gated by the per-round NVML clock rule (round 7: an independent expected SM clock, every
  serving T exactly once with enough clean rounds, NVML failures INVALID; see "Round 7 changes"; the P4 log is
  reported). **Round 8:** a failing control arm is UNAVAILABLE, not INVALID; timing / nsys failures no longer skip
  controls / startup. **Round 9:** stock and M0c are mandatory: the stock capture gate and the pooled small-T admission
  before any timed replay, and finite positive stock / M0c durations, medians and an `m0c/stock` ratio at every serving T
  (clean and all rounds), re-checked by the summary. Clean-round medians are used.
  - Medians and paired per-round ratios with [p10, p90]. The A/A ratio `m0c_aa/m0c` is the noise band; believe a
    difference only beyond it and the 2 % MoE band.
  - Arm A per range (a proposal for T3's decision):
    - small-T (T = 4, 8, 16, 32): `m0c_on/m0c`, `m0c_swapped/m0c`;
    - main (T = 1, 64, 128, 256, 385, 1024, 16384): `m0c_off/m0c`, `m0c_swapped/m0c`;
    - a default flips only if both beat it beyond the band at every size of its range.
  - Epilogue costs: `m0c/m0b` (stock's first rounding) and `m0b/m0` (its double rounding). Round 13: the candidate is
    M0d; `m0d/m0c` is the cost of determinism, `m0d/stock` the decision ratio.
- **Stage 4b: REPORT** with a report whose content check passes (round 9: both mandatory ranges replayed, the WGS kernel
  in every M0c range, stock Marlin in every stock range). Per-kernel times from `nsys stats`; never the timing number.
- **Stage 5 PASS:** all 12 control checks hold.
- **Stage 6 PASS:** all 60 layers prepare (path gate, no OOM), and both chain graphs are finite and within 1e-3 of
  their first replay. (Round 12: rules A / B. **Round 13: raw and residual chains at T1 / T8 / T32 / T256, every synced
  and queued replay bit-identical to synced replay 0 at every layer and on the final output; rules A / B reported.**)
- **Stage 7 `realscan`: REPORT only.** It runs only with `--real-ckpt DIR`, after the chain, and never changes the exit
  status or the qualification.
- **Verdict sets.** Timing and nsys must say REPORT; every other qualification stage must say PASS (launcher and
  summary alike).

**What the batch does not establish:** real-weight numerics, TP8 / EP8 collectives, full-depth token agreement,
serving-step timing and TTFT, and the per-operation wait table / lane diagrams (the nsys report is kept for that).

## 8-GPU helper (R-K item 5; NOT RUN, not part of this batch)

`full_depth_8gpu.sh` starts fresh servers with the judge's flags: stock A (the reference), the candidate (`--variant`,
default M0c since round 7; **M0d since round 13**), stock B (the A/A), **round 13: a second candidate server (report
only, `pairs` -> `AA.md`)**, and with `--with-graph-off` a candidate graphs-off control. Each serves `full_depth_client.py run` at c = 1, 4, 16, 32.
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
  - The stock tree is every file of base a55ab7d (`git archive`, read-only); the candidate is that tree +
    `patch_<variant>.diff` (default `patch_m0c.diff`).
  - The container name is unique per run. The image ID and the helper / patch md5s go to `run_env.txt`.
- **The script exits 0 only if every arm and both comparisons pass.** A stock A/A mismatch also fails: agreement then
  needs a reviewed decision, never an automatic pass.

## Files

- `run_m0_qual.sh`: host launcher.
- `m0_box.py`: stage driver (`build | numerics | soak | timing | nsys | controls | startup | realscan | summary |
  nsyscheck`).
- `local_preflight.sh`: the local dry run (run C the build matrix; run A with the realscan on a fake checkpoint; run B
  with an injected numerics FAIL; run D with an injected timing FAIL and a failed nsys content check).
- `PINS.md5`: the batch's pinned inputs.
- `full_depth_8gpu.sh`, `full_depth_client.py`: R-K item 5, NOT RUN.
- `../tests/box_fixtures_cpu.py`: CPU bite tests; `../tests/tiny_activation_probe.py` / `.sh`: the stock tiny-input
  probe; `../tests/box_build_matrix.py` / `.sh`: the box's build matrix (18 builds since round 7), full host + device
  compiles.
- Round 6: `../tests/stock_subnormal_probe.py` / `.sh`, the diagnosis of the rerun's FAIL (receipt
  `../tests/out/stock_subnormal_probe.{json,log}`). `../tests/out/build_matrix_r5/`, `build_matrix_r6/` hold the matrix
  receipts.
- Round 7: `../out_m0c/` (the M0c candidate, generated by `../make_port_m0.py`); `../preflight/compile_m0c_*.py` and
  their `.r7.preflight.log`; `../tests/m0c_local_evidence.py` / `.sh` (receipt `../tests/out/m0c_local_evidence.{json,log}`);
  `numerics_capture/` and `../tests/numerics_capture_fixtures.py` (the 8-GPU report-only capture, item 6);
  `../tests/out/build_matrix_r7/` (the 18-build matrix receipts).
- Round 8: `../tests/r8_analysis/`, `../tests/out/r8_*`, `../tests/out/build_matrix_r8/`, `local_preflight_r8.log`.
- Round 9: `local_preflight_r9.log`, `../tests/out/box_fixtures_cpu_r9.log`, `../tests/out/build_matrix_r9/`; frozen r8
  in `../reviewed_r8/`.
- Round 10: `local_preflight_r10.log`, `../tests/out/box_fixtures_cpu_r10.log`, `../tests/out/build_matrix_r10/`; frozen
  r9 in `../reviewed_r9/`.
- Round 11: `local_preflight_r11.log` (A/B/D), `../tests/out/box_fixtures_cpu_r11.log`, `../tests/out/r11_matrix_inputs.txt`;
  frozen r10 in `../reviewed_r10/`.
- Round 12: `local_preflight_r12.log`, `../tests/r12_analysis/`, `../tests/out/r12_*`; frozen r11 in `../reviewed_r11/`.
- Round 13: `../make_port_m0d.py`, `../out_m0d/`; `../tests/m0d_token_proof.py`, `../tests/m0d_preflight_r13.sh` (receipts
  `../preflight/compile_m0d_*.py` / `*.r13.preflight.log`), `../tests/m0d_sass_inventory.py`, `../tests/r13_analysis/`
  (`det_merge_emulation.py`, `flip_to_check.py`); receipts `../tests/out/r13_*`, `../tests/out/box_fixtures_cpu_r13.log`,
  `../tests/out/build_matrix_r13/`, `local_preflight_r13.log`; frozen r12 in `../reviewed_r12/`.
- Results layout: `h200/results/m0qual_<UTC>_<id>/{batch_env.txt, PINS.md5, probe.log, *.command, 0X_<stage>/ or
  0X_<stage>.skipped, SUMMARY.json, REPORT.md, summary.log}`.
  - Each stage directory holds `clk_<stage>.csv`, `<stage>.log`, `exitcode`, `verdict`, `run/stage_<stage>.json` and
    any `run/witness_*.pt`.
  - Numerics adds `run/numerics_rows.pt`; timing adds `timing_raw.csv`, `timing_rounds.csv` (round 6: NVML clock reads
    per round); nsys adds `m0qual.nsys-rep`, `stats_*.csv` and (round 9) `nsys_check.json` / `nsys_check.log`. Every
    stage's `p4.txt` (round 6: reported, not gated).
