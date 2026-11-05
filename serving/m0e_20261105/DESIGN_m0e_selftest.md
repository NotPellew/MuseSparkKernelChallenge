# M0e load-time self-test: design, fault policy and residual risk (written 2026-11-05, `date -u` 21:50 UTC)

Supersedes `serving/m0_20261104_gate/DESIGN_new_selftest.md` where they differ. Yannic's decisions of 2026-11-05 apply.

**Labels:** MEASURED = a named record or command. CLAIMED = estimate or inference.

## 1. Per layer, at load (all before the checkpoint tensors are freed)

| check | what it proves | what it does not |
|---|---|---|
| preconditions (`admission.check_layer`) | SM90 and fewer than 160 SMs; shapes, dtypes and contiguity; gated SwiGLU without expert TP; **EP: rank in [0, size), local x size == global, offset == rank x local, contiguous map, experts outside the rank** (all read from the EP group and the layer, nothing hard-coded except the kernel's compiled 32 / 4096 / 8); weight-first norm, eps 1e-8, gain exactly 1 + bf16(w'); no concurrent-forward server mode | anything about arithmetic |
| inverse repack (`packing.verify_banks`), run **before and after** the kernel calls | the bank holds every native code and scale byte of each local expert exactly once at the documented position: no loss, duplication, swap or truncation. Its own bit table, K permutation and row order are checked against the packer's (CPU) | that the kernel reads this layout correctly (the arithmetic checks do), and global scales or the norm slot |
| norm known answer | stock's own finalize (the real FP32 torch path, below 32 tokens) and the reference norm agree within one BF16 step per element on six built rows: peaked, mean square far below eps, zero (exact zero), one nonzero element, two live slots, dead slots carrying 1e4 weights | the kernel's norm (the block gates connect kernel and reference) |
| exact zero without local routes | one launch per build (T8 small, T40 main) returns exact zeros | other routings |
| block gates, iso1024 (seed 8024), **both builds** | per expert block: \|bias\| < b and excess < e. Main b = 0.130, e = 2.70e-3 (MEASURED margins 3.57x / 8.99x on 21 real items); small from Part A | the blind spots in section 4 |
| **once per build pair per process:** loose mixed-route check, T784 | rows with 0 to 3 local routes, in every slot, chunks 384 + 384 + 16 (main -> main -> small); the worst row error over the route weight sum < 2^-4, and rows without a local route are exactly zero | other widths and chunkings (offline) |

**Fail closed.** A nonfinite output, reference or statistic always rejects, as does a block without reference energy.
Comparisons are strict (`<`), so NaN fails.

**Removed from production (offline instead):**
- X3: identity is covered by the inverse plus the gates; a non-neighbor expert swap is a mutant of the mixed check;
- X5: library identity across ranks;
- X6: guard pages and campaigns;
- X8: soaks;
- the device-decode known answers;
- the width, routing and handoff matrix;
- the independent global-scale and rounding reference;
- the mutant matrix.

All of them live in `offline/qualify_offline.py` (written, NOT RUN).

## 2. The mixed-route bound, from first principles

D = ||out_t - ref_t|| / (sqrt(H) x sum of the row's local route weights).
- Each normalized route output has norm at most sqrt(H).
- If every BF16 rounding point inside a route (gate/up, SiLU product, down, output) differs from the reference by at
  most one step, the per-row error is at most about 2^-7 + 2^-7 + 2^-9, so D <= about 2^-6.
- This ignores multi-step propagation through cancellation, which is rare and measured below 8e-3 per row (MEASURED,
  realprobe Q3 maximum 7.5e-3).
- **Bound: 2^-4**, about 4x the derivation and 8x the measured worst.

**Designed defect signals:**
- dropping the second local route: D >= 0.25 (weights 0.75 / 0.25, or 0.5 / 0.375 / 0.125);
- rotating the weights: D >= 0.5 sqrt(2 - 2 rho) for two experts with output correlation rho;
- swapping an expert: order 1.

**CPU fixture, synthetic weights with a layer-1-like gain channel (MEASURED):**

| case | D |
|---|---|
| clean FP32 model | 1.2e-3 |
| dropped second route | 0.375 |
| weight rotation | 0.75 |
| expert e -> e + 16 | 1.46 |

These margins are CLAIMED for real weights until Part B.

## 3. Fault policy

| event | disposition | layers admitted earlier |
|---|---|---|
| refused precondition, failed check, lossy repack, nonfinite value, CUDA out of memory | this layer keeps stock Marlin | keep the fast path (they passed their own checks) |
| build or load failure, missing or unreadable csrc file, the per-layer deadline | stock, and every later layer of the process keeps stock (latch) | keep the fast path |
| the bank or checkpoint bytes changed while the kernel ran, or any CUDA error (`torch.AcceleratorError`) | **`FastMoeIntegrityError`: model loading stops** | none is served: the process does not come up |
| a startup call blocked past the deadline plus 300 s | the watchdog exits the process (code 70) | none is served |
| timer construction or start failure, a fast-module import failure, or an escape from `prepare_layer` | stock for that layer (the caller protects import and call) | unaffected |

**Fixtures (MEASURED, all pass, `tests/fixtures_cpu.py`):** F1 to F17, G1 to G3.

## 4. Residual risk, stated openly

The block and mixed gates are statistical. **These defects pass them (MEASURED on retained real-weight data or CPU
fixtures):**

| defect | passes because | measured statistic vs bound |
|---|---|---|
| **four grid steps on one row's largest channel** | dilution over 32 rows | \|bias\| 3.3e-5 vs 0.130; excess 9.4e-4 vs 2.7e-3 (fixture C3, retained L59.r2 row) |
| **balanced one-step errors**, half away from zero and half toward, on every significant element | excess is zero within one step; bias cancels | \|bias\| 0, excess 0 (fixture C3) |
| a dense defect of about one step on one row (Q-row) | inside the legitimate single-row common-mode shifts (up to 1.35 steps, MEASURED) | best separation 1.05x (gate batch, MEASURED) |
| a semantic error shared by kernel and reference: global-scale column, stock first rounding, activation model | both sides compute the same wrong thing | not testable by a self-test; owned by the offline independent reference and the mutant matrix's recorded blind spot |
| a defect only at token widths, routings or chunkings not run at load | not run | offline width and handoff matrix |
| a defect only on real activations or routing | Gaussian inputs only | end-to-end agreement only |
| corruption after startup | no runtime check | none |

**Yannic's decision (2026-11-05):** the first two rows are accepted as long as they are stated openly. Reliance is on real
agreement checks, with no 8-GPU planted-defect test. Nothing in this design detects them.

**False fallbacks.**
- MEASURED: on 21 failure-enriched items, the gates' clean maxima sit 3.57x (bias) and 8.99x (excess) below the bounds.
- The 20-item held-out smoke test bounds the per-item rate only at 13.9 %.
- Each fallback costs CLAIMED 0.24 to 0.51 % of a stock step, from Kimi's model on the measured single-GPU ratios,
  because every rank of the layer waits for the stock rank.

**Agreement with stock: not addressed.**
- MEASURED: M0d's dominant-flip rate is 2.13x stock's (gate batch C3).
- MEASURED: M0d-vs-stock bit share median 0.990 (realprobe Q3).

## 5. Startup cost

- MEASURED (M0d, realprobe2 logs): repack 0.20 s per layer, short self-test 0.30 s.
- New:
  - two inverse passes: CPU 23 s for one full 32-expert SC6 layer (MEASURED, a CPU fixture), GPU unmeasured;
  - iso1024 through both builds (1 + 32 launches) and its FP64 reference;
  - the norm known answer;
  - two empty launches;
  - once per process, the T784 mixed check.
- CLAIMED: about 0.6 to 1.2 s per layer, 40 to 70 s per rank over 60 layers, plus the first build (168 s MEASURED for
  the two SC6 libraries).
- Part B records the real admission seconds per item.
