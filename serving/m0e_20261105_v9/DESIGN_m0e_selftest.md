# M0e v2 load-time self-test: design, fault policy and residual risk (written 2026-11-05, `date -u` 23:25 UTC)

This replaces `serving/m0e_20261105/DESIGN_m0e_selftest.md` (v1, unchanged) where they differ. Yannic's decisions of
2026-11-05 apply. Changes from v1 are marked **v2**.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate or inference.

## 1. Per layer, at load (all before the checkpoint tensors are freed)

| check | what it proves | what it does not |
|---|---|---|
| preconditions (`admission.check_layer`) | SM90 and fewer than 160 SMs; shapes, dtypes and contiguity; gated SwiGLU without expert TP; EP: rank in [0, size), local x size == global, offset == rank x local, contiguous map, experts outside the rank; weight-first norm, eps 1e-8, gain exactly 1 + bf16(w'); no concurrent-forward server mode | anything about arithmetic |
| inverse repack (`packing.verify_banks`), run **before and after** the kernel calls | **v2 wording:** the bank is a lossless bijection of the native codes and scale bytes of each local expert: each lands exactly once at the documented position, with no loss, duplication, swap or truncation. Its own bit table, K permutation and row order are checked against the packer's (CPU) | that the GPU **interprets** this layout correctly (only the arithmetic checks touch that), and global scales or the norm slot |
| norm known answer | stock's own finalize (the real FP32 torch path, below 32 tokens) and the reference norm agree within one BF16 step per element on six built rows | the kernel's norm (the block gates connect kernel and reference) |
| exact zero without local routes | one launch per build returns exact zeros | other routings |
| block gates, iso1024 (seed 8024), **both builds, production order small then main** | per expert block: \|bias\| < b and excess < e. Main b = 0.130, e = 2.70e-3 (MEASURED margins 3.57x / 8.99x on 21 real items); small from Part A (PREREG section 2) | the blind spots in section 4 |
| **v2: exactly once per build pair per process:** loose mixed-route check, T784 | rows with 0 to 3 local routes in every slot, chunks 384 + 384 + 16 (main -> main -> small): the worst row error over sqrt(H) x the route weight sum is < 2^-4, and rows without a local route are exactly zero | other widths and chunkings (offline scaffolding only) |

**Fail closed.** A nonfinite output, reference or statistic always rejects, as does a block without reference energy.
Comparisons are strict (`<`), so NaN fails. **v2:** an all-empty mixed batch checks exact zero and returns 0 instead of
failing a reduction (fixture D7). The production T784 batch cannot be all-empty.

**Removed from production (offline instead, in `offline/qualify_offline.py`, SCAFFOLDING, NOT COVERAGE, never run):**
- library identity across ranks;
- guard pages;
- graph soaks;
- device-decode known answers;
- the width, routing and handoff matrix;
- the independent global-scale reference;
- the mutant matrix.

**v2:** the eight defects both reviewers found in that file are fixed, but the fixes are unrun. No finding is discharged
by it.

## 2. The exactly-once mixed check (v2)

`admission._MIXED` maps (device index, main defines, small defines) to `attempted`, `passed` or `failed` for the process.

| situation | what happens | fixture |
|---|---|---|
| a layer fails a per-layer check (`run_selftest`) **before** the mixed check ran for its pair | stock for this layer; the pair has **no** state, so no attempt is counted, and the next layer that passes runs the mixed check | M2 |
| the first layer of a pair passes its per-layer checks | the state becomes `attempted`, then the mixed check runs; that layer is admitted only if it passes (`passed`) | M1, M2 |
| the mixed check raises (rejection, or any other exit) | the state becomes `failed`, and that layer keeps stock with the reason | M1, M3 |
| any later layer of a `failed` pair | stock, with the reason "the mixed-route check failed earlier for this build pair", **before** any device work for the self-test; it cannot skip the check | M1 |
| any later layer of a `passed` pair | the per-layer checks only; the mixed check is never repeated | M2 |

**What happens to admitted layers.** This is not a safety fix for them, and nothing admitted is recalled.
- No layer of a pair is admitted before that pair's mixed check has passed, because the first passing layer is the one
  that runs it.
- Layers of **other** pairs that passed their own checks stay fast.
- Ranks decide independently. One rank failing the mixed check while others pass gives a layer that is fast on some
  ranks and stock on others. That is a speed cost (the slowest rank waits), not a correctness issue.

## 3. The mixed threshold: an engineering threshold to be measured (v2, corrects v1 section 2)

The statistic: D = ||out_t - ref_t|| / (sqrt(H) x the row's local route weight sum). The threshold 2^-4 is fixed by the
owner and is **not** changed by this argument. Only the rationale is corrected.

**v1's derivation was wrong in four places:**
- **The arithmetic.** Even granting at most one BF16 step at every rounding point, 2^-7 + 2^-7 + 2^-9 = 0.0176. That
  exceeds 2^-6 = 0.0156 (v1 claimed "about 2^-6"). And the one-step premise is an assumption, not a property shown for
  this kernel.
- **The amplification.** Cancellation in GEMM1, SiLU and GEMM2 can amplify a small difference without limit. No "4x the
  derivation" margin exists.
- **The norm direction.** A normalized route's output has norm **at most** sqrt(H), not at least.
  - So a route with a small output has a small error and also a small signal.
  - No designed defect has a universal lower bound. Dropping a 0.25-weight route can give an arbitrarily small D when
    that expert's output is epsilon-dominated or zero.
  - The v1 "D >= 0.25" and "D >= 0.5 sqrt(2 - 2 rho)" lines are withdrawn.
- **The retained 7.5e-3.** That is realprobe Q3's maximum `row_vs_oracle` (0.007520, L1/r3, T128; MEASURED, retained). It
  is a different statistic on other inputs and widths: plausibility, not transfer.

**What stands instead:**
- Measured values:
  - CPU, synthetic weights with a layer-1-like gain channel, the FP32-accumulation stand-in: clean 9.5e-4; dropped
    second route 0.375; weight rotation 0.726; e -> e + 16: 1.443 (MEASURED, `tests/out/dryrun_probe_cpu.json`).
  - CPU fixtures D1 to D4 (MEASURED, `tests/out/fixtures_cpu.log`).
- On real weights, Part B measures the clean value and all three mutants on every held-out item. These are **required
  negative controls**: a mutant below 2^-4 is a FAIL of the smoke test.
- Until Part B, every real-weight margin is CLAIMED.

## 4. Fault policy (v2 wording)

| event | disposition | layers admitted earlier |
|---|---|---|
| refused precondition, failed check, lossy repack, nonfinite value, CUDA out of memory while packing | this layer keeps stock Marlin | keep the fast path (they passed their own checks) |
| the mixed check failed earlier for this build pair (section 2) | stock, with that reason | keep the fast path |
| build or load failure, a missing or unreadable csrc file, the per-layer deadline | stock, and every later layer of the process keeps stock (latch) | keep the fast path |
| the bank or checkpoint bytes changed while the kernel ran, or a CUDA error that PyTorch raises as `torch.AcceleratorError` | **`FastMoeIntegrityError`: model loading stops** | none is served: the process does not come up |
| **v2:** any other CUDA failure (for example a launcher `TORCH_CHECK` raised as a plain `RuntimeError`) | treated as an ordinary failure of that layer: stock. Not every CUDA failure has one Python type, and this policy does not claim to catch them all as integrity stops | keep the fast path |
| a startup call blocked past the deadline plus 300 s | the watchdog exits the process (code 70) | none is served |
| timer construction or start failure, a fast-module import failure, or an escape from `prepare_layer` | stock for that layer (the caller protects import and call) | unaffected |
| **v2:** a device move or offload after admission (`layer.to(...)` replacing the banks) | **unsupported.** The forward refuses with a `RuntimeError` if the layer's bank buffer is no longer the runner's (5 lines, fixture G4); nothing is served stale | n/a |

**Weight lifecycle (v2, corrected wording).**
- The derived state (two banks, two global-scale vectors, the norm weight) is registered as **non-persistent buffers**
  of the experts layer: in `named_buffers`, not in `state_dict`, and not a copy (G1).
- The four checkpoint-layout parameters are freed after packing, as stock frees them after its Marlin repack (K1).
- **Online weight updates are refused, decided rank-uniformly.** The quantization hook sets
  `_derived_weight_cache_error` on every Marlin experts layer **before** local admission, whenever the fast path may run
  on this setup:
  - the switch is on;
  - CUDA is available;
  - compute capability is (9, 0).

  Every rank of a deployment shares these facts. It is set even when the fast-module import fails, the build fails or
  the layer falls back to stock. So SGLang's own guard (`weight_updater._unsupported_derived_weight_cache_error`)
  refuses the same way on fast, partial-stock and all-stock ranks.
- `restore_weights_before_loading` refuses under the same condition (K3).
- On setups that can never take the fast path (non-SM90, switch off), nothing is refused and stock behaviour is
  unchanged (K2).
- Tested through the real base guard, loaded from a55ab7d5's `weight_updater.py` on simulated ranks (K1 to K3,
  F12 to F14), not by a string search.
- **Not claimed:** that derived banks are refreshed. They are not; that is why updates are refused.

## 5. Residual risk, stated openly

The block and mixed gates are statistical. **These defects pass them (MEASURED on retained real-weight data or CPU
fixtures):**

| defect | passes because | measured statistic vs bound |
|---|---|---|
| **four grid steps on one row's largest channel** | dilution over 32 rows | \|bias\| 3.3e-5 vs 0.130; excess 9.4e-4 vs 2.7e-3 (fixture C3, retained L59.r2 row) |
| **balanced one-step errors**, half away from zero and half toward, on every significant element | excess is zero within one step; bias cancels | \|bias\| 0, excess 0 (fixture C3) |
| a dense defect of about one step on one row (Q-row) | inside the legitimate single-row common-mode shifts (up to 1.35 steps, MEASURED) | best separation 1.05x (gate batch, MEASURED) |
| a semantic error shared by kernel and reference: global-scale column, stock first rounding, activation model | both sides compute the same wrong thing | not testable by a self-test; the offline mutant now demonstrates it with distinct gate / up scales (scaffolding, unrun) |
| a GPU misreading of a layout the inverse proves lossless | the inverse checks the bytes, not the kernel's reading of them | only the arithmetic gates; device-decode known answers are offline scaffolding |
| a defect only at token widths, routings or chunkings not run at load | not run | offline scaffolding only |
| a defect only on real activations or routing | Gaussian inputs only | end-to-end agreement only |
| corruption after startup | no runtime check | none |

**Yannic's decision (2026-11-05):** the first two rows are accepted as long as they are stated openly. Reliance is on
real agreement checks, with no 8-GPU planted-defect test. Nothing in this design detects them.

**False fallbacks.**
- MEASURED: on 21 failure-enriched items, the gates' clean maxima sit 3.57x (bias) and 8.99x (excess) below the bounds.
- The 20-item held-out smoke test bounds the per-item rate only at 13.9 %.
- Each fallback costs CLAIMED 0.24 to 0.51 % of a stock step, from Kimi's model on the measured single-GPU ratios.

**Agreement with stock: not addressed.** MEASURED: M0d's dominant-flip rate is 2.13x stock's (gate batch C3); the
M0d-vs-stock bit share median is 0.990 (realprobe Q3).

## 6. Startup cost

- MEASURED (M0d, realprobe2 logs): repack 0.20 s per layer, short self-test 0.30 s.
- New per layer:
  - two inverse passes: CPU 23 s for one full 32-expert SC6 layer (MEASURED, a CPU fixture), GPU unmeasured;
  - iso1024 through both builds (1 + 32 launches) and its FP64 reference;
  - the norm known answer;
  - two empty launches.
- New once per process: the T784 mixed check.
- CLAIMED: about 0.6 to 1.2 s per layer, 40 to 70 s per rank over 60 layers, plus the first build (168 s MEASURED for the
  two SC6 libraries).
- **v2:** the box run records per item the inverse and reference times per call, torch peak allocated / reserved, and
  NVML samples. Those will replace this estimate.
