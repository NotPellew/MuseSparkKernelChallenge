# Load-time self-test of the fused NVFP4 MoE path: design, fault policy and residual risk

For the one-build patch, md5 8c74d628c594bf6cc44854312005b360 (written 2026-11-09). This replaces the earlier design
note, which described a two-build patch.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate or inference.

## 1. Per layer, at load (all before the checkpoint tensors are freed)

One build per layer scale format (LUT, PRMT, SC6) serves every token count. Every check below runs on that build.

| check | what it shows | what it does not |
|---|---|---|
| preconditions (`admission.check_layer`) | SM90 with fewer than 160 SMs; shapes, dtypes and contiguity; gated SwiGLU without expert TP; EP: rank in [0, size), local x size == global, offset == rank x local, a contiguous map, experts outside the rank; weight-first norm, eps 1e-8, gain exactly 1 + bf16(w'); no concurrent-forward server mode | anything about arithmetic |
| inverse repack (`packing.verify_banks`), run before and after the kernel calls | the bank is a lossless bijection of each local expert's native codes and scale bytes: each lands exactly once at the documented position, with no loss, duplication, swap or truncation. Its bit table, K permutation and row order are checked against the packer's | that the GPU reads this layout correctly (only the arithmetic checks touch that); global scales and the norm slot |
| norm known answer | stock's own finalize (the FP32 torch path) and the reference norm agree within one BF16 step per element on six built rows | the kernel's norm (the block gates connect kernel and reference) |
| exact zeros without local routes | a T = 8 launch and a T = 40 launch return exact zeros for rows without a local route | other routings |
| block gates on iso1024 (1,024 tokens, 32 rows per local expert, seed 8024) | for every expert block, against an FP64 reference with stock's rounding points: \|bias\| < 0.130 and excess < 2.70e-3. The batch runs twice in this order: as 32 runner calls of one expert's 32 rows (each one launch of 32 tokens), then as one runner call (chunks 384 + 384 + 256). Both runs use the same bounds | the blind spots in section 5 |
| once per build and process: a loose mixed-route check, T = 784 | rows with 0 to 3 local routes in every slot, chunks 384 + 384 + 16 on one scratch set: the worst row error over sqrt(H) x the row's local route weight sum is < 2^-4, and rows without a local route are exactly zero | other widths and chunkings |

**The bounds.** (0.130, 2.70e-3) are the geometric midpoints between the worst clean value and the weakest planted
defect, measured on 21 real-weight (layer, EP rank) items: about 3.6x margin on bias and 9x on excess, each side
(MEASURED earlier on the one-call run). Applying them to the 32-row calls is a design choice: it adds no new constant or
calibration.

On the 20 held-out items of the earlier real-weight run, the same 32-row arithmetic gave a clean maximum |bias| of
0.0351 (0.27 of the bound) and a clean maximum excess of 2.39e-4 (0.09). All 100 planted defects fell at least 3.58x
outside. Those runs used the earlier second build, so the numbers are CLAIMED to carry over. The first real-weight run
of the 32-row calls on the one build is pending.

**Admission log.** A passing layer logs `norm:{n}d empty:0 t1024:b{bias}/e{excess} t32:b{bias}/e{excess}`, plus
`mixed:{stat}` on the first passing layer of each (device, build). A failing block gate logs `iso1024 in one call,
local expert {e}: ...` or `iso1024 in 32-row calls, local expert {e}: ...`. An empty-route failure logs `T8 (or T40)
without local routes did not return exact zeros`.

**Fail closed.** A nonfinite output, reference or statistic always rejects, as does a block without reference energy.
Comparisons are strict (`<`), so NaN fails. An all-empty mixed batch checks exact zeros and returns 0; the production
T = 784 batch cannot be all-empty.

## 2. The once-per-build mixed check

`admission._MIXED` maps (device index, define tuple) to `attempted`, `passed` or `failed` for the process.

| situation | what happens |
|---|---|
| a layer fails a per-layer check before the mixed check ran for its build | stock for this layer. The build has no state yet, so no attempt is counted; the next layer that passes runs the mixed check |
| the first layer of a build passes its per-layer checks | the state becomes `attempted`, then the mixed check runs; that layer is admitted only if it passes (`passed`) |
| the mixed check raises (a rejection, or any other exit) | the state becomes `failed`, and that layer keeps stock with the reason |
| any later layer of a `failed` build | stock, with the reason "the mixed-route check failed earlier for this build", before any self-test device work |
| any later layer of a `passed` build | the per-layer checks only; the mixed check is not repeated |

**What this does not do:**
- **No layer is recalled.** No layer of a build is admitted before that build's mixed check passed: the first passing
  layer is the one that runs it.
- **Other builds stay fast.** Layers of other builds that passed their own checks stay on the fused path.
- **Ranks decide independently.** A layer can be fused on some ranks and stock on others. That costs speed (the slowest
  rank waits), not correctness.

## 3. The mixed threshold

The statistic is D = ||out_t - ref_t|| / (sqrt(H) x the row's local route weight sum). The threshold 2^-4 is an
engineering threshold set from measurements, not a derived bound:
- **No derivation exists.** Cancellation in GEMM1, SiLU and GEMM2 can amplify a small difference without limit, so no
  per-step error analysis bounds D.
- **No defect has a universal lower bound on D.** A dropped route with an epsilon-dominated output changes D by
  epsilon.
- **Measured values.**
  - CPU, synthetic weights with a gain channel, an FP32-accumulation stand-in: clean 1.2e-3; a dropped second route
    0.375; rotated route weights 0.753; a swapped expert 1.459 (MEASURED, `tests/out/fixtures_cpu.log`).
  - On real weights, the held-out run measures the clean value and all three mutants on every item. These are required
    negative controls: a mutant below 2^-4 fails the run.

## 4. Fault policy

| event | disposition | layers admitted earlier |
|---|---|---|
| a refused precondition, a failed check, a lossy repack, a nonfinite value, CUDA out of memory while packing | this layer keeps stock Marlin | keep the fused path (they passed their own checks) |
| the mixed check failed earlier for this build (section 2) | stock, with that reason | keep the fused path |
| a build or load failure, a missing or unreadable csrc file, the per-layer deadline | stock, and every later layer of the process keeps stock (a latch) | keep the fused path |
| the bank or checkpoint bytes changed while the kernel ran, or a CUDA error that PyTorch raises as `torch.AcceleratorError` | `FastMoeIntegrityError`: model loading stops | none is served: the process does not come up |
| any other CUDA failure (for example a launcher `TORCH_CHECK` raised as a plain `RuntimeError`) | treated as an ordinary failure of that layer: stock. Not every CUDA failure has one Python type, and this policy does not claim to catch them all as integrity stops | keep the fused path |
| a startup call blocked past the deadline plus 300 s | the watchdog exits the process (code 70) | none is served |
| a timer construction or start failure, a fused-module import failure, or an escape from `prepare_layer` | stock for that layer (the caller protects import and call) | unaffected |
| a device move or offload after admission (`layer.to(...)` replacing the banks) | not supported: the forward raises `RuntimeError` if the layer's bank buffer is no longer the runner's; nothing is served stale | n/a |

**Kernel waits.** Every wait in the kernel spins without a timeout: mbarrier waits, flag spins between CTAs, the final
pass's completion counters, and named barriers (`csrc/wgs_common.cuh`, "Waits"). Why this is safe:
- The cross-CTA waits need every CTA resident. The launcher guarantees it: a cooperative launch with grid = SM count,
  after a one-CTA-per-SM occupancy check, so a grid that cannot be co-resident fails to launch instead of waiting.
- A hang is bounded outside the kernel: during load by the admission watchdog, after load by SGLang's scheduler
  watchdog (`--watchdog-timeout`, default 300 s).

**Weight lifecycle:**
- **The derived state** (two banks, two global-scale vectors, the norm weight) is registered as non-persistent buffers
  of the experts layer: in `named_buffers`, not in `state_dict`, and not a copy.
- **The four checkpoint-layout parameters are freed after packing,** as stock frees them after its Marlin repack.
- **Online weight updates are refused, and every rank decides the same way.** The quantization hook sets
  `_derived_weight_cache_error` on every Marlin experts layer, before local admission, whenever the fused path may run
  on the setup: the switch is on, CUDA is available, and the compute capability is (9, 0).
  - Every rank of a deployment shares these facts.
  - It is set even when the import or the build fails, or when the layer falls back to stock.
  - So SGLang's own guard (`weight_updater._unsupported_derived_weight_cache_error`) refuses the same way on fused,
    partial-stock and all-stock ranks.
- **`restore_weights_before_loading`** refuses under the same condition.
- **On setups that can never take the fused path** (non-SM90, or the switch off), nothing is refused and stock
  behaviour is unchanged.
- **Not claimed:** that the derived banks are refreshed. They are not, which is why updates are refused.

## 5. Residual risk

The block and mixed gates are statistical. These defects pass them (MEASURED on retained real-weight data or CPU
fixtures):

| defect | passes because | measured statistic vs bound |
|---|---|---|
| four grid steps on one row's largest channel | dilution over 32 rows | \|bias\| 3.3e-5 vs 0.130; excess 9.4e-4 vs 2.7e-3 |
| balanced one-step errors, half away from zero and half toward, on every significant element | excess is zero within one step; bias cancels | \|bias\| 0, excess 0 |
| a dense defect of about one step on one row | inside the legitimate single-row common-mode shifts (up to 1.35 steps) | best separation 1.05x |
| a semantic error shared by kernel and reference: the global-scale column, stock's first rounding, the activation model | both sides compute the same wrong thing | not testable by a self-test |
| a GPU misreading of a layout the inverse proves lossless | the inverse checks the bytes, not the kernel's reading of them | only the arithmetic gates |
| a defect only at token widths, routings or chunkings not run at load | not run. Load runs T = 8, 40, 32-row calls, 384 / 384 / 256 and 384 / 384 / 16 | none at load |
| a defect only on real activations or routing | Gaussian inputs only | end-to-end agreement only |
| corruption after startup | no runtime check | none |

**False fallbacks.** On 21 real-weight items the one-call gate's clean maxima sit 3.57x (bias) and 8.99x (excess)
below the bounds (MEASURED earlier). A 20-item run with no fallback bounds the per-item rate only at 13.9 % (one-sided
95 %).

**Agreement with stock end to end:** not measured yet.

## 6. Width heuristics in the kernel (their basis)

Two heuristics depend on the token count. Both are kept unchanged from the upstream kernel this code derives from
(`keell0renz/muse-open-kernel-challenge`, `kernels/muse_moe_w4a16.py` at commit 34352903):
- **Weight-ring pacing at `p.M <= 64`:**
  - At 64 tokens or fewer, stage n of the weight ring is issued only once stage n - 2 has landed: no three-stage burst
    at the start.
  - Basis: upstream's pacing, from its experiments E371 / E372 (comment in `csrc/wgs_pipeline.cuh`).
- **The per-stage cost tables:**
  - They hold costs by n-tiles (1..8), for phase A and phase B, in relative units.
  - They decide where stream-K splits the work between CTAs. Like the grid size, the split points also fix how each
    unit's FP32 partial sums are grouped.
  - Basis: fitted upstream to measured per-CTA phase times at 96..256 tokens per launch. Upstream then took the phase-A
    table from a tuner run, which its comment reports as faster at 32, 128 and 256 tokens per launch. Both tables are
    copied unchanged and not refitted for serving widths.

## 7. Startup cost

- **The build:** one library per scale format in the process. The first SC6 build took 68 s on one H200 (MEASURED on the
  earlier version, the same kernel source apart from comments and the removed second build).
- **Per layer:** the repack (0.20 s MEASURED earlier), two inverse passes, the norm known answer, two empty-route
  launches, the iso1024 run as 32 + 1 runner calls, and its FP64 reference. CLAIMED about 0.6 to 1.2 s per layer, 40 to
  70 s per rank over 60 layers.
- **Once per process and build:** the T = 784 mixed check.
- **A held-out real-weight run** records, per item, the inverse and reference times, torch peak memory and NVML samples.
  Those will replace the per-layer estimate.
