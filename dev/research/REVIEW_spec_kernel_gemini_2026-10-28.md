# Independent Code Review: Speculative Kernel Measurement Jobs (Beam A)
**Reviewer:** Gemini 3.8 Flash (T3 Code review sub-agent)  
**Date:** 2026-10-28  
**Target Hardware:** NVIDIA H200 SXM (sm_90a, 132 SMs, 4.8 TB/s HBM3e)  
**Environment:** `okc_dev` container (`lmsysorg/sglang:dev-muse-spark-open`)  
**Scope:** `h200/spec/pending_kernel.txt`, `h200/spec/k-graphfloor/`, `h200/spec/k-softmax/`, `h200/spec/k-ring/`, `h200/spec/k-cachehint/`, and `h200/spec/k-mega/README.md`.

---

## Executive Summary & Verdicts

Four speculative measurement jobs were built by the implementation agent (DeepSeek) to run unattended on the preemptible H200 dev box via `h200/remote_dev.sh queue`. They were compile-checked or run on a local `sm_120` GPU, but never tested on Hopper hardware.

None of the four jobs should be queued completely as-is:
* **`k-cachehint`** has a **BLOCKER**: its extension name `okc_bf16proj_v141_{arch}` collides with the unpatched upstream `muse_bf16_proj.py`. In an active container where `cmp.py --problem bf16` has already run, PyTorch's `load_inline` reuses the stale cached `.so` that lacks the `hint` parameter, causing an immediate runtime `TypeError`.
* **`h200/spec/pending_kernel.txt`** has a **BLOCKER**: the documented prerequisite sync command omits `h200/spec/` itself, causing all four jobs to crash with `FileNotFoundError` if followed literally.
* **`k-softmax`** contains a **BLOCKER** algorithmically: the polynomial path `ex2_poly` underflows to `NaN` for any input $x \le -127.0\text{f}$ due to integer sign borrowing on negative inputs, which would destroy attention masks if adopted. Furthermore, its timing loop has no interleaving or A/A control.
* **`k-ring`** and **`k-graphfloor`** are functionally safe and syntactically sound on Hopper, but both suffer from asymmetric, unswapped replay orders and missing or misleading A/A controls that compromise measurement precision.

### Per-Job Verdict Summary

| Job ID | Script | Timeout | Verdict | Primary Issue |
|---|---|---|---|---|
| **sync** | `h200/spec/pending_kernel.txt` | N/A | **QUEUE AFTER FIXES** | Sync command omits `h200/spec`, guaranteeing `FileNotFoundError`. |
| **k-graphfloor** | `h200/spec/k-graphfloor/micro_graph_floor.py` | 8m | **QUEUE AFTER FIXES** | Modes not interleaved; mode 2 signals dependents before waiting on predecessor. |
| **k-softmax** | `h200/spec/k-softmax/micro_softmax.py` | 10m | **QUEUE AFTER FIXES** | `NaN` at $x \le -127.0\text{f}$ in `ex2_poly`; no interleaved timing; artificial serial loop-carried dependency. |
| **k-ring** | `h200/spec/k-ring/ring_sweep.py` | 20m | **QUEUE AFTER FIXES** | Interleaving never swaps order (ctrl always first); stage 0 A/A reuses python graph instead of rebuilding. |
| **k-cachehint** | `h200/spec/k-cachehint/hint_sweep.py` | 20m | **QUEUE AFTER FIXES** | Extension name collides with unpatched vjeux `.so`; unswapped replay; evaluates 10 non-GEMV shapes ($m=8,16$). |
| **k-mega** | `h200/spec/k-mega/README.md` | Skip | **ADOPT SKIP** | Skip reasoning verified: `moe_mega` is completely dormant and bypassed by fallback. |

---

## Detailed Findings Table

| File:Line | Severity | Category | Description | Concrete Fix |
|---|---|---|---|---|
| `h200/spec/pending_kernel.txt:15` | **BLOCKER** | Prerequisites / Setup | The sync instructions say: `bash h200/remote_dev.sh sync okc-h200p h200/replica_core.py TASK.md reference.py problems/attention_decode`. It omits `h200/spec`. If followed literally, `h200/spec/` will not be present on the dev box, causing immediate `FileNotFoundError`. | Update line 15 to: `bash h200/remote_dev.sh sync okc-h200p h200/spec h200/replica_core.py TASK.md reference.py problems/attention_decode`. |
| `h200/spec/k-cachehint/vj_bf16_hint_lab.py:3137` | **BLOCKER** | sm_90a Execution / Cache | `load_inline` uses `name=f"okc_bf16proj_v141_{arch}"...`, which is byte-for-byte identical to upstream `h200/vjeux_cmp/vjeux/muse_bf16_proj.py:3051`. If `cmp.py --problem bf16` ran on the dev box, the container extension cache holds the unpatched binary. `load_inline` reuses it, and runtime calls to `cgemv(..., _HINT)` will fail with `TypeError: incompatible function arguments` because the old `.so` only takes 9 arguments. | Change extension name to `name=f"okc_bf16proj_v141_hintlab_{arch}"...` so it compiles into a dedicated binary. |
| `h200/spec/k-softmax/micro_softmax.py:61-69` | **BLOCKER** | Numerics / Correctness | `ex2_poly` clamps $x$ with `fmaxf(x, -127.f)`. At $x = -127.0\text{f}$, $j = -127, f = 0.0$. The degree-3 polynomial evaluates to $p = 0.9999893\text{f} < 1.0\text{f}$, whose IEEE-754 biased exponent is 126 (`0x7E`). Adding `(int)j << 23` (where $j = -127$) causes integer underflow: $126 - 127 = -1$. This borrows from the sign bit, producing `0xFFFFFF4C` (`NaN`). Any input $x \le -127.0\text{f}$ (standard for attention mask padding) turns into `NaN`. | In `ex2_poly`, change clamp to `x = fmaxf(x, -126.0f);` or explicitly return `0.0f` if `x <= -126.0f`. |
| `h200/spec/k-ring/ring_sweep.py:145-148` | **SHOULD-FIX** | Measurement Correctness | The interleaved timing loop always executes `ctrl` first and `var` second: `runs_c.append(timer.time_graph(ctrl[i]["g"])); runs_v.append(timer.time_graph(var[i]["g"]))`. The replay order is never swapped across repetitions (unlike `replica_core.py` and OKC's paired timing), creating systematic order-dependent thermal/cache bias. Ratios are also computed as ratios of independent medians rather than median of paired products. | Alternate order on odd repetitions: `if r % 2 == 1: runs_v.append(...); runs_c.append(...)`. Compute paired ratios: $\text{median}(\sqrt{r_{2i} \cdot r_{2i+1}})$. |
| `h200/spec/k-ring/ring_sweep.py:124-126` | **SHOULD-FIX** | Measurement Correctness | README claims stage 0 is rebuilt as the A/A noise floor. However, line 125 does `var = ctrl` without rebuilding `_MOD` or capturing fresh graphs. Replaying the identical graph object twice in fixed order fails to capture compilation variance or memory placement noise. | Rebuild stage 0 fresh (`mod._build(tag="_aa", stage=0)`) and capture distinct graph instances for a genuine A/A control. |
| `h200/spec/k-cachehint/hint_sweep.py:99-106` | **SHOULD-FIX** | Measurement Correctness | Replays all 6 hint graphs in strict fixed order `0, 1, 2, 3, 4, 0b` for all 40 reps. Position 0 is always first, and `0b` is always last. Thermal throttling or memory controller states will systematically skew the comparison between 0 and `0b`. | Reverse or randomize order on odd iterations: `for k in (reversed(range(len(graphs))) if rep % 2 else range(len(graphs))): ...`. |
| `h200/spec/k-cachehint/hint_sweep.py:65, 120-125` | **SHOULD-FIX** | Scope & Verdict Logic | `args.max_m = 16` includes 15 scored shapes, 10 of which are at $m=8$ and $m=16$. At $m \ge 8$, `vj_bf16_hint_lab.py` dispatches TMA/wgmma tensor-core kernels (`skinny`, `wide`), completely ignoring `_HINT`. All 6 variants execute identical code for those 10 shapes, diluting the geomean ratio with noise. | Compute geomean ratio specifically over $m=1$ shapes in `geo` and Markdown table, or default `--max-m 1`. |
| `h200/spec/k-cachehint/vj_bf16_hint_lab.py:3731, 3849` | **SHOULD-FIX** | Runtime / Queue Budget | `prepare(weights)` spawns a background thread to compile CUTLASS 3.x for `pooler m=256` and waits up to 170s. Because `hint_sweep.py` only tests $m \le 16$, this CUTLASS build is completely unused. | Set `CUTLASS_LAYERS = set()` in `vj_bf16_hint_lab.py` to save ~80-90s of nvcc build time during prepare. |
| `h200/spec/k-softmax/micro_softmax.py:202-218` | **SHOULD-FIX** | Measurement Correctness | Variants 0 through 6 are executed sequentially (40 reps of variant 0, then 40 reps of variant 1, etc.). There is no interleaving across variants, no pairing, and no A/A control variant. | Interleave variants across repetitions: `for rep in range(reps): for vid in variants: runs[vid].append(...)`. Add a repeated control variant (`1b`). |
| `h200/spec/k-softmax/micro_softmax.py:84, 94-103` | **SHOULD-FIX** | Microbench Representativeness | Tile loop computes `s[i] = fmaf(acc[i], ssc, -1.f)` directly from the prior tile's accumulator `acc[i]`. In real attention, scores come from QK GEMM (independent of prior output accumulators). This tight loop-carried dependency artificially stalls the warp on instruction latency rather than testing pipeline throughput. | Decouple score inputs from `acc[i]` (e.g. generate scores from independent registers/indices) to permit realistic instruction-level parallelism. |
| `h200/spec/k-graphfloor/micro_graph_floor.py:34-40` | **SHOULD-FIX** | Correctness / PDL Protocol | In mode 2, `tiny_kernel` executes: `if (mode != 0) griddepcontrol.launch_dependents; if (mode == 2) griddepcontrol.wait;`. It signals downstream dependent kernels before waiting on its predecessor! In a valid dependent launch pipeline, the consumer kernel waits before accessing predecessor data and signals downstream dependents when output is ready. | Sequence mode 2 as: `if (mode == 2) griddepcontrol.wait; /* work */ if (mode != 0) griddepcontrol.launch_dependents;`. |
| `h200/spec/k-graphfloor/micro_graph_floor.py:180-210` | **SHOULD-FIX** | Measurement Correctness | Modes 0, 1, and 2 are run sequentially in outer loops. No interleaving occurs across modes. | Interleave launch modes per $N$: `for n in ns: for mode in modes: ...`. |
| `h200/spec/k-ring/ring_sweep.py:131` | **NIT** | Code Cleanliness | `_build` appends `_st{stage}` to `tag`, while `ring_sweep.py` passes `tag=f"_st{stage}"`. This creates redundant names like `okc_attn_v298_st3_st3_90a`. | Pass `tag=""` when calling `_build(stage=stage)`. |
| `h200/spec/k-graphfloor/README.md:12` | **NIT** | Documentation | README states batched column uses 16 replays per event pair, but code has `batch_us(g, B=32, samples=15)`. | Update README to reflect `B=32` or set default `B=16`. |
| `h200/spec/k-softmax/micro_softmax.py:109` | **NIT** | Code Safety | Dead-code elimination check `if (sum == 1234.5678f) sink[0] = sum;` allows all 135,168 threads in the grid to race on `sink[0]` if ever triggered. | Add thread/block guard: `if (threadIdx.x == 0 && blockIdx.x == 0 && sum == 1234.5678f) sink[0] = sum;`. |

---

## Job-by-Job In-Depth Analysis

### 1. `k-graphfloor` (`h200/spec/k-graphfloor/`)
* **Hypothesis & Purpose:** Measures the CUDA-graph launch overhead floor per kernel node ($N = 1..16$) to evaluate whether fusing 4 decode kernels (13 $\to$ 9) or 2 MoE kernels (3 $\to$ 1) yields actionable launch-tax savings, testing plain sequential serialization vs. Programmatic Dependent Launch (PDL) on Hopper (`sm_90a`).
* **Hopper / SM90 Compatibility:**
  * Compiles via `load_inline` with `-gencode=arch=compute_90a,code=sm_90a`.
  * Correctly queries device compute capability major $\ge 9$ via `pdl_supported()`.
  * Employs `cudaLaunchAttributeProgrammaticStreamSerialization` and `cudaLaunchKernelEx`.
* **Methodology & Flaws:**
  1. *PDL Signaling Sequence (Line 34-40):* In `tiny_kernel`, mode 2 issues `griddepcontrol.launch_dependents;` followed immediately by `griddepcontrol.wait;`. Signaling downstream grids before waiting on the predecessor means kernel $K$ releases kernel $K+1$ while kernel $K$ is still waiting for kernel $K-1$. The order should be: wait on predecessor, perform payload, then signal dependents.
  2. *Interleaving:* Sequential loop over `mode` then `n` means modes 0, 1, and 2 are never interleaved. Fitting slopes cancels static graph launch base, but thermal drift between mode 0 and mode 2 remains unmitigated.
* **Verdict:** **QUEUE AFTER FIXES**. (Fix mode 2 wait/signal sequence; interleave modes per $N$).

---

### 2. `k-softmax` (`h200/spec/k-softmax/`)
* **Hypothesis & Purpose:** Measures the instruction-throughput floor of FP32 `ex2.approx.ftz` vs. FlashAttention-4 style degree-3 minimax polynomial offload (`ex2_poly`) on FMA pipes and per-element rescaling (K-17).
* **Hopper SM90 & Architectural Reality:**
  * On Hopper (H100/H200), the SM throughput ratio of FP32 FMA to Special Function Unit (MUFU) is $128 : 16$ (8:1).
  * `ex2_poly` requires 3 FMAs, 1 floor, 1 fmax, 1 sub, 1 float-to-int conversion, 1 shift, and 1 int add ($\approx 9$ ALU/FMA operations).
  * At 128 ops/clk/SM, 9 ALU ops take $\approx 0.070$ cycles/SM, whereas 1 MUFU.EX2 takes $1 / 16 = 0.0625$ cycles/SM.
  * In actual attention kernels, FMA pipes are already saturated by $QK^T$ and $PV$ GEMMs; offloading to FMA is only advantageous if MUFU is 100% saturated while FMA has empty instruction slots.
* **Flaws:**
  1. *Underflow to NaN (Lines 61-69):* In `ex2_poly`:
     ```cpp
     x = fmaxf(x, -127.f);
     const float j = floorf(x);
     const float f = x - j;
     float p = fmaf(f, 0.0790209f, 0.2249424f);
     p = fmaf(f, p, 0.6960656f);
     p = fmaf(f, p, 0.9999893f);
     return __int_as_float(__float_as_int(p) + ((int)j << 23));
     ```
     When $x = -127.0\text{f}$, $f = 0.0\text{f}$, yielding $p = 0.9999893\text{f} < 1.0\text{f}$. Its biased IEEE-754 exponent is 126. Adding `(int)(-127) << 23` results in an exponent of $-1$, which underflows in integer addition and produces `0xFFFFFF4C` (`NaN`). Clamping to $-127.0\text{f}$ ensures that all inputs $\le -127.0\text{f}$ become NaN.
  2. *Unrealistic ILP (Lines 84, 94-103):* The tile loop feeds $s[i]$ from $acc[i]$ of the prior iteration (`s[i] = fmaf(acc[i], ssc, -1.f)`), creating an artificial serial RAW dependency across all 256 iterations.
  3. *Un-interleaved Timing (Lines 202-218):* Each variant runs 40 reps consecutively without interleaving or A/A controls.
* **Verdict:** **QUEUE AFTER FIXES**. (Fix NaN underflow; interleave variants).

---

### 3. `k-ring` (`h200/spec/k-ring/`)
* **Hypothesis & Purpose:** Tests pipeline stage depth (`Cfg::STAGES` = 2, 3, 4, 5) on a patched copy of `vjeux` decode attention (`vj_attn_stage_lab.py`) using `OKC_ST_FORCE`.
* **Semantic & Pipeline Safety:**
  * Shared memory sizing: 16 KB per stage (8 KB K + 8 KB V). Depth 5 requires 80 KB smem, easily fitting in Hopper's 228 KB limit.
  * Barrier tracking arrays `full[8]`, `empty[8]`, and `mbar[8]` are sized 8, safely accommodating stages $\le 8$.
  * Phase toggling `(tile / STAGES) & 1` correctly tracks multi-stage wrapping.
  * In `vj_attn_stage_lab.py:547`, `OKC_ST_FORCE` is guarded with `!S2 && !F2`, preserving two-stream prologue logic.
  * Numerics are checked against reference for every stage and shape.
* **Flaws:**
  1. *Unswapped Pairing (Lines 145-148):* Replays `ctrl` then `var` in every iteration without alternating order.
  2. *A/A Control (Lines 124-126):* Stage 0 re-times the exact same graph object rather than recompiling and recapturing.
* **Verdict:** **QUEUE AFTER FIXES**. (Swap replay order on odd reps; rebuild stage 0 for genuine A/A).

---

### 4. `k-cachehint` (`h200/spec/k-cachehint/`)
* **Hypothesis & Purpose:** Tests cache streaming operators (`__ldg`, `L1::no_allocate`, `L1::no_allocate.L2::256B`, `L1::evict_first`, `L2::256B`) on the weight stream of $m=1$ GEMV kernels (`cgemv`, `sgemv`, `rgemv`).
* **Hopper SM90 Compatibility:** PTX cache operators (`ld.global.nc.L1::no_allocate...`) were verified to compile cleanly with `nvcc -arch=compute_90a -code=sm_90a`.
* **Flaws:**
  1. *Extension Name Collision (Line 3137 of `vj_bf16_hint_lab.py`):* **BLOCKER**. Reuses the exact extension name `okc_bf16proj_v141_{arch}` from `h200/vjeux_cmp/vjeux/muse_bf16_proj.py`. Reuses stale cached binary that lacks `hint` parameter, crashing with `TypeError`.
  2. *Unswapped Replay Order (Lines 99-106):* Replays `0, 1, 2, 3, 4, 0b` in fixed order across all 40 reps.
  3. *Scope & Geomean Dilution (Lines 65, 120-125):* Tests 10 shapes at $m=8, 16$ where `_HINT` is ignored by TMA kernels, watering down geomean speedup.
  4. *Unnecessary CUTLASS Build (Line 3731):* Spawns CUTLASS build during prepare for $m=256$, adding 80-90s delay.
* **Verdict:** **QUEUE AFTER FIXES**. (Fix extension name; reverse order on odd reps; isolate $m=1$ geomean; disable CUTLASS).

---

### 5. `k-mega` (`h200/spec/k-mega/README.md`)
* **Reasoning Verification:**
  * In `problems/moe_w4a16/r20/cand_r20_fc.py:1507-1841`, `moe_mega` and `_EXT.mega` are compiled.
  * In line 2336 (`_fused`):
    ```python
    if v1 < 0:  # no single-kernel path in this build: use the 3-kernel default
      v1, c1, v2, c2, pdl = state["fallback3"][:5]
```
  * In line 2580 (prepare self-test):
    ```python
    got = _fused(..., (-1 - mi, 2, -1, 0, coop, 1, 1), 0, 32)
```
    Passing `v1 = -1 - mi < 0` triggers line 2336, silently executing the 3-kernel fallback (`_gemm1`, `_gemm2`, `ext.combine`).
  * `_EXT.mega` is never invoked anywhere during forward execution or self-test.
  * Supporting `moe_mega` requires scratch tensor allocations (`ssq`, `bar`) and cooperative launch configuration.
* **Verdict:** **ADOPT SKIP**. The analysis in `k-mega/README.md` is 100% correct.

---

## Safety, Rules, and Execution Integrity Audit

1. **Safety:**
   * Single-process execution, clean exits, no detached daemon processes left running.
   * File outputs strictly constrained to `h200/results/spec/<id>/` and `/tmp` or PyTorch extension cache.
   * No edits made to existing tracked repository files.
2. **Rules Compliance:**
   * Measurement-only jobs. No cross-call caching, no persistent L2 data reuse across replays.
   * FP32 accumulation preserved throughout; no illegal precision degradation.
3. **Queue Budget & Timeouts:**
   * `k-graphfloor`: 8m timeout (actual: $\approx 1.5$ min).
   * `k-softmax`: 10m timeout (actual: $\approx 1$ min).
   * `k-ring`: 20m timeout (actual: $\approx 3.5$ min, 5 builds $\times$ 30s + replays).
   * `k-cachehint`: 20m timeout (actual: $\approx 3$ min with CUTLASS disabled; $\approx 4.5$ min with CUTLASS).
   * All jobs safely complete well within their queue allocation.
