# Rules audit of patch 79ee7d9d against the 2026-11-11 serving rules (Opus 5.5)

Written 2026-11-11 19:58 UTC (`date -u`) by an independent review sub-agent (Opus 5.5) for T3. Read-only apart from this
file. CPU only. No GPU, no VM, and no okc command other than `okc serve check --help` and `okc serve --help`.

- **Target:** `patch.diff` md5 `79ee7d9d931d8658f699fa49fed5a5e9`, 156,598 B (MEASURED, `md5sum`).
- **Rules (read as data):** `serving/organizer_snapshot_20261111T1940Z/` (llms.txt md5 `f6da0742`, serving_api.json
  `ffccf30d`). Compared with `..._20261110T1646Z/`.
- **Stock tree:** my own depth-1 fetch of `297e54fd105e974cdf401e5b4d20253a22c16f90` in dev-job session
  `20261111T194323-audit-rules20261111-opus-289fb0cf49a1`. The patch applied cleanly to a private copy with `git apply`
  (MEASURED).
- **Labels:** MEASURED = run or read here, with file:line. CLAIMED = inferred, with the basis given.
- **Line references:** `P:n` is a line of `patch.diff`; `S:` paths are stock files under `python/sglang/`.

## Verdict summary

| item | verdict |
|---|---|
| A lossless | **COMPLIANT**, on the reading that FP32 summation order at equal precision is allowed |
| B memory (+2 GB per GPU) | **COMPLIANT**: persistent delta +0.16 GB worst case (-1.35 GB with SC6 on every layer); the run's peak is unchanged because KV is sized after capture |
| C PR quality | **UNCERTAIN**: no workload special-casing and nothing broken; a cleanup request is likely |
| D the check | one check = one rung, c=16 by default; okc 0.7.1 cannot choose a load |
| E other rule changes | nothing blocking. TTFT ≤ 2x "at each load" is now a hard rule, and only c=16 is checkable |
| **Overall** | **UNCERTAIN.** No hard restriction is violated. The PR-quality rule is discretionary, and the patch keeps dead code on purpose to keep the compiled bytes identical |

## What changed in the rules (MEASURED, diff of the two snapshots)

**Added:**
- "lossless: no lower precision, approximations or skipped work beyond what stock SGLang does";
- launch flags may be changed, except a fixed list;
- at most 2 GB more GPU memory per GPU than stock;
- maintainers' input will be used in choosing winners.

**Turned into a hard restriction:** TTFT ≤ 2x stock "at each load". It was "can't raise your score".

**Removed from the Restrictions list:**
- "agree with stock nearly as well as it agrees with itself" and "exactly 220 tokens";
- "activations stay BF16 …", "the model has to stay the same model", the DFlash drafter rule;
- the note that prebuilt sgl-kernel binaries aren't rebuilt;
- the top-25 rerun paragraph.

`serving_api.json` `rules.summary` still carries the model, BF16-activation, FP8-KV and DFlash lines.

Checks of the patch against the rules that did not change (MEASURED, script over the added lines):
- 14 files, all under `python/sglang/`, none under `model_loader/`;
- longest added line 367 characters; 156,598 B = 38.2 % of 409,600;
- none of the 5 current forbidden words appears.

## A. Lossless: COMPLIANT

Step by step, stock path (`S:srt/layers/muse_spark/muse_spark_fp4_moe.py:520-560`, Marlin, then the Triton finalize)
against the patch:

**1. FP4 dequantization and block scales**
- Stock: Marlin dequantizes E2M1 codes to BF16 and multiplies by the FP8 block scale with `__hmul2`. The scales are
  re-encoded by `nvfp4_marlin_process_scales` (`S:srt/layers/quantization/marlin_utils_fp4.py:29-44`).
- Patch: `dq4` gives E2M1 × 2^-126 (`P:881-893`). The scale comes from PRMT (bytes 0x08..0x7E), or SC6 (0x40..0x7F and
  PRMT-exact), or an exact LUT (`P:1032-1043`). It is multiplied with `__hmul2` (`P:1822-1823`).
- Both products are exact in BF16: a 2-bit by 4-bit significand product fits in 8 bits, so there is no rounding at this
  step in either path.
- The repack only permutes bytes. `packing.verify_banks` (`P:2290-2330`) proves byte equality of the inverse, at load
  and again after the self-test (`admission.py`, `P:256-262`). It is lossless by construction and checked on device.

**2. Global scales**
- Stock collapses w13's `[E,2]` scale to its gate column (`S:srt/layers/quantization/modelopt_quant.py:2738-2761`),
  rounds it to BF16 (`marlin_utils_fp4.py:521-522`, `.to(param_dtype)`), and applies it as `__hmul2(bf16(acc), gs)` in
  the epilogue (`S:kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:1616,1631`). That is two BF16 roundings.
- The patch uses the same gate column rounded to BF16 (`P:303-306`, `P:284`) and forms
  `bf16(stock_first_round(acc) × gs)` (`P:1620-1621`, `P:1637-1638`). `stock_first_round` (`P:1338-1346`) reproduces
  stock's first rounding at stock's own accumulator scale, 2^-119, including the BF16 subnormal case.
- The product of two BF16 values is exact in FP32, so one RN to BF16 equals `__hmul2`. The rounding points are the same.
- The 1/r gain between the gate and up halves is stock's own approximation, and the patch keeps it unchanged. It is not
  "beyond stock".

**3. Accumulators**
- GEMM1 and GEMM2: `wgmma … .f32.bf16.bf16` (`P:1369-1373` and the following lines) against Marlin's `mma.sync` with an
  FP32 global reduce (`use_fp32_reduce=True`, `muse_spark_fp4_moe.py:479,512`). Both are BF16 × BF16 into FP32, k16 per
  tensor-core instruction.
- The patch's stream-K split partials are FP32 in fixup slots, merged in a fixed order with `add.rn.ftz.f32`
  (`P:1347-1361`, `P:1700-1725`).
- Differences: the K permutation inside a stage and the stream-K grouping. That is summation order only, at equal
  precision.

**4. BF16 rounding points** (stock: `activation.cuh:105-115` and `marlin_template.h:1616-1631`)

| point | stock | patch | same? |
|---|---|---|---|
| gate/up output | BF16 | BF16 (`P:1620-1621`) | yes |
| SiLU × up output | BF16 | BF16 into xB (`P:1622-1624`) | yes |
| down output | BF16 | BF16 (`P:1637-1638`) | yes |
| norm-gain product `bf16(y) × bf16(w)` | FP32 (Triton `x * w`, `S:kernels/ops/moe/muse_spark_post_expert_finalize_triton.py:47`) | FP32 in ybuf (`P:1637`) | yes |
| sum of squares, rsqrt, × topk weight, FP32 sum over slots | FP32, one final BF16 | FP32, one final BF16 (`P:1129-1166`) | yes |

The norm gain is equal by construction: admission requires `1 + bf16(eff - 1) == eff` exactly (`P:422-429`).

**5. SiLU and approximate intrinsics (MEASURED, PTX on CPU, nvcc 13.4.92, sm_90a)**
- Stock's `silu_and_mul` builds with `--use_fast_math` on CUDA:
  - `S:kernels/jit/utils/arch.py:201-204` returns that flag;
  - `S:kernels/ops/activation/activation.py:21-30,103` passes it, and the filtered call Muse uses takes the fast-math
    module;
  - the source is `x / (1.0f + expf(-x))` (`activation.cuh:28`).
- Under fast math, stock compiles to `mul.ftz` → `ex2.approx.ftz` → `add.ftz` → `div.approx.ftz` → `mul.ftz`.
- The patch's `__fdividef(gt, 1.f + __expf(-gt)) * up` (`P:1622`), built with the patch's flags (`-O3`, sm_90a,
  `-lineinfo`, no fast math; `P:604-611`), compiles to `mul` → `ex2.approx` → `add` → `div.approx` → `mul`.
- So it is the same instruction sequence with the same approximations. The only difference is that the patch does not
  flush FP32 subnormals: values below 1.2e-38 survive, where stock flushes them to zero. That is never lower precision.
- Evidence: `<dev-job>/artifacts/fast.ptx`, `nofast.ptx`; source `scratchpad/ptx/silu.cu`.
- The finalize rsqrt is the same MUFU approximation. Stock's Triton kernel compiles to `rsqrt.approx.ftz.f32`,
  `div.full.f32` (for `/4096`, exact) and `fma.rn.f32` (MEASURED: `triton.compile` to PTX for sm_90 on CPU, triton
  3.8.0, `artifacts/triton_ptx_ops.txt`). The patch uses `rsqrt.approx.f32` (PTX above).
- The patch multiplies by `1/HD = 2^-12` and fuses `+ eps` into an FMA. Both are exact, so the result equals stock's.

**6. Router and top-k**
- The router is untouched (the hook runs after `pre_expert_norm`, `P:2935-2944`).
- Top-k weights are FP32 in both (`P:2479`; stock `.to(tl.float32)`). Slots are summed in slot order 0..7, skipping
  non-local slots, in both (`P:1149-1159` against Triton `static_range(TOPK)` with `ids >= 0`).
- One association differs. The patch computes `(s × rs) × y` (`P:1155-1158`, FMA); stock computes `(y × rs) × s`. That
  is one FP32 multiply rounded in a different order.

**7. Skipped work**
- No skipped expert, token or norm. Non-local routes are skipped in both: stock through `expert_map` -1 / `is_ep` and
  the finalize `live` test.
- Padding: the patch pads to 8 rows, stock to Marlin's `block_size_m`. Padded rows never reach the output in either.
- A token with no local route gives exact zeros in both (stock: an empty FP32 sum).
- Inputs longer than 384 tokens are chunked, and every token is computed (`P:2484-2497`).
- No branch on values, and no early exit.

**Drift, and why.** The self-test compares with an FP64 oracle at stock's rounding points.
- Clean real-weight statistics: max |bias| 0.0789 grid steps (bound 0.130) and excess 0.00035 (bound 0.0027) (MEASURED,
  `STAGES.log` stage 3).
- The causes are FP32 accumulation error over K = 4096, and the Hopper tensor-core accumulation behaviour. They
  occasionally flip a BF16 rounding near a tie at the three GEMM and SiLU boundaries, and a flip propagates through
  GEMM2 and the norm.
- Stock has the same sources. In the M0d gate study, stock failed the same oracle gates (12 against M0d's 27) and its
  worst block bias was the same -0.036 (MEASURED earlier, `dev/kb/serving.md:267-269`).
- Against stock bit for bit: stock A/A was bit-exact. M0d's (predecessor) share of output elements bit-equal to stock
  was median 0.990, min 0.892 (MEASURED earlier, `dev/kb/serving.md:260`). For M0e it is unmeasured.
- **Reading.** If "lossless" meant bit-identical to stock, no fused or reordered kernel could pass. The rule names
  precision, approximations and skipped work, and none of those is lower here. **UNCERTAIN only as to how the
  organizers read it.**

## B. GPU memory: COMPLIANT, margin ≥ 1.8 GB on persistent memory

Per GPU at TP8/EP8; each rank holds 32 local experts per MoE layer; 60 MoE layers (CLAIMED, `dev/kb/serving.md:145`).

| item | stock | patch | Δ per GPU |
|---|---|---|---|
| expert weights per layer | Marlin repack 905,969,664 B (codes 512 MiB + 64 MiB scales + 256 + 32) | SC6 banks 880,803,840 B; non-SC6 905,969,664 B (`P:1292-1293`) | SC6: -25,165,824 B/layer, -1.41 GiB over 60 layers; non-SC6: 0 |
| natives kept for fallback? | freed (`muse_spark_nvfp4_moe.py:138-147`) | freed on admission (`P:2980-2987`); a rejected layer runs stock and the natives go to Marlin | 0 |
| shared scratch (once per device) | none | 164,685,344 B (`P:2364-2380`, computed) | +0.165 GB |
| small per-layer buffers | Marlin workspace per layer | global scales 2×128 B + norm w' 8 KiB | ≈0 |
| extension / CUDA context | JIT modules | one more cubin (CLAIMED: a few MB); the build child only compiles (CLAIMED: no context; not measured) | ≈0 |
| MoE activations / graph pool | `cache13+cache2` = T × 196,608 B per call (3.2 GB at T = 16,384; `muse_spark_fp4_moe.py:440-451`) | `out` T × 8 KiB, plus fixed scratch | ≤ 0 (CLAIMED from source) |

**Net persistent:** at most +0.165 GB if no layer is SC6; -1.35 GB if all are (SC6 on 20 of 20 sampled real items,
MEASURED: `h200/results/m0e_20261111T104616Z/raw_results/20_part_b/run/items/*.json`).

**Whole-run peak: unchanged.**
- 297e54fd sizes KV after capture, to leave `pre_model_load_memory × (1 - 0.85)` free
  (`S:srt/model_executor/model_runner_components/kv_pool_runtime.py:66-77`). It calls `empty_cache` before measuring
  (`S:srt/utils/common.py:427-456`).
- So the total GPU use is pinned at the same level as stock. Any persistent delta only shifts the KV token count, by
  0.2-1.3 % of the ~105 GB pool. That pool size is from the tiny model's log, which had 104.73 GB of KV (MEASURED,
  `02b_tiny/*/server.log`).

**Load-time transient.**
- Per-layer admission peaks: 3.06 GiB allocated (4.49 GiB on the first layer, which includes the mixed check); 4.16 GiB
  reserved (4.99 GiB); 0.189 GiB left allocated after each item. So the self-test temporaries are freed (MEASURED,
  stage-3 item JSONs).
- Against stock's repack transient (natives + Marlin copy ≈ 1.7 GiB, CLAIMED), that is about +1 GiB per layer and up
  to about +2.5 GiB on the first layer (CLAIMED estimate).
- It happens while roughly 55 GB of weights are resident, well below the steady state of about 120 GB, so it does not
  raise the run's peak.
- **Residual risk:** only if the organizers measure load-phase deltas. A Python-only mitigation exists: run the FP64
  reference in smaller pieces and call `empty_cache` after admission (kernel bytes change: no).
- No full-node patched memory measurement exists (stage 4 not run).

## C. PR quality: UNCERTAIN

**Workload or load-level special cases.** I found no branch on concurrency, on the draft-token count or on specific
token counts.
- Tuned constants, which affect speed and FP32 grouping only:
  - the stream-K cost tables "fitted … at 96..256 tokens per launch", copied from upstream unchanged (`P:1320-1336`);
  - weight-ring pacing at `M <= 64` (`P:1489`);
  - the chunk of 384 tokens and the job split `SK_T`/`FT_T` (`P:791-793, P:2350`).
- The hard geometry is Muse at EP8 only: 32 local experts, 4096/4096, top-8 (`P:2345-2347`, `P:334-342`). Other EP
  sizes fall back to stock.
- A maintainer would likely ask why the tables were fitted to 96..256 tokens (= c 12..32 × 8 draft tokens). The source
  comment says it plainly.

**Other models, GPUs and quantization.**
- Only `MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin` and `MuseSpark1xFp4Experts._forward_marlin` gain
  hooks.
- They are gated on capability == (9,0) (`P:3022`). Blackwell (TRT-LLM path, or Marlin on SM100) and SM80/89 are
  untouched. Other quantization paths and models are untouched.
- Nit: ROCm gfx90a also reports (9,0). On an explicit `--moe-runner-backend marlin` there, admission would try nvcc and
  fall back, but online updates would still be refused.

**Default-on, and online updates refused on SM90.**
- The switch is default-on (`P:11`), and on SM90 Muse-NVFP4-Marlin it refuses online weight updates (`P:2979`, `P:2995-2998`).
- Stock has the same pattern: default-on Muse switches (`S:srt/environ.py:2026-2028`), and SGLANG_OPT_DEEPGEMM_HC_PRENORM
  (default True, `environ.py:1819`) refusing updates (`weight_updater.py:59-64`).
- Stock Muse Marlin itself deletes the native names and has no restore override, so online updates likely fail there
  already (CLAIMED, not run).

**Size.**
- 156.6 KB: +1,668 Python lines, +1,227 CUDA/header lines, 14 files. The base-file hunks are about 55 lines. It is one
  self-contained package and is reviewable in size.
- What a reviewer will object to:
  1. 29 places keep dead code or fields only so that the compiled SASS stays identical. Examples: the `unused_*`
     Params/Smem fields and "no reader" stores (`P:797-833`, `P:1048`); the overwritten `dq4` stores "because removing
     them changes nvcc 13.0's instruction schedule" (`P:884-885`); the unused scratch regions (`P:2370`).
  2. Its own build system: `load_inline` in a subprocess with a 1,200 s timeout and a watchdog that calls `os._exit(70)`
     (`P:556`, `P:626-700`, `P:462-473`). SGLang's `sglang.kernels.jit.load_jit` is not used.
  3. A per-layer FP64 self-test at every start, with fitted bounds (`P:2525-2545`).
  4. A 65-line attribution block naming unrelated components: attention, bf16 GEMVs, MIT routertail (`P:21-90`).

**Minimal changes**

| # | change | kernel bytes change |
|---|---|---|
| C1 | Delete the dead code kept for SASS identity | **yes**: SASS changes; full stages 1-3 again, with real weights |
| C2 | Guard `_fast_moe_may_run` / `check_layer` with `torch.version.hip is None` | **no** (Python) |
| C3 | Trim the NOTICE to what this code derives from. `build.py` strips the CUDA headers before compiling (`P:567-573`) | **no** |
| C4 (optional, larger) | Port to `kernels/jit/csrc` and `load_jit`; drop the subprocess and the watchdog | **yes**: host launcher and flags change; the device SASS must be re-proved |
| C5 (optional) | Opt-in launch flag instead of default-on (flags are now changeable, but okc 0.7.1 shows no flags option) | **no** |

Under STAGES.md, any byte change restarts at stage 1. For the "no" rows, stages 2-3 are re-runs at low risk; for C1/C4
they are substantive.

## D. The check

- `serving_api.json` `check.rungs` = [{c 16, reps 1, 2 conversations per slot}] (MEASURED). That is the default plan:
  **one check runs c=16 only.**
- `check.users` = [1, 4, 16, 32], with `rungs_by_users` giving c1 reps 3 / 2, c4 reps 3 / 2, c16 reps 1 / 2,
  c32 reps 1 / 1. `deadline_min` 40, `rescore_conversations` 10.
- okc 0.7.1 `okc serve check --help`: `okc serve check <patch.diff> [--no-wait]` only (MEASURED). There is no users
  option and no flags option.
- The documented POST body names only `patch`, `mode` and `flags` (`llms.txt:129`).
- **So a load can be chosen on the server side, but not with okc 0.7.1.** That needs `okc update` (CLAIMED: a newer
  release probably exposes it; not run here) or an undocumented API field (not recommended).
- **Stage 4 will cover:** c=16, 1 rep, 220 tokens and agreement (if the harness still reports them; they are no longer
  listed as restrictions, UNVERIFIED), TTFT ≤ 2x at c=16, and throughput.
- **Stage 4 will not cover:** c=1/4/32, including their now-hard TTFT limit; the memory cap (unless reported); the
  lossless and PR review (manual); held-out conversations.

## E. Other new-rule effects on these bytes

- **TTFT ≤ 2x at each load is now a hard restriction.**
  - Admitted layers have no Marlin weights, so prefill MoE always runs in 384-token WGS launches (16,384-token chunks =
    43 launches per layer).
  - Prefill TTFT is unmeasured on a full server (CLAIMED compute-bound, similar to Marlin). It is checkable only at
    c=16 for now.
- **Launch flags:**
  - `--moe-runner-backend` and `--mem-fraction-static` are not fixed. Changing the first can disable the patch. Raising
    the second spends the +2 GB allowance.
  - TBO/SBO/PD-mux are changeable, and the patch refuses them safely: all layers go to stock (`P:432-450`).
  - `--speculative-num-draft-tokens` is changeable, and the kernel handles any T.
- **Startup is within the 40-minute check deadline (CLAIMED).** The basis: a cold build with 8 racing ranks took 154 s
  (M0d, `dev/kb/serving.md:261`), and admission takes a mean 0.66 s per layer (MEASURED, 20 items).
- **Base and image unchanged** (297e54fd, v0.5.23). Stage 1's apply still holds (MEASURED, my clean `git apply`).
- **The agreement and 220-token sentences left the Restrictions list.** STAGES.md stage 2 and 4 conditions that rely on
  them may get no harness verdict. Keep them as our own gates.

## Not verified here

- No GPU execution of the patch. No full-node memory or TTFT measurement.
- The M0e bit share against stock.
- The organizers' memory accounting.
- Whether a newer okc offers load selection.
