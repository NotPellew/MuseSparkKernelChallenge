# muse_moe_w4a16 on H200: research answer (Opus, independent of moe_kimi.md)

Brief: dev/research/BRIEF_moe.md. Current result is F1 b8e6315041e5495d at 1.589×. The target is 2.3× or better.
Labels:
- **[V]** means verified by reading the source of the exact version (or the exact commit) named.
- **[I]** means inferred: an estimate or reasoning, not read from code.

Downloaded sources (read-only; nothing was executed) are in `/tmp/opus_moe_src/`:
- flashinfer 0.7.0.post1 sdist;
- sgl-project/DeepGEMM @ cbe1727;
- sgl-deep-gemm 0.2.1.post1 wheel;
- Tencent/hpc-ops @ ab1a402;
- humming-kernels 0.1.12 sdist;
- SGLang @ a55ab7d5 (sparse checkout);
- tilelang v0.1.12.

---

## 0. Bottom line and ranked steps

**Q1 in one line.** No in-image library gives an NVFP4-weight × BF16-activation MoE on SM90 that beats our kernels. Each candidate falls short as follows:
- flashinfer `mm_bf16_fp4` is Blackwell-only.
- flashinfer's SM90 W4A16 MoE is MXFP4-only, and converting to it would be lossy.
- DeepGEMM's FP4 and `bf16_mega_moe` paths are SM100/SM120-only.
- hpc-ops is FP8-only.
- sgl_kernel has only INT4×FP8.
- The one real SM90 NVFP4×BF16 grouped GEMM in the image is **humming-kernels 0.1.12**, a Marlin successor. SGLang pins it and so does the base image. From its own H200 numbers it is about as fast as Marlin at small M and has no SwiGLU or combine fusion. It is a reference or A/B point, not a path to 2.3×.

The path to 2.3× is our own kernel:

| # | Step | Shapes it moves | Expected cumulative geo | Difficulty | Locally testable on sm_120? |
|---|---|---|---|---|---|
| S1 | **TMA (cp.async.bulk) weight ring**: 1 producer warp plus mbarrier stages, ≥96–160 KB in flight per SM. This replaces register prefetch and feeds the existing dequant and mma.sync. | all; most at bs1, bs128, bs256 | 1.59 → **~2.08×** [I] | medium-high | yes (bulk copy and mbarrier exist on sm_120) |
| S2 | **CTA-cooperative "dequant-once" units for big shapes**: one CTA = one expert row-block, with *all* the expert's tokens per pass, the x/inter tile in SMEM shared by every warp, and a cost-aware split for hot experts. mma.sync version first ("S2-lite"); wgmma RS optional (S2b). | bs128, bs256, bs32 | **~2.26×** [I] | medium (lite) / high (wgmma) | lite: yes. wgmma: **no**, because sm_120 has no wgmma. |
| S3 | **Start W2 before its dependency.** The K2 producer fills its ring with W2 *before* `griddepcontrol.wait`, or one persistent kernel uses MonoMoE-style per-expert sentinel flags. | bs1 most, then all | **~2.33×** [I] | medium | yes |
| S4 | **Fold the combine (K3) into the W2 epilogue**: per-pair ssq accumulation plus a per-token last-arriver finalize. | all, −1.5…3 µs each | ~2.37× [I] | low-medium | yes |
| S5 | **SASS diet**: hot kernels at 32 KB or less. bs256 K1 is 75 KB today, and the lab measured 32 KB ≈ +2 µs and 128 KB ≈ +31 µs on a cold L2. | bs128, bs256 | ~2.4× [I] | low | n/a |
| S6 | Cheaper in-CTA routing (warp `__match_any_sync`/ballot) plus L2 hints (weights evict_first, x/inter evict_last) | all, ~0.5–1 µs | small | low | yes |
| L | Optional: lossless 5-bit scale code (≤4% of bytes) | memory-bound shapes | +2–4% [I] | medium | yes |

Sensitivity:
- The whole plan rests on S1 reaching **about 3.6 TB/s effective in the GEMM phases**. The lab's pure-read ceiling is 4.2–4.4 TB/s.
- At 3.3 TB/s the plan ends near 2.2×. At 3.9 TB/s it ends near 2.5×.
- So **de-risk S1 first** with lab item L12 (below) before rewriting.

---

## 1. Q1: in-image, callable now (exact versions)

### 1.1 flashinfer 0.7.0.post1 (PyPI sdist = tag v0.7.0.post1)

| Entry point | SM90? | What it is | Verdict |
|---|---|---|---|
| `flashinfer.mm_bf16_fp4`, `prepare_bf16_fp4_weights`, `gemm_bf16_fp4` | **No** [V] | BF16×NVFP4 dense GEMM; backends "cudnn" (cuDNN ≥ 9.23.1) and "cute-dsl" (kernels `dense_gemm_bf16_fp4_sm100.py`, `dense_gemm_bf16_fp4_sm12x.py`). Both backend checks carry `@supported_compute_capability([100, 103, 110, 120, 121])` (`flashinfer/gemm/gemm_bf16_fp4.py` L64 and L98; `mm_bf16_fp4` L215; group size fixed at 16, L57). | Not Hopper. It does run on our local sm_120, so beware false local wins. |
| `cutlass_fused_moe` (TRT-LLM CUTLASS MoE) W4A16 path | **Yes, but MXFP4 only** [V] | Selected when `use_w4_group_scaling=True`, the activation is bf16 and the weight is uint8 (`csrc/fused_moe/cutlass_backend/flashinfer_cutlass_fused_moe_binding.cu` `isWFP4A16Quant` L1528). BF16 activations only (L239–246). Group size is `wfp4a16_group_size = 32` (`csrc/nv_internal/.../include/moe_gemm_kernels.h` L196). The scale type is `float_ue8m0_t` (`.../launchers/moe_gemm_tma_ws_mixed_input_launcher.inl` L182–186). Kernel is SM90 TMA warp-specialized mixed-input with `swap_ab` mandatory (L384–385) and CTA tiles 64/128 × {8…256} × {128,256,512} (`moe_gemm_template_dispatch_tma_ws_mixed_dtype.h` L289–321). It fuses SwiGLU in GEMM1 and the top-k finalize into the GEMM2 epilogue through atomics, which are non-deterministic (`flashinfer/fused_moe/core.py` L1442–1446). | NVFP4 (E4M3 scale per 16) → MXFP4 (E8M0 per 32) is **lossy**, so it breaks the weight rule. Design reference only. |
| `mono_moe` (MonoMoE) | Yes [V] | Single persistent kernel: routing, up-proj with SwiGLU, down-proj, combine. But **FP8 block weights**, a hard-coded shape E=256, N=512, K=2048, and M ≤ 8 (`flashinfer/fused_moe/monomoe.py` L16–23, L43, L252). | Unusable; the best public *design* reference for S3 (see §3). |
| `cute_dsl_fused_moe_bf16` (SM90) | Yes [V] | BF16 weights only; GEMM2 has a fused finalize via `cp.reduce.async.bulk.add` (`fused_moe/cute_dsl/sm90_fused_moe.py` L16–24, L304, L379). | No (weights must stay NVFP4). |
| `grouped_mm_*` | bf16 and fp8 only on SM90 [V] | FP4 variants carry `[100, 103, 110, 120, 121]` (`flashinfer/grouped_mm/core.py` L36, L153, L287, L428). | No. |
| `moe_ep` MegaMoE | SM90 backends are FP8×FP8 only [V] | `moe_ep/backends/mega/kernel/sm90/{fp8_fp8_bf16_pull_cutedsl, fp8_fp8_bf16_push_cuda}`. The directory `kernel_src/sm90/.../moe_nvfp4_swapab/` is in fact SM100 tcgen05 code (`kernel_fc12.py` L3 docstring "for SM100", imports `tcgen05`). | No. |
| cuTile NVFP4 MoE (`fused_moe/cutile/fp4.py`) | No [V] | W4A4 through `ct.mma_scaled` (L1030), which is Blackwell block-scaled MMA. | No. |

### 1.2 deep_gemm 0.2.1.post1+muse.cbe1727 [V]
**What it is.** The judge image's DeepGEMM is sgl-project/DeepGEMM at commit **cbe1727** ("[SM100] MegaMoE: size BLOCK_M from the EP-wide token count", 2026-10-05) plus `docker/muse_spark/deep_gemm.patch`. Sources:
- SGLang a55ab7d `docker/muse_spark/muse-spark.Dockerfile` (the `git checkout --detach cbe1727…` block);
- `apply_deep_gemm_patches.sh`.

The patch touches only `csrc/apis/mega_moe.hpp`, the SM100 bf16/fp8_fp4 mega-MoE impls and the mega layout files. It adds no SM90 code.

**SM90 kernels present** (`deep_gemm/include/deep_gemm/impls/`): `sm90_bf16_gemm`, `sm90_fp8_gemm_1d1d`, `sm90_fp8_gemm_1d2d`, `sm90_fp8_mega_moe`, `sm90_fp8_mqa_logits`, `sm90_fp8_paged_mqa_logits`, `sm90_tf32_hc_prenorm_gemm`, `sm90_mega_moe_pre_dispatch`.

**FP4 operands are rejected on SM90.** `check_ab_fp8_fp4` asserts `kPackedFP4 and (arch_major == 10 or arch_major == 12)` (`csrc/utils/layout.hpp` L61–77). `fp8_fp4_gemm_nt` on arch 9 is FP8×FP8 with float scales only (`csrc/apis/gemm.hpp` L195–213). `fp4_gemm_nt` is an alias of it. `m_grouped_fp8_fp4_*` follows the same rule (gemm.hpp L326–341).

**`bf16_mega_moe`:**
- BF16 weights: `DG_HOST_ASSERT(l1_weights.scalar_type() == torch::kBFloat16)` (`csrc/apis/mega_moe.hpp` L420–421).
- SM100 only: `if (arch_major == 10) … else DG_HOST_UNREACHABLE` (L473–489).
- It also needs a symmetric buffer and a `dist.ProcessGroup` (`deep_gemm/mega/__init__.py`).

**`fp8_mega_moe` (SM90):** FP8 weights (`csrc/apis/sm90_mega.hpp` L158, L171–172).

**`bf16_m_grouped_gemm_nt_masked`:** just an alias of `m_grouped_bf16_gemm_nt_masked` (`deep_gemm/__init__.py` L191), with BF16 weights.

**`cublaslt_nvfp4_gemm_nt`:** cuBLASLt block-scaled FP4, which is Blackwell-class [I].

**Verdict:** nothing usable.

### 1.3 sgl_kernel 0.4.9 [V]
- Source is SGLang `python/sglang/kernels/aot` at a55ab7d, whose `pyproject.toml` says `version = "0.4.9"`.
- MoE ops are `moe_align`, topk, `moe_sum`/`moe_sum_reduce`, FP8 blockwise MoE, and `cutlass_w4a8_moe_mm` (INT4 weights × **FP8** activations, SM90; `csrc/common_extension.cc` L205–221, `csrc/moe/cutlass_moe/w4a8/`).
- No NVFP4 and no Marlin. SGLang's Marlin MoE (our baseline) is a JIT kernel at `sglang/kernels/ops/moe/moe_wna16_marlin.py` → `jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh`.
- In `muse_spark_fp4_moe.py` (L131–146, L576–600), Marlin is SGLang's *only* NVFP4 path below SM100.

### 1.4 hpc 0.0.1.dev0+gab1a402 (Tencent/hpc-ops @ ab1a402) [V]
- `fuse_moe`, `fuse_moe_pertensor_fp8`, `fuse_moe_blockwise(_fp8)` (`src/fuse_moe/entry.cc` L644–690).
- `group_gemm_{blockwise,pertensor}_fp8.cu`; `gemm/sm90/gemm_bf16xfp32.cu`.
- FP8 only, with no 4-bit anywhere.
- Design note: device-side task maps (`count_and_gather.cu` L180: int4 `{group, tile_m, tile_n}` for gate-up and down) and a cp.async small-batch path (`src/fuse_moe/cp_async/`).
- Published: 1.21× over Triton/CUTLASS at TP1/EP8 for FP8 (vLLM blog). Not usable.

### 1.5 humming-kernels 0.1.12 (vllm-project/humming): the only real SM90 NVFP4×BF16 MoE GEMM in the image
**Availability.** [V for the pin; I for "installed"] It is pinned as `humming-kernels[cu13]==0.1.12` in SGLang a55ab7d `python/pyproject.toml` L44, and also in the base `lmsysorg/sglang:v0.5.21` (L44). The muse Dockerfile installs SGLang with `--no-deps`, so the base's copy stays. The lab's library probe did not check it, so **one probe line is needed**: `import humming; humming.__version__`.

**What the code says** (sdist 0.1.12) [V]:
- **Support matrix** (README): BF16 activations on SM80+ with "arbitrary signed FP" weights of 8 bits or fewer; scale types include E4M3; dense and MoE GEMM.
- **NVFP4 schema is native and lossless.**
  - In `humming/schema/modelopt.py`, `ModeloptNvfp4WeightSchema.convert_humming` (L87–129) keeps the uint8 codes, the E4M3 block scales (`bs_dtype=float8e4m3`, `weight_scale_group_size=16`) and a per-expert fp32 `weight_scale_2` of type TENSOR.
  - Its default *input* schema falls back to FP8 activations on SM90, so pass `a_dtype=bfloat16` explicitly.
- **SM90 uses wgmma with swapped operands.** `mma_type` defaults to WGMMA on SM90 (`config/config.py` L146–153). PTX is generated as `wgmma.mma_async…m{n}n{m}k{k}`, with "project's B registers fill the wgmma A operand; project's A smem descriptor fills the wgmma B operand" (`config/mma.py` L232–261). The issue happens in `include/humming/mma/wgmma.cuh` `WGMMA::run` (L143). That is: dequantized weights are wgmma A from registers and tokens are the wgmma N dimension. This is the Machete / TRT-LLM design.
- **MoE modes:** `gemm_type` is dense, indexed, grouped_contiguous or grouped_masked. SGLang's runner uses INDEXED by default (`sglang/srt/layers/moe/moe_runner/humming.py` L56–65, `_run_indexed_gemm` L537+). That mode needs `moe_align`-style sorted_ids/expert_ids and, like Marlin, re-reads an expert's weights per m-block.
- **SM90 heuristics** (`humming/tune/sm90.py` `get_config1`):
  - block_m comes from a *uniform random* routing model over the local experts, up to 176, and is not EP-aware. SGLang feeds it `topk_ids.nelement()`, with the note "TODO: update for EP".
  - block_n is 256 when N > 4096, warp_k is 64, 4 stages, stream-K.
  - **For INDEXED there is no TMA or warp specialization** (L74: these are enabled only `if gemm_type != GemmType.INDEXED`), so it uses the cp.async path.
- **No fused SwiGLU or combine.** There is no activation code in humming, so SGLang's runner adds `moe_fused_mul_sum` and the act kernel.
- **JIT goes through an nvcc subprocess** (`humming/utils/jit.py` L58). That is the same rules exposure as torch `load_inline`.

**Vendor H200 numbers** [V, from `benchmarks/results/h200/dense_n8192_k8192_g0/*.json`]. These are triton `do_bench`, eager, dense 8192×8192, **INT4 with per-channel scale** (no 16-group scale work):

| M | humming W4A16 (µs) | Marlin W4A16 (µs) |
|---|---|---|
| 1–16 | 22.4–22.9 (≈1.5 TB/s) | 23.1–23.7 |
| 64 | 28.1 | 43.2 |
| 128 | 36.0 | 55.8 |
| 256 | 58.8 | 94.7 |

**Estimate for our shapes** [I]:
- **bs1–32:** about Marlin's GEMM time, plus SGLang-style align, act and sum kernels. That lands near the SGLang baseline, which is 1.2–2.1× slower than ours.
- **bs128/256:** with an EP-aware `tuning_config` block_m (the default would copy SGLang's padding bug), the GEMMs might run 1.3–1.6× faster than SGLang's Marlin. That gives roughly 300–400 µs for the pipeline, versus our 279 and 375. At best it is on par with us at bs256.

**Verdict:** not a 2.3× path. At most, time it once in a lab slot at bs128/256 as a sanity point. Its wgmma.cuh and dequant.cuh are readable references for S2b.

### 1.6 Other packages
| Package | Status |
|---|---|
| tilelang 0.1.12 [V] | No MoE W4A16 library op. `examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py` dequantizes into **SMEM** (`B_dequantize_shared`), then does an SS `T.gemm` (L339–373). That is a prefill-style design, it is MXFP4, and it is the wrong shape for decode. |
| CUTLASS DSL 4.8.0, quack 0.6.5, triton 3.8 | Toolkits; no ready SM90 NVFP4×BF16 MoE. [I] Triton's `tl.dot_scaled` on Hopper emulates MX formats (E8M0), not E4M3/16. `triton_kernels` `matmul_ogs` is MXFP4-only, and whether it is installed is unknown. |
| torch 2.14 | `_grouped_mm` is bf16; `_scaled_grouped_mm` on SM90 is FP8 rowwise. [I] |
| cuda-tile 1.6.0rc5 | In the dependency list (flashinfer requirements); its NVFP4 kernels are Blackwell `mma_scaled`. [V for flashinfer usage, I for arch] |

**Hardware fact that matters locally** [V]: `cvt.rn.f16x2.e2m1x2` is compiled only for SM100/101/103/110/120/121 (`3rdparty/cutlass/include/cutlass/float_subbyte.h` L47–56, `CUDA_PTX_FP4FP6_CVT_ENABLED`). The RTX 5070 Ti has it; **H200 does not**. Keep the shift/mask dequant on the H200 path.

---

## 2. Where the time goes (F1 b8e6315041e5495d)

Weights per expert are 28.31 MB (W13 18.87 MB, W2 9.44 MB). Distinct experts come from PLAN.md.

| shape | bytes read once | judge µs | implied GEMM-phase BW (T − 5.5…8 µs fixed) [I] | profile K1 / K2 BW [V from profile txt] | practical ideal (4.3 TB/s + 3 µs) | brief floor |
|---|---|---|---|---|---|---|
| bs1 | 73.6 MB | 36.9 | 2.34 TB/s | 2.0 / 1.7 | 20 | 11.4 |
| bs8 | 249 MB | 88.8 | 2.99 | — | 61 | 37.3 |
| bs16 | 336 MB | 133.0 | 2.65 | — | 81 | 52.5 |
| bs32 | 443 MB | 167.8 | 2.75 | — | 106 | 70.8 |
| bs128 | 654 MB | 279.4 | 2.41 | 1.9 / 1.75 | 155 | 101.3 |
| bs256 | 684 MB | 375.5 | **1.86** | 1.93 / 1.70 | 162 | 108.9 |

Reading of this table:
- The judge's bound counts 0.75× the distinct experts. That is below what must really be read, so use the "practical ideal" column for decisions.
- The lab's pure-read ceiling is 4.2–4.4 TB/s, reached only with ≥32 KB in flight per SM or ≥264 CTAs (RESULTS.md). We run 1.9–3.0 TB/s.
- bs256, bs1 and bs128 have the most headroom.
- bs32's ceiling is low: even the ideal 106 µs is only 1.93×.

At 4.3 TB/s the INT pipe is close to its limit. The element rate is 4.3e12 × 2 / 132 / 1.98e9 ≈ 33 elements/clk/SM. At our 1.375 int-ops per element for E2M1 (5 SHF + 6 LOP3 per 8) plus 0.5 HMUL2 per element, the dequant takes about 45 of the 64 INT lanes per clk. The rest goes to the FMA pipe. So:
- the dequant must stay at about 1 pass per weight element (no per-token-tile re-dequant);
- shifts should be steered to IMAD, which runs on the FMA pipe [I].

This is why S2 matters at bs128/256.

---

## 3. Q2/Q3: techniques, ranked, with implementation steps and per-shape gain

### S1. TMA bulk-copy weight ring (the main lever) [technique V; gain I]
**Why.**
- The lab shows the problem is latency/bytes-in-flight. 132 CTAs × 16 KB in flight reach only 2.0–2.8 TB/s; ≥32 KB/SM reaches 4.2+.
- Today's K1/K2 prefetch into **registers** (`LoadRing<KS,RB,DSS>` in cand_tune3_frozen.py L230–270: 4×16 B codes + 16 B scales per lane per k256 super-step). That ties bytes in flight to register pressure: about 2.5 KB per warp, and most variants have DSS=1.
- The published SM90 designs decouple this with a producer warp issuing TMA into an SMEM stage ring guarded by mbarriers: DeepGEMM, Machete, TRT-LLM mixed-input, MonoMoE, and humming's warp-specialized mode.

**How (concrete).**
1. **Keep the lossless repack.** Make each (expert, 16-row block, K-chunk of 1024) contiguous: 8 KB codes + 1 KB scales, with today's per-lane order. Consumer lanes then read conflict-free with LDS.128: a warp-load is still 512 B contiguous.
2. **CTA layout:**
   - 1 CTA/SM, persistent (grid = 132);
   - 1 producer warp, with one elected lane issuing;
   - 8–12 consumer warps;
   - ring of S stages × 9–36 KB, about 144–200 KB per SM.
3. **Producer loop.** For each unit in the CTA's contiguous unit range (same `decode_task` ordering as now), for each K-chunk:
   - wait on `empty[s]`;
   - `mbarrier.arrive.expect_tx(full[s], bytes)`;
   - `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint` for codes, scales and (small bs) the token rows' x slices;
   - use an evict_first policy for weights and evict_last for x and inter. This is exactly DeepGEMM `ptx::tma_load_1d`, `deep_gemm/include/deep_gemm/ptx/tma.cuh` L84–99. No tensor map is needed because our tiles are pre-packed and contiguous.
4. **Consumers.** Wait on `full[s]` (parity), do LDS.128 → existing dequant → mma.sync m16n8k16, then arrive on `empty[s]`.
   - Intra-CTA split-K over the stage (e.g. 8 warps × 128 K each) plus an SMEM reduction at unit end keeps today's 16-row-block unit granularity.
   - That granularity matters at bs1: 1331 units over 132 CTAs is 92% balanced, while 128-row units would be only 63%.
   - SwiGLU stays fused because gate and up rows share a 16-row block.
5. **K2 is the same engine on W2**, with inter rows as B. It writes y fp32, or uses `red.global.add` for split-K as now.

**Per-shape** (judge µs, assuming 3.6 TB/s in GEMM phases for bs ≤ 32; for bs128/256 S1 alone reaches only about 3.0/2.6 because of the issue/L1 effects in S2):

| shape | before | after S1 |
|---|---|---|
| bs1 | 36.9 | ≈26 |
| bs8 | 88.8 | ≈75 |
| bs16 | 133 | ≈99 |
| bs32 | 167.8 | ≈130 |
| bs128 | 279 | ≈226 |
| bs256 | 375 | ≈271 |

That is a geo of **≈2.08×** [I].

**De-risk first (lab L12, already in BACKLOG):**
- A `load_inline` kernel at 1 CTA/SM with a 1D bulk ring (S = 4…16 × 8–32 KB), cold L2, reading 50/250/700 MB. The target is ≥4.0 TB/s.
- Then the same kernel with a dummy consumer running our dequant plus mma.sync. If that holds ≥3.6 TB/s, commit to S1.

The pending C4 warm/cold result also decides it:
- warm ≪ cold means latency-bound, so S1 is the lever;
- warm ≈ cold means issue-bound, so do S2-lite and the dequant op diet first.

**Difficulty:** medium-high, since the pipeline is new but the dequant and MMA are reused. Locally testable, because sm_120 has cp.async.bulk and mbarrier.

### S2. CTA-cooperative dequant-once units for bs ≥ 128 (and hot experts anywhere) [technique V; gain I]
**Why (bs128/256 run at only 1.86–2.4 TB/s).**
- Today a warp's unit is (expert, row-block group, **token tile ≤ 32**), so a 122-token hot expert is dequantized about 4 times.
- Every warp loads its own B fragments (x/inter) through L1. With RB ≤ 2 (32 rows per warp), x traffic is about 3.56·N/32 times the weight bytes for N tokens.
- That is L1/issue pressure, not DRAM.

Published evidence:
- Machete (H100): "using only mma instructions results in a loss of approximately 37% of peak compute throughput"; the weights go into the A operand from registers via Yᵀ = WᵀXᵀ.
- arXiv 2501.12084: mma on Hopper averages 62.9% of peak.

**S2-lite (mma.sync; do this first; locally testable).**
1. The unit becomes (expert, 128 rows = 8 warps × 16 rows, K-range) over **all** of the expert's tokens, in passes of ≤ 128 tokens (16 n8 tiles; fp32 accumulators = 64 regs/thread).
2. Each warp dequantizes its A fragment once per k16 and issues one mma.sync per n8 tile.
3. B fragments come from a shared SMEM x/inter tile through `ldmatrix`, so all 8 warps share one copy. x is staged per stage by cp.async 16 B, or by bulk copies of each token's contiguous K-slice (a 2·kchunk-byte row) into a padded row-major tile.
4. **Cost-aware splitting** for hot experts. A per-SM weight-only split would put the hot expert's 12 GFLOP on about 5 SMs, which is very bad [I].
   - Give each unit cost = bytes/BW + α·FLOPs/TC with α ≈ 0.3–0.5, and cut the CTA ranges by cumulative cost;
   - or split hot experts into token passes that run back-to-back, so the re-reads hit L2. This is today's `tt`-fastest ordering, kept.
5. **Compute check at bs256:** 19.4 G real MACs, ≈24 G after n8 padding. At about 63% of peak for mma.sync (≈1290 MAC/clk/SM) that is ≈72 µs, below the ≈190 µs of streaming, and about 6% of issue slots. So mma.sync is enough [I].

**S2b (wgmma RS; optional; H200-only validation).**
- The wgmma RS A fragment is exactly 4 stacked mma.sync m16n8k16 A fragments, one per warp at rows 16w…16w+15 [V]:
  - CuTe `GMMA::ALayout_64x16 = ((4,8,4),(2,2,2)):((128,1,16),(64,8,512))` (`cute/atom/mma_traits_sm90_gmma.hpp` L451–452);
  - versus SM80 16x8x16 `((4,8),(2,2,2)):((32,1),(16,8,128))` (`mma_traits_sm80.hpp` L87–88).
  - So **our current per-lane weight layout feeds `wgmma.mma_async.m64nNk16.f32.bf16.bf16` with A in registers unchanged**.
- N can be any multiple of 8 up to 256 (CuTe defines `MMA_64x{8..256}x16_F32BF16BF16_RS`, `cute/arch/mma_sm90_gmma*.hpp`).
- Compile N ∈ {16, 32, 64} and loop passes that reuse the A registers, to keep SASS small.
- B must be in the canonical K-major SMEM layout (128B swizzle in software, `chunk16 ^= row & 7`), or SWIZZLE_NONE core matrices as MonoMoE does for its activations.
- Requires `-arch=sm_90a`, and **cannot be tested on sm_120** (no wgmma).
- References: humming `wgmma.cuh` (L105–157), the TRT-LLM `sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp` collective, and Machete.

**Post-MMA scaling is not worth it** [I]. One wgmma k16 equals one NVFP4 group, but post-MMA scaling costs N/2 FFMA per thread per k16. Pre-MMA HMUL2 costs 0.5 op per element and is cheaper for N ≥ 16. That is why TRT-LLM's kPostMma mode suits MXFP4 group 32 and not this case.

**Per-shape** (on top of S1): bs128 ≈226 → ≈196; bs256 ≈271 → ≈205; bs32 ≈130 → ≈124 (the hot experts there have ≤13 tokens); bs8/16 −1–2 µs. Geo ≈ **2.26×** [I].

**Difficulty:** S2-lite medium; S2b high.

### S3. Overlap W2 streaming with the W13 tail (PDL producer-ahead, or one persistent kernel) [technique V; gain I]
**Why.**
- At bs1 the W2 phase is only 24.5 MB. The lab ramp measured 16 MB → 5.6 µs (3.0 TB/s) and 32 MB → 9.6 µs, so each phase pays its own ramp and drain.
- W2 weights do not depend on K1's output; only the consumers do.

**How (A, cheap).** In K2, the producer warp fills its ring with W2 tiles **before** `griddepcontrol.wait`. Consumers wait. K1 triggers `launch_dependents` early. The lab measured that PDL lets partial-grid kernels overlap (an extra kernel costs 10.4 µs plain versus 1.2–1.8 µs with PDL).

**How (B, MonoMoE design).** One persistent grid of 132 CTAs, one CTA per SM, co-resident:
- Each CTA does its W13 units, then its W2 units.
- A W2 consumer polls a per-expert ready counter. Use a per-expert sentinel rather than a grid barrier, so W2 for expert e starts as soon as e's inter is complete. Meanwhile the producer keeps streaming.
- Counters are reset by launch-parity double buffering, so the kernel is graph-replay safe with a plain launch. This is the MonoMoE design doc: §"Cross-block synchronization", "Site #2 sentinel", "Reset discipline" in `docs/design_docs/monomoe_kernel.md`, tag v0.7.0.post1.
- Its published numbers (PR #3424; the GPU is not stated, Hopper SM90a; FP8, 3.1 MB experts, eager benchmark): m=1 18.5 µs vs CUTLASS 81.2 (4.38×), m=8 62.7 vs 107.3 (1.71×).

**Per-shape:** bs1 −2.5 µs (≈26 → 23.5); bs8, bs16 and bs32 −2 µs; bs128/256 −2 µs. Geo ≈ **2.33×** [I].

**Difficulty:** A is low-medium; B is medium, with deadlock risk if not co-resident (size the grid from occupancy).

### S4. Combine folded into the W2 epilogue [technique V; gain I]
Today K3 costs 2–5 µs after K2 at every shape (profile). The per-expert-output RMSNorm needs the full 4096-wide sum of squares per (token, slot) before weighting, so the fold has two halves:
1. The K2 epilogue writes the unnormalized z = y·(1+w) in fp32 and accumulates a partial ssq per (pair, n-tile) into a small buffer. Writing partials rather than atomics keeps it deterministic.
2. It then `atomicAdd`s a per-token arrival counter. The CTA that completes token t's count sums the ssq partials in fixed order and emits `out[t] = Σ_s g_s·z_s·rsqrt(mean+eps)` in bf16. This is the CUDA threadFenceReduction last-block pattern. The counter is self-reset by the last arriver.

Related prior art:
- TRT-LLM/flashinfer `use_fused_finalize` (atomic, non-deterministic; `core.py` L1442–1446);
- flashinfer SM90 BF16 MoE `cp.reduce.async.bulk.add` (L379).

**Gain:** −1.5…3 µs per shape, about +1.5% geo (most at bs1/8).

**Difficulty:** low-medium.

### S5. SASS size discipline [lab V; gain I]
- On a cold L2, instruction fetch also comes from DRAM. The lab measured a straight-line probe: 32 KB SASS ≈ +2 µs, 128 KB ≈ +31 µs first launch, +11–13 µs second launch in the same graph (RESULTS.md).
- Our bs256 K1 (`k1r2a4m1`) is 75 KB and bs128 adaptive is 50–56 KB (NOTES.md F1).
- Keep inner loops ≤ 32 KB: fewer unrolled adaptive widths, and one runtime-looped N.
- Expected −3…−10 µs at bs128/256 [I, interpolated].

**Difficulty:** low. It is also a free side-effect of S2's compact loop.

### S6. Smaller items
- **Routing prologue.** The lab measured 2–3 µs: prologue graph 6.9–7.9 vs empty 5.0. Use a single-warp ballot or `__match_any_sync` tally over the 32 local experts, as in MonoMoE `prepare_moe_topk` (design doc, "Routing mechanics"). The producer starts issuing as soon as its first unit is known. About −0.5…1 µs per shape.
- **L2 policies on every bulk copy:** weights EVICT_FIRST; x/inter/y EVICT_LAST.
- **Dequant op diet:** steer left shifts to `IMAD.SHL` and right shifts to `IMAD.HI` (FMA pipe), keeping only the LOP3 on the ALU pipe.
- **Do not** switch to CUTLASS's SM90 PRMT-LUT E2M1→BF16 converter (`cutlass/numeric_conversion.h` L3700–3800). It costs about 10 ops per 4 elements, versus our about 1.4 per element plus the folded scale multiply [V count from source].

### L. Lossless scale compression (optional) [I]
- Codes are uniform random and incompressible. E4M3 scales are about 11% of the bytes and concentrated: codes 104–119 cover 98.7% (root NOTES.md).
- A 5-bit code with an exception list saves about 4% of the bytes, so up to +4% on memory-bound shapes.
- Caveat: this is a property of the synthetic generator. Real checkpoints are less concentrated, and the final review reruns held-out data, so it must stay lossless for *any* weights. Treat it as a last-mile item with less upstream value.

### Not recommended (and why)
| Idea | Why not |
|---|---|
| FP8 tensor cores | Activations must stay BF16. |
| Store BF16 or FP8 dequantized weights | Breaks the rule, and is 2–4× the bytes. |
| NVFP4 → MXFP4 for flashinfer's SM90 W4A16 | Lossy. |
| Adopt humming or Marlin | ≈ Marlin at small M (§1.5). |
| TileLang SS-dequant example | Dequantizes to SMEM; prefill design. |
| `cvt.e2m1x2` | Not on SM90. |
| TMA multicast of x across a cluster | x/inter L2→SM traffic is significant only at bs128/256, and S2-lite's shared SMEM tile already cuts it about 8×. At most a few % [I]. |
| Split-K on W13 | Needs a fixup before SwiGLU; intra-CTA split-K in S1 gets the balance without it. |

---

## 4. Per-shape roll-up (judge µs; cumulative; all [I])

| shape (SGLang µs) | now | +S1 | +S2(lite) | +S3 | +S4 | +S5 | final speedup | practical ideal |
|---|---|---|---|---|---|---|---|---|
| bs1 (77.5) | 36.9 | 26 | 26 | 23.5 | 22 | 22 | **3.5×** | 20 |
| bs8 (142.5) | 88.8 | 75 | 74 | 72 | 70.5 | 70.5 | **2.0×** | 61 |
| bs16 (191.6) | 133.0 | 99 | 97 | 95 | 93.5 | 93.5 | **2.05×** | 81 |
| bs32 (204.8) | 167.8 | 130 | 124 | 122 | 120 | 120 | **1.7×** | 106 |
| bs128 (460.0) | 279.4 | 226 | 196 | 194 | 192 | 188 | **2.45×** | 155 |
| bs256 (620.0) | 375.5 | 271 | 205 | 203 | 201 | 195 | **3.2×** | 162 |
| **geo** | 1.59× | 2.08× | 2.26× | 2.33× | 2.37× | **~2.4×** | | ceiling ≈2.8× |

The leader is at 2.33×, which is about 83% of the practical ideal. The table needs about 3.6 TB/s in the GEMM phases. If S1 tops out at 3.3 TB/s, take about 0.15× off the final figure.

Nearby shapes: final review reruns nearby sizes, so a design with no per-bucket special paths (runtime unit lists, a runtime loop over N passes) also protects against "much slower on nearby shapes".

---

## 5. Suggested order of work (given the check budget)
1. **Lab (one lab-only check):**
   - L12 bulk-ring read benchmark (cold L2, 1 CTA/SM, S × chunk sweep);
   - the same with our dequant plus mma.sync consumer;
   - `import humming` probe, and optionally humming INDEXED W13/W2 timing at bs128/256 with an EP-aware block_m.

   This decides S1, and the C4 warm/cold result decides S1 vs S2-lite first.
2. **K1 rewrite to S1** (keep K2/K3); local correctness on sm_120 with harness_local and dev_graphcheck. Then the same engine for K2. One check.
3. **S2-lite** for the bs128/256 buckets, plus the cost-aware split; S5 comes with it. One check.
4. **S3-A** (K2 producer-ahead under PDL), then **S4** (fold K3). One check, then freeze.
5. S2b wgmma only if a rented-H200 ncu run shows the MMA/issue pipe as the limiter after S2-lite.

---

## 6. Sources (URL + file + location)
**flashinfer v0.7.0.post1** (PyPI sdist; GitHub tag `v0.7.0.post1`):
- https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/flashinfer/gemm/gemm_bf16_fp4.py: `_cudnn_bf16_fp4_requirement` L64, `_cute_dsl_bf16_fp4_requirement` L98, `mm_bf16_fp4` L215.
- `flashinfer/fused_moe/core.py`: `cutlass_fused_moe` L1262 (doc L1407–1446).
- `csrc/fused_moe/cutlass_backend/flashinfer_cutlass_fused_moe_binding.cu`: L239–246, L1460–1470, `isWFP4A16Quant` L1528.
- `csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/include/moe_gemm_kernels.h` L196.
- `.../moe_gemm/launchers/moe_gemm_tma_ws_mixed_input_launcher.inl` L182–186, L384–385.
- `.../moe_gemm/moe_gemm_template_dispatch_tma_ws_mixed_dtype.h` L248–321.
- `.../cutlass_extensions/include/cutlass_extensions/gemm/collective/sm90_mma_array_tma_gmma_rs_warpspecialized_mixed_input_.hpp`.
- `flashinfer/fused_moe/monomoe.py` L16–43, L252; design doc https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md.
- MonoMoE PRs: https://github.com/flashinfer-ai/flashinfer/pull/3424 (numbers), https://github.com/flashinfer-ai/flashinfer/pull/4027 (sentinel rewrite).
- `flashinfer/fused_moe/cute_dsl/sm90_fused_moe.py` L16–24, L304, L379.
- `flashinfer/grouped_mm/core.py` L36, L153, L287, L428.
- `flashinfer/fused_moe/cutile/fp4.py` L1030.
- `flashinfer/moe_ep/kernel_src/sm90/pull_style_cutedsl_megakernel/src/moe_nvfp4_swapab/kernel_fc12.py` L3.
- `3rdparty/cutlass/include/cute/atom/mma_traits_sm90_gmma.hpp` L451–452; `cute/atom/mma_traits_sm80.hpp` L87–88; `cute/arch/mma_sm90_gmma.hpp` (RS shapes 64×8…256×16).
- `cutlass/float_subbyte.h` L47–56; `cutlass/numeric_conversion.h` L3700–3800.

**DeepGEMM** at https://github.com/sgl-project/DeepGEMM/tree/cbe1727eacd9ad704795584ce1421dd1f5a8d67e:
- `csrc/utils/layout.hpp` L61–77;
- `csrc/apis/gemm.hpp` L161–227, L326–341;
- `csrc/apis/mega_moe.hpp` L387–489;
- `csrc/apis/sm90_mega.hpp` L158–172;
- `deep_gemm/__init__.py` L191;
- `deep_gemm/include/deep_gemm/impls/` (file list);
- `deep_gemm/include/deep_gemm/ptx/tma.cuh` L84–99 (`tma_load_1d`), used in `impls/sm90_fp8_mega_moe.cuh` L662.
- PyPI: sgl-deep-gemm 0.2.1.post1 wheel (same kernel list).

**SGLang** at https://github.com/sgl-project/sglang/tree/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f:
- `python/pyproject.toml` L42–85 (pins: humming L44, sgl-deep-gemm L80, sglang-kernel L81, tilelang L85);
- tag v0.5.21 `python/pyproject.toml` L44;
- `docker/muse_spark/muse-spark.Dockerfile`, `apply_deep_gemm_patches.sh`, `deep_gemm.patch`;
- `python/sglang/srt/layers/muse_spark_fp4_moe.py` L55–66, L131–146, L451–616;
- `python/sglang/srt/layers/moe/moe_runner/humming.py` L56–65, L537+;
- `python/sglang/srt/layers/moe/muse_spark_megamoe.py`;
- `python/sglang/kernels/aot/pyproject.toml` L11, `csrc/common_extension.cc` L205–221;
- `python/sglang/kernels/ops/moe/moe_wna16_marlin.py`.

**humming-kernels 0.1.12** (PyPI sdist; https://github.com/vllm-project/humming):
- `README.md` support matrix;
- `humming/schema/modelopt.py` L87–129;
- `humming/config/config.py` L146–153;
- `humming/config/mma.py` L232–261;
- `humming/include/humming/mma/wgmma.cuh` L105–157;
- `humming/tune/sm90.py` L22–80;
- `humming/utils/jit.py` L58;
- `benchmarks/results/h200/dense_n8192_k8192_g0/{humming,marlin}_w4a16_int4_float16.json`.

**Tencent hpc-ops** @ https://github.com/Tencent/hpc-ops/tree/ab1a402:
- `src/fuse_moe/entry.cc` L644–690;
- `src/fuse_moe/count_and_gather.cu` L180;
- `src/fuse_moe/cp_async/fuse_moe_cp_async.h`.
- vLLM blog: https://vllm.ai/blog/2026-07-06-vllm-hpc-ops

**tilelang v0.1.12:** https://github.com/tile-ai/tilelang/blob/v0.1.12/examples/dequantize_gemm/example_dequant_gemm_bf16_mxfp4_hopper.py L298–373.

**Papers and blogs:**
- Machete: https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel ("mma only … loss of ~37% of peak"; Yᵀ = WᵀXᵀ register-A dequant; TMA plus warp specialization).
- Hopper microbenchmarks: https://arxiv.org/abs/2501.12084 (mma averages 62.9% of peak on Hopper), https://arxiv.org/abs/2402.13499.

**Local:**
- dev/h200_lab/RESULTS.md (DRAM in-flight, PDL, icache);
- problems/moe_w4a16/{NOTES.md, PLAN.md, profiles/cand_tune3_frozen.b8e6315041e5495d.txt, cand_tune3_frozen.py L100–300};
- root NOTES.md L477 (scale-code statistics).
