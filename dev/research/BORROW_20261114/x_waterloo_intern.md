# X: @waterloo_intern on Baseten's DeepSeek-V4.1-Flash engine

**Verdict:** not a borrow for our lever. The post is Baseten (ali, @waterloo_intern) explaining [Phil Howes's engine](https://x.com/saltyph/status/2121301307437027415), now at [basetenlabs/deepseek-ultrafast](https://github.com/basetenlabs/deepseek-ultrafast). It is a from-scratch Rust + CUDA server for **DeepSeek-V4.1-Flash decode** on **Blackwell** (`sm_100a` / `sm_103a`), not Muse Spark, not Hopper, not an 8K–16K NVFP4 W4A16 prefill. The MoE quantizes BF16 activations to FP8 E4M3 with UE8M0 scales and runs them on `tcgen05` block-scaled MMA. The fused router is hard-capped at 8 rows. License is **Elastic License 2.0** (licensor: Baseten), so the code is ideas only. Nothing here was measured by us. Every number below is **CLAIMED** unless marked otherwise.

Checked 2026-11-15. No okc run, no GPU, no clone into this repo.

## What the post and thread say

Post: [https://x.com/waterloo_intern/status/2121391498159599785](https://x.com/waterloo_intern/status/2121391498159599785) (ali, researcher @baseten, 2026-11-13 23:55 UTC). It quotes [https://x.com/saltyph/status/2121301307437027415](https://x.com/saltyph/status/2121301307437027415). Company post, same claim, earlier that evening: [https://x.com/baseten/status/2121373358717862213](https://x.com/baseten/status/2121373358717862213) (2026-11-13 22:43 UTC). Repo named by a reply, not by the post itself: [https://github.com/basetenlabs/deepseek-ultrafast](https://github.com/basetenlabs/deepseek-ultrafast) (commit cited by a reply: `76766a97308bfd1658fb055e835d0f92de737dc3`).

Quoted claims, short:

- saltyph: "we built an inference engine for deepseek v4.1-flash from scratch. the core engine is just rust + cuda. no pytorch, no sglang, no dsls… ~1740 TPS decode on 4xB300, 2060TPS on 8xB300. 1M token prefill in ~12s. it's up on github."
- ali: "it took us 4 days and 500$ in tokens / we beat SGLang by 15% / it took 6 prompts", three of which were "carry on", "proceed", and "push to github", "from SCRATCH (git init)".
- ali's thesis: a custom engine per model (megakernels, MetaInfer) is a flawed answer to "abstractions are slow", because with known shapes and CUDA graphs the GPU kernels are longer than the wasted CPU time, so that overhead "is NEVER a problem". They still built one. Useful part, in their words: cheap iteration, then "we were then able to port every single thing into sglang, and matched performance".
- Kernel claims: custom GEMV, MoE, and all-reduces "specifically for DSV4.1 at our batch size"; one CUDA graph for a whole spec-dec step "and verify across 7 tokens"; "mix deepseek's 4 residual streams in 1 fused kernel instead of 80"; "fused the routing so that picking and running the expert happened in a single step (saving one write and one read i/o from each expert)".
- "we've open-sourced the engine and upstream(ed/ing) the patches to @sgl_project".

The attached figure ([https://pbs.twimg.com/media/HXCjPJeWcAAcAVd.jpg](https://pbs.twimg.com/media/HXCjPJeWcAAcAVd.jpg)) is a slide, not a table. As read from the image: it labels a **16%** speedup (the post text says 15%), nsys traces with idle marked "bubble/idle", and callouts for an "mHC stats kernel", a "fused router", "shared random numbers for accept/reject", and "written in rust" with "this did not matter". The prompt list on the slide targets **batch size 1 on B200s**, beat SGLang, **1000 TPS**, DFlash 2, temperature 1, top-p 0.95, then "host memory kv offloading". The right-hand column cites Mirage's persistent kernel and a "no bubbles" Llama-1B note. Alex (@stel4th, @baseten) replies "Bros using my trace images"; ali replies "goated traces" ([https://x.com/waterloo_intern/status/2121410227287535705](https://x.com/waterloo_intern/status/2121410227287535705)). No further technical answer from the author was in the replies pulled (41 replies on the post; the rest are congratulations, "what model", and questions nobody answered).

Replies that add a constraint, still CLAIMED:

- Jerry Liu ([https://x.com/tfmlab/status/2121404816442249642](https://x.com/tfmlab/status/2121404816442249642)): the 15% depends on acceptance rate, sampling, and prompt mix; the SGLang baseline is not shown at the same settings.
- Jonathan Sandhu, on the quoted post ([https://x.com/SandhuJonathan/status/2121734593237922203](https://x.com/SandhuJonathan/status/2121734593237922203)): the repo credits agents that read SGLang and FlashInfer, and the runtime uses cuBLAS and cuDNN. The README acknowledgments say the same about the agents.
- Ben Blaine, quoting Aercrist ([https://x.com/benblainex/status/2121720455904088398](https://x.com/benblainex/status/2121720455904088398), thread [https://x.com/aercrist/status/2121715821281984741](https://x.com/aercrist/status/2121715821281984741)): a **simulated** model of this engine says about half of each decode step is wait between dependent stages. Aercrist's own write-up ([https://github.com/Aercrist/dsv41-accel-study](https://github.com/Aercrist/dsv41-accel-study)) says the GPU model is calibrated on two README step times, **prefill is not calibrated** (their model is 5.4× faster than the measured prefill), and there was no `nsys` profile. Not a measurement.

README numbers (same repo, still CLAIMED). The company post says "4xB300"; the README table header says "4 x GB300 (TP4)". Neither matches the slide's "1000 TPS on B200" prompt:

| | 4× GB300 (TP4) | 8× B300 (TP8) |
| --- | --- | --- |
| Decode, one coding prompt | 1,740 tok/s | 2,060 tok/s |
| Step time | 3.30 ms | 2.71 ms |
| Acceptance | 5.6 tok/step (column only filled for 4×) | |
| Prefill | 1,000,000 tok in 13.2 s (76k tok/s) | 1,000,000 tok in 11.7 s (85k tok/s) |

Decode prompt: "implement the tetris game. output HTML code directly - no explanation." They also claim a 30-run band of 1,700–1,770 tok/s and 3.24–3.37 ms on 4× GB300, and 1,980–2,170 tok/s and 2.69–2.74 ms on 8× B300. Going from 4 to 8 GPUs is about +18% decode tok/s. The README has **no SGLang column**. The 15% / 16% is only the post and the slide.

A GitHub issue search for the exact phrase `deepseek-ultrafast` in `sgl-project/sglang` pull requests returned **0**. The "upstream(ed/ing) the patches" line is unverified. The in-repo file `variant_zzzzzzzzzzsgl.cu` is a Blackwell kernel inside this engine, not a patch under `python/sglang/`.

Older Baseten write-up, same model, not this repo: [https://www.baseten.co/blog/how-to-make-flash-models-even-faster-optimizing-deepseek-v41-flash-1017-fast](https://www.baseten.co/blog/how-to-make-flash-models-even-faster-optimizing-deepseek-v41-flash-1017-fast) (2026-11-10). CLAIMED: kernel fusion, programmatic dependent launch, and a smaller host loop; an mHC megakernel "30% faster" at batch size 1; a fused router "decreases decode time by 2.7ms". They say the SGLang Python scheduler is the host loop and that this bites Flash models because the kernels are short. Same decode-bubble story. They say the open-source drop was still planned then.

SGLang's own DSv4.1 post ([https://www.sglang.io/blog/deepseek-v4.1-flash-kernel-optimization](https://www.sglang.io/blog/deepseek-v4.1-flash-kernel-optimization), 2026-11-14) is a different effort: LMSYS, 4× GB300, plain decode 35 → 203 tok/s, then 873.63 tok/s at BS=1 with DSpark and a simulated accept length of 5.5, MoE backend `flashinfer_mxfp4`. Not this engine, and not our base (`297e54fd`).

## What the code actually is

Read from the public tree at `main` (not executed):

- **License:** `LICENSE` is Elastic License 2.0, Licensor: Baseten. It is not MIT, Apache-2.0, or BSD. It also refuses use as a hosted or managed service. GitHub lists the repo as "Other".
- **Build:** `crates/kernels/build.rs` defaults to `-arch=sm_100a`. Files whose names start with `variant_` are compiled only when `DSUF_SM=sm_103a`. README requires 4× GB300, 4 or 8× B300 (`sm_103a`), or 4 or 8× B200 (`sm_100a`), plus CUDA 13. No `sm_90` path.
- **MoE math is not W4A16.** `crates/kernels/cu/tc.cuh` issues `tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale`. `tcmoe.cu` gathers BF16 rows, RMSNorms them, then quantizes each block of 32 to E4M3 with `round_scale_pow2(..., 1/448)` and stores the scale as the FP32 exponent byte (UE8M0). The MMA descriptor is `idesc_e2m1_e4m3`. Expert tiles are 128 rows (`PNT = 128`), so this kernel can cover more than decode, but the activation is quantized.
- **The fused router is M ≤ 8.** `crates/kernels/cu/variant_zzzzzzzzzzsgl.cu` (sm_103 only) has `static_assert(M >= 1 && M <= 8 && TOPK >= 1 && TOPK <= 8 ...)`. Kernels: `sgl_router`, `sgl_gemm1` / `sgl_gemm2` and `_tp8` variants. Shapes are compile-time constants: hidden 5120, 384 experts, expert slice 576 padded to 640 (TP8: 320 / 384). GEMM1 uses `idesc_e2m1_e4m3` for routed experts and `idesc_e4m3` for the shared expert, then quantizes the SwiGLU output back to E4M3 + UE8M0. Tile is 8 rows. This is the "one write and one read" fusion, and it is a decode/verify kernel.
- **Provenance.** README: "The kernels were optimized by coding agents that could read the source of FlashInfer and SGLang while they worked." Do not copy even a short kernel. Reimplementing an idea ourselves is the only clean path, and the idea does not fit the lever below.

DeepSeek-V4.1-Flash, from the SGLang cookbook (CLAIMED, not our checkpoint): 40 layers, 384 routed experts, top-6, one shared expert, FP8 dense weights with 32-wide UE8M0 scales, FP4 routed experts. Baseten's Nov 10 post adds 552B total, 8B active in prefill, 16B active in decode. Muse Spark, from our brief: 60 MoE layers, 256 experts, top-8, 32 local experts per rank, **NVFP4** (E2M1, E4M3 block scales, FP32 global scale), **BF16 activations**, FP8 KV, DFLASH with 8 draft tokens. Different model, different weight scale, different activation rule.

## Relevance to us

Low. This is another company's decode engine for a different model on a different GPU. It is not an OKC entry and not a Muse Spark write-up.

Why it does not move the current lever (large-M 8K–16K NVFP4 MoE, BF16 activations, H200, Marlin ~11.3 ms/layer, dequant-to-BF16 grouped GEMM ~5–6 ms/layer, both our own measurements in the brief, not re-measured here):

1. Their fast MoE is Blackwell `tcgen05` with **quantized activations**. Hopper has no `tcgen05`. Our rule is lossless BF16 activations. A port would be a rewrite onto WGMMA/BF16, which is the kernel we are already comparing with Marlin.
2. The fusion they advertise (router + expert, skip a store and a reload) is the `sgl_router` kernel, **at most 8 tokens**. Our hole is 8K–16K. At that M the expert GEMM dominates; a saved index buffer does not close a 5 ms GEMM gap.
3. Spec-dec in one graph, verify of ~7 tokens, acceptance 5.6: that is the small-M region where our WGS kernel is already the win (1.5–3× Marlin at T = 8–256, our measurement). Their drafter is DFlash / DSpark, and our rule says the drafter stays as it is.
4. Four residual streams fused 80→1 is DeepSeek mHC. Muse Spark does not have that block.
5. ali's own argument cuts against borrowing the engine: once shapes are known and the step is a CUDA graph, CPU abstraction is not the prefill bottleneck. Our prefill MoE is an 11 ms kernel. Their 4→8 GPU decode scaling (+18% tok/s) is what short, latency-bound steps look like.
6. The "we matched SGLang after porting" sentence, if true, says the custom engine did not keep a lead once the same ideas sat in SGLang. There is still no public PR to port, and no paired SGLang number in the README.

## Borrow list

Nothing to take as code.

| Item | License | What it would give | Effort | Risk | Rule it hits |
| --- | --- | --- | --- | --- | --- |
| `deepseek-ultrafast` MoE / `sgl_gemm*` / `sgl_router` | Elastic-2.0. Ideas only. Agents read FlashInfer and SGLang. | A fused small-M FP4×FP8 MoE for DSv4.1 on SM100/103. | A full rewrite to even compile on sm_90, then a second rewrite to keep BF16. Far past 400 KB and not under `python/sglang/` as written (cubins via `include_bytes`). | Wrong ISA, wrong quant, wrong shapes (5120 / 384 / top-k in the kernel vs our 256 / top-8). | License. Lossless BF16 activations (E4M3+UE8M0 quant). No prebuilt binaries. Patch size and path. One weight layout (their scales are UE8M0, ours are E4M3 + FP32 global). |
| "Fuse routing into the expert step, save one store and one reload" | Idea, no code. | One less round-trip of the dispatch at small M. | Small if we already materialize a permute, but it does not touch the 16K GEMM. | Easy to spend a cycle on a decode micro-opt while prefill stays on Marlin. | None if it stays BF16 and exact. Low expected score. |
| One CUDA graph around the spec-dec step | Idea. We already graph. | Overlap of short verify kernels. | Already the stock direction. | Their verify width is ~7; changing the drafter is out of bounds. | "No changed drafter." |
| mHC 80→1 residual kernel | Idea, DSv4-only. | Nothing on Muse Spark. | n/a | Would change the model. | Lossless / agreement gate. |
| Host-memory KV over RDMA (README + slide) | Elastic-2.0 for their code. | Multi-server prefix move. | Not a `python/sglang/` kernel patch. Our score already counts cached tokens on one 8×H200 box. | +memory, different serving architecture. | +2 GB/GPU, patch location. |
| Aercrist persistent-program / cross-layer prefetch | Their study; simulated. | Decode step latency on GB300, projected. | Not our hardware, and they say prefill is the part their model gets wrong by 5.4×. | Treating a two-point calibration as a kernel plan. | n/a. Do not build from it. |
| SGLang DSv4.1 `flashinfer_mxfp4` path (LMSYS blog, not this post) | SGLang is Apache-2.0, but this path is MXFP4 activations on GB300, after `297e54fd`. | Not a Hopper W4A16 kernel. | Out of scope for this note. | Would quantize activations. | Lossless BF16. Base commit. |

## Not borrowed, on purpose

- No code copied. Snippets above are names, one static assert, and the MMA opcode, for identification.
- No claim that 1,740 tok/s, 15%, or the 2.7 ms router is true. The README and the slide do not even name the same hardware target (GB300/B300 vs the slide's B200 / 1000 TPS).
- No SGLang upstream patch found to port onto `297e54fd`.
