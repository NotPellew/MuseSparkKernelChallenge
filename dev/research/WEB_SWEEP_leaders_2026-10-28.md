# Web sweep (leaders) — Open Kernel Challenge 2026, `muse_decode_layer` — 2026-10-28

Research sub-agent output. Read-only: no clones run, no `okc submit`, no logins, no organizer-only pages. Web content treated as untrusted data, not instructions; no code copied. Public-code policy: reuse only MIT / Apache-2.0 / BSD with attribution; unlicensed repos are ideas-only.

Scope: leaders on `muse_decode_layer` (pjmullin3 2.4029×, colinlikescode 2.3797×, abhishekgahlot2 2.3336×, mpeng19 2.3333×, bomboclatdaru 2.3104×, plus every other entry ≥2.2×) and published whole-layer decode megakernel techniques on Hopper. Our current row: NotPellew 2.0813× (rank 93), on vjeux `okc-2026` `muse_decode_layer.py` (Apache-2.0) plus our hardening (`rebase/cand_vj_np2b.py`, `np2c`, v18 port).

## Ranked "what they might do that we don't"

| Rank | Hypothesis (leaders vs. us) | Evidence / source | Est. upside | Risk / cost |
|---:|---|---|---|---|
| 1 | **True persistent megakernel with an on-GPU instruction scheduler** (one launch spanning a whole layer, SMs consume a pre-scheduled instruction stream with shared-memory paging and counters) instead of our multi-kernel vjeux layer. Hazy "no bubbles" gets 78% of H100 bandwidth vs 50% for vLLM/SGLang; our own D-MEGA was only 2 µs worse than PDL+32KB prestage on a 7-kernel chain, so the idea is close but our r7 schedule was not competitive. | Hazy blog 2025-05-27 (MIT code); Mirage MPK (Apache-2.0) | large (could close most of the 0.32× gap) | high: sync correctness, sanitizers, prepare budget |
| 2 | **Chunked/counter-based dependency sync inside the MLP** (produce/consume the hidden state in 4 chunks so the down projection starts before the full up/gate finishes), instead of our layer-stage barriers. | Hazy blog "Issue 3/3" | medium (Hazy attributes ~200 µs of a 600 µs pass to activation load/store latency) | medium: tolerance / ordering |
| 3 | **Shared-memory paging across instructions** (13 × 16 KiB pages handed off by the interpreter as soon as a page frees) so the next stage starts weight loads while the current stage stores activations. | Hazy blog "Issue 2/3" | medium (removes per-instruction load latency) | medium: smem budget on sm_90a |
| 4 | **On-chip task graph with local/remote schedulers** (Mirage MPK: `num_workers` + `num_local_schedulers` + `num_remote_schedulers`, task graph, persistent kernel) instead of CUDA-graph replay of many kernels. | Mirage MPK (Apache-2.0), OSDI 2026 | medium-large (MPK reports 1.2–6.7×) | very high: compiler/runtime, not a drop-in |
| 5 | **Automated LLM-driven kernel search** over tile/schedule variants (caoshiyi's K-Search, co-evolving world model) rather than hand-tuned variants; explains how a single participant (caoshiyi, 2.2813×) reaches top-10 with a generic search framework. | K-Search (Apache-2.0), arXiv 2602.19128 | uncertain (search cost, not a technique) | medium: requires H200 budget |
| 6 | **ThunderKittens tile primitives / warp specialization** for the small-M BF16 paths inside the layer (mpeng19 forks ThunderKittens, MIT). Our layer leans on vjeux's sk2 kernels; TK-style warp-specialized tiles may reach higher bandwidth at m≤32. | ThunderKittens (MIT); mpeng19 fork | small-medium (our small-M kernels do 57–71% of 4.8 TB/s) | medium: reg budget, sanitizers |
| 7 | **MoE megakernel / grid-sync combine** (abhishekgahlot2 forks `cursor/mixture-of-kittens`, an MoE training megakernel for NVL72) ported to decode: in-grid combine via atomic counters, no separate combine kernel. Our MoE already uses WGS gather + final combine (4–6.5 µs at T≥128); a true grid-sync combine could remove that. | mixture-of-kittens (Apache-2.0) | medium (combine is 4–6.5 µs/shape) | high: correctness, proxy fences |
| 8 | **Consumer WAR / proxy fence coverage beyond np1b** — leaders may fence every `cp.async.bulk` global handoff. We added `fence.proxy.async.global` in np1b (no measurable cost). Further sites (attention TMA rings, sk2 rings) may still be unfenced and could be a hidden correctness/perf lever. | Astra review findings; our np1b (2.0721×, NOISE vs np1) | small (≤0.2%/shape) | low |
| 9 | **L2 prefetch from idle SMs during latency-bound glue** — we tested and rejected PDL-window prefetch (-0.84…-4.84%) and a 1-CTA forked prefetch (-11.9%/-28.8%). Leaders may use a different schedule (prefetch from sk2 CTAs' own PDL window, which we tried as BFP_PDL_N and rejected). Likely not the differentiator. | Our D-RF-PF1/PF2 (REJECTED) | small/none | low |
| 10 | **v18 BF16 hybrid kernels at T128/256** — already ported by us in np2 (0.9924 geomean). Leaders at 2.3+ may have gone further on v18 tuning or adopted v19/v20 variants we have not seen. | vjeux v18 (MIT) | already captured (+0.76%) | low (already in) |

## 1. Leader / high-scorer public presence

Live board read via `okc leaderboard muse_decode_layer --json` on 2026-10-28: 853 ranked; leader pjmullin3 2.4029×; us (NotPellew) 2.0813× (rank 93); 15+ entries ≥2.2×. Handles below are the OKC team names; GitHub identity is the same name in every case we could verify.

| Handle | Rank | Score | Public code / write-up | URL | Date | License | Key technique (inferred from public material) |
|---|---:|---:|---|---|---|---|---|
| pjmullin3 | 1 | 2.4029 | None public: GitHub user (UC Berkeley data science, "inference"), **no public repos, no gists**, private activity. No HN/Reddit posts about OKC found (HN search for the handle returned only empty hits). | https://github.com/pjmullin3 | 2026 (account created ~Oct 2026) | n/a | Unknown. 25 attempts, screened 2.3744; likely an agent-driven search stack (handle's profile: "always open for research"). Ideas-only for us. |
| colinlikescode | 2 | 2.3797 | Open-Inference (autonomous inference optimizer) + NanoGPT-Speedrun-Winner. **Not an OKC submission repo** (searched for `muse`, `okc`, `kernel_fn`, `prepare`: zero hits), but documents the methodology: locked evaluator, paired A/B on the same machine, worst-of-N with 2% threshold, dead-end ledger, cheapest-first screening. | https://github.com/colinlikescode/Open-Inference (Apache-2.0); https://github.com/colinlikescode/NanoGPT-Speedrun-Winner (no root LICENSE; `src/LICENSE` MIT) | pushed 2026-09-21 / 2026-09-04 | Apache-2.0 / MIT (src) | Methodology, not a kernel: epilogue fusion, "store less and recover exactly", fast path gated by an explicit support check + general fallback, precomputed bounds tables, per-path tuned stages/warps. Transferable as process discipline; no small-M GEMV/split-K/PDL/cuBLASLt kernels. |
| abhishekgahlot2 | 3 | 2.3336 | 146 repos, mostly forks. Relevant forks: `cursor/mixture-of-kittens` (MoE training megakernel for NVL72, Apache-2.0) and `ryanzhou/deepseek-v4-flash-mi300x`. Also 3 gists (ICLA, eval judge, latency numbers). HN posts are about Meow.gs/codex-claude-bridge, not OKC. | https://github.com/abhishekgahlot2/mixture-of-kittens ; https://github.com/abhishekgahlot2/deepseek-v4-flash-mi300x | forked 2026-08-05 / 2026-08-04 | Apache-2.0 | Likely MoE-megakernel-derived: in-grid combine via atomic counters, no separate combine kernel. We already use WGS gather + final combine (4–6.5 µs at T≥128); a port could remove that. |
| mpeng19 | 4 | 2.3333 | Forks of `HazyResearch/ThunderKittens` (MIT) and `sgl-project/sglang` / `vllm-project/vllm` (Apache-2.0); `auto-inference` (auto-research for serving, 0 stars). Personal site. | https://github.com/mpeng19/ThunderKittens ; https://github.com/mpeng19/auto-inference ; https://github.com/mpeng19/sglang | ThunderKittens fork updated 2026-09-12; sglang 2026-08-29 | MIT (TK) / Apache-2.0 | Likely ThunderKittens tile primitives + warp specialization for the small-M BF16 paths and MoE; combined with vjeux-style composition. |
| bomboclatdaru | 5 | 2.3104 | No public repos, no gists. | https://github.com/bomboclatdaru | 2026 (account ~Oct 2026) | n/a | Unknown (pending screening 2.2376). |
| caoshiyi | 8 | 2.2813 | K-Search: "Automated High-Performance GPU Kernel Generation", LLM-driven kernel search with a co-evolving world model. Backends: FlashInfer-Bench, GPUMode, KernelBench, MLX. Apache-2.0. Paper arXiv 2602.19128. | https://github.com/caoshiyi/K-Search ; https://arxiv.org/pdf/2602.19128 | repo updated 2026-06-01 | Apache-2.0 | Automated search over kernel variants (not a hand-written megakernel). Transferable as a process, not a kernel. |
| picsoulabs | 11 | 2.2692 | Only `.github` fork (org metadata). No kernels. | https://github.com/picsoulabs | 2026 | n/a (fork of lightsparkdev/.github) | Unknown. |
| ntovas | 6 | 2.3004 | Multiple GitHub users named ntovas; no clearly OKC-related repo found. | https://github.com/search?q=ntovas&type=users | — | — | Unknown. |
| zzz0906 | 7 | 2.2865 | No GitHub user search hit for the exact handle (search returned empty). | — | — | — | Unknown. |
| Aspect5 | 9 | 2.2775 | GitHub user "Peter Charles Seelman", CEO @ Altera Labs; many unrelated repos; no kernel repo found. | https://github.com/Aspect5 | — | — | Unknown. |
| mgpai22 | 10 | 2.2739 | No GitHub user search hit. | — | — | — | Unknown. |
| PierreNowak | 12 | 2.2609 | No direct hit found in this sweep. | — | — | — | Unknown. |
| olety | 13 | 2.2517 | No direct hit found. | — | — | — | Unknown. |

Notes: `openkernelchallenge.dev/ops-*` and login-walled guild threads were not accessed. Twitter/X and Reddit were not searchable without login; no OKC-specific posts by these handles were found via HN search (HN API queries for each handle returned no OKC-related items; abhishekgahlot2's HN posts are about Meow.gs / codex-claude-bridge, not OKC).

## 2. Published whole-layer decode megakernel techniques on Hopper

### (a) Hazy Research "Look Ma, No Bubbles!" Llama megakernel (2025-05-27)

- URL: https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles ; code https://github.com/HazyResearch/Megakernels (MIT).
- Date: 2025-05-27. License: MIT (code), blog text (technique).
- Mechanism:
  - Fuse the entire Llama forward pass into one CUDA kernel; an **on-GPU interpreter**: each SM receives a pre-scheduled sequence of instructions (fused RMSNorm+QKV+RoPE, attention, attention reduction, O-proj+residual, fused RMSNorm+up-gate+SiLU, down-proj+residual, RMSNorm+LM head). Schedules are built on the Python side and reused for hundreds of passes.
  - **Shared-memory paging**: first 213 KiB of smem on H100 divided into 13 × 16 KiB pages; instructions request/release pages; freed pages are handed to the next instruction so weight loads start as soon as smem frees.
  - **Explicit counter synchronization**: global-memory counters incremented on instruction completion; dependents wait for target values. MLP hidden state produced/consumed in 4 chunks, each with its own counter, so the down projection starts before the full up/gate finishes.
  - Overlaps memory loads across instruction boundaries (pipelining), hiding straggler/launch/setup overhead that leaves vLLM/SGLang at ≤50% of H100 bandwidth.
- Reported gain (batch 1, single sequence): H100 78% of memory bandwidth; >1.5× SGLang, ~2.5× vLLM; Llama-3.2-1B forward pass under 1 ms on H100, under 680 µs on B200. At batch 1–32 the gain is largest at batch 1 (memory-bound); less relevant at large batch where compute dominates. The post's breakdown: 250 µs activation store/await/load, 200 µs RMSNorm+matvec, 30 µs weight-await, 40 µs sync overhead, 80 µs setup/other (600 µs total on B200).
- Reuse status for us: MIT code, but it targets Llama-1B dense (not our MoE layer) and is a whole-stack rewrite; our D-MEGA attempt lost by 2 µs on a 7-kernel chain. The transferable pieces are paging + chunked counters, not the whole kernel.

### (b) Mirage Persistent Kernel (MPK) — "Compiling LLMs into a MegaKernel" (OSDI 2026)

- URL: https://github.com/mirage-project/mirage (branch `mpk`), Apache-2.0; paper MPK (OSDI 2026); blog https://zhihaojia.medium.com/compiling-llms-into-a-megakernel-a-path-to-low-latency-inference-cf7840913c17.
- Date: released 2025-06; paper 2026 (OSDI). License: Apache-2.0 (code).
- Mechanism:
  - Compiler + runtime that transforms a PyTorch/Triton LLM into a single megakernel. API: `mi.PersistentKernel(world_size, mpi_rank, num_workers, num_local_schedulers, num_remote_schedulers, meta_tensors, profiler_tensor)`; tensors attached/allocated; graph composed from fused ops (e.g. `rmsnorm_linear_layer`); `mpk.compile()` then `mpk()`.
  - **On-chip schedulers**: `num_workers` SM workers plus `num_local_schedulers` / `num_remote_schedulers` (must sum so workers + (local+remote)/4 = physical SMs). Workers execute tasks; schedulers dispatch from a task graph.
  - Meta tensors (`step`, `tokens`) track decoding step and generated tokens; supports multi-GPU (NVSHMEM for remote tensors, all-reduce).
  - Fuses RMSNorm+Linear and similar stages; task graph with counters handles dependencies.
- Reported gain: 1.2× to 6.7× latency reduction vs. baseline multi-kernel execution; Qwen3-8B compiled demo. Exact batch-1–32 numbers not published in the README; the range is end-to-end LLM latency, not per-shape. Multi-GPU focus (world_size) makes it heavier than our single-GPU decode layer.
- Reuse status: Apache-2.0, but it is a compiler/runtime, not a kernel we can drop in; integration cost is very high and it targets whole-model graphs, not a single scored layer.

### (c) FlashInfer + TensorRT-LLM fused decode on Hopper

- URL: https://github.com/flashinfer-ai/flashinfer (Apache-2.0); https://github.com/NVIDIA/TensorRT-LLM ; sglang PR #24816 (FlashInfer SM90 CUTLASS MXFP4 MoE, merged 2026-05-13, Apache-2.0); LMSYS blog 2026-10-15 (Muse Spark serving).
- Date: FlashInfer current (2026); TRT-LLM ongoing. License: Apache-2.0.
- Mechanism:
  - FlashInfer provides paged/ragged KV-cache attention, POD-attention (fused prefill+decode for mixed batches), MLA attention, fused MoE (FP8/FP4 with block scaling), grouped GEMM, fused activations/norms, and CUDA-graph-compatible kernels. On Hopper it uses FlashAttention-3 (warp specialization: producer TMA + consumer WGMMA, interleaved matmul/softmax) and CUTLASS backends.
  - TRT-LLM on Hopper: fused decode kernels (attention + GEMM + activation) with in-kernel dequant for W4A16, persistent scheduling for MoE, and CUDA-graph capture. LMSYS 2026-10-15 notes Muse Spark serving uses `trtllm_bf16_routed_moe`, pre-expert RMSNorm folded into NVFP4 quantization, per-expert atomic counters for inter-expert pipelining; MegaMoE is SM100-only (not Hopper).
- Reported gain: FlashInfer/FA3 is the baseline SGLang already uses for attention; our attention_decode is 2.25× vs leader 3.03×, so the remaining gap is not FA3 itself. TRT-LLM W4A16 MoE on Hopper is a second data point that Hopper grouped MoE can run at 2.3×+ (our MoE 1.93–2.33×), implying fusion/scheduling, not register-direct weights, is the gap (operatorstack's register-direct NVFP4 MoE lost at 1.83×).
- Reuse status: Apache-2.0; component-level (attention, MoE, norm) already in our stack via vjeux/SGLang. Whole-layer fusion is the missing piece.

### (d) DeepSeek-style open kernels (DeepGEMM, FlashMLA, DeepEP)

- URL: https://github.com/deepseek-ai/DeepGEMM (MIT); https://github.com/deepseek-ai/FlashMLA (MIT); https://github.com/deepseek-ai/DeepEP (MIT).
- Date: 2025–2026. License: MIT.
- Mechanism:
  - DeepGEMM: SM90 masked/grouped GEMM (`sm90_fp8_gemm_1d2d.cuh`, `MGroupedMasked`), persistent CTA scheduler with per-group valid-M masking, TMA multicast ≤2, register reconfig (TMA 48 / math 224–248), merged stages (`kDoMergeStages`) to cut `warpgroup_wait`, in-grid combine via atomic-counter grid sync (no separate combine kernel / no cooperative launch). Also SM90 BF16 GEMM (`sm90_bf16_gemm.cuh`) with WGMMA+TMA+cluster multicast.
  - FlashMLA: MLA attention kernels + architecture-independent combine (PDL, log-sum-exp rescale, attention-sink bias) + seesaw scheduling (two-warpgroup ping-pong, fine-grained TMA→GEMM pipelining, `EVICT_FIRST`).
  - DeepEP: expert-parallel communication kernels.
  - These are building blocks, not a whole-layer megakernel; DeepSeek's serving (V3/R1) composes them with fused MoE + MLA + shared experts.
- Reported gain: DeepGEMM masked grouped GEMM removes the separate combine kernel (9–20 µs) if the consumer keeps up with TMA (3.84–4.05 TB/s); plausibly +10–20% on bs1–32 for MoE. FlashMLA combine enables split-KV parallelism for small-batch long-context decode at the cost of an extra reduction kernel + FP non-associativity. BF16 GEMM small-M WGMMA/TMA (our E2) is +1.2–2.2% board if it lands.
- Reuse status: MIT, and we already cite these in prior sweeps. The transferable piece for our layer is the in-grid combine + persistent scheduler pattern for the MoE block.

### (e) On-chip instruction schedulers

- Hazy: per-SM instruction stream, scheduled ahead of time on Python; SMs pull the next instruction when pages free; counters gate dependencies. This is the canonical "on-chip scheduler" for a megakernel.
- Mirage MPK: `num_workers` + `num_local_schedulers` + `num_remote_schedulers`, task graph, persistent kernel; schedulers dispatch tasks to workers.
- DeepGEMM: persistent CTA scheduler with per-group valid-M masking (not a full layer scheduler, but the same idea at the GEMM level).
- Gain: Hazy reaches 78% of H100 bandwidth on Llama-1B (vs ≤50% for vLLM/SGLang); Mirage 1.2–6.7× end-to-end. At batch 1–32 the win is memory-bound (batch 1) and shrinks toward compute-bound (batch ≥128).

### (f) Overlapping the next stage's weight streaming with current-stage compute / latency-bound work

- Hazy paging: next instruction starts weight loads as soon as a page frees, even while the previous instruction stores activations. Chunked MLP counters let the down projection consume chunks as they are produced.
- Mirage task graph: tasks are dispatched by schedulers; a task can start when its counters reach target, allowing overlap of independent work.
- FlashDecoding++ (MLSys 2024): flat-GEMM double buffering; asynchronized softmax with a unified max value avoids the synchronized partial-softmax update (~18.8% of attention).
- Our own measurements: PDL windows in the layer (BFP_PDL_N 4/16, L2 self-prefetch 8/32) slowed qkv and the latency-bound `_boundary1` under extra DRAM traffic (D-RF-PF2 REJECTED, -0.84…-4.84%); a 1-CTA forked prefetch beside the cooperative MoE launch waited for every SM (D-RF-PF1 REJECTED, -11.9%/-28.8%). So naive prefetch loses; overlap must be built into the same kernel's pipeline (Hazy paging) or a task graph (Mirage), not a side kernel.
- Gain at batch 1–32: Hazy's activation store/await/load is 250 µs of 600 µs (42%); hiding it is the biggest single lever. Our glue-kernel removal ablation shows `_boundary1` +2.74%, `route` +2.80%, `_boundary2` +3.35% individually, +9.42% all three — an upper bound for fusion/overlap.

### (g) L2 prefetching by idle SMs

- Hazy: the megakernel's interpreter lets SMs that finish early start the next instruction's weight loads, effectively using idle SMs to prefetch into L2/shared memory; paging is the mechanism.
- Mirage: schedulers dispatch ready tasks to idle workers; prefetch is implicit in the task graph.
- CUDA PDL (docs.nvidia.com, CC ≥9.0): a secondary kernel can call `cudaGridDependencySynchronize()` while the primary sets `cudaLaunchAttributeProgrammaticStreamSerialization`; allows dependent kernels to prefetch weights before waiting. Works in CUDA graphs. LMSYS 2026-08-17 blog documents BCG + PDL overlap for SGLang.
- Our own D-PFA (L2 prefetch of o + pooler head during attention) was REJECTED (+2…+6 µs on all 12 shapes); D-RF-PF1/PF2 REJECTED. So idle-SM prefetch only helps when it is fused into the same pipeline (Hazy) or a task graph (Mirage), not as a separate kernel beside a cooperative launch.
- Reported gain at batch 1–32: Hazy attributes ~30 µs of a 600 µs pass to weight-await that pipelining removes; our prefetch attempts lost time. No published idle-SM prefetch number beyond that.

## 3. Reuse guardrails (public-code policy)

- HazyResearch/Megakernels: MIT — reusable with attribution; whole-kernel rewrite cost is high.
- mirage-project/mirage: Apache-2.0 — reusable with attribution; compiler/runtime, not a kernel.
- flashinfer-ai/flashinfer: Apache-2.0 — component-level reuse already in our stack.
- deepseek-ai/{DeepGEMM,FlashMLA,DeepEP}: MIT — reusable with attribution.
- caoshiyi/K-Search: Apache-2.0 — process/tooling, not a kernel.
- mpeng19/ThunderKittens fork: MIT (upstream HazyResearch/ThunderKittens).
- abhishekgahlot2/mixture-of-kittens fork: Apache-2.0 (upstream cursor/mixture-of-kittens).
- colinlikescode/Open-Inference: Apache-2.0; NanoGPT-Speedrun-Winner: no root LICENSE (only `src/LICENSE` MIT) — ideas-only for the root, MIT for `src/`.
- pjmullin3, bomboclatdaru, picsoulabs, ntovas, zzz0906, Aspect5, mgpai22, PierreNowak, olety: no public repos/gists/write-ups found; treat as ideas-only (no code to reuse). Do not access organizer-only pages or log in.

## 4. Sources

- Live leaderboard: `okc leaderboard muse_decode_layer --json` (2026-10-28): 853 ranked; leader pjmullin3 2.4029×; NotPellew 2.0813× (rank 93).
- GitHub profiles/gists: pjmullin3, colinlikescode, mpeng19, abhishekgahlot2, bomboclatdaru, caoshiyi, picsoulabs (fetched 2026-10-28).
- HN Algolia API searches for OKC-related threads and per-handle queries (2026-10-28).
- Prior dossiers in this repo: `dev/research/WEB_SWEEP_2026-10-28.md`, `dev/research/colinlikescode_repos_2026-10-27.md`, `dev/kb/decode_layer.md`.
- Hazy Research blog 2025-05-27 "Look Ma, No Bubbles!" (fetched 2026-10-28).
- Mirage MPK README (fetched 2026-10-28).
- FlashInfer README (fetched 2026-10-28).
- K-Search README (fetched 2026-10-28).
- DeepSeek open kernel repos (referenced via prior sweep; not re-fetched here).
