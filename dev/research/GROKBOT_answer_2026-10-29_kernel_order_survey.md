# Kernel execution-order survey: what the fastest public kernels do in which order, and why (2026-10-29)

Asked by Yannic [pt221u] plus two steerings: the goal is understanding (order, fences, quantization, ours vs theirs), plus a Page and a T3 claim-by-claim review.
Written by KernelLab (Grok Bot). CPU only: no GPU jobs, no box time, no okc, no commits.

**Verdict, plainly:** our five board kernels already use almost every ordering trick these kernels use, and the KB has already tested most of the rest.
Five small ideas are left. They are new for our code, or new for the problem they would go on (§6). None is a big lever. After T3's check, N1 is ≈0 and not built, N2 is parked, and the best remaining one (N3, a later one-shape pilot) is ESTIMATED at up to about +0.3 % MoE.
The main value of this round is the explanation: why each fence sits where it does, and why their quantization differs (§3–§5).

Tags: **[S]** I read it in source at the cited line. **[I]** I inferred it; it was not proven by reading. **[G]** a guess about intent.
Claims are numbered C1…C52 so T3 can mark each one *confirmed / wrong / unverifiable*.

**T3 verification (Opus, 2026-10-29, report `dev/research/verify_kernel_order_survey_2026-10-29.md`):** 37 confirmed, 13 partly right, C49 answered, C52 unverifiable. D5, D9 and the C7 rationale are wrong and retracted. Each claim now carries a **[T3: …]** tag. N1 was not built; nothing from this survey joins the morning spec. See §9.

## 0. Sources (clones on the KernelLab box, /workspace/ks, read-only)

| Kernel | Repo @ commit | License | Arch |
|---|---|---|---|
| FA3 fwd (FP8 + BF16) | Dao-AILab/flash-attention @ 98c1cee, `hopper/flash_fwd_kernel_sm90.h`, `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp` | BSD-3 | sm90 |
| FlashMLA dense decode | deepseek-ai/FlashMLA @ 15f13e5 (`07a1089~1`; HEAD dropped csrc/sm90), `csrc/sm90/decode/dense/splitkv_mla.cuh` | MIT | sm90 |
| FlashMLA sparse FP8 decode | same, `csrc/sm90/decode/sparse_fp8/splitkv_mla.cuh` | MIT | sm90 |
| DeepGEMM Mega MoE | deepseek-ai/DeepGEMM @ 5081f85, `impls/sm100_fp8_fp4_mega_moe.cuh`, `scheduler/mega_moe.cuh` | MIT | sm100 |
| Hazy low-latency Llama megakernel | HazyResearch/Megakernels @ 7309cec, `include/`, `demos/low-latency-llama/` | MIT | sm90 |
| CUTLASS sm90 ping-pong GEMM | NVIDIA/cutlass @ e13f5cd, `include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp` | BSD-3 | sm90 |
| TRT-LLM Llama4 min-latency MoE | NVIDIA/TensorRT-LLM @ HEAD 2026-10-29, `cpp/tensorrt_llm/kernels/llama4MinLatencyKernels/` | Apache-2.0 | sm90 |

Box paths: `/workspace/ks/fa`, `/workspace/ks/fmla` (sm90 files copied flat as `csrc_sm90_decode_*`), `/workspace/ks/Megakernels`, `/workspace/ks/DeepGEMM`, `/workspace/ks/cutlass`, `/workspace/ks/trtllm`.
Our side, all paths in this repo (see BOARD; BOARD.json is stale):
- MoE: `problems/moe_w4a16/unitready/cand_push_c1b.py`
- attention: `problems/attention_decode/rebase/cand_vj_hard3.py`
- decode: `problems/decode_layer/np2rr_v2b/cand_v2bw4.py`

Not covered this round: Mirage MPK (the clone fetched no persistent_kernel files), FlashInfer POD, AITER (its fused MoE is mostly prebuilt `.co` asm, so the order can't be read).

## 1. MoE: DeepGEMM Mega MoE (sm100) vs our c1b

### Their order, per CTA (2-CTA cluster)
- C1 [S] **[T3: confirmed]** Warp roles are dispatch warps, TMA / MMA warps (128 threads) and epilogue warps. `setmaxnreg` is 48/40/208 or 96/72/168, depending on experts per rank (`sm100_fp8_fp4_mega_moe.cuh:326-335`).
- C2 [S] **[T3: confirmed]** Dispatch counts tokens per expert with `atomicAdd_block`, then takes a global offset with a global atomic (`:368-381`). Then `grid_sync` (`:393`), an NVLink barrier (`:422`) and TMA pulls of the remote tokens (`:433-620`).
- C3 [S] **[T3: partly right — it is the top-k routing weight scalar (`input_topk_weights_buffer`), not GEMM weights (DG:577-581)]** The weight load is issued first, so its remote latency overlaps the scale-factor copy (`:578`).
- C4 [S] **[T3: confirmed]** L1 → L2 handoff, per K block. `L2KBlockDependency` (`scheduler/mega_moe.cuh` ≈`:139-166`):
  - Every finished L1 N block does `red.xor.release.gpu` on a 64-bit mask (`ptx/ld_st.cuh:338`).
  - The L2 producer waits per `k_block` *before* the empty-barrier wait (`sm100…:723-727`). It re-reads the mask with `ld.acquire.gpu` (`ld_st.cuh:370`) only while that K block is still pending.
  - Generation parity flips the expected mask, so the mask never needs a reset.
- C5 [S] **[T3: confirmed]** L1 epilogue order (`:1237-1252`):
  1. TMA store of the FP8 intermediate.
  2. `tma_store_wait<0>`.
  3. Epilogue named barrier.
  4. One elected thread does `L2KBlockDependency::arrive` (xor-release) plus a relaxed `red_add` on the L1-empty count.
- C6 [S] **[T3: confirmed]** The L1 output is a *ring* of buffers. Before it overwrites a ring slot, the epilogue spins until `ld_acq(l2_empty) == expected` (`:1060-1063`). This guards the cross-CTA WAR hazard on the slot.
- C7 [S] **[T3: partly right — no fence: true. The [I] rationale is RETRACTED: their UE8M0 SFs are generic stores (DG:600-603, :1193-1215) read later by TMA with only release/acquire. Not a precedent for dropping our fences]** There is no `fence.proxy.async.global` anywhere in this file. The only proxy fences in DeepGEMM's ptx are tensormap fences (`ptx/tma.cuh:10,15`). Why that is safe enough for them [I]: the producer writes with TMA (async proxy) and the consumer reads with TMA (async proxy), so no generic write ever crosses into an async read.
- C8 [S] **[T3: confirmed]** FP8 requant happens in the L1 epilogue (`:1066-1226`):
  1. SwiGLU.
  2. amax, reduced thread → warp → warp pair via smem.
  3. UE8M0 scale.
  4. Cast to E4M3.
  5. `stmatrix`.
  6. TMA store.
- C9 [S] **[T3: confirmed]** Combine: `grid_sync` (`:1412`), a system-scope release tag (`:1419`), a per-rank acquire wait (`:1440`), FP32 top-k accumulation with prefetch (`:1471-1487`), then a TMA store (`:1511-1513`).
- C10 [S] **[T3: confirmed]** The TMEM accumulator stage is released early, because the epilogue prefetches its TMEM loads (`:179`, `:1023-1053`).

### Our order (c1b, sm90, 1 CTA/SM, cooperative)
- C11 [S] **[T3: confirmed — moot on the MoE board: PDL is off (c1b:4379)]** Every thread runs `griddepcontrol.wait` at kernel entry, *before* the role split, the mbarrier init and any smem setup (`cand_push_c1b.py:3467`; mbarrier init and `fence.mbarrier_init` follow at `:3526/:3550/:3617`).
- C12 [S] **[T3: confirmed]** The weight-TMA producer warp is at `:2936`. The x producer warp is at `:2964`; it computes the ranges after `bar.sync 7` (`:2968`).
- C13 [S] **[T3: confirmed]** 4 consumer warpgroups do RS-wgmma with in-register NVFP4 → BF16 dequant. The weight ring has 3 slots; the x ring has 3.
- C14 [S] **[T3: confirmed]** Every CTA gathers x and does `red.release.gpu xready` (`:3064`), after its own `fence.proxy.async.global` (`:3057`).
- C15 [S] **[T3: confirmed]** The phase-B x producer, per stage:
  1. `while (ld_acquire(doneAs[j*16+st]) < 8) nanosleep(32)` (`:2997`).
  2. `fence.proxy.async.global` (`:3000`).
  3. `expect_tx` plus `cp.async.bulk` (`:3001-3003`).
- C16 [S] **[T3: confirmed]** The phase-A epilogue writes SwiGLU BF16 into xB with *generic* stores, in phase B's layout. Then, in order (`wgs_flush :3119-3124`; split finisher `:3173-3175`):
  1. `fence.proxy.async.global`.
  2. `bar.sync 3+wg`.
  3. One thread does `red.release.gpu doneAs += 1`.
- C17 [S] **[T3: partly right — order fix: the flag zeroing (:3739-3747) comes BEFORE the rsqrt combine (:3748); `launch_dependents` is a no-op standalone (PDL off)]** At the end: `launch_dependents` (`:3711`), a grid barrier with a generation double-buffered counter (≈`:3734`), the rsqrt combine, and counter zeroing.
- C18 [S] **[T3: confirmed]** The fence rationale is written in the file header (`:40-52`, "NP_GLOBAL_PROXY_FENCE stays: …"). KB: "Judge nvcc is strict about the PTX proxy fence even when SASS looks ordered" (`dev/kb/moe_w4a16.md:221`).

### Differences, and why they likely exist
| # | Difference | Why (tag) |
|---|---|---|
| D1 | They hand off the intermediate with a TMA store; we use generic stores. They use no proxy fence, and we use two (writer and reader). **[T3: plausible, but their SFs still cross generic → TMA without a fence (C7), so this is not proof a fence-free handoff is safe]** | [G] sm100 epilogues stage through smem anyway (TMEM → reg → smem → TMA). Ours goes reg → gmem directly, which avoids 16 KB of smem per WG on a kernel whose smem is already full. |
| D2 | Their readiness flag is an XOR bitmask with generation parity; ours is a counter (≥ 8) that we zero after the grid barrier. | [G] They run persistently across many layers and ring reuses, so a self-cleaning flag matters. We have one launch per call, and zeroing is cheap. |
| D3 | They requantize the intermediate to FP8 + UE8M0 per 32. We keep BF16. | Rules: activations stay BF16 (requant is illegal for us). On sm100 the FP8 L2 GEMM is 2× the FLOP rate of BF16. |
| D4 | They have a ring of L1 buffers with an L2-empty WAR guard. We have a full-size xB buffer. | [G] Expert-parallel, multi-node: they cannot afford a full-size buffer per rank. We can. |
| D5 | ~~Their PDL wait is not at the very top (dispatch warps start at once; see their grid_sync). Ours is at the top.~~ **[T3: WRONG, retracted]** DeepGEMM runs `cudaGridDependencySynchronize()` on all threads at DG:289, after the smem clean, mbarrier inits, TMEM alloc and `cluster_sync` (DG:239-286), before the role split. | ~~[I] I did not find `griddepcontrol` in their kernel.~~ I grepped for the PTX name and missed the CUDA API name. Their form (all threads wait, only CTA-local setup above) is the only safe N1. |

### Quantization side by side
- C19 [S] **[T3: confirmed]** Theirs: weights are FP8 or FP4 e2m1 with UE8M0 scale factors (`:152`). Dequant happens *inside the tensor core* (sm100 block-scaled UMMA). Activations are FP8 e4m3.
- C20 [S] **[T3: partly right — the ≈10 µs unhidden figure is from M-B256-PROBE (`dev/kb/moe_w4a16.md:332`), not zzc]** Ours:
  - Weights are NVFP4: e2m1 with an E4M3 scale per 16, plus a global scale. They are dequantized in registers with PRMT LUT decode (guard `:4385-4390`) to BF16, then fed to RS-wgmma.
  - Activations are BF16.
  - [I] Why in software: Hopper has no block-scaled MMA, so register dequant is the only option. That is why bs256 dequant shows up as ≈10 µs unhidden (KB zzc).

## 2. Attention decode: FA3 / FlashMLA vs our hard3

### FA3 (sm90) order
- C21 [S] **[T3: confirmed]** Cluster arrive/wait or `__syncthreads` makes the pipeline (mbarrier) init visible before any role uses it (`flash_fwd_kernel_sm90.h:298-304`).
- C22 [S] **[T3: partly right — the wait is at :325, not :328. Consumers DO read gmem before any wait: q/k descales (FA:412-413) and SeqlenInfo metadata]** Producer WG0 does `warpgroup_reg_dealloc` (`:309`). Only one producer warp stays; the others return (`:323-325`). **`wait_on_dependent_grids` runs only in the producer, before its first load (`:328`).** Consumers do `reg_alloc` (`:361`) and `mma_init` (`:372`) without waiting.
  - [I] This is safe: consumers touch no global input until the producer's data arrives, and that data comes after the wait.
- C23 [S] **[T3: confirmed]** AppendKV:
  - Consumers write the new K/V to gmem with generic stores, then do `fence.proxy.async.global` and arrive on a named barrier (`:399-400`).
  - The producer syncs on that barrier before its TMA reads (`:348`).
  - The comment: this makes the consumers' gmem writes visible to the producer's TMA.
- C24 [S] **[T3: confirmed]** FP8 scales: q_descale·k_descale are folded into `softmax_scale_log2` (`:409-415`), and softmax uses `Max_offset = 8` for FP8 (`:416`). [I] P is computed as `exp2(x − max + 8)`, i.e. scaled by 256 so it uses the e4m3 range; O's rescale undoes it.
- C25 [S] **[T3: confirmed]** The persistent scheduler calls `get_next_work` *before* the epilogue "so the next tile is ready" (`:435-436`).
- C26 [S] **[T3: confirmed]** In the mainloop producer, K and V go by TMA with EVICT_LAST and a cluster multicast mask (`mainloop_fwd_sm90_tma_gmma_ws.hpp:750-767`).
  - For FP8 row-major V, the producer WG transposes V in smem, then:
    1. `fence_view_async_shared`
    2. commit
    3. sync on TransposeBarrier
    4. release vt
  - Lines `:776-790`.
  - Q is loaded with EVICT_FIRST after a QueryEmpty sync (`:815-820`).
- C27 [S] **[T3: confirmed]** Inter-WG ping-pong (the scheduler barrier) is on only when IntraWGOverlap is on, there are ≥ 2 WGs, and either non-FP8 with hdim ≤ 128 or FP8 with hdim ≥ 128 (`:352-355`). So FA3 does not ping-pong FP8 at hdim 64, which is our case.
- C28 [S] **[T3: confirmed]** FP8 requires an RS PV, with P in registers (`:83`).
- C29 [S] **[T3: confirmed]** IntraWGOverlap step order (`:1170-1206`):
  1. Wait K(n), then scheduler sync.
  2. Issue QK(n), async.
  3. Wait V, then issue PV(previous P), async.
  4. Scheduler arrive.
  5. `wgmma_wait<1>`, then release K.
  6. Mask, row max, online softmax.
  7. `wait<0>`, then release V.
  8. FP8: permute the C registers, then convert P.
  9. `rescale_o`.

### FlashMLA (sm90) order
- C30 [S] **[T3: partly right — structure right; "seesaw" is my word, not in the file]** Dense BF16 runs without a producer warp: consumer WGs issue TMA themselves. V is a view of K (MLA). Two WGs each own half of the 512 V/O columns and alternate softmax on alternating KV blocks ("seesaw").
- C31 [S] **[T3: confirmed]** The `wg0_subroutine` order (`csrc_sm90_decode_dense_splitkv_mla.cuh:742ff`):
  1. Softmax P0, then arrive sScale0Ready (`:778-779`).
  2. Local PV (`:786`), `wait<0>` (`:789`).
  3. Wait sScale1Ready (`:792`).
  4. TMA the next K (`:795`; the comment there says "Put it here seems to be faster, don't know why").
  5. Scale P0 and stmatrix it to smem, then `fence_view_async_shared`, then arrive sP0Ready (`:797-800`).
  6. Wait rO1sP0sV0RIssued, rescale O, remote PV (`:808-810`).
  7. Split next QK: first 4 tiles, `wait<4>`, TMA next K1, the rest (`:816-827`).
- C32 [S] **[T3: confirmed]** wg1 mirrors this. It saves P1 to smem *after* signalling its scale, because "both are high-latency" (`:894-895`).
- C33 [S] **[T3: confirmed]** Sparse FP8 runs three WGs with `setmaxnreg` 192 / 160 / 152 (`csrc_sm90_decode_sparse_fp8_splitkv_mla.cuh:186-187, 366-367, 456`). WG2 is a dequant producer:
  - Loads use 128-bit `ld.global` with L1 EVICT_LAST plus an L2 prefetch hint (`:584`), not TMA, because the token gather is sparse.
  - Scales are float or e8m0 and are converted to bf16 (`:547-560`).
  - fp8x8 → bf16x8 is multiplied by the scale (`:588`).
- C34 [S] **[T3: confirmed]** In a 2-CTA cluster, each CTA dequantizes *half* the tokens. It writes its own smem and pushes the same bytes to the peer with `st.async` on the peer's mbarrier (`:589-592, :620-622`).
  - Then `fence_view_async_shared` (`:626`).
  - *Then* the validity flags, which are generic only and deliberately placed after the fence (`:628-629`).
  - Then `bar_k_local_ready.arrive` (`:645`).

### Ours (hard3)
- C35 [S] **[T3: partly right — the cache stream is `cp.async.cg` 16 B only (hard3:801-813), no TMA; the old Gantt row said cp.async/TMA]** The design docstring is at `cand_vj_hard3.py:218-227`. Each CTA writes its block's new K/V itself (norm, RoPE, FP8) to the cache, then streams the paged FP8 cache through smem: "cp.async, 4 stages", per the docstring at `:223`.
- C36 [S] **[T3: confirmed — standalone hard3 has OKC_PDL = 0 (:5197), so it only matters in decode]** `pdl_wait()` comes *after* the prologue: "qkv … is the preceding kernel's output; nothing above reads or writes it" (`:2426`; other call sites `:2386, :4176, :4357`). `launch_dependents` is at `:2933, :3674`. So hard3 already does FA3's late PDL wait.
- C37 [S] **[T3: partly right — q_len 8 (verify shapes) takes PV8; q_len 1 (decode shapes) uses f16 `mma.sync` for QK (K e4m3→f16, :2835) and PV (:2910), so the docstring's "FP8 QK" is wrong for them too]** Q is rounded to E4M3 (`OKC_Q8RAW`, ≈`:419`). For q_len 8 on sm90, PV is an FP8 wgmma with P in e4m3 (`OKC_PV8 1`, `:399-400`). **The docstring at `:224` still says "PV with FP16 MMAs (P in FP16…)"**, which is stale for the PV8 path. T3, please confirm which path the board shapes take.
- C38 [S] **[T3: partly right — :2141 is the K2 page-index WAR fence, not a V^T fence]** There is a V^T `st.shared`, then `fence.proxy.async` before the PV wgmma (≈`:2079, :3250`), and K2 (≈`:2141`). That is the same pattern as FA3's V transpose (C26).
- C39 [S] **[T3: confirmed]** The global merge uses FP32 atomics at the fixed reference 2^0, plus sense-reversing / epoch counters. The last CTA normalizes and zeroes (≈`:3975-4053`).
- C40 [S] **[T3: confirmed]** KB: hard3 is producer / memory-bound. Load-only is 95.7 % (b32) and 92.9 % (b16) of its time (job 0341, `dev/kb/attention_decode.md:187`). FA3-style ping-pong is REJECTED (A-29 `:86`) and REFUTED for this kernel (A-FQ8-PP `:194`). The st.async push to rank 0 is KILLED (A-SP-B1 `:209`, job 0548).

### Differences, and why
- D6. FlashMLA's dequant-to-BF16 producer vs our FP8 MMA directly.
  - [I] MLA decode has 64–128 query heads per KV head, so one dequant feeds a huge MMA.
  - Our GQA has few q heads per KV head, so the dequant would cost about as much as the MMA. The FP8 MMA with Q in E4M3 is the cheaper path for us.
- D7. Seesaw and ping-pong are *compute*-overlap tricks. C40 says our kernel waits on memory, so they can't help. FA3 itself turns ping-pong off for FP8 hdim 64 (C27). These agree.
- D8. AppendKV: FA3 writes new K/V and then fences and barriers so its own TMA reads them back.
  - [I] Ours appears to use the fresh K/V straight from registers or smem rather than re-reading the cache, so no cross-proxy round trip is needed.
  - **[T3: confirmed]** hard3 builds new K/V into smem `S.kn` / `S.vn` (hard3:1441), writes the gmem cache (~:2724), and patches them into the tile's smem stage (`ws_patch` :2307-2318, consumer :3098-3105), closed by `fence.proxy.async.shared::cta`. No global round trip.

## 3. Decode layer chain: Hazy megakernel / TRT-LLM min-latency vs ours

- C41 [S] **[T3: confirmed]** Hazy setup:
  - 2-stage instruction pipeline (`include/config.cuh:9`).
  - 16 consumer warps plus loader, storer, launcher and controller warps (`:25-26`).
  - 13 smem pages of 16 KB (`:42-44`).
  - Registers 104 / 64 (`:50-51`).
- C42 [S] **[T3: confirmed]** The controller recycles smem pages in the order the *previous* instruction frees them (`release_lid`, `controller.cuh:74-98`; `matvec_pipeline.cuh:71-102`). The next op's first weight stage lands in the first page freed.
- C43 [S] **[T3: confirmed]** The loader streams *weights* without waiting for the data dependency (`matvec_pipeline.cuh:117-160`). Only consumer warp 0 spins on a global counter, then does a group sync, then a generic `warp::load` of the activations (`:303-345`).
- C44 [S] **[T3: confirmed]** Hazy signal side: TMA store → `store_async_wait` → relaxed `atomicAdd`, with `fence.acq_rel.gpu` *commented out* (`demos/low-latency-llama/upgate.cu:109-118`). The reader is a volatile spin with nanosleep (`:32-39`).
  - [I] That ordering is weaker than ours: no release/acquire. It works on current hardware but is not guaranteed by the PTX model. Do not copy it.
- C45 [S] **[T3: partly right — right, but TRT-LLM was not pinned; T3 read HEAD 29693083]** TRT-LLM Llama4 FC13 (`llama4Fp8Fp8GemmSwiGLUPerBlockTemplate.cuh:66-101`):
  - The kernel issues `prefetch.global.L2` over its whole static weight tile, then calls `cudaGridDependencySynchronize()`.
  - FP8 × FP8 dot products run on CUDA cores, no tensor cores.
- C46 [S] **[T3: partly right — right, but TRT-LLM was not pinned; T3 read HEAD 29693083]** The TRT-LLM Llama4 MoE fuses top-1 routing into the FC13 kernel. Every CTA recomputes top-1 from the logits after the PDL wait (`llama4MinLatencyMoEOp.cu:85-125`). The scale is fused with the router sigmoid (`:184`). `cudaTriggerProgrammaticLaunchCompletion` comes at the very end (`:194, :313`).
- C47 [S] **[T3: partly right — RETRACTED part: weight pre-staging before the PDL wait is ADOPTED and shipped (D-PRE32, `dev/kb/decode_layer.md:101`, −7.26 µs; `BFP_PDL_N = 2`, v2bw4:12783-12789). The rejected rows are other edges / mechanisms]** Ours: the megakernel is do-not-retry (82.98 vs 80.98 µs, `78cb3f9e`). Weight pre-staging before the PDL wait was desk-checked NO-GO (D-O-PRESTAGE, `dev/kb/decode_layer.md:390`).
  - Page index + first-K/V before the wait is REJECTED (D-RF-PDLKV `:329`, a real loss of 1.0083).
  - L2 prefetch during attention is REJECTED (D-PFA `:97`).
  - Own-weight L2 prefetch in MoE is REJECTED (M-PFD, `dev/kb/moe_w4a16.md:69`).
  - The B-entry L2 prefetch is CLOSED (M-R2-C1 `:385-388`).
  - Redundant per-CTA routing is already in c1b, like C46.
- D9. ~~Their "prefetch the static weights before the PDL wait" is the one TRT-LLM trick we have tested three ways, and it lost or was not worth it.~~ **[T3: WRONG, retracted]** We already ship it: weight stages before `griddepcontrol.wait` are ADOPTED (D-PRE32, −7.26 µs on the 7-kernel chain; `BFP_PDL_N = 2`, v2bw4:12783-12789). Only other edges / mechanisms lost (D-O-PRESTAGE, D-RF-PDLKV, D-PFA, M-PFD, M-R2-C1).
  - [G] For them it pays because Llama4 FC13 at 1–8 tokens is pure weight streaming on CUDA cores, with a long previous-kernel tail.
  - Our chain's pre-wait windows were measured short (D-O-PRESTAGE needs ≥ 2 µs).

## 4. Fence map: every fence, the race it prevents, and whether we have it

| Where | Writer → reader | Race prevented | Theirs | Ours |
|---|---|---|---|---|
| mbarrier init | thread 0 init → all roles | a role waits on an uninitialized barrier | FA3 cluster sync (C21), Hazy `fence.proxy.async.shared::cta` + sync | `fence.mbarrier_init.release.cluster` (C11 lines) |
| generic smem → wgmma | `st.shared`/`stmatrix` → async-proxy wgmma read | wgmma sees stale smem | FA3 V transpose (C26), FlashMLA P (C31), sparse dequant (C34) | hard3 V^T (C38) |
| generic gmem → TMA read | `st.global` → `cp.async.bulk` | TMA reads stale lines through the async proxy | FA3 AppendKV (C23) | c1b K6, both sides (C14-C16) |
| async gmem → async read | TMA store → TMA load | unproven without a proxy fence **[T3: corrected]** | DeepGEMM (C5, C7; its SFs are even generic → TMA with no fence) | n/a; keep our fences (KB `:221`) |
| cross-CTA ready flag | release add/xor → acquire spin | consumer reads half-written data | DeepGEMM xor-rel / ld.acq (C4) | c1b red.release / ld_acquire (C15-C16) |
| cross-CTA WAR on reuse | consumer done → producer overwrite | producer overwrites data still being read | DeepGEMM L2-empty count (C6) | c1b: none needed (no ring, one launch) [I] |
| validity flags after fence | flags read generically | — the flags must not be inside the async view | FlashMLA (C34) | — |
| weak (avoid) | relaxed atomic, volatile spin | relies on HW behaviour | Hazy (C44) | — |

## 5. Quantization: what, which format, where dequant happens
| Kernel | Weights / KV | Activations / Q / P | Dequant site | Why [G/I] |
|---|---|---|---|---|
| DeepGEMM Mega MoE | FP8 or FP4 e2m1 + UE8M0 | FP8 e4m3 + UE8M0 per 32, requant in the L1 epilogue | tensor core (block-scaled UMMA) | sm100 has HW block scaling; FP8 is 2× the BF16 rate |
| FA3 FP8 | K, V e4m3 + per-head descale | Q e4m3; P e4m3 (+8 exponent offset) | none: the scale is folded into the softmax scale | FP8 wgmma rate; the RS P avoids smem |
| FlashMLA sparse FP8 | KV e4m3 + float/e8m0 per tile | Q bf16 | dedicated dequant WG → bf16 smem → BF16 MMA | many q heads per KV head amortize the dequant |
| TRT-LLM Llama4 | FP8 per-tensor | FP8 | CUDA-core FMA with a scalar scale | 1–8 tokens: bandwidth-bound, no MMA needed |
| Hazy Llama-1B | BF16 | BF16 | — | latency demo, no quant |
| ours MoE c1b | NVFP4 (e2m1 + e4m3 per 16 + global) | BF16 (rules) | registers, PRMT LUT → RS-wgmma | Hopper has no block-scaled MMA |
| ours attention hard3 | KV FP8 e4m3 cache | Q → e4m3, P e4m3 (PV8) | none: FP8 wgmma | same as FA3 |
| ours decode | bfp 12-bit lossless BF16 repack (`cand_v2bw4.py:12022-12031`) | BF16, router FP32 → BF16 hi+lo (`:14075-14081`) | in-kernel unpack | bandwidth with zero loss |

- C48 [S] **[T3: confirmed]** for the decode-row citations above (the v2bw4 lines).
- C49 [I] **[T3: answered — no P offset; lazy max with 8-log2 headroom, P ∈ (0, 2^8]. See §5]** The 8-exponent P offset (C24): ours is unverified. T3, please check whether hard3's PV8 path scales P before the e4m3 cast. If it does not, small P values lose precision (subnormal e4m3). That is an accuracy question, not speed.

## 6. NEW ordering ideas, ranked (after the KB check)
Gains are ESTIMATED; none is measured. "Partly known" means a related KB row exists.

| Rank | Idea | Taught by | Status | Gain (est.) | Legal | Cost |
|---|---|---|---|---|---|---|
| N3 | Consumer WG ping-pong in MoE at bs256 only: an ordered barrier so WG k+1's NVFP4 dequant overlaps WG k's wgmma issue. | CUTLASS `math_wg_order_barrier` `:851/:878`, FA3 scheduler barrier `:915-930` | NEW for MoE; `NOTES.md:966` already names it as untested. **[T3: best ceiling; a later 1-shape pilot only]** | ≈0–0.3 % MoE geomean (bs256); decode ≤ 0.1 % | yes | medium-high (barrier protocol, 96-register cap) |
| N2 | Phase-A epilogue writes xB through smem plus a TMA store, then `cp.async.bulk.wait_group 0`, then bar.sync and release. Would drop both K6 `fence.proxy.async.global`. | DeepGEMM `:1237-1252` (C5, C7) | **[T3: PARKED]** No free smem at 231168 B (`moe_w4a16.md:395`), so it would need a shared ring slot; and whether async store → generic release → TMA load is PTX-legal without a proxy fence is unanswered. DeepGEMM is not a precedent (C7). Ceiling: K6 cost is bs256 1.0066 REAL LOSS, overall 1.0029 NOISE | 0–0.3 % MoE (≤ 0.66 % at bs256, minus TMA-store cost) | unclear | medium-high |
| N1 | ~~Move c1b's `griddepcontrol.wait` below the role split; producers wait before their first gmem read; consumers never wait.~~ **[T3: DOWNGRADED, NOT BUILT]** | FA3 `:325`, CUTLASS ping-pong | Premise fails. On the MoE board PDL is off (c1b:4379) and the graph has one node, so the gain is exactly 0. In decode the cooperative 132-CTA grid (~226 KB smem, 1 CTA/SM) enters ≈0.3 µs after the predecessor's LAST CTA (C51, job 0530), leaving only the ≈0.2 µs entry → wait window. "Consumers never wait" would race in c1b (`route()` reads `topk_ids` :3633, `wgs_gather` reads x :3034/:3051, the `p.ctr+3` generation load :3626). c1b has no `setmaxnreg`. Safe form only: DeepGEMM's (CTA-local setup above, all threads wait, every gmem access below) | MoE 0 %; decode ≤ 0.1–0.25 %, under the 1 % decode noise line | yes | low code, but not worth a box round; at most a free rider in a later decode-MoE rebuild with a SASS gate |
| N4 | Self-cleaning XOR-parity readiness for doneAs/xready; deletes the post-grid-barrier zeroing. | DeepGEMM `L2KBlockDependency` (C4) | **[T3: SKIP]** the zeroing is a few stores after a 0.42 µs barrier | < 0.05 % | yes | low-medium |
| N5 | Cluster-pair split dequant with an `st.async` peer push. | FlashMLA sparse (C34) | **[T3: NO-GO]** no smem (231168 B); the zzc target is already overstated (M-MULTICAST-2) | ≤ zzc, likely negative | yes | high |

Nothing from this survey was added to the morning spec.

Known, not repeated: ping-pong / seesaw for attention (A-29, A-FQ8-PP); peer push for attention (A-SP-B1); weight pre-stage before the wait is SHIPPED (D-PRE32); other pre-wait prefetch edges lost (D-O-PRESTAGE, D-RF-PDLKV, D-PFA, M-PFD, M-R2-C1); megakernel (do-not-retry).

- C50 [S] **[T3: partly right — no KB row, but `problems/moe_w4a16/NOTES.md:966` already names WG ping-pong as an untested ingredient; incidental grep hit at KB:360]** No MoE KB row mentions ping-pong or stagger (a grep of `dev/kb/moe_w4a16.md` for ping/stagger/turn/alternat found nothing).
- C51 [I] **[T3: confirmed, pessimistic branch, MEASURED — the cooperative MoE grid enters ≈0.3 µs after the predecessor's last CTA (job 0530, `np2rr_p4/HANDOFF.md:63-79`); N1 ≈0]** The N1 gain assumes c1b CTAs can be resident while the previous kernel's tail runs. Under the cooperative 1-CTA/SM launch, the CTAs may only land once the previous kernel frees the SMs, which would shrink N1 to ≈0.
- C52 [G] **[T3: unverifiable — opinion; T3 ranks N1 last]** The ranking is mine. N1 is cheapest to check; N3 has the largest ceiling but is the most uncertain.

## 7. Open questions to discuss (updated after T3)
1. ANSWERED (C37): the docstring is stale. q_len 8 takes PV8; q_len 1 takes f16 `mma.sync` for QK and PV. Fix the docstring?
2. ANSWERED (C49): no P offset. Is a smaller lazy threshold plus a small offset (e.g. 4 + 4) worth an accuracy check? Accuracy only, not speed.
3. ANSWERED (C51): no prologue overlap under the cooperative launch (job 0530). N1 not built.
4. OPEN: would the judge accept a TMA-store → wait_group → release handoff without a proxy fence? (N2, parked; KB `:221`)
5. OPEN: at bs256, are the 4 consumer WGs in lockstep? Likely (same full barrier); a 1-shape N3 pilot would tell.

## 8. Timelines (schematic order, not measured durations)

### MoE: DeepGEMM vs c1b (divergence points marked `crit`)
```mermaid
gantt
  dateFormat X
  axisFormat %s
  section DeepGEMM
  setup, PDL wait all threads (:289), dispatch   :0, 3
  L1 weight TMA first, then SF copy               :1, 4
  L1 MMA                                          :4, 9
  L1 epi SwiGLU, FP8 requant, TMA store            :crit, 8, 11
  wait_group0, bar, xor-release K block            :crit, 11, 12
  L2 producer ld.acq per K block, then TMA         :12, 13
  L2 MMA + combine                                 :13, 18
  section c1b (ours)
  griddepcontrol.wait at entry (all threads)       :crit, 0, 1
  mbarrier init, roles, ranges                     :1, 3
  x gather, fence, red.release xready              :3, 5
  A: weight TMA ring + RS dequant wgmma            :4, 10
  A epi SwiGLU generic st, fence, bar, release     :crit, 9, 11
  B producer acquire doneAs>=8, fence, TMA         :crit, 11, 12
  B: wgmma + ybuf                                  :12, 16
  launch_dependents, grid barrier, combine, zero   :16, 18
```

### Attention: FA3 FP8 vs hard3
```mermaid
gantt
  dateFormat X
  axisFormat %s
  section FA3 producer
  reg_dealloc, PDL wait only here                  :crit, 0, 1
  TMA K/V (EVICT_LAST), V transpose, fence         :1, 6
  section FA3 consumers
  reg_alloc, mma_init (no wait)                    :crit, 0, 1
  QK(n) / PV(n-1) overlap, softmax +8 offset       :2, 7
  get_next_work before epilogue, store O           :7, 8
  section hard3 (ours)
  prologue (no qkv touch), then pdl_wait           :0, 1
  new K/V norm, RoPE, FP8, write cache             :1, 2
  cp.async/TMA cache stream, 4 stages              :2, 6
  FP8 QK, PV8, V^T st.shared + fence               :3, 7
  FP32 atomic merge, last CTA normalizes           :crit, 7, 8
```

### Decode chain: Hazy megakernel / TRT-LLM vs ours
```mermaid
gantt
  dateFormat X
  axisFormat %s
  section Hazy
  loader streams next op weights (no dep wait)     :crit, 0, 4
  consumer w0 volatile spin on counter (weak)      :crit, 1, 2
  matvec, TMA store, relaxed atomicAdd             :2, 5
  section TRT-LLM llama4
  prefetch.global.L2 all static weights            :crit, 0, 2
  cudaGridDependencySynchronize                    :2, 3
  top-1 per CTA + FP8 CUDA-core dot + trigger      :3, 6
  section ours
  per-kernel PDL chain (megakernel do-not-retry)   :0, 6
  weight stages before wait: SHIPPED (D-PRE32)    :0, 1
```

## 9. What T3 corrected (verification 2026-10-29, Opus)
- **D5 retracted.** DeepGEMM does wait for PDL: all threads at DG:289, after CTA-local setup.
- **D9 / C47 retracted part.** Pre-wait weight staging is shipped (D-PRE32, `BFP_PDL_N = 2`), not "tested and lost".
- **C7 rationale retracted.** DeepGEMM's SFs are generic stores read by TMA with no proxy fence. It is no precedent for dropping ours; keep the K6 fences.
- **N1 not built.** PDL is off on the MoE board; in decode the MoE grid enters ≈0.3 µs after the predecessor's last CTA, so the gain is ≤ 0.1–0.25 %, below noise. "Consumers never wait" would race in c1b.
- **N2 parked** (no smem, PTX legality open). N3 a later pilot. N4 skip. N5 no-go.
- Smaller fixes: C3 (routing weight, not GEMM weights), C17 (zeroing before combine), C20 (source is M-B256-PROBE), C22 (wait at :325; consumers read descales), C30 (seesaw is my word), C35 (no TMA), C37 (q_len 1 is f16 mma.sync), C38 (:2141 is a K2 fence), C45/C46 (unpinned), C50 (NOTES.md:966).
- C49 answered: hard3 has no P offset (lazy max, 8-log2 headroom).
- Method lesson: every "X has no Y" claim gets a repo-wide grep (PTX and CUDA API names) and a quoted line range before it goes in.
