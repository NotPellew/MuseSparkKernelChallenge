# Synchronization Review: Generic-Proxy Shared Reads (`LDS` / `ldmatrix`) Followed by Async-Proxy TMA (`cp.async.bulk`) Refills on `sm_90a`

**Reviewer:** ARGON  
**Date:** 2026-10-27  
**Target Architecture:** `sm_90a` (NVIDIA H200)  
**Toolchain Used for SASS Verification:** `/usr/local/cuda-13.4/bin/nvcc -arch=sm_90a -cubin` + `cuobjdump -sass` / `nvdisasm`  
**Prior Context:** [`dev/research/ASTRA_moe_r20_protocol.md`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/ASTRA_moe_r20_protocol.md)

---

## Executive Summary & Per-Kernel Verdict Table

The reviewed bug class is a **cross-proxy Write-After-Read (WAR) hazard in `shared::cta` memory**: consumer threads read a ring stage via the **generic proxy** (`ld.shared` / `LDS` or `ldmatrix` / `LDSM`) and then signal an empty `mbarrier` (`mbarrier.arrive.shared::cta`) that releases a producer to overwrite that stage via the **async proxy** (`cp.async.bulk.shared::cluster.global` / `UBLKCP.S.G`).

Under the PTX memory consistency model (PTX ISA v8.x/v9.x §8.6, §8.9.5, §9.7.9.25.2, §9.7.13.4), `mbarrier.arrive` (`.release.cta`) paired with `mbarrier.try_wait` (`.acquire.cta`) establishes thread causality order, **not** cross-proxy ordering between a prior generic-proxy shared read and a subsequent async-proxy `cp.async.bulk` shared write. Every thread that performs a generic-proxy `ld.shared` / `ldmatrix` read from the stage must execute `fence.proxy.async.shared::cta` (`FENCE.VIEW.ASYNC.S` in SASS) **after** its last generic shared read of that stage and **before** the `mbarrier.arrive` (or warp synchronization feeding a lane-0 `mbarrier.arrive` / `cp.async.bulk` refill) that authorizes overwriting the stage.

| File | Kernel / Ring | Stage Read Proxy | Stage Refill Instruction & Proxy | Verdict | Action / Exact Insertion Line(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`problems/moe_w4a16/r20/wsk_post.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py) (`W`)<br>[`problems/moe_w4a16/r20/cand_r20_fa.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py) (`F = W + 3693`) | [`wsk_gemm`](file:///home:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L684-L824) — Weight ring (`sw0`, `S` stages) | Generic (`ld.shared.v4.u32`, `ld.shared.v2.u32` in [`wsk_task`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L498-L499)) | Async proxy (`cp.async.bulk.shared::cluster.global` in [`wsk_produce_w`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L362)) | **MISSING** | Add `fence_proxy_async();` before `__syncwarp();` at **W:543 / F:4236** and **W:599 / F:4292** |
| [`problems/moe_w4a16/r20/wsk_post.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py) (`W`)<br>[`problems/moe_w4a16/r20/cand_r20_fa.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py) (`F`) | [`wsk_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L387-L469) — Activation `X` ring (`sx0`, `SX` stages) | Async proxy (`wgmma.mma_async.sync.aligned.m64n*k16` descriptor `B`) | Generic proxy (`cp.async.cg.shared.global` in [`wsk_produce_x`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L417-L441)) | **NOT NEEDED** | Refilled by non-bulk `cp.async.cg` (generic proxy), and read by `wgmma` whose `wgmma.wait_group` implicitly fences async-proxy descriptor reads (PTX §9.7.15.7.3) |
| [`problems/moe_w4a16/cand_r19_fc.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py) (also in `cand_r20_fa.py:1-3693`) | [`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L688-L1320) — Active frozen configs (`CPA` weight ring `LH==0` & `XR` x-ring) + [`mkw_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L2965-L3155) | Generic (`ld.shared.v4.u32`, `ld.shared.u32`) | Generic proxy (`cp.async.cg` / `cp.async.ca`) | **NOT NEEDED** | Non-bulk `cp.async` operates in the generic proxy (PTX §8.6, §9.7.9.25.3.1); only `cp.async.bulk.prefetch.L2` is used |
| [`problems/moe_w4a16/cand_r19_fc.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py) (also in `cand_r20_fa.py:1-3693`) | [`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L496-L508) — Dormant `PT` template branch (`(LH & 16) != 0`) | Generic (`ld.shared.v4.u32` in [`LoadRing::consume_cpa`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L503-L504)) | Async proxy (`cp.async.bulk` in [`pt_produce`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L653-L654)) | **MISSING** *(in dormant template path)* | Add `fence_proxy_async();` before `if (lane == 0) mbar_arrive(...)` at **[`cand_r19_fc.py:506`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L506)** (and [`cand_r20_fa.py:506`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py#L506)). *Note: SASS confirms `ptxas` issues `SYNCS.ARRIVE` while 4 of 5 `LDS.128` are still in flight!* |
| [`problems/moe_w4a16/cand_r19_fc.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py) (also in `cand_r20_fa.py:1-3693`) | [`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L467-L519) — Dormant `BK` template branch (`(LH & 8) != 0`) | Generic (`ld.shared.v4.u32` in [`LoadRing::consume_cpa`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L515-L516)) | Async proxy (`cp.async.bulk` in [`LoadRing::issue_cpa`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L473-L474)) | **MISSING** *(in dormant template path; lane-0-only fence insufficient)* | Move `fence_proxy_async();` out of `if (lane == 0)` at [`cand_r19_fc.py:470`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L470) to all lanes before `__syncwarp();` at **[`cand_r19_fc.py:518`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L518)** (and [`cand_r20_fa.py:518`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py#L518)) |
| [`problems/attention_decode/cand_r12_frozen_c.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py) | [`wv9_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6096-L6600) (WV9), [`sl_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L2210-L2465) (SL PIPE), [`wv_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L4255-L5200), [`dec_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1047), [`ver_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1222), [`vf_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1498) | Generic (`lds32`, `ldmatrix`) in WV9 transposer / SL PIPE; async `wgmma` in WV9 consumer | Generic proxy (`cp.async.cg.shared.global` via [`cp16`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L5828) / [`cp_async16`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1878)) | **NOT NEEDED** | No `cp.async.bulk` shared-memory refills exist in this file; all refills use non-bulk `cp.async.cg` (generic proxy). In WV9, `fence_async_smem()` at [line 6484](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6484) orders the RAW edge (`sts32` → `wgmma`) |
| [`problems/decode_layer/cand_o11a_cz_frozen.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py) | [`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1831-L2460) — Active frozen configs (`CPA` & `XR`) + [`mkw_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L3916-L4110) + [`lsk_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L4684) + attention (`dec`/`ver`/`sl`/`wv`/`wv9`) | Generic (`ld.shared`, `ldmatrix`) / async (`wgmma` in `wv9`) | Generic proxy (`cp.async.cg` / `cp.async.ca`) | **NOT NEEDED** | Active frozen shapes use non-bulk `cp.async` only |
| [`problems/decode_layer/cand_o11a_cz_frozen.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py) | [`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1610-L1662) — Dormant `PT` (`LH & 16`) & `BK` (`LH & 8`) template branches | Generic (`ld.shared.v4.u32`) | Async proxy (`cp.async.bulk`) | **MISSING** *(in dormant template paths)* | `PT`: add `fence_proxy_async();` before **[`cand_o11a_cz_frozen.py:1649`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1649)**.<br>`BK`: add `fence_proxy_async();` in all lanes before `__syncwarp();` at **[`cand_o11a_cz_frozen.py:1661`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1661)** |
| [`problems/prefill_layer/r10/cand_r10_f5.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py) | [`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L1460-L2280), [`ck_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3090-L3260), [`ckw_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3645-L3895) | Generic (`ld.shared`, `ldmatrix`) and async (`wgmma` in `ckw_gemm`) | Generic proxy (`cp.async.cg` / `cp.async.ca`) | **NOT NEEDED** | No `cp.async.bulk` shared-memory copies exist anywhere in this file (`moe_gemm` here is an earlier revision without `PT`/`BK` TMA branches) |

---

## Question 1: `wsk_gemm` in `problems/moe_w4a16/r20/wsk_post.py` (`cand_r20_fa.py`)

Line references below give both `W` ([`problems/moe_w4a16/r20/wsk_post.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py)) and `F` ([`problems/moe_w4a16/r20/cand_r20_fa.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py), where `F = W + 3693`).

### 1.1 Is there a `fence.proxy.async.shared::cta` between each consumer's last generic smem read of a stage and its empty arrive?

**No (`MISSING`).**

1. **Where `fence_proxy_async()` is defined and called:**
   - [`fence_proxy_async()`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L93) is defined at **W:93 / F:3786**:
     ```cuda
     __device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
     ```
   - It is called **only** in the activation producer [`wsk_produce_x`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L387-L469) at **W:397 / F:4090** (inside `flush()`) and **W:449 / F:4142** (after `cpa_wait<0>()`), where it orders the **RAW** transition from non-bulk `cp.async.cg.shared.global` writes of `X` to async-proxy `wgmma` descriptor reads of `X`.
   - It is **never** called in [`wsk_task`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L472-L675) (the consumer warpgroups).

2. **Exact lines of consumer generic shared-memory reads, empty arrives, and producer bulk refills:**
   - **Producer weight refill ([`wsk_produce_w`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L341-L374)):**
     - Waits on the stage's empty barrier `empty[slot]` (`bars + 8u * (S + slot)`) at **W:356 / F:4049**:
       ```cuda
       mbar_wait(bars + 8u * (uint32_t)(S + slot), phase);
       ```
     - Overwrites weight codes (`dst`) and scales (`dst + SUB_W`) in `shared::cta` using [`bulk_g2s`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L85-L87) (`cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes`) at **W:362 / F:4055** (and optional split-half bulk copies at **W:364, 369 / F:4057, 4062**).
   - **Consumer generic shared-memory reads ([`wsk_task`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L472-L675)):**
     - Waits on the stage's full barrier `full[slot]` (`bars + 8u * slot`) at **W:551 / F:4244** (`mbar_wait(bars + 8u * (uint32_t)slot, ph);`).
     - In [`preload_step`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L494-L502), every lane in each of the 8 consumer warps (2 consumer warpgroups × 4 warps) reads 16B of packed INT4 weight codes and 8B of BF16 scales from `sw = sw0 + slot * STAGE_W` using generic `ld.shared.v4.u32` ([`lds128`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L94-L98)) and `ld.shared.v2.u32` ([`lds64`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L99-L103)) at **W:498–499 / F:4191–4192**:
       ```cuda
       lds128(wv[0], wv[1], wv[2], wv[3], sw + r * SUB_W + ks * STEP_W + woff);
       lds64(sv[0], sv[1], sw + r * SUB_W + SUB_CODE + ks * STEP_S + soff);
       ```
       *(In the non-`__CUDA_ARCH__ >= 900` fallback at **W:532–533 / F:4225–4226**, it uses `lds32`.)*
     - For a given stage `slot`, `preload_step` is called for `ks = 0` at **W:569 / F:4262** (with `r = 0`) and **W:573 / F:4266** (for `r = 1 .. RW-1`), and for `ks = i + 1` inside the `i` loop at **W:587 / F:4280**. Thus, the **last generic shared-memory reads of stage `slot`** execute at **W:498–499 / F:4191–4192** during iteration `i = KPS - 2`, tile `r = RW - 1` (invoked from **W:587 / F:4280** when `KPS > 1`, or **W:569, 573 / F:4262, 4266** when `KPS == 1`).
   - **Consumer empty-barrier arrives ([`wsk_task`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L503-L601)):**
     - **Site A — Mid-task release (`k > 0`, releasing the *previous* stage `prev` after `wg_wait<1>()` completes `prev`'s `wgmma` group during step `i = 0` of stage `slot`):**
       - Invoked from **W:594 / F:4287** (`issue_step(i, prev_slot);`, where `prev_slot = (i == 0) ? prev : -1` at **W:584 / F:4277**).
       - Inside `issue_step` at **W:540–545 / F:4233–4238**:
         ```cuda
         wg_wait<1>();
         fence_a(a0, a1, a2, a3);
         if (rel >= 0) {
             __syncwarp();
             if (lane == 0) mbar_arrive(bars + 8u * (uint32_t)(S + rel));
         }
         ```
     - **Site B — Task-end release (releasing the final stage `prev` of the task after `wg_wait<0>()` drains all `wgmma` groups):**
       - At **W:597–600 / F:4290–4293**:
         ```cuda
         wg_wait<0>();
         fence_a(a0, a1, a2, a3);
         __syncwarp();
         if (lane == 0 && !(WSK_CTRL & 1)) mbar_arrive(bars + 8u * (uint32_t)(S + prev));
         ```
     - *(Note: There is also a synthetic benchmarking probe `if (PR == 1)` at **W:487 / F:4180**, which skips all `lds128`/`lds64` reads and immediately arrives on `empty[slot]`; `PR == 0` in all functional and frozen configurations.)*

Neither Site A (**W:543–544 / F:4236–4237**) nor Site B (**W:599–600 / F:4292–4293**) has a `fence.proxy.async.shared::cta` between the stage's last `lds128`/`lds64` (**W:498–499 / F:4191–4192**) and `mbar_arrive`.

---

### 1.2 Does the PTX memory model require `fence.proxy.async.shared::cta` for this WAR?

**Yes.** Under the PTX memory consistency model, a `fence.proxy.async.shared::cta` is strictly required to order a generic-proxy shared-memory read (`ld.shared`) before an async-proxy bulk shared-memory write (`cp.async.bulk`) to overlapping addresses.

1. **Distinct Memory Proxies (PTX ISA §8.6 "Proxies" & §9.7.9.25.2 "Async Proxy"):**
   - Standard load/store instructions (`ld.shared`, `st.shared`, `ldmatrix`) access `.shared` memory through the **generic proxy** (PTX ISA §8.6).
   - Bulk asynchronous copy instructions (`cp.async.bulk.shared::cluster.global...`) access `.shared` memory through the **async proxy** (PTX ISA §9.7.9.25.2, §9.7.9.25.4.1).
   - Per PTX ISA §8.6 and §8.9.5 ("Causality Order"), memory operations performed through different proxies are **not** ordered with respect to one another by ordinary release/acquire synchronization (`mbarrier.arrive` / `mbarrier.try_wait`) unless a proxy fence bridges the two proxies.

2. **Explicit PTX ISA Requirement for `fence.proxy.async` (PTX ISA §9.7.13.4 "Parallel Synchronization and Communication Instructions: `fence`"):**
   - PTX ISA §9.7.13.4 specifies that `fence.proxy.async.shared::cta` establishes an ordering between memory accesses performed via the **generic proxy** prior to the fence in program order and memory accesses performed via the **async proxy** subsequent to the fence in causality order.
   - Without `fence.proxy.async.shared::cta` between thread $T_c$'s `ld.shared` and $T_c$'s synchronization leading to `mbarrier.arrive.release.cta.shared::cta`, the causality chain:
     $$\text{Consumer } \texttt{ld.shared} \xrightarrow{\text{po}} \texttt{bar.warp.sync} \xrightarrow{\text{sw}} \text{Lane 0 } \texttt{mbarrier.arrive} \xrightarrow{\text{sw}} \text{Producer } \texttt{mbarrier.try\_wait.acquire} \xrightarrow{\text{po}} \texttt{cp.async.bulk}$$
     orders generic-proxy accesses before generic-proxy accesses, and async-proxy accesses before async-proxy accesses, but **does not order the generic-proxy `ld.shared` before the async-proxy `cp.async.bulk` write**.

3. **Why `wgmma.fence.sync.aligned` and `wgmma.wait_group.sync.aligned` do NOT satisfy the PTX proxy-fence requirement for `sw0`:**
   - [`wg_fence()`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L140-L142) (`wgmma.fence.sync.aligned`, PTX ISA §9.7.15.7.1) only orders **register** accesses to the warpgroup MMA registers (`a0..a3` and accumulators `d[]`) across threads of the warpgroup. It is not a shared-memory proxy fence.
   - [`wg_wait<N>()`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L146-L149) (`wgmma.wait_group.sync.aligned N`, PTX ISA §9.7.15.7.3 & §9.7.15.4) waits for completion of prior warpgroup MMA operations and implicitly establishes an async-to-generic proxy fence for **shared-memory matrices read by `wgmma.mma_async` via descriptors** (here, activation operand `B` in `sx0`). In `wsk_gemm`, the weights (`A` operand) are passed to `wgmma.mma_async.sync.aligned.m64n*k16.f32.bf16.bf16` **in registers** (`a0, a1, a2, a3`), not via a shared-memory descriptor. `wgmma.wait_group` does **not** establish a generic-to-async proxy fence for arbitrary prior generic `ld.shared` reads (`sw0`) against subsequent `cp.async.bulk` writes.

---

### 1.3 Does any data dependency force the `LDS` to complete before the arrive? (PTX Guarantees vs. What `ptxas` Emits)

It is critical to separate **what the PTX model guarantees** from **what `ptxas` / Hopper hardware scoreboards happen to enforce** in `wsk_gemm`.

#### A. Formal PTX Model Guarantees
In [`wsk_task`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py#L494-L600), the register dataflow for the last weight loads of stage `s` (`i = KPS - 1`, `r = RW - 1`) is:
1. `lds128(wv[0..3], ...)` and `lds64(sv[0..1], ...)` (**W:498–499 / F:4191–4192**) write registers `wv[0..3]` and `sv[0..1]`.
2. In `issue_step(KPS - 1, -1)` (**W:515–545 / F:4208–4238**):
   - `scale2x(s0, s1, sv[...])` and `dequant13(a0..a3, wv[...], qlut, s0, s1)` (**W:517–521 / F:4210–4214**) consume `wv` and `sv` to produce register operands `a0, a1, a2, a3`.
   - `wg_fence()` (`wgmma.fence.sync.aligned`) and `wgmma_bf16<NTC>(..., a0, a1, a2, a3, ...)` (**W:522–523 / F:4215–4216**) consume `a0, a1, a2, a3`.
   - `wg_commit()` (`wgmma.commit_group.sync.aligned`) (**W:539 / F:4232**) commits the `wgmma` group for stage `s`.
3. Before `mbar_arrive(bars + 8u * (S + s))` is executed:
   - Either `wg_wait<0>()` (**W:597 / F:4290**, at task end) or `wg_wait<1>()` (**W:540 / F:4233**, after committing step `i = 0` of stage `s + 1`, leaving only stage `s + 1`'s step-0 group in flight and requiring stage `s`'s step `KPS - 1` group to have completed) is executed, followed by `fence_a(a0, a1, a2, a3)` (`asm volatile("" : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3) :: "memory")` at **W:150–152 / F:3843–3845**) and `__syncwarp()`.

**Why this differs from the `guild.1nterface.ai/t/42` HMMA bug, yet still violates PTX without `fence.proxy.async.shared::cta`:**
- In `mma.sync` (`HMMA`) kernels (such as guild/t/42 and `moe_gemm` `PT` mode examined in Question 2), `mbarrier.arrive` has **no register dependency** on the `HMMA` accumulator registers, and `HMMA` has no `wgmma.wait_group` barrier. Consequently, `ptxas` is free to schedule `LDS` with a scoreboard, hoist `SYNCS.ARRIVE` **above** the `HMMA` and decode ALU instructions that wait on that `LDS` scoreboard, and fire the barrier arrive while the `LDS` is still in flight in the LSU pipeline.
- In `wsk_gemm`, by contrast, `wgmma.mma_async` consumes `a0..a3` (which depend on `wv, sv` from `ld.shared`), `wgmma.commit_group` + `wgmma.wait_group` is a PTX-level synchronous wait instruction (`wg_wait<1>()` / `wg_wait<0>()`) that blocks thread execution until the committed `wgmma` group has completed reading `a0..a3` (PTX ISA §9.7.15.7.3), and `fence_a` is a compiler register barrier with a `"memory"` clobber placed *after* `wg_wait` and *before* `__syncwarp()` / `mbar_arrive`.
- **However**, in the PTX specification:
  1. `fence_a` emits **zero PTX instructions**; it only constrains the C++/LLVM front-end before `ptxas` runs.
  2. Even when `wgmma.wait_group` forces the register value produced by `ld.shared` to be consumed before `mbarrier.arrive` issues, the PTX memory consistency model defines shared-memory proxy coherence via explicit proxy fences (`fence.proxy.async.shared::cta`), not via register consumption of a loaded value. Without `fence.proxy.async.shared::cta`, the PTX program has a formal cross-proxy data race under PTX ISA §8.6 / §8.9.5 / §9.7.13.4.

#### B. `sm_90a` SASS Verification (`nvcc -arch=sm_90a -cubin` + `cuobjdump -sass`)
We compiled `wsk_gemm` from [`problems/moe_w4a16/r20/wsk_post.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py) with `/usr/local/cuda-13.4/bin/nvcc -O3 -std=c++17 -arch=sm_90a -cubin` across the frozen FA template instantiations (`S=4, SX=1, KPS=4, RW=4, NTC={8,16,32}`) and `KPS=1, 2`.

Below is the exact `sm_90a` SASS trace for the consumer inner loop in `_ZN3wsk8wsk_gemmILi4ELi1ELi4ELi4ELi32ELi1ELi0ELi1ELi0ELi2EEEvNS_5WArgsE` (`KPS=4, RW=4, NTC=32`), showing the stage's final generic loads (step `i = 3`, tile `r = 3`) through both empty-barrier arrive sites:

```sass
// === Step i = 2 preload of the LAST sub-step (ks = 3, r = 3) of stage `slot` ===
/*e2d0*/  LDS.128 R16, [R20+UR19+0x1b00] ;                 // W:SB1 (writes scoreboard SB1)
/*e2e0*/  LDS.64  R40, [R72+UR19+0x2300] ;                 // W:SB2 (writes scoreboard SB2)

// === Step i = 3 decode of tile r = 3 (waits on SB1 and SB2 BEFORE HGMMA) ===
/*e310*/  SHF.L.W.U32.HI R109, RZ, 0x4, R17 ;              // R:SB1 (0x002fe4... -> stalls until LDS.128 R16..R19 at 0xe2d0 returns!)
/*e3f0*/  PRMT R108, R40, 0x1010, R41 ;                    // R:SB2 (0x004fc6... -> stalls until LDS.64 R40..R41 at 0xe2e0 returns!)
...
/*e690*/  HMUL2.BF16_V2 R106, R106, R40.reuse ;            // Final BF16 dequant into A regs (R100, R102, R104, R106)
/*e6c0*/  HMUL2.BF16_V2 R100, R100, R108 ;
/*e6d0*/  WARPGROUP.ARRIVE ;                               // wg_fence() (wgmma.fence.sync.aligned)
/*e6e0*/  HGMMA.64x32x16.F32.BF16 R220, gdesc[UR4], R100, gsb0 ; // r=0..3 HGMMAs for step i=3
/*e700*/  HGMMA.64x32x16.F32.BF16 R156, gdesc[UR4], R100, gsb0 ;
/*e720*/  HGMMA.64x32x16.F32.BF16 R92,  gdesc[UR4], R100, gsb0 ;
/*e740*/  HGMMA.64x32x16.F32.BF16 R28,  gdesc[UR4], R100, gsb0 ; // Last HGMMA of stage `slot` commits to gsb0
/*e750*/  WARPGROUP.DEPBAR.LE gsb0, 0x1 ;                  // wg_wait<1>() for step i=3

// === Empty Arrive Site B (task-end release of final stage `prev`) ===
/*e790*/  WARPGROUP.DEPBAR.LE gsb0, 0x0 ;                  // wg_wait<0>() — drains all HGMMAs
/*e7a0*/  WARPSYNC 0xffffffff ;                            // __syncwarp()
/*e7d0*/  @P0 BRA 0xd340 ;                                 // if (lane != 0) skip arrive
/*e7e0*/  SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R2+UR16], RZ ;    // mbar_arrive(empty[prev])

// === Empty Arrive Site A (mid-task release of `prev` during step i=0 of next stage) ===
/*d7f0*/  WARPGROUP.ARRIVE ;
/*d800*/  HGMMA.64x32x16.F32.BF16 R220, gdesc[UR4], R116, gsb0 ; // Next stage step i=0 HGMMAs
...
/*d8e0*/  HGMMA.64x32x16.F32.BF16 R28,  gdesc[UR4], R100, gsb0 ;
/*d900*/  WARPGROUP.DEPBAR.LE gsb0, 0x1 ;                  // wg_wait<1>() — waits for `prev` stage's step i=3 group to finish!
/*d910*/  WARPSYNC 0xffffffff ;                            // __syncwarp()
/*d940*/  @P0 BRA 0xd960 ;                                 // if (lane != 0) skip arrive
/*d950*/  SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R2+UR10], RZ ;    // mbar_arrive(empty[prev])
```

**SASS Answer for `wsk_gemm`:**
- In the SASS currently emitted by `ptxas` (CUDA 13.4) for `wsk_gemm`, **an empty-barrier arrive (`SYNCS.ARRIVE.TRANS64.A1T0` at `0xd950` or `0xe7e0`) CANNOT issue before the stage's last `LDS.128`/`LDS.64` returns to registers**:
  1. Every `LDS.128` (`W:SB1`) and `LDS.64` (`W:SB2`) is waited on by the decode instructions (`SHF.L` with `R:SB1` at `0xe310`, `PRMT` with `R:SB2` at `0xe3f0`) **before** `WARPGROUP.ARRIVE` (`0xe6d0`) and `HGMMA` (`0xe6e0..0xe740`) can issue.
  2. `WARPGROUP.DEPBAR.LE gsb0, 0x1` (`0xd900`) and `WARPGROUP.DEPBAR.LE gsb0, 0x0` (`0xe790`), followed by `WARPSYNC 0xffffffff` (`0xd910` / `0xe7a0`), sit strictly between those decode/HGMMA instructions and `SYNCS.ARRIVE.TRANS64.A1T0` (`0xd950` / `0xe7e0`).
- **However**, `cuobjdump -sass` also confirms that `ptxas` emits **zero `FENCE.VIEW.ASYNC.S` instructions** in the consumer warpgroups (only two `FENCE.VIEW.ASYNC.S` instructions exist in the entire cubin, at `0x0cc0` and `0x1650`, both inside the `X` producer warp `wsk_produce_x`). Thus, the code relies entirely on register-scoreboard draining rather than architectural proxy fencing, and violates the PTX memory model.

---

## Question 2: Check of All Other Rings in the Target Files

### 2.1 General Rule: Do Rings Refilled Only by Non-Bulk `cp.async` Need `fence.proxy.async.shared::cta` on the Empty Arrive?

**No (`NOT NEEDED` for the WAR empty-arrive edge).**

- **PTX ISA Citation:** Under PTX ISA §8.6 ("Proxies") and §9.7.9.25.3.1 ("Data Movement and Conversion Instructions: `cp.async`"), non-bulk asynchronous copy instructions (`cp.async.ca.shared.global`, `cp.async.cg.shared.global`) operate in the **generic proxy**, **not** the async proxy. (By contrast, §9.7.9.25.2 and §9.7.9.25.4.1 specify that `cp.async.bulk` operates in the **async proxy**.)
- Consequently, when a shared-memory ring is:
  1. **Read via generic-proxy instructions** (`ld.shared` / `ldmatrix`) and **refilled via non-bulk `cp.async.{ca,cg}.shared.global`**: both the consumer read and the producer refill execute in the **generic proxy**. A standard barrier (`__syncthreads()` / `bar.sync` or `mbarrier.arrive` + `mbarrier.try_wait`) orders generic-proxy reads before subsequent generic-proxy `cp.async` writes without `fence.proxy.async.shared::cta`.
  2. **Read via async-proxy `wgmma.mma_async` descriptors** and **refilled via non-bulk `cp.async.{ca,cg}.shared.global`** (such as the `X` ring in `wsk_gemm`, the `K` ring in `wv9_kernel`, and the `A`/`B` rings in `ckw_gemm`):
     - On the **RAW** edge (producer non-bulk `cp.async` write → consumer `wgmma` descriptor read), a `fence.proxy.async.shared::cta` **is** required after `cp.async.wait_group` / `cp.async.mbarrier.arrive` completion so the generic-proxy `cp.async` writes become visible to the async-proxy `wgmma` descriptor reads (PTX ISA §9.7.15.4). All reviewed kernels already include this RAW fence.
     - On the **WAR** edge (consumer `wgmma` descriptor read → producer non-bulk `cp.async` refill), PTX ISA §9.7.15.4 ("Asynchronous Multiply-and-Accumulate Instruction: `wgmma.mma_async`") and §9.7.15.7.3 ("`wgmma.wait_group`") state that `wgmma.wait_group.sync.aligned` **implicitly performs an async-to-generic proxy fence** for the shared-memory descriptor reads of the completed `wgmma` groups before subsequent generic-proxy accesses after `wgmma.wait_group`. No additional `fence.proxy.async.shared::cta` is needed before the empty arrive.

---

### 2.2 `problems/attention_decode/cand_r12_frozen_c.py` (WV9, SL PIPE, and Other Kernels)

**File Verdict: `NOT NEEDED` (no ring in this file is refilled by `cp.async.bulk`).**

A full search of [`problems/attention_decode/cand_r12_frozen_c.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py) confirms there are **zero** `cp.async.bulk` instructions anywhere in the file. All async global-to-shared copies use non-bulk `cp.async.cg.shared.global` ([`cp_async16`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1878) at line 1878 and [`cp16`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L5828) at line 5828).

1. **WV9 ([`wv9_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6096-L6600)):**
   - **Architecture:** 3-role warp-specialized pipeline (`S` stages, `K` buffer `kc` and `V` buffer `vc`, plus transposed `V` buffer `vt` with `T_STAGES` stages) synchronized via 4 `mbarrier` sets: `rawb(s)`, `emptyb(s)`, `fullb(s)`, and `vtfreeb(vt_s)` ([lines 6155–6158](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6155-L6158)).
   - **Loader warps (`w >= 8`, [lines 6416–6435](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6416-L6435)):** Wait on `emptyb(s)` ([line 6423](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6423)), refill `kc(s)` and `vc(s)` using **non-bulk** `cp.async.cg.shared.global` (`cp16`, [line 5828](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L5828)), and track completion with `cp.async.mbarrier.arrive.noinc.shared.b64` (`cpa_inc(rawb(s))`, [lines 5831, 6431](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6431)).
   - **Transposer warpgroup (`w in 4..7`, [lines 6437–6491](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6437-L6491)):** Waits on `rawb(s)` and `vtfreeb(vt_s)` ([lines 6444–6445](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6444-L6445)), reads raw `V` from `vc(s)` using generic `lds32` ([lines 6447, 6471](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6447)), writes transposed `V^T` to `vt(vt_s)` using generic `sts32` ([lines 6459, 6481](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6459)), and then executes ([lines 6484–6488](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6484-L6488)):
     ```cuda
     fence_async_smem();
     if (lane == 0) {
         mbar_arrive(fullb(s));
         mbar_arrive(emptyb(s));
     }
     ```
     Here, `fence_async_smem()` (`fence.proxy.async.shared::cta`, defined at [line 5856](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L5856)) is already present before `mbar_arrive(fullb(s))` and `mbar_arrive(emptyb(s))` (ordering the RAW `sts32` write of `vt(vt_s)` and generic `cp.async.cg` write of `kc(s)` before the consumer's async-proxy `wgmma` reads). And because `vc(s)` is refilled by non-bulk `cp.async.cg` (generic proxy), there is no cross-proxy WAR on `vc(s)`.
   - **Consumer warpgroup (`w < 4`, [lines 6493–6600](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6493-L6600)):** Reads both `kc(s)` (`K`) and `vt(vt_s)` (`V^T`) via async-proxy `wgmma.mma_async` shared-memory descriptors (`wgmma_s16` at [line 6506](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6506), `wgmma_s32` at [line 6578](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6578)), drains them with `wg_wait<0>()` / `wg_wait<1>()` ([lines 6510, 6582](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6510)), and releases `emptyb(s)` and `vtfreeb(vt_s)` via `release(k)` ([lines 6500–6503, 6569, 6590–6598](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6500-L6503)). By PTX ISA §9.7.15.7.3, `wgmma.wait_group` implicitly fences the async-proxy descriptor reads before the generic-proxy `sts32` / `cp.async.cg` refills.
   - **Verdict for `wv9_kernel`:** **NOT NEEDED** (for WAR; and `FENCE PRESENT` at [line 6484](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L6484) for the RAW `sts32`/`cp.async.cg` → `wgmma` edge).

2. **SL PIPE ([`sl_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L2210-L2465)):**
   - **Architecture:** Producer warps (`w <NW_PROD`, [lines 2324–2339](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L2324-L2339)) issue **non-bulk** `cp_async16` (`cp.async.cg.shared.global`) into distinct per-tile slots `sb + k * 8192` (not even a modulo ring within one chunk; each `k in 0..nt-1` has its own `8192B` slot and its own `tbar + 8u * k` mbarrier) and signal `cpa_mbar_inc(tbar + 8u * k)` (`cp.async.mbarrier.arrive.noinc.shared.b64`).
   - Consumer warps wait on `tbar + 8u * k` ([line 2354](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L2354)), read `K` and `V` via generic `ldsm_x4` (`ldmatrix`) and `lds32` ([lines 2359–2434](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L2359-L2434)), and synchronize the entire CTA with `__syncthreads()` at [line 2451](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L2451) before the next outer chunk re-inits `tbar`.
   - **Verdict for `sl_kernel` (SL PIPE):** **NOT NEEDED** (non-bulk `cp.async.cg` in generic proxy + CTA-wide `__syncthreads()`).

3. **All Other Kernels in `cand_r12_frozen_c.py` ([`dec_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1047), [`ver_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1222), [`vf_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L1498), [`wv_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/attention_decode/cand_r12_frozen_c.py#L4255)):**
   - All use non-bulk `cp_async16` (`cp.async.cg.shared.global`) ordered by `cp_async_wait_all()` + `__syncthreads()`.
   - **Verdict:** **NOT NEEDED**.

---

### 2.3 `problems/moe_w4a16/cand_r19_fc.py` (and `cand_r20_fa.py` lines 1–3693)

[`problems/moe_w4a16/cand_r19_fc.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py) contains two kernels: [`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L688-L1320) (`mma.sync.aligned.m16n8k16` / HMMA) and [`mkw_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L2965-L3155). (Lines 1–3693 of [`cand_r20_fa.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py) are an exact line-for-line copy of `cand_r19_fc.py`.)

#### A. Active Frozen Configurations (`CPA` Weight Ring `LH == 0` & `XR` Activation Ring) and `mkw_gemm`
- **Verdict:** **NOT NEEDED**.
- In all active shapes dispatched by [`_K1_SHAPES`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L3410-L3436) and [`_K2_SHAPES`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L3438-L3460), `LH = (cfg >> 17) & 31` has `PT = 0` (`(LH & 16) == 0`) and `BK = 0` (`(LH & 8) == 0`).
- These active configurations refill the weight ring (`LoadRing`, [`cand_r19_fc.py:480–495, 520–530`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L480-L530)), activation `X` ring (`XR`, [`cand_r19_fc.py:766–816`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L766-L816)), and `mkw_gemm` weight ring ([`cand_r19_fc.py:2965–3155`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L2965-L3155)) exclusively with **non-bulk** `cp.async.cg.shared.global` / `cp.async.ca.shared.global` (generic proxy), using `cp.async.bulk.prefetch.L2.global` only for L2 cache prefetching.

#### B. Dormant Template Branch 1: `moe_gemm` `PT` Mode (`(LH & 16) != 0` — Producer-Thread TMA `cp.async.bulk` Weight Ring)
- **Verdict:** **MISSING → add `fence_proxy_async();` before `if (lane == 0) mbar_arrive(...)` at [`cand_r19_fc.py:506`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L506) (and [`cand_r20_fa.py:506`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py#L506)).**
- **Code Path ([`cand_r19_fc.py:496–508`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L496-L508) and [`cand_r19_fc.py:639–669`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L639-L669)):**
  - Dedicated producer warp (`warp_id == NW`, running [`pt_produce`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L639-L669)) waits on `empty[sl]` (`mbar + (DSS + sl) * 8u` at [line 649](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L649)) and refills stage `sl` using `bulk_g2s` (`cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes`) at [lines 653–654](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L653-L654).
  - Compute warps (`warp_id < NW`) execute [`LoadRing::consume_cpa`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L496-L508):
    ```cuda
    if constexpr (PT) {
        const int sl = idx % DSS;
        mbar_wait(mbar + (uint32_t)sl * 8u, (uint32_t)((idx / DSS) & 1));
        const uint32_t b = stage_base(sl);
        #pragma unroll
        for (int ni = 0; ni < WN; ++ni)
            lds128(wv4[ni][0], wv4[ni][1], wv4[ni][2], wv4[ni][3], b + ni * 512u + lane * 16u);
        lds128(sc[0], sc[1], sc[2], sc[3], b + WN * 512u + r_off);
        __syncwarp();
        if (lane == 0) mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);
        return;
    }
    ```
  - Notice that `mbar_arrive` on `empty[sl]` ([line 506](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L506)) is called **immediately after `lds128`**, **before** `wv4` and `sc` are even decoded or consumed by `mma16816` (`HMMA`) in `step_body` ([lines 541–569](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L541-L569))!
- **`sm_90a` SASS Verification of `PT` Mode (Direct Reproduction of the `guild.1nterface.ai/t/42` Bug!):**
  Compiling `_ZN3moe8moe_gemmILi8ELi2ELi1ELi2ELi2621458ELb1ELi2ELb0ELb0EEEvNS_8GemmArgsE` (`PT=true`, `LH=20`) to `sm_90a` SASS reveals that `ptxas` literally emits `SYNCS.ARRIVE` while 4 of the 5 `LDS.128` instructions are still in flight:
  ```sass
  /*34d0*/  SYNCS.PHASECHK.TRANS64.TRYWAIT P0, [R51+URZ], R55 ; // mbar_wait(full[sl])
  /*34e0*/  @!P0 NANOSLEEP 0x40 ;
  /*34f0*/  @!P0 BRA 0x34d0 ;
  /*3500*/  WARPSYNC 0xffffffff ;
  /*3530*/  LDS.128 R16, [R53+0xb00] ;                         // W:SB1 (ni=0)
  /*3550*/  LDS.128 R56, [R53+0xd00] ;                         // W:SB2 (ni=1)
  /*3570*/  LDS.128 R68, [R53+0xf00] ;                         // W:SB2 (ni=2)
  /*3580*/  LDS.128 R60, [R53+0x1100] ;                        // W:SB2 (ni=3)
  /*35b0*/  LDS.128 R4,  [R0+0x1300] ;                         // W:SB3 (scales sc[0..3])
  /*35c0*/  SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R52+URZ+0x10], RZ ; // mbar_arrive(empty[sl]) — Wait mask = SB1 ONLY!
  /*35f0*/  LOP3.LUT R44, R56, 0x30003, RZ, 0xc0, !PT ;        // R:SB2 — waits on SB2 AFTER SYNCS.ARRIVE!
  /*3780*/  PRMT R4, R4, UR6, R5 ;                             // R:SB3 — waits on SB3 28 instructions AFTER SYNCS.ARRIVE!
  ```
  Here:
  1. `ptxas` elided `__syncwarp()` (`bar.warp.sync`) at line 505 because the warp was already converged at `0x3500`.
  2. `/*35c0*/ SYNCS.ARRIVE.TRANS64.A1T0` (encoding `0x002fe4000800003f`) only waits on `SB1` (`/*3530*/`). The three weight loads on `SB2` (`/*3550, 3570, 3580*/`) and the scale load on `SB3` (`/*35b0*/`) are **still in flight in the shared-memory pipeline when `SYNCS.ARRIVE` executes**, and there is **no `FENCE.VIEW.ASYNC.S`**. This is the exact bug mechanism described in `guild.1nterface.ai/t/42`.

#### C. Dormant Template Branch 2: `moe_gemm` `BK` Mode (`(LH & 8) != 0` — Per-Warp TMA `cp.async.bulk` Weight Ring)
- **Verdict:** **MISSING → move `fence_proxy_async();` out of `if (lane == 0)` at [`cand_r19_fc.py:470`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L470) so that ALL 32 lanes execute `fence_proxy_async();` before `__syncwarp();` at [`cand_r19_fc.py:518`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L518) (and [`cand_r20_fa.py:518`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py#L518)).**
- **Code Path ([`cand_r19_fc.py:467–479`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L467-L479) and [`cand_r19_fc.py:509–519`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L509-L519)):**
  - In `BK` mode, each warp manages its own `DSS`-stage ring without a separate empty mbarrier: `consume_cpa(s)` ([lines 509–519](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L509-L519)) waits on `mbar[sl]`, issues `lds128` across all 32 lanes into `wv4` and `sc`, and calls `__syncwarp()` ([line 518](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L518)).
  - Immediately afterward in [`step`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L571-L579) ([line 575](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L575), **before** `step_body` decodes `wv4`/`sc`!), the warp calls `issue_cpa(s + DSS)` ([lines 467–479](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L467-L479)), which reuses the same slot `(s + DSS) % DSS == s % DSS`:
    ```cuda
    if constexpr (BK) {
        const uint32_t b = stage_base(slot), m = mbar_addr(slot);
        if (lane == 0) {
            fence_proxy_async();
            mbar_expect_tx(m, BK_BYTES);
            for (int ni = 0; ni < WN; ++ni)
                bulk_g2s(b + ni * 512u, W_s + (size_t)ni * w_n_stride, 512u, m);
            bulk_g2s(b + WN * 512u, S_s, BK_SBYTES, m);
        }
        return;
    }
    ```
  - **Why `if (lane == 0) { fence_proxy_async(); ... }` is broken in both PTX and SASS:**
    1. Under PTX ISA §9.7.13.4, `fence.proxy.async.shared::cta` is a **per-thread** fence: it orders generic-proxy shared-memory accesses made by the *calling thread* before the fence. Because lanes 1..31 read `b + ni * 512u + lane * 16u` in `consume_cpa` ([line 515](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L515)) and never execute `fence_proxy_async()`, their generic-proxy reads are not fenced before lane 0's `bulk_g2s`.
    2. Even worse, in `sm_90a` SASS (`_ZN3moe8moe_gemmILi8ELi2ELi1ELi2ELi1048594ELb1ELi2ELb0ELb0EEEvNS_8GemmArgsE` at `0x4b50..0x4d40`), `ptxas` **elides `__syncwarp()` at line 518** because the warp is already converged! Look at the resulting SASS:
       ```sass
       /*4b50*/  LDS.128 R16, [R113+0x1100] ;                      // W:SB1 (scales)
       /*4b60*/  LDS.128 R88, [R0] ;                               // W:SB1 (ni=0)
       /*4b70*/  LDS.128 R28, [R0+0x200] ;                         // W:SB1 (ni=1)
       /*4b80*/  LDS.128 R20, [R0+0x400] ;                         // W:SB1 (ni=2)
       /*4b90*/  LDS.128 R68, [R0+0x600] ;                         // W:SB1 (ni=3)
       /*4ba0*/  LDS.128 R52, [R0+0x900] ;                         // W:SB1
       // (__syncwarp() at line 518 is completely elided by ptxas!)
       /*4c20*/  LOP3.LUT P0, R7, R36, 0x1f, RZ, 0xc0, !PT ;       // P0 = (lane != 0)
       /*4c30*/  BSSY B0, 0x5010 ;
       /*4c40*/  @P0 BRA 0x5000 ;                                  // Lanes 1..31 branch over FENCE.VIEW.ASYNC.S with SB1 still in flight!
       /*4c50*/  MEMBAR.ALL.CTA ;                                  // Wait mask = 0 (does NOT wait on SB1!)
       /*4c60*/  FENCE.VIEW.ASYNC.S ;                              // Wait mask = SB2 (LDL), does NOT wait on SB1!
       /*4cb0*/  SYNCS.ARRIVE.TRANS64 RZ, [R6+URZ], R37 ;          // mbar_expect_tx
       /*4d40*/  UBLKCP.S.G [UR14], [UR12], UR6 ;                  // cp.async.bulk overwrites slot while SB1 is still un-waited!
       ```
       Because `fence_proxy_async()` was placed inside `if (lane == 0)` *after* `__syncwarp()`, `ptxas` dropped `WARPSYNC` and branched lanes 1..31 away at `0x4c40` before `FENCE.VIEW.ASYNC.S` (`0x4c60`), leaving lanes 1..31's `LDS.128` (`SB1`) completely unfenced when lane 0 issues `UBLKCP.S.G` (`0x4d40`)! Placing `fence_proxy_async()` in **all lanes before `__syncwarp()`** at line 518 forces all 32 lanes to execute `FENCE.VIEW.ASYNC.S` and prevents `ptxas` from eliding the `WARPSYNC` between the `FENCE.VIEW.ASYNC.S` in lanes 1..31 and lane 0's `UBLKCP.S.G`.

---

### 2.4 `problems/decode_layer/cand_o11a_cz_frozen.py`

1. **Active Frozen Kernels in `cand_o11a_cz_frozen.py`:**
   - **Verdict:** **NOT NEEDED**.
   - **MoE kernels ([`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1831-L2460), [`mkw_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L3916-L4110)):** Identical to `cand_r19_fc.py` (with line offset `+1143` in `moe_gemm`). Active frozen shapes in `_K1_SHAPES` / `_K2_SHAPES` have `PT = 0` and `BK = 0` and use non-bulk `cp.async.cg`/`ca` only.
   - **QKV / O-proj / LM-head kernel ([`lsk_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L4684) at line 4684 and [`lsk_head_ns::lsk_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L13656) at line 13656):** Uses direct global loads (`ld.global.nc.v4.u32`) and generic shared memory without `cp.async.bulk`.
   - **Attention Decode kernels ([`dec_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L6111), [`ver_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L6377), [`sl_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L6872) & [line 8138](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L8138), [`wv_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L9114), [`wv9_kernel`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L10355)):** Same as `cand_r12_frozen_c.py`; all refills use non-bulk `cp.async.cg.shared.global` (`cp_async16` / `cp16`), and `wv9_kernel` already has `fence_async_smem()` at [line 10743](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L10743) for the RAW `sts32` → `wgmma` edge.

2. **Dormant `PT` and `BK` Template Branches in `moe_gemm` ([`cand_o11a_cz_frozen.py:1610–1662, 1782–1812`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1610-L1662)):**
   - **Verdict:** **MISSING** *(in dormant template paths)* — identical to `cand_r19_fc.py`:
     - `PT` mode: add `fence_proxy_async();` before **[`cand_o11a_cz_frozen.py:1649`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1649)**.
     - `BK` mode: move `fence_proxy_async();` from `if (lane == 0)` at [`cand_o11a_cz_frozen.py:1613`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1613) to all lanes before `__syncwarp();` at **[`cand_o11a_cz_frozen.py:1661`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1661)**.

---

### 2.5 `problems/prefill_layer/r10/cand_r10_f5.py`

**File Verdict: `NOT NEEDED` (no `cp.async.bulk` shared-memory copies exist in this file).**

1. **MoE GEMM ([`moe_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L1460-L2280)):**
   - This file embeds an earlier (r14) revision of `moe_gemm` whose [`LoadRing`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L1649-L1760) has **no `PT` or `BK` TMA `cp.async.bulk` modes** at all. All shared-memory refills use non-bulk `cp.async.cg.shared.global` / `cp.async.ca.shared.global` ([lines 1473–1482](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L1473-L1482)), with `cp.async.bulk.prefetch.L2.global` ([line 1485](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L1485)) used solely for L2 prefetching.
2. **Dense HMMA GEMM ([`ck_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3090-L3260)):**
   - Uses a 3-stage ring refilled by non-bulk `cp_async16_cg` (`cp.async.cg.shared.global`, [line 3013](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3013)), read by generic `ldmatrix` (`ldm_a_x4`, `ldm_b_x2`), and synchronized with `__syncthreads()` ([line 3174](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3174)). Both reads and refills are in the generic proxy.
3. **Dense WGMMA GEMM ([`ckw_gemm`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3645-L3895)):**
   - Uses a 3-stage ring (`As`, `Bs`) refilled by **non-bulk** `cp_async16_cg` (`cp.async.cg.shared.global`) and read by async-proxy `wgmma.mma_async` descriptors (`D_s` mode).
   - On the RAW edge (generic `cp.async.cg` write → async `wgmma` descriptor read), it already executes `cp_async_wait_group<1>(); fence_async_smem(); __syncthreads();` at [lines 3735–3737](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3735-L3737).
   - On the WAR edge (async `wgmma` descriptor read → generic `cp.async.cg` refill), `wgmma_wait_group<0>()` ([line 3783](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/r10/cand_r10_f5.py#L3783)) implicitly fences the async-proxy descriptor reads before the next iteration's generic `cp.async.cg` refills (PTX ISA §9.7.15.4 / §9.7.15.7.3).

---

## Question 3: Exact Insertion Points for Every Missing Fence

> [!IMPORTANT]
> **Why `fence_proxy_async()` must execute in ALL lanes before `__syncwarp()`, NOT inside `if (lane == 0)` after `__syncwarp()`:**
> 1. **PTX Model (PTX ISA §9.7.13.4):** `fence.proxy.async.shared::cta` orders generic-proxy `shared::cta` accesses performed by the **executing thread** before the fence. Because all 32 lanes of each consumer warp execute `lds128` / `lds64` at distinct lane-dependent addresses (`woff`, `soff`), all 32 lanes must execute `fence.proxy.async.shared::cta` before synchronizing with lane 0 (`__syncwarp()`), which then performs `mbar_arrive` (`mbarrier.arrive.release.cta.shared::cta`).
> 2. **`ptxas` Lowering Hazard:** As demonstrated in the `sm_90a` SASS for `moe_gemm` `BK` mode (`0x4b50..0x4d40`), if `__syncwarp()` is placed *before* `if (lane == 0) { fence_proxy_async(); ... }` when the warp is already converged, `ptxas` optimizes away `WARPSYNC` (`bar.warp.sync`) and branches lanes 1..31 around `FENCE.VIEW.ASYNC.S` while their `LDS.128` scoreboards are still in flight. Placing `fence_proxy_async()` in all lanes *before* `__syncwarp()` forces every lane to drain and fence its generic shared reads before `WARPSYNC` and lane 0's `SYNCS.ARRIVE`.

### 3.1 `wsk_gemm` in [`problems/moe_w4a16/r20/wsk_post.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/wsk_post.py) (`W`) and [`problems/moe_w4a16/r20/cand_r20_fa.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py) (`F`)

1. **Mid-task empty-barrier release (`issue_step`, W:542–545 / F:4235–4238):**
   Insert `fence_proxy_async();` immediately before `__syncwarp();` at **W:543 / F:4236**:
   ```cuda
            wg_wait<1>();
            fence_a(a0, a1, a2, a3);
            if (rel >= 0) {
   +            fence_proxy_async();
                __syncwarp();
                if (lane == 0) mbar_arrive(bars + 8u * (uint32_t)(S + rel));
            }
   ```
2. **Task-end empty-barrier release (`wsk_task`, W:597–600 / F:4290–4293):**
   Insert `fence_proxy_async();` immediately before `__syncwarp();` at **W:599 / F:4292**:
   ```cuda
        wg_wait<0>();
        fence_a(a0, a1, a2, a3);
   +    fence_proxy_async();
        __syncwarp();
        if (lane == 0 && !(WSK_CTRL & 1)) mbar_arrive(bars + 8u * (uint32_t)(S + prev));
   ```

### 3.2 Dormant `PT` and `BK` Template Branches of `moe_gemm` in [`problems/moe_w4a16/cand_r19_fc.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py), [`problems/moe_w4a16/r20/cand_r20_fa.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py), and [`problems/decode_layer/cand_o11a_cz_frozen.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py)

1. **`PT` mode (`LoadRing::consume_cpa`):**
   Insert `fence_proxy_async();` before `__syncwarp();` at **[`cand_r19_fc.py:505`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L505)**, **[`cand_r20_fa.py:505`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py#L505)**, and **[`cand_o11a_cz_frozen.py:1648`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1648)** (immediately preceding `if (lane == 0) mbar_arrive(...)` at line 506 / 1649):
   ```cuda
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni)
                lds128(wv4[ni][0], wv4[ni][1], wv4[ni][2], wv4[ni][3], b + ni * 512u + lane * 16u);
            lds128(sc[0], sc[1], sc[2], sc[3], b + WN * 512u + r_off);
   +        fence_proxy_async();
            __syncwarp();
            if (lane == 0) mbar_arrive(mbar + ((uint32_t)DSS + sl) * 8u);
            return;
   ```
2. **`BK` mode (`LoadRing::consume_cpa` / `LoadRing::issue_cpa`):**
   Insert `fence_proxy_async();` in all lanes before `__syncwarp();` at **[`cand_r19_fc.py:518`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/cand_r19_fc.py#L518)**, **[`cand_r20_fa.py:518`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16/r20/cand_r20_fa.py#L518)**, and **[`cand_o11a_cz_frozen.py:1661`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/decode_layer/cand_o11a_cz_frozen.py#L1661)**:
   ```cuda
            #pragma unroll
            for (int ni = 0; ni < WN; ++ni)
                lds128(wv4[ni][0], wv4[ni][1], wv4[ni][2], wv4[ni][3], b + ni * 512u + lane * 16u);
            lds128(sc[0], sc[1], sc[2], sc[3], b + WN * 512u + r_off);
   +        fence_proxy_async();
            __syncwarp();
            return;
   ```

---

## PTX ISA Reference Summary

- **PTX ISA §8.6 ("Proxies"):** Defines the generic proxy (`ld`, `st`, `atom`, `red`, `ldmatrix`, non-bulk `cp.async`) and specialized proxies including the async proxy (`cp.async.bulk`, `wgmma.mma_async` shared-memory descriptors).
- **PTX ISA §8.8 & §8.9.4–8.9.5 ("Release and Acquire Patterns", "Synchronizes-With", "Causality Order"):** Defines how `mbarrier.arrive` (`.release`) and `mbarrier.try_wait` / `test_wait` (`.acquire`) establish causality order across threads, and requires proxy fences when ordering memory accesses across distinct proxies.
- **PTX ISA §9.7.9.25.2 ("Async Proxy") & §9.7.9.25.4.1 ("`cp.async.bulk`"):** Specifies that `cp.async.bulk` performs memory accesses in the async proxy.
- **PTX ISA §9.7.9.25.3.1 ("`cp.async`"):** Specifies that non-bulk `cp.async.{ca,cg}` performs shared-memory writes in the generic proxy.
- **PTX ISA §9.7.13.4 ("`fence` — `fence.proxy.async`"):** Specifies that `fence.proxy.async.shared::cta` orders generic-proxy `shared::cta` accesses prior to the fence with async-proxy `shared::cta` accesses subsequent to the fence in causality order.
- **PTX ISA §9.7.13.15.13 ("`mbarrier.arrive`") & §9.7.13.15.16 ("`mbarrier.test_wait` / `mbarrier.try_wait`"):** Default `.release.cta` semantics on `mbarrier.arrive.shared::cta` and `.acquire.cta` semantics on `mbarrier.try_wait.parity.shared::cta`.
- **PTX ISA §9.7.15.4 ("`wgmma.mma_async`") & §9.7.15.7.1 / §9.7.15.7.3 ("`wgmma.fence`", "`wgmma.wait_group`"):** `wgmma.fence.sync.aligned` orders register accesses only; `wgmma.wait_group.sync.aligned` waits for warpgroup MMA completion and implicitly fences async-proxy `wgmma` shared-memory descriptor reads before subsequent generic-proxy accesses, but does not fence prior generic-proxy `ld.shared` reads against subsequent `cp.async.bulk` writes.
