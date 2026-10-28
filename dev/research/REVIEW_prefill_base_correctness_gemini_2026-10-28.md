# Independent Pre-Submit Correctness Review — Prefill Base

**Verdict: BLOCKER.** While the upstream arithmetic matches vjeux's Apache-2.0 baseline and passes the benchmark check (`76bc6f9c3f55495d`, 1.7917× speedup), two architectural synchronization defects in asynchronous memory proxy handling violate PTX memory consistency rules on NVIDIA Hopper (sm_90a) architectures: (1) a missing consumer shared-memory proxy fence before TMA refill, explicitly disabled by `#define MOE_PROXY_FENCE 0` and absent in Attention consumer releases; and (2) missing global memory proxy fences between generic global stores and subsequent asynchronous TMA loads in Attention staging and MoE gather handoffs.

- **Candidate file:** [`problems/prefill_layer/rebase/cand_vj_base.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py)
- **MD5 hash:** `9a3884c8f5ac016e35815c6e7c337851` (verified)
- **Target environment:** NVIDIA H200 SXM (sm_90a), CUDA-graph replay, CUDA 13.x / Driver 580.x
- **Reference commit:** Upstream `https://github.com/vjeux/okc-2026` commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, file `muse_prefill_layer.py`
- **Scope & Protocol:** Performed as an independent correctness audit. Read [`problems/prefill_layer/rebase/NOTES.md`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/NOTES.md), [`problems/prefill_layer/TASK.md`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/TASK.md), [`problems/prefill_layer/reference.py`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/reference.py), [`dev/kb/infra.md`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/kb/infra.md), and prior defect case studies in [`dev/research/REVIEW_moe_hard2_correctness_astra_2026-10-28.md`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/REVIEW_moe_hard2_correctness_astra_2026-10-28.md). No other prefill reviews were read. Read-only audit; no GPU execution or code modifications.

---

## Findings Summary

| ID | Category | File:Line | Severity | Trigger | Fix Direction |
|---|---|---|---|---|---|
| **F-01** | Async Proxy / Smem | [`cand_vj_base.py:970-971`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L970-L971), [`:1052-1056`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1052-L1056), [`:1472`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1472), [`:2086`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2086), [`:2524`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2524), [`:4335`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L4335), [`:4789`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L4789) | **BLOCKER** | Circular smem ring refill via TMA during multi-stage GEMM and Attention | Re-enable `fence.proxy.async.shared::cta` in producer and release sites |
| **F-02** | Async Proxy / Global | [`cand_vj_base.py:3713-3780`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L3713-L3780), [`:5450-5460`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L5450-L5460), [`:2934-3035`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2934-L3035), [`:2529-2530`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2529-L2530) | **BLOCKER** | Generic global stores to `kt`/`vt` and `xt` read by TMA across PDL boundaries | Insert `fence.proxy.async.global` before TMA loads or after generic store loops |
| **F-03** | Grid Scheduling / Co-residency | [`cand_vj_base.py:2505-2513`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2505-L2513), [`:810-812`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L810-L812) | **NIT / RISK** | Spin-wait on `fa.done` in `moe_fused_persistent` launched without cooperative launch | Use cooperative launch attributes or verify SM occupancy reservation |
| **F-04** | Error Handling | [`cand_vj_base.py:688-692`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L688-L692) | **NIT** | Kernel launch failure in `okc_launch` discards return code | Wrap `cudaLaunchKernelEx` with status check macro |

---

## Detailed Audit Findings

### 1. Missing Consumer Shared-Memory Proxy Fence Before TMA Refill (F-01) — BLOCKER

**Evidence:**
- [`problems/prefill_layer/rebase/cand_vj_base.py:970-971`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L970-L971):
  ```cpp
  #ifndef MOE_PROXY_FENCE
  #define MOE_PROXY_FENCE 0  // not needed for a WAR on generic reads (free either way)
  #endif
  ```
- [`problems/prefill_layer/rebase/cand_vj_base.py:1052-1056`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1052-L1056):
  ```cpp
  DEVI void slot_proxy_fence() {
  #if MOE_PROXY_FENCE && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  #endif
  }
  ```
- Producer refill sites calling the elided fence:
  - [`cand_vj_base.py:1471-1473`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1471-L1473) (`moe_gemm_kernel`)
  - [`cand_vj_base.py:2085-2087`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2085-L2087) (`moe_gemm_persistent`)
  - [`cand_vj_base.py:2523-2525`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2523-L2525) (`moe_fused_persistent`)
- Consumer slot release sites in MoE GEMM:
  - [`cand_vj_base.py:1737`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1737), [`:1750`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1750), [`:1841`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1841), [`:1853`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1853), [`:1857`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1857), [`:1875`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1875), [`:1892`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1892).
- Attention consumer stage release and producer refill sites:
  - [`cand_vj_base.py:4334-4335`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L4334-L4335), [`:4447-4448`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L4447-L4448), [`:4787-4790`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L4787-L4790) (`release_stage`), [`:5451-5460`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L5451-L5460).

**Mechanism & Severity:**
In NVIDIA Hopper (sm_90a), asynchronous bulk copy operations (TMA) operate within the asynchronous memory proxy, while consumer math pipelines (wgmma and LDS) operate within the generic memory proxy. Under the PTX memory model ([PTX ISA Section 9.7.13.1](https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar-fence)), an mbarrier transaction (e.g. `mbar_arrive` / `mbar_wait`) coordinates thread arrival and execution order, but **does not synchronize memory across distinct proxies**. When a shared-memory buffer slot is reused (circular multi-stage pipelining), generic reads must be ordered before subsequent asynchronous writes (WAR hazard).

The author acknowledged this exact requirement at [`cand_vj_base.py:1045-1046`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L1045-L1046):
```cpp
// the async proxy (bulk copy): after the empty-barrier acquire, a proxy fence orders those generic reads before the
// async writes (PTX memory model; compute-sanitizer racecheck flags the slot reuse without it).
```
Despite this acknowledgment, `MOE_PROXY_FENCE` is hard-coded to `0`, completely stripping `fence.proxy.async.shared::cta;` from `slot_proxy_fence()`. Furthermore, none of the consumer release sites issue an async proxy fence before `mbar_arrive`. Under compute-sanitizer `racecheck` or under high SM memory contention during CUDA graph replay, asynchronous TMA writes can overlap retiring generic reads, resulting in shared-memory data corruption. This applies identically to both MoE GEMMs and the custom Attention kernel.

**Fix:**
1. Set `#define MOE_PROXY_FENCE 1` in `cand_vj_base.py:971` so that `slot_proxy_fence()` emits `asm volatile("fence.proxy.async.shared::cta;" ::: "memory");` in the producer after `mbar_wait`.
2. In Attention (`cand_vj_base.py:4787-4790`), add `asm volatile("fence.proxy.async.shared::cta;" ::: "memory");` in `release_stage()` prior to `mbar_arrive`, or in `attn_fwd_kernel` producer after `mbar_wait(bars + 8 * ASTAGES + ...)` before `bulk_g2s`.

---

### 2. Missing Global Memory Proxy Fence Between Generic Global Stores and TMA Loads (F-02) — BLOCKER

**Evidence:**
- Attention staging into global tensors `kt` and `vt`:
  - [`problems/prefill_layer/rebase/cand_vj_base.py:3713-3780`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L3713-L3780) (`attn_prep_kernel` and `attn_prep2_kernel`)
  - [`problems/prefill_layer/rebase/cand_vj_base.py:5450-5460`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L5450-L5460) (`attn_fwd_kernel` producer)
- MoE activation gathering into global tensor `xt`:
  - [`problems/prefill_layer/rebase/cand_vj_base.py:2876-3035`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2876-3035) (`moe_gather_kernel` / `moe_gather_plan`)
  - [`problems/prefill_layer/rebase/cand_vj_base.py:2529-2530`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2529-L2530) (`moe_fused_persistent` GEMM 1 producer)

**Mechanism & Severity:**
In `cand_vj_base.py`, Attention K/V staging (`attn_prep_kernel`) writes cached entries into global workspace buffers `kt` and `vt` using ordinary generic global stores (`*reinterpret_cast<uint4*>(ko + ...) = kv;`). The program enables Programmatic Dependent Launch (PDL) via `#define OKC_PDL 1` ([`cand_vj_base.py:946`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L946)) and `cudaLaunchAttributeProgrammaticStreamSerialization` ([`cand_vj_base.py:688`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L688)). `attn_prep_kernel` calls `pdl_trigger_attn()` (`griddepcontrol.launch_dependents`), allowing `attn_fwd_kernel` to launch concurrently.

In `attn_fwd_kernel`, producer thread 0 calls `pdl_wait_attn()` (`griddepcontrol.wait;`), waiting for `attn_prep_kernel`'s grid execution, and then immediately issues `bulk_g2s` (`cp.async.bulk.shared::cluster.global...`) to read `p.kt` and `p.vt` via TMA.
Crucially, **`griddepcontrol.wait` does not establish an asynchronous proxy fence**. In Hopper sm_90a, writes committed via generic stores reside in L1/L2 caches under generic proxy domain rules; without an explicit `fence.proxy.async.global`, the TMA hardware engine is not guaranteed to see the freshly written global activation bytes, risking stale cache hits.

Similarly, in MoE GEMM 1, `moe_gather_plan` populates `xt` with generic stores; while `moe_fused_persistent` contains an explicit `fence.proxy.async.global` for GEMM 2's handoff ([`cand_vj_base.py:2511`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2511)), it omits `fence.proxy.async.global` for the GEMM 1 input path before reading `fa.g1.xt`.

**Fix:**
Establish an explicit generic-to-async global proxy fence:
1. In `attn_prep_kernel`/`attn_prep2_kernel`, add `asm volatile("fence.proxy.async.global;" ::: "memory");` across all writer threads prior to kernel exit, or execute it in `attn_fwd_kernel` producer thread 0 after `pdl_wait_attn()` before entering the `bulk_g2s` loop.
2. In `moe_fused_persistent`, execute `asm volatile("fence.proxy.async.global;" ::: "memory");` in the producer before launching GEMM 1 TMA loads from `p.xt`.

---

### 3. In-Grid Waits and Co-Residency (F-03) — NIT / ARCHITECTURAL RISK

**Evidence:**
- [`problems/prefill_layer/rebase/cand_vj_base.py:2505-2513`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2505-L2513):
  ```cpp
  if (second) {
    const int need = fa.g1.NT;
    int v;
    while (true) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(fa.done + tile) : "memory");
      if (v >= need) break;
      __nanosleep(64);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  ```
- Kernel launch configuration: [`problems/prefill_layer/rebase/cand_vj_base.py:810-812`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L810-L812), [`:680-692`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L680-L692).

**Analysis:**
`moe_fused_persistent` coordinates the two GEMM stages in a single persistent grid launch. A global task counter (`fa.g1.counter`) monotonically hands out GEMM 1 tasks (`0 .. n1 - 1`), followed by GEMM 2 tasks (`n1 .. nitems - 1`). When a CTA claims a GEMM 2 item, it spins in a `while (true)` loop with `__nanosleep(64)` until all GEMM 1 tiles for that block report completion in `fa.done + tile`.

The kernel is launched with `nctas = st["nsm"]` (132 CTAs on H200), with 384 threads and 227 KB of dynamic shared memory per CTA. Because an SM on H200 only provides ~228 KB of smem, exactly 1 CTA can reside on each SM. All 132 CTAs are resident concurrently throughout execution.
However, because the kernel is launched via standard `cudaLaunchKernelEx` rather than `cudaLaunchCooperativeKernel` (or with `cudaLaunchAttributeCooperative`), the CUDA runtime provides no forward-progress contract for cross-CTA synchronization. If any SM is withheld or preempted (or if `SKINNY_TEST` launches 2 CTAs per SM), spinning CTAs could prevent remaining GEMM 1 CTAs from scheduling, deadlocking the grid. While safe under the current 132-CTA persistent configuration, it remains an architectural non-conformance.

---

### 4. Comprehensive Audit of Other Defect Classes

#### Aligned `bar.sync` Reached From Multiple PCs — CLEAN
Every barrier call site across `cand_vj_base.py` was inspected:
- **MoE Producer/Consumer:** Producer warpgroups (`threadIdx.x < 128` or `>= 256`) exit or participate in distinct mbarrier loops; consumer warpgroups (256 threads) hit `named_bar_sync(1, 256)` uniformly at lines 1381, 1396, 1402, 1418, 1913, 1950, 1959, 1967, 2016, 2020, 2141, 2282, 2311, 2664. All conditions (`if constexpr (GATED)`, `pubq`, `done`) are strictly compile-time or CTA-uniform.
- **Attention Consumers:** `named_bar_sync(1, 128 * NWG)` at lines 5505, 5622, 5629, 5863, 5883. The producer warpgroup returns early at line 5477 and does not participate.
- **Round-Robin Exp2 Barriers:** `named_bar_sync(4 + cx.wg, 256)` at lines 4212, 4541, 4597, 4687, 5092 use distinct barrier IDs per warpgroup (`4 + cx.wg`), with other warpgroups executing matching `named_bar_arrive`.
- **Verdict:** No divergent program counters reach any aligned barrier.

#### Uninitialised Shared Reads on Empty Work — CLEAN
- `rem_tile(0, ...)` explicitly returns `0` ([`cand_vj_base.py:2749`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2749)).
- When an expert receives zero routes (`counts[e] == 0`), `rem_tiles` yields `nr = 0, nb = 0`. In `moe_gather_kernel` ([`cand_vj_base.py:2930`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L2930)) and scatter ([`:3019`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L3019)), `if (n == 0) continue;` skips all shared-memory coordinate reads.
- In combine routines (`moe_combine_kernel` and Triton `_combine_kernel`), `nl == 0` (no local routes for a token) bypasses the accumulation loop and outputs exact zero without reading invalid rows.
- Attention tile loops check `t_begin <= t_last`; empty tile slices set `lA = 0.f` and skip contributions during split reduction (`if (ls != 0.f)`).

#### Nearby and Held-Out Shapes — CLEAN
- `page_size`: Properly supports arbitrary page sizes (e.g. `page_size = 64`), calculating `pos / page * page + pos % page` in `attn_prep_kernel` ([`cand_vj_base.py:3737`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L3737)), `attn_prep2_kernel` ([`:3834`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L3834)), and `qk_prep_kernel`.
- Token counts: `_mm` falls back seamlessly to `torch.mm` for any shape not included in `LT_TOKENS = (753, 3012, 16384)` ([`cand_vj_base.py:6276`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L6276)).
- Fine remainder tiles: `FINE_MIN_T = 2048` switches remainder tile quantization to 32-row multiples. Both `moe_fused_persistent<0>` and `<1>` are pre-compiled and initialized.

#### Prepare Time & Resource Budget — CLEAN
- Upstream check `76bc6f9c3f55495d` reported `prepare_s=54.248`, providing ~245 seconds of headroom under the 300-second competition ceiling.
- `SELFTEST` and `SKINNY_TEST` are `False`. JIT compilation with `load_inline` runs once with clean flags (`-O3`, `-std=c++20`, `--use_fast_math`).

#### Cross-Call State & Replay Safety — CLEAN
- `zb` (work counter, per-tile completion, route counts) is dynamically allocated and zeroed on every call inside the captured graph by `boundary_kernel` / `boundary_rc` ([`cand_vj_base.py:3459`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L3459)).
- `_SIDE_STREAM[0]` is initialized once during `prepare()` and safely synchronized using `wait_stream` fork/join around the router GEMM and pooler.
- No mutable static C++ state or device globals persist across replays (`g_attn_cnt` is guarded by disabled `ATTN_MERGE`).

#### Work Outside Timed Call & Gaming Integrity — CLEAN
- All calculations are performed within `kernel_fn(data, state)`.
- No caching of intermediate tensors derived from `data`.
- No timing harness tampering, frame sniffing, network access, or subprocess creation.

#### Precision & Numerical Representation — CLEAN
- Weights: NVFP4 weights (`w13`, `w2`) are losslessly permuted and repacked into `torch.uint8` in `prepare()` ([`cand_vj_base.py:6300-6330`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L6300-L6330)); dequantization occurs strictly inside registers during wgmma issue.
- Router: The FP32 router weight is split into BF16 `hi` and `lo` halves with FP32 accumulation ([`cand_vj_base.py:447-450`](file:///home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/prefill_layer/rebase/cand_vj_base.py#L447-L450)), which is explicitly sanctioned by problem rules.
- KV Cache: Maintained as FP8 E4M3; queries are cast to E4M3 with scaled RoPE. Activations remain BF16 and residual stream FP32.

#### Apache-2.0 License Compliance — CLEAN
- Lines 1–212 provide complete attribution to upstream `https://github.com/vjeux/okc-2026` commit `3fa2f6b8c529a1107581dda54cfbb0b818223437`, citing file `muse_prefill_layer.py`.
- Complete, unmodified Apache License 2.0 text is included in header comments.

---

## Conclusion & Next Steps

The unhardened candidate `cand_vj_base.py` md5 `9a3884c8f5ac016e35815c6e7c337851` is **BLOCKED** from submission in its current state due to missing memory proxy fences in both shared memory (TMA refill WAR hazard) and global memory (TMA input visibility across PDL boundaries). Although the kernel achieves a 1.7917× speedup on single check runs, the absence of these fences leaves memory consistency undefined under PTX rules, exposing the kernel to data races and corruption during multi-iteration CUDA-graph replay on held-out evaluations.

**Required Remediation before Submit:**
1. Enable `MOE_PROXY_FENCE 1` in `cand_vj_base.py:971` to activate `slot_proxy_fence()` before TMA refills.
2. Add `asm volatile("fence.proxy.async.shared::cta;" ::: "memory");` in Attention `release_stage()` prior to `mbar_arrive`.
3. Add `asm volatile("fence.proxy.async.global;" ::: "memory");` before TMA bulk reads in `attn_fwd_kernel` and `moe_fused_persistent`.
