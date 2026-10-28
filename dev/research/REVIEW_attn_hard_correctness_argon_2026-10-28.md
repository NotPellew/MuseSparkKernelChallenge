# Pre-Submit Correctness Review — `problems/attention_decode/rebase/cand_vj_hard.py`

**Reviewer:** Gemini 4 Argon (`google/gemini-4-argon`, independent correctness review sub-agent)  
**Date:** 2026-10-28  
**Target:** `problems/attention_decode/rebase/cand_vj_hard.py`  
**MD5:** `87b4ea6fd6bf4c6d5d80642be7d4565b` (SHA256: `739a264842e3e8d5060aa0517eec57b0f29a5081f010b9de0426de9b42e8c26a`, 5,431 lines)  
**Base Copy:** `problems/attention_decode/rebase/cand_vj_base.py` (MD5: `5c05547772c26067c09f69a5276f0a09`, judge check `8b38dff903be45ae` at 2.5530×)  
**Upstream:** `h200/vjeux_cmp/vjeux/muse_attention_decode.py` (`vjeux/okc-2026` @ `3fa2f6b8c529a1107581dda54cfbb0b818223437`, SHA256: `0cc4a0668acf7553c0d2c6d5c3a2e7d5c85374a70ad774463e9d2fd9e5d0f883`, Apache-2.0)  
**Judge Check (Exact File):** `300271652ea243a0` — **PASS 2.5678× [2.529, 2.606]**, 16/16 correctness tests, `score_us = 1466.75`  

---

## Verdict: **CLEAN WITH NITS**

**Zero blockers.** `problems/attention_decode/rebase/cand_vj_hard.py` is a minimal, byte-verified hardening of upstream `muse_attention_decode.py` (`v298`). Outside of the Apache-2.0 attribution/license header and the `load_inline` extension name (`okc_attn_v298k23`), the diff consists strictly of two synchronization/launch hardening hunks (K2 and K3) totaling 20 added/modified source lines. Not a single numeric constant, math operation, rounding mode, or launch-plan parameter (`_plan` / `_TUNED`) is altered. All competition rules, precision constraints, nearby-shape paths, and Apache-2.0 license obligations are satisfied.

### Summary of Nits & Residual Upstream Risks

| ID | Severity | Location | Finding | Impact |
|---|---|---|---|---|
| **N1** | NIT | `cand_vj_hard.py:2` | Header comment states `# ... Not frozen.` because those bytes were frozen at judge check `300271652ea243a0` (`NOTES.md:3`). | Cosmetic comment only; must remain untouched to preserve MD5 `87b4ea6fd6bf4c6d5d80642be7d4565b`. |
| **N2** | NIT | `cand_vj_hard.py:5096` vs `5367` | `_supported(cfg)` checks `num_kv_heads % 2 == 0` (`5367`), whereas `run()` asserts `TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0)` (`5096`, requiring `Hkv` to be a power of two). | Non-issue on all Muse Spark configurations (`tp8` has `Hkv=2`, `dp` has `Hkv=16`, and any power-of-two TP divisor of 16 KV heads is a power of two). |
| **R1** | Residual Upstream | `cand_vj_hard.py:1961, 2160, 4168` | Warp-specialized flat kernels (`attn_kernel<1/8, true, 0>`) reach whole-CTA `__syncthreads()` (`bar.sync 0`) from two distinct PCs (`segment<..., ROLE=1>` vs `ROLE=2`). `compute-sanitizer --tool synccheck` flags this (`0063-attn-h-sync`). | Benign on Hopper hardware (all warps arrive converged; `BAR.SYNC` counts per warp). Replacing with non-aligned `barrier.sync 0` (K5/K5b in decode jobs `0041`/`0050`) caused `ptxas` layout changes that induced `wgmma` PC mismatches, so leaving upstream `__syncthreads()` intact is the right call. |
| **R2** | Residual Upstream | `cand_vj_hard.py:3951, 3967, 3973` | Split-KV merge uses unordered `red.global.add.v4.f32` / `red.global.add.f32` into `_workspace`, causing minor bitwise drift across replays (`peak_rel <= 5.7e-5` in 2000-replay H200 soak `0069-attn-h-soak2`). | Fresh computation every replay; well within the 3%–15% relative L2 tolerance (`reference.py:33-36`). |

---

## 1. Complete Diff Audit vs. Upstream (`h200/vjeux_cmp/vjeux/muse_attention_decode.py`)

`cand_vj_base.py` is byte-for-byte identical to `h200/vjeux_cmp/vjeux/muse_attention_decode.py` from upstream line 2 onward (5,194 lines), prepending only the attribution header and Apache-2.0 text. Comparing `cand_vj_hard.py` against upstream yields exactly **6 hunks**:

| Hunk | `cand_vj_hard.py` Lines | Upstream Lines | Category | Exact Change & Verification |
|---|---|---|---|---|
| **1** | `2–220` | — | License / Header | Adds attribution, change notice (K2, K3, `okc_attn_v298k23`, and why K5 is omitted), and the full Apache-2.0 license text (verified byte-identical to `h200/vjeux_cmp/vjeux/LICENSE`). |
| **2 (K2)** | `2144` | after `1924` | WAR Proxy Fence | Inserts `fence_proxy_async();` (`fence.proxy.async.shared::cta;`) immediately before `asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");` inside `if constexpr (TMAPG_ON)` in producer (`ROLE == 1`) of `segment<>`. |
| **3 (K3)** | `4873–4875` | after `4652` | Host State | Adds `static int g_np_coopl = 0;` outside the anonymous namespace before `launch<L>()`. |
| **4 (K3)** | `4971–5006` | `4747–4771` | Cooperative Launch | Defines `const bool coopl = g_np_coopl && q.coop && !cl;`, routes `cl \|\| pdl \|\| coopl` through `cudaLaunchKernelEx`, widens `cudaLaunchAttribute attr[2]` to `attr[3]`, appends `cudaLaunchAttributeCooperative` (`cooperative = 1`) when `coopl` is true, and checks `cudaError_t e = cudaLaunchKernelEx(...)` (clearing `cudaGetLastError()` and throwing `TORCH_CHECK` only on failure `e != cudaSuccess`). |
| **5 (K3)** | `5127` | after `4891` | Host Init | Sets `g_np_coopl = major >= 9 ? 1 : 0;` in `run()` before calling `launch<1>` / `launch<8>`. |
| **6** | `5155` | `4919` | Extension Name | Renames `load_inline` module from `f"okc_attn_v298{tag}_{arch}"` to `f"okc_attn_v298k23{tag}_{arch}"` to prevent reusing a cached unhardened build. |

* **Math & Precision:** Zero changes to any arithmetic, constants, macro defaults (`OKC_*` at lines `281–729`), `_plan` (`5226–5296`), or `_TUNED` (`5205–5212`).
* **K5 Absence:** Confirmed zero occurrences of `barrier.sync 0` in `cand_vj_hard.py`.

---

## 2. Hardening Correctness & Completeness

### 2.1 Proxy Fences Before Releasing TMA- or `cp.async`-Filled Stages (K2)

1. **Producer Page-Index Bulk-Async Ring (`S.pidx[4][80]` / `S.pbar[4]`, `cand_vj_hard.py:1979–2146`):**
   - Active in warp-specialized flat kernels when `TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8)` (`1979`), i.e. `attn_kernel<1, true, 0>` under default flags (`OKC_TMAPG = 1`, `OKC_TMAPG8 = 0`).
   - Producer thread `q == 0` refills `S.pidx[slot]` via `bulk_load` (`cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes`, `877`, `2006`), which writes shared memory via the **async proxy**.
   - All `NP = 128` producer threads wait on `S.pbar[slot]` (`2014`) and read `S.pidx[slot][...]` via generic shared-memory loads (`ld.shared`, `2020`) in `load_pages_t(x, pg)` (`2092`).
   - Before Hunk 2 (K2), the producer warpgroup executed `bar.sync 2, NP` (`2145`) without an intervening proxy fence, allowing `q == 0` on the next tile (`fetch_pages(x + 1 + PD)` where `PS = 4, PD = 3`) to overwrite `S.pidx[(pgb + x) % 4]` in the async proxy without architectural WAR ordering against the generic reads.
   - **K2 fix (`cand_vj_hard.py:2144`):** Every producer thread executes `fence_proxy_async()` (`fence.proxy.async.shared::cta`) after `load_pages_t(x, pg)` and before `bar.sync 2, NP` (`2145`). This establishes the required generic-read $\to$ `fence.proxy.async.shared::cta` $\to$ `bar.sync` $\to$ `cp.async.bulk` WAR ordering across all `NP` threads.

2. **Other Shared-Memory Rings and `wgmma` Proxy Crossings:**
   - **K/V Stage Rings (`S.k`, `S.v`):** `OKC_TMA` is `0` (`823`) and `p.tma` is `0` (`5113`, `5351`). All K/V cache loads into `S.k` and `S.v` use `cp.async.cg.shared.global` (`cp_async16` / `cp_async16_pred` / `cp_async16_zero`, lines `2108–2133`, `2252–2280`, `2504–2512`), not bulk TMA.
   - **Generic Shared Writes (`st.shared` / `stmatrix`) Read by `wgmma` (Async Proxy):** Every generic write into shared memory that feeds a `wgmma` descriptor already has an upstream `fence_proxy_async()` + warpgroup/CTA barrier before `wgmma.mma_async`:
     - `S.q8s` query A-tile writes: fenced at `2673` (`QDIR`) and `2973` (`!QDIR`) before the tile loop's first barrier.
     - New-token K/V row patches into `S.k`/`S.v` for `L == 8`: fenced in `ws_patch_ni` (`1894`), `issue_kv` (`2236`, `2293`), `ws_patch` (`2321`), `ws_acquire` (`2337`), non-WS prologue (`2750`), and `F2` (`3108`), each followed by `csync` / `__syncthreads` / `wgsync` before `wgmma`.
     - Per-tile `V -> V^T` transpose into `S.kvq` (`L == 8`, `PV8`): fenced at `3253` (or `3466` under `LSYNC`, `3549` under `LSYNCN`) followed by `wgsync(wgi)` before PV `wgmma`. Double-buffering of `vtb` (`3221`, `3672`) plus `wgmma_wait<0>()` (`3576`) / `wgmma_wait<1>()` (`3209`) orders async-proxy `wgmma` reads before subsequent generic writes to the same buffer.

### 2.2 In-Grid Waits & Occupancy Guard (K3)

1. **Inventory of In-Grid Waits:**
   - **Per-Request Cooperative Finalize (`!FLAT && M_COOP`, `cand_vj_hard.py:3989–4115`):** Compiled into `MODE` variants with `(MODE & 3) == 3` (`kn[3]`, `kn1[3]`, `ksp[3]`, `ksp1[3]`). Thread 0 arrives on the request's key counter in `p.ws_cnt` (`4032`) and spins (`ld.acquire.gpu.global.s32` + `SPIN_CHECK` + `__nanosleep(64)`, `4040–4049`) until all `n_keys` of `(b, pair)` have arrived.
   - **Flat Cooperative Finalize (`FLAT && (L == 8 || OKC_FLATCOOP1C) && p.coop`, `cand_vj_hard.py:4177–4294`):** Compiled for `L == 8` flat kernel (`attn_kernel<8, true, 0>`) and gated at runtime by `if (p.coop)` (`4663`, `4860`). Even CTAs with empty key ranges (`cs >= ce`, `4661–4670`) enter `flat_finalize`, so all `G = gridDim.x * gridDim.y * gridDim.z` CTAs arrive at `p.ws_cnt + 30020 + (ep & 1)` (`4193`) and wait for `v >= G` (`4207–4212`).
   - **Inactive Spin Paths:** `w0on` (`4569`) and `w0g` (`4621`) are dead code (`OKC_W0ENABLE = 0` at `492`, `OKC_W0L1 = 0` at `470`). `cl_sync` spin (`1368`) is `#else` of `__CUDA_ARCH__ >= 900`; on `sm_90a` it compiles to hardware `barrier.cluster` (`1359`).

2. **Host Occupancy Guard (`cand_vj_hard.py:4913–4969`):**
   - On initialization (`4913–4925`), `launch<L>` queries `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for every cooperative kernel variant (`occ_c` for `kn[3]`, `occ_c1` for `kn1[3]`, `occ_sp` for `ksp[3]`, `occ_sp1` for `ksp1[3]`, and `occ_f` for `attn_kernel<L, true>`) and queries `nsm`.
   - Line `4929` clears `q.coop = 0` if `grid.x * grid.y * grid.z > (p.flat ? occ_f : occ_c) * nsm`.
   - After `kern` is specialized to `kn1[3]`, `ksp[3]`, or `ksp1[3]` (`4936–4950`), lines `4951–4969` (`OKC_COOPGUARD = 1`) re-verify `grid.x * grid.y * grid.z <= occ_k * nsm` using the exact occupancy `occ_k` of the selected specialization `kern`. If exceeded, `q.coop` is cleared to `0` and `kern` is demoted to the non-cooperative split-KV kernel (`plain = kn[1]` / `kn1[1]` / `ksp[1]` / `ksp1[1]`), which uses last-CTA finalize (`4117–4166`) with zero spinning.

3. **Cooperative Launch Enforcement (K3, `cand_vj_hard.py:4971–5006`):**
   - `const bool coopl = g_np_coopl && q.coop && !cl;` (`4971`) is true on `sm_90+` whenever `q.coop` remains `1` after the occupancy guards and the launch is not a cluster launch.
   - `launch<L>` launches `kern` via `cudaLaunchKernelEx` with `cudaLaunchAttributeCooperative` (`4994–4998`). This upgrades the occupancy estimate into a driver-enforced co-residency guarantee for every grid that executes an in-grid wait.
   - If `cudaLaunchKernelEx` fails (`e != cudaSuccess`, `5002–5006`), `cudaGetLastError()` clears the sticky error and `TORCH_CHECK` raises immediately. On the timed success path (`e == cudaSuccess`), `cudaGetLastError()` is not called.
   - Verified in H200 sanitizer job `0063-attn-h-sync` (stack frame `cudaLaunchKernelExC` from `launch<8>` in `okc_attn_v298k23_90a.so` with 0 launch refusals) and judge check `300271652ea243a0` (16/16 pass).

### 2.3 FP32 Atomic-Then-Zero Merge Workspaces Under Graph Replay

1. **Intra-Launch Ordering (`cand_vj_hard.py:3945–4280`):**
   - Split CTAs accumulate rescaled outputs and log-sum-exp denominators into `p.ws_acc` and `p.ws_l` via `red.global.add.v4.f32` / `red.global.add.f32` (`3951`, `3967`, `3973`).
   - All consumer threads synchronize at `csync<WS, NT>()` (`3984`, `4184`), after which thread 0 executes `atom.acq_rel.gpu.global.add.s32` on `p.ws_cnt` (`4032` for per-request coop with `OKC_MERGE3=1`, `4120` for last-CTA finalize with `OKC_MERGE2=1`, `4193` for flat coop with `OKC_MERGE3=1`).
   - By PTX memory-consistency cumulativity, `bar.sync` (`csync`) + `atom.acq_rel.gpu` releases all prior `red.global` writes of every split CTA to GPU scope, and the final arrival's `atom.acq_rel.gpu` (or waiting CTAs' `ld.acquire.gpu.global.s32` at `4041`, `4208`) followed by `csync<WS, NT>()` (`4067`, `4124`, `4243`) acquires them before any finalizing thread reads `ws_acc`/`ws_l` via `__ldcg` and zeroes them via plain stores (`1750–1758`, `1769–1781`, `1798–1813`, `1841–1854`).

2. **Counter & Epoch Hygiene Across Replays (`cand_vj_hard.py:4024–4050, 4185–4213, 5184–5194`):**
   - `_workspace` allocates `ws_cnt` with at least `32,768` `int32` elements (`5189`). All counter regions are disjoint and bounded within `[0, 30023)`:
     - Last-CTA finalize counters: `ws_cnt[0 .. 4095]` (`bp < B * (Hkv / 2) <= 4096`, enforced at `5101`), zeroed by the last CTA at `4162`.
     - Per-request coop (`OKC_PARITY = 1`): alternates between `ws_cnt[8192 + bp]` and `ws_cnt[12288 + bp]` indexed by epoch `ws_cnt[24576 + bp]`. The epoch is staged via `cp.async` in the prologue (`2450–2451`) before any CTA arrives, and the last arriving split zeroes the *other* parity counter (`4035`) and increments the epoch (`4036`).
     - Flat coop (`OKC_PARITY = 1`): alternates between `ws_cnt[30020]` and `ws_cnt[30021]` indexed by epoch `ws_cnt[30022]`, staged at kernel entry (`4381–4384`) and rotated by the last arriving CTA (`4196–4197`).

3. **Cross-Replay Ordering Under CUDA Graphs:**
   - Each `kernel_fn` invocation launches a single `attn_kernel` on `at::cuda::getCurrentCUDAStream()` (`5106`) with `OKC_PDL = 0` (`5216`, so `pdl = false`).
   - Consecutive replays of a single-kernel CUDA graph on the same stream have an implicit hardware stream barrier between kernel completions: all plain zero stores to `ws_acc`, `ws_l`, and `ws_cnt` in replay $N$ complete at GPU scope before replay $N+1$ begins.
   - Confirmed empirically on H200 in `0069-attn-h-soak2`: 2,000 consecutive graph replays across all 12 scored shapes passed reference checks (`ref0=True refN=True`, `SOAK_ALL_OK`).

---

## 3. Competition Rules & Precision Compliance

1. **Header Tag (`cand_vj_hard.py:1`):** Starts with `# okc: problem=muse_attention_decode`.
2. **CUDA Graph Compatibility (`cand_vj_hard.py:5313–5431`):**
   - No host synchronizations (`.item()`, `.cpu()`, `torch.cuda.synchronize()`, tensor prints) inside `kernel_fn`, `_launch`, `run`, or `launch`.
   - All host branches depend strictly on `data["config"]` scalars and tensor shapes/element counts (`numel()`), never on tensor data values.
3. **No Cross-Call Input Caching or Output Replay (`cand_vj_hard.py:5143–5363`):**
   - Module-level dicts cache only the compiled extension (`_MOD`), RoPE inverse frequencies keyed by `(theta, device)` (`_INV_FREQ`), zero-reset scratch workspaces (`_WS`, `_CL`), and device SM count (`_NUM_SMS`).
   - Every `kernel_fn(data)` call allocates a fresh `out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)` (`5322`), computes and writes the new FP8 KV cache rows at `data["cache_loc"]` (`2726–2728`), and computes the attention output from `data`.
4. **No Work Outside Timed Calls / No Harness Tampering:**
   - No `prepare()` function exists (`NOTES.md:7`).
   - No frame inspection, monkey-patching, timing hooks, subprocesses, network access, or environment reads.
   - All diagnostic/profiling macros (`OKC_DBGON`, `OKC_PROF`, `OKC_SEGDBG`, `OKC_SMDBG`, `OKC_CLDBG`, `OKC_FPRO`, `OKC_SPINDBG`, `OKC_XNOWAIT`, `OKC_XHALFPV`, `OKC_XP_*`) are `0`.
5. **Full Window / Context Attendance:**
   - Attends to all keys in `[max(0, p - window + 1), p]` on sliding layers and `[0, p]` on full layers (`2780–2781`, `2844–2852`, `3294–3314`, `4326`). No token skipping, top-k, or pruning.
6. **Precision (`TASK.md:98`):**
   - Q/K RMSNorm and RoPE are computed in FP32 (`2540–2714`).
   - New K and V cache entries are quantized to FP8 E4M3 with `k_scale` / `v_scale` (`2718–2729`).
   - `L == 1`: Queries are kept in FP16 (`2664`), cached FP8 K/V are upcast to FP16 (`cvt2`/`cvt2h`), and QK^T and PV use FP16 `mma.sync` with FP32 accumulation (`2838–2839`, `2913`).
   - `L == 8` (`sm_90`): Queries are rounded to FP8 E4M3 (`2610`, `2660`, `2958`), QK^T and PV use FP8 E4M3 `wgmma.mma_async` with FP32 accumulation (`3183–3198`, `3471–3475`, `3562–3563`), matching SGLang's FA3 FP8 path.
   - Output RMSNorm and `sigmoid(gate)` run in FP32 (`4088–4102`, `4146–4158`, `4264–4278`) before rounding to BF16.

---

## 4. Held-Out and Nearby Shapes Coverage

Every shape accepted by `_supported(cfg)` and `_fits(data)` (`cand_vj_hard.py:5365–5369, 5421–5431`) has a valid, guarded execution path:

- **Batch sizes (`1 <= B <= 512`) and Head Layouts (`tp8`: `Hq=16, Hkv=2`; `dp`: `Hq=128, Hkv=16`):**
  - Full attention, `B == 1`: per-request split-KV (`flat = 0`, `n_splits <= 264` for `L=1`, `252` for `L=8`).
  - Full attention, `1 < B <= 512`: flat kernel (`flat = 1`, `n_splits = max(1, 264 // pairs)`). For `L == 1`, `fpart` handles both `B <= 32` (warp ballot partition, `4489–4533`) and `32 < B <= 512` (multi-chunk warp prefix sum + lane-0 binary-search partition, `4438–4488`). For `L == 8`, warp 0 computes the prefix sum up to `MAXB = 512` (`4438–4458`) and binary-searches `S.cum` (`4649–4660`).
  - Sliding attention (`window = 2048`), any `B`: routes to per-request split-KV (`flat = 0`, `5256–5278`), with `OKC_COOPGUARD` automatically demoting `q.coop = 0` whenever `n_splits * B * pairs > occ_k * nsm` (`4951–4969`).
- **Page Sizes (`page_size = 1, 16, 64`, etc.):**
  - `p.lp = log2(P)` is computed dynamically (`5084–5085`). Page-1 fast paths (`pfast` at `1974`, `OKC_PFASTPR` at `2243`, `OKC_ONETILE` at `2487`, and `OKC_SPEC` at `4946`) all check `p.lp == 0` (`p.P == 1`) and fall back cleanly to general paged addressing `(pg << p.lp) + (pos & (p.P - 1))` when `P > 1`.
- **Speculative `seq_len` Guard (`OKC_SPEC` for `B == 1, P == 1`, `cand_vj_hard.py:4324, 2469–2478, 4358, 4374–4377`):**
  - When `B == 1` and `P == 1`, the kernel speculates `seq = p.max_pages - L`. If a held-out or nearby test passes a padded `page_table` where `seq_lens[0] != max_pages - L`, the kernel checks `seq_real_ != seq` before any K/V loads or global writes (`2472`, `4358`), drains `cp.async`, and re-runs the loop with the true `seq_ld`.
- **Cache Scales (`kv_scale = 1.0`, `1/64`, etc.) & Large Caches (`>= 4 GB`):**
  - `k_scale` and `v_scale` are read from device tensors (`2448–2449`).
  - `p.off32` checks `k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)` (`5099`) and switches to 64-bit byte offsets (`2127`, `2277`) if the cache reaches 4 GB.
- **PyTorch Fallback (`_fallback`, `cand_vj_hard.py:5386–5419`):**
  - Any configuration outside `_supported` or `_fits` (e.g., other `q_len`, `B > 512`) executes `_fallback(data)`, which computes the exact reference semantics in PyTorch.

---

## 5. Apache-2.0 License Compliance

`cand_vj_hard.py` complies with all conditions of Apache License 2.0 Section 4:
- **§4(a) Copy of License:** Lines `19–220` embed the complete text of the Apache License, Version 2.0, verified byte-for-byte identical to `h200/vjeux_cmp/vjeux/LICENSE`.
- **§4(b) Prominent Modification Notices:** Lines `2–17` prominently state that the file was modified from `cand_vj_base.py` / upstream `muse_attention_decode.py` and itemize every change (`K2`, `K3`, `okc_attn_v298k23`), and inline tags (`// NotPellew K2`, `// NotPellew attention hard K3`, `// NotPellew K3`) mark the modified C++/CUDA lines (`2144`, `4873`, `4971`, `4994`, `5127`).
- **§4(c) Attribution & Copyright Retention:** Line `3–5` retains attribution to `https://github.com/vjeux/okc-2026` commit `3fa2f6b8c529a1107581dda54cfbb0b818223437` and `Copyright the authors of https://github.com/vjeux/okc-2026.`
- **§4(d) NOTICE:** Upstream repository contains no `NOTICE` file (`h200/vjeux_cmp/vjeux/ATTRIBUTION.md`).
