# Independent pre-submit correctness review — MoE `cand_vj_hard5.py`

**Verdict: CLEAN WITH NITS.** All five earlier blockers identified in the hard2 and hard3 reviews are completely resolved with verified source-level fixes. Every generic → async handoff in both global and shared memory is properly covered. All read-only fence sites are verified to be strictly read-only and lane-correct. Cooperative launch with return-code checking is active, no FP32 weight caching remains, all nearby shapes have safe executable paths, prepare time is ~52.7 s (well under the 300 s cap), and Apache-2.0 licensing and competition rules are strictly respected.

Reviewed on 2026-10-28 for Team NotPellew, H200 / sm_90a, CUDA-graph replay.
Candidate file: `problems/moe_w4a16/rebase/cand_vj_hard5.py`
MD5: **`b5569bc70a0da5ef1d3fef82457d7996`** (verified against local file before and during review).
Predecessors: `cand_vj_hard2.py` (`4fdf3674fbad4ac4ddcbd160d08cc110`), `cand_vj_hard3.py` (`f85f44d2770cd576e65f599e93fe8400`).
Reference guides: `problems/moe_w4a16/rebase/NOTES.md`, `dev/kb/infra.md` (§DECISION / UPDATE / CORRECTION).

Scope: Read-only AST and source tracing of candidate files, diff audits against `cand_vj_base.py`, `cand_vj_hard2.py`, `cand_vj_hard3.py`, and `problems/decode_layer/rebase/cand_vj_np1b.py`. No candidate files were modified; no `okc` commands or GPU launches were executed.

---

## 1. Resolution of the Five Earlier Blockers (hard2 & hard3)

All five blockers from the hard2 (Astra) and hard3 (Kimi) reviews are confirmed fixed:

| # | Blocker description | Origin | Status | Exact file:line evidence |
|---|---|---|---|---|
| **1** | Missing WGS global proxy fence on xA/xB → TMA publication | hard2 P1 | **FIXED** | `cand_vj_hard5.py:2862`, `:2919`, `:2981` (`NP_GLOBAL_PROXY_FENCE()`) |
| **2** | Uninitialised `S.jC[0]` access on an empty chunk (M=385) | hard2 P1 | **FIXED** | `cand_vj_hard5.py:3200–3207` (`wgs_prefix`), `:3215` (`wgs_range`) |
| **3** | Persistent dequantized FP32 fallback weights across calls | hard2 P1 | **FIXED** | Wholly removed; weights remain packed NVFP4 / BF16 / FP32 GS (`:4410–4445`) |
| **4** | Split-unit xB writer finisher missing global proxy fence | hard3 B1 | **FIXED** | `cand_vj_hard5.py:3034–3038` (`NP_GLOBAL_PROXY_FENCE()` before `bar.sync` & `red.release`) |
| **5** | WGS weight-ring missing consumer fence & warp sync before empty arrive | hard3 B2 | **FIXED** | `cand_vj_hard5.py:3087–3092` (`NP_READ_PROXY_FENCE()` + `__syncwarp()` + lane 0 `mbar_arrive1`) |

### Detailed file:line verification:

1. **WGS Global Proxy Fences (Blocker 1 & Blocker 4):**
   - Macro definition (`cand_vj_hard5.py:558–562`):
     ```cuda
     #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
     #define NP_GLOBAL_PROXY_FENCE() asm volatile("fence.proxy.async.global;\n" ::: "memory")
     #else
     #define NP_GLOBAL_PROXY_FENCE() do {} while (0)
     #endif
     ```
   - **TMA x-producer reader acquire site (`:2862`):** In `x_producer`, after polling/acquiring `xready` (phase A) or `doneAs` (phase B), thread 0 executes `NP_GLOBAL_PROXY_FENCE()` before issuing `cp.async.bulk.shared::cluster.global`.
   - **xA gather writer release site (`:2919`):** In `gather_xA`, after every gather thread writes `p.xA` with generic stores, every thread executes `NP_GLOBAL_PROXY_FENCE()`, followed by `CTA_SYNC()` at `:2920`, after which thread 0 publishes `p.xready + j` via `red.release.gpu.global.add.s32` (`:2928`).
   - **Direct xB writer epilogue release site (`:2981`):** In `wgs_flush`, when `!PB`, all threads execute `NP_GLOBAL_PROXY_FENCE()`, followed by `bar.sync` at `:2982`, before thread 0 releases `p.doneAs` via `red.release.gpu.global.add.s32` at `:2986`.
   - **Split-unit xB finisher release site (`:3034–3038`, Blocker 4):** In `wgs_flush`'s finisher branch, after `wgs_epi_tile<PB>` performs generic stores to `p.xB`, lines 3034–3038 contain:
     ```cuda
     if (!PB) {
       NP_GLOBAL_PROXY_FENCE();  // NotPellew np1b K6: this thread's xB stores -> phase B's TMA reads
       asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
       if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
     }
     ```
     This matches `problems/decode_layer/rebase/cand_vj_np1b.py:8106–8110` verbatim. All four global writer and reader publication edges are now closed.

2. **Empty Chunk Handling `nj == 0` (Blocker 2):**
   - In `wgs_range` (`cand_vj_hard5.py:3214–3219`):
     ```cuda
     __device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
       if (nj == 0) { g0 = g1 = 0; return; }   // NotPellew np1b K7: an empty chunk has no stages (S.jC[0] is unset)
       const uint32_t tot = pb ? S.wtotB : S.wtot;
       g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
       g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
     }
     ```
   - In `wgs_prefix` (`cand_vj_hard5.py:3200–3207`), when `nj == 0`, the loop does not run, and `S.wcp[0] = S.wcpB[0] = 0; S.wtot = S.wtotB = 0;` are set cleanly.
   - When `nj == 0`, `wgs_range` returns immediately with `g0 = g1 = 0`. `wgs_stage_at` is never called, and `S.jC[0]` is never accessed. All four stage ranges `S.wgr[0..3]` evaluate to 0. The CTA completes its mandatory joins and grid barriers, avoids invalid memory division, and outputs clean zeros for foreign tokens.

3. **No Persistent FP32 Fallback Weights (Blocker 3):**
   - AST/grep inspection confirms zero instances of `fb_w13`, `fb_w2`, `fb_norm`, `_fallback_dense`, or `fallback_ms`.
   - Weights in `prepare()` (`:4410–4445`) are stored strictly in compliant format: packed NVFP4 uint8 tensors (`wA`, `sA`, `wB`, `sB`), original FP32 global scale scalars (`w13_gs`, `w2_gs`), original BF16 post-norm weights (`post_norm_w`), and a 256-entry int32 LUT for scale transformation. No dequantized FP32 weight matrix exists anywhere in memory or state.

4. **WGS Weight-Ring Consumer Release (Blocker 5):**
   - In `wgs_seg` (`cand_vj_hard5.py:3087–3092`):
     ```cuda
     } else {   // NotPellew h1 K2: every lane fences its code / scale loads, then lane 0 releases the slot
       NP_READ_PROXY_FENCE();
       __syncwarp();
       if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
     }
     ```
   - On the final load group (`lg == 3`), every lane in the consumer warp executes `NP_READ_PROXY_FENCE()`, warp synchronizes via `__syncwarp()`, and lane 0 arrives on `BW_E + ws`. This restores the ordering edge required before the weight producer can issue a TMA refill into that slot.

---

## 2. Complete Audit of Generic → Async Handoffs

Every generic-to-async data transfer in both global and shared memory is mapped and covered:

### A. Global Memory (xA / xB activations → TMA cp.async.bulk)
1. **xA Publication (Phase A):** Generic global stores in `gather_xA` (`:2910–2917`) → `NP_GLOBAL_PROXY_FENCE()` (`:2919`) → `CTA_SYNC()` (`:2920`) → `red.release` to `p.xready` (`:2928`).
2. **xA Consumption (Phase A):** Polling acquire of `p.xready` (`:2856`) → `NP_GLOBAL_PROXY_FENCE()` (`:2862`) → TMA bulk load from `p.xA` (`:2865`).
3. **xB Publication - Direct (Phase A epilogue):** Generic stores in `wgs_epi_tile` (`:2890–2903`) → `NP_GLOBAL_PROXY_FENCE()` (`:2981`) → `bar.sync` (`:2982`) → `red.release` to `p.doneAs` (`:2986`).
4. **xB Publication - Split Finisher (Phase A fixup reduction):** Generic stores in `wgs_epi_tile` (`:3025–3030`) → `NP_GLOBAL_PROXY_FENCE()` (`:3035`) → `bar.sync` (`:3036`) → `red.release` to `p.doneAs` (`:3037`).
5. **xB Consumption (Phase B):** Polling acquire of `p.doneAs` (`:2859`) → `NP_GLOBAL_PROXY_FENCE()` (`:2862`) → TMA bulk load from `p.xB` (`:2865`).

### B. Shared Memory Producer Handoffs (Generic writes → Async reads/writes)
1. **Skinny Prologue (tid 0):** `cand_vj_hard5.py:1109` & `:1456` keep the full `fence.proxy.async.shared::cta;` before the initial `ring_issue`.
2. **Fat Prologue (tid 0):** `cand_vj_hard5.py:2128` keeps the full `fence.proxy.async.shared::cta;` before `fat_issue`.
3. **Fat Nat Path (cp.async x writes → wgmma):** `cand_vj_hard5.py:2172` keeps `if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");`. Generic writes into shared x-stage are fenced before wgmma reads.
4. **Fat Drain after `cp_wait<0>`:** `cand_vj_hard5.py:2243` keeps the full `fence.proxy.async.shared::cta;`.
5. **Early Issue & FAST1:** `cand_vj_hard5.py:2274` & `:3409` keep the full `fence.proxy.async.shared::cta;` before bulk issues.

### C. Shared Memory Consumer Releases (Generic reads → TMA refills)
1. **Skinny Ring 1 (`:1300`):** `NP_READ_PROXY_FENCE()` → `CTA_SYNC()` (`:1301`) → `ring_issue` (`:1303`).
2. **Skinny Ring 2 (`:1602`):** `NP_READ_PROXY_FENCE()` → `CTA_SYNC()` (`:1603`) → `ring_issue_all` (`:1605`).
3. **Fat Unit (`:2200`):** `NP_READ_PROXY_FENCE()` → `CTA_SYNC()` (`:2201`) → `fat_issue` (`:2205`).
4. **WSB Compute Path (`:2405`):** `NP_READ_PROXY_FENCE()` → `CTA_SYNC()` (`:2406`) → `ws_issue` (`:2409`).
5. **Non-WSB Compute Path (`:2413`):** `NP_READ_PROXY_FENCE()` → `__syncwarp()` (`:2414`) → lane 0 `mbar_arrive1(S.wse + sl)` (`:2415`).
6. **WGS Weight Ring (`:3088`):** `NP_READ_PROXY_FENCE()` → `__syncwarp()` (`:3089`) → lane 0 `mbar_arrive1(S.bars + BW_E + ws)` (`:3090`).

---

## 3. Read-Only Fence Sites and Lane Correctness

The read-only macro definition at `cand_vj_hard5.py:550–556`:
```cuda
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define NP_READ_PROXY_FENCE() asm volatile("fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;" ::: "memory")
#else
#define NP_READ_PROXY_FENCE() asm volatile("" ::: "memory")
#endif
```

### Verification per site:
1. **Skinny rings (`:1300`, `:1602`):** Threads execute `LDS` instructions on the weight slot. Partial sums are stored to `S.red`, which is outside the weight slot. Every thread in the CTA executes `NP_READ_PROXY_FENCE()`, then synchronizes at `CTA_SYNC()`, after which thread 0 refills the slot. Strictly read-only; lane-correct across all CTA threads.
2. **Fat unit (`:2200`):** Weights in `slot` are read via `fat_compute_wg` (wgmma descriptor) or `fat_compute` (LDS). Neither routine writes into the weight slot. Every thread in the CTA executes `NP_READ_PROXY_FENCE()`, then `CTA_SYNC()`, before `fat_issue` refills. Strictly read-only; lane-correct.
3. **WSB (`:2405`):** LDS reads of weight slot; partials saved to `S.red`. Every compute thread calls `NP_READ_PROXY_FENCE()`, then `CTA_SYNC()`, then thread 0 issues `ws_issue`. Strictly read-only; lane-correct.
4. **Non-WSB (`:2413`):** LDS reads of weight slot. Every lane in the warp calls `NP_READ_PROXY_FENCE()`, then `__syncwarp()`, then lane 0 arrives on `S.wse + sl`. The subsequent store is to `S.red`, not the weight slot. Strictly read-only; lane-correct.
5. **WGS weight ring (`:3088`):** LDS reads of codes (`cwn`) and scales (`scn`). On load group 3, every lane calls `NP_READ_PROXY_FENCE()`, then `__syncwarp()`, then lane 0 arrives on `BW_E + ws`. Strictly read-only; lane-correct.

### Compiler Lowering and Hardware Semantics:
- **CUDA 13.0 (Judge):** Emits `asm volatile("" ::: "memory")`. This acts as a compiler barrier ensuring no LDS instructions are reordered past the arrival asm, while emitting 0 machine instructions in SASS. Hardware arrival is handled by `mbarrier.arrive` / `CTA_SYNC`.
- **nvcc 13.4:** Emits the PTX 9.4 instruction `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster`, which lowers to NOP on sm_90a (as verified in `dev/kb/infra.md`).
- Both paths guarantee compiler and hardware ordering without illegal instruction rejections.

---

## 4. Weight Storage and Arithmetic Integrity

1. **No FP32 Weight State:** As verified in section 1, no persistent or temporary dequantized FP32 weight tensors exist in `state`.
2. **Weight Representation:**
   - NVFP4 weights remain packed in `uint8` (`wA`, `sA`, `wB`, `sB`, `wAf`, `wBf`, `wAu`, `wBu`, `wAs`, `wBs`).
   - Scales remain E4M3-encoded byte arrays.
   - Global scales remain FP32 scalars.
   - Post-norm weights remain BF16.
   - PRMT scale decode is gated on `_scales_prmt_exact` (`cand_vj_hard5.py:4140–4150`, `:4448–4450`). If exact representation is not possible, it falls back to LUT.
3. **Accumulator and Output Precision:**
   - MMA/WGMMA BF16 inputs with FP32 accumulators.
   - SwiGLU activation computed in FP32, rounded to BF16 intermediate.
   - Final outputs are BF16 (`out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)`).
   - Upstream arithmetic and bit manipulation routines match byte-for-byte.

---

## 5. Cooperative Launch and Occupancy Invariants

1. **Cooperative Launch (`cand_vj_hard5.py:3748–3750`, `:3808–3836`):**
   - Controlled by `g_okc_coop`, initialized to 1, and explicitly set via `_EXTS[defines].okc_set_coop(1)` in Python (`:4276`).
   - Uses `cudaLaunchKernelEx` with attribute `cudaLaunchAttributeCooperative = 1` (and `cudaLaunchAttributeProgrammaticStreamSerialization = 1` if PDL is enabled).
2. **Return Code Checking (`:3831–3835`):**
   ```cpp
   const cudaError_t e = (p.M >= OKC_BIGM) ? cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p)
                                           : cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
   if (e != cudaSuccess) {
     (void)cudaGetLastError();
     TORCH_CHECK(false, "moe_fused cooperative launch (mode ", g_okc_coop, ", grid ", (int)grid, "): ", cudaGetErrorString(e));
   }
   ```
   Unlike hard2 (which ignored return codes), hard5 directly checks `e != cudaSuccess` and raises a clear runtime error.
3. **Occupancy & Residency Safety:**
   - Kernel is declared with `__launch_bounds__(NTL, 1)` at line 3314, establishing `minBlocksPerMultiprocessor = 1`.
   - Grid dimension is set to `torch.cuda.get_device_properties(dev).multi_processor_count` (132 on H200 SXM).
   - 1 block per SM with cooperative launch guarantees all 132 CTAs are co-resident on the device, eliminating deadlock hazards across in-grid barriers (`:3565–3571`) and cross-CTA flag polling.

---

## 6. Nearby Shapes and Preparation Budget

1. **Shape Coverage:**
   - Token dimension `M` is partitioned dynamically:
     - `M <= 4`: TINY module (`TINY_MAX_M = 4`).
     - `5 <= M <= 8`: TINY2 module (`TINY2_MAX_M = 8`).
     - `9 <= M <= 16`: MID module (`MID_MAX_M = 16`).
     - `M > 16`: MAIN WGS module.
   - Chunking for large batches: `for m0 in range(0, M, 384):` chunks sequences into slices of at most 384 tokens.
   - Remainder chunk (e.g. M=385 tail of 1 token): Reaches WGS with foreign routes (`nj == 0`), which enters the zero-stage path (`cand_vj_hard5.py:3215`), avoids out-of-bounds reads, and produces correct zero output.
2. **Preparation Budget (< 300 s):**
   - Lines 4456–4460 use `concurrent.futures.ThreadPoolExecutor(max_workers=4)` to build the four `load_inline` modules in parallel.
   - Measured prepare time on judge run `cb5a68718d314a0d`: **`prepare_s = 52.689 s`**.
   - Headroom under the 300 s rule: **247.3 s** (5.7× margin).

---

## 7. Rules, Cross-Call State & Apache-2.0

1. **State Isolation:**
   - Scratch buffers are allocated in `prepare()` and passed explicitly: `p.ctr`, `p.doneA`, `p.ss`, `p.ybuf`, `p.inter`, `p.xA`, `p.xB`, `p.xready`, `p.doneAs`.
   - Per-launch state cleanup occurs entirely within the kernel:
     - Double-buffered generation counters and `ss` reduction targets are zeroed at launch start (`:3484–3488`).
     - Flags `p.ctr[0..1]`, `doneA`, `xready`, and `doneAs` are zeroed at launch end (`:3575–3583`).
     - Fixup reduction tiles are zeroed immediately upon consumption (`:3023`).
   - No cross-request state leakage or caching.
2. **Timed Call Purity:**
   - `kernel_fn` performs no host synchronization, no harness inspection, no disk I/O, and no reference caching.
   - Diagnostics remain disabled (`DIAG = False`, `DIAG_BW = False`, `DIAG_VARIANTS = {}`, `PDL = False`).
3. **Apache-2.0 License:**
   - Upstream attribution to vjeux commit `3fa2f6b8c529a1107581dda54cfbb0b818223437` is prominently stated at lines 1–53.
   - Full Apache-2.0 license text is preserved at lines 54–255.

---

## 8. Stored Evidence Summary

- **Job 0271 (`0271-grok-h5-macro`):**
  - M=385 soak: `SOAK_ALL_OK` (last row verified zero).
  - Gate test: `gate_m385` `GATE_OK`.
  - Synccheck: `SYNC_CLEAN`, `ERROR SUMMARY 0`.
- **Judge Check `cb5a68718d314a0d`:**
  - Status: `ok`, 5/5 tests passed.
  - Official speedup: **2.3197×** (95% CI [2.2849, 2.3545]).
  - Prepare time: **52.689 s**.
  - Delta vs base: inside 0.37% (noise neutral, well within ±2% judge band).

---

## 9. Nits (Non-blocking observations)

1. **Macro fallback definition (`cand_vj_hard5.py:555`):**
   The CUDA < 13.4 branch defines `NP_READ_PROXY_FENCE()` as `asm volatile("" ::: "memory")` instead of an empty comment `/* empty */` (as updated in `dev/kb/infra.md` §DECISION / CORRECTION). While Job 0371 and SASS dumps confirmed that this clobber emits 0 instructions and adds 0% overhead on judge CUDA 13.0, defining it as an empty macro would be even more minimal. This is completely non-blocking.
2. **`cudaGetLastError()` in launch check (`cand_vj_hard5.py:3833`):**
   `(void)cudaGetLastError();` is called before `cudaGetErrorString(e)` to clear the error state on failure, but does not affect the success path. Standard practice; non-blocking.
3. **Dev-box A/B loss vs base:**
   A/B testing on the dev box shows a ~1.15% geomean slowdown vs unmodified base due to the added synchronization fences (K1, K6 global fences, cooperative launch, etc.). Because these fences are strict correctness prerequisites to prevent graph-replay data corruption, this trade-off is required and within acceptable bounds.

---

## Conclusion

`problems/moe_w4a16/rebase/cand_vj_hard5.py` (md5 `b5569bc70a0da5ef1d3fef82457d7996`) is **CLEAN WITH NITS**. All five historical correctness blockers are verified resolved at the source level. Synchronization, memory spaces, and launch residency are sound. The candidate is ready for submission.
