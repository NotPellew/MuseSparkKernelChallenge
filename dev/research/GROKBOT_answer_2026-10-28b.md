# Grok Bot answer: QUESTIONS_FOR_YANNIC.md (2026-10-28, second pass)

Written 2026-10-28, around 12:15 CET (UTC+1). Repo HEAD ae4d18c (12:08 CET).
Sources: NVIDIA PTX ISA 9.4, the CUDA Programming Guide, CUTLASS main 91843b71d9, FlashAttention-3 98c1cee and the Triton Gluon docs, plus this repo's code and A/B JSON output. Per the brief, no repo notes (NOTES/HANDOFF/kb/research files) were used as sources.
Tags: MEASURED = I ran it or read raw output; QUOTED = spec or code text; INFERRED = my reasoning.

## 0. Corrections to my earlier answers (GROKBOT_answer_2026-10-28.md and chat)

| Earlier claim | Status | Why |
|---|---|---|
| "NVIDIA practice says no fence for read-only WAR" | **WRONG / overstated** | Only the CUTLASS RS / mixed-input mainloops omit it. NVIDIA's own Programming Guide CLC example, the CUTLASS tile schedulers, FA3's epilogue and Triton's TMA tutorial all fence generic-read → async-write (quotes in §1). |
| "The spec is silent on WAR" | **WRONG** | The Programming Guide says *prior* normal loads are not ordered with the async proxy. PTX's proxy-preserved causality order excludes mixed-proxy pairs, and §8.10.6 covers reads. |
| "mbarrier.arrive release + wait/acquire already orders the reads" | **WRONG by the letter of the spec** | Release/acquire builds base causality order. Cross-proxy pairs also need a proxy fence. |
| "Plain cp.async is generic proxy, so a cp.async ring has no WAR proxy hazard" | **CONFIRMED** | Quotes in §1. In hard5 the cp.async ring path is at ~lines 1037-1039 (`OKC_USE_TMA=0`), **not line 984** as I said. |
| "The PTX 8.6 `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` may be cheaper" | **WRONG** | MEASURED with ptxas 13.4 on sm_90a: it emits `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S`, the same SASS as the full `fence.proxy.async.shared::cta`. Drop that experiment. |
| "Prefill hard2b still loses 5.2% vs base" (in the repo, commit f919765) | **Tool artifact** (the team already corrected it in ae4d18c; I confirm it independently) | See §1.4. |

## 1. Fence-or-not

### Answer
Yes. By the spec, "generic ld.shared reads → mbarrier.arrive → producer wait → cp.async.bulk overwrite" needs a proxy fence by the readers. On sm_90a, though, NVIDIA's own compiler lowers the spec's read-only release fence to a single NOP. So the spec-legal fence for read-only stages costs nothing at the machine level. Your current choice (`NP_READ_PROXY_FENCE` at read-only sites, full fence at generic-write sites) is the right one. The 5.25% / 2–3% / 0.26% costs belong to the full bidirectional fence, which read-only sites no longer need.
**Confidence:** high on the spec reading. Medium-high that the CUDA 13.0 empty-macro build is safe in practice. Formally it has no fence, and it relies on (a) identical SASS to what 13.4 emits for the spec-legal fence, and (b) NVIDIA's lowering being a real statement about sm_90a hardware.

### 1.1 Spec quotes (PTX ISA 9.4, https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
- §8.6 Proxies: "A proxy fence is required to synchronize memory operations across different proxies." Async-proxy accesses include "async-proxy and tensormap-proxy accesses by .async.bulk operations".
- §8.9.5 Causality Order, *proxy-preserved base causality order*: X precedes Y if they are in base causality order and one of the following holds: "X and Y are performed to the same address, using the generic proxy", or they use the same proxy within the same thread block, or they are aliases with an alias proxy fence. **A generic read, then an mbarrier handoff, then an async-proxy write meets none of these without a fence.**
- §8.10.6 Causality axiom: "If a read R precedes an overlapping write W in causality order, then R cannot read from W." This is where WAR lives formally.
- §9.7.10.28.2 (Async proxy, cp.async.bulk): "The cp{.reduce}.async.bulk operations are performed in the asynchronous proxy … Accessing the same memory location across multiple proxies needs a cross-proxy fence … The completion of a cp{.reduce}.async.bulk operation is followed by an implicit generic-async proxy fence." (That implicit fence covers RAW after completion, not WAR before issue.)
- cp.async (non-bulk): "cp.async is treated as a weak memory operation performed in the generic proxy in the Memory Consistency Model."
- §9.7.15.4 membar/fence: "When .sync_restrict is .sync_restrict::shared::cluster::read, .sem must be .release, and the effect of the fence only applies to read operations performed on objects in .shared::cluster". Caution: it "is a non-cumulative fence operation", so **every reading thread must run it**; one elected thread after a bar.sync is not enough. The spec example comment reads "// Release local shared memory via generic proxy (reads only)." It is new in PTX 9.4 and needs sm_90. MEASURED: ptxas 13.4 rejects it with `.version 9.0` ("requires PTX ISA .version 9.4 or later").
- mbarrier.arrive: "If the .sem qualifier is absent, .release is assumed by default". Default scope is .cta. test_wait/try_wait: "All memory accesses (except async operations) requested prior … to mbarrier.arrive having release semantics … are performed and are visible …" This is generic-proxy ordering only.
- wgmma: "An async proxy fence must be used to establish an ordering between prior writes to shared memory matrices and subsequent reads … in a wgmma.mma_async." (This is RAW into wgmma. It does not apply to a stage whose only readers are wgmma: those reads are already in the async proxy.)

### 1.2 CUDA Programming Guide §3.2.2.3.1 "Async Thread and Async Proxy"
https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html
- "Some asynchronous instructions, such as LDGSTS and STAS/REDAS, are modeled using an async thread operating in the generic proxy." For those: "Preceding generic proxy (normal) loads and stores to the same address are guaranteed to be ordered before the asynchronous operation."
- For the async proxy: "Prior and subsequent normal loads and stores to the same address are not guaranteed to maintain their ordering. A proxy fence is required to synchronize them …" **"Prior … loads" is exactly the WAR case.**
- Cluster Launch Control: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html. After a generic read of the CLC response: `// Release read of result to the async proxy: ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_release, ptx::space_shared, ptx::scope_cluster);`. NVIDIA fences the read-only WAR case explicitly.

### 1.3 Code evidence: for and against
**For no fence (the evidence in your QUESTIONS file holds up):**
- CUTLASS `sm90_pipeline.hpp` `PipelineTmaAsync::consumer_release(stage, skip)` is only `empty_barrier_ptr_[stage].arrive(dst_blockid_, is_signaling_thread_ & (!skip));`. `producer_acquire` is the empty-barrier wait followed by `arrive_and_expect_tx`. Neither has a proxy fence. https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/pipeline/sm90_pipeline.hpp
- CUTLASS `sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp`, around lines 937-952, 990-992 and 1019-1022: `warpgroup_wait<…>()`, then `pipeline.consumer_release(smem_pipe_release)`, interleaved with `Utils::copy_tensors_MK(smem_tiled_copy_A, tCsA, …)`. A is a generic smem→reg copy. The file contains no `fence_view_async_shared` anywhere. https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/gemm/collective/sm90_mma_tma_gmma_rs_warpspecialized_mixed_input.hpp

**Against (fence used for generic-read → async-write):**
- CUTLASS `sm90_tile_scheduler_group.hpp` (~605): generic read of `response_ptr_`, then `fence_view_async_shared()`, then `consumer_release`. `sm100_tile_scheduler.hpp` (~430): `ld.shared` of the CLC result, then `fence_view_async_shared()`. (`fence_view_async_shared` = `fence.proxy.async.shared::cta`.)
- FlashAttention-3 `hopper/epilogue_fwd.hpp` (~343): after copying sO out of smem, `cutlass::arch::fence_view_async_shared(); // ensure smem reads are done before next TMA to smem_v`, then the barrier arrive. `epilogue_bwd.hpp` (~260) has the same line, commented out. https://github.com/Dao-AILab/flash-attention/blob/main/hopper/epilogue_fwd.hpp
- Triton Gluon TMA tutorial: `value = smem.load(); fence_async_shared(); tma.async_load(...)`, with the comment "Without the fence, async_load can start copying into smem while the shared memory load is still in progress." https://triton-lang.org/main/getting-started/tutorials/gluon/tma.html
- I found no forum or DeepGEMM statement that read-only WAR is exempt. (DeepGEMM's FP8 mainloops feed both operands through wgmma, so they never hit this case.)

**What reconciles them (INFERRED + MEASURED):** on sm_90a the read-only release fence is a NOP in hardware terms (§1.5). The CUTLASS mainloop is therefore correct in practice, and NVIDIA added the PTX 9.4 qualifier so code could say so legally. That reading is mine, not NVIDIA's.

### 1.4 Your code (MEASURED by reading the files on your PC)
- `problems/moe_w4a16/rebase/cand_vj_hard5.py` L545-561: `NP_WAR_FENCE` = `fence.proxy.async.shared::cta`. `NP_READ_PROXY_FENCE` = the PTX 9.4 read fence when `__CUDACC_VER >= 13.4`, otherwise `asm volatile("" ::: "memory")`. Read-fence call sites: L1300, 1602, 2200, 2405, 2413, 3088. Full fences by tid 0 at L1109 and L1456 (generic-write producer handoffs). The header table says every ring consumer is uint4/uint2 LDS + mma.sync, i.e. read-only generic. That matches the call sites. `mbar_arrive1` is `mbarrier.arrive.shared::cta.b64` (default .release.cta).
- **Reads before the release are plain LDS, not wgmma**, for the MoE ring (codes and scales). In prefill hard1/hard2, the sm_90 X stage is a wgmma operand, but the weight codes and scales are generic uint4/uint2 LDS on every lane, so those stages are mixed. The fence is required there in principle. It is a read-only one, because the generic accesses are reads.
- **cp.async vs TMA ring in hard5:** `ring_issue` (L1026-1040) uses `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` when sm_90 and `OKC_USE_TMA` (default 1). Otherwise every thread loops `cp.async.cg.shared.global` 16 B and ends with `cp.async.mbarrier.arrive.noinc` (~L1037-1039). `ring_issue_all` (L1045-1048) calls it from thread 0 only in TMA mode. Caveat: the single-thread call sites near L1136/1148/1303 would issue only part of the cp.async loop with `OKC_USE_TMA=0`. Because the read fence is free, I no longer recommend switching to cp.async.
- **Prefill hard2b vs base (MEASURED from raw JSON):**
  - `ab_hard2/h2b_vs_base.json` (11:05 CET) shows B/A +3–9% on every shape. It was produced by `vj_ab.py run prefill` with `AB_B_PATH` exported. From 237abcd (04:17 CET) to 4938ceb (12:00 CET), `run` deleted `AB_B_PATH` in ab mode (`elif "AB_B_PATH" in env and mode == "ab": del env["AB_B_PATH"]`), so B was the default file, **hard1 (full fence)**. That 5.2% is the full-fence cost again, not hard2b.
  - The corrected run via `hunks` (`ab_hard2/rename_hunk/hard2b.json`, 11:54 CET) gives hard2b vs base medians of −0.6% to +0.02% (NOISE). `rename.json` (module name only) is also NOISE. This agrees with `sass13/report.txt`: hard2 and hard2b cubin md5 == base md5 on CUDA 13.0.88.
  - **Possibly invalid for the same reason (the team should re-check):** every `vj_ab.py run …` JSON written in that window with `AB_B_PATH` set. That covers `ab_hard2/h2_vs_base.json`, `h2_vs_h1.json` and `h2_nofence.json` (07:48 CET; they show A≈545 vs B≈542, consistent with both sides being fenced), MoE `ab_hard5/h5macro_vs_base.json` (08:17 CET, `run_h5_macro_gate.sh`), `ab_hard5/elect/elect_vs_hard5.json` (11:08 CET, `lab/run_h5_elect.sh`) and prefill `ab_hard1/elect_vs_hard1.json` / `smnr_off_vs_hard1.json`. So the conclusion "elect.sync/setmaxnreg no gain in real files" (f919765) rests on JSONs that may have compared against the wrong B. The `hunks` JSONs (MoE nok6/nok7/nocoop/nosync) pass `b_path` explicitly and are valid.

### 1.5 SASS check I ran on the box (MEASURED, ptxas 13.4.92 from the pip wheel nvidia-cuda-nvcc, sm_90a)
Minimal PTX kernel: `ld.shared.u32` → [fence] → `mbarrier.arrive.shared::cta.b64`:
| Fence | SASS between LDS and SYNCS.ARRIVE |
|---|---|
| none | (nothing) |
| `fence.proxy.async.shared::cta` | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` |
| `fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster` (PTX 9.4) | `NOP` |
| `fence.proxy.async::generic.release.sync_restrict::shared::cta.cluster` (PTX 8.6 or 9.4) | `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` |
So the "lowers to no instruction" claim in the hard5 header is right in substance; strictly, it is one NOP slot. The `MEMBAR.ALL.CTA` in the full fence is what costs time: it waits for all outstanding memory operations, including the next stage's in-flight loads.

### 1.6 Next experiments
1. **Formal check of the 13.0 build (no GPU):** extract the hot MoE and prefill kernels' SASS from the judge-toolchain (13.0) build and the 13.4 build with the read fence. Success: identical instruction streams apart from the NOP slot, with the LDS → SYNCS.ARRIVE order unchanged at every read-only release. `sass13/report.txt` already shows this for prefill (ANSWER_A NO, md5 equal). Repeat it for hard5.
2. **Race evidence (GPU, via dev/gpurun only, once you approve):** `compute-sanitizer --tool racecheck` on hard5/hard2b. Success: no shared-memory hazard reported at ring slots. Caveat (INFERRED): racecheck's async-proxy coverage on sm_90 is limited, so a clean run is supporting evidence, not proof.
3. **Re-run the possibly invalid A/Bs** from §1.4 with `hunks` or the fixed `run`. Success: each conclusion re-stated from a JSON written after 12:00 CET.

## 2. Next dev-box window
Stale. It was written at 07:06 UTC (08:06 CET) and asks for an 8 h window, but the answered row says the VM cap is 12 h today. No answer from me. The parent should ask you whether you still need it.

## 3. Decode roofline open problems
- **OP1 MoE structural holes.** Idea: split the phase-A→B dependency per 512-column slab. W2 needs the full 4096-wide activation only for its K reduction, so W2 can start partial-K accumulation as A-slabs complete (a per-slab ready counter, then split-K atomics or a final reduce). Experiment: instrument per-slab completion times, then build a version with per-slab flags. Success: phase-B start moves earlier by ≥2 µs at T≤32 with no loss at T=256. Confidence: medium-low (adds atomics and a reduce).
- **OP3 qkv on 96/132 SMs.** 16-row tiles give 144 CTAs (1.09 waves, bad). Instead, use a stream-K partition of the same work over exactly 132 CTAs. Experiment: stream-K with a fixup in the epilogue. Success: ≥1.5% layer time at T≤32 and no loss at T≥128. Confidence: medium.
- **OP4 T=256 GEMMs at 55–65% of the ridge.** No new idea beyond trying CUTLASS 3.x ping-pong with 2-SM clusters and TMA multicast of the activation. Success: >70% of the ridge. Confidence: low.
- **OP5 sliding attention latency.** See §4. PDL is the main lever, and it exists only inside decode_layer.
- **Glue kernels.** Being fused already. Nothing to add.

## 4. Sliding-window attention fixed latency, and its PDL status (MEASURED from code)
`problems/attention_decode/rebase/cand_vj_hard4.py` (frozen attention):
- PDL is **implemented but off by default.** Python `OKC_PDL = 0` (L5201). `use_pdl = OKC_PDL if pdl is None else bool(pdl)` (L5335) sets bit 16 of `tma`. The host sets `cudaLaunchAttributeProgrammaticStreamSerialization` only when that bit is set (L4986-4987). Device: `pdl_wait()` = `griddepcontrol.wait` (L1241), `pdl_launch_dependents()` = `griddepcontrol.launch_dependents` (L1248, called at L2937 and L3678 at the tile-loop end; `OKC_PDLLATE=0`).
- **Default (non-PDLKV) prologue order** (L2420-2470): page-index copies (`issue_idx`) are committed *before* `pdl_wait()` (L2430). After it come q, the new k/v and the small constants (cp.async), then `cp_wait<IDXF?1:0>` and the **first STAGES−1 K/V tiles, issued after the wait** ("2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land").
- **`OKC_PDLKV` (CUDA macro, default 0, L448; "decode_layer: build with 1; standalone it costs ~0.3% from code layout")** moves the page indices, constants and first-tile K/V *before* `griddepcontrol.wait` (L2357-2390), with q and the new k/v as direct `__ldcg` loads after it.
- In the standalone attention problem there is no upstream kernel in the timed stream to overlap, so PDL cannot hide the 4.7 µs there. It only pays in decode_layer, where the qkv GEMM precedes attention. "vjeux's kernel already issues the first KV tile before the Q setup" is true only in the PDLKV build; the default build issues page indices first and K/V after the q copies.
- **Experiment (decode_layer only):** build attention with `OKC_PDLKV=1` and launch it with `pdl=True` behind the qkv GEMM, and have the qkv GEMM call `griddepcontrol.launch_dependents` after its last main-loop tile. Success: decode-1 sliding span drops ≥1 µs (of the 37 µs lost), with exact-match outputs. Check first whether the decode_layer files already set both. I did not open them.

## 5. MoE fixed per-call cost
No new code read beyond §1. INFERRED: the routing-table rebuild (2.3–3.8 µs) is the one piece PDL can hide in decode_layer, by running it before `griddepcontrol.wait` when the router logits come from an earlier kernel than the one immediately preceding. Success: ≥1.5 µs off the MoE span at T≤32. Confidence: low-medium.

## 6. Full-layer q_len 8 attention
Closed by you. One untried structure: 1 CTA/SM with a 6–8 stage ring (~200 KB). This trades the second CTA's latency hiding for a deeper ring. Success: the load path goes from ~3.87 toward ≥4.1 TB/s at the verify shapes. Confidence: low (two CTAs/SM usually win for gathers).

## 7. Things I could not verify
- Whether the judge would ever build with nvcc ≥13.4. If it did, the read fence becomes a real NOP instruction, which is still free.
- racecheck behaviour for async-proxy WAR on sm_90. No GPU runs were allowed.
