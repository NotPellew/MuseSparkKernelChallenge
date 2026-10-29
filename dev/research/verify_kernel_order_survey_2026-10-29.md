# Verification of KernelLab's kernel-order survey (2026-10-29)

Survey: `dev/research/GROKBOT_answer_2026-10-29_kernel_order_survey.md`, claims C1–C52, ideas N1–N5.
Reviewer: T3 review sub-agent (Opus), 2026-10-29 22:14Z. CPU only. No GPU, no box, no okc, no commits.

## Sources used

The external repos were cloned shallow, read-only, into `/tmp/kos_src/<repo>`. Nothing was built or run.

| repo | commit (full) | notes |
|---|---|---|
| Dao-AILab/flash-attention | `98c1cee0ed59307833841cdbf567fe336ceec13a` | `hopper/` |
| deepseek-ai/FlashMLA | `15f13e5030374295491c5ce31b02d7e63a7772c6` | `csrc/sm90/decode/{dense,sparse_fp8}/splitkv_mla.cuh` |
| deepseek-ai/DeepGEMM | `5081f8513af57e61696de4f4f04b0e707ffb503e` | `deep_gemm/include/deep_gemm/…` |
| NVIDIA/cutlass | `e13f5cd4142c43efc37c2f6339923eb4a57afb99` | ping-pong kernel |
| HazyResearch/Megakernels | `7309cec801537b61fea3b50d7dfe454a6cde578e` | |
| NVIDIA/TensorRT-LLM | **not pinned in the survey**; read at HEAD `29693083e1004c8b49c7f8c1a55fbf3aa445a93e` (2026-10-29T20:28Z) | only the two cited files, fetched as raw files |

Short names in the table below: DG = `DeepGEMM/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh`; FA = `flash-attention/hopper/flash_fwd_kernel_sm90.h`; FAM = `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`; FMd / FMs = FlashMLA dense / sparse_fp8 `splitkv_mla.cuh`; CP = `cutlass/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp`.

Our files, md5-checked:
- c1b = `problems/moe_w4a16/unitready/cand_push_c1b.py` (`832a2eae…`)
- hard3 = `problems/attention_decode/rebase/cand_vj_hard3.py` (`8c222e43…`)
- v2bw4 = `problems/decode_layer/np2rr_v2b/cand_v2bw4.py` (`7e60888d…`)
- s8d = `problems/decode_layer/stack/cand_stack8d.py` (`1c738817…`)

## Headline findings

1. **N1 is ≈0 on the MoE board, by construction.** Standalone c1b runs with `PDL = False` (c1b:4379, "Off here: one launch per call gains nothing"). So it never sets `cudaLaunchAttributeProgrammaticStreamSerialization` (c1b:3982-3986), and `griddepcontrol.wait` returns at once.
   - kernel_fn also has no predecessor kernel in the graph. The inputs are already int32 / fp32 / contiguous / aligned, so the `.to()` / `.contiguous()` calls are no-ops (c1b:4652-4656 vs `_gen_input` c1b:4686). One graph node: moe_fused.
2. **C51 holds in its pessimistic form (MEASURED).** In decode the MoE is launched cooperative + PDL (s8d:9139-9143). Our own stamps show the cooperative MoE grid starts only after the predecessor's **last** CTA has left:
   - "MoE enters 0.29–0.32 us after sk2f's last CTA … The cooperative grid starts as soon as the predecessor's last CTA leaves", even when sk2f's tail CTA runs 4–8 µs longer than the rest. Source: `problems/decode_layer/np2rr_p4/HANDOFF.md:63-79`, job 0530.
   - "first CTA entry only 0.2 us before the wait returns". Source: same HANDOFF:21, 0252 stamps.
   - "the cooperative MoE launch waits for the concurrent kernel". Source: D-RF-PF1, `dev/kb/decode_layer.md:321`.
   - So the overlap window N1 could use is ≈0.2 µs per decode layer, and none on the MoE board. **N1 was not built** (Task 3 condition failed; see the last section).
3. **D5 is wrong.** DeepGEMM Mega MoE does have a PDL wait: `cudaGridDependencySynchronize()` at DG:289, run by **all** threads. It comes after the smem clean, the mbarrier inits, the TMEM alloc and `cluster_sync` (DG:239-286), and before the role split and `setmaxnreg` (DG:340-344).
   - This is the safe form of N1: CTA-local setup above the wait, every thread still waits.
4. **N1's "consumers never wait" would be a race in c1b.** c1b's consumer threads read the predecessor's outputs directly with generic loads:
   - `route()` on all NT threads reads `topk_ids` (c1b:3633);
   - `wgs_gather` reads `x` (c1b:3034/3051);
   - the generation read hits `p.ctr+3` (c1b:3626).
   - FA3's consumers can skip the wait only because they read through the producer's TMA. Even there the claim is not airtight: FA3 consumers load `q_descale` / `k_descale` from gmem with no wait (FA:412-413).
   - Also, c1b has **no `setmaxnreg`** at all (grep: 0 hits), so that part of N1's text does not apply.
5. **C47 / D9 is wrong in one important respect.** Weight pre-staging before the PDL wait is not "tested three ways and lost". It is **ADOPTED and shipped**:
   - D-PRE32 (`dev/kb/decode_layer.md:101`, −7.26 µs on the 7-kernel chain);
   - `BFP_PDL_N = 2` in v2bw4:12783-12789 ("weight stages issued before griddepcontrol.wait").
   - The rejected variants (D-O-PRESTAGE, D-RF-PDLKV, D-PFA, M-PFD, M-R2-C1) are real, but they are different edges and mechanisms.
6. **C7's safety rationale is wrong.** DeepGEMM's L1→L2 handoff is not async-proxy-only. The UE8M0 scale factors of the FP8 intermediate are written with **generic** stores (DG:1193-1215), and the input SFs in dispatch are generic too (DG:600-603). Both are later read by TMA (`tensor_map_l2_acts_sf` / `tensor_map_l1_acts_sf`), guarded only by release/acquire, with no `fence.proxy.async.global` anywhere in the repo.
   - So DeepGEMM is not proof that the judge accepts a fence-free handoff (N2 / KB:221).
7. **C49 answered: no, hard3 does not offset P.** In the PV8 path P = `ex2(s·ssc − d)` goes straight to e4m3 (hard3:3422-3425 via `e4m3x4f`). `d` is a **lazy** reference: it moves only when a score passes `d + 8` (hard3:3350-3373, `OKC_LAZYMAX 1` :677, `OKC_PCHK 1` :434). So P ∈ (0, 2^8].
   - At the reference itself P_max = 1, and values below about 2^-9 relative flush to 0, as the survey feared.
   - FA3's fixed +8 offset cannot simply be added. With the 8-log2 lazy headroom, P would reach 2^16, above e4m3's 448. Any offset has to be traded against the threshold (e.g. threshold 4 + offset 4).
   - This is accuracy, not speed. The row sum goes through the same e4m3 P (72-column V^T with 8 row-sum copies, hard3:3413, wgmma at :3468), so numerator and denominator stay consistent, and hard3 passes the judge.

## C1–C52

C = confirmed, W = wrong, P = partly right (the right and the wrong part are named), U = unverifiable. "ours" means this repo.

| # | verdict | reason | theirs | ours |
|---|---|---|---|---|
| C1 | C | The roles and 48/40/208 vs 96/72/168 are exact. The 128 non-epilogue threads come from a static_assert | DG:328-331, :91 | — |
| C2 | C | `atomicAdd_block` count, global `atomic_add` offset, `grid_sync`, `nvlink_barrier`, then TMA pull (load_1d into smem, store_1d to the local L1 ring) | DG:368-381, :393, :422, :433-620 | — |
| C3 | P | Line and comment are exact. But "the weight" is the **top-k routing weight scalar** (`input_topk_weights_buffer`), not GEMM weights. It overlaps the SF copy inside dispatch | DG:577-581 | — |
| C4 | C | xor-release arrive, per-k-block wait before the empty-barrier wait, re-read only while pending, parity-flipped expected mask | `scheduler/mega_moe.cuh:143-166`; `ptx/ld_st.cuh:337-339, :368-372`; DG:723-729 | — |
| C5 | C | `tma_store_wait<0>`, epilogue barrier, elected `arrive` + relaxed `red_add` | DG:1239-1250 | — |
| C6 | C | Ring slot guarded by `ld_acq(l2_empty) == expected` | DG:1060-1063 | — |
| C7 | P | [S] part right: no `fence.proxy.async.global` in DG or its ptx dir; the only proxy fences are tensormap ones (`ptx/tma.cuh:10,15`). The [I] rationale is wrong: generic SF stores feed TMA reads | DG:600-603, :1193-1215 | — |
| C8 | C | SwiGLU, amax (thread → warp → warp pair via smem), UE8M0, E4M3 cast, STSM, TMA store | DG:1066-1226 (amax :1138-1170, ue8m0 :1173, cast :1181, STSM :1191) | — |
| C9 | C | grid_sync, `st_rel_sys` tag, `ld_acq_sys` wait, fp32 accumulation with prefetch, TMA store | DG:1412, :1419, :1440, ~:1471-1487, :1513 | — |
| C10 | C | Comment at :179; TMEM loads ahead, then early `tmem_empty` arrive | DG:179, :1008-1053 | — |
| C11 | C | The wait is the first statement after the smem pointer setup, before the WGS role split (:3470-3476), the FAST1 inits (:3526/:3550, tiny builds) and the WGS/non-FAST1 inits (:3611-3617). It is moot standalone (PDL off, :4379). In decode it is the same at s8d:8588 / v2bw4:8443 | — | c1b:3467 |
| C12 | C | Weight producer and x producer as stated. The ranges come after `bar.sync 7` only under `OKC_WGSPR 1` (:2779). Both producers then `WS_JOIN` before any gmem read | — | c1b:2936-2937, :2964-2972 |
| C13 | C | 4 consumer WGs (NT = 16 warps), RS-wgmma (A in registers), weight ring `WGS_NS = 3`, x ring `OKC_WGSNX 3` | — | c1b:2733, :2731, :2815 |
| C14 | C | Fence, then CTA_SYNC, then tid-0 `red.release` per job | — | c1b:3057-3064 |
| C15 | C | Exact | — | c1b:2997, :3000, :3001-3003 |
| C16 | C | Generic xB stores, then the K6 fence, `bar.sync 3+wg`, `red.release doneAs` (flush). The finisher is the same | — | c1b:3119-3124, :3172-3175 |
| C17 | P | Elements right, order wrong: after the grid barrier the flag **zeroing** (:3739-3747) comes **before** the rsqrt combine. `launch_dependents` is a no-op standalone (PDL off) | — | c1b:3711, :3729-3735, :3739-3747, combine from :3748 |
| C18 | C | The header lists the four K6 sites (a list, not much rationale). The KB sentence is verbatim | — | c1b:46-51; `dev/kb/moe_w4a16.md:221` |
| C19 | C | FP8 activations, FP8/FP4 routed weights, UE8M0, SF copied to TMEM (UTCCP) for block-scaled UMMA | DG:152-156, :894, :1173 | — |
| C20 | P | NVFP4 / PRMT / RS-wgmma right (PRMT exactness guard c1b:4385-4390). The "≈10 µs unhidden" figure is from **M-B256-PROBE** (alu arm 10.0, `dev/kb/moe_w4a16.md:332`), not zzc | — | c1b:4380-4390 |
| C21 | C | | FA:298-304 | — |
| C22 | P | Structure right, but the wait is at **:325** (not :328). The [I] "consumers touch no global input" is wrong: consumers load q/k descales from gmem without the wait (FA:412-413), and SeqlenInfo is built from gmem metadata pointers too | FA:309, :321, :325, :361, :372 | — |
| C23 | C | Exact, comment included | FA:348, :399-400 | — |
| C24 | C | The [I] is confirmed in source: "subtract max by 8.0 so … [0, 256]" (softmax.h:67-68), with row-sum compensation 1/2^8 (softmax.h:147-148) | FA:409-416 | — |
| C25 | C | | FA:435-436 | — |
| C26 | C | EVICT_LAST + mcast; fence_view_async_shared → commit → TransposeBarrier sync → release vt; Q EVICT_FIRST (when !Split) after QueryEmpty | FAM:741-767, :776-790, :815-820 | — |
| C27 | C | Exact condition. Our head dim is 64, so the inference holds | FAM:352-355 | — |
| C28 | C | | FAM:83 | — |
| C29 | C | Order exact | FAM:1170-1206 | — |
| C30 | C | 256 threads, no producer WG, `get_half_V` views of K, BF16/FP16 only. "Seesaw" is not a word in this file | FMd:773-774, `dense/traits.h:22-24` | — |
| C31 | C | Every step and the comment at :794 | FMd:778-827 | — |
| C32 | C | Comment verbatim | FMd:889-898 | — |
| C33 | C | setmaxnreg 192/160/152; 128-bit loads, EVICT_LAST + L2 prefetch hint; float / e8m0 scales to bf16 | FMs:187, :367, :456, :547-560, :584-588 | — |
| C34 | C | `st_async_128b` to the peer, then fence, then the validity flags (comment: "won't be read by async proxy"), then arrive | FMs:589-592, :620-622, :626, :628-640, :645 | — |
| C35 | C | Docstring as quoted. The cache stream is `cp.async.cg` 16 B (hard3:801-813), `STAGES = 4` default (:756); no TMA here. The survey's Gantt row "cp.async/TMA" is loose | — | hard3:218-227 |
| C36 | C | As code. Standalone hard3 runs `OKC_PDL = 0` (hard3:5197), so the late wait only matters in decode. Note a KV `issue_kv` above `pdl_wait` in one path (hard3:2381-2386: past-key cache only, legitimate) | — | hard3:2386, :2426, :4176, :4357, :2933, :3674 |
| C37 | C | Docstring stale for q_len 8: `OKC_PV8 1` → FP8 wgmma `m64n72k32.e4m3` (hard3:3468-3471). Board: the 6 **verify** shapes (q_len 8) take PV8 on sm_90. The 6 **decode** shapes (q_len 1) take `mma.sync f16` for QK (K e4m3→f16, :2835) **and** PV (:2910), so the docstring's "FP8 QK" is wrong for them | — | hard3:224-225, :399-400, :419; TASK table `problems/attention_decode/TASK.md:36-47` |
| C38 | C | V^T fences at :2079 / :3250. :2141 is the K2 page-index WAR fence (shared, not V^T) | — | hard3:2079, :3250, :2141 |
| C39 | C | Sense-reversing flag, two epoch counters, last CTA finalizes + zeroes | — | hard3:~3975-4053 |
| C40 | C | All four citations match | — | `dev/kb/attention_decode.md:86, :187, :194, :209` |
| C41 | C | 2 stages, 16 consumer + 4 other warps, 13 × 16 KB pages, 104 / 64 regs | `Megakernels/include/config.cuh:9, :25-26, :42-44, :50-51` | — |
| C42 | C | Physical page order taken from the previous instruction's `release_lid` | `include/controller/controller.cuh:74-98`; `demos/low-latency-llama/matvec_pipeline.cuh:71` | — |
| C43 | C | The loader streams weights with no gmem wait. Consumer warp 0 runs `gmem_wait` → group sync → `warp::load` of the activations (the TMA variant is commented out) | `matvec_pipeline.cuh:124-160, :312-334` | — |
| C44 | C | TMA store → `store_async_wait` → relaxed `atomicAdd`, `fence.acq_rel.gpu` commented out; volatile spin + nanosleep. The [I] assessment is right | `upgate.cu:109-120, :32-39` | — |
| C45 | C | `prefetch.global.L2` over the tile (under `ENABLE_ACQBULK && ENABLE_PREFETCH`, both 1), then `cudaGridDependencySynchronize`; FP8 dot on CUDA cores (no mma). **Unpinned HEAD** | TRT `llama4Fp8Fp8GemmSwiGLUPerBlockTemplate.cuh:66-101` | — |
| C46 | C | Wait, per-CTA top-1, sigmoid-fused scale, trigger at the end (also :244/:313 for the second kernel). Unpinned HEAD | TRT `llama4MinLatencyMoEOp.cu:84-125, :184, :194, :313` | — |
| C47 | P | Megakernel do-not-retry, D-O-PRESTAGE NO-GO, D-RF-PDLKV 1.0083, D-PFA, M-PFD, M-R2-C1 and per-CTA routing in c1b are all right. **Missing / wrong:** the weight pre-stage before the wait is ADOPTED (D-PRE32) and shipped (`BFP_PDL_N = 2`) | — | `dev/kb/decode_layer.md:100-101, :390, :329, :97`; `moe_w4a16.md:69, :385-388`; v2bw4:12783-12789 |
| C48 | C | Exact-escape repack check and router hi/lo split at the cited lines | — | v2bw4:12022-12031, :14075-14081 |
| C49 | answered | No offset; lazy reference with 8-log2 headroom. See headline 7 | FA softmax.h:67-69 | hard3:3350-3373, :3422-3425 |
| C50 | P | No MoE **KB** row on ping-pong / stagger. The literal grep is not empty: an incidental hit at KB:360. And `problems/moe_w4a16/NOTES.md:966` already names "decode / MMA ping-pong (two consumer warpgroups alternating decode and wgmma)" as an untested design ingredient | — | `dev/kb/moe_w4a16.md`; NOTES.md:966 |
| C51 | C (pessimistic branch, MEASURED) | Programming model: PDL lets the secondary launch once every primary CTA has triggered or exited, and CTAs are then placed as resources free. c1b needs ~226 KB dynamic smem and 1 CTA/SM on a 132-CTA cooperative grid. Our measurements show it does not start early: it enters ≈0.3 µs after the predecessor's **last** CTA, even with a 4–8 µs single-CTA tail, and the first entry is only ≈0.2 µs before the wait returns. On the MoE board there is no PDL edge at all | — | s8d:9139-9143; c1b:4379; `np2rr_p4/HANDOFF.md:21, :63-79`; `decode_layer.md:321, :338` |
| C52 | U | An opinion. I would rank N1 last for the MoE board (≈0) and N2 / N3 first, as the only ideas with a measured cost behind them (see below) | — | — |

D rows the brief asked for:
- **D5: W** (see headline 3).
- **D8: C** (resolved). hard3 builds the block's new K/V (norm, RoPE, e4m3) into smem `S.kn` / `S.vn` (hard3:1441), writes them to the gmem cache (~:2724), and patches them into the tile's smem stage from `S.kn/S.vn`. Patch sites: producer mode `ws_patch` (:2307-2318), consumer mode (:3098-3105), and the q8 QK fence at :2747. It closes with `fence.proxy.async.shared::cta`. The cache stream never re-reads the new rows (positions ≥ seq are zero-filled, then patched). So no global proxy round trip is needed, unlike FA3 C23.
- **D1:** plausible, but their SF still crosses generic → TMA (C7).
- **D2, D4:** plausible.
- **D3:** consistent with `problems/moe_w4a16/TASK.md:76-77`.
- **D6, D7:** consistent with C27 / C40.
- **D9:** W (headline 5).

## N1–N5

The decode MoE is the c1b family. Its entry in s8d:8581-8588 is the same (wait first, cooperative + PDL). Overall rank = decode rank.

| idea | premise true? | realistic gain | cost / risk | call |
|---|---|---|---|---|
| **N1** move the wait down | **No on the MoE board**: PDL off and one graph node, so the gain is exactly 0. In decode, only the ≈0.2 µs entry → wait-return window exists (C51). "Consumers never wait" is a race in c1b (headline 4). The safe form is DeepGEMM's: CTA-local smem / mbarrier / LUT setup above the wait, every thread still waits, every gmem access below. In c1b WGS the only movable work is the tid-0 mbarrier inits, S.* stores and the role split (PRMT builds skip the LUT). The `p.ctr+3` generation load must stay below | MoE **0 %**. Decode ≤ 0.2 µs per layer ≈ ≤ 0.1–0.25 % at T1, ≈0.1 % geomean: under the 1 % decode noise line, so not measurable on the judge | Low code, but needs a SASS check (M-K3BUG). The risk is a silent race if anything gmem moves up | **Do not build as a round.** At most a free rider in the next decode MoE rebuild, with DeepGEMM-style placement and the SASS gate |
| **N2** TMA-store xB handoff | Partly. The K6 gfence cost is real: overall MoE 1.0029 (NOISE), bs256 **1.0066 REAL LOSS** (`problems/moe_w4a16/rebase/NOTES.md:70`). That is the ceiling. But DeepGEMM is not a fence-free precedent (C7). c1b smem is 231168 B (`moe_w4a16.md:395`), so there is no room for a 16 KB/WG staging buffer; it would have to reuse a ring slot | MoE 0–0.3 % (≤ 0.66 % at bs256, minus the TMA-store cost). Decode ≤ 0.1 % | Medium-high: smem carve-out, plus an open question on whether async-store → generic release → TMA-load is PTX-legal without a proxy fence (KB:221 says the judge is strict) | Only if a smem slot can be shared. Ask Argon / the KB about the legality first |
| **N3** consumer WG ping-pong at bs256 | Plausible. WGS's 4 WGs split K of the same unit on the same full barrier, i.e. likely lockstep. M-B256-PROBE: alu 10.0 / mma 5.5 µs, overlap 0.66 at bs256. Small bs is consumer-bound (M-R2-STAMP), but the latency is not this kind | MoE ≈0–0.3 % geomean (bs256 only). Decode ≤ 0.1 % (WGS covers 17 ≤ T ≤ 128 there) | Medium-high: barrier protocol, 96-register cap. A 1-shape pilot (bs256) first | Best ceiling. Pilot only after cheaper rounds |
| **N4** XOR-parity flags | True mechanism, but the zeroing it removes is a few stores spread over all threads after a 0.42 µs barrier (M-R2-STAMP) | < 0.05 % | New protocol, race review | Skip |
| **N5** cluster split-dequant + st.async push | Needs SS-wgmma with BF16 B in smem. There is no smem (231168 B). The zzc target is already OVERSTATED at decode +0.25–0.35 % (M-MULTICAST-2) | ≤ zzc, likely negative | High | No-go |

## N1 build (Task 3): not built

The condition was C11 **and** C51 (overlap with the previous kernel's tail is possible).
- C11 holds.
- C51 fails: no residency during the predecessor's tail. On the MoE board there is no predecessor and no PDL. In decode the cooperative grid enters only after the predecessor's last CTA (measured, job 0530 / 0252).

So nothing went into `problems/moe_w4a16/round3n1/`, nothing was staged in `h200/next_window/queue.txt`, and no box minutes were used.

If Yannic wants the decode-side ≈0.2 µs anyway, the right arm is not c1b. It is s8d's moe_fused with the DeepGEMM placement:
- all threads wait;
- only the smem/mbarrier setup and the role split move above the wait;
- the real predecessor kernel (sk2f / route) stays in the graph;
- a `%globaltimer` entry-vs-wait-return stamp, as in np2rr_p4;
- a SASS gate: no LDG / LDGSTS / UBLKCP / `ld.global` above the wait.

Expected result: below the paired A/A band. I recommend against spending a box round on it.
