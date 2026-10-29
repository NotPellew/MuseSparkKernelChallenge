# gluefold K8 last-arriver proxy

2026-10-29. Lab only. Base `problems/decode_layer/gemm_largeT/cand_gld_hw2.py` md5 `408fee1e6601cb22bc88bd3b5d62887c` is not edited.

## Question

Does folding K9 (`_boundary2`) into the last-arriving K8 CTA cost at most 1.0 µs versus skipping K9, at T≤8? One CTA, no grid spin. K9's consumer keeps waiting only through PDL grid completion (`launch_dependents` is already before the K8 epilogue).

This is not the b1px consumer-side grid wait (D-RF-B1PX, NO-GO, ~6 µs floor).

## Reference tail (confirmed)

`reference.ref_back`: at `len(moe) <= 8`, `f` is zeros of shape `[T, 8192]` and only columns `[:1024]` (`UNPOOL_SLICE`) are the unpooler product. `f *= (1 + post_ffn_norm)` leaves the tail at 0. `stream2` and `hidden` both reduce over all 8192 columns (`POST_NORM_EPS` 1e-8, then `RMS_EPS` 1e-5). Tail `s2` is `alpha2 * s1` only. `_boundary2` already does this with `mask` / `other=0`. The finisher matches it: it reads `f` only for `col < N` and still divides by 8192.

## Proxy

- `v_rm.py` (`gfrm_…`): on the sk2 unpooler path, K9 is not launched. Outputs are wrong. Timing only. CUDA string of `bfp_SK2_SRC` is byte-identical to the base (17 `fence.proxy.async.shared::cta`, unchanged).
- `v_fin.py` (`gff2_…`; `gff_` was the 0535 cubin and is not reused): same skip, plus `gf_k8_epilogue`. The last consumer CTA writes `s2` and `hid` and `st.relaxed` the arrival counter back to 0. Other CTAs exit. No spin. No `__syncthreads`. `named_bar(1, NC)` only. Slots are `S[t*256+c]`, summed by one warp per token with coalesced `__ldcg` and a fixed shuffle (no fp32 atomics). Columns are float4. T=1 puts all 8 consumer warps on the one token. T≥8 puts one warp on each token and that warp walks its rounds.
- Persistent `s1` / `s2` / `hid` / slots / counter, bound once with `sk2_set_gf` before capture. A bind during capture raises. Nothing is deferred into the next `kernel_fn` call.
- Every geometry stores `s2` and reloads it for `hid`. A first cut kept `rloc[32]` live on the T≤8 path; preflight compiled that unpooler to 124 registers and 1 CTA/SM (base 56 registers, 2 CTA/SM). The streaming store is what T=16 and T=32 already used, and those kept their CTA count. `k` indexes global memory, not a local array.
- `GFIN` is passed only on unpooler `launch_sk2` (`", false, true"`). The call is `if constexpr (GFIN)` after the epilogue stores.
- Skip K9 only when `mm_pick` actually selects the sk2 unpooler. T=2 and T=4 stay on `_boundary2` (their unpooler pick is not bfp).

## Gates

- Local sm_120 smoke PASS (`smoke_fin.py`), including after the streaming rewrite. Second launch did not host-zero the counter and still matched. Worst relative error versus `reference._rms` / `residual_coefficients` was 2.2e-5. s2 versus the fp32 transcription was ~7e-8. hid versus fp32 is ~1.7e-3, which is the bf16 store. T≤8 tail columns match `alpha * s1`. ptxas: 0 spill stores and 0 spill loads. The standalone entry uses 40 registers on all three geometries. The 128-byte stack frame is the slot-phase `part[32]`.
- `preflight.py` of `v_fin.py` against the base, after the streaming rewrite: PASS, exit 0, 26s, 0 flags (`v_fin.preflight.json`). Spills 0/0 on every kernel. `inflight_at_arrive` is 0 on every `sk2_kernel` (base unpoolers are also 0). Non-sk2 war (moe_mid 10, moe_tiny 8, moe_main 3) matches the base file's own preflight. Only the six GFIN unpooler instantiations differ, and CTA/SM does not drop: T≤8 regs 56→62 and 69→69, cta/SM 2→2, instr 956→2306 and 990→2343; T=16 regs 84/82 unchanged, cta/SM 2, instr 1055→2362 and 1071→2379; T=32 regs 116/124 unchanged, cta/SM 2, instr 1325→2634 and 1387→2696. Each of those gains smem 0→1152, stack 0→128, MEMBAR 2→6. `FENCE.VIEW.ASYNC` stays 9. The extra `bool GFIN` changes the mangled name, so preflight records the old signatures as "only in base" and does not emit an instruction or MEMBAR WARN. The MEMBAR increase is the finisher's threadfence, atom, and named bars. The first preflight, with `rloc[32]` live, had compiled T≤8 to 124 regs and 1 CTA/SM; that cut is gone.
- `localwarm.sh` of `v_fin` (att moe bfp, 14s) then `v_rm` (bfp, 13s). Both printed `WARM BUILD OK` and pushed `gff_dl_okc_bf16proj_v86y4_90a` and `gfrm_dl_okc_bf16proj_v86y4_90a`. The cached `cuda.cu` has no `rloc` (streaming). The box was already RUNNING, so the push landed. New extension names, so they do not alias `np2w_…`.
- gff2 rebuild: smoke PASS again (48 regs, 0 spills, 1060 B smem, worst formula 1.668e-3, worst ref 7.9e-6). Preflight PASS, 26.9s, 0 flags. The six GFIN unpoolers stay at 2 CTA/SM: T≤8 regs 62 and 69, T=16 regs 84/82, T=32 regs 116/124, spills 0, war 0, stack 128, smem 1152. `localwarm` pushed `gff2_dl_okc_bf16proj_v86y4_90a` (remote `cuda.cu` has `warps_per` and no serial `ncta` walk).
- One line appended at the end of `h200/next_window/queue.txt` and flushed: `#QUEUED 0529-nw-grok-gff-spans 04:19Z`. Nothing was pending ahead of it in the file; the box queue already held nw-kernelmap and the MoE jobs. The corrected line is `#QUEUED 0552-nw-grok-gff2-spans 05:15Z`. `0544` nw-kernelmap2 had already finished, and 0552 was the only queued job at flush, so it started at once. No okc check or submit. Git read-only.

## Cause of the 0535 +50 µs

Job 0535 ran the streaming epilogue. There is no spin and no poll in that source. The arrival is one `atom.add.acq_rel`. Non-last CTAs return after one `named_bar`. The winner resets the counter with `st.relaxed`. The check passed (eager and graph, `ctr` back to 0), so the counter was not stuck and the finisher did run.

The column loop was coalesced across the consumer CTA (`col = tid + k*NC`, NC = 256 at T≤8 and 128 at T=16/32). The time was thread 0, once per token, adding `ncta` slot values with a dependent `__ldcg` (`ncta` is 128 at T≤8, 256 at T=16, 128 at T=32). At T=1 that is 50.2 µs / 128 loads = 0.39 µs per load, and 50.2 µs per token. The 8192-element norm would show 6.1 ns/element; the reduction that produced the time was one thread. T=8 is 235/8 ≈ 29 µs/token. T=16 is 956/16 ≈ 60 µs/token with twice as many CTAs. That matches a serial L2 walk, which is what the source did.

## Verdict

**NO-GO**, including after the correction. The 1.0 µs rule fails at every T≤8 shape.

`0535-nw-grok-gff-spans2` (rc 0, ended 2026-10-29T04:34:28Z) measured the serial slot walk. `0529` was rc 96 (worker restart at 9 s, no spans) and is not a measurement. Copy: `problems/decode_layer/gluefold/results/spans.txt`.

| T | layer | base | removed | finisher | fin − rm |
| --- | --- | --- | --- | --- | --- |
| 1 | sliding | 89.519 | 85.824 | 136.032 | +50.208 |
| 8 | sliding | 117.824 | 113.792 | 349.168 | +235.376 |
| 1 | full | 89.056 | 85.104 | 134.912 | +49.808 |
| 8 | full | 118.481 | 113.504 | 347.200 | +233.696 |
| 16 | sliding | 145.216 | 141.713 | 1097.873 | +956.160 |
| 16 | full | 218.624 | 214.704 | 1172.255 | +957.551 |
| 32 | sliding | 153.632 | 149.328 | 1979.695 | +1830.367 |
| 32 | full | 298.848 | 294.832 | 2118.880 | +1824.048 |

`0552-nw-grok-gff2-spans` (rc 0, 2026-10-29T05:15:01Z–05:15:59Z) is the corrected proxy: one full consumer CTA, float4 columns, the T tokens spread across warps, T=1 using all 8 warps. Check passed again (worst eager update rel 4.4e-2 at T=8, bound 0.109, `ctr` 0). Removing K9 still saves 3.4–5.0 µs. Copy: `problems/decode_layer/gluefold/results/spans_0552.txt`.

| T | layer | base | removed | finisher | fin − rm |
| --- | --- | --- | --- | --- | --- |
| 1 | sliding | 89.359 | 85.968 | 107.248 | +21.280 |
| 8 | sliding | 117.744 | 113.056 | 241.329 | +128.273 |
| 1 | full | 88.976 | 84.832 | 105.408 | +20.576 |
| 8 | full | 118.512 | 113.552 | 242.032 | +128.480 |
| 16 | sliding | 146.048 | 141.904 | 577.375 | +435.471 |
| 16 | full | 219.153 | 214.128 | 649.568 | +435.440 |
| 32 | sliding | 153.584 | 149.584 | 983.024 | +833.440 |
| 32 | full | 298.352 | 294.832 | 1130.224 | +835.392 |

+21 µs at T=1 is the corrected full-CTA cost. The check still returns `ctr` to 0. The finisher is 256 threads (8 warps) at T≤8 and 128 threads at T=16/32. Per element on that full CTA, T=1 is 21.3/8192 = 2.6 ns. The body is two streaming passes over 8192 columns with `expf` twice per column (`gf_ab`), `#pragma unroll 1`, so each thread's 8 float4s stay latency-bound. T=8 puts one warp on each token (64 float4s per thread) and the eight warps run together, so the CTA time is one warp's token: +128 µs. T=16 is four serial rounds on four warps (+435 µs, about 3.4× T=8). T=32 is eight rounds (+834 µs, 1.9× T=16). That is the work scaling. Spans stay under 1.2 ms. No scored shape is under the 1.0 µs gate, so T-gating does not help. K9 itself stays ~4 µs because the whole grid does it. KB rows D-RF-GFF (0535) and D-RF-GFF2 (0552).

Structural reason (accepted, not a new measurement): K9 is the last kernel of the layer, so its O(8192·T) elementwise output must be produced inside the call. A last-arriver puts all of it on ONE CTA, which is the same serialization failure as MoE M-FZ. Even an efficient single CTA pays atomic + slot round trip + 2 passes, so it cannot meet 1.0 µs at T=8. Do not rebuild, requeue, or reopen 0535 or 0552. The tables above stay as recorded.

## B1 resume checkpoint (2026-10-29, PC restart)

Nothing of B1 is coded. No `b1cons/` directory, no generator, no edit to `cand_gld_hw2.py`, no smoke, no preflight, no localwarm, no queue line. md5 `408fee1e` was last confirmed during gff2 generation, not rechecked this turn. Reading stopped after the sk2 prologue, the consumer x swizzle, the sk2f dispatch, `_boundary1`, and the `_after_attention` call.

Next step: new work dir `problems/decode_layer/b1cons/` (do not turn this file into the B1 record). Generate the removed-ideal arm first and measure it at T=1 and T=8 before writing the real prologue. Confirm `data["stream"]` dtype in the input builder before the prologue (bf16 vs fp32 changes the byte count). Then the real arm.

Design, already read from source:

- Base `problems/decode_layer/gemm_largeT/cand_gld_hw2.py` stays unedited. 17 `fence.proxy.async.shared::cta` sites stay byte-identical. Do not change `BFP_PDL_N`.
- Scored picks (`NP_MM_PICK`, `NP_TUNE` is False): T=1,2,4,8,16 `pr` is `bfpf` (sk2f); T=32 `pr` is `bfp` (separate sk2, not sk2f). `o` is `bfp` at T=1 and T=8, so `dense` returns bf16 `P` with S=1. `NP_GLUEV2` is False, so `_boundary1` at line 14361 runs. Skip it only when K5 is actually sk2f and T is inside the gate.
- `_boundary1` (13206): A1 and B1 are both `state["gate1"]`. `w = g/0.3`, `beta = sigmoid(w)`, `alpha = sqrt(max(sigmoid(-w)*(1+beta), 1e-3))`. `a` is the S-split sum of `P` (bf16 loads into fp32). `n = a * rsqrt(sum(a*a)/8192 + 1e-8)`. `s1 = alpha*stream + beta*n` stored fp32. `h = s1 * rsqrt(sum(s1*s1)/8192 + 1e-5) * (1+g_preffn)` stored bf16. K9 reads global `s1`. `h` is consumed only by K5.
- sk2f (`bfp_fused_pooler_router`, 12083) takes `h` as `x` and TMA-loads it (`make_map_x3d`, `SWIZZLE_128B`). Weight pre-stage already exists: tid 0 issues the first `P` weight `bulk_g2s` before `griddepcontrol.wait` (10341–10347); x TMA is after that wait (10348–10349); every thread waits again at 10374. `P = min(pdl, NSTAGE, nst)` and `pdl = BFP_PDL_N` (2) when `_pdl(T)`. Do not move an activation load above the wait. M-K3BUG: ptxas on sm_90 hoists plain C++ loads above `griddepcontrol.wait`; activation loads need an ordering asm, then a SASS check on the sm_90a cubin.
- T≤8 sk2f config is `pooler8h_r72` (R=16, NT=1, NWR=2, WSK=2, UPW=4, NACC=1, CL=1, N=4096, K=8192). Grid is 4096/16 = 256 CTAs. The 128-CTA figure is the R=32 `pooler` config at tokr=16, not T≤8. UPS=8. Consumer threads NC=128, plus the producer warp and NESC escape warps. ldmatrix address: `xt + trow*128 + (((2*j+chi) ^ ((ui*Mb+trow)&7)) << 4)`. A raw copy is not the TMA layout.
- Each CTA must recompute the full `[T,8192]` norm after the wait and use that `h` locally. CTA 0 stores `s1` (and `h` if a later reader needs the buffer). A CTA-0-only store plus a shared TMA is a grid wait; that is the b1px failure. No counter, no spin. Sum of squares is over all 8192 columns, so `h` is not known until a full pass finishes, before the first x tile is consumed. T=1 `h` is 16 KB bf16 and can live in smem; T=8 is 128 KB and may not fit beside the 72 KB ring cap. A CTA-private global buffer plus a swizzle copy into the ring is the fallback, and it adds store plus load traffic.
- MLP rule from 0552: every thread issues all of its float4 loads before using any, unrolled, no dependent `__ldcg` chain, one L2 round trip per pass. Two passes (sum of squares, then scale). Do not repeat unroll-1 plus per-element `expf` latency. No dynamic-index local array (that path went to 124 regs and 1 CTA/SM). No `__syncthreads` after producer or escape warps have returned. No `if (tid >= NC) return` that splits `named_bar(1, NC)`.
- Gate: T=1 only unless the numbers say otherwise. GO is real − removed ≤ 1.0 µs at T=1. Still report T=8. Keep `_boundary1` at T=8 and above if the gate is T=1 only. T=2 and T=4 are also `bfpf`; do not skip them under a T=1 gate.
- Arms: (b) removed-ideal, K4 skipped, outputs wrong, timing only, CUDA mainloop byte-identical, measured at T=1 and T=8 first. (c) real, same skip plus the post-wait prologue. New extension names (not `gff_`, `gff2_`, `gfrm_`, `np2w_`). Device symbols bound once before capture (`is_current_stream_capturing`); a nullptr prologue no-ops with no barrier. The box check must show the prologue ran, or a skip plus a no-op is a false GO.
- Same operational gates as K8: sm_120 smoke of extracted prologue math only (sk2f will not run there); preflight vs the base (war not above base, spills 0, T≤8 CTA/SM not dropped); `OKC_NOLOCK=1 OKC_MEM=12G` preflight, do not flock all three compile slots around it, do not overlap an 8G smoke with a 12G preflight; localwarm then verify the remote `cuda.cu`; one spans line ≤20 min at the end of `h200/next_window/queue.txt`; re-read the tail immediately before append; flush only that line; `ssh -o LogLevel=ERROR`. Do not start the VM. No `NO_IDLE_SHUTDOWN`. Git read-only. No A/B, no okc check or submit, no commit, no PR.
- Attribute Cohere `megakernel.cuh` ~1111–1145 (Apache-2.0) and Hazy `matvec_pipeline.cuh` (MIT) if a pattern is reused. The weight-before-wait pattern is already in sk2. Option O1 (deferred scalar inside the K loop) is not this design. Do not build np2rr-C, the producer fold, or Option B.
- B1 verdict later goes in the new work dir's HANDOFF plus a new KB row. This file stays the K8 record.
