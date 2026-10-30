# Serving rehearsal (window A, shard62): critical-path re-bucket, contention falsifier, c16/c32 router kernel — 2026-10-30

Desk analysis, read-only (no box, no `okc`, no commits). Sources: the six profiler traces `h200/results/serving_rehearsal/shard62/{stock,ourswgs}/prof/*_c{1,16,32}-TP-0.trace.json.gz`, `report_shard62.md`, `serving/rehearsal_2026-10-30/analyze_trace.py` (I re-used its loader and its bucket labelling unchanged), `dev/research/serving_ep8_rescale_2026-10-30.md`, KernelLab review `GROKBOT_answer_2026-10-30zm_...`, and the SGLang source in `serving/sglang/python/sglang/srt/models/muse_spark.py`.
Labels: **MEASURED** = read from the trace/source; **DERIVED** = my arithmetic (method given); **CLAIMED** = hypothesis, not tested. Scratch scripts were in `/tmp/cp` (not kept). 23 steps per trace (24 target forwards, same segmentation as `analyze_trace.py`: first kernel of one target forward to the first kernel of the next). Numbers are means over the 23 steps (they sum exactly to the step); step-to-step sd is small for ours (router-charge sd 0.016 / 0.010 / 0.045 ms at c = 1 / 16 / 32; dense-GEMM sd 0.008 / 0.026 / 0.19 ms; step sd 0.08 / 0.23 / 1.8 ms).

## 0. Bottom line first

1. **The summed-duration table over-counted side-stream work, but only for `target_gemm` / `target_other` and only at c = 1 in a big way.** On the critical path (main stream busy + main-stream gaps charged to the side-stream kernel waited on) **our** dense `target_gemm` is **3.99 / 4.91 / 6.21 ms = 17.5 / 14.2 / 11.5 % of the rehearsal step** (c = 1 / 16 / 32), not 5.55 / 6.03 / 7.39 ms = 24.3 / 17.5 / 13.7 %. The old 3-stream sum is 105.6 % of the wall step at c = 1 (our arm; 102.6 % stock), ≈ 100 % at c = 16/32 (there the double-counted chain, 1.4–1.5 ms, is cancelled by the exposed-wait and launch gaps the sum omits). The router chain (side stream) is **18 % exposed at c = 1** (0.32 ms) but **90 % / 97 % exposed at c = 16 / 32** (1.25 / 1.44 ms = **3.6 / 2.7 %** of the rehearsal step, **5.3 / 4.8 %** of the EP8-B-corrected step). So "router GEMM is free, 100 % overlapped" is true only at c = 1 and only up to ~6 µs/layer; at c ≥ 16 it is effectively serial.
2. **Contention (task 2): no clean falsifier exists in these traces.** Every instance of the main-stream kernel that sits next to the router chain is overlapped (c = 1: 100 % overlapped in all 1426 layer-steps). The closest proxy (same weight bytes, never-overlapped sibling GEMM `post_expert_proj`) caps the contention cost at **≤ 0.06 ms/step at c = 1 (≤ 0.27 % of the step)**; at c = 16 / 32 the overlap is only 4 / 2.4 µs of a 25 / 34 µs kernel and the proxy is confounded by a different tile (ceilings +0.03 … +0.38 ms). The earlier KernelLab concern (52 SMs + 8.4 MB) is not visible as a slowdown above ~5 % of one GEMM; the router's *cost* is its **exposed latency**, not slowing others.
3. **Router kernel at c = 16 / 32 (task 3):** it is **not one GEMM but a 6-kernel chain per layer** on the side stream: 2 × `nvjet_sm90_tss_64x32_64x16_1x4_h_bz_splitK_NNT` (the BF16 hi/lo split router, `MuseSpark1xRouter.forward_split2`: two `torch.mm(..., out_dtype=fp32)` + `acc +=`), each followed by `cublasLt::splitKreduce_kernel`, then one fp32 `CUDAFunctor_add` and `sglang::muse_spark::routing_kernel`. Chain = 1.39 ms/step (c = 16) and 1.48 ms/step (c = 32), ≈ 22–24 µs of kernel time per layer; **on the critical path, 90–97 %**.
4. **EP8-corrected MoE share (task 4):** unchanged (46–47 % at c ≥ 16, 31 % at c = 1, Method B) because that report built its corrected step as `wall step − moe − lm_head + moe_B + lm_head/8`; the denominator is wall time and does not depend on the bucket sums. What changes is the **breakdown of the non-MoE rest**: the rescale §6 table listed *summed* buckets, which sum to more than the corrected step at c = 1 (15.0 ms vs 13.23 ms). On the critical-path basis, at c = 1 the dense `target_gemm` is **3.99 ms = 30 %**, i.e. **a tie with MoE (4.11 ms, 31 %)**, not the 42 % the old table implied.
5. **Ranked levers (ours, EP8-B corrected, critical-path basis), details in §7:** (1) MoE, (2) dense main-stream GEMMs (esp. the two 67 MB expert-projection GEMMs at 45–70 % of HBM peak), (3) `target_other` fusion, (4) **the exposed router chain at c ≥ 16 (4.8–5.3 % of the step; ~0.9–1.3 ms recoverable if fused; promoted from "low priority")**, (5) attention, (6) the draft-head vocab GEMM + sampler tail (only if not vocab-sharded in real TP8). At c = 1 the router (0.32 ms, 2.4 %) can be removed by any router that finishes inside the ~20.7 µs pre_expert_proj window, but it is small.

## 1. Method

**Streams (MEASURED).** `tid 13` = the forward stream; the router chain runs on one extra stream (tid 9430/9431 at c = 1, 9408/9409 at c = 16, 9392/9393 at c = 32); `tid 41`/`57` carry a handful of tiny H2D/D2H copies (ignored; they are treated as "aux" and never charged more than 0.01 ms). All kernels are CUDA-graph launched.

**Per step (window [a, b) = consecutive target-forward starts):**
1. Main-stream kernels (tid 13) sorted by start. Consecutive main kernels sometimes overlap by up to ~4 µs (programmatic dependent launch); I clip each kernel's start to the previous kernel's end (the overlapped sliver is charged to the earlier kernel), so "main busy" is a union. This lowers main `attention` by ~0.15 ms vs the summed number (FA3 kernels overlap their successors); it is a convention, not a measurement of cost.
2. Main busy time per bucket uses the **analyzer's own labels** (`moe, attention, lm_head, target_gemm, target_other, drafter, select, accept, memcpy, unattributed`), so columns are comparable with `report_shard62.md`.
3. Every **gap** between consecutive main busy segments (plus lead-in from the step start and tail up to the next step start) is classified:
   - **Charged rule R1 (primary):** if a non-main-stream kernel **ends inside the gap, or ≤ 1.5 µs after it** (i.e. after the previous main kernel ended and before/just as the main stream resumes), the gap is charged **in full** to the latest-ending such kernel. In practice the main stream resumes 0.35–0.45 µs after `routing_kernel` ends (median; 5–95 %: 0.4–1.2 µs), so the 1.5 µs tolerance catches essentially every wait. All charged gaps are bucket `router` (the aux copies are < 0.01 ms).
   - otherwise the gap is `launch` (< 3 µs: kernel-to-kernel launch/PDL latency inside the graph) or `idle` (≥ 3 µs, uncharged; 0.01–0.02 ms, i.e. nothing).
4. **Critical-path step = main busy per bucket + charged router gaps + launch gaps + idle = wall step** (exact by construction; checked: sums are 100.0 %).
5. Sensitivity of the charge to the rule: tolerance 0.5 / 1.5 / 3.0 µs changes the charged total by < 1 % (table in §3). **Alternative rule R2** (coverage): charge only the part of each gap that is actually covered by the router stream being busy: 8–10 % lower (0.295 vs 0.323 ms at c = 1, 1.13 vs 1.25 at c = 16, 1.32 vs 1.44 at c = 32 for ours). So the charge is a ±10 % number; R1 is the upper end.
6. **Summed-duration comparison column:** sum of kernel durations over all streams per bucket, clipped to the step (re-derived with the analyzer's labels; it reproduces `report_shard62.md` within ±0.2 pt).

What this rule does *not* do: if the main stream waited on a side kernel that itself was late for a reason other than a data dependency (e.g. SM starvation, §5), the gap is still charged to the router chain, which is correct for "where does the time go" but not for "what would be saved if the chain vanished" (nothing else would then wait, so it *would* all go, to first order).

## 2. Critical-path buckets per arm × c (task 1)

Format: critical-path ms **share of wall step** / old summed-duration share (3 streams). `router` = main-stream gaps charged to the router chain (no summed counterpart: it sits inside `target_gemm`+`target_other` of the old table, split as chain kernels). `launch` = uncharged inter-kernel gaps (the old table's "idle"). MEASURED, mean of 23 steps.

### Ours (`ourswgs`)

| bucket | ours c=1 | ours c=16 | ours c=32 |
|---|---|---|---|
| moe | 12.97 ms **56.9%** / 56.9% | 21.36 ms **62.0%** / 62.0% | 36.78 ms **68.3%** / 68.3% |
| attention | 0.87 ms **3.8%** / 4.5% | 1.36 ms **4.0%** / 4.5% | 1.93 ms **3.6%** / 3.9% |
| lm_head | 0.81 ms **3.6%** / 3.6% | 0.87 ms **2.5%** / 2.5% | 1.21 ms **2.2%** / 2.2% |
| target_gemm | 3.99 ms **17.5%** / 24.3% | 4.91 ms **14.2%** / 17.5% | 6.21 ms **11.5%** / 13.7% |
| target_other | 1.56 ms **6.9%** / 8.3% | 2.03 ms **5.9%** / 6.8% | 2.81 ms **5.2%** / 5.8% |
| router | 0.32 ms **1.4%** / n.a. | 1.25 ms **3.6%** / n.a. | 1.44 ms **2.7%** / n.a. |
| drafter | 0.19 ms **0.8%** / 0.8% | 0.22 ms **0.6%** / 0.6% | 0.30 ms **0.6%** / 0.6% |
| unattributed | 1.57 ms **6.9%** / 7.1% | 1.89 ms **5.5%** / 5.5% | 2.57 ms **4.8%** / 4.8% |
| launch | 0.47 ms **2.0%** / n.a. | 0.47 ms **1.4%** / n.a. | 0.46 ms **0.9%** / n.a. |
| misc | 0.05 ms **0.2%** / 0.1% | 0.09 ms **0.3%** / 0.2% | 0.12 ms **0.2%** / 0.2% |
| **step (wall)** | 22.80 ms | 34.45 ms | 53.85 ms |
| sum of columns, CP / summed | 100.0% / 105.6% | 100.0% / 99.7% | 100.0% / 99.6% |

### Stock

| bucket | stock c=1 | stock c=16 | stock c=32 |
|---|---|---|---|
| moe | 18.88 ms **59.5%** / 59.5% | 39.45 ms **75.1%** / 75.1% | 71.32 ms **80.9%** / 80.9% |
| attention | 0.89 ms **2.8%** / 3.3% | 1.26 ms **2.4%** / 2.7% | 1.74 ms **2.0%** / 2.2% |
| lm_head | 0.80 ms **2.5%** / 2.5% | 0.85 ms **1.6%** / 1.6% | 1.20 ms **1.4%** / 1.4% |
| target_gemm | 3.96 ms **12.5%** / 17.4% | 4.60 ms **8.8%** / 10.7% | 5.67 ms **6.4%** / 7.6% |
| target_other | 4.10 ms **12.9%** / 13.9% | 2.54 ms **4.8%** / 5.4% | 3.58 ms **4.1%** / 4.4% |
| router | 0.34 ms **1.1%** / n.a. | 1.11 ms **2.1%** / n.a. | 1.28 ms **1.5%** / n.a. |
| drafter | 0.19 ms **0.6%** / 0.6% | 0.22 ms **0.4%** / 0.4% | 0.28 ms **0.3%** / 0.3% |
| unattributed | 1.57 ms **4.9%** / 5.1% | 1.83 ms **3.5%** / 3.5% | 2.42 ms **2.7%** / 2.8% |
| launch | 0.93 ms **2.9%** / n.a. | 0.61 ms **1.2%** / n.a. | 0.59 ms **0.7%** / n.a. |
| misc | 0.05 ms **0.2%** / 0.1% | 0.09 ms **0.2%** / 0.1% | 0.12 ms **0.1%** / 0.1% |
| **step (wall)** | 31.72 ms | 52.56 ms | 88.20 ms |
| sum of columns, CP / summed | 100.0% / 102.6% | 100.0% / 99.6% | 100.0% / 99.6% |

Reading it:
- Differences between the two bases are all in `target_gemm`, `target_other` and `attention`: main-stream `target_gemm` is 1.56 / 1.12 / 1.18 ms smaller than summed for ours (stock 1.58 / 1.05 / 1.05; = the side-stream GEMM kernels of the router chain), `target_other` 0.32 / 0.32 / 0.31 ms smaller (side-stream `routing_kernel` / `add`, plus ~0.05 PDL clip), `attention` 0.15–0.19 ms smaller (PDL clip, convention only).
- **c = 1:** only 0.32 ms (ours) / 0.34 ms (stock) of the 1.83 ms router chain is on the critical path. The summed table over-stated our step's non-MoE part by ~1.5 ms (6 % of the step).
- **c = 16 / 32:** the summed shares are about right in total (the chain is exposed), but the exposed time shows up as an extra `router` row (3.6 / 2.7 % of our step) while the summed `target_gemm` shares are 3.3 / 2.2 pt too high.
- MoE, lm_head, drafter, unattributed are untouched (main stream, no side overlap).

## 3. Router chain: how much sits on the critical path

| arm c | step ms | router chain, summed kernel time ms/step (side stream) | **charged to critical path** ms (% of step) | exposed share of chain | rule sens. tol 0.5 / 1.5 / 3 µs | coverage rule ms | median exposed µs/layer |
|---|---|---|---|---|---|---|---|
| stock c=1 | 31.72 | 1.839 | **0.336** (1.1%) | 18% | 0.335 / 0.336 / 0.337 | 0.308 | 6.0 |
| stock c=16 | 52.56 | 1.293 | **1.107** (2.1%) | 86% | 1.107 / 1.107 / 1.107 | 0.993 | 17.8 |
| stock c=32 | 88.20 | 1.324 | **1.279** (1.5%) | 97% | 1.279 / 1.279 / 1.279 | 1.168 | 20.7 |
| ours c=1 | 22.80 | 1.832 | **0.323** (1.4%) | 18% | 0.322 / 0.323 / 0.325 | 0.295 | 6.0 |
| ours c=16 | 34.45 | 1.386 | **1.248** (3.6%) | 90% | 1.248 / 1.248 / 1.248 | 1.132 | 20.1 |
| ours c=32 | 53.85 | 1.476 | **1.436** (2.7%) | 97% | 1.436 / 1.436 / 1.436 | 1.320 | 23.0 |

- c = 1: chain 28.5 µs per layer vs main branch `pre_expert_proj` 20.7 µs + 2.0 µs reduce: the main stream waits **~6 µs per layer** (median 5.98 µs; 1539 charged gaps vs 1426 layer-steps: ~110 extra, small, gaps happen to precede a side-kernel end). The chain starts 0.03 µs after the main GEMM starts (forked at the same point, MEASURED) so overlap is complete up to the main branch length and the rest is exposed.
- c = 16 / 32: the chain starts **~21.2 µs / ~31.2 µs after the main `pre_expert_proj` kernel starts, ≈ 4.1 / 2.4 µs before it ends** (ours, median; the start offset is the tighter of the two anchors at c = 16: 5–95 % 20.8–22.3 µs, a 1.5 µs spread, vs the end offset −6.0…−2.1 µs, a 4 µs spread). Only 4.1 / 2.4 µs (ours; 16 % / 7 % of the kernel) overlap. 20–23 µs per layer sit on the critical path.

## 4. Contention falsifier (task 2)

**Is there a non-overlapped instance of an overlapped main kernel? No.** For every main kernel with ≥ 5 overlapped instances, instances with overlap ≈ 0 do not exist (c = 1: `nvjet_..._128x8_64x12_4x1_v_bz_splitK_TNT` grid [4,24,1] = `pre_expert_proj`: 1483 of 1488 launches ≥ 90 % overlapped, 5 partially, 0 not; c = 16: `nvjet_..._64x64_64x13_2x1_v_bz_TNT` 1488/1488 partially overlapped (> 5 %, up to 27 %); c = 32: `..._128x64_64x8_1x2_h_bz_TNT` 1402 partially (3–15 %), 86 with ≤ 5 %, of which 20 are layer 0). The overlap is topological (same graph every step), not random.

**Closest proxy used:** each layer has two bf16 GEMMs on the *same weight bytes* (`pre_expert_proj` [4096, 8192] and `post_expert_proj` [8192, 4096], 33.6 M params each = 67 MB bf16, `serving/REAL_WEIGHTS_2026-10-27.md` l.252–253). `pre_expert_proj` runs next to the router chain; `post_expert_proj` (first `nvjet` after the MoE kernel) never does. Ratio of medians pre/post, and a ceiling on contention cost `62 × (pre − post)` (valid only if the whole difference were contention, which it cannot be exactly because the two kernels use different tiles):

| arm c | pre_expert_proj (overlapped by router chain) kernel, median µs | overlap with chain, median µs | post_expert_proj (never overlapped), median µs | pre/post | implied ceiling 62×(pre−post) ms/step | within-layer slope µs per µs overlap |
|---|---|---|---|---|---|---|
| stock c=1 | 20.67 (tst_128x8_64x12_4x1_v_bz_splitK_TNT) | 20.64 | 19.55 (tst_64x8_64x16_2x1_v_bz_TNT) | 1.057 | +0.069 | 0.14 |
| stock c=16 | 25.60 (tst_64x64_64x13_2x1_v_bz_TNT) | 4.86 | 21.63 (tst_128x64_64x8_1x2_h_bz_TNT) | 1.177 | +0.246 | 0.74 |
| stock c=32 | 32.13 (tst_128x64_64x8_1x2_h_bz_TNT) | 2.34 | 25.98 (tst_128x128_64x6_2x1_v_bz_TNT) | 1.233 | +0.381 | 0.95 |
| ours c=1 | 20.70 (tst_128x8_64x12_4x1_v_bz_splitK_TNT) | 20.70 | 19.73 (tst_64x8_64x16_2x1_v_bz_TNT) | 1.050 | +0.061 | 0.13 |
| ours c=16 | 25.38 (tst_64x64_64x13_2x1_v_bz_TNT) | 4.10 | 24.93 (tst_128x64_64x8_1x2_h_bz_TNT) | 1.014 | +0.028 | 0.80 |
| ours c=32 | 33.79 (tst_128x64_64x8_1x2_h_bz_TNT) | 2.40 | 29.30 (tst_128x128_64x6_2x1_v_bz_TNT) | 1.150 | +0.279 | 1.23 |

- **c = 1 (the only case where overlap is ~100 %):** pre 20.7 µs vs post 19.7 µs (ours; 20.67 vs 19.55 stock) = **+5 %**, ceiling **0.06 ms/step = 0.27 % of the step** (DERIVED). Both are at 3.2–3.4 TB/s (67 MB / 20 µs), neither at the 4.8 TB/s peak. Interpretation: an overlapped main GEMM is ≤ 5 % slower than its non-overlapped sibling; a proper falsifier is not available.
- **c = 16 / 32:** the ratios (1.01–1.23) are dominated by a **different tile** (pre: 64x64 at c = 16, 128x64 at c = 32; post: 128x64 at c = 16, 128x128 at c = 32), not by overlap (the overlap is 7–16 % of the kernel). Ceilings 0.03–0.38 ms. The within-layer regression of duration on overlap µs gives slopes ≈ 0.8–1.2 µs/µs, but this is **reverse causation**: the chain start is time-locked to the main kernel's *start* (+21.2 / +31.2 µs), so a longer main kernel mechanically overlaps more; it is not evidence of slowdown. I report it so no one else mistakes it for a contention measurement.
- **Resource view (MEASURED smem/regs, DERIVED co-residency):** the router GEMM CTAs need 213,444 B smem and 168 regs × 384 threads (64.5 K regs ≈ the whole register file) at c ≥ 16; the main `pre_expert_proj` CTAs need 229,772 B (c = 16) / 213,268 B (c = 32), same regs, 128 CTAs on 132 SMs. An SM holds 233,472 B smem, 65,536 regs: **two of these CTAs can never share an SM.** At c = 1 the main kernel is 96 CTAs with 225,636 B smem, the router (cutlass s1688) 52 CTAs × 98,304 B smem × 128 threads: these also do not fit together (225,636 + 98,304 > 233,472), so the router can only use the ~36 SMs the main kernel leaves free. This is consistent with full "overlap" at c = 1 and a "starved start" at c ≥ 16 (CLAIMED: the 1 × 4 cluster shape of the router GEMM also needs 4 free SMs in one GPC; I did not check the SM map). It also says the contention is for SMs/registers, which cannot be read off a bytes-per-second view; the 8.4 MB/layer of router traffic is ~8 % of the main GEMM's 67 MB (DERIVED), so a bandwidth slowdown would be at most single-digit percent.
- **Per-step contention cost of the router GEMM: ≤ 0.06 ms at c = 1 (≈ 0.3 % of the step), bounded; at c ≥ 16 the cost is not contention at all but the serialised latency of §3 (1.25 / 1.44 ms).** An experiment that would settle c = 1 directly: run one profile with the router forced serial (e.g. `side_stream` disabled) and compare the `pre_expert_proj` duration to 20.7 µs; not run.

Side finding (MEASURED): the *same* never-overlapped `post_expert_proj` kernel is **slower after our MoE than after stock's**: 24.93 vs 21.63 µs (+3.3 µs, +15 %) at c = 16 and 29.30 vs 25.98 µs (+3.3 µs, +13 %) at c = 32, 19.73 vs 19.55 µs (+1 %) at c = 1. That is 0.20 ms/step at c = 16/32 (0.6 % / 0.4 % of our step), a cost that follows our MoE kernel (CLAIMED cause: L2/HBM state or persistent-CTA tail; not tested). This is also the noise floor to read the pre/post ratios against.

## 5. The router kernel at c = 16 / 32 (task 3)

At c = 1 SGLang takes the `else` branch (T = 8 ≤ `ROUTER_GEMM_MAX_TOKENS` = 8): `router_input = hidden_states.float()`, `self.gate(router_input)` = `F.linear` fp32 → cuBLAS TF32 `cutlass_80_tensorop_s1688gemm_64x64_32x6_tn_align4` [1,1,52]. For T > 8 on SM 9.x (`_use_split_bf16_router`) it takes `forward_split2` (`muse_spark.py:285–289`): `x = hidden_states.to(bf16)`, `acc = torch.mm(x, hi, out_dtype=fp32); acc += torch.mm(x, lo, out_dtype=fp32)`, with `hi`/`lo` the BF16 high/low split of the fp32 router weight. The rehearsal trace shows exactly that. (Source facts MEASURED by reading the repo copy of SGLang; I did not verify that the box ran exactly this copy, but the kernels in the trace match these code paths, including the fp32 `F.linear` → TF32 inference for c = 1, which is an inference from the kernel name. Also: `muse_spark.py` imports only `MAX_TOKENS` from `muse_spark_v12/router_gemm.py`; the skinny fp32 `router_gemm` kernel (6.8 µs on B300 per its comment) is **not called** anywhere in `python/sglang` outside its own file, so the T ≤ 8 path uses the 22 µs cuBLAS TF32 split-K instead.)

Per layer, side stream, in order (identical in both arms; medians ours; stock within ~10 %):

| pos | kernel | grid, block | regs / smem | c = 16 µs (per step ms) | c = 32 µs (per step ms) |
|---|---|---|---|---|---|
| 0 | `nvjet_sm90_tss_64x32_64x16_1x4_h_bz_splitK_NNT` (GEMM with `hi`) | [4,6,1] / [4,12,1], 384 | 168 / 213,444 B | 7.39 (0.461) | 7.65 (0.478) |
| 1 | `cublasLt::splitKreduce_kernel<32,16,int,float,float,float,float,...>` | [1,8,1] / [1,16,1], 32×16 | 32 / 0 | 2.34 (0.145) | 2.46 (0.154) |
| 2 | `nvjet_sm90_tss_64x32_64x16_1x4_h_bz_splitK_NNT` (GEMM with `lo`) | same | same | 6.02 (0.373) | 6.30 (0.394) |
| 3 | `cublasLt::splitKreduce_kernel` | same | same | 2.21 (0.137) | 2.37 (0.148) |
| 4 | `vectorized_elementwise_kernel<4, CUDAFunctor_add<float>>` (`acc +=`) | [4,1,1] / [8,1,1], 128 | 32 / 0 | 1.25 (0.078) | 1.41 (0.088) |
| 5 | `sglang::muse_spark::routing_kernel<RoutingTrait<8,4,0,1>, true>` | [128,1,1] / [256,1,1], 32 | 40 / 0 | 3.10 (0.193) | 3.42 (0.214) |
| | **chain total** | | | **1.386 ms/step** (stock 1.293) | **1.476 ms/step** (stock 1.324) |

(c = 1 for comparison: s1688 22.3 µs + `splitKreduce` [1,1,1] 3.7 µs + `routing_kernel` 4.1 µs = 1.83 ms/step.)

**On the critical path: yes.** 62 of 62 layers per step; exposed median 20.1 µs (c = 16) / 23.0 µs (c = 32) per layer, **1.248 / 1.436 ms per step = 90 % / 97 % of the chain, 3.6 % / 2.7 % of the rehearsal step (ours)**. It is on its own stream but, by the §3/§4 start-offset analysis and the smem numbers, it does not overlap in practice: its first kernel starts when the main `pre_expert_proj` CTAs begin to retire. In the source the fork is *before* `pre_expert_proj` (`side_stream.wait_stream(main_stream)` precedes it; the router reads `hidden_states`, not `expert_input`), so this is not a data dependency (MEASURED from source); the late start is a resource effect (CLAIMED, §4).

Floors (DERIVED): the chain reads 2 × 4.2 MB bf16 = 8.4 MB = 1.75 µs at 4.8 TB/s, and does ~0.5–1.1 GFLOP of bf16 MMA at c = 16/32 (~1 µs at tensor-core rates); a single fused kernel (hi/lo MMA with fp32 accumulate + in-kernel top-k) would be launch-and-latency bound, call it 5–8 µs/layer (CLAIMED).

## 6. EP8-corrected shares on the critical-path basis (task 4)

Method: same as `serving_ep8_rescale_2026-10-30.md` §3/§4: `step_corrected = MoE_corrected + lm_head/8 + (wall step − moe − lm_head)`, with `MoE_corrected` = judge median × 62 (Method B: ours 4.11 / 11.13 / 13.68 ms at c = 1/16/32; stock 9.12 / 28.54 / 38.69) or the bytes ratio (Method A: ours 3.35 / 21.02 / 36.66). Only the decomposition of `rest` differs. Here I use my means (≤ 0.2 % from the report's medians).

**Method B, ours (ms, % of corrected step):**

| c | corrected step | MoE | target_gemm (main) | target_other (main) | **router (exposed)** | unattributed | attention | drafter | launch+misc | lm_head/8 | old summed `target_gemm` for reference |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 13.23 | 4.11 (31.1 %) | 3.99 (30.1 %) | 1.56 (11.8 %) | 0.32 (2.4 %) | 1.57 (11.9 %) | 0.87 (6.6 %) | 0.19 (1.4 %) | 0.51 (3.9 %) | 0.10 | 5.55 (41.9 %) |
| 16 | 23.46 | 11.13 (47.4 %) | 4.91 (20.9 %) | 2.03 (8.7 %) | 1.25 (5.3 %) | 1.89 (8.0 %) | 1.36 (5.8 %) | 0.22 (0.9 %) | 0.56 (2.4 %) | 0.11 | 6.03 (25.7 %) |
| 32 | 29.68 | 13.68 (46.1 %) | 6.21 (20.9 %) | 2.81 (9.5 %) | 1.44 (4.8 %) | 2.57 (8.7 %) | 1.93 (6.5 %) | 0.30 (1.0 %) | 0.59 (2.0 %) | 0.15 | 7.39 (24.9 %) |

**Method A, ours:** MoE 3.35 / 21.02 / 36.66 ms = 26.9 / 63.0 / 69.6 % of 12.47 / 33.35 / 52.66 ms; `target_gemm` 32.0 / 14.7 / 11.8 % (old basis 44.5 / 18.1 / 14.0 %); router 2.6 / 3.7 / 2.7 %.
**Method B, stock:** MoE 9.12 / 28.54 / 38.69 ms = 42.9 / 69.8 / 71.0 % of 21.25 / 40.90 / 54.51 ms; `target_gemm` 18.6 / 11.2 / 10.4 % (old 26.0 / 13.8 / 12.3 %); router 1.6 / 2.7 / 2.3 %. Method A, stock: MoE 28.7 / 75.7 / 81.8 %.

Consequences: (a) MoE shares are as before (31 / 47 / 46 % B). (b) At **c = 1 the dense `target_gemm` (3.99 ms) ≈ MoE (4.11 ms)**: "MoE-first does not hold at c = 1" survives, but with a tie rather than 42 vs 31 %. (c) The old "biggest non-MoE = target_gemm 25–42 %" overstated by 4–12 pt; the real second bucket is 21 % at c ≥ 16. (d) The router exposure (5 %) is a new row of the same size as attention.

## 7. Ranked serving levers, our arm, critical-path basis (EP8-B corrected step; c = 1 / 16 / 32)

Ordering by share of the corrected step; recoverable ms are DERIVED rough ceilings (CLAIMED where they assume a kernel I have not built).

| rank | lever | share of corrected step | ceiling (recoverable ms/step) | uncertainty |
|---|---|---|---|---|
| 1 | **MoE** (`okc::moe_fused`) | 31 / 47 / 46 % | 1.8 / 4.9 / 6.9 ms to the problem floor (rescale report §0) | B vs A basis: ±15 pt at c ≥ 16; judge-vs-serving kernel time −15…+25 % |
| 2 | **Dense main-stream GEMMs** (qkv, o_proj, `pre_expert_proj`, `post_expert_proj`): 3.99 / 4.91 / 6.21 ms | 30 / 21 / 21 % | the two 67 MB expert-proj GEMMs run at 3.2–3.4 / 2.6–2.7 / 2.0–2.3 TB/s (c = 1/16/32) vs 4.8 peak; reaching ~4.2 TB/s (16 µs per GEMM) ≈ −0.5 (c = 1) / −1.1 / −1.9 ms (DERIVED, speculative, depends on tile selection: c = 32 `pre` uses the slower 128x64 tile, `post` the 128x128 one) | cuBLAS heuristics; bytes/step identical across arms |
| 3 | **`target_other`** (norms, residual gates, casts, qk-norm, kv store, fp8 casts) | 12 / 8.7 / 9.5 % | fusable; 1.56 / 2.03 / 2.81 ms of ~2–6 µs kernels; maybe half recoverable | many tiny kernels, each ≥ launch-bound; gain depends on fusion depth |
| 4 | **Exposed router chain** | 2.4 / **5.3 / 4.8 %** | c = 1: ≤ 0.32 ms (any router < ~21 µs, e.g. wiring in the repo's existing skinny fp32 `router_gemm`); c ≥ 16: a single fused kernel at 5–8 µs/layer would leave ~2–6 µs exposed → **≈ 0.9–1.2 ms (c = 16), ≈ 1.0–1.3 ms (c = 32)** (CLAIMED) | charge rule ±10 % (R1 vs R2); also fixes the hi/lo vs fp32 accuracy question separately |
| 5 | **Attention** (FA3 + combine) | 6.6 / 5.8 / 6.5 % | 0.87 / 1.36 / 1.93 ms; PDL-clipped (−0.15 vs summed) | already near kernel-limited at small T; low confidence of any gain |
| 6 | **`unattributed`** (draft-head vocab GEMM 0.80 / 0.83 / 1.06 ms + sampler tail) | 12 / 8 / 8.7 % | zero if already vocab-sharded in real TP8; up to ~0.7–1.0 ms if the V+ assumption is wrong | the 1/8 was not applied here (as in the rescale report's main variant) |
| 7 | Launch gaps (graph-internal) | 3.9 / 2.4 / 2.0 % | structural (PDL helps, ≈ 0.5 ms flat) | — |
| – | lm_head/8, drafter | ≤ 1.4 % each | noise | — |

Priority view: MoE stays first at c ≥ 4; below it the dense GEMMs are the biggest block; **the router chain is the cheapest ~1 ms at c ≥ 16** (a small fused kernel, no weight-layout change, replicated — not sharded, so the rehearsal's single-GPU measurement is valid for a real rank, unlike the MoE time). It is not "free because overlapped".

## 8. Caveats

- Single-GPU rehearsal with 8× the real per-rank MoE load; random drafter (accept ≈ 1.0); profiler overhead inflates only host-side idle, not kernel times. Non-MoE kernels (dense GEMMs, router, attention) are at real per-rank shapes.
- `launch` (2.0 / 1.4 / 0.9 % ours) is graph-internal inter-kernel gap time; the unprofiled rung step (22.75 / 34.45 / 54.02 ms, `report_shard62.md`) matches the profiled wall step (22.80 / 34.45 / 53.85 ms) within 0.3 %, so I did not apply any host-gap correction.
- The critical-path rule attributes by timing, not by the graph's dependency edges (not exposed in the trace). The c ≥ 16 "resource starvation" explanation is CLAIMED; the exposed latency is MEASURED either way.
- Per-kernel contention at c = 1 is bounded (≤ 5 % on one GEMM) by a proxy that mixes tiles; a direct falsifier needs one more profile with the router serialised.
- c = 4 has no profile; none of the numbers above cover it.
