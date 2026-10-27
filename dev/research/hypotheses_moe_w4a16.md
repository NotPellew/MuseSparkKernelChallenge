# 10-line summary

1. **[V]** The 2026-10-24 read-only board snapshot has leader **2.3494×**, top 3 at **2.3494/2.3435/2.3276×**, median **1.37435×**, and NotPellew **1.5782×**; a 2.33× entry needs geometric-mean time **96.193 µs** from our SGLang geometric mean **224.130 µs**.
2. **[V arithmetic]** Uniform 2.33× per shape gives **33.30/81.32/89.04/63.37/194.99/265.88 µs** (bs1/16/32/8/128/256), but bs32 would require **5.08 TB/s even with zero overhead**, so uniform 2.33× is not a credible implementation model.
3. **[V arithmetic; I plausibility]** A balanced 2.33× scenario is **24/98/115/70/190/220.23 µs**, implying **3.48/3.53/4.04/3.56/3.45/3.18 TB/s** of useful weight bandwidth after a 3 µs non-GEMM allowance.
4. **[I]** The highest-value hypothesis is a **deep TMA/`cp.async.bulk` shared-memory weight ring with real dequant+MMA overlap**; a pure-read bandwidth win alone is insufficient.
5. **[I]** The next large levers are **dequant-once cooperative tiles** and **cost-aware hot-expert/persistent scheduling**, especially at bs32/128/256; compact WGMMA schedules are an implementation option, not a reason to expect a free tensor-core win.
6. **[V/I]** Our cp.async ring already showed **10.4 µs (bs128)** and **18.6 µs (bs256)** gains, while own-weight L2 prefetch and last-arriver fused combine lost; compact SASS and a cheaper BF16/clustered finalize are smaller, cheaper experiments.
7. **[V]** The r5–r7 ~1.00× results were a real H200/sm_90 bug: K3 invariant `y` loads moved above the PDL wait, the bs40 self-test failed, and the code silently used Marlin; r8 orders volatile `ld.global.cg` loads after the wait, but its judge check is still queued.
8. **[V/I]** W2-before-dependency is only a small residual hypothesis because the incumbent already issues shallow W2 loads before `griddepcontrol.wait`; full megakernels, FP16 activation conversion, MXFP4 substitution, and library replacement are not recommended day-one paths.
9. **[I]** The first rental decisions should be: verify the r8 dependency fix, run the existing bulk-ring probe with a real consumer, profile bs32/bs256, then A/B compact K1 at bs32/bs256 and BF16/clustered K3 across all shapes.
10. **[I]** **2.33× is feasible without bending the rules**: the balanced and large-verify-led scenarios below stay below measured H200 read bandwidth; there is no evidence that caching, precision reduction, fixed-routing exploitation, or timing tricks are necessary, and none is proposed.

## Scope, labels, and current facts

This is a reverse-engineering of what *could* produce the public scores, not knowledge of other teams' implementations. The board exposes scores, not their per-shape times or code.

- **[V] verified**: read in the cited repository/public source, or exact arithmetic on cited values. For published benchmarks, `[V]` means that the project reports the number, not that I reproduced it.
- **[I] inferred**: a target, estimate, porting hypothesis, or extrapolation. Every projected gain below is `[I]` unless explicitly called a judge/H200 measurement.
- Times are **µs**; sizes use **decimal MB**; conveniently, `1 MB / 1 µs = 1 TB/s`. Shape order throughout is **bs1 / bs16 / bs32 / bs8 / bs128 / bs256**, matching the requested decode-then-verify order.
- I ran no `okc check` or `okc submit`. The board and the queued r8 check were read with read-only `okc leaderboard/status`.

**[V] Current implementation and measurements.** The latest BF16-norm candidate's judge result is 1.5775×; its SGLang and candidate times come from `problems/moe_w4a16/profiles/cand_tune3_frozen_bf16nw.296cb7621caf47f3.txt:10-17`. Its K1 routes in-CTA, performs W13 BF16 `mma.sync` with FP32 accumulation and fused SwiGLU; K2 performs W2 to FP32; K3 does the per-route RMSNorm and weighted sum (`problems/moe_w4a16/NOTES.md:52-59`). The earlier frozen profile is useful for comparison, but its raw kernel spans are not additive under PDL (`problems/moe_w4a16/profiles/cand_tune3_frozen.b8e6315041e5495d.txt:19-71`).

**[V] Public-library ceiling.** The two prior exact-source audits found no drop-in SM90 kernel satisfying NVFP4 weights × BF16 activations × grouped MoE × this custom per-expert RMSNorm. FlashInfer's native BF16×NVFP4 dense API excludes SM90; its SM90 W4A16 path is MXFP4; DeepGEMM's relevant FP4/MegaMoE paths are SM100-class; HPC-Ops is FP8. Humming is the important exact-NVFP4 SM90 *GEMM reference*, but not a complete fused replacement (`dev/research/moe_opus.md:48-140`, `dev/research/moe_kimi.md:45-88`). Thus a leader-quality result most plausibly comes from a custom kernel or a substantial port, not a one-line library call **[I]**.

## 1. Reverse-engineering a 2.33× entry

### 1.1 Score constraint

Each load contains one shape, so its weight of 60 cancels in the SGLang/ours ratio. With SGLang time `S_i` and candidate time `T_i`, the score is

```text
G = (Π_i S_i/T_i)^(1/6)
  = geometric_mean(S_i) / geometric_mean(T_i).
```

Using the six latest SGLang times:

```text
geometric_mean(S_i) = 224.1302265 µs
required geometric_mean(T_i) at G=2.33 = 224.1302265/2.33 = 96.1932303 µs
2.33^6 = 160.0057265.
```

**[V arithmetic]** Any 2.33× entry must satisfy `Π(S_i/T_i) = 160.0057265`; it does **not** need 2.33× on every shape. This matters because the routing byte floors differ greatly by shape.

### 1.2 Recover touched-weight bytes from the printed floors

One touched expert's W13+W2 codes and scales occupy

```text
3 * 4096 * 4096 * (1/2 + 1/16) = 28,311,552 B = 28.311552 MB.
```

The reference charges `0.75 * router_distinct` experts and `bs*4096*2*2` activation bytes in its speed-of-light calculation (`problems/moe_w4a16/reference.py:119-136`). For these loads the memory term dominates: even the largest 20-seed mean route count, bs256 with 385.2 local pairs, is only about **39.2 µs** of math at 989 TFLOP/s, versus its 108.94 µs memory floor **[V arithmetic on `problems/moe_w4a16/PLAN.md:8-17`]**.

Let `A_i = bs*4096*2*2/1e6` MB and `B_i` be the mean actual once-per-touched-expert weight bytes. From the memory-bound floor `F_i`,

```text
F_i = (0.75*B_i + A_i)/4.8
=>  B_i ≈ (4/3)*(4.8*F_i - A_i).
```

The approximation is only from the floors being printed to two decimals and from routing varying around its mean. `[V]` The 0.75 factor is why the official floor is **not** a physical once-read lower bound.

| shape | SGLang `S_i` | ours | official floor | inferred `B_i` MB | implied distinct experts | current useful BW after 3 µs |
|---|---:|---:|---:|---:|---:|---:|
| bs1 | 77.60 | 36.85 | 11.42 | 73.07 | 2.58 | 2.16 TB/s |
| bs16 | 189.47 | 131.19 | 52.52 | 335.78 | 11.86 | 2.62 TB/s |
| bs32 | 207.46 | 169.32 | 70.76 | 452.17 | 15.97 | 2.72 TB/s |
| bs8 | 147.66 | 94.22 | 37.32 | 238.67 | 8.43 | 2.62 TB/s |
| bs128 | 454.32 | 281.84 | 101.34 | 645.78 | 22.81 | 2.32 TB/s |
| bs256 | 619.50 | 378.40 | 108.94 | 691.62 | 24.43 | 1.84 TB/s |

**[V arithmetic]** The independent 20-seed sample gives 73.6/336/443/249/654/684 MB and 2.60/11.85/15.65/8.80/23.10/24.15 distinct experts (`problems/moe_w4a16/PLAN.md:6-17`). The small differences are routing-sample differences, not a change in the conclusion. In particular, bs32 is about **443–452 MB**, not merely the 339 MB charged by the floor.

**Definitions used below [I model, V arithmetic given the model]:**

- `BW0 = B_i/T_i`: useful once-read weight bandwidth with zero non-GEMM allowance.
- `BW3 = B_i/(T_i-3)`: useful bandwidth if 3 µs remains for routing, combine, and dependency tails. The 3 µs is an explicit optimistic model, not a measured constant; the judge already subtracts graph replay fixed cost, so I do not add another 4 µs.
- `O@4.3 = T_i-B_i/4.3`: total non-streaming time available if the weights sustain 4.3 TB/s. Negative means impossible at that rate even before overhead.
- These are **useful minimum-byte** rates, not hardware counters. Token-tile weight re-reads and intermediate traffic can make actual L2/DRAM traffic larger.

### 1.3 Scenario A — uniform 2.33× on every shape

`T_i=S_i/2.33` gives the following exact score by construction. **[V arithmetic]**

| shape | target `T_i` | `BW0` | `BW3` | `O@4.3` |
|---|---:|---:|---:|---:|
| bs1 | 33.30 | 2.19 | 2.41 | 16.3 µs |
| bs16 | 81.32 | 4.13 | 4.29 | 3.2 µs |
| bs32 | 89.04 | **5.08** | **5.26** | **−16.1 µs** |
| bs8 | 63.37 | 3.77 | 3.95 | 7.9 µs |
| bs128 | 194.99 | 3.31 | 3.36 | 44.8 µs |
| bs256 | 265.88 | 2.60 | 2.63 | 105.0 µs |

**[V arithmetic + measured ceiling]** bs32 would need 5.08 TB/s with *zero* routing/combine time, above both the task's 4.8 TB/s floor rate and the lab's 4.46 TB/s one-shot measured read maximum (`dev/h200_lab/RESULTS.md:18-19`). Even using the lower 443 MB routing sample requires 4.97 TB/s. At 4.8 TB/s and zero overhead, the inferred 452.17 MB would have to shrink by 5.48% just to fit 89.04 µs. The previously considered lossless scale coding saves only about 4% of total bytes and still leaves no overhead **[I estimate from `dev/research/moe_opus.md:299-302`]**. Therefore uniform 2.33× is not a credible model; it is not evidence that the aggregate 2.33× score is impossible.

### 1.4 Scenario B — balanced, hardware-aware 2.33×

Choose round, ambitious but physically meaningful small/medium targets, then solve bs256:

```text
T = [24, 98, 115, 70, 190, unknown]
r256 = 160.0057265 /
       ((77.60/24)*(189.47/98)*(207.46/115)*(147.66/70)*(454.32/190))
     = 2.8129
T256 = 619.50/2.8129 = 220.2319 µs.
```

**[V arithmetic; I choice of targets]**

| shape | target `T_i` | speedup `S_i/T_i` | `BW0` | `BW3` | `O@4.3` |
|---|---:|---:|---:|---:|---:|
| bs1 | 24.00 | 3.233× | 3.04 | 3.48 | 7.0 µs |
| bs16 | 98.00 | 1.933× | 3.43 | 3.53 | 19.9 µs |
| bs32 | 115.00 | 1.804× | 3.93 | 4.04 | 9.8 µs |
| bs8 | 70.00 | 2.109× | 3.41 | 3.56 | 14.5 µs |
| bs128 | 190.00 | 2.391× | 3.40 | 3.45 | 39.8 µs |
| bs256 | **220.23** | **2.813×** | 3.14 | 3.18 | 59.4 µs |
| **geometric mean** | **96.193** | **2.330×** | | | |

This is the most useful design point **[I]**: bs32 runs at only 1.80× SGLang but needs about 4.0 TB/s; bs256 need not be magical, because the small shapes carry more score. If residual overhead is 6 rather than 3 µs, the required rates become **4.06/3.65/4.15/3.73/3.51/3.23 TB/s** **[V arithmetic]**. bs1 and bs32 therefore have the least allowance for extra kernels and serial tails.

### 1.5 Scenario C — large-verify-led 2.33×

Relax bs1/16/8 slightly, make bs128 stronger, and solve bs256 again:

```text
T = [28, 100, 115, 72, 185, unknown]
r256 = 160.0057265 /
       ((77.60/28)*(189.47/100)*(207.46/115)*(147.66/72)*(454.32/185))
     = 3.3537783
T256 = 619.50/3.3537783 = 184.7170 µs.
```

**[V arithmetic; I choice of targets]**

| shape | target `T_i` | speedup `S_i/T_i` | `BW0` | `BW3` | `O@4.3` |
|---|---:|---:|---:|---:|---:|
| bs1 | 28.00 | 2.771× | 2.61 | 2.92 | 11.0 µs |
| bs16 | 100.00 | 1.895× | 3.36 | 3.46 | 21.9 µs |
| bs32 | 115.00 | 1.804× | 3.93 | 4.04 | 9.8 µs |
| bs8 | 72.00 | 2.051× | 3.31 | 3.46 | 16.5 µs |
| bs128 | 185.00 | 2.456× | 3.49 | 3.55 | 34.8 µs |
| bs256 | **184.72** | **3.354×** | 3.74 | 3.81 | 23.9 µs |
| **geometric mean** | **96.193** | **2.330×** | | | |

**[I Interpretation]** A team with exceptional large-verify reuse/scheduling can relax small-shape latency; a team without that bs256 result must instead approach Scenario B or be even better at bs1–32. Both are compatible with the rules and the measured machine. As a ceiling check, once-read weights at 4.3 TB/s plus 3 µs at every shape give times **19.99/81.09/108.15/58.51/153.18/163.84 µs** and geometric score **2.810×** **[V arithmetic]**. The leader is below that practical model, not beyond it.

## 2. Measured guardrails that change the technique ranking

1. **[V] It is not enough to say “DRAM latency bound.”** C4 warm-L2 tests improved the current K1/K2 by only about 5–10%, and own-weight L2 prefetch cost 3–13%; C5 SM-scaling fits found DRAM time and SM time adding rather than overlapping (`problems/moe_w4a16/NOTES.md:100-128`; `dev/h200_lab/RESULTS.md:58-66,109-120`). A deep ring must improve **overlap and issue stalls**, not merely issue more prefetch addresses.
2. **[V] H200 needs deep in-flight reads.** Cold-L2 reads reached 4.2–4.4 TB/s only with at least 264 CTAs or about 32 KB in flight per SM; 132 CTAs ×16 KB reached only 2.0–2.8 TB/s (`dev/h200_lab/RESULTS.md:14-19`). This supports shared-memory staging, but does not prove that TMA alone fixes the consumer.
3. **[V] cp.async already has a real, modest win.** R4's two-stage ring timed **271.4/359.8 µs** at bs128/256 versus the incumbent's **281.8/378.4**, despite other bloated-code regressions (`h200/notes/moe_w4a16.md:9-16`). Compact runtime stage indexing was introduced because unrolled deep rings grew to 75–108 KB SASS (`problems/moe_w4a16/NOTES.md:133-150`).
4. **[V] SASS is a timed resource.** The incumbent's bs256 K1 is 75 KB; cold instruction fetch measured about +2 µs at 32 KB and +31 µs at 128 KB, with a nontrivial second-launch cost (`problems/moe_w4a16/NOTES.md:69-86`; `dev/h200_lab/RESULTS.md:21-23`). Large unroll/configuration matrices can erase memory gains.
5. **[V] K3 profile span is not K3 critical-path time.** The profiles show 4.1–36.0 µs in `moe_combine`, but PDL overlaps spans and the later full-kernel accounting estimated only about 0.6–1 µs of exposed K3 in some configurations (`problems/moe_w4a16/NOTES.md:129-132`). Only whole-graph A/B timing can size this lever **[I interpretation]**.
6. **[V] Shallow W2-ahead already exists.** `phase_start` issues the current register/cp.async ring before `if (a.pdl) griddep_wait()` (`problems/moe_w4a16/cand_tune3_frozen_bf16nw.py:456-468,525-551`). The untested part is a *deeper producer* or per-expert dataflow, not the first prefetch itself.
7. **[V] Last-arriver combine fusion is already refuted in this design.** It serialized work and made every tested shape slower; keep a separate finalize unless a different decomposition proves otherwise (`problems/moe_w4a16/NOTES.md:113-132`).

## 3. Ranked technique hypotheses

### Top-five ranking by plausibility × potential gain

| rank | hypothesis | plausibility [I] | potential [I] | main shapes |
|---|---|---|---|---|
| 1 | Deep shared-memory weight streaming with real consumer overlap | medium-high | very large | all; test bs32/256 first |
| 2 | Dequant-once cooperative tiles + compact BF16 MMA/WGMMA schedules | medium | very large | bs32/128/256 |
| 3 | Cost-aware hot-expert splitting and persistent scheduling | medium | medium-large | bs32/128/256, skewed |
| 4 | Compact SASS and lean per-shape instantiations | high | small-medium | bs128/256; helps all |
| 5 | BF16 `y` plus clustered/joint finalize, or K2-SSQ + light K3 | medium-high | small-medium | all, especially bs1/32/256 |

W2 producer-ahead is sixth: useful, but partly implemented and likely smaller. The following per-shape estimates are **not additive**. They are ranges to decide experiments, not claims about the leaders.

### H1 — Deep TMA/`cp.async.bulk` weight ring (rank 1)

**Mechanism [I design; V public technique].** Repack each contiguous L11 weight/scale tile so one elected producer lane can issue 1D `cp.async.bulk` copies into an 8–32 KB stage. A producer warp owns full/empty mbarriers; 8–12 consumer warps perform LDS.128 → existing exact E2M1/E4M3 dequant → BF16 MMA. Sweep 4–16 stages and 1–2 CTAs/SM, targeting at least 32 KB and ideally 96–160 KB in flight per SM within the 227 KB shared-memory limit. K1 keeps fused SwiGLU; K2 reuses the engine. TMA here means bulk 1D copies, so no tensor-map dependency is needed.

**Expected isolated effect [I]:** candidate total times about **24–28 / 100–115 / 125–140 / 70–80 / 215–240 / 260–285 µs**. The midpoint vector **26/107.5/132.5/75/227.5/272.5** computes to **2.047×** **[V arithmetic on inferred times]**. The wide range reflects the unresolved consumer-overlap question.

**Evidence [V].** H200 in-flight thresholds and C5 additive DRAM/SM behavior are above. R4 cp.async gives a measured starting point. Machete and TRT-LLM's SM90 mixed-input mainloops use TMA/warp specialization with dequantized weights as register-A WGMMA operands; they prove the production mechanism, not NVFP4 compatibility or this score ([Machete source](https://github.com/vllm-project/vllm/blob/224b2f54f19d44bfb96edfe16c6343c7495853d3/csrc/quantization/machete/machete_mainloop.cuh), [TRT-LLM-derived launcher](https://github.com/flashinfer-ai/flashinfer/blob/946200de1ae94fc93fdd0926f0a13afd1fa7f0f1/csrc/nv_internal/tensorrt_llm/kernels/cutlass_kernels/moe_gemm/launchers/moe_gemm_tma_ws_mixed_input_launcher.inl)). A fresh check of the audited Humming commit found that its overlap policy can enable **weight-side TMA and warp specialization even for indexed configurations**, although compact policies can disable them and indexed activation/output TMA is prohibited ([policy](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/tune/sm90_policies.py#L491-L500), [indexed restrictions](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/tune/__init__.py#L82-L90)). MonoMoE is another persistent producer/dataflow reference ([design](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md)), but is FP8 and a different shape.

**Compliance [V].** Lossless repacking is allowed; NVFP4 codes/scales remain NVFP4 in global memory, dequantization is inside the kernel, activations remain BF16, and static grids/rings are graph-safe. Routing-dependent work is rebuilt on-device each call. No BF16 weight is stored as FP32.

### H2 — Dequant-once cooperative CTAs, with WGMMA/Chord scheduling where useful (rank 2)

**Mechanism [I design; V public technique].** Change a work unit from `(expert,row block,small token tile)` to a CTA-owned expert row block that serves all of that expert's tokens in passes. Dequantize each weight fragment once and reuse it across N token tiles; stage x/inter in shared memory so all warps share it. Start with existing `mma.sync` and N=32/64; then test register-A `wgmma.mma_async` with N=32/64/128 and `wgmma.wait<1>` if issue pressure remains. This avoids materializing BF16 weights in global memory.

At bs256, the sampled hot expert has ~122 tokens. Current 32-token K1 and 16-token K2 passes can re-dequantize the same weights roughly four and eight times respectively **[V arithmetic on `problems/moe_w4a16/PLAN.md:8-15` and profile template widths]**. Those re-reads can hit L2, but the conversion instructions and L1/LDS work repeat **[I]**.

**Expected additional effect after an H1-like pipeline [I]:** savings **0–2 / 5–12 / 8–18 / 1–4 / 15–35 / 30–65 µs**. Applying the midpoint reductions to H1's midpoint gives **25/99/119.5/72.5/202.5/225 µs**, or **2.250×** **[V arithmetic on inferred times]**. Without enough memory overlap, the isolated gain should be smaller **[I]**.

**Evidence [V public, I transfer].** Humming preserves E2M1 codes, E4M3 group-16 scales and tensor global scales, dequantizes register-A weights, and uses WGMMA on SM90 ([schema](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/schema/modelopt.py#L87-L142), [WGMMA](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/include/humming/mma/wgmma.cuh#L83-L176), [grouped scheduler](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/humming/include/humming/scheduler.cuh#L154-L324)). Its explicit NVFP4 MoE test uses BF16 activations and grouped-contiguous mode ([test](https://github.com/vllm-project/humming/blob/db930afa2256cba49b3e46c0589323c3e80b0bfb/tests/kernels/humming/test_moe.py#L96-L103)); no SwiGLU/RMSNorm hook was found, so it is not the complete pipeline.

**Chord numbers and caveats [V project-reported, I transfer].** Chord measures BF16 activations × **INT4 group-32 weights**, not NVFP4, on different Kimi K2.5 shapes. Its H200 SXM reports are nevertheless useful schedule evidence: `wait<1>` saves **3–6% gate/up and 1–5% down**; the narrow 2-CTA/SM prefill window reports **3–13% gate/up and 5–14% down**, but regresses outside that window; semi-static small-M is **186 versus 216 µs** at 9–15 tokens/expert ([optimizations](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L30-L62), [small-M](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/optimizations.md#L111-L142)). Its decode `mma.sync` at 4 CTAs/SM beats its WGMMA by **1.05–1.34×**, which is why H2 starts with `mma.sync` rather than assuming WGMMA is superior. Indexed H200 decode publishes **1.16–1.24×** gate/up+down gains and roughly **3.1–3.4 TB/s**; grouped-masked decode publishes **1.16–1.35×** on yet another schedule ([performance](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/performance.md#L46-L59), [grouped](https://github.com/novitalabs/chord/blob/7ca91d84a66baea66181af99bab6aace04d39589/docs/performance.md#L101-L119)). None of those percentages is directly transferable to this NVFP4 task.

**Compliance [V].** BF16 tiles may exist transiently in registers/shared memory; the prohibition is on storing weights at a different persistent precision, not on in-kernel dequantization. Keep FP32 accumulation and BF16 activations. WGMMA does not permit FP8/FP4 activation shortcuts.

### H3 — Hot-expert splitting and cost-aware persistent scheduling (rank 3)

**Mechanism [I].** Keep routing on-device and create a fresh flat work list for active experts only. Give each unit a cost such as cold weight bytes/BW + α·MMA work + an L2-reuse credit. Start hot experts early, split their tokens into passes small enough to balance the tail, but keep passes of one expert back-to-back enough for L2 reuse. Use split-K only when there are too few independent output tiles; otherwise its reduction hurts. A bucketed count order over 32 local experts avoids an expensive device sort. Persistent CTAs consume a resettable work queue.

**Expected effect [I]:** savings **0–1 / 2–5 / 3–8 / 0–2 / 5–15 / 10–30 µs**, with the upper end requiring a measured tail/imbalance, not merely the presence of a hot expert. Applying all three H1–H3 midpoint reductions gives **24.5/95.5/114/71.5/192.5/205 µs**, geometric score **2.350×** **[V arithmetic on the deliberately cumulative toy model]**. This shows that the hypothesized magnitudes are sufficient; it is not a forecast, and real gains overlap.

**Evidence [V].** Normal routing already ranges from 2.6 to 24.15 distinct experts and up to 122.5 tokens/expert; the bs128 skewed test has ~3.8 distinct experts, 304 pairs and a ~117-token hot expert (`problems/moe_w4a16/PLAN.md:8-17`). Marlin's EP-unaware block-M choice causes large padding waste in the baseline, while our route-in-CTA scheduler already avoids much of it (`problems/moe_w4a16/PLAN.md:22-30`). Humming has grouped persistent/Stream-K machinery; Chord documents schedule-window and split-K trade-offs (links above). Therefore “skip non-routed experts” is already captured; the remaining hypothesis is better **reuse and tail balance** **[I]**.

**Compliance [V].** Device-side branching on fresh routing is allowed; host allocation/branching on input values is not. Grids must depend only on bs/config, and queue/counter storage must be reset or parity-switched correctly on every graph replay. No routing or input-derived result may be cached in `state`.

### H4 — Smaller SASS and fewer hot paths (rank 4)

**Mechanism [I].** Keep stage indices as runtime loops for deep rings, unroll only the measured ≤2-stage cases, separate adaptive-N paths into a few compact instantiations, and freeze only winning variants. Check registers/spills and SASS after every structural change. A large megakernel works against this goal.

**Expected effect [I]:** savings **0–1 / 0–2 / 1–3 / 0–1 / 2–6 / 4–10 µs**. These are interpolations from the cold-fetch probes, not a linear SASS-size law.

**Evidence [V].** Current 75 KB bs256 K1, r4's 75–108 KB deep unrolled rings, r5's compact 39–51 KB versions, and the r2 bloated-code regressions are recorded at `problems/moe_w4a16/NOTES.md:100-150`. The lean r6 hybrid reduced bs256 K1 to 37.6 KB, while the fixed r8 CPA candidate is 49.5 KB (`h200/notes/moe_w4a16.md:18-25`; `h200/notes/moe_w4a16_round3.md:19-25`).

**Compliance [V].** No numeric or timing-semantics change is required. Fewer variants also reduce prepare/compile risk, but correctness still needs every hard and nearby shape.

### H5 — Cheaper finalize: BF16 `y`, clustered/joint K3, or K2-SSQ plus light K3 (rank 5)

**Mechanism [I], three alternatives rather than additive steps:**

1. Emit BF16 `y` from K2 and retain the current K3. SGLang's `cache3` is already BF16 (`problems/moe_w4a16/baseline.py:132-150`), so this halves K2-output/K3-input bytes while matching the baseline's activation precision.
2. A/B SGLang's `FusedPostExpertNormWeightedSumTRTLLM`: SM90 CuTeDSL, vectorized accesses, PDL, clusters and joint reduction of up to four expert sums ([wrapper](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_trtllm.py#L249-L266), [kernel](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fi_trtllm_moe_finalize_with_rmsnorm_cutedsl.py#L481-L520)). **[V]** For H=4096 on SM90 its defaults are cluster **8 for M≤32, 4 for 32<M≤128, and 1 above**; the four-expert joint path is used only with clustered execution. Thus bs1/16/32/8/128 can use it, while bs256's expected direct-wrapper gain must come mainly from BF16 traffic/vectorization, not joint reduction **[I interpretation]**.
3. Compute `z=y*(1+w)` and per-route SSQ in the ordinary K2 epilogue, then use a separate lightweight weighted-sum K3. This is **not** the refuted last-arriver full fusion.

**Expected effect [I]:** whole-shape savings **0.5–1.5 / 1–3 / 1–4 / 0.5–2 / 1–4 / 2–6 µs**. A raw K3-span reduction without a whole-graph reduction does not count.

**Evidence [V/I].** BF16 `y` has direct baseline precedent and a clear traffic mechanism **[I gain]**. The source audit confirms FP32 accumulation, contiguous FP32/BF16 router weights, int32 indices with `-1` skip, and PDL only when `M*cluster_size≤1024` ([PDL guard](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_trtllm.py#L34-L52)). **[V integration constraint]** The direct wrapper derives one dtype from GEMM2 output and reuses it for the RMS weight and final output; FP32 `y` plus BF16 norm/output is not a supported mixed direct call ([wrapper](https://github.com/sgl-project/sglang/blob/a55ab7d5ae1bba59ac351e55026fe7f7644ecc5f/python/sglang/kernels/ops/muse_spark_v12/fused_post_expert_norm_weighted_sum_trtllm.py#L330-L334)). This is why BF16 `y` comes first. Our existing mega already contains an SSQ decomposition (`problems/moe_w4a16/cand_tune3_frozen_bf16nw.py:399-426,617-641`), but its two grid barriers did not win. The actual exposed gain is uncertain because of PDL **[I]**.

**Compliance [V].** Keep `post_norm_w` stored BF16, form `1+w` and normalize in FP32, and return BF16. Validate BF16 `y` on skewed/outlier and near-zero rows. Expanded index mappings must be computed fresh and meet the wrapper's alignment/layout requirements. Duplicate-expert crediting must match the reference. Every dependent `y` load must remain ordered after PDL wait, as discussed in §5.

### H6 — Deeper W2 streaming before the dependency, or per-expert ready flags

**Mechanism [I].** In K2, fill several W2 stages before `griddepcontrol.wait`, while consumers still wait for K1's inter. A more ambitious persistent version starts W2 for expert `e` when that expert's K1 work completes, using per-expert ready counters rather than a grid barrier. Do not issue a separate side-stream L2 prefetch kernel.

**Expected effect [I]:** incremental savings **0–2 / 0–1.5 / 0–1.5 / 0–2 / 0–1.5 / 0–1.5 µs**, mostly bs1/bs8. This is smaller than earlier estimates because shallow W2-ahead already exists **[V source inspection]**.

**Evidence [V/I].** PDL lets partial-grid kernels overlap (`dev/h200_lab/RESULTS.md:14-17`), and MonoMoE demonstrates finer-grained persistent dataflow in FP8. Conversely, bulk W2-to-L2 prefetch was neutral at best and often worse (`problems/moe_w4a16/NOTES.md:100-112`). The expected upside is a deeper *shared-memory* pipeline and removal of ramp/drain, not more L2 traffic **[I]**.

**Compliance [V].** W2 weights are input-independent state and may be loaded early; inter may not be consumed before its producer dependency. Ready flags need graph-safe reset and co-resident CTAs if CTAs wait on one another.

### H7 — Single-kernel MoE

**Mechanism [I].** A good version would use MonoMoE-like per-expert sentinels and persistent dataflow, not the current two-grid-barrier mega. It could remove launch/drain boundaries and keep W2 loads flowing.

**Expected effect [I]:** **−5% (faster) to +5% (slower) latency on every shape**, with regression entirely plausible; no reliable leader-sized gain. Existing mega never won, and large SASS/global synchronization are liabilities (`problems/moe_w4a16/NOTES.md:32,42`). This is not a one-day recommendation.

**Public evidence and limits [V].** The MonoMoE tag documents per-expert scale sentinels, launch-parity double-buffered counters, and the requirement for one co-resident block per SM ([design](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.0.post1/docs/design_docs/monomoe_kernel.md#L446-L481)). [PR #3424](https://github.com/flashinfer-ai/flashinfer/pull/3424) reports **4.38× at m=1 and 1.71× at m=8**, but this is block-FP8 with E=256/N=512/K=2048, the GPU model is unspecified, and the PR-head used an earlier barrier design. It supports the scheduling idea only; it provides no honest NVFP4/H200 latency estimate **[I conclusion]**.

**Compliance [V].** Potentially compliant with a static co-resident grid, fresh inputs, and self-resetting counters. It requires careful deadlock and PDL ordering analysis, not output caching.

### H8 — Combine fully fused into W2 by a last arriver

**[V] Refuted implementation, not a promising hypothesis.** In the R3 sweep, times changed **40.7→44.5 / 127→158 / 172→221 / 93→109 / 295→485 / 380→590 µs** in our shape order (`problems/moe_w4a16/NOTES.md:113-132`). Per-task fences stalled on in-flight loads; end-of-CTA arrival serialized combines. RMSNorm fundamentally needs all 4096 values of a route before its scale is known. Keep H5's separate-light-K3 alternative; do not resurrect this version **[I recommendation]**. It is numerically/rule possible with correct FP32 SSQ and resettable counters, just slow.

### H9 — FP16 instead of BF16 MMA

**Expected effect [I]:** approximately **0% on every shape**, with possible accuracy/overflow regressions. There is no NVFP4 native Hopper tensor-core shortcut unlocked by calling the operands FP16; the dominant work remains weight streaming and dequantization.

**Compliance [V/I].** The task explicitly requires BF16 where SGLang keeps BF16. Converting activations to FP16 cannot represent the full BF16 exponent range and should be treated as non-compliant for this submission path. The exact dequant scale trick also relies on BF16 behavior (`problems/moe_w4a16/PLAN.md:43-54`). Keep BF16 `mma.sync`/WGMMA with FP32 accumulation; do not spend rental time on FP16 activation MMA **[I recommendation]**.

### H10 — Marlin/Machete-style layouts

**Mechanism [V/I].** Fragment-ordered packed weights, wide contiguous lane loads, register-A dequantization, and scale interleaving reduce address and conversion overhead. Our L11 layout already implements much of this: 16 B per lane, five shifts+six LOP3 per eight codes, exact BF16 scale multiplication, and FP32 global scale in the epilogue (`problems/moe_w4a16/NOTES.md:52-58`). The useful new layout is one that makes H1's bulk tiles contiguous and H2's WGMMA fragments direct **[I]**.

**Expected direct effect [I]:** **0–3% per shape** as a standalone repack; its main value is enabling H1/H2. Replacing our pipeline with ordinary Marlin/Machete calls is not a gain hypothesis.

**Compliance [V].** Permuting codes/scales losslessly is explicitly allowed. Do not requantize NVFP4 to MXFP4/INT4, and do not materialize BF16/FP32 weight banks in `prepare`.

### H11 — Read only routed experts / EP-aware alignment

**[V] Mostly already captured.** The reference floor itself assumes only touched experts are read; our K1 builds active-expert work in-CTA, and Marlin also aligns routed pairs, albeit with costly EP-unaware padding (`problems/moe_w4a16/reference.py:125-136`; `problems/moe_w4a16/PLAN.md:43-69`). The remaining gains are eliminating repeated dequantization, reducing padding/tails, and using fresh skew-aware schedules—H2/H3—not merely skipping inactive experts.

**Expected incremental effect [I]:** **0–2% per shape** from routing prologue cleanup alone. Any larger gain attributed to this idea is probably double-counting H2/H3.

**Compliance [V].** Computing only mathematically routed local pairs is required semantics. Routing structures must be regenerated from each call's IDs, never cached.

### H12 — Lossless compression of scale streams

**Mechanism [I].** E2M1 code bytes from this generator are nearly uniform, while E4M3 scales are concentrated. A general 5-bit scale code plus exact exception/fallback coding could reduce total weight bytes by roughly 4%; it must remain lossless for arbitrary weights, not just the sampled seed.

**Expected effect [I]:** **0–4% of GEMM time per shape**, with bs128/bs256 offering the largest absolute saving and decode instructions potentially erasing all of it. This is a last-mile experiment, not a prerequisite for 2.33×.

**Evidence and compliance [V/I].** The scale generator is log-normal (`problems/moe_w4a16/nvfp4.py:105-128`); the 4% figure is an inference from prior statistics, not a measured MoE win (`dev/research/moe_opus.md:299-302`). Lossless compression is allowed. Seed-dependent regeneration, lossy requantization, or held-out-weight failures would not be acceptable.

## 4. What the top five would look like as a coherent design

**[I] Most plausible leader-class architecture:** fresh in-CTA routing → compact persistent K1 with deep bulk weight stages, fused SwiGLU and dequant reuse for large token counts → the same K2 engine with W2 stages started before its dependency → BF16 `y` → small joint/clustered norm+combine. Hot experts get cost-aware token-pass splitting; deep loops and the variant table stay small enough to control cold instruction fetch.

**[V arithmetic on I estimates]** The H1/H2/H3 midpoint illustration reaches 2.350× before assigning any gain to H4/H5. That is one plausible explanation for the current leader, not a claim that this is their implementation. Conversely, launch fusion alone cannot bridge 1.578→2.33: removing even 3 µs from every current shape would move the score only from 1.578 to **1.6247×** **[V arithmetic]**. The necessary change is sustained useful bandwidth plus less repeated in-SM work.

## 5. Prerequisite: do not repeat the silent bs40 fallback

**[V root cause, not a new hypothesis].** R5a, r6c8 and r6_c3t passed the public tests at ~1.00× because their prepare self-test failed at bs40 and selected SGLang Marlin. On sm_90, K3's plain loads through `const float* __restrict__ y` became invariant `LDG.E.128.CONSTANT`; after the r5 duplicate-expert edit, nvcc scheduled a `y` load above `griddepcontrol.wait`/`ACQBULK`. With PDL, K3 therefore read slot-0 `y` before K2 finished. The asm `"memory"` clobber did not order that invariant load. sm_120 scheduled differently, hiding the bug locally (`problems/moe_w4a16/NOTES.md:180-191`; `h200/notes/moe_w4a16_round3.md:6-17`).

**[V] Existing fix.** R8 uses `asm volatile ld.global.cg.v4.f32` with a memory clobber after the wait and issues all 16 `y` loads there. Its sm_90 SASS audit reports zero `y` loads before ACQBULK and 16 after. Use `problems/moe_w4a16/r8/sass_dep.py` and the fixed candidates under `h200/candidates/moe_w4a16/round3/`. The read-only status of judge check `a4e2cc35372e4944` was **queued**, so no post-fix judge timing should be assumed.

**Required rental gate [I]:** before comparing speed, require `[prepare] fused path ok`, pass bs40 with PDL on across repeated fresh replays, pass all five hard tests plus duplicate-expert and bs257 cases, and inspect sm_90 SASS for dependent loads above the wait. A 1.00× “pass” is a failed experiment if it used fallback.

## 6. Top-five tests for a short H200 session

Build and correctness-test variants before the rental where possible. All timing should use fresh routings, cold-L2 CUDA-graph replay, alternating candidate/control order, and whole-shape medians; eager timings are not decision evidence.

### Test 1 — Deep ring: bandwidth *and consumer overlap*

- **Build/time [I]:** run `h200/candidates/moe_w4a16/lab/bulkring_probe.py` at 48/160/480 MiB, adding a ~700 MB case if budget allows. Sweep its existing 8/16/32 KB stages, 2–16 stages and 1–2 CTAs/SM against the register double buffer. Its W8 consumer is dequant-like ALU; add one run with the exact L11 dequant + BF16 `mma.sync` consumer before committing to a rewrite.
- **Shapes [I]:** microbenchmark first; then K1 at **bs32 and bs256**, K2 at **bs1** to see the small-phase ramp.
- **Confirm [I thresholds]:** pure bulk read ≥4.0 TB/s at ≤2 CTAs/SM; exact-consumer result ≥3.6 TB/s or `t_both ≤1.15*max(t_mem,t_comp)`; bulk ≥1.15× faster than register with the same consumer; then ≥10% whole-K1 improvement on at least one of bs32/256 without an unchecked SASS explosion.
- **Refute/pivot [I]:** pure read <4.0, exact consumer <3.3, or no whole-K1 win means “TMA alone” is refuted; go to H2/H4 rather than adding more prefetch stages. The existing probe's `S1_GO/WEAK/NO_GO` definitions are at `bulkring_probe.py:24-29,334-372`.
- **~1 day implementation [I]:** one compact K1 variant for bs32/256: 1D bulk copies of the existing lossless layout, one producer warp, full/empty mbarriers, existing dequant+MMA consumers. Reuse it for K2 only after K1 wins.

### Test 2 — Dequant-once cooperative tile

- **Build/time [I]:** implement one K1 CTA-cooperative unit that keeps a dequantized weight fragment in registers (or transient BF16 SMEM) and loops over 32/64-token passes with shared x tiles. Use `mma.sync` first so the test isolates reuse; WGMMA `wait<1>` is a second A/B, not a prerequisite.
- **Shapes [I]:** **bs32 normal, bs128 normal + skewed, bs256 normal**; correctness also on duplicate routes and bs257.
- **Confirm [I thresholds]:** ≥15% K1 improvement at bs256 and ≥8% at bs32 or bs128, with no >5% increase in actual DRAM bytes and no spills/occupancy collapse. NCU should show less ALU/MIO issue work per useful weight byte and reduced repeated L1 activation traffic.
- **Refute/pivot [I]:** <5% whole-kernel gain means conversion was not the limiter or shared-memory/accumulator costs ate the reuse; test compact WGMMA once, then stop if still neutral.
- **~1 day implementation [I]:** K1 only, bs256 bucket, one token-pass width and one compact MMA path. Do not attempt a full Humming/CUTLASS port in the same day.

### Test 3 — Hot-expert cost-aware schedule

- **Build/time [I]:** instrument active-expert counts, token passes and per-CTA completion/tail behavior. Implement bucketed hot-first ordering plus cost-aware token-pass splitting; retain back-to-back passes for L2 reuse. Compare against the current striped persistent order with identical GEMM code.
- **Shapes [I]:** **bs32, bs128 normal and `dist=skewed`, bs256**, with nearby **bs33/257** as regression guards.
- **Confirm [I thresholds]:** ≥20% reduction in tail/CTA busy-time imbalance and ≥5% whole-shape gain at bs256 or ≥3% at bs32/128, with <1% nearby regression. Also verify that repeated weights actually hit L2 rather than merely making the queue look balanced.
- **Refute/pivot [I]:** if measured tail imbalance is <5% or queue/atomic/setup overhead exceeds the gain, keep the current scheduler; split-K is not a universal improvement.
- **~1 day implementation [I]:** modify only task construction/order over the existing 32-local-expert counts; no global device sort and no megakernel. Make queue reset/replay correctness part of the same change.

### Test 4 — Compact SASS with identical arithmetic

- **Build/time [I]:** A/B the same ring configuration with unrolled stages versus the compact runtime stage loop; include the incumbent 75 KB bs256 K1 and the fixed r8 compact candidate. Record SASS bytes, registers, spills and `stall_no_instruction`; use same-kernel versus other-kernel warm-up to expose cold instruction-fetch effects.
- **Shapes [I]:** **bs128 and bs256**, plus bs32 to detect accidental register/spill regressions.
- **Confirm [I thresholds]:** ≥3 µs or ≥2% whole-shape gain at bs256, zero new spills, and no nearby-shape loss. Smaller code without a timing win is still useful for compile time, but not evidence for the leader gap.
- **Refute/pivot [I]:** <1 µs gain and `no_instruction` stalls <5% deprioritize further instruction-diet work.
- **~1 day implementation [I]:** freeze only 2–4 winning variants per GEMM, remove unused feature branches at compile time, runtime-loop deep stages, and retain the r8 PDL-load fix.

### Test 5 — Finalize: BF16 `y`, clustered K3, or K2-SSQ + light K3

- **Build/time [I]:** compare three paths with identical K1 and K2 math/configuration: current FP32 `y`+K3; BF16 `y`+current K3; BF16 `y`+SGLang clustered/joint K3 if its import probe succeeds. Record the selected cluster; bs256's default cluster 1 has no four-expert joint path, so an explicit cluster 2/4 A/B is needed to test that mechanism there (subject to the PDL `M*cluster_size≤1024` guard). Time K3 alone and the whole graph with PDL on/off to distinguish span from exposed time. If the wrapper is awkward, test K2-produced z/SSQ + separate light K3 instead.
- **Shapes [I]:** all six because the A/B is cheap; prioritize **bs1/32/256**, and check bs128-skewed, bs257, near-zero rows and duplicate routes.
- **Confirm [I thresholds]:** >1 µs whole-shape improvement on at least three shapes, or >2% on bs1/bs32, while meeting global and per-row error bounds. BF16 `y` is acceptable only with the same numerical passes as every other candidate.
- **Refute/pivot [I]:** if isolated K3 improves but whole graph gains <0.5 µs, PDL already hid the relevant work; stop finalize tuning. Do not fall back to the measured last-arriver fusion.
- **~1 day implementation [I]:** BF16 `y`+existing K3 first, then the clustered wrapper or a four-slot joint reduction. Preserve BF16 norm-weight storage, duplicate-expert behavior and ordered dependent loads.

## 7. Recommended one-day decision path

1. **Baseline first [I]:** test the r8-fixed lean cp.async candidate, prove bs40 no longer falls back, and calibrate the replica against 36.85/131.19/169.32/94.22/281.84/378.40 µs within a few percent. Keep the BF16-norm incumbent as control and adopt r8 only if the paired whole-graph duel wins; a dependency fix is not itself a speed guarantee.
2. **Spend 10 minutes deciding H1 versus H2 [I]:** bulk-ring probe plus NCU on bs32/256. Long-scoreboard/low DRAM favors H1; high issue/MIO favors H2; high no-instruction favors H4. Mixed evidence is expected, so use the whole-kernel A/B as the final arbiter.
3. **One realistic day-one implementation [I]:** compact H1 K1 for bs32/256 with SASS discipline, then K2 if it clearly wins. If the probe is NO_GO, spend the day on H2's bs256 K1 instead. BF16 `y`+current K3 is the only small independent change worth carrying alongside.
4. **Defer [I]:** full WGMMA library ports, persistent single-kernel MoE, general lossless compression, and hot-scheduler polish until the main engine demonstrates a whole-graph win. Do not spend the day on FP16 conversion, MXFP4, L2-only W2 prefetch, or last-arriver combine.

## 8. Rule-feasibility assessment

**[V arithmetic + I conclusion] There is no impossibility case requiring a separate rule-bending explanation.** Scenario B reaches exactly 2.33× with useful rates of 3.18–4.04 TB/s after 3 µs overhead; Scenario C peaks at 3.81 TB/s at bs256. Both are below the measured 4.2–4.4 TB/s H200 streaming regime, leave positive overhead at 4.3 TB/s, and remain above every official floor. The public score alone provides no basis to accuse any team of caching, precision reduction, timing manipulation, or fixed-input exploitation.

**[V] Rule boundaries.** The hypotheses above keep NVFP4 codes/scales lossless, BF16 activations BF16, FP32 accumulation/normalization, fresh on-device routing, and graph-safe static execution. They do not cache input-derived data, replay outputs, move work outside timed calls, convert NVFP4 to MXFP4, store BF16 weights as FP32, or depend on a particular routing seed. Those are boundaries for the rental prototypes as well as for any final submission.
