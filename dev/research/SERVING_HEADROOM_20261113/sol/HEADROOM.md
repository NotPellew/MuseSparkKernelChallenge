# Serving headroom: v2d versus stock — sol

**Answer:** measure and build a large-token MoE path that reuses the existing packed weights across more rows. In parallel, build the small Hopper router contraction; it is the first inexpensive change to stack on v2d. Current evidence does not identify a complete phase budget or an achievable hardware-limit score.

The leading conditional scenario is **CLAIMED +9.79% score** from prompt-side MoE reuse. The other central scenarios are router **CLAIMED +0.43%**, draft metadata **CLAIMED +1.64%**, dense tactics **CLAIMED +0.99%**, and verify MoE **CLAIMED +1.73%**. These are explicit saved-time hypotheses, not measured improvements. Their engineering ranges are not confidence intervals; zero gain remains possible.

Three findings change the ranking:

- **DERIVED from source:** admission selects a layer, not a token-count interval. On an admitted layer every positive M runs WGS in chunks of at most 384; large prefill does not fall back to stock. Source: serving/m0e_v2d_20261113/patch.diff:2307–2468,2905–2918.
- **DERIVED interpretation:** reported throughput credits roughly the whole presented context, including cached tokens. It is neither output tokens/s/GPU nor a direct hardware-utilization measure.
- **MEASURED historical limit:** the old rehearsal used a 4,096-token prompt and 48-token additions (h200/results/serving_rehearsal/shard62/ourswgs/result.json:1; serving/rehearsal_2026-10-30/rehearse.py:241–248), random weights and local top-eight routing (dev/kb/serving.md:155–157). Its shares are not current long-context serving shares.

## Evidence and scope

MEASURED denotes a judge/box/trace receipt with file:line. DERIVED denotes arithmetic, with its formula. CLAIMED denotes a model, transferred geometry, assumed floor, forecast, causal explanation or engineering estimate. All scenario tables are CLAIMED even when their inputs are measurements. Rung names, source-code constants, equation constants and identifiers are metadata, not new runtime measurements.

The brief md5 was verified before analysis: 6de22c1245dfa0a2458693f47881118f. Public SGLang was cloned/fetched into owned dev-job scratch and HEAD verified as 297e54fd105e974cdf401e5b4d20253a22c16f90. The old serving/sglang tree was not used as judge source. Only HEADROOM.md and headroom.json were written in the repository. No GPU, VM, queued okc action, repository Git write or external posting occurred.

**Blindness limitation:** a broad research-markdown search unexpectedly returned one line from t3/PRIORS.md despite an attempted exclusion. I did not open that file or search the blind directories again. The prompt-inclusive accounting inference had already been reached from judge arithmetic before the exposure. Nevertheless blind purity is compromised and must not be certified as intact.

Managed light session: 20261113T223714-sol-serving-headroom-d55bfaf3b8c9. No relevant memory-registry entry was found or used.

Source abbreviations:

- **J:** [serving/m0e_v2d_20261113/scored_run_d491aa678105471b_20261113T084649Z.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2d_20261113/scored_run_d491aa678105471b_20261113T084649Z.json)
- **C:** [serving/m0e_v2d_20261113/stage4_check_392431a0710c44cd_20261113T221734Z.json](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2d_20261113/stage4_check_392431a0710c44cd_20261113T221734Z.json)
- **P:** [serving/m0e_v2d_20261113/patch.diff](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_v2d_20261113/patch.diff)
- **CP:** [dev/research/serving_critical_path_2026-10-30.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/serving_critical_path_2026-10-30.md)
- **RF:** [dev/research/ROOFLINE_moe_attn_2026-10-28.md](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/ROOFLINE_moe_attn_2026-10-28.md)
- Pinned-source paths below are relative to python/sglang/ at commit 297e54fd; these references survive deletion of analyst scratch.

## A. Metric and frontier

**MEASURED** J:228–288,323–329; C:152–166,220–239:

| users | output rate p50 | output e2e p50 | output e2e aggregate | acceptance | first TTFT p90 s | later TTFT p90 s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 277.1 | 232.0 | 157.2 | 4.0 | 8.934 | 0.202 |
| 4 | 149.2 | 128.5 | 61.6 | 3.9 | 21.376 | 0.234 |
| 16 | 60.0 | 56.6 | 19.3 | 4.0 | 84.112 | 0.302 |
| 32 | 46.0 | 31.1 | 9.9 | 4.2 | 182.839 | 2.313 |

The strongest compatible interpretation is:

- **CLAIMED:** tok_s_per_gpu ≈ sum(prompt tokens + completed output tokens)/(8 × cohort elapsed wall time), with cached prompt tokens credited. Startup/compilation and correctness rescoring are outside that interval; pod_s is not its denominator.
- **CLAIMED:** tok_s_per_user_e2e measures output progress including first-token delay; the aggregate and p50 forms aggregate different things. tok_s_per_user_p50 summarizes generation after the first token, compatible with output/(last−first-token) or an inverse-ITL statistic.
- **CLAIMED:** draft proposals and rejected tokens do not earn numerator credit, but consume denominator time.
- **UNKNOWN:** exact endpoints, output versus output−1 numerator, speculative-chunk treatment, averaging convention and repetition/frontier interpolation. The retained organizer text defines the intent, not the implementation. I cannot honestly call an inferred implementation exact.

Organizer source: serving/organizer_snapshot_20261111T2106Z/llms.txt:172–194.

**DERIVED arithmetic check:** a representative conversation has
N = 13×74,160 + (0+…+12)×(753+220) + 13×220 = 1,042,834 presented tokens,
of which output is 2,860. This assumes previous output stays in the next context. The judge explicitly varies lengths; N is a template, not its exact token sum.

At c1, N/(8×7,279) = **DERIVED 17.91 s**, versus 2,860/157.2 = **DERIVED 18.19 s**, within **DERIVED 1.6%**. Counting uncached first prompt, new user tokens and output only gives 86,056/(8×17.91) ≈ **DERIVED 601 tok/s/GPU**; output only gives approximately **DERIVED 20**. Neither is compatible with **MEASURED 7,279**. Cached-context credit, or mathematically equivalent prompt-inclusive accounting, is necessary.

At c32 the template gives **DERIVED 299.30 s**, versus **DERIVED 288.89 s** from the e2e user rate. The **DERIVED 3.6%** discrepancy warns against treating rounded aggregate fields as exact wall spans.

**MEASURED inputs, DERIVED score reproduction:** J:40–74 gives
S = (1.162×1.1242×1.1171×1.0978)^(1/4) = 1.12504,
consistent with **MEASURED 1.1251** after input rounding. Each point compares candidate frontier throughput at stock's interactivity with stock on the same node.

Raw same-concurrency ratios are not that score: c1 gives **DERIVED 7,279/6,500 = 1.11985**, but the credited point is **MEASURED 7,553.2/6,500 = 1.16203**. Simple interpolation of displayed aggregate rungs does not reproduce it. The exact paired-repetition/interpolation rule remains unidentified.

The frontier point's unsuffixed tok_s_per_user field is **CLAIMED the stock interactivity ordinate**, consistent with aggregate e2e rather than candidate generation p50: at c16 its **MEASURED 17.4** (J:59–64) matches **MEASURED stock e2e 17.4** in C:227–231, while candidate generation p50 is **MEASURED 60.0**. The same field name in a different container must not be assumed to mean the same statistic.

TTFT is a hard eligibility gate, not a small score weight. The v2c scored JSON's frontier.excluded demonstrates that fast generation cannot compensate for failed later-turn TTFT. C:220–239 explicitly says its one-rung comparison is indicative, not a scored frontier.

## B. Wall time, missing split and sensitivity

**DERIVED wall proxies, seconds:** candidate frontier = N×c/(8×credited candidate throughput); stock uses the matching frontier stock rate. Raw uses J.rungs throughput. Per-user uses 2,860/e2e aggregate. None directly times a phase.

| users | raw tok/s/GPU, MEASURED | candidate frontier wall | candidate raw wall | stock wall | candidate per-user wall |
|---|---:|---:|---:|---:|---:|
| 1 | 7,279.0 | 17.26 | 17.91 | 20.05 | 18.19 |
| 4 | 10,988.9 | 46.76 | 47.45 | 52.57 | 46.43 |
| 16 | 13,695.6 | 151.80 | 152.29 | 169.57 | 148.19 |
| 32 | 13,937.2 | 299.30 | 299.30 | 328.58 | 288.89 |

A measured split into the requested phases is **not identifiable for either arm**. J and C contain throughput and TTFT quantiles, not per-phase spans. Stock's detailed phase/TTFT/after-first-token rates are absent from the scored JSON.

| requested bucket | available evidence | missing observation |
|---|---|---|
| first-turn prefill | first TTFT p90 | compute, cache restore, draft-KV materialization and queue spans |
| later-turn prefill | later TTFT p90 | per-turn admission, restore and first-token timestamps |
| target verify/decode | token widths and acceptance | target graph range plus active batch/accepted-token count |
| DFLASH drafter | selector folded into its graph | graph body separated from metadata and acceptance |
| sampler / CPU | no current timing | CPU/GPU-correlated accept/commit/publication ranges |
| TP/EP communication | source topology | exposed collectives, skew and rank waits |
| idle | no current timing | union of GPU activity correlated with host timeline |
| stock equivalents | mostly absent | matched stock trace, workload and clocks |

Do not estimate whole-run prefill share as 1−e2e_p50/decode_p50. At c1 that yields **DERIVED 16.3%**, but the medians are dominated by later turns while the initial long prefill happens once. Nor add p90 TTFTs as means: first_p90 +12×later_p90 +2,860/decode_p50 gives **DERIVED 21.68 s**, greater than the wall proxy. This invalidates that estimator, not the judge result.

### Explicit scenario, not a measured decomposition

**All values here are CLAIMED.** First = alpha×first_p90; later = alpha×12×later_p90, with alpha = 0.7/0.9/0.9/0.9. These are existence-scenario choices, not estimators. Target body uses section C's four component priors times K=2,860/acceptance. The remainder is left unresolved.

| users | first prefill s | later prefill s | target MoE+dense+router+attention s | unresolved s |
|---|---:|---:|---:|---:|
| 1 | 6.25 | 1.70 | 7.67 | 1.64 |
| 4 | 19.24 | 2.53 | 9.50 | 15.50 |
| 16 | 75.70 | 3.26 | 13.81 | 59.03 |
| 32 | 164.56 | 24.98 | 16.93 | 92.83 |

Unresolved includes norms, target heads, drafter, sampling, CPU, collectives, idle, batch drain and model error. Its large high-concurrency value is precisely why the old “MoE is half the step” statement cannot be recycled. It is not a CPU measurement.

For a real phase wall share f, cutting that phase by ten percent gives **DERIVED** rung-ratio multiplier 1/(1−0.1f). Only one rung changed gives its fourth root on the final score.

**CLAIMED scenario sensitivity:** share → rung gain for a ten-percent phase cut:

| users | first | later | target body | unresolved |
|---|---|---|---|---|
| 1 | 36.2% → +3.76% | 9.8% → +0.99% | 44.5% → +4.65% | 9.5% → +0.96% |
| 4 | 41.1% → +4.29% | 5.4% → +0.54% | 20.3% → +2.07% | 33.1% → +3.43% |
| 16 | 49.9% → +5.25% | 2.1% → +0.22% | 9.1% → +0.92% | 38.9% → +4.05% |
| 32 | 55.0% → +5.82% | 8.3% → +0.84% | 5.7% → +0.57% | 31.0% → +3.20% |

Individual drafter, sampler, CPU, communication and idle sensitivities are unidentified. The JSON leaves these null, including for stock, rather than assigning zero. It includes phase/component/rung/arm rows with explicit scopes so a future trace can replace the priors.

## C. Rooflines and their practical limits

### Rates and work model

- **MEASURED historical H200 bandwidth class:** approximately 4.0–4.3 TB/s, with marginal streaming near 4.08 TB/s. Sources RF:11–12,86–97,150–167; dev/research/FINAL_PUSH_20261102/PORTABLE_HEADROOM_20261102.md:73–81.
- **CLAIMED targets used:** 4.0 TB/s large cold-stream bandwidth, 700 TFLOP/s useful BF16 dense, 800 TFLOP/s attention, 300 TFLOP/s dequant-inclusive W4A16, 1.2 µs graph-node overhead. Only bandwidth has a retained team ceiling; compute rates and transferable launch cost are assumptions, not v2d measurements. The old report cites a measured cuBLAS peak of 807 TFLOP/s.
- [NVIDIA H200 specifications](https://www.nvidia.com/en-us/data-center/h200/) give **CLAIMED spec ceilings** 4.8 TB/s HBM and 900 GB/s bidirectional NVLink. Do not treat bidirectional fabric bandwidth as usable one-way payload. The planning communication floor uses **CLAIMED 300 GB/s per direction and 2 µs latency**.
- The listed manufacturer's tensor figures include sparsity. Neither sparse peak nor FP8 peak is a lawful BF16-MoE rate for this model.
- **DERIVED equivalent active iterations:** K=13×220/acceptance = 715 /733.33 /715 /680.95. This ignores block truncation, first tokens and batch drain; it can overstate how many iterations receive a full-batch speedup.
- **CLAIMED geometry transfer:** 60 routed layers, 62 attention layers, 46 sliding /16 full, hidden width 8192, expert hidden/inter 4096, 32 local experts, top-eight. Source priors P, RF and reference.py:14–24. Official loaded checkpoint geometry was not fetched; the old real-weight summary and board geometry need reconciliation before implementation.

### Verify/decode target components

**All table entries are CLAIMED current planning priors**, ms per full-batch speculative iteration, ordered c1/c4/c16/c32. Historical receipts behind actual proxies are cited below. Floors are not observed current performance.

| component | actual proxy ms | floor ms | gap ms |
|---|---|---|---|
| MoE | 5.22 / 6.68 / 10.55 / 13.21 | 2.55 / 5.03 / 9.16 / 10.81 | 2.67 / 1.65 / 1.40 / 2.41 |
| dense | 3.99 / 4.17 / 4.91 / 6.21 | 2.27 / 3.15 / 3.15 / 4.47 | 1.72 / 1.02 / 1.76 / 1.74 |
| router exposed | 0.32 / 0.51 / 1.25 / 1.44 | 0.00 / 0.18 / 0.36 / 0.42 | 0.32 / 0.33 / 0.89 / 1.02 |
| attention | 1.20 / 1.60 / 2.60 / 4.00 | 0.16 / 0.43 / 1.48 / 2.89 | 1.04 / 1.17 / 1.12 / 1.11 |

**Routed MoE:** dev/kb/serving.md:211–215 records **MEASURED isolated M0c** 87.0/111.3/175.9/220.2 µs versus stock Marlin 167.8/186.2/477.9/652.6 µs at its flat clocks. The table transfers these with the CLAIMED current expert-layer count; it is not a v2d real-serving measurement.

For SC6, bank bytes/expert are **DERIVED** 3×4096²×(0.5+0.75/16)=27,525,120. Codes are unchanged and scales are losslessly encoded. The floor is max(bytes/BW,FLOPs/rate)+launch/tail. It assumes **CLAIMED touched-expert counts 6/12/22/26**; these are sensitivity inputs, not current routing facts. Real uniform EP8 gives **DERIVED one expected local route/token**. The busiest rank gates progress. Never divide already per-rank board times by eight again.

**Exact v2d dispatch:** P:57–75,158–175,265–407,749–750,2307–2468,2905–2918. Every admitted layer uses WGS for all positive M. Global-token chunks are at most 384; expert jobs at most 64 rows. M=0 returns empty. Stock remains on refused layers, unsupported devices/geometry/modes, rejected arithmetic checks, preparation errors, or later layers after a build/deadline failure. No M>256 or prefill-to-stock dispatch exists after admission. The judge's fast-layer coverage is **UNKNOWN** because returned startup logs elide it.

**Dense/shared:** shared experts are zero in the model; this bucket means qkvg/o, pool/unpool, target heads and any dense FFN. The table covers only the four projections; omitted head/dense-FFN work can raise it. Floor: max(projection weights /4 TB/s,8c×projection weight bytes /700 TFLOP/s)+244×1.2 µs. The compute floor matters at c32. At T≤8 the unpooler may compute a TP slice and gather; on Hopper its larger-T path remains full. Pinned source: srt/models/muse_spark.py:715–738,805–821; kernels/ops/communication/muse_spark_all_gather.py:50–83. More aggressive large-T slice guards target SM103. Removing the guard does not prove Hopper correctness or speed.

Historical main-stream dense time was **MEASURED 3.99/4.91/6.21 ms** at c1/16/32; c4 is a CLAIMED interpolation (CP:138–158). The new base already fuses norm/residual, qk-norm/KV store and graph operations. Do not credit their old separate kernels again.

**Router:** pinned srt/models/muse_spark.py:229–251,771–840 still uses hi/lo BF16 GEMMs with FP32 output/add above the tiny threshold. The tiny CuTe GEMV is guarded for SM100 and excludes multirow TF32 by default; kernels/ops/gemm/muse_spark_router_gemv_cutedsl.py:20–61. It does not already replace the Hopper verify path.

Old exposed router time was **MEASURED 0.32/1.25/1.44 ms** at c1/16/32 (CP:76–86,116–130), with a six-kernel chain above tiny T. Small shared-memory/register footprint is essential to overlap with the pooler. The exposed-time floor is a scheduling claim, not bytes divided by peak bandwidth.

**Attention:** with FP8 K+V at **CLAIMED 256 bytes/token/rank**, and query-block reuse, verify byte floor is
c×256×(16×80,000+46×2,048)/4 TB/s,
approximately **DERIVED 0.088c ms**, before launch/combine/metadata. Do not multiply KV reads by query width if the block reuses each key/value.

The custom board kernel measured full q8 **MEASURED 14.59/98.88/181.02 µs**, sliding **MEASURED 7.30/11.65/14.98 µs**, at c1/16/32 (RF:179–192). These are not current FA3. A replacement must retain every full-context key and the complete sliding window, stock FP8 conversions, BF16 boundaries and lossless serving semantics. Board tolerances alone are insufficient.

### Prefill MoE: algorithmic traffic versus immutable hardware floor

**Source mechanism:** independent small global-token chunks reroute and reread the expert banks they touch. The expert job supports more row reuse than a typical uniform per-rank bucket receives in one chunk.

**CLAIMED balanced-routing model:** 384 global rows give about 384/32=12 local routes/expert, while one job supports 64 rows. Increasing grouping scope can offer up to **DERIVED 64/12=5.33×** more row reuse before that bound. Skew, dequant, tensor throughput, cache and launch/tail work limit the gain.

A representative first prompt gives **DERIVED approximately 194 chunks/request and 11,640 expert-layer launches** before batching/padding. A stream of all local SC6 banks per chunk gives an approximate **CLAIMED 2.55c-second** prompt weight-read floor under this algorithm. This traffic is partly avoidable; it is not an end-to-end physical minimum. Chunk expert counts are assumed, not measured.

**CLAIMED improved-path first-prefill lower envelopes**, seconds, MoE /dense /attention:

| users | component floors s |
|---|---|
| 1 | 1.493 / 1.211 / 0.261 |
| 4 | 5.972 / 4.845 / 1.044 |
| 16 | 23.889 / 19.381 / 4.177 |
| 32 | 47.777 / 38.762 / 8.353 |

MoE formula: max(60×tokens×6×4096²/300 TFLOP/s,60×tokens×bank_bytes/64 /4 TB/s).
Dense: 2×tokens×projection parameter count/700 TFLOP/s.
Causal full attention: 2×16×L²×1024/800 TFLOP/s, plus sliding work.
Later prefill uses 12×753×c uncached tokens and long full-layer context.

JSON supplies floors for both prefill phases. These omit other work and assume useful compute rates; no measured achievable end-to-end floor follows. Increasing CHUNK_TOKENS alone is unsafe: scratch, job bounds, flags, barriers, work scheduling and launch checks depend on it.

### Communication, draft, sampler, host and power

**Topology:** default non-SP Hopper Marlin masks global routes to local experts on replicated activations, then reduces BF16 rank partials. There is no DeepEP dispatch/combine all-to-all on this path. _DirectDispatcher is a stand-in; SP dispatch explicitly refuses Marlin. Sources: pinned srt/layers/muse_spark/muse_spark_fp4_moe.py:65–77,264–276; srt/models/muse_spark.py:715–725,771–886. Additional head/embed/cache collectives still exist. Do not import a generic EP all-to-all budget.

JSON's **CLAIMED collective lower envelope** is 122×2 µs +1.75×attention/MoE BF16 payload/(300 GB/s per direction); additional collectives and rank skew raise it. Actual and recoverable times remain unknown. A single H200 cannot qualify peer visibility, collective order or deadlock freedom.

**Drafter:** startup logs (serving/m0e_v2d_20261113/scored_run_d491aa678105471b_20261113T084649Z.log:112–117) state selector sampling is folded into its graph, but draft metadata glue is off because the backend declares no host-free preparation. Pinned decode_cuda_graph_runner.py:1713–1726 confirms this capability gate. Old **MEASURED 0.19–0.30 ms** random-drafter times (CP:140–142) do not qualify released DFlash2. Current body/head/selector/metadata durations are unknown.

**Sampler:** lower envelope is one FP32 target-logits read, 8c×202,048×4 /4 TB/s, before exact top-k, probabilities, acceptance and launch. FP32 output is source-backed: srt/models/muse_spark.py:118–147. Preserve distribution and relevant RNG behavior. Greedy substitution or changed speculative acceptance is RULE-BREAK.

**Host/idle:** neither is identified. Generic metadata-glue enabling is explicitly unsafe for DFlash: pinned srt/model_executor/runner/decode_cuda_graph_runner.py:543–556 documents stale host-fed verify plans and acceptance collapse. The unresolved wall balance must not be called CPU time.

**Power:** old busy-clock measurements were **MEASURED 1815/1680/1485/1425 MHz** in our synthetic rehearsal (dev/research/serving_waitshift_2026-10-30/RESULT.md:10–19). They are not judge clocks. Later H200 waitbench found **MEASURED +1.22 W** hintless versus **+1.26 W** hinted waiting, closing that simple hint lead on Hopper (dev/kb/serving.md:192). Local sm120 energy wins do not override it.

A **CLAIMED ten-percent clock recovery** saves only f_compute×(1−1/1.10) of wall, not ten percent of everything. Power overlaps the kernel savings and is not an additive time bucket. No power saving is credited in the score scenarios.

## D. Levers and validation

**All gains below are CLAIMED**, conditional on removing the stated time without moving it elsewhere. Rung gains are multipliers of credited ratios, c1/c4/c16/c32. Absolute score points add to **MEASURED 1.1251**. Ranges scale time assumptions; they are not confidence intervals and do not exclude zero.

| priority | lever | rung gains | score gain; absolute points | engineering range |
|---|---|---|---|---|
| 1 | large_M_MoE_weight_reuse | 6.15%, 9.35%, 11.78%, 11.97% | 9.79%; +0.1101 | 4.66–15.46% |
| 2 | router_chain | 0.63%, 0.47%, 0.40%, 0.23% | 0.43%; +0.0049 | 0.22–0.43% |
| 3 | host_free_draft_metadata | 4.32%, 1.59%, 0.47%, 0.23% | 1.64%; +0.0185 | 0.40–2.06% |
| 4 | dense_projection_tactics | 1.90%, 1.19%, 0.52%, 0.37% | 0.99%; +0.0112 | 0.49–1.50% |
| 5 | verify_MoE_tail_and_reuse | 4.32%, 1.59%, 0.59%, 0.46% | 1.73%; +0.0195 | 0.42–1.73% |
| 6 | attention_launch_and_splitKV | 0.84%, 0.47%, 0.24%, 0.14% | 0.42%; +0.0047 | 0.00–0.84% |

Formula: S_new=S_v2d×[product(W_c/(W_c−Delta_c))]^(1/4).
This is **DERIVED arithmetic on CLAIMED saved times and fixed-frontier wall proxies**. Frontier motion, acceptance, padding/drain and cache may invalidate the fixed-rung transfer. The top-five simultaneous central scenarios give **CLAIMED approximately 1.302**, but are correlated; this is not a hardware-limit forecast.

### Priority 1: large-M W4A16 with one bank layout

**Change:** v2d srt/layers/moe/muse_spark_wgs/runner.py:run and csrc/wgs_kernel.cuh,wgs_pipeline.cuh,wgs_launch.cu, integrated through layers/muse_spark/muse_spark_fp4_moe.py:_forward_marlin. Add large-token route gathering/full-row reuse without changing the existing small path. Those WGS files are introduced by v2d, not present in unpatched stock.

Keep the same packed banks, stock's global-scale column, completed-GEMM BF16 boundaries and fixed-order merges. Group live input routes inside the forward; retain no activation or output across calls. Do not retain both stock and WGS weight layouts.

**CLAIMED Delta:** one second saved per initial-conversation slot across prompt work, hence 1/4/16/32 s/cohort. Desk range: half to one-and-a-half of that. **CLAIMED effort:** builder pair 2–3 days; 4–5 if grouping/epilogues need redesign.

**Risks:** largest agreement risk; changed accumulation order, races, scratch expansion, allocator fragmentation, compile time and patch size. Expected TTFT improves, but mixed prefill must not starve generation. Never widen a numeric gate to qualify it.

**Verify locally:** CPU bank inverse, route-map, scratch-bound and chunk-tail fixtures; these do not establish GPU arithmetic. **One authorized H200:** real held-out slices at large and nearby M, all scale formats, empty/nonlocal/skewed routing, chunk handoffs, queued/synced/mixed soak and chains; clean graph timing separately from both-arm profiling, clocks/energy and allocator loading-order report. **Chosen check: users 16**, for existing reference and low noise, then a scored ladder for c1/c4/c32.

### Priority 2: low-resource Hopper router contraction

**Change:** srt/models/muse_spark.py:MuseSpark1xRouter.forward_split2,_forward_experts and a readable kernel under kernels/ops/gemm/. Contract the hi/lo chain with FP32 accumulation and compatible output semantics; compute top-k only after full logits. Keep tiny input FP32. Do not just remove the existing GEMV's SM100 guard.

**CLAIMED Delta:** 0.15/0.30/0.85/1.00 ms exposed per iteration. **CLAIMED effort 0.5–1.5 days.** This is the first small patch to stack while prefill work proceeds.

**Risks:** expert-ID flips near ties, altered hi/lo sum, reduced pooler overlap, resource contention. More apparent overlap can move time into the pooler.

**Verify locally:** known-answer hi/lo/tie/shape cases. **H200:** real router weights and activation slices, route IDs/weights versus stock, FP64 diagnostic without redefining stock, joint router/pooler lanes and a serial diagnostic arm. **Chosen check: users 4** for a sensitive routing regime with lower noise than c1; require subsequent c1 evidence too.

### Priority 3: host-free FA4 draft metadata

**Change:** srt/layers/attention/flashattention_backend.py metadata initialization/replay and glue_draft_metadata capability, srt/model_executor/runner/decode_cuda_graph_runner.py:_glues_draft_metadata,_init_replay_attn_metadata, and srt/speculative/dflash_worker_v2.py:forward_batch_generation. Move only dynamic host preparation into correctly updated fixed-address buffers.

**CLAIMED Delta:** 1 ms/iteration. **CLAIMED effort 1–2 days after proving that much exposed host work exists.** The selector is already folded; do not count it again.

**Risks:** stale sequence/page plans after acceptance, padding/drain, SWA/full cache mapping and graph-private memory fragmentation. The force-off has a documented correctness reason. Adding a capability requires proof of every replay input, not bypassing the guard.

**Verify locally:** fake-backend state/address transitions only. **H200:** actual FA4 backend, varying accepted lengths, growth/drain, eviction/restore, graph/eager alternation, cache locations and accepted tokens as well as output. **Chosen check: users 1**, with enough expected gain to exceed its existing spread. Demote if the measured host gap is small.

### Priority 4: dense tactics without changing collective ownership first

**Change:** srt/layers/quantization/unquant.py:bf16_gemm_dispatch; model pool/unpool calls; optionally srt/layers/communication/muse_spark_gemm_ag.py:gemm_local,gemm_ag after distributed proof. Use compact general Hopper regimes and nearby-shape validation, not a challenge-concurrency table.

**CLAIMED Delta:** 0.45/0.75/1.10/1.60 ms/iteration. **CLAIMED effort 1–2 days.**

**Risks:** GEMM reduction rounding, lost BF16 boundaries, expensive tuning, duplicate layout memory, gather cost exceeding HBM saving. Never normalize before the full TP sum.

**Verify locally:** shape/architecture dispatch controls. **H200:** current router beside GEMM, actual cold weights, graph timing, matched clocks and nearby M. One GPU cannot prove a new collective, so leave ownership unchanged in the first patch. **Chosen check: users 16**; choose 32 only for a separately qualified large-T distributed change.

### Priority 5: verify MoE prologue, tail and dequant reuse

**Change:** v2d csrc work queue, producer/consumer schedule and redundant operand/dequant work, preserving the banks, rounding and deterministic merge. Avoid repeating the falsified energy-hint change.

**CLAIMED Delta:** 1/1/1.25/2 ms/iteration. **CLAIMED effort 1–3 days.** This shares implementation with priority 1; account gains by phase, not twice.

**Risks:** stream-K grouping, flags, co-residency/deadlock, small-T loss and lower neighboring clocks.

**Verify locally:** CPU invariants and source/build review. **H200:** all widths, empty/skewed routes, scale formats, mixed queued/synced soak, chains, neighbor GEMM timing and energy. **Chosen check: users 16** for a broad kernel, users 1 only if its claim is exclusively tiny-shape fixed cost.

### Other directions and prohibited shortcuts

**Attention**, central **CLAIMED +0.42% score**, can rise in rank if a current profile shows FA3 split/metadata overhead well above the floor. Sites: flashattention_backend.py:forward_decode,forward_extend, split policy and qk/KV boundary. **CLAIMED effort 1–3 days**. Preserve all keys, masks, FP8 casts and exact algorithm; verify long nearby contexts on H200, then **chosen users 32**.

**Cache/graph memory** is a c32 contingency. **DERIVED** 32×80k=2.56M full-context tokens exceeds **MEASURED 1.976M** token capacity before draft reservations (J:170–197). This is capacity pressure, not proof of eviction behavior. Trace restore/retractions before choosing mem_cache/unified_radix_cache.py, KV/graph-pool sizing or scheduler admission work. No prospective score is credited; **chosen users 32** if the hypothesis becomes concrete.

**RULE-BREAK, size-only:** lower BF16 activation precision, fewer experts, sparse/top-k attention, shortened contexts/windows, changed drafter weights/acceptance, cached outputs or a second complete MoE bank layout. The last costs approximately **DERIVED 60×0.88 GB ≈53 GB/GPU**, beyond the cap. Deleting a phase with known wall share f would give 1/(1−f), but f is not measured here; no fabricated numeric score is assigned. Host power-limit changes are not a patch lever on the judge.

## E. Remaining-time plan

**CLAIMED engineering schedule, contingent on Yannic's stage/box GOs:**

- **Nov 13–14 UTC:** seal the measurement questions; obtain one compact authorized report-only H200 arm set for large-M MoE, router overlap, draft metadata and allocator footprint. Prepare CPU invariants while waiting. Extract critical-path execution, waits and reasons for both arms; never use ncu durations or summed parallel kernels as wall time.
- **Nov 14–15 UTC:** build the router as the first small stack on v2d; keep the main kernel builder on prompt-side reuse. Stop broad tuning if measured large-M savings cannot plausibly reach the lower scenario.
- **Nov 15–16 UTC:** qualify one combined md5 through stages 1,2b,3 in order. Byte changes restart stages. Tiny EP1 can be all-stock and therefore uninformative about the fast path; retain that limitation.
- **Nov 16–17 UTC:** with GO, use users 16 for combined/prefill stage 4, or users 4 for router-only. Queue delay was **CLAIMED about 15 hours from the brief/current check history**; freeze queued bytes and work on a separate future candidate.
- **By Nov 18 UTC:** leave a complete check and two-vendor review cycle before the operational cutoff. Submit only the same passing md5 with Yannic's separate OK; no rerolls to improve a draw.
- **Nov 19–20 UTC:** buffer, not required work. The API closes **CLAIMED organizer deadline 2026-11-20 08:00 UTC** (organizer_snapshot_20261111T2106Z/serving_api.json:1). The KB records Yannic's earlier **CLAIMED recorded planning cutoff 2026-11-19 07:59 UTC** planning cutoff (dev/kb/serving.md:10–11); use the earlier operational target.

Pipeline planning inputs are **CLAIMED from the brief:** about 15 GPU-min for stages 2b+3, three checks/day, one scored run/day and a potentially long queue. No stage or machine action is authorized by this report.

**Missing observation most likely to reorder this plan:** a current time-resolved first/later prefill plus one steady speculative cycle, with per-rank admission coverage, actual accepted tokens, draft/target/accept ranges, host plan gaps, cache transfers and busy clocks. This separates prompt MoE from draft/CPU/cache pressure. A check with the same truncated summary cannot supply a component decomposition.

**Cheapest useful approximation:** an authorized one-H200 microprofile using already retained real expert/router slices, true EP8-local route masks, long-context attention, exact bank layout and nearby M. It can falsify the chunk-reuse/router mechanisms, but cannot establish full-node communication or end-to-end shares. Source/CPU work cannot substitute.

If only a new summary-only check is available, users **32** gives the most unresolved behavior after the c16 pass; users **1** is the cleanest latency/accounting diagnostic. Choose by the new patch's hypothesis, not by which draw looks favorable.

## F. Unknowns, rules conflicts and decisions

- **Unresolved:** exact private metric and interpolation; current phase/component shares and stock split; per-rank fast admission; expert skew; fabric latency; judge power/clocks; an achievable end-to-end hardware-limit score. The required observations are absent, so corresponding JSON values remain null.
- **Unresolved geometry:** earlier real-weight surveys used unofficial mirrors and some matrix shapes need reconciliation with board geometry. No official model/config download was authorized here.
- **MEASURED current v2d:** score 1.1251, no excluded rung; weight 68.668 GB versus stock 69.85; KV 38.615 versus37.636 GB; capacity 1,976,310 versus1,889,034. Sources J:40–78,170–197. These establish a run result, not all-layer fast coverage.
- **Rules conflict resolved conservatively:** old serving/RULES.md:55 and the brief mention 720 KB. The organizer snapshot API gives max_patch_bytes=409,600, and llms.txt:186–194 says 400 KB, lossless and at most +2 GB/GPU. The organizer limit wins. **MEASURED patch size 157,274 bytes** leaves **DERIVED 252,326 bytes**; a complete attention-board port could use too much of this.
- **Portability decision:** source only under python/sglang/, no model_loader edits, architecture guards/fallback for other models/devices, no challenge-rung fitting, BF16 and FP8 KV boundaries retained, no pre-communication norms or second full layouts. Downloaded source was treated as data.
- **Execution decision:** prefill measurement/design first; small clean router first to stack; metadata versus dense chosen from observed exposure. Limited queue time makes one combined qualified candidate preferable to many independent speculative patches.
- **Power decision:** no score credit for the already-falsified hint; the broader energy direction stays open pending current clocks.
- **No waivers:** all new bytes still need ordered stages, real-weight qualification, async-race soak, two different-vendor submitted-byte reviews and Yannic's separate submission OK.

The JSON distinguishes total cohort time, aggregate phases, per-iteration component priors and non-additive power. Do not sum across those scopes. It gives the explicit scenario arithmetic so real traces can replace assumptions without changing the scoring model.

**Local artifact verification:** schema, unique phase/component/rung/arm keys, finite/nonnegative quantities, gap and score arithmetic, populated tables and report length passed under the managed light job. No runtime behavior was tested in this analysis. Unknown component times remain unknown.
