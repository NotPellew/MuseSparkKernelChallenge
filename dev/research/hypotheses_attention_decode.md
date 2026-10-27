1. **Verified live board:** 438 ranked teams; leader 2.7257×, median 1.4067×, six teams ≥2.37×; the earlier 2.37× leader snapshot is stale.
2. **Verified score arithmetic:** our 1.5622× table implies 3,772.30/2,414.73 µs SGLang/ours per geometric-mean step; 2.37× needs ≈1,591.69 µs, 34.1% less time.
3. **Verified bound:** with our sliding times unchanged, even all full layers exactly at their theoretical floors gives only 2.33895×; some sliding improvement is mandatory.
4. **Inferred credible 2.37× envelope:** sliding ≈6.1/9.1/11.1 decode and 7.1/10.1/12.1 verify µs at B1/16/32; full-verify ≈16.2/111.3/207.3 µs.
5. **Inferred implication:** keeping full layers at our times requires sliding at floor + only 1.71 µs; that extreme is unsupported, so a credible entry must also fix full-verify.
6. **Best near-term hypothesis:** the existing compact one-launch SL kernel, early page/KV issue, small SASS, and tuned clusters can remove the 46×-weighted sliding latency; H200 performance is still unmeasured.
7. **Best architectural hypothesis:** two independent M=64 WGMMA consumer warpgroups plus a 128-byte cp.async producer can make full-verify memory-bound; FP8 PV is an ablation inside this design.
8. **Lower-value levers:** DSMEM combine and small-SASS work overlap the sliding program; PDL/node elimination is useful but incremental; full-decode B16/B32 is already near its measured gather ceiling.
9. **Integrity:** no score shown requires rule bending; an above-floor example reaches 2.741×; every proposal attends every key, keeps KV FP8, uses Q ≥E4M3, and recomputes fresh inputs.
10. **H200 order:** test SL, a minimal dual-WGMMA verify prototype, SASS/RoPE ablations, DSMEM versus global combine, then PDL/graph scheduling; freeze only after fresh-input graph correctness passes.

# Hypotheses for top scores on `muse_attention_decode`

## 0. Scope, notation, and evidence boundary

**[V]** This is a read-only reverse-engineering study for team NotPellew. No `okc check` or `okc submit` was run. The only leaderboard/job queries were read-only. No H200 timing was performed for this report. Public sources downloaded for this study are under `/tmp/notpellew_attention_hypotheses_20261024` and were only read.

**[V]** Evidence labels used below:

- **[V]** = verified in a cited repository file, measured run, public source, or exact arithmetic from stated inputs.
- **[I]** = inferred mechanism, performance estimate, interpretation, or proposed design. Every target time and expected gain is **[I]**, including when its resulting score is calculated exactly.

**[V]** Shape abbreviations: `SD`/`FD` = sliding/full decode (`L=1`), `SV`/`FV` = sliding/full verify (`L=8`), followed by batch. The six loads are `D1,D16,D32,V1,V16,V32`.

**[V]** Primary local evidence:

- `problems/attention_decode/TASK.md`: shapes, weights, floors, timing, and rules.
- `problems/attention_decode/reference.py`: exact math, distributions, correctness bounds, and speed-of-light formula.
- `problems/attention_decode/baseline.py`: SGLang sequence and FP8 query/cache behavior.
- `problems/attention_decode/profiles/cand_r2a_frozen.8eb3f8034dbb426f.txt`: our 1.5622037635× check and per-shape/profile data.
- `problems/attention_decode/NOTES.md`, `PLAN.md`, and `cand_r2a_frozen.py`: prior measurements and current kernel organization.
- `dev/h200_lab/RESULTS.md`: graph/PDL, cold-memory, and instruction-fetch measurements; judge hardware counters are unavailable.
- `dev/research/attention_opus.md`, `attention_kimi.md`: prior source review and projections.

## 1. What the score says

### 1.1 Exact scoring equation and our measured starting point

**[V]** For load `i`, with sliding and full times `(s_i,f_i)` in microseconds, and SGLang times `(S^s_i,S^f_i)`:

```text
ours_i   = 46*s_i + 16*f_i
sglang_i = 46*S^s_i + 16*S^f_i
score    = exp((1/6) * Σ_i log(sglang_i / ours_i))
         = geomean(sglang_i) / geomean(ours_i)
```

**[V]** The measured per-shape table is:

| load | SGLang sliding | our sliding | sliding floor | SGLang full | our full | full floor |
|---|---:|---:|---:|---:|---:|---:|
| D1 | 20.42 | 10.15 | 0.11 | 31.58 | 19.15 | 4.27 |
| D16 | 26.85 | 14.72 | 1.65 | 200.90 | 95.04 | 63.18 |
| D32 | 31.65 | 17.88 | 3.29 | 383.39 | 186.34 | 126.35 |
| V1 | 22.91 | 18.95 | 0.12 | 36.24 | 30.15 | 4.28 |
| V16 | 29.25 | 24.38 | 1.86 | 204.94 | 160.81 | 63.39 |
| V32 | 34.69 | 30.06 | 3.72 | 388.88 | 296.70 | 126.78 |

**[V]** Applying the 46:16 weights gives:

| load | SGLang load µs | our load µs | our load speedup | load budget if every load were exactly 2.37× |
|---|---:|---:|---:|---:|
| D1 | 1,444.60 | 773.30 | 1.8681 | 609.54 |
| D16 | 4,449.50 | 2,197.76 | 2.0246 | 1,877.43 |
| D32 | 7,590.14 | 3,803.92 | 1.9953 | 3,202.59 |
| V1 | 1,633.70 | 1,354.10 | 1.2065 | 689.33 |
| V16 | 4,624.54 | 3,694.44 | 1.2518 | 1,951.28 |
| V32 | 7,817.82 | 6,129.96 | 1.2753 | 3,298.66 |

**[V]** Example D1 arithmetic:

```text
SGLang_D1 = 46*20.42 + 16*31.58 = 939.32 + 505.28 = 1,444.60 µs
ours_D1   = 46*10.15 + 16*19.15 = 466.90 + 306.40 =   773.30 µs
speedup   = 1,444.60 / 773.30 = 1.8681×
```

**[V]** The displayed per-shape numbers reproduce `1.5621992×`. Their geometric-mean step times are 3,772.2968 µs for SGLang and 2,414.7348 µs for us, so a 2.37× table-consistent target is:

```text
geomean(target loads) = 3,772.2968 / 2.37 = 1,591.6864 µs
required time reduction = 1 - 1.5621992/2.37 = 34.084%
```

**[V]** The run header instead reports `score_us=2410.889`, and the board's SGLang value is 3,766.3 µs; using that board aggregate gives 1,589.16 µs at 2.37×. The 0.16% aggregate difference is visible in the published data. Scenario calculations below use the per-shape table consistently and do not mix the two aggregates.

**[I]** The last column in the load table is only a normalization aid. A 2.37× entry need not have the same speedup on every load; only the product/geometric mean is constrained.

### 1.2 Where one microsecond matters

**[V]** At the current point, the local approximation to geometric-mean percentage gain from saving 1 µs is `100 * weight / ours_load / 6`:

| load | sliding: approximate score gain per µs | full: approximate score gain per µs |
|---|---:|---:|
| D1 | **0.9914%** | 0.3448% |
| D16 | 0.3488% | 0.1213% |
| D32 | 0.2015% | 0.0701% |
| V1 | **0.5662%** | 0.1969% |
| V16 | 0.2075% | 0.0722% |
| V32 | 0.1251% | 0.0435% |

**[I]** This explains why a few microseconds on SD1/SV1 can be worth as much as tens of microseconds on FV32. It does not make FV16/FV32 optional: our verify loads are too slow for small-shape work alone to be a comfortable route to 2.37×.

### 1.3 Live leaderboard: distribution, attempts, and times

**[V]** Read-only query: `~/.okc/bin/okc leaderboard muse_attention_decode --json`, run for this report on 2026-10-24. The board has moved beyond the earlier “leader ≈2.37, median ≈1.38” snapshot.

| metric | value |
|---|---:|
| ranked teams | 438 |
| leader | pjmullin3, **2.7257×**, job `056cc1a8b9b74fba` |
| second / third | 2.4608× / 2.4297× |
| teams ≥2.37 / ≥2.30 / ≥2.20 / ≥2.10 / ≥2.00 | 6 / 9 / 15 / 22 / 36 |
| 10th / 25th / 50th / 75th / 90th / 95th percentile speedup | 1.1346 / 1.2383 / **1.4067** / 1.6391 / 1.9349 / 2.0880 |
| NotPellew scored row | 1.4733×, rank 177 |
| all-row attempts: median / mean / maximum | 3 / 4.07 / 20 |
| top-10 attempts: median / mean | 11 / 8.8 |

**[V]** The leading rows and their submission timestamps (UTC) are:

| rank | team | speedup | attempts | submitted at |
|---:|---|---:|---:|---|
| 1 | pjmullin3 | 2.7257 | 1 | 2026-10-23 20:14:10 |
| 2 | yousefarifalarif | 2.4608 | 12 | 2026-10-24 03:30:57 |
| 3 | accountforgoofystuff | 2.4297 | 13 | 2026-10-24 03:01:05 |
| 4 | zywang-hust | 2.4115 | 4 | 2026-10-24 05:22:18 |
| 5 | Lurrobert | 2.3991 | 15 | 2026-10-24 03:01:12 |
| 6 | saaivignesh20 | 2.3908 | 10 | 2026-10-23 22:01:50 |
| 7 | colinlikescode | 2.3659 | 14 | 2026-10-23 03:09:10 |
| 8 | schrepa | 2.3648 | 3 | 2026-10-24 02:27:30 |
| 9 | abhishekgahlot2 | 2.3169 | 13 | 2026-10-24 00:24:30 |
| 10 | tie-pilot-qxw | 2.2410 | 3 | 2026-10-23 22:00:44 |
| 14 | nl-alonso | 2.2141 | 1 | 2026-10-23 18:10:00 |

**[V]** Fifteen of the current top 20 rows were submitted on Oct 24; the rest were submitted across Oct 23. The leader is 0.2649× above second place, and is one of two one-attempt entries in the shown top-14 subset.

**[I]** The broad distribution and generally higher attempt counts near the top are consistent with iterative kernel engineering, but attempts and timestamps do not identify a technique or establish misconduct. The one-attempt leader is an outlier to investigate through performance reasoning, not an integrity conclusion.

## 2. Three reverse-engineered 2.37× scenarios

### 2.1 Scenario A — balanced, physically motivated mixed optimization

**[I]** This is a target envelope, not a claim about any team's actual table. It combines compact sliding kernels, a custom verify pipeline, modest full-decode improvement, and lower B1 full latency.

| shape | our µs | Scenario-A target µs | required saving µs |
|---|---:|---:|---:|
| SD1 | 10.15 | **6.07** | 4.08 |
| FD1 | 19.15 | **13.15** | 6.00 |
| SD16 | 14.72 | **9.10** | 5.62 |
| FD16 | 95.04 | **93.04** | 2.00 |
| SD32 | 17.88 | **11.12** | 6.76 |
| FD32 | 186.34 | **182.04** | 4.30 |
| SV1 | 18.95 | **7.08** | 11.87 |
| FV1 | 30.15 | **16.18** | 13.97 |
| SV16 | 24.38 | **10.11** | 14.27 |
| FV16 | 160.81 | **111.25** | 49.56 |
| SV32 | 30.06 | **12.14** | 17.92 |
| FV32 | 296.70 | **207.32** | 89.38 |

**[V]** D1 in this scenario is:

```text
ours_D1 = 46*6.07 + 16*13.15 = 279.22 + 210.40 = 489.62 µs
speedup = 1,444.60 / 489.62 = 2.9505×
```

**[V]** The six load results from the rounded targets are:

| load | target load µs | load speedup |
|---|---:|---:|
| D1 | 489.62 | 2.9505 |
| D16 | 1,907.24 | 2.3330 |
| D32 | 3,424.16 | 2.2166 |
| V1 | 584.56 | 2.7948 |
| V16 | 2,245.06 | 2.0600 |
| V32 | 3,875.56 | 2.0172 |

```text
score = (2.9505 * 2.3330 * 2.2166 * 2.7948 * 2.0600 * 2.0172)^(1/6)
      ≈ 2.36994×
```

**[V]** The full-verify targets imply effective KV throughputs, including all kernel overheads, of:

```text
FV16: 327.68 MB / 111.25 µs = 2.9455 TB/s
FV32: 655.36 MB / 207.32 µs = 3.1611 TB/s
```

**[V]** Our measured random 128-byte-row gather ceiling is 3.74 TB/s. At that ceiling, the same approximate mean-context KV volumes take 87.61 µs and 175.23 µs. Thus the targets leave about 23.6 µs and 32.1 µs, respectively, for imperfect overlap, attention math, and epilogue.

**[I]** This is the most plausible of the three scenarios because it does not require times below the measured gather ceiling, and it assigns only small additional gains to FD16/FD32, which are already efficient. The aggressive requirements are all six sliding shapes, B1 full, and full-verify overlap.

### 2.2 Scenario B — every full layer at its theoretical floor

**[I]** This is deliberately an extreme bound, not an implementable forecast. First keep our sliding times and set every full time to the TASK floor.

**[V]** The result is:

```text
G(full=floor, sliding=ours) = 2.3389458×   < 2.37×
```

**[V]** Therefore even this idealized full-layer miracle does not reach 2.37× without some sliding improvement.

**[V]** Now scale all six of our sliding times by a common factor `c` and solve:

```text
G(c) = geomean_i [ sglang_i / (46*c*our_sliding_i + 16*full_floor_i) ] = 2.37
c = 0.97704205
```

**[V]** The required scenario-B table is:

| load | sliding target µs | full target µs | resulting load speedup |
|---|---:|---:|---:|
| D1 | 9.92 | 4.27 | 2.7542 |
| D16 | 14.38 | 63.18 | 2.6605 |
| D32 | 17.47 | 126.35 | 2.6866 |
| V1 | 18.51 | 4.28 | 1.7754 |
| V16 | 23.82 | 63.39 | 2.1918 |
| V32 | 29.37 | 126.78 | 2.3133 |

**[I]** The exact floors assume 4.8 TB/s or 989 TFLOP/s and omit practical random-gather, dependency, and launch losses. This scenario's value is the proof it supplies: **at least one sliding shape must improve for any 2.37× entry built from our measured baseline.** It is not evidence that 2.3% sliding improvement is enough in practice.

### 2.3 Scenario C — full layers unchanged; sliding at floor plus a common overhead

**[I]** This is the opposite extreme: retain every one of our full-layer times, and let each sliding time be `floor_i + h`.

**[V]** Solving

```text
G(h) = geomean_i [ sglang_i / (46*(sliding_floor_i+h) + 16*our_full_i) ] = 2.37
h = 1.7092076 µs
```

**[V]** The resulting table is:

| load | sliding floor + h = target µs | full µs (unchanged) | resulting load speedup |
|---|---:|---:|---:|
| D1 | 0.11 + 1.709 = **1.819** | 19.15 | 3.7033 |
| D16 | 1.65 + 1.709 = **3.359** | 95.04 | 2.6562 |
| D32 | 3.29 + 1.709 = **4.999** | 186.34 | 2.3635 |
| V1 | 0.12 + 1.709 = **1.829** | 30.15 | 2.8836 |
| V16 | 1.86 + 1.709 = **3.569** | 160.81 | 1.6895 |
| V32 | 3.72 + 1.709 = **5.429** | 296.70 | 1.5645 |

**[V]** Setting sliding exactly to its floors, with full unchanged, would give 2.57268×; setting every shape to its floor gives 6.72971×. These are arithmetic bounds, not expected kernels.

**[I]** A 1.8 µs B1 sliding call would need cold length/page-table/KV dependencies, Q/K norm, RoPE, FP8 cache writes, attention, reduction, and RMSNorm-gate in one extremely short chain. We have no measurement supporting that yet. Scenario C is therefore useful as a bound, but not a credible plan; it shows why dismissing full-verify work would force an extraordinary sliding result.

### 2.4 Which shapes “must” improve?

**[V]** There is no unique per-shape requirement because loads can trade off in a geometric mean. The only unconditional conclusion from these bounds is the Scenario-B result: unchanged sliding on all six loads caps us below 2.37 even with full times at TASK floors.

**[I]** Under the more credible Scenario-A interpretation, the practical requirements are:

1. **All six sliding shapes must become much cheaper**, especially SV1/SV16/SV32 (11.9–17.9 µs savings in that envelope).
2. **FV16 and FV32 must move from 160.8/296.7 toward roughly 110/205 µs.** Otherwise small shapes must approach Scenario C.
3. **FD1/FV1 need latency work**, not merely bandwidth tuning: targets around 13/16 µs.
4. **FD16/FD32 need only a few percent**, about 2/4 µs in Scenario A, because C1 is already near the measured gather ceiling.
5. Individual shapes can be left unchanged only if another shape beats its envelope; the arithmetic does not justify a universal per-shape “must.”

## 3. Ranked hypotheses by plausibility × gain

**[I]** This ranking favors techniques that explain the required table and have direct source or measurement support. Score effects below are isolated calculations from the stated assumptions, not additive forecasts. Compact fusion, SASS reduction, and DSMEM overlap; FP8 PV belongs to the WGMMA verify design.

| rank | ID | technique | isolated effect from 1.5622× | plausibility and reason |
|---:|---|---|---|---|
| 1 | H1 | Minimal-latency fused sliding kernel | **1.806× (+15.6%)** if sliding becomes D `8/11/14`, V `10/14/17` µs | Medium-high: SL already exists and passes local correctness; H200 timing unknown |
| 2 | H2 | Dual-M64 warp-specialized WGMMA verify | **1.752× (+12.1%)** from FV `16.18/111.25/207.32` alone; **2.108×** if SV also hits Scenario A | Medium: strongest architecture, but difficult WGMMA/layout/pipeline work |
| 3 | H3 | Small-SASS specializations + shorter RoPE/prologue | Illustrative **1.633× (+4.6%)** from −2 µs on SD, −3 µs on FD1 | Medium-high: measured icache cost and large incumbent kernels; exact hot-path share uncertain |
| 4 | H4 | DSMEM reduce-scatter split combine | Illustrative **1.636× (+4.7%)** from −1 µs SD, −2 µs SV/FD1/FV1 | Medium: promising latency data, but cluster scheduling can erase gains |
| 5 | H5 | Graph-node reduction and PDL | **+1.24% per 1 µs saved on every verify shape** | High for small gains; not enough for 2.37× alone |
| 6 | H6 | FP8 P·V WGMMA with in-smem V transpose | Illustrative **+1.65%** for FV16/FV32 −10/−20 µs | Medium: native and FA3-proven, but gain may vanish when memory-bound |
| 7 | H7 | Split-KV balance, token-uniform scheduling, deeper gather | Illustrative **+1.28%** for FD16/32 −3/−6 µs and FV16/32 −3/−6 µs | High for a few percent; low remaining upside on full decode |
| 8 | H8 | Conditional rescale, polynomial exp2, larger N tiles | Approximately 0–1% unless the new verify pipeline exposes compute | Medium-low as a first-order explanation |

**[V]** The FA3 hdim-128 two-KV-head view is not listed as a new explanation: our current best already uses it where it wins. Measured FV16/FV32 are 160.81/296.70 µs, and FA3 main is 151.6/291.5 µs (about 2.2 TB/s at B32). It was a real gain over the old FA3-64 path, but not enough for 2.37×.

## 4. Technique hypotheses: mechanism, numbers, evidence, and rules

### H1 — One compact fused kernel for sliding shapes

**[I] Mechanism.** Use one launch for Q/K RMSNorm, sliding RoPE, K/V FP8 conversion and cache stores, all 2,048-window attention including new tokens, split reduction, RMSNorm-gate, and BF16 output. Issue `seq_lens`, q/gate, and new-token metadata immediately; then page-table entries; then all assigned K/V `cp.async` rows. Overlap query normalization/RoPE with the KV flight. Attend new K/V from shared memory rather than writing and rereading global cache.

**[V] Existing implementation evidence.** `problems/attention_decode/r3/sl.cu` and `sl_host.cu` implement this design with a cluster per request, 32-token tiles, 128-byte K/V rows, 8 or 16 warps, and no global workspace/atomics. Local 16-test/scored/nearby eager and graph checks passed. Decode SASS is about 25.7 KB to `EXIT`, verify about 34.2 KB, with at most 127 registers and no spills (`NOTES.md:3-42`). The R3 H200 check `2e0dda1dd5fd4c01` was still queued when queried for this report, so no H200 SL speed is claimed.

**[V] Baseline evidence.** Current SV1/SV16/SV32 hybrid profiles contain main, prepare, combine, pre, and post nodes. Their GPU-busy times are 16.9/21.4/25.5 µs and judge times 18.95/24.38/30.06 µs. Current SD1 uses one K1 launch but still takes 10.15 µs for roughly 0.52 MB of KV.

**[I] Expected effect.** A first H200 target is SD `8/11/14` and SV `10/14/17` µs at B1/16/32, yielding 1.806× overall if all other shapes stay fixed. A stronger target is Scenario A's SD `6.07/9.10/11.12` and SV `7.08/10.11/12.14`, requiring H3/H4 as well. Gains below about 5% would refute fusion as the main explanation.

**[V/I] Rules.** The design is compliant if it visits every window position and causal new token, stores FP8 K/V, keeps Q in FP16 or E4M3, uses fresh metadata each replay, and allocates workspaces only from static shapes/config. No data-derived state may survive a call. Existing SL uses FP16 Q, which is finer than permitted E4M3, not a precision violation.

### H2 — XQA-style dual-M64 WGMMA verify with a shared 128-byte gather

**[I] Mechanism.** For each `(request, KV split)`, use one producer warpgroup and two consumer warpgroups. The producer gathers both KV heads as one 128-byte K row and one 128-byte V row per token into a multi-stage shared-memory ring. Each consumer owns one KV head and an `M=8 tokens*8 query heads=64` tile. Use native FP8 QK WGMMA, FP32 online softmax, and PV WGMMA. Two QK accumulators allow QK for the next tile to overlap softmax/PV for the current tile. Fuse new-KV handling, split reduction, and output epilogue rather than calling prepare/combine/post kernels.

**[V] Public evidence.**

- TRT-LLM XQA sets `Q_HEADS_PER_CTA=64` and `inputTokensPerCta=64/headGrpSize`; at GQA 8 this is exactly eight draft tokens. It also has a source comment proposing two accumulators to overlap GMMA with softmax: [`mha_sm90.cu:25-26,72-75,973-978`](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/kernels/xqa/mha_sm90.cu#L25-L26).
- [FlashAttention-3](https://arxiv.org/html/2407.08608) documents producer/consumer warp specialization, WGMMA/softmax interleaving, and native FP8 WGMMA at twice FP16/BF16 throughput per SM.
- FA3's exact paged path uses `cp.async` and 64- or 128-byte row units: [`paged_kv.h:29-49`](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/paged_kv.h#L29-L49). Its FP8 path uses register-source PV and an in-smem V transpose: [`mainloop_fwd_sm90_tma_gmma_ws.hpp:59-94,806-944`](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp#L59-L94).
- The [XQA blog](https://nvidia.github.io/TensorRT-LLM/0.21.0rc1/blogs/XQA-kernel.html) reports end-to-end H200 throughput gains, but not an attention-kernel time transferable to FV32.

**[V] Our negative evidence matters.** C1 `mma.sync` verify is issue-bound; F16 `vf` measured 306/581 µs on FV16/FV32. Triton K1 verify reached 516 µs on FV32 despite WGMMA in cross-compiled PTX. Thus “use tensor cores” or “use WGMMA in Triton” is not sufficient; the gather and software pipeline must change.

**[V] Resource budget at FV32.** Exact nominal QK+PV work is about 83.89 GFLOP and 328M exponentials for mean 80K contexts. FP8 QK+PV at 1,979 TFLOP/s is a 42.39 µs ideal bound; QK FP8 plus PV BF16 at 989 TFLOP/s is about 63.58 µs. MUFU at 16 operations/clock/SM is roughly 78–85 µs depending clock. Random 128-byte gathers at our measured 3.74 TB/s take about 175.23 µs.

**[I] Expected effect.** Start at FV32 main ≤230 µs, then total FV16/FV32 ≈110/205 µs. Scenario-A FV `16.18/111.25/207.32` alone produces 1.752×; hitting Scenario-A SV as well with unchanged decode gives 2.108×. Reaching the target requires memory, MUFU, and WGMMA overlap; serialized addition of their costs would fail.

**[V/I] Rules.** Dense online softmax over every cached and new key is exact-attention semantics. Q can be E4M3 or finer; K/V cache remains E4M3; FP8 P follows the baseline's FA3 path. FP32 max/sum/accumulation and BF16 output must be retained. Page-1 stock XQA is not callable; this hypothesis is a new kernel using public geometry, not a wrapper integration.

### H3 — Instruction-cache-friendly small kernels and a shorter RoPE chain

**[I] Mechanism.** Compile separate decode/verify, sliding/full, page-1/scaled specializations so unused generic paths do not occupy the instruction footprint. Use `#pragma unroll 1` on large tile loops where unrolling does not pay, keep the hot loop compact, and place cold error/general paths out of line. Reduce large RoPE angles modulo `2π` before `sincos` to avoid the slow Payne–Hanek path; issue inverse-frequency and metadata loads at kernel start.

**[V] Evidence.** H200 lab instruction-fetch cost was about +2 µs at 32 KB SASS and +31 µs at 128 KB on a cold first launch, with +11–13 µs at 128 KB on a second launch in the same graph (`dev/h200_lab/RESULTS.md:21-24`). Prior SASS inspection found C1 decode 94–100 KB and verify 124–125 KB. SL reduces this to about 26/34 KB. Prior notes also observed the hybrid pre-kernel at 3.8 µs on sliding versus 1.2–1.8 µs on full, consistent with a RoPE-path penalty but not proving causation.

**[I] Expected effect.** As an isolated illustrative case, −2 µs on each SD shape and −3 µs on FD1 gives 1.633× (+4.55%). The expected range is roughly 1–4 µs on small kernels, with no guaranteed gain on a long memory-bound full layer. Any additional verify gain overlaps H1/H2 and is not counted.

**[V/I] Rules.** This changes code layout and arithmetic evaluation, not precision or coverage. The RoPE reduction must be checked against the reference over positions up to `2^21` and the 1M-context test, with window-edge and fresh-input graph tests. It must not use precomputed input-derived trigonometric results; a config-derived inverse-frequency table is already standard and input-independent.

### H4 — Cluster/DSMEM reduce-scatter instead of global split partials

**[I] Mechanism.** Make the splits of one request a thread-block cluster. Each CTA retains normalized output and LSE in shared memory. After a cluster barrier, CTA `r` merges only rows `r*R/NS ... (r+1)*R/NS` from all peers through DSMEM, then applies norm-gate and writes its output slice. This removes the global workspace round trip, atomics, and last-CTA serialization.

**[V] Public evidence.** [ClusterFusion, arXiv:2508.18850](https://arxiv.org/html/2508.18850) reports H100 SM-to-SM latency of about 190 cycles at cluster 2 versus >470 cycles for global memory. It also reports 2.90 TB/s DSMEM bandwidth at cluster 16 versus 2.96 TB/s global, reduced active SMs at large clusters, and worse attention results at clusters 8/16 in some configurations. It is evidence for a small-cluster latency tradeoff, not a guaranteed bandwidth win.

**[V] Local evidence.** Flash-Decoding establishes the required LSE-weighted split reduction ([Stanford CRFM](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)). SL already implements a one-round DSMEM reduce-scatter (`r3/sl.cu:517-607`). Its local v2 merge improvement (11.8→3.8 µs verify) was measured on a 5070 Ti and is not an H200 prediction.

**[I] Expected effect.** Aim for −1 µs on SD, −2 µs on SV and B1 full. The illustrative combined effect is +4.7% score, overlapping H1/H2. Cluster 2/4/8 should be tried before 16; larger clusters can lose occupancy and erase the merge gain.

**[V/I] Rules.** Cluster launch and DSMEM reduction are graph-safe when all sizes are shape-derived and barriers/fences cover every peer read. The same mathematical LSE merge is required; no keys or values may be dropped. Non-portable cluster 16 must have an occupancy/launch fallback, and nearby shapes must not inherit a slow tuned configuration blindly.

### H5 — CUDA-graph launch reduction and PDL in the surviving hybrid

**[I] Mechanism.** Within our own captured call, use programmatic dependent launch (PDL) for pre/main/combine/post where legal, trigger dependents only after required stores, and wait before consuming predecessor data. The FA3 prepare operation depends on lengths/scheduling, not normalized Q/K, so overlap it with the pre-kernel or reproduce its device-side metadata construction. A graph fork/join is another way to overlap independent preparation, but only where the dependency graph is real.

**[V] Evidence.** H200 lab measured about 0.96 µs per extra tiny graph node, 0.63 µs/node with early PDL at larger grids, and near-complete overlap for real partial-grid kernels with PDL (`RESULTS.md:14-17`). Our verify profiles show prepare at 1.8–3.8 µs and post at 1.1–1.7 µs. FA3 and SGLang already use PDL in parts of their paths. NVIDIA documents PDL in the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization).

**[I] Expected effect.** PDL alone is likely a few tenths to 1 µs per surviving boundary. Eliminating/overlapping prepare can be worth up to its measured 1.8–3.8 µs on hybrid calls. Every 1 µs saved on all six verify shapes gives about +1.24% score. It cannot explain 2.37× by itself.

**[V/I] Rules.** This is valid only inside our own graph-captured `kernel_fn`; it must not overlap or cache work across separately timed calls. No host synchronization or host branching on fresh lengths is allowed. PDL memory ordering must be validated by repeated fresh-input replay, especially cache stores before attention reads.

### H6 — FP8 P·V with V transposed in shared memory

**[I] Mechanism.** Scale P into the useful E4M3 range (FA3 uses `Max_offset=8`), convert the accumulator to the WGMMA A-fragment layout, and transpose V in shared memory with LDSM/STSM plus byte permutation so FP8 PV remains native. Use FP32 PV accumulation and descale correctly. The alternative is F16 PV, which doubles V's shared-memory width after conversion and has lower peak MMA throughput but simpler layout handling.

**[V] Evidence.** FA3 requires register-source PV for FP8 and transposes row-major FP8 V in smem (`mainloop...:59-94,185-195,806-944`); its softmax uses `Max_offset=8` (`flash_fwd_kernel_sm90.h:451-459`). [FA3 §2.2/§3.3](https://arxiv.org/html/2407.08608) explains the FP8 K-major restriction and layout conversion. These are verified implementation patterns, not evidence of our net gain.

**[V/I] Expected effect.** At FV32, native FP8 rather than BF16 PV lowers the ideal combined MMA budget by about 21.2 µs when QK is already FP8. The end-to-end gain can instead be zero if memory fully hides MMA. A concrete ablation target is FV16/FV32 −10/−20 µs, worth +1.65% overall; sliding gains should be small.

**[V/I] Rules.** FP8 P is used by the permitted FA3 baseline; Q remains ≥E4M3 and stored KV remains FP8. This is not permission for FP4 or coarser queries/cache. Accuracy must be checked on soft, coherent, edges, scale 1/64, near-zero rows, and every single-row bound. F16 Q/F16 P is a valid finer-precision fallback for diagnosis.

### H7 — Split-KV balance and deeper full-layer gather

**[I] Mechanism.** Assign token-uniform work across CTAs from live lengths, or use a device-side longest-first task map. Keep enough K/V bytes in flight per SM (deeper stages or more resident CTAs), and merge only the actual partials. This addresses tail waves and uneven `agentic` lengths without changing attention semantics.

**[V] Evidence.** Flash-Decoding's split/LSE merge is public prior art ([CRFM](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)). H200 cold reads need at least 264 CTAs at 16 KB or about 32 KB/SM in flight to exceed 4.2 TB/s contiguous reads. C1 full decode already achieves about 3.36–3.46 TB/s against a 3.69–3.75 TB/s gather ceiling. Scored batched lengths vary only ±7.5% (`reference.py:84-111`), much less than the long-tail examples in scheduling papers. [FA4 scheduling](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/) supports LPT as a technique but on different shapes/hardware.

**[I] Expected effect.** FD16/FD32 approximately 95→88–93 and 186→172–180 µs at the optimistic end; more conservative Scenario-A values are 93/182 µs. Full-verify can gain if its prototype has the same tail. Expect about 1% overall, not a 2× route. Sliding split count should be tuned for merge volume, not merely CTA count.

**[V/I] Rules.** Scheduling may read fresh lengths on-device and may branch on shapes/config, but cannot copy lengths to the host or reuse a stale plan. Every split must cover its assigned live range exactly once, with deterministic LSE merging and no input-derived persistent schedule.

### H8 — Softmax work trims after the pipeline exists

**[I] Mechanism.** Skip output rescale when the maximum does not grow materially, use larger N tiles to reduce per-tile reductions, or offload a small fraction of `exp2` evaluations to a scalar polynomial on FMA units. These techniques overlap different functional units rather than reducing KV bytes.

**[V] Evidence.** [FA4](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/) describes conditional rescaling, polynomial `exp2`, and LPT scheduling. Prior source review found C3 already skips the exact `alpha==1` case. Local SM90 SASS probes found packed `ex2.approx.f16x2` lowers to two scalar MUFU operations, so it does not double exp throughput.

**[I] Expected effect.** Zero to 5 µs from conditional rescale, and 0–20 µs from partial polynomial exp on FV32 only if MUFU is exposed after H2. Larger N may help 5–15 µs but increases register pressure. These are follow-up ablations, not initial explanations for the leaderboard.

**[V/I] Rules.** Any approximation must pass the same dense-attention correctness bounds and must not become a fixed statistical max that drops valid attention mass. FlashDecoding++-style unified max is not recommended for arbitrary held-out FP8-derived scores. No sparse/top-k/value skipping is allowed.

## 5. Top five short-H200-session tests and one-day scopes

### Common measurement and correctness protocol

**[I]** Use the same protocol for every candidate so a positive result is actionable:

1. Time CUDA graph replays with a >60 MB cold-L2 flush (our established harness uses 512 MB), subtract an empty graph's fixed cost, alternate candidate and incumbent, and use paired median ratios. Use at least 15 repetitions and retime the best two configurations on separate passes.
2. Include the exact six scored shapes relevant to the test, then nearby batch/context/page cases. Do not tune from eager calls.
3. Check all 16 judge tests plus scored/nearby shapes before accepting a winner. Replay a captured graph at least twice with fresh inputs copied into captured buffers; compare output and new K/V entries independently.
4. Record SASS bytes to the hot `EXIT`, registers, spills, shared memory, cluster/CTA occupancy, and per-kernel spans. On the rented H200, use `ncu` if permitted; do not assume hardware counters on the judge.
5. Keep a per-shape incumbent fallback. Reject stale counters/workspaces, host synchronization, and any configuration that only passes the scored distribution.

### Test 1 (H1): SL one-launch sliding sweep and phase profile

**Build/time [I].** Run the existing `problems/attention_decode/cand_r3b_lab.py` / `r3/sl.cu` design against `cand_r2a_frozen.py` on all six sliding shapes. Sweep cluster `NS={4,8,16}`, the 120 KB occupancy pad, and verify 8 versus 16 warps. Use the existing 12-point `%globaltimer` profile: start, lengths, KV issue, new KV, Q norm, KV landing, tiles, partial, cluster barrier, merge, store, exit.

**Confirms [I].** Median cold-graph times reach at least SD `8/11/14` and SV `10/14/17` µs, all correctness passes, and the winning projected score is ≈1.8× before other work. Strong confirmation for the 2.37× route is approaching Scenario A's `6.1/9.1/11.1` and `7.1/10.1/12.1` after H3/H4.

**Refutes/narrows [I].** If the best legal configuration wins <5% on sliding verify, five launches were not the dominant problem. If the main tile phase is short but merge/barrier/prologue dominates, H1 is confirmed only as a fusion exercise and effort should move to H3/H4 rather than more tile tuning. If NS16 loses because too few clusters are resident, restrict to NS4/8.

**~1 day [I].** The kernel already exists: run the H200 sweep, fix any correctness/occupancy failures, select per-shape winners with fallbacks, and freeze a compact table. This is the most credible one-day deliverable.

### Test 2 (H2): minimal dual-consumer WGMMA verify prototype

**Build/time [I].** Build an SM90a N64 prototype with one cp.async producer warpgroup and two independent M64 consumers, starting with FV32. Reuse public FA3/XQA descriptor/swizzle patterns and C1's 128-byte page gather. First establish synchronous QK/PV correctness, then add two QK accumulators and a 3–4-stage ring. Time the main kernel separately, then with fused pre/post and split merge. Expand to FV16, FV1, and SV32 only after FV32 works.

**Confirms [I].** Native HGMMA appears in SASS with no spills; FV32 main drops from 291.5 to ≤230 µs on the first viable pipeline and toward ≤200 µs after overlap. End-to-end FV16/FV32 near 111/207 µs confirms the Scenario-A bandwidth/overlap hypothesis. If F16 PV leaves a compute tail, run the H6 FP8-PV ablation before rejecting the architecture.

**Refutes/narrows [I].** If a correct double-buffered version remains >260 µs on FV32 and added stages do not help, the proposed producer/consumer overlap is not enough. If registers spill or N64 already prevents a usable pipeline, do not hide the problem by increasing N; simplify the accumulator/schedule first. A standalone WGMMA tile win without an end-to-end win is not confirmation.

**~1 day [I].** A realistic target is one correct N64 prototype for FV32 plus a measured pipeline A/B, not a production replacement for all 16 tests. Keep FA3-h128 as the fallback. A fully robust six-shape kernel is likely a longer task.

### Test 3 (H3): SASS-size and RoPE/prologue controlled A/B

**Build/time [I].** Produce math-equivalent compact and generic versions of the same kernel; optionally add executed 32 KB straight-line padding to the compact version as a calibration. Dump SASS rather than estimating source size. On SD1/SD16/SD32/FD1, compare cold first replay and a second replay after another flush. Separately A/B the current RoPE against FP64 modulo-`2π` reduction, and A/B early versus late page-table/KV issue.

**Confirms [I].** Reducing the executed path to ≤32 KB saves at least ~1.5 µs on a small shape, and restoring executed padding removes the gain. The RoPE variant is accepted only if it is accurate through position `2^21` and materially reduces the sliding pre/prologue phase. Early issue should shorten time to first KV landing, not just move the stall.

**Refutes/narrows [I].** If SASS size falls by >50% with no repeatable time change, instruction fetch is not the current limiter. If the phase profile shows the merge or KV wait unchanged, stop SASS dieting and address that phase. If FP64 reduction is slow on H200, retain the faster correct alternative rather than copying local SM120 results.

**~1 day [I].** Add decode/verify and page-1/scaled specializations, constrain unrolling, isolate cold paths, implement/test the angle reduction, and freeze only variants with measured wins.

### Test 4 (H4): DSMEM versus equivalent global merge

**Build/time [I].** Keep SL's attention mainloop fixed and compare its DSMEM reduce-scatter with an equivalent global-workspace/LSE merge, or with the existing K1/C1 merge where an exact same-mainloop variant is impractical. Sweep NS2/4/8/16 and record active clusters. Measure merge and cluster-barrier phases separately on all sliding shapes; port the best variant to FD1/FV1 only if the mechanism wins.

**Confirms [I].** DSMEM reduces merge time by ≥30% and end-to-end time by at least ~1 µs decode or ~2 µs verify without a net occupancy regression. NS4/8 winning over NS16 is a valid positive result; larger clusters are not a goal.

**Refutes/narrows [I].** If global L2 merge is equally fast at the best split count, or cluster placement costs more than the merge saves, DSMEM is not the explanation. If only the v1→v2 local merge layout matters, optimize shared-memory access and do not attribute the gain to DSMEM itself.

**~1 day [I].** Integrate the existing v2 reduce-scatter, add a correct fallback for unsupported cluster geometry, tune NS per shape, and stress graph replay for barrier/fence bugs.

### Test 5 (H5): PDL and independent-preparation graph experiment

**Build/time [I].** On SV1/SV16/SV32/FV1, compare: (A) current hybrid; (B) correct PDL on our pre/post boundaries; (C) overlap FA3 prepare with pre, since only the main attention needs both; and (D) only if C is promising, device-side metadata generation that removes the prepare node. Keep the FA3 main math fixed.

**Confirms [I].** PDL gives a repeatable ≥0.3–0.5 µs saving per useful boundary, or prepare overlap saves ≥1.5 µs end-to-end. Fresh-input graph replay proves that no dependent main kernel reads Q/K/cache before stores are visible.

**Refutes/narrows [I].** If dependent waits serialize every variant to within 0.3 µs of baseline, stop PDL work. If a fork/join costs more than it overlaps, use the sequential version. If reproducing scheduler metadata dominates its saved launch, retain stock prepare.

**~1 day [I].** Implement and validate PDL on our own launches and, if the API permits, prepare/pre overlap. Do not spend the day replacing FA3's scheduler unless the simple experiment shows a large enough prize.

## 6. Could the leader require bending a rule?

**[V] No arithmetic impossibility is visible.** The all-floor bound is 6.73×, far above the live 2.7257× leader. More usefully, the following inferred envelope gives **2.7412×** using the same measured SGLang table:

| load | sliding µs | full µs |
|---|---:|---:|
| D1 | 4.5 | 11 |
| D16 | 7.5 | 89 |
| D32 | 9.5 | 176 |
| V1 | 5.5 | 13 |
| V16 | 8.0 | 100 |
| V32 | 9.5 | 185 |

**[V]** Those full times remain above the approximate 3.74 TB/s gather-only times: FD16 89 > 87.61, FD32 176 > 175.23, FV16 100 > 87.61, and FV32 185 > 175.23 µs. B1 full is above its gather-only time as well. The sliding times remain far above their TASK memory floors.

**[I]** This does not make 2.7257× easy or prove any team's implementation. It does show that a dense, rule-compliant kernel with excellent small-shape latency and near-ceiling full-layer gathering can plausibly occupy that score range. There is therefore no basis here for a separate “impossible without cheating” hypothesis, and none is pursued.

**[V]** The workload explicitly prohibits top-k/sparse/block skipping and skipping values by attention weight; fresh inputs prohibit caching input-derived results; KV must stay FP8 and Q cannot be coarser than E4M3. The coherent full-layer distribution specifically gives low-attention keys' values a shared direction, making value-skipping particularly detectable. The judge also reruns fresh inputs and nearby shapes.

**[I]** Techniques that would not be legitimate explanations and are excluded from the plan include cross-call result replay, input-derived cache/plan reuse, persistent L2 tricks intended to defeat the cold-L2 flush, FP4 queries/KV, low-attention value dropping, and manipulating graph timing or the harness. PDL and graph forks are considered only within one correctly timed call.

## 7. Recommended interpretation and execution order

**[I]** The most likely explanation for a conventional 2.2–2.5× entry is a combination, not a hidden library call:

1. A specialized fused sliding implementation removes launch and global-reduction latency and has a small instruction footprint.
2. A native verify implementation shares 128-byte K/V gathers across two M64 WGMMA problems and overlaps memory, softmax, and MMA much better than our current FA3-h128 path.
3. B1 full uses similar latency engineering; full decode retains a C1-like gather with a few percent of scheduling improvement.
4. PDL, cluster size, split count, FP8 PV, and softmax variants are per-shape tuning decisions around that core.

**[I]** For our rented H200, preserve this order: **SL measurement → WGMMA feasibility → SASS/RoPE attribution → DSMEM attribution → PDL**. If SL reaches its targets but the WGMMA prototype does not, freeze the sliding gain and retain FA3-h128; if WGMMA reaches ≤230 µs FV32 main but SL stalls, the full-verify path still has independent value. Do not spend the session integrating stock XQA/HPC-Ops/Blackwell-only kernels for scored page-1 TP8 shapes.

## 8. Public source index

**[V]** Sources read directly for this report or read at exact versions in the cited prior research:

- [FlashAttention-3 paper](https://arxiv.org/html/2407.08608), warp specialization, WGMMA/softmax overlap, FP8 layout.
- [FA3 exact paged KV source](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/paged_kv.h), cp.async row gathering.
- [FA3 exact Hopper mainloop](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp), producer pipeline, RS PV, V transpose.
- [FA3 exact forward kernel](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_fwd_kernel_sm90.h), FP8 `Max_offset=8`.
- [TRT-LLM XQA exact SM90 source](https://github.com/NVIDIA/TensorRT-LLM/blob/4ccdca1e8492444848a6dfb29f38913354f45a32/cpp/kernels/xqa/mha_sm90.cu), M64 speculative geometry and overlap TODO.
- [TRT-LLM XQA blog](https://nvidia.github.io/TensorRT-LLM/0.21.0rc1/blogs/XQA-kernel.html), end-to-end context only.
- [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html), split-KV with LSE-weighted reduction.
- [ClusterFusion](https://arxiv.org/html/2508.18850), DSMEM latency/bandwidth/occupancy tradeoffs and cluster-level reduction.
- [FlashAttention-4 technical article](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/), conditional rescale, exp offload, and LPT scheduling.
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programmatic-dependent-launch-and-synchronization), PDL and graph-programming reference.
- `dev/research/attention_opus.md` and `attention_kimi.md`: exact in-image compatibility review, including why stock FlashInfer XQA (page 16–128), HPC-Ops (D128/page 32–64/L≤4), and Blackwell-only kernels are not drop-ins for scored page-1 D64 L8.
