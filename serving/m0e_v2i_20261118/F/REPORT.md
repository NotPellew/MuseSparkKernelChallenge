# Candidate F on scored E

**Stage 1 passed. Recommend F for Opus and Sol 6.2 review and a 16-user check.** F normalizes each rank’s own pooled token rows before the existing gather and includes D’s six reviewed host-side changes. At 16K rows the isolated RTX norm fell from 0.353 to 0.049 ms with bit-identical BF16 outputs. The partial-exposure scenario gives **1.4045×** against E’s measured **1.4013×**. The eight-rank serving gain is unmeasured. [Patch](patch.diff) · [Stage verdict](evidence/verdict.txt) · [Performance scenarios](evidence/sensitivity.csv)

**Patch MD5** `da69eb74347d68773f354312f32554bb`. The full patch is 248,032 bytes on organizer base `297e54fd105e974cdf401e5b4d20253a22c16f90`. All six D diff sections are byte-identical to D. The only further source change relative to E is in the Muse model. [Composition check](tests/composition.py) · [26 resulting source pins](evidence/stage_pins.json)

## What F changes

E runs the pooled pre-expert RMSNorm on the gathered input to each NVFP4 Marlin layer. F calls the same module on the BF16 output of each rank’s pooler and gathers its normalized rows. The norm reduction spans all 4,096 hidden channels within a single token. Neither the BF16 rounding of the pool projection nor the dtype, effective weight, epsilon or reduction axis of the norm changes. An uneven token count can add dummy rows in the last shard. They normalize independently and the existing gather trims them before any expert reads them. The full row order, shape and values seen by the router and expert dispatch are preserved. [Focused E-to-F edit](tests/norm.diff)

The new branch requires E’s existing row-sharded residual path, an ordinary pre-expert norm, and the NVFP4 Marlin backend. Marlin selection is a backend configuration shared by the ranks. Either locally admitted WGS experts or stock Marlin can consume the resulting BF16 input. The two unquantized boundary layers, the TRT-LLM fused norm/quantization path, smaller prefill buckets, decode and verify retain their prior norm placement. No launch flag is needed. [Model and patch composition](tests/composition.py)

F also includes all six reviewed D file diffs byte-for-byte. D removes the blocking host size broadcast in the eligible node-local scheduler poll and redundant allocation and probability work in DFLASH. These cover repeated decode/verify steps and are independent of pooled-row ownership. E’s c32 later-turn p90 was 2.136 s, up from B’s 1.884 s. The judge did not attribute that change to a particular operation. [D measurements](../D/REPORT.md) · [D review](../D/REVIEW_opus.md) · [Judge rungs](evidence/judge.csv)

## Why this operation

**MEASURED on the judge.** B to E reduced first-turn p90 from 6.522 to 6.277 s at c1, 15.565 to 14.965 s at c4, 61.184 to 58.955 s at c16, and 132.544 to 128.342 s at c32. E’s startup log reports active sharded boundaries on all eight ranks. The previous routing experiment changed decisions when it shrank the router GEMM. F leaves that GEMM at its tested full shape and moves a row-independent operation. [E scored run](../E/scored_run_667b18cbe25644c2_20261119T045023Z.json) · [Startup log](../E/scored_run_667b18cbe25644c2_20261119T045023Z.log) · [Rejected local router](../E/REPORT.md)

**DERIVED.** A 16,384-row call reads and writes 256 MiB of BF16 activations for a single norm on E and 32 MiB on F. For 74,160 tokens and 60 eligible layers, logical read/write volume falls by 63.79 GB per rank. At 4.8 TB/s the difference in ideal streaming times is 13.29 ms per prompt. The all-gather sends the same number of bytes and issues the same number of calls as E. The local norm now precedes that gather and can delay its entry. The complete eight-rank critical path is unmeasured. [Byte counts by chunk](evidence/roofline.csv) · [Config, layer inventory and equations](analysis/budget.py)

## Expected serving effect

**CLAIMED scenarios relative to E.** The partial-exposure case uses 3 TB/s effective bandwidth and credits half of the norm saving and one quarter of D’s local host saving. The full-exposure case uses 1.5 TB/s and credits both in full. These give 10.6 and 42.5 ms of first-turn savings per prompt from the norm. The calculation models aggregate prefill work across concurrent users, holds acceptance fixed, and credits only first turns for the new optimization. The shorter later turns benefit from D if its host work is exposed. Queueing and judge variance can outweigh the modeled change in either direction. [Assumptions and interpolation](analysis/budget.py) · [Per-rung calculations](evidence/sensitivity.csv)

| Users | E scored | F partial exposure | F full exposure |
|---:|---:|---:|---:|
| 1 | 1.3800× | 1.3847× | 1.3987× |
| 4 | 1.4098× | 1.4129× | 1.4223× |
| 16 | 1.4223× | 1.4248× | 1.4323× |
| 32 | 1.3935× | 1.3958× | 1.4028× |
| Geometric mean | 1.4013× | 1.4045× | 1.4140× |

**Launch order and memory.** F adds no CUDA or Triton kernel, asynchronous copy, barrier, atomic, side stream or collective. It moves an existing ordinary PyTorch GPU operation across the pool gather and the existing router-stream join. That is a launch-order change relative to E. The main stream owns the local GEMM output, norm result and gathered expert input. The router side stream reads a separate tensor. The wire dtype and dimensions stay fixed. F allocates a shard-sized norm result where E allocates a full-sized one. Graph-pool reuse, total peak memory and KV token capacity still require a serving run. E’s scored measurement was 0.9 GB/GPU below stock. [Source diff](tests/norm.diff) · [E judge memory](../E/scored_run_667b18cbe25644c2_20261119T045023Z.json)

## Local measurements

**MEASURED in the judge image on RTX 5070 Ti.** The same stock torch norm ran on a full tensor and on each of eight rank slices. All 151,027,712 BF16 output values matched bit-for-bit across five cells, including uneven rows, adversarial input magnitudes and FP32 or BF16 weights. The ratio of the two arms’ L2 errors against FP64 was 1.000 in every cell. Replaying the captured operations after changing their input storage contents also reproduced eager results. [Exact comparison and samples](evidence/norm_probe.json) · [Executable test](tests/norm_probe.py)

| Prefill rows | E norm, ms | F norm, ms | Saved, ms |
|---:|---:|---:|---:|
| 4,096 | 0.0900 | 0.0143 | 0.0756 |
| 8,192 | 0.1782 | 0.0266 | 0.1516 |
| 16,384 | 0.3533 | 0.0492 | 0.3041 |

The table gives balanced median CUDA-graph event times with an L2 sweep before each timed call. The recorded eager launch used the same torch vectorized row-normalization kernel in both arms. At 16K, peak additional allocation for this operator was 134,283,264 B on E and 16,785,408 B on F. The timings exclude other operations, router overlap and collective transport. [Per-kernel execution times and gaps](evidence/norm_kernels.csv) · [CPU/GPU timelines](evidence/norm_lanes.svg)

**MEASURED in eight local Gloo processes.** The applied model loop normalized each token exactly once in the Marlin fixture. For the 4,101-token case the owning rank received 513 pooled rows. The non-Marlin and BF16 paths received all 4,101 rows. Real gather and reduce-scatter checked order and padding against the replicated baseline. This run used small synthetic operators for projection and expert arithmetic. [Eight-rank fixture](tests/rows_integration.py) · [Distributed results](evidence/final-gloo.log)

## Stage 1 and the final slot

**MEASURED on these bytes.** The organizer API still pins SGLang v0.5.23, the judge image and the 409,600-byte limit. The first live-document check detected changed hashes. Re-reading both current organizer publications showed the serving rules section matches the reviewed parent byte-for-byte. The guide now documents optional submission notes. The checker self-test passed, the patch was CLEAN, and the strict application and source identity checks passed. [Rules receipt](evidence/rules-release.txt) · [Checker](evidence/f_final/check_patch.log) · [Applied source inventory](evidence/tree.md5)

All 32 inherited positive suites passed and all 47 deliberately damaged controls were caught. The applied tree passed 141 upstream tests and 27 subtests. The DFLASH worker integration, the router and boundary tests, the grouped planner and arithmetic tests, and all three SM90a extension build/load configurations passed. The breakable prefill graph exercised both sides of the row threshold, including 8,192 and 8,193 tokens, with 24 alternating replays per arm. The fixture used real captures, synthetic experts and single-device transport. Its inherited JSON label `E` refers to the candidate tree supplied by the runner, pinned to F. [Positive suites](evidence/f_final/SUMMARY.txt) · [Negative controls](evidence/f_final_controls/NEGATIVE_SUMMARY.txt) · [Graph replays](evidence/rows_capture_results.json) · [DFLASH integration](evidence/d-integration.log) · [Compiler](evidence/final-compiler.log) · [Full qualification](evidence/qualification.log)

**Release decision.** Use c16 for a check on the reviewed MD5. Compare first-turn p90 with E’s 58.955 s, verify agreement and token lengths, and check peak memory and token capacity. The final scored slot is worth taking if the reviews and authorization clear. A small regression is plausible if scheduling or graph allocation absorbs the norm savings. F has no H200 run, eight-rank NCCL measurement, service agreement result or 2,000-replay H200 soak. The changed order of the existing norm and collective is the specific item for reviewers and Yannic. E’s waiver names E’s MD5. Keep scored E as the fallback. [E stage and waiver record](../E/STAGES.log) · [F stage record](STAGES.log)

To reproduce, use a fresh pinned dev-job and a private copy of the packet with empty evidence directories for the test outputs. Keep the sealed source pins. From the repository root, run `bash serving/m0e_v2i_20261118/F/tests/prep.sh`, then `V2I_STAGE_DIR=f_final bash serving/m0e_v2i_20261118/F/tests/managed.sh bash serving/m0e_v2i_20261118/F/tests/final.sh` under the brief’s CPU and niceness limits. The runner acquires the local GPU lock for device tests. [Preparation](tests/prep.sh) · [Qualification driver](tests/final.sh)
