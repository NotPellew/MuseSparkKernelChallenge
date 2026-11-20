# PR 4a · Fix round 1

Implemented the review fixes in local SGLang commit
`17b7bda39ca8b23a50b085ae87af537c7a48a03e` on `okc/muse-wgs-moe`,
on top of `2efa4c4d77732c1d9e2e88ed197beb66f3c09eb7`. The kernel
projection, norm and reduction arithmetic is preserved. Local CPU,
JIT and packet checks passed. Hopper execution, numerical results and
performance still need the H200 run.

| Seal | MD5 | Local verification |
| --- | --- | --- |
| H200 packet | `7c9aae34177f52102dda11273d07294b` | Six [manifest members](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/MD5SUMS) match. |
| Box release | `e1988918e738c3776d6800ba957a5ccf` | All 36 [manifest members](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/SEALED.md5) and the derived queue row match. |

The box uses fresh `pr4a_20261120_r1_*` paths. The capsule contains the
new SGLang tree `cf0391568c56a75bd18c9fad7d79b9a3c382e8da` and reuses
the previously verified wheel bytes. The earlier harness verdict applies
to seal `36972632d193bc36cc1f4864e2670ac6`. The new seal awaits
independent review. The configured Start-to-Stop ceiling is 7,200 seconds.
[Branch pin](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/branch.txt) · [Box deadlines](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/config.sh:9)

## Independent PR review

| Finding | Disposition |
| --- | --- |
| 1. Blind Hopper inputs and split jobs | Each expert gets distinct, BF16-representable non-power-of-two global scales, with different gate/up and down scales. The BF16 norm gain varies across columns. Every expert receives all finite nonnegative scale bytes in its format range, including zero and subnormals for LUT. The T384 FP64 case gives each expert 96 routes within one chunk. The GPU tests plant a swapped scale pair, a shifted gate scale, a dropped norm gain and a shifted down scale. The down-scale case uses a smaller signal to make the RMSNorm epsilon consequential. Bounds stay at 0.130, 2.70e-3 and 2^-4. The CPU oracle also rejects a scale swap and a dropped gain. [Weights and bounds](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/test/kernels/muse_spark_wgs.py:332) · [Split and mutation tests](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/test/registered/kernels/ops/moe/test_muse_spark_wgs.py:263) · [CPU oracle](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/test/registered/kernels/ops/moe/test_muse_spark_wgs_cpu.py:28) |
| 2. Only the last replay was observed | Each graph replay adds its bitwise mismatch count to a persistent device scalar. The packet checks the exact replay count at every width. A Hopper regression plants one transient discrepancy and then overwrites it in later replays. [Accumulator](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/test/kernels/muse_spark_wgs.py:377) · [Transient test](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/test/registered/kernels/ops/moe/test_muse_spark_wgs.py:177) · [Parity receipt gate](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/score.py:476) |
| 3. T1 timing reused L2-hot weights | All arms capture ten distinct T1 expert calls and divide elapsed time by calls. The other rows touch at least eight experts per invocation. The harness checks a logical bank working set of at least four times hardware L2 capacity. The Nsight gate counts all ten calls per T1 replay. [Rotation and timing](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/bench.py:174) · [Trace gate](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/score.py:372) |
| 4. Parity shared blind scale and norm arguments | The G and port launchers derive their values independently from one checkpoint. Gate/up columns differ, the global scales vary per expert and per projection, and the norm gain varies by column. G uses its original weight-slot helper. The warm comparison uses the same checkpoint construction for Marlin and Humming. [Checkpoint fixture](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/bench.py:24) · [G setup](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/parity.py:38) |
| 5. Missing CI benchmark | Added the SM90 PRMT benchmark for T1/T8/T32/T256/T1024 under `benchmark/moe`. It uses SGLang's marker, rotates ten experts at T1 and registers for the H100 benchmark suite. [CI benchmark](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/test/registered/kernels/benchmark/moe/bench_muse_spark_wgs.py:20) |
| 6. Oracle in operator package | Moved the FP64 checkpoint oracle and independent bank inverse into `sglang.test.kernels`. Removed `forward_native`, following the review's recommended test-oracle option. The registered operator has one JIT backend. [FP64 reference](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/test/kernels/muse_spark_wgs.py:203) · [Bank inverse](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/test/kernels/muse_spark_wgs.py:262) |
| 7. JIT conventions | Uses `cache_once`, `current_arch().cuda`, `is_sm(9, 0)`, `num_sms` and `CHECK_CUDA`. [Runner](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/ops/moe/muse_spark_wgs/runner.py:46) · [Launch checks](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_launch.cuh:29) |
| 8. Device name clash | Renamed the device symbol to `muse_spark_wgs_kernel` and updated the Nsight matcher. [Kernel](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_kernel.cuh:13) · [Matcher](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/score.py:26) |
| 9. Dead routing code and PDL hooks | Shared `kLocalExperts` between routing and launcher, simplified the lane lookup and removed the two inactive PDL instructions. [Routing](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_common.cuh:60) · [Lane lookup](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_common.cuh:195) · [Device entry](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_kernel.cuh:13) |
| 10. Misleading names and comments | Renamed `last_unit_start`, documented the SC6 upper byte as 0x7E, called the Marlin rounding path by name and expanded WGS as warpgroup stream-K. [Stage split](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_pipeline.cuh:551) · [Format comments](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_common.cuh:10) · [Package description](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/ops/moe/muse_spark_wgs/__init__.py:14) |
| 11. Workspace and positional coupling | Exposed the three workspace sizes from the JIT module and reused the same C++ constants in launch validation. The runner passes explicit fields to FFI and requires keyword arguments for `workspace` and `local_start`. [Workspace sizes](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_launch.cuh:20) · [Runner API](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/ops/moe/muse_spark_wgs/runner.py:70) |
| 12. Test admission and build cost | Removed the registry mirror. The analytical CPU fixture has asymmetric projection rows, nonuniform gain and an absent route. The Hopper fixture builds all three variants up front with `parallel_compile`. The corrupted-bank test explicitly requires a bound or nonfinite failure. The 360-second CI estimate stays provisional until H200 `tests.log` exists. [CPU case](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/test/registered/kernels/ops/moe/test_muse_spark_wgs_cpu.py:28) · [Build fixture](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/test/registered/kernels/ops/moe/test_muse_spark_wgs.py:55) · [Corruption control](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/test/registered/kernels/ops/moe/test_muse_spark_wgs.py:241) |
| 13. Provenance wording | Clarified the upstream license reference and reduced the change history to a prominent modification notice. Retained the upstream attribution and the stream-K epilogue credit. [Attribution](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/ops/moe/muse_spark_wgs/__init__.py:1) |
| 14. PR-level notes | The draft names Marlin, Humming and the distinct Muse MoE paths, and explains preserving the ported device code under its 96-register budget. The launcher configures shared memory and occupancy once per device with `host::init_once`. The draft links the local 4b design. The upstream issue link and table of measurements against bounds await owner action and H200 evidence. Author identity remains under the owner's control. [PR draft](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/PR_BODY_draft.md:20) · [Per-device initialization](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/sglang_upstream/python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/wgs_launch.cuh:29) |
| 15. Best-case-only routing | Added a separate T128 seeded random top-8 row over all 256 experts. The harness verifies empty and multi-local rows, and uses the row's route and unique expert counts in its floors. [Random case](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/bench.py:68) · [Scoring](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/score.py:166) |

## Harness additions

- **Clock exclusions.** Unlocked P4 samples are assigned to shape windows.
  A power or clock flag takes only that shape out of speed claims.
  Insufficient clean clock coverage and excessive paired A/A spread also
  exclude individual shapes. Short Nsight windows report coverage and
  exclude any observed flag. Cases with good clocks and A/A retain their
  verdicts when the tests, parity and path gates pass. Zero eligible
  shapes fails the run. [Pre-registration](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/PREREG.md:57) · [Clock extraction and verdicts](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/score.py:207)
- **Budget and timeout.** The README breaks the measurement into phases
  and estimates **46–74 minutes, CLAIMED**, inside the 94-minute body
  cap. Timing records are published by case. `phases.tsv` and
  `timing-clean.json` persist before profiling, with speed verdicts
  withheld pending the path and profile clock gates. Periodic and final
  box checkpoints preserve the finished phases on a body timeout. A
  simulated body exit 124 exercised that copy path. [Phase estimates](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/README.md:57) · [Phase checkpoints](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/h200/run.sh:141) · [Timeout fixture](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/local_checks.py:142)

## Local verification

| Check | Exit | MEASURED result |
| --- | ---: | --- |
| Focused WGS tests | 0 | 3 passed, 166 Hopper cases skipped on CPU. The CPU scale-swap and dropped-gain controls both triggered the mixed-route assertion. |
| Kernel namespace | 0 | 111 passed and 2 subtests passed. |
| Fused-op dispatch | 0 | 75 passed. |
| CI benchmark entry point on CPU | 0 | SM90 cases skipped. |
| Packing comparison with G | 0 | Six full-expert comparisons, 84,148,224 bytes identical. Verified the reference copy against the sealed G patch. |
| SGLang JIT | 0 | nvcc 13.4 compiled, linked and loaded LUT, PRMT and SC6 for sm_90a through the actual module factory. All reported 96 registers and exported the expected three workspace sizes. No kernels launched. |
| Pre-commit, staged and committed diff checks, staged Gitleaks | 0 each | Applicable hooks passed, staged patch about 62 KB, no findings. SGLang worktree clean after commit. |
| Packet, capsule and box | 0 each | Shell syntax and Ruff, both exact manifests, queue rendering, source-archive byte check, Humming delta application check and G patch extraction. The offline box fixtures exercised valid, setup failure, interruption and timeout paths. Simulated single-shape flags preserved unaffected verdicts. All-flagged, wrong-path and short-replay fixtures returned 1 as expected. |

The first pre-commit pass exited 1 when formatting tools changed files.
The first JIT pass exited 1 because the TVM FFI tuple constructor required
explicit construction. The first namespace command exited 2 because the
upstream test utility indexes the first character of `CUDA_VISIBLE_DEVICES`.
The final namespace command used CPU-only Torch without that variable.
The final versions and their reruns are recorded in the receipts.

[Managed-job receipts](/home/yannic/.local/state/dev-job/jobs/20261120T105312-pr4a-fix-r1-aee226f1a685/artifacts) · [Final JIT receipt](/home/yannic/.local/state/dev-job/jobs/20261120T105312-pr4a-fix-r1-aee226f1a685/artifacts/jit-commit.log) · [Box fixture log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/upstream_20261120/PR4a/box/local_checks.log)

The 166 Hopper tests, actual G parity and soak, driver clock attribution,
backend latencies and physical stop path remain unverified. No VM or judge
commands ran. The only Git write was the local SGLang commit and its staging.
