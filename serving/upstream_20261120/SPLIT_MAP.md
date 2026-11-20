# Split map: the serving patch as independent SGLang pull requests

Written 2026-11-20 (UTC) by the research sub-agent. Analysis only: no git write, no okc, no VM, no builds, no test runs.
Patch: `serving/m0e_v2i_20261118/G/patch.diff`, md5 `e1b9dd258d5093b92840c86a7c6576ac` (matches `G/MD5SUMS:388`), 251,929 B,
5,244 lines, 26 files, +4,504 / -166, base SGLang `297e54fd` (v0.5.23).
`P:n` = line n of that `patch.diff`. MEASURED = read from a named result file or log; CLAIMED = the builder's estimate or my
inference, basis named. Gains are judge ratios vs stock (the 1.0 line of `okc serve`), not seconds.

## Answer

The patch is eleven stacked ideas, not one. The seven that stand on their own, in the order we would send them:

| # | PR | Size (added lines, approx.) | Needs | General or Muse-only | Measured gain, whole-score |
|---|---|---:|---|---|---|
| 1 | Scheduler poll: size exchange over the TP shared-memory ring (D1) | ~64 in 4 files | none | **General SGLang** (any TP>1 server) | none at the judge (D check = B); 796 -> 674 us per poll on a CPU Gloo rig |
| 2 | DFLASH host-side prep + sampling (D2, D3) | ~60 net (-116/+41, -/+19) | none | **General** (any DFLASH model) | none at the judge (D check = B); 129 -> 35 us per prepare at 32 requests (RTX) |
| 3 | Row-sharded MoE pooler/unpooler in prefill (v2g) | ~190, no CUDA | none (works on stock Marlin) | Muse-only code, general technique | **+7.1 %** (1.1705 -> 1.2534), isolated by two scored runs |
| 4 | Fast NVFP4 MoE: WGS kernel, packing, admission, self-test, hook, allocator order (v2d) | ~2,900 (3 k with CUDA) | none | Muse-shaped (hard-coded 32 experts, 4096, top-8, SM90a); technique general | 1.1251 whole (1.0988 before the allocator fix), mixed with the allocator fix |
| 5 | Regroup large prefill MoE calls by expert + tiled planner (v2e + A) | ~470 + ~140 | #4 | Muse-shaped | v2e **+4.0 %** scored (1.1251 -> 1.1705); A only **+1.5 % at c16 on one check** |
| 6 | GPU-resident planning + grouped projection kernel (B) | ~500 | #4, #5 | Muse-shaped, SM90a | **A+B +10.9 %** scored (1.2534 -> 1.3898); B alone only on one H200 layer (1.30-1.36x) |
| 7 | Row-sharded residuals, pooled norm, owned-row router exchange (E, F, G) | ~190 + ~19 + ~75 | #3 (and #4 for G's tested path) | Muse-only | E **+0.8 %**; F **no measurable change**; G **+2.9 %** (G's run also holds D and F) |

Sizes are the lines each stage adds in its own patch (`tests/*.diff` or a diff of consecutive candidate patches), so
they overlap where a later stage rewrites an earlier hunk (E rewrites some of #3's lines).

What this means for upstream:
- **PRs 1-2 are the only general ones, and they have no end-to-end gain.** They are small enough to be a first, low-risk review,
  but a maintainer will ask for a serving benchmark we do not have. Say so in the PR; do not claim the +0.1-0.8 % the D report
  projects (CLAIMED, `D/evidence/sensitivity.csv`).
- **PR 3 is the best first Muse PR**: ~190 lines, no kernel, no build, no env dependency on the other work, and a large isolated gain.
- **PR 4 is the hard one.** ~3,000 lines including ~1,500 lines of CUDA derived from public challenge entries, an out-of-tree
  `load_inline` build, and a load-time self-test. It needs an RFC/issue before code.
- **PRs 5-7 are strictly sequential.** They edit the same functions (`_forward_experts`, `_reduce_and_unpool`, `forward`), so
  they cannot be reordered or sent in parallel.
- The existing candidate patches are already the series: **v2d `11cb23e8` -> v2e `eaeb7407` -> v2g-r1 `b74ab508` -> A `fcaab758`
  -> B `8f971337` -> E `01647ff4` -> F `da69eb74` -> G `e1b9dd25`**, plus D `10c0c083` on B. Each per-PR diff is a diff of two
  of these patches; no hunk surgery is needed (see "How to regenerate each delta" at the end).
- Everything must be rebased: the base is v0.5.23 (`297e54fd`), not main. Main already has `shard_token_rows`,
  `all_gather_token_rows`, `reduce_scatter_token_rows` in `layers/layernorm_sp.py` at `48e35583`, so the 58 added lines at
  `P:20-95` vanish from PR 3 (they were backported byte for byte, `m0e_v2g_20261116/REPORT.md` section 1).

## Judge results behind the gains

All ratios are `frontier.score` of the scored run unless marked "check". Scored runs were 8 x H200 TP8/EP8, same harness.

| Step | Score | Per load (c1 / c4 / c16 / c32) | File and lines |
|---|---:|---|---|
| v2c (kernel, allocator bug) | 1.0988 | 1.178 / 1.1251 / 1.0278 (excluded) / 1.0701 | `m0e_v2c_20261111/scored_run_8439879335a2402c_20261112T234649Z.json:51-78` |
| v2d (+ allocator order) | 1.1251 | 1.162 / 1.1242 / 1.1171 / 1.0978 | `m0e_v2d_20261113/scored_run_d491aa678105471b_20261113T084649Z.json:46-73` |
| v2e (+ regroup) | 1.1705 | 1.198 / 1.1553 / 1.1738 / 1.1552 | `m0e_v2e_20261114/scored_run_b304bc7313624747_20261116T095651Z.json:40-73` |
| v2g-r1 (+ row-sharded projections) | 1.2534 | 1.2685 / 1.2614 / 1.2493 / 1.2345 | `m0e_v2g_20261116/scored_run_711ba70c366e4e05_20261117T043638Z.json:40-73` |
| B (= r1 + A + B) | 1.3898 | 1.393 / 1.3999 / 1.4027 / 1.3639 | `m0e_v2i_20261118/B/scored_run_618b1e31014e4d87_20261118T084836Z.json:40-73` |
| E (= B + boundaries) | 1.4013 | 1.38 / 1.4098 / 1.4223 / 1.3935 | `m0e_v2i_20261118/E/scored_run_667b18cbe25644c2_20261119T045023Z.json:40-73` |
| G (= E + D + F + G) | 1.4421 | 1.3984 / 1.4641 / 1.4644 / 1.4425 | `m0e_v2i_20261118/G/scored_run_50d1df87aea24494_20261120T072535Z.json:40-73` |

Checks (c16 only, `at_stock_point`, one run each, different nodes, so stock's own point moves between files):

| Check | at_stock_point | tok/s/GPU | File and line | Compared with |
|---|---:|---:|---|---|
| v2e probe | 1.156 | 14,354.7 | `m0e_v2e_20261114/probe_check_8b42cf39f9df41f2_20261115T154617Z.json:233` | |
| v2g (pre-fix md5 047ddc3b) | 1.235 | 15,197.1 | `m0e_v2g_20261116/check_dec1e8f94b8f4db1_20261116T233104Z.json:229` | v2e probe +6.8 % |
| v2g-r1 | 1.240 | 15,146.4 | `m0e_v2g_20261116/check_eaba435e09d74f2c_20261117T094514Z.json:234` | |
| A | 1.258 | 15,398.8 | `m0e_v2i_20261118/check_9b7df156e12747b2_20261119T145531Z.json:235` | r1 check +1.5 % |
| D (on B) | 1.363 | 16,742.1 | `m0e_v2i_20261118/D/check_b371cf45e5084306_20261119T202530Z.json:237` | B scored c16 rung 16,837 (`D/STAGES.log`): -0.6 %, equal |
| E + chunk 8192 (not scored) | 1.436 | 18,156.9 | `m0e_v2i_20261118/E/check_chunk8192_af19d7080ea74cf1_20261119T221531Z.json:256` | not a feature of this patch |
| F (E + D + F) | 1.406 | 17,320.9 | `m0e_v2i_20261118/F/check_d07a9458f40a447d_20261120T000532Z.json:242` | E scored c16 rung 17,314 (`F/STAGES.log`): equal |

Caveats that matter for PR text: (1) the judge's own noise for serving is not known; for kernel boards it is 1-2 %, so A's +1.5 %
and E's +0.8 % are not safe to claim as isolated gains. (2) Agreement with stock passed at every scored load and every check
(prefill KL 0.048-0.059). (3) Memory ended 0.8-1.1 GB below stock on every run since v2d. (4) Every claim above is at TP8/EP8 on
H200; no other topology or GPU was ever run for these gains.

## Features, one by one

### PR 1. Scheduler poll: payload length over the TP shared-memory ring (D1)

- **Files and hunks (G patch):** `utils/common.py` `P:4794-4850` (`broadcast_pyobj` gains `size_exchange=`; +13/-10);
  `distributed/device_communicators/shm_broadcast.py` `P:4851-4936` (`MessageQueue.supports_size_exchange`, `acquire_write/read(timeout=)`,
  `broadcast_size`; +31/-2); `distributed/parallel_state.py` `P:4937-4952` (`gloo_timeout` attribute; +5);
  `managers/scheduler_components/request_receiver.py` `P:4953-4990` (+15). About 64 added lines.
- **What it does:** with static TP and an all-local queue, the 8-byte payload length that every empty poll broadcast over Gloo now
  goes through the group's existing shared-memory ring. Non-empty requests still use the original pickle + Gloo payload.
- **Gain:** MEASURED locally only, eight Gloo processes on 4 CPUs: empty poll plus the following MIN 796 -> 674 us, one request
  978 -> 850, batched 939 -> 817 (`D/evidence/poll-times.csv`, `D/REPORT.md` table). **At the judge: none detected**, D check c16
  16,742 vs B scored 16,837 tok/s/GPU. Only in combination with D2/D3 in that check.
- **Depends on:** nothing.
- **Scope:** general SGLang. Helps every server with TP>1 and a static topology; no model is named.
- **Reshaping for upstream:** (a) `_ordered_stores = platform.machine() in ("x86_64","amd64")` is a guess at memory ordering, so a
  maintainer will want a real fence or a documented guarantee; (b) the paired shape (ring slot plus Gloo fallback) needs a clear
  owner for failure modes (peer death surfaces later than a socket error, `D/REPORT.md` risk list); (c) a CPU benchmark script in
  `benchmark/` or a test, since it has no end-to-end number; (d) rebase on main, where the receiver code may have moved.
- **Tests that cover it (outside the patch):** `D/tests/mq_probe.py`, 144 request and transport cases per rank at 2, 4 and 8 ranks,
  real Gloo and a real queue, a subgroup with global source rank 1, timeouts in both directions (`D/evidence/mq-final/summary.json`);
  the SGLang suites for topology run in `D/evidence/upstream-topology.log` (73 tests + 13 subtests, stage 1).
- **Real-weights / H200:** not applicable; never run on an 8-GPU scheduler.

### PR 2. DFLASH host-side work: KV preparation and verify sampling (D2, D3)

- **Files and hunks:** `speculative/dflash_info_v2.py` `P:4991-5189` (+41/-116: drops the `_prepare_*` scratch buffers and
  `_ensure_prepare_length_buffers`, builds the pair of length arrays once, skips the plan stream and allocator when no growth is needed);
  `speculative/dflash_utils.py` `P:5190-5244` (+19/-17: broadcasts the temperature across verify positions, skips the row mask for a
  known uniform top-k).
- **What it does:** removes three scalar CPU tensor assignments per request and redundant tensor materialisation in the DFLASH draft
  step. Same RNG, same tie handling, same allocator calls when growth is needed.
- **Gain:** MEASURED locally only (RTX 5070 Ti): prepare 31 -> 23 us (1 request), 129 -> 35 us (32, growing), fully reserved 122 -> 16 us;
  probability helper 2,335 -> 2,330 us at c32, i.e. nothing (`D/evidence/dflash-times.csv`; the c32 helper is GPU-bound, 5x its
  bandwidth floor, `D/REPORT.md`). **Judge: none detected.** D3 is too small to stand alone: fold it into D2 or drop it.
- **Depends on:** nothing.
- **Scope:** general SGLang (DFLASH speculative decoding; any model using it).
- **Reshaping:** a maintainer will compare the removal of the persistent scratch buffers with the per-step `torch.tensor(...,
  pin_memory=True)` now done each step (`P:5140-5144`); show a decode benchmark under real DFLASH load. Rebase.
- **Tests:** `D/tests/draft_probe.py` (126 cases + 2 allocator-failure controls), `D/tests/sample_probe.py` (150 cases,
  exact equality vs parent, FP64 ratio 1.0), `D/tests/dflash_integration.py` (48 probability, 12 selector with the real accept kernel,
  10 target-only graph-pool, 48 settled + 6 queued preparation cases). All synthetic single-device.

### PR 3. Row-sharded MoE pooler and unpooler in TP prefill (v2g)

- **Files and hunks:** `models/muse_spark.py`: constant + `_row_shard_gemm` `P:4300-4334`; `_row_shard_sizes` `P:4353-4362`;
  flag `_row_shard_projections` `P:4363-4377`; `_forward_tp` gate/branches and `_runs_row_sharded` `P:4378-4449`; pool branch
  inside `_forward_experts` (the `elif row_shard:` block, `P:4526-4553`, before F's norm edit); `ForwardMode` import
  `P:4284-4299`; `_log_row_shard_summary` `P:4761-4790`. `environ.py` +3 lines (`SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ`).
  `layers/layernorm_sp.py` `P:20-95` is **not needed on main** (already there). Exact delta: diff `m0e_v2e_20261114/patch.diff` against
  `m0e_v2g_20261116/patch.diff` (+131/-3 in the model, +58 backport, +3 env).
- **What it does:** in a TP EXTEND pass of 4,096 tokens or more, each rank pools its T/8 rows and all-gathers `[T, 4096]`; the expert
  all-reduce becomes a reduce-scatter by rows; each rank unpools its rows and all-gathers `[T, 8192]` before the MoE returns. Every
  row is computed once instead of 8 times. `_row_shard_gemm` keeps cuBLAS's reductions in FP32 so the shard GEMM matches the
  replicated one (a first draft failed this by 11 of 50 cases, `m0e_v2g_20261116/REPORT.md` section 3).
- **Gain:** MEASURED, isolated: scored v2e 1.1705 -> v2g-r1 1.2534 (+7.1 %), c1 +5.9 %, c32 +6.9 %; the check of the pre-fix md5
  gave 1.235 vs the v2e probe 1.156 (+6.8 %, `check_dec1e8f...json:229`). Pre-fix and r1 differ only in `_row_shard_gemm`. First-turn
  TTFT p90 at c1 8.369 -> 7.659 s (v2e scored `:248`, r1 scored `:244`). This number already contains #4 and #5 underneath it in our
  lineage; on stock Marlin the gain was never measured.
- **Depends on:** none in code (the gate reads `pre_expert_proj`, TP, BF16, EXTEND). Not tested on stock Marlin without the fast MoE, so
  the upstream PR needs a stock-Marlin run to be honest about its gain.
- **Scope:** Muse Spark only (the replicated `[*,8192] <-> [*,4096]` projections). The technique is already upstream's sequence-parallel
  prefill; this is a narrower application.
- **Reshaping:** (a) `_row_shard_gemm` flips the process-global `torch.backends.cuda.matmul` flag around each call and restores it;
  correct but fragile (not thread safe, and does not reach CuTe-DSL kernels on Blackwell, `PR_DESCRIPTION.md`); prefer an explicit
  FP32-accumulation GEMM entry or an upstream cuBLAS policy knob; (b) env var `..._ROW_SHARDED_PROJ` default-on becomes a server arg or
  heuristic on main; (c) the startup summary line and the class-level `_row_shard_sizes` set exist only for log evidence: drop;
  (d) the path runs on every non-CPU device (ROCm, Blackwell) with no hardware proof: gate to CUDA or test it.
- **Tests:** `m0e_v2g_20261116/tests/`: `rows_cpu.py` T1 (9 cases, W = 2/4/8, every residue of T mod W, 5 planted defects caught),
  `forward_tp_image.py` T2 (11), `gemm_shard_image.py` T3 (5: 0 differing elements at 25 sizes x 2 GEMMs x 8 shards),
  `gemm_capture_image.py` T3c (7), `capture_image.py` T7 (5, real `BreakableCUDAGraphCapture`), `identity_cpu.py` (8), 13 negative controls
  NG1-NG13. No NCCL with 8 ranks locally; the judge was the first real 8-rank run.

### PR 4. Fast NVFP4 MoE: kernel, packing, admission, self-test, hook (v2d)

- **Files and hunks:** new package `layers/moe/muse_spark_wgs/`: `__init__.py` `P:96-131`; `admission.py` `P:132-608`; `build.py` `P:609-809`;
  `csrc/wgs_api.h` `P:810-826`, `wgs_common.cuh` `P:827-1101`, `wgs_kernel.cuh` `P:1276-1450`, `wgs_launch.cu` `P:1451-1531`,
  `wgs_pipeline.cuh` `P:1532-2264`; `packing.py` `P:2402-2778`; `runner.py` chunk loop and scratch `P:3122-3344`; `selftest.py` `P:3537-3974`.
  Wiring: `layers/muse_spark/muse_spark_fp4_moe.py` the `fast_moe` attribute, counter and dispatch, `P:4001-4028` and the
  `fast_moe.forward` branch `P:4043-4051`; `layers/muse_spark/muse_spark_nvfp4_moe.py` the whole diff `P:4116-4257` (`_process_weights_for_marlin`
  hook, online-update policy, `restore_weights_before_loading`, `_fast_moe_eligible`, `_prepare_fast_moe`); `environ.py` 4 lines
  (`SGLANG_ENABLE_MUSE_SPARK_FAST_MOE`); `managers/scheduler.py` `P:4258-4271` and `models/muse_spark.py` `log_startup_summary` `P:4735-4760`
  (log only). About 2,900 added lines (v2d is 2,794 in the package + 121 elsewhere).
- **What it does:** at load, each NVFP4 Marlin experts layer is repacked losslessly into one bank (codes and FP8 scales only permuted),
  checked against an FP64 reference on synthetic routes, and if it passes, served by an SM90a WGMMA kernel that fuses gate/up, SiLU,
  down, the post-expert norm and the top-8 sum in one cooperative launch (chunks of 384 tokens). Failing layers keep stock Marlin. The
  allocation order (banks first on an emptied cache, `empty_cache()` after the checkpoint tensors are freed) removes a 232 MiB-per-layer
  allocator strand.
- **Gain:** MEASURED whole: scored v2d 1.1251 (c1 1.162, c32 1.0978), memory 0.1-1.2 GB below stock. The kernel and the allocator fix
  cannot be separated at the judge: v2c (kernel, strand present) scored 1.0988 with c16 excluded because the KV pool shrank 36 %
  (1.20 M vs 1.89 M tokens, `dev/kb/serving.md` 2026-11-12/13); the fix moved weight memory 82.16 -> 68.67 GB and gave +2.4 %.
  Single-H200 memory evidence: stranded 97.7 MiB stock, 2,652.6 MiB v2c, 3.6 MiB v2d (`h200/results/m0e_20261113T051840Z/raw_results/60_memory/MEMORY.md`).
  The allocator ordering only matters because this PR's new bank layout creates the strand; on stock Marlin alone it is 97.7 MiB, so it
  belongs inside this PR, not before it. Decode-vs-prefill split of the gain was never measured (CLAIMED: c1 is decode-heavy).
- **Depends on:** nothing in SGLang; needs `eager_on_graph` etc. only from PR 5.
- **Scope:** CUDA SM90 only, Muse Spark NVFP4 EP8 shapes only (32 local experts, 4096/4096, top-8, group 16, BF16). The idea (W4A16 WGMMA
  MoE with fused norm + weighted sum) is general; the code is not. Does not help other models without a new kernel build.
- **Reshaping (largest list):**
  1. **Kernel placement.** The CUDA is concatenated by `build.py` and compiled with torch `load_inline` in a child process under a
     1,200 s deadline (`P:609-809`). Move to SGLang's JIT kernel package (`sglang.kernels.jit.load_jit`, `kernels/jit/csrc/muse_spark/`,
     as `PR_DESCRIPTION.md` already proposes) or `sgl-kernel`; drop the child process, deadline and `os._exit` hang watchdog
     (`admission.py` `P:529-540`).
  2. **Env var to config.** `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE` default-on exists because the challenge forbids launch flags; upstream
     wants a server arg or `--moe-runner-backend` value.
  3. **Self-test to unit tests.** `selftest.py` (432 lines, FP64 reference, bounds `MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)`, `MIXED_BOUND = 2**-4`
     calibrated on 21 real-weight items) is a runtime gate sized for a hidden-test judge. Keep a small sanity check; move the statistics to
     `test/registered/`.
  4. **Online-update policy.** Every rank refuses online weight updates on any GPU when the switch is on (`P:4116-4257`); this was a PR-quality
     compromise (rank-uniformity). Upstream should re-admit after an update or share a cleaner refusal.
  5. **Attribution.** The CUDA and the chunk loop derive from keell0renz/muse-open-kernel-challenge (Apache-2.0) with alygg77 and vjeux
     notices (`P:96-131`); `wgs_pipeline.cuh` `P:2213` credits an idea to zhebrak. This needs a maintainer-visible provenance statement
     (see `RESEARCH_contrib.md`, not read by this report).
  6. **Layout-preserving junk.** Unused scratch regions and unused CUDA fields are kept so the compiled bytes stay identical for the
     device proof (`runner.py` `_make_scratch`, `PR_DESCRIPTION.md` "Later work"): remove and re-qualify.
  7. Split into two PRs: 4a = package without model wiring (`build`, `csrc`, `packing`, `runner` chunk loop, tests, off by default);
     4b = admission, self-test, quantization hook, update policy, allocator order, model switch. 4a is pure addition; 4b is the risk.
- **Tests (outside the patch):** `m0e_v2g_20261116/tests/fixtures_cpu.py` 117 cases (packing round trips and mutants, fault injection, weight
  lifecycle, online updates through the real update guard, 14 simulated rank kinds, ROCm refusal, allocation order); `prove_device_code.py`
  (compiled input identical, 19/19); `finalize_gpu.py`; companion SGLang-style registered tests drafted for `test/registered/` (8 files, 968 lines:
  `kernels/ops/moe/test_muse_spark_wgs.py`, `unit/layers/moe/muse_spark_wgs/test_{admission,lifecycle,packing,runner_dispatch,selftest_launches,
  selftest_stats}.py`, `unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py`; 141 GPU cases passed on one H200 for v2c, 72 CPU cases on
  v2g); the real-weight stage 3 on H200 for v2d: 20/20 held-out (layer, rank) items fast, 0 fallback, planted defects caught at >= 3.38x
  (`dev/kb/serving.md` 2026-11-13). Real-weight proof for later stages exists only as noted in each section.

### PR 5. Regroup large prefill calls by expert, with the tiled planner (v2e + A)

- **Files and hunks:** `runner.py` regroup half `P:3345-3536` (`RoutePlan`, `regroup_min_tokens`, `count_routes`, `plan_routes`,
  `copy_route_rows`, `run_regrouped`, `_regroup_pass`); `finalize.py` `P:2265-2401` (the Triton per-token sum, the v2e part is ~89 lines;
  B adds 44); `route_plan.py` first half `P:2792-2906` (A's tiled counting sort: `_count_tiles`, `_init_rows`, `_scatter_tile`, `_prefix_tiles`,
  `count_tiles`, `make_rows`); `selftest.py` `check_regroup`/`regroup_statistic` `P:3748-3773`; `admission.py` `_check_regroup` `P:325-344`;
  `fp4_moe.py` imports `P:3979-4000`, `_takes_large_call_node`, `_large_call_node`, `_marlin_finalized` `P:4066-4115`, large-call branch
  `P:4033-4042`; `models/muse_spark.py` nothing. v2e delta = +369 lines in the package, +79 in `fp4_moe.py`, +3 scheduler, +16 model;
  A delta = +121 `route_plan.py`, +21/-4 `runner.py`.
- **What it does:** a prefill call of at least 8,192 tokens (4 full 64-row jobs per expert on average) sorts this rank's routes by local
  expert into 64-row slots and runs the same kernel on 384 rows at a time, so each expert's weights stream once per 64 routes instead of
  once per 384 tokens (about 43x fewer reads at 16K). The call runs as one eager node of the breakable prefill graph, with a capture
  stub. A replaces v2e's long chain of PyTorch ops (70 device activities at 16K) with a tiled count/scan/scatter in 5 activities.
- **Gain:** v2e MEASURED, isolated: 1.1251 -> 1.1705 (+4.0 %), most at c16/c32 (+5 %); first-turn TTFT 0.90x of stock in the probe check.
  A: **not isolated**. MEASURED locally: planner 285.5 -> 69.6 us at 16K (4.10x), allocation peak 7.39 -> 1.85 MB (`A` `evidence/local_summary.csv`);
  at the judge only one check, c16 1.258 vs r1's 1.240 (+1.5 %); the A report CLAIMS 0.55-0.71 % raw throughput. H200 caution:
  the v28 speed run for v2e was power-capped and marked INVALID; regroup lost on board-like skew (0.91x) and won on uniform/real routing
  (1.53-1.68x) (`dev/kb/serving.md` 2026-11-16). Stage 3 for v2e failed on a no-op harness plant, later set aside by an erratum.
- **Depends on:** PR 4. Fold A into this PR; as a separate PR it is +140 lines for +1.5 % of one check.
- **Scope:** Muse-shaped (the kernel and 64-row job size); the regroup idea would help any EP MoE that streams weights per chunk, but is not
  portable without a kernel that takes a regrouped layout.
- **Reshaping:** `eager_on_graph` node with a host sync per MoE call (route counts) is the thing PR 6 removes; upstream may ask for the PR 6
  design first. Move `REGROUP_FAILED`/`_SHARED`/`_REGROUP` module registries into a layer-owned object; remove the load-time regroup
  statistic in favour of unit tests.
- **Tests:** `m0e_v2e_20261114/tests/regroup_cpu.py` (40 cases), `node_image.py` (cpu 13, gpu 5; real `BreakableCUDAGraphCapture`, replay bit-equal),
  `finalize_gpu.py` (7, Triton bit-equal to stock's finalize), `replay_alloc_gpu.py` (M4: 17.9 MiB reserved-minus-allocated on 4 layers);
  A: `m0e_v2i_20261118/tests/plan_gpu.py` (68 planner cases equal to r1, including tile tails, skew, both sides of the scan limit),
  `forward_gpu.py` (6 integrated calls, strided ids, int64 fallback), `hopper_compile.py` (4 Triton programs to Hopper cubins). No H200 run of A.

### PR 6. GPU-resident planning and grouped projection kernel (B)

- **Files and hunks:** `csrc/wgs_grouped.cu` `P:1102-1275` (168 lines, new); `csrc/wgs_pipeline.cuh` `P:2011-2019, 2156-2173` (+25/-3);
  `csrc/wgs_api.h` `P:825-826` (+2); `build.py` `P:644, 652` (+2/-1: part list and function table); `finalize.py` `P:2288-2289, 2316-2357` (+44/-2);
  `route_plan.py` second half `P:2908-3121` (+216: `_leaf_bounds`, `_count_leaf_tiles`, `_choose_pass`, `_init_pass_rows`, `_scatter_leaf_tile`,
  `compatible_leaves/rows`); `runner.py` `_run_device_grouped` `P:3438-3448, 3452-3483` (+43). About 500 added lines.
- **What it does:** counts, leaf counts and pass bounds stay on the GPU (no count D2H, no per-chunk `.item()`); a fixed-grid gather feeds two grouped
  NVFP4 projections (gate/up, then down) that replace about 46 cooperative launches at uniform 16K with 2, each CTA owning a 64 x 256 output tile and
  folding the original stream-K partials in A's order, so results are bit-identical to A. General A planner is the fallback above 64 leaves.
- **Gain:** MEASURED, judge, **A+B together**: scored 1.2534 -> 1.3898 (+10.9 %), c1 first-turn p90 7.66 -> 6.52 s (`B` scored `:251` vs r1 `:244`).
  MEASURED, one H200, real layer-59 weights, B vs A: 1.30-1.36x per full MoE call at 8K/16K, 72 of 72 comparisons bit-equal, 2,000-replay soak clean,
  +237 MB transient (`h200/results/m0eb2_20261118_measure/decision.json:5-10`, `serving.md` 2026-11-18). The judge gain exceeded the microbenchmark
  (about 4 ms vs 1.7 ms per large call); CLAIMED cause: no host sync lets the CPU run ahead. B alone is **not** isolated at the judge.
- **Depends on:** PRs 4 and 5 (extends their kernel, planner and runner).
- **Scope:** Muse-shaped, SM90a only; the lesson (no host sync per MoE call in prefill) is general.
- **Reshaping:** a new CUDA kernel with its own shared-memory barrier schedule (`B/REPORT.md`: barrier behaviour across real Hopper warps was a hardware question) means the PR needs H200 CI coverage upstream may not have for this model; `wgs_pipeline.cuh` edits mix B code with the earlier derived text. Move into the JIT package like PR 4; split
  Triton planner from CUDA (the planner can be unit-tested on CPU/RTX; the kernel only on H200).
- **Tests:** `B/tests/grouped_gpu.py` (162 maps equal to an independent CPU oracle, 9 integrated forwards, 155,975,680 gathered words, graph replay),
  `persistent_cpu.py` (141,696 tile/channel assignments, 4,534,272 stage copies, 7 mutations rejected), `arithmetic_gpu.py` (262,144 values per phase
  equal to A), `plan_limits_gpu.py` (64-to-128-leaf fallback, 180,480 tokens), `triton_compile.py` (11 SM90 cases), plus the H200 decision run above.
  Not covered: eight-rank behaviour of B's kernel and Hopper barrier timing under replay beyond the one-GPU soak.

### PR 7a. Row-sharded residual boundaries (E)

- **Files and hunks:** `models/muse_spark.py`: `should_skip_mlp_all_reduce`, `get_lora` imports `P:4276-4299`; `row_sharded_output` in attention
  `P:4335-4352`; `total_rows` in `MuseSpark1xMoE.forward` `P:4378-4396`; `keep_local` in `_reduce_and_unpool` `P:4397-4449`; `_forward_experts`
  `total_rows` plumbing `P:4450-4525`; decoder layer `P:4604-4644`; model `_row_sharded_boundaries` init with a startup `all_gather_object`
  vote `P:4645-4673`; model `forward` `P:4674-4729`; boundary startup line `P:4740-4747`; `environ.py` +1.
  Exact delta: `G/tests/boundaries.diff` (+191/-22).
- **What it does:** in prefill EXTEND of 4,096 rows or more, each rank keeps only its token rows of the FP32 residual; attention gathers its
  BF16 input, runs in full and reduce-scatters its output; the norms run on owned rows; FFN rows are gathered once for the router. DFLASH taps are
  packed and gathered once.
- **Gain:** MEASURED but thin: scored B 1.3898 -> E 1.4013 (+0.8 %); c16 +1.4 %, c32 +2.2 %, c1 -0.9 % (acceptance 3.9 vs 4.1, decode noise per the KB);
  first-turn p90 c1 6.522 -> 6.277 s (`B` `:251`, `E` `:251`), c16 61.184 -> 58.955 s (`:281`). One run each. Local: boundary kernels 4.248 -> 0.552 ms at 16K
  (RTX, `E/evidence/boundary_results.json`). H200 profile never ran (spot capacity).
- **Depends on:** PR 3.
- **Scope:** Muse-only; the technique is upstream's SP prefill specialised to this model.
- **Reshaping:** the startup `all_gather_object(_split_bf16_router_supported())` vote is a collective in model `__init__`; replace it with a config fact.
  Eligibility list is long (LoRA, DP attention, CP, SP, DFLASH tap order, BF16 only): needs an explicit "not supported with ..." message. Env var to server arg.
  Given the +0.8 %, upstream may reject the complexity on its own: ship together with 7b and 7c as one "sequence-parallel Muse Spark prefill" PR
  (~290 lines in one file).
- **Tests:** `E/tests/rows_integration.py` (8 real Gloo ranks, 4,095/4,096/4,101 rows, heterogeneous-rank admission, DFLASH tap order, 4 planted layout
  faults), `rows_capture_gpu.py` (breakable backend at 4,095/4,096/8,192/8,193, 24 interleaved replays), `boundary_gpu.py` (3 row counts, bit-equal slices,
  FP64 ratio), `router_local_gpu.py` (the rejected shorter-GEMM router, kept as a negative control). Real-weight, 8-rank NCCL, soak: not run (soak waived).

### PR 7b. Pooled RMSNorm on owned rows (F)

- **Files and hunks:** `models/muse_spark.py` `P:4526-4553` (the `pooled_rows = pre_expert_norm(pooled_rows)` block and `pre_expert_norm=` pass-through at `P:4600`);
  +19/-8 (`G/tests/norm.diff`).
- **What it does:** normalise the BF16 pool output before the gather instead of the gathered rows, for the NVFP4 Marlin path.
- **Gain:** MEASURED locally: 0.353 -> 0.049 ms at 16K, bit-identical BF16 (151,027,712 values, `F/evidence/norm_probe.json`). **Judge: none detected**
  (F check c16 equal to E scored). CLAIMED +0.3 % (`F/evidence/sensitivity.csv`, partial exposure).
- **Depends on:** PR 7a. **Scope:** Muse-only. **Reshaping:** fold into 7a; as its own PR it has no measured value.
- **Tests:** `F/tests/norm_probe.py`, `composition.py`, `rows_integration.py` (each token normalised exactly once; the 4,101-token case gives the owning rank 513 rows).

### PR 7c. Owned-row router logits exchange (G)

- **Files and hunks:** `models/muse_spark.py` `_owned_router_logits` `P:4454-4479`; `router_buffer` plumbing `P:4378-4396, 4487-4522, 4562-4591, 4604-4644, 4674-4729`
  (+75/-5 in the file; exact delta `G/tests/router.diff`, +74/-12).
- **What it does:** each rank copies its own rows into a zero-filled `[T, H]` BF16 buffer (allocated once per forward), runs the **unchanged full-M router GEMM** on it
  on the side stream, keeps its own FP32 logit rows and gathers only those (14 MiB per rank at 16K instead of 224 MiB of BF16). Bit-exact by construction (M and row
  positions unchanged).
- **Gain:** MEASURED at the judge but mixed with D and F: scored E 1.4013 -> G 1.4421 (+2.9 %), c4 +3.9 %, c16 +3.0 %, c32 +3.5 %, c1 +1.3 %; first-turn p90 c16
  58.955 -> 56.775 s (`E` `:281`, `G` `:287`), c1 6.277 -> 6.022 s. D and F were measured as ~0 (checks), so G is the likely source (inference, not isolated).
  Local: 4.053 -> 3.359 ms per 16K pool+router region on RTX with copy stand-ins for the network (`G/evidence/replicate/router_overlap.json`). Prediction was CLAIMED
  +2.58 %; measured +2.9 %.
- **Depends on:** PR 7a (needs `total_rows`, row-owned `hidden_states`, `all_gather_token_rows`) and PR 7b's pooled-row norm for the G measurement.
- **Scope:** Muse-only. The idea (exchange logits, not activations) is general to sharded MoE routers.
- **Reshaping:** it does full router GEMM work on mostly zero rows to keep cuBLAS's reduction identical (Opus review, `G/REVIEW_opus.md`): a maintainer will see
  wasted compute and a 256 MiB buffer. The alternative that runs a shorter router GEMM on owned rows changed two top-8 sets and eleven ordered top-8 lists in E's experiment (`E/REPORT.md`, `E/evidence/router_local/router_results.json`),
  so the PR must state the trade and keep M = T. Bit identity on sm_90 is unmeasured. `record_stream` and side-stream join make the launch order subtle.
- **Tests:** `G/tests/router_gpu.py` (16 split + 4 native cases with real gate tensors from layers 0/30/59, FP32 logits, weights, ordered IDs, packed IDs bit-equal),
  `router_replay.py` (2,000 queued replays at each of 4,096/4,097/8,192/8,624/16,384 rows), `rows_integration.py` (TP4 and TP8 Gloo with a partial last rank),
  `rows_capture_gpu.py` (8,000 model replays on the breakable backend), `router_overlap.py`/`router_cost.py` (timing). Not run: 8-rank CUDA NCCL, real-model agreement
  beyond the judge's own check, H200 replay soak (waived).

## Dependency graph

```
PR1 D1 (poll)          independent
PR2 D2/D3 (DFLASH)     independent
PR3 v2g rows ───────────────────────────────┐
PR4 v2d fast MoE ── PR5 v2e + A ── PR6 B    │
                                            └── PR7a E ── PR7b F ── PR7c G
```
PR3 and PR4 touch different files except `models/muse_spark.py` (`log_startup_summary`, a log hook) and `environ.py`; they conflict only
textually. PR7c's measured gain was taken on top of PR4-6, but the code needs only PR7a.

## Suggested order

1. **Issue / RFC first** (no code): link the three judged runs, say that the work is Muse-Spark-only except PRs 1-2, and ask whether a
   300-line model PR, a 3 k-line kernel PR and JIT placement are welcome. Needed because PR 4 is big and carries third-party kernel origins.
2. **PR 1 (poll)** and **PR 2 (DFLASH)**: small, general, rebase-only. Expect "show an end-to-end number": we have none.
3. **PR 3 (row-sharded projections)**: no CUDA, biggest isolated gain, tests exist; first Muse review. Include a stock-Marlin and a
   non-Hopper statement.
4. **PR 4a then 4b (fast MoE)**: kernel and package first (additive, off by default), then wiring, self-test reduced to unit tests, update policy,
   allocator order.
5. **PR 5 (regroup + A)**, then **PR 6 (B)**: PR 6 is the biggest score gain (+10.9 % with A) and the riskiest kernel; send after reviewers accepted the
   kernel's form.
6. **PR 7 (E+F+G)** as one or as 7a, then 7c with 7b folded in: last, since it depends on every earlier model edit and E on its own is +0.8 %.

## What looks like challenge scaffolding, not product code

In the patch (`P:` = patch line):
- **NOTICE/attribution block** naming challenge repos (`P:96-131`, and one-line derivation headers in every csrc and package file). Needed for licence,
  but trim to what Apache-2.0 section 4 needs and the maintainers accept.
- **`load_inline` child-process build with a 1,200 s deadline, `StartupDeadline`, and the `os._exit` hang watchdog** (`build.py` `P:609-809`, `admission.py` `P:177-203, 529-540`):
  shaped by the judge's startup budget.
- **Default-on env switches** for all three features (`P:8-15`): no launch flags in the challenge.
- **Online-update refusal on every rank on any GPU** (`P:4116-4257`): a PR-quality compromise from the organizers' rules, with a rank-uniformity argument.
- **Load-time FP64 self-test with calibrated bounds** (`selftest.py` `P:3537-3974`, `admission.py` check orchestration): a runtime stand-in for a hidden test set
  (21 real-weight items). Becomes unit tests plus a small sanity check.
- **Startup summary lines and `log_startup_summary`** (`P:4258-4271, 4735-4790`, `admission.log_summary` `P:579-601`, class-level `_row_shard_sizes`
  and `_boundary_row_sizes`): exist to put evidence in the judge's truncated log; a three-line scheduler hook for a log line should not go upstream.
- **Layout-preserving unused fields and scratch regions** kept so the compiled bytes stay identical (`runner._make_scratch`, `wgs_pipeline.cuh` fields).
- **`layers/layernorm_sp.py` backport** (`P:20-95`): only because the base predates main; delete.
- **Module-level registries** (`_SHARED`, `_GIVE_UP`, `_MIXED`, `_REGROUP`, `_LEDGER`, `REGROUP_FAILED`): per-process state that exists for the load-time ledger.
- **Patch-size discipline**: the 400 KB limit and "one patch" constraint shaped the file layout (everything in one package, no `test/` files in the diff).
- **No test file is in the patch at all.** All 32 suites and 47 negative controls live in the packet directories (`*/tests/`), the 8 registered-style companion
  tests exist only for v2c/v2g (`m0e_v2g_20261116/tests/companion/test/registered/`), and none exists yet for A, B, E, F or G.
  Every PR needs its tests converted to `test/registered/` form, with the Gloo/RTX stand-in fixtures turned into CPU-only or H200-marked tests.

Not scaffolding (keep): the chunk loop, packing and its inverse, the finalize Triton kernel, A and B planners, `_row_shard_gemm` idea, the DFLASH and
poll changes, `router_buffer` logic.

## Evidence levels per PR (for the PR bodies)

| PR | Real checkpoint weights, one H200 | 8-rank judge | Soak (2,000 queued replays) | Agreement at judge |
|---|---|---|---|---|
| 1, 2 | no (not needed) | D check c16 only | n/a, no async code | passed |
| 3 | no | v2g check + scored | none recorded in `v2g/STAGES.log`; capture tests T3c/T7 only | passed |
| 4 | yes, stage 3: 20/20 (v2d) | scored | not stated for v2d (K1/K2 soak first ran in v2e's v28 job) | passed |
| 5 | v28: Part B PASS; stage 3 FAIL on a harness plant (erratum) | scored | K1/K2 clean | passed |
| 6 | one layer, 72/72 bit-equal, 2,000-replay soak clean | scored (with A) | yes, on B (`serving.md` 2026-11-18) | passed |
| 7a | no | scored | waived by Yannic (`E/STAGES.log:1`; no new kernel, only collectives) | passed |
| 7b | no | check only (then inside G's scored run) | waived (`F/STAGES.log`) | passed |
| 7c | real gate tensors from layers 0/30/59 on RTX only | scored | waived by Yannic (`G/STAGES.log:4`), stages 2-4 too | passed |

## How to regenerate each delta (read-only recipes)

Per-PR diffs are differences between two existing patches, never by hand-cutting `G/patch.diff`:
- PR 3: `m0e_v2e_20261114/patch.diff` -> `m0e_v2g_20261116/patch.diff` (without the `layernorm_sp.py` block).
- PR 4: `m0e_v2d_20261113/patch.diff` (md5 `11cb23e8`, 157,274 B) is the whole of it (plus the later `log_startup_summary` hook).
- PR 5 (v2e part): `m0e_v2d_20261113/patch.diff` -> `m0e_v2e_20261114/patch.diff`; (A part): `m0e_v2g_20261116/patch.diff` -> `m0e_v2i_20261118/patch.diff`.
- PR 6: `m0e_v2i_20261118/patch.diff` -> `m0e_v2i_20261118/B/patch.diff`.
- PR 1-2: `m0e_v2i_20261118/B/patch.diff` -> `D/patch.diff` (D is exactly the 6 files; B is a prefix of D).
- PR 7a-c: `G/tests/boundaries.diff`, `G/tests/norm.diff`, `G/tests/router.diff` (each was built as the delta between consecutive candidates; G also lists D).
Before sending any of them upstream, rebase on current main (not v0.5.23), re-run the rules in `AGENTS.md` for other people's projects (one feature per issue,
conflicts with `CONTRIBUTING.md`, OS support, maintainers' handling of similar outside PRs; never post, give Yannic a pre-filled link), and do not
paste any judge result files into a PR (they are our challenge evidence; quote only the ratios).

## Not checked by this report

- Whether upstream main still has the Muse Spark model and `eager_on_graph` as in `297e54fd` (no network used).
- Exact line counts per feature inside `models/muse_spark.py`; the E/F/G hunks overlap, so `P:` ranges there are approximate. Use the three `tests/*.diff` files.
- The final contribution norms and licence view: another agent writes `RESEARCH_contrib.md`.
- Anything about the decode board's own kernels (`problems/`); this map is the serving patch only.
