# M0e v28 box job: v27 plus the stock-path JIT warm-up and the E-D fix, on the v2e patch eaeb7407 (NOT RUN)

## 0. Result

- **Sealed at 08:10:28 UTC (2026-11-16):** PREREG `f15b42ac60753bfd934cc2f5b3bcf9ea`, PINS `b81c8bd692f8bef4b157a7746d4773d2` (53 lines), MD5SUMS `f2d98b1b511e53a6806fc13cfe87cfd8`
  (80 files). v27's seals still verify (e0b2cd08 / 7647a186 / 65db7d58), and v1-v26's.
- **The patch is v27's:** v2e `eaeb74070b41fcbaa84061d684799290`, STAGE 1 PASS recorded (the seal reads it).
- **Runner** `tools/run_tests_v28.sh`: **exit 0, `V28_SUITES PASS (67 of 67)`** (07:21:39-08:10:09 UTC), from a private mirror, pinned to CPUs 6,7,14,15
  (`taskset`, `nice -n 19`, `ionice -c 3`; every container through `tests/out/run_final/pinbin/docker`,
  `--cpuset-cpus=6,7,14,15 --cpu-shares=2`).
- **Seal negative control: 26/26** (`tests/out/seal_negative_control/`). The clean mirror reproduces the three md5s, and all 18 mutants are refused, the 6 on re-pinned or unchanged files also with the diff regenerated. They include the shared JIT cache removed, the jit stage moved after the stock stage, and a launcher cap that differs from the one PREREG names, both ways.
- **GO:** none in the packet. T3 reports Yannic's conditional GO for one start once v28 is sealed and Sol's light QA is
  clean.
- **Budget unchanged:** cap 60 GPU-min, worst case 59.0 (the stop plan and deadlines are v27's bytes); expected about
  25-30 GPU-min (CLAIMED).

## 1. Why v27's extension was INCOMPLETE (MEASURED, v27's run `h200/results/m0e_20261114T203045Z`)

| evidence | value |
|---|---|
| stock record | only the inputs of its first 2.35 s; no item finished; T = 753's U routes written (the timing blocks found them), 3,012's not |
| NVML, 23:13:30 to the kill at 23:17:16 | 3,007 MiB flat, 0 % utilisation, for about 226 s: CPU work |
| the work | the stock path's one-time nvcc build of `sglang.kernels.jit`'s Marlin MoE GEMM, `moe_wna16_marlin(bf16, is_ep, ...)`, on its first forward |
| not the cause | the stock hook: 0.014 s per layer on the H200 (v27's memory part, stock arm); routes and M timing: seconds |
| the cache works across processes | stage 2b's first stock server: 255.9 s in its first CUDA-graph shape; the next server in the same container: 0.9 s |

## 2. The repair

- **Two report-only probe stages before the stock stage, each under its own cap:**
  - `jit`: the stock tree, the K / B item's real layer forwarded on the stock stage's routing paths;
  - `jit_forced`: the patched tree's forced-stock layer, num's B2 path.
- **One JIT cache for every extension stage:** `SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit`.
- **No stock work dropped**: every rule's inputs are written as in v27.
- **Caps** `EXT_JIT=480`, `EXT_JIT_FORCED=480`. Every other cap, window and deadline is v27's.

**The cap's basis:**

| measurement | value |
|---|---|
| local, pinned: the jit stage's one build (`moe_wna16_marlin`, sm_120) | 87.4 s of a 93.3 s first forward; second forward 3 ms |
| local, pinned: the same module cold for sm_90a (`override_jit_cuda_arch(9, 0)`) | 108.5 s, 104.3 s |
| the WGS module `sgl_muse_wgs_moe_738f2613_..._sm90a`, cold: H200 warm-up / local pinned | 55.7 (60.0, 62.7) s / 25.8, 25.2 s, a ratio of 2.18-2.46 |
| **estimate for the H200 build** | **227-267 s** (the run: still building after 226 s) |
| `jit_forced` locally | 15.1 s, its build 0.0 s: the stock tree's build is a cache hit for the patched tree |
| stock stage locally after the warm-up | 25.7 s for both items (v27's dry run: 125-147 s) |
| num locally | 30.1 s (v27's dry run: 130 s; its B2 had built again) |

## 3. The E-D fix (Fable's v27 call, section 8)

- `dispatch_rule` (S3) accepts an item's dispatch records only if num's layer record for it says fast, the same
  precondition `reads_num` uses for the item's digests (`box/v2e_score.py`).
- Sol's five rows are fixtures SOLD1-SOLD5; SOLD6 is the K / B item, SOLD7 a missing item record.
- **Fail-first:** on v27's sealed scorer SOLD4 and SOLD5 read SPEED GO (runner control `ff_v27_v2e_score_sold_controls`:
  `SOLD_ON_V27 2/2 SPEED GO`, refused as required); SOLD6 also reads GO there. On v28's all read INCOMPLETE.
- **Pair mutants** (24: every item's flag false, layer record absent or item record absent, each with all its digests):
  0 keep PASS or GO on v28, 16 read SPEED GO on v27.

## 4. Fail-first and suites (MEASURED, `tests/out/run_final/`)

| suite / control | pass line |
|---|---|
| v2e_dryrun_local | `V2E_DRYRUN_LOCAL OK: stages 8/8 exit 0, unexpected INVALID / INCOMPLETE findings 0` (jit 113.7 s, jit_forced 15.1 s, stock 25.7 s, num 30.1 s, timing 28-29 s, nsys 17.2 s; pinned) |
| fixtures_v2e_score | `M0E_V2E_SCORE_FIXTURES 165/165 OK` (v27: 158; SOLD1-SOLD7 new) |
| mutation_v2e_score | 11,227 mutants (24 pair mutants new), 0 false PASS, 0 false GO, 0 crashes |
| ff_v27_v2e_score_sold_controls (new) | `SOLD_ON_V27 2/2 SPEED GO` (refused, as required) |
| test_ext_section | `14/14` (T7 new: a hanging jit stage is TERMed at its cap; everything after it still runs) |
| dryrun_flow | `38/38` (S1x: the jit stages before stock) |
| fixtures_mem_report / mutation_mem_report | `100/100` / 9,693 mutants, 0 false PASS (unchanged) |
| v2_stage1 | `STAGE1_SUITES PASS (23 of 23)` |
| all others | v27's suites, unchanged results (`SUMMARY.txt`, 67 rows) |

The mirror held every sealed file byte for byte (after the seal, only PINS, which the seal writes, differs). The
`jit_measure/` and `dryrun_local/` folders hold the build-time measurements and the dry run's jit records.

## 5. Decisions I made (also in `DECISIONS.log.t3`)

- **A warm-up stage, not a bigger stock cap.** A stock cap that also covered the build would have charged the build to
  the stage whose own work is measured; the warm-up records it apart, and the stock stage keeps 240 s for its work. No
  stock work was dropped, so every rule's inputs are unchanged.
- **Both warm-ups at 480 s.** `jit_forced` was a cache hit locally (0.0 s). Its cap still covers a full build, so a miss
  on the box could not move the build into num's 300 s.
- **E-D fixed** as Fable's section 8 states. That changes the scorer, not the rule: the erratum's stricter reading is now
  sealed.
- **The CPU rule for the local runner**: a docker shim on PATH (outside the seal) pins every container. The dry run pins
  its own, and the runner ran under `taskset` / `nice` / `ionice`.

## 6. Not verified

- The H200's build time is an estimate from local measurements; the box run records it directly (`50_v2e/jit/run/stage_jit.json`).
- That the stock tree's build is a cache hit for the patched tree on the H200 (MEASURED locally; `jit_forced`'s cap covers a miss).
- The real WGS kernel, H200 timing and clocks, M1 with the real kernel (as in v27).
- The extension's stages after stock have never run on the H200, so their durations there are CLAIMED.
