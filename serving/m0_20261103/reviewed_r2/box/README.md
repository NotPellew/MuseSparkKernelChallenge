# M0b H200 qualification batch (serving Rank A), round 2, plain scripts — 2026-11-03

Author: Opus (B-M). Scope approved by Yannic via T3: ONE single-GPU batch on the dev H200 today, at most 3 GPU-h,
spot < $3/GPU-h, VM stopped after. Final-push rule: plain scripts, no sealed packets. These scripts take no VM, price,
release or git actions; T3's operator does those around the one command below. Labels: MEASURED / CLAIMED.

Round 2 (after reviews R-S Sol and R-K Kimi): **M0b is the release candidate; M0 is only a numerics / timing control
arm.** The batch covers Kimi's must-measure items 1-4 and 6. Item 5 (full-depth agreement at c = 1..32) needs 8 GPUs:
`full_depth_8gpu.sh` + `full_depth_client.py`, written for a serve check or an 8-GPU window, NOT RUN.

## Exact commands

1. **Local preflight** (this PC, before any box time; same launcher, judge image and mounts; WGS kernel stubbed, stage 1
   builds a stub extension through the real child / flock / import path; reduced sizes):
   ```bash
   OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/box/local_preflight.sh
   ```
   It ends with `LOCAL_PREFLIGHT OK|BAD`.
2. **On the H200 host**, in the synced repository, after the operator's usual start / price gate / `up`:
   ```bash
   bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms
   ```
   - `--fix-perms` applies only the two NON-recursive chowns of the 11-02 fix (`h200/results` and
     `h200/results/.gpu.lock`), and only if the writable-results probe fails.
   - `--stages 1,2,3,4,5,6` selects stages. Stage 1 is required for the others: they would cold-build.
   - `--as-root` runs the containers as root. The default runs them as the host user, so nothing root-owned lands in
     `h200/results`.
3. **After fetching** `h200/results/m0qual_<UTC>_<id>/`: `REPORT.md` and `SUMMARY.json` are written on the box.
   Rerun offline with `python3 serving/m0_20261103/box/m0_box.py summary --results <dir>` (no torch needed).

## What it pins and checks before anything runs

- **Pins.** `PINS.md5` (15 files), checked with `md5sum -c`; any mismatch fails the batch. The files:
  - both module artifacts (M0 `096fc671`, M0b `7af36a5d`), the three hook files and both patches;
  - `m0_box.py`, `run_m0_qual.sh`, `h200/replica_core.py`, `h200/gpu.sh`, `p4_validity.py`;
  - the MoE board's `reference.py` / `checks.py` / `nvfp4.py`.

  Each stage process also checks:
  - both module md5s again;
  - that the PYTHONPATH tree's `muse_spark_fast_moe.py` is M0b's;
  - that `environ.py` carries both Arm A switches.

  It then publishes a server config with the judge's overlap flags (all off), because the fast path refuses without one.
- **Host preflight.**
  - Tools present; docker usable; the image present (never pulled); the GPU is an H200.
  - At least 5 GB free on the repo and on /tmp.
  - The `serving/sglang` tree is present.
  - `h200/results` and its `.gpu.lock` are writable (the 11-02 failure): an mktemp probe, then `--fix-perms` or a
    printed fix.
  - A container probe: it creates and removes a file in the results dir and builds and runs a tiny `load_inline`
    extension as the host user.
- **Fresh state.**
  - Results: `mktemp -d h200/results/m0qual_<UTC>_XXXXXX` (atomic, never reused). Each stage makes its own
    subdirectory and refuses an existing one.
  - Tree: `/tmp/m0qual_tree_*`, a copy of `serving/sglang/python` with M0b's four files over it. That is exactly base
    a55ab7d + `patch_m0b.diff`: the working tree differs from a55ab7d only in those four files (MEASURED,
    `git status`). M0's module is loaded by path, under its own name.
  - Build caches: `/tmp/m0qual_cache_*` (HOME, Triton, torch extensions), fresh per batch, so stage 1 times COLD builds.
    Removed at exit.
- **Clocks.** A P4 100 ms `nvidia-smi` log per stage (`clk_<stage>.csv`). The summary runs
  `dev/research/timing_table/tools/p4_validity.py` on every log. Clocks are only logged, never changed.

## Stages, in decision order (caps are hard, enforced inside each container)

| # | stage | what (Kimi item) | cap | CLAIMED wall |
|---|---|---|---|---|
| 1 | build | (1) Cold JIT as **8 concurrent "ranks"** racing for torch's build lock (judge torch 2.14: an fcntl flock) on the default first-layer builds (main Arm A on, small-T off, SC6). Then the build child's CUDA primary contexts (R-S risk 1). The 6 other builds in parallel (M0b plain / LUT pairs, M0 SC6 pair). Every build loaded through `prepare_layer` (path gate, its self-test) and run at T = 1, 8, 32, 128, 256, 385. Stock Marlin's first calls. | 20 min | 6-9 min (2 serialized cold builds of ~70-90 s behind the lock, ~2 min of parallel builds, prepares) |
| 2 | numerics | (2) **M0b vs stock Marlin and vs the boundary oracle**, on the board's synthetic NVFP4 weights with real-format `[E, 2]` global scales. **All 8 EP offsets.** T = 1, 4, 8, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 383, 384, 385, 768, 1024, plus a **16,384-token prefill**. Routes: skewed, isolation (each local expert alone, T = 32 / 128), one-local, hot expert (T = 128 / 385), uniform, no-local. Activations scaled by 0 / 2^-8 / 2^6 / 2^-20. Per batch, row and expert errors, bit-identical shares, non-finite counts. Both Arm A configurations (default; swapped at offsets 0 / 224 and on late scales). Early / late scale ranges, plain and LUT layouts. M0 control at offsets 0 / 224. | 35 min | 6-10 min |
| 3 | soak | (3) **CUDA-graph capture + 2,000 queued replays vs synced** for T = 1, 4, 8, 16, 32, 128, 256. Each replay: input D2D copy, 512 MiB L2 flush, graph, then a GPU ring slot drained every 64. Both Arm A configurations. 16 inputs: no-local, hot expert, 14 board routings. Then the **mixed run**: two layers (offsets 96 / 160, own banks, one scratch set); graphs at (L1, 8), (L2, 32), (L1, 128), (L2, 256), (L1, 1) and eager (L2, 16), (L1, 385) in random order; a 64 MiB side-stream copy overlaps every third step; 2,000 steps. Then **prefill** 383 / 384 / 385 / 768 / 1024 (50 queued eager repeats each) and 16,384 (8). | 30 min | 6-10 min |
| 4 | timing | (6) CUDA-graph replay timing (300 µs gate spin, 512 MiB L2 read, event-timed), order alternating forward / reverse. Arms: **stock Marlin + finalize, M0 control, M0b default (main on / small-T off), M0b on / on, M0b off / on (swapped), M0b off / off, M0b A/A** (own load and bank). T = 1, 4, 8, 16, 32, 64, 128, 256, 385, 1024 (1,000 rounds at 8 / 32 / 128 / 256, 300 elsewhere) and 16,384 (30). Raw ns per replay in `timing_raw.csv`. | 20 min | 3-5 min |
| 4b | nsys | Separate process under `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node`: the same 7 arms at T = 8 / 32 / 128 / 256, 30 interleaved replays each with NVTX ranges `m0q/<arm>/T<t>`; `nsys stats` kernel + NVTX CSVs. | 12 min | 3-5 min |
| 5 | controls | (1) The real SGLang hook (`_process_weights_for_marlin`, base repack replaced by a recorder, fresh processes): default on -> fast path; **master switch off -> stock, fast module never imported, no build**; refused layer -> stock. In-process refusals: bad norm eps, permuted expert map, expert TP, self-test failure. Each must leave every checkpoint tensor bit-identical (md5 and data pointer), and its stock output must be within 1e-3 of pristine stock (Marlin's own run-to-run order). **Concurrent-mode guard** (two-batch overlap, single-batch overlap, PD-mux) refuses before any build. **Build failure** (no nvcc, empty cache): stock for this and later layers after one attempt. **Hang watchdog** exits with code 70. | 12 min | 3-5 min |
| 6 | startup | (4) **60 freshly loaded layers** prepared in one process (M0b default; offsets cycling over the 8): per-layer load / prepare (repack + self-test) seconds, the first layer's full sweep, banks GiB, one scratch set. Memory ledger: allocated / reserved / device-used at start, after the layers, after graph capture. **60-layer chain graphs** at T = 8 and 256 (every layer once per replay on one scratch set), 20 queued replays vs the first. Builds are warm; stage 1 has the cold JIT. | 15 min | 3-4 min |

- **Total.** Caps 144 min. CLAIMED wall about 30-50 min plus about 3 min of container starts. That fits the approved
  3 GPU-h with VM boot and sync.
- **SC6 eligibility of real scales is answered on the desk.** No real-weight shard exists on any machine; the 10-27 scan
  range-read the mirrors and kept reductions only.
  - MEASURED in `serving/REAL_WEIGHTS_2026-10-27.md` (all 256 experts of L2 / L31 / L59): every scale byte lies in
    0x44..0x7E, inside SC6's 0x40..0x7F, so real layers take the SC6 build.
  - CLAIMED for the unscanned experts: the breadth sample (60 layers x 4 experts) had `nfail == 0`, but its byte ranges
    were not recorded.
  - The plain and LUT builds are tested anyway, as fallback paths.
- **Real-weight numerics are not possible on this box.** The early / late cases use the MEASURED real scale-byte ranges
  and real-format global scales with late-layer up/gate ratios of 0.45..7.08.
- **Intermediate gate/up, SiLU-product and down comparisons (R-K item 2) are not done.** The kernel keeps them in
  permuted scratch layouts, without a debug hook. The substitutes:
  - isolation batches (one expert per row block);
  - per-row errors;
  - the scaled-activation cases (2^-20 probes the region where stock Marlin's 2^-119 accumulator offset goes subnormal,
    R-S risk 3).

## Pre-registered pass rules (round 2, fixed 2026-11-03 ~03:00 UTC, before any box run)

- **[path] gate (every stage).** Every M0b `prepare_layer` returns a FastMoe whose (main, small-T) define pair equals
  the expected builds:
  - MAIN + PRMT / SC6 by the scale bytes;
  - `-DOKC_WGSDAI=0` in each range whose Arm A state is off;
  - `-DOKC_MRND=1` for M0b.

  A fallback to stock or an unexpected build fails the stage (timing: INVALID). An M0 control that falls back is
  dropped and reported.
- **Stage 1 PASS:**
  - all 8 ranks imported both default builds;
  - all 6 other builds succeeded;
  - every prepare passed the path gate;
  - every forward is finite.

  Reported: the rank wall times (cold JIT under lock contention), the build child's primary contexts, the parallel
  build times and stock's first calls.
- **Stage 2 PASS** (M0b gated; M0, the 2^-20 case, and plain / LUT vs Marlin are report only):
  - every case finite; no-local and zero-activation cases exactly zero;
  - each gated case vs the oracle: **batch <= 1.2e-3, worst row <= 5.2e-3, isolation worst expert <= 2.8e-3**. These
    are the self-test bounds: 2x stock Marlin's own distance from the M0b oracle, MEASURED in
    `tests/out/image_check_m0b.json`;
  - **M0b vs stock Marlin <= 1.5e-3 in every gated case.** Per Arm A configuration: **median <= 1e-3** and **median
    bit-identical share >= 0.90**.

  Basis: two FP32-accumulating implementations with stock's rounding points; Marlin sits up to 5.96e-4 from the oracle
  (MEASURED), and stock Marlin itself varies by up to 2.1e-4 run to run (MEASURED, local controls stage). This
  replaces round 1's 1e-3 per case, which a kernel exactly as good as Marlin could miss. M0 sits at
  about 6e-3, so the rule still separates the variants by 4x.
- **Stage 3 PASS:**
  - per (configuration, T): all 2,000 queued + 48 synced outputs finite; the no-local input exactly zero in every
    replay; each queued output within rel L2 1e-3 of the same input's first synced output; queued vs oracle <= 1.8e-3
    (1.5x the bound); synced vs oracle <= 1.2e-3;
  - mixed: every step within 1e-3 of its slot's synced reference (no-local inputs exactly zero);
  - prefill repeats within 1e-3.

  No bit-identity requirement (RUN_TEMPLATE item 11). `mandatory_soak_complete` = both configurations x 7 T,
  N >= 2000, 512 MiB flush, on the H200.
- **Stage 4: REPORT** (no gate). Valid only if the stage's P4 log is VALID and every FastMoe arm passed its oracle gate
  at capture. Read-out: per-arm medians and paired per-round ratios with [p10, p90].
  - **Noise.** The A/A ratio `m0b_aa/m0b` is the noise band. Believe a difference only beyond it and beyond the MoE
    band of 2 %.
  - **Arm A per range (proposal for T3's decision).**
    - Small-T range (T = 4, 8, 16, 32): `m0b_on/m0b` and `m0b_swapped/m0b` compare small-T on vs off.
    - Main range (T = 1, 64, 128, 256, 385, 1024, 16384): `m0b_off/m0b` and `m0b_swapped/m0b` compare main off vs on.
    - A default flips only if both ratios beat it beyond the band at every size of its range.
    - Self-check: in each range the arms whose switch for that range is equal must agree within the A/A band.
  - **M0b epilogue cost** (R-K item 6) is `m0b/m0` (same Arm A configuration).
- **Stage 4b: REPORT.** Per-kernel times from `nsys stats`; never used as the timing number.
- **Stage 5 PASS:** every control check holds.
- **Stage 6 PASS:** all 60 layers prepare (path gate, no OOM), and both chain graphs are finite and within 1e-3 of their
  first replay. Per-layer seconds and the memory ledger are reported.

**What the batch does not establish:** real-weight numerics, TP8 / EP8 collectives with a real all-reduce,
full-depth token agreement, and serving-step timing / TTFT. Those remain for `full_depth_8gpu.sh` (8 GPUs) and the
official serve check.

## Files

- `run_m0_qual.sh`: host launcher.
- `m0_box.py`: stage driver (`build | numerics | soak | timing | nsys | controls | startup | summary`).
- `local_preflight.sh`: the local dry run.
- `PINS.md5`: the batch's pinned inputs.
- `full_depth_8gpu.sh`, `full_depth_client.py`: R-K item 5, 8xH200 only, NOT RUN. Three fresh servers with the judge's
  flags: stock A, M0b and stock B (the A/A). The same deterministic multi-turn conversations at c = 1 / 4 / 16 / 32,
  220 tokens each, M0b and stock B teacher-forced with stock A's replies. Reported: exact-match share, first divergence,
  TTFT and throughput ratios, startup seconds, memory after load, the per-layer fast / stock count from the server log.
- Results layout: `h200/results/m0qual_<UTC>_<id>/{batch_env.txt, PINS.md5, probe.log, *.command, 01_build/,
  02_numerics/, 03_soak/, 04_timing/, 04b_nsys/, 05_controls/, 06_startup/, SUMMARY.json, REPORT.md}`.
  - Each stage directory holds `clk_<stage>.csv`, `<stage>.log`, `exitcode` and `run/stage_<stage>.json`.
  - Timing adds `timing_raw.csv`; nsys adds `m0qual.nsys-rep` and `stats_*.csv`.
