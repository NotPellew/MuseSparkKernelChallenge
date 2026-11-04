# M0 / M0b H200 qualification batch (serving Rank A), plain scripts — 2026-11-03

Author: Opus (B-M). Scope approved by Yannic via T3: ONE single-GPU batch on the dev H200 today, at most 3 GPU-h,
spot < $3/GPU-h, VM stopped after. Final-push rule: plain scripts, no sealed packets. These scripts take no VM, price,
release or git actions; T3's operator does those around the one command below. Labels: MEASURED / CLAIMED.

## Exact commands

1. **Local preflight** (this PC, before any box time; same launcher, judge image and mounts; WGS kernel stubbed, reduced
   sizes):
   ```bash
   OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_MEM=4G dev/gpurun bash serving/m0_20261103/box/local_preflight.sh
   ```
   It ends with `LOCAL_PREFLIGHT OK|BAD`.
2. **On the H200 host**, in the synced repository, after the operator's usual start / price gate / `up`:
   ```bash
   bash serving/m0_20261103/box/run_m0_qual.sh --fix-perms
   ```
   `--fix-perms` only applies the two NON-recursive chowns of the 11-02 fix (`h200/results` and `h200/results/.gpu.lock`)
   if the writable-results probe fails; otherwise it does nothing. `--stages 1,2,3,4,5` selects stages (1 is required
   for the others: cold builds). `--as-root` runs the containers as root; the default runs them as the host user, so
   nothing root-owned lands in `h200/results`.
3. **After fetching** `h200/results/m0qual_<UTC>_<id>/`: `REPORT.md` and `SUMMARY.json` are written on the box by the
   summary step. Rerun offline with
   `python3 serving/m0_20261103/box/m0_box.py summary --results <dir>` (no torch needed).

## What it pins and checks before anything runs

- **Pins.** `PINS.md5` (15 files): both module artifacts (M0 `5453ff5a`, M0b `e90eed55`), the three hook files, both
  patches, `m0_box.py`, `run_m0_qual.sh`, `h200/replica_core.py`, `h200/gpu.sh`, `p4_validity.py`, and the MoE board's
  `reference.py` / `checks.py` / `nvfp4.py`. `md5sum -c` fails the batch on any mismatch. Each stage process also
  re-asserts both module md5s and that the PYTHONPATH tree carries the M0 overlay.
- **Host preflight.**
  - Tools present; docker usable; the image present (never pulled).
  - GPU is an H200; at least 20 GB free.
  - `serving/sglang` tree present.
  - Writable `h200/results` and `.gpu.lock` (the 11-02 failure): an mktemp probe, then `--fix-perms` or a printed fix.
  - A container write probe: create and remove a file in the results dir, import torch, read the GPU name.
- **Fresh state.**
  - Results: `mktemp -d h200/results/m0qual_<UTC>_XXXXXX` (atomic, never reused); each stage makes its own
    subdirectory, and the stage process refuses an existing one.
  - Tree: `/tmp/m0qual_tree_*`, a copy of `serving/sglang/python` with the four M0 files over it, i.e. base a55ab7d +
    `patch_m0.diff`. M0b's module is loaded by path, under its own name.
  - Build caches: `/tmp/m0qual_cache_*` (HOME, Triton, torch extensions). Fresh per batch, so stage 1 times COLD
    builds. Removed at exit.
- **Clocks.** A P4 100 ms `nvidia-smi` log per stage (`clk_<stage>.csv`, the validator's format). The summary runs
  `dev/research/timing_table/tools/p4_validity.py` on every log. The clocks are only logged, never changed.

## Stages (in priority order; caps are hard, enforced inside each container)

| # | stage | what | cap | CLAIMED wall |
|---|---|---|---|---|
| 1 | warmup | Cold builds of the 8 module variants used later, each built in the bounded child process: {M0, M0b} x {Arm A on: board SC6, plain, LUT; Arm A off: board SC6}. One prepare (= load-time self-test) + T = 8/32/128/256 forwards each; stock Marlin JIT (T = 1..385). | 25 min | 10-15 min (8 cold builds of about 60-90 s; Marlin JIT about 1.5 min) |
| 2 | numerics | 24 prepares (M0, M0b; Arm A on/off on board@0, board@224, early@96, late@96; Arm A on for plain@96, lut@96). Per prepare: the `[path]` gate on its build, the self-test summary, then kernel vs the variant's oracle and vs stock Marlin (rel L2, bit-identical share) at T = 8/32/128/256 (+1, 385 on board/late), 2 seeds, plus a no-local-route batch. | 25 min | 8-12 min |
| 3 | soak | {M0, M0b} x {Arm A on, off} x T = 8/32/128/256: CUDA-graph capture, 2,000 queued replays (input D2D copy -> 512 MiB L2 flush -> graph -> GPU ring slot, drained every 64) vs 3 synced per input. 16 inputs: one with no local route, one hot expert (all T tokens on one expert, split jobs), 14 board EP8 routings at EP offset 96. | 40 min | 10-15 min (oracles about 4 min of it) |
| 4 | timing | Arms: stock Marlin + finalize, M0, M0 Arm-A-off, M0b, M0b Arm-A-off, M0b A/A (its own load and bank). T = 8/32/128/256, 1,000 rounds each, order alternating forward / reverse, judge-like replay (300 µs gate spin, 512 MiB L2 read, event-timed). Raw ns per replay in `timing_raw.csv`. | 20 min | 3-5 min |
| 4b | nsys | Separate process under `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node`: the same 6 arms x 4 T, 30 interleaved replays each with NVTX ranges `m0q/<arm>/T<t>`; `nsys stats` kernel + NVTX CSVs. | 15 min | 3-5 min |
| 5 | startup | 60 freshly "loaded" layers prepared in one process (M0b, Arm A on): per-layer load / prepare (repack + self-test) seconds, the first layer's full sweep, banks GiB, peak memory. Builds are warm (cold build time is stage 1's). | 15 min | 3-6 min |

- **Total.** Caps 140 min. CLAIMED wall about 40-60 min plus about 1 min of container starts. Fits the approved
  3 GPU-h with the VM boot and sync.
- **SC6 eligibility of the real scale bytes is answered on the desk, not on the box.** No real-weight shard exists on
  any machine; the 10-27 scan range-read the mirrors and kept reductions only. MEASURED in
  `serving/REAL_WEIGHTS_2026-10-27.md` (all 256 experts of L2 / L31 / L59): every scale byte lies in 0x44..0x7E (w13
  0x48-0x7E at L59, w2 0x44-0x7E), inside SC6's 0x40..0x7F. So real layers take the SC6 build (840 MiB / layer). The
  breadth sample (all 60 layers x 4 experts) has `nfail == 0` but its byte ranges are not recorded: CLAIMED for the
  unscanned experts. The plain and LUT builds are still tested in stages 1-2 as the fallback paths.
- **Real-weight numerics are not possible on this box.** Stage 2 uses the MoE board's synthetic NVFP4 weights with the
  MEASURED real scale-byte ranges (early = L2 range, late = L59 range) and real-format `[E, 2]` global scales with
  late-layer up/gate ratios 0.45..7.08.

## Pre-registered pass rules (fixed 2026-11-03 ~02:00 UTC, before any box run)

- **[path] gate (every stage):** every `prepare_layer` returns a FastMoe whose defines equal the expected build: MAIN +
  PRMT / SC6 by the scale bytes, `-DOKC_WGSDAI=0` iff Arm A off, `-DOKC_MRND=1` iff M0b. Any fallback to stock or an
  unexpected build makes the stage FAIL (timing: INVALID).
- **Stage 1 PASS:** all 8 prepares pass the path gate and every forward is finite.
- **Stage 2 PASS:** path gate, and every case finite. Then:
  - no-local batches exact zero;
  - kernel vs the variant's oracle <= its self-test bound (M0 1e-3, M0b 6e-4);
  - **M0b vs stock Marlin <= 1e-3 in every case and median bit-identical share >= 0.90** (per Arm A state);
  - M0 vs Marlin is reported only (expected about 6e-3, the single-rounding gap).
- **Stage 3 PASS** per (variant, Arm A, T):
  - all 2,000 queued + 48 synced outputs finite;
  - the no-local input exact zero in every replay;
  - every queued output within rel L2 <= 1e-3 of the same input's first synced output (catches stale, partial or
    racy outputs and tolerates FP32-atomic order);
  - every queued output <= 1.5 x the variant bound vs its oracle;
  - every synced output <= the bound.
  - No bit-identity requirement (RUN_TEMPLATE item 11). `mandatory_soak_complete` = all four serving T, N >= 2000,
    512 MiB flush, on H200.
- **Stage 4: REPORT** (no gate). Valid only if the P4 log of the stage is VALID and every FastMoe arm passed its oracle
  gate at capture. Read-out: per arm medians and paired per-round ratios m0/stock, m0b/stock, m0b/m0, Arm-A-off/on
  (M0 and M0b) with [p10, p90]. The **A/A ratio m0b_aa/m0b is the noise band**; believe a difference only beyond it,
  and beyond the MoE band of 2 %.
- **Stage 4b: REPORT.** Per-kernel times from `nsys stats`; never used as the timing number.
- **Stage 5: PASS** if all 60 layers prepare (path gate, no OOM); per-layer seconds and peak memory reported.

What the batch does not establish: full-model token agreement with stock, TP8 / EP8 collectives with a real
all-reduce, serving-step timing, or real-weight numerics. Those remain the serve check's and the opening's job.

## Files

- `run_m0_qual.sh`: host launcher.
- `m0_box.py`: stage driver (`warmup | numerics | soak | timing | nsys | startup | summary`).
- `local_preflight.sh`: the local dry run.
- `PINS.md5`: the batch's pinned inputs.
- Results layout: `h200/results/m0qual_<UTC>_<id>/{batch_env.txt, PINS.md5, probe.log, *.command, 01_warmup/,
  02_numerics/, 03_soak/, 04_timing/, 04b_nsys/, 05_startup/, SUMMARY.json, REPORT.md}`. Each stage directory holds
  `clk_<stage>.csv`, `<stage>.log`, `exitcode` and `run/stage_<stage>.json`; timing adds `timing_raw.csv`; nsys adds
  `m0qual.nsys-rep` and `stats_*.csv`.
