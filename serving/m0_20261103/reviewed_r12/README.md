# M0c (release candidate) / M0b, M0 (controls): portable WGS MoE in SGLang's NVFP4 MoE path (serving Rank A), round 12

Title updated in round 9 (it still named round 2's M0b; M0c has been the candidate since round 7). Round 2 status,
2026-11-03 ~03:00 UTC. Builder: Opus (B-M). Plan: `dev/research/FINAL_PUSH_20261102/SERVING_PLAN_20261103.md`,
Rank A.
- Round 1 was reviewed by R-S (Sol, `REVIEW_RS_sol.md`) and R-K (Kimi, `REVIEW_RK_kimi.md`). Round 2 is the one fix
  round T3 asked for; its delta goes to both reviewers.
- The reviewed round-1 files are kept read-only in `reviewed_r1/` (`MD5SUMS_R1`) for a `diff -r`.
- The old rehearsal artifact (`serving/rehearsal_2026-10-30/`, c1b) and the serving/sglang working tree are untouched.
- Labels: MEASURED / CLAIMED.

## Round 12 (2026-11-03 ~15:30 UTC): the startup chain after the 4th box session (local / CPU only)

- **The 4th session** (`h200/results/m0qual_20261103T142420Z/`): QUALIFICATION FAIL only at startup. The 60-layer chain at
  T8 diverged 0.553 over 20 queued replays; T256 gave 0. Everything else passed. Timing M0c/stock (MEASURED): T8 0.518,
  T32 0.597, T128 0.368, T256 0.337.
- **Cause: nondeterminism, not a race.**
  - M0c is not bit-repeatable at T <= 32. Stream-K units split over three or more CTAs merge their FP32 partials with
    atomics in arrival order. An exact emulation of the kernel's split counts 12 such units at T8 and none at T256.
  - MEASURED soak spread: 1.3e-4 at T8, 5e-8 at T256; queued equals synced.
  - Stock is bit-repeatable at T <= 8 and is not at T >= 16 (MEASURED, H200 A/A).
- **Amplification** (MEASURED, FP64 oracle chain on sm_120): round 11's raw chain (MoE into MoE) turns 1.5e-4 at layer 1
  into 1.42 by layer 60 (per-layer gain ~4). With the model's pre-norm and residual add it reaches 2e-2.
- **New chain test, fixed before any run.** Raw and residual chains at T8 / T256, each with 20 synced replays (the A/A
  baseline) and 20 queued ones. Gated:
  - rule A, per layer: queued spread <= 4 x max(synced spread, 1e-3), on the residual chain;
  - rule B, both chains: each queued layer output vs an eager rerun on its own input <= 1e-3, which amplification
    cannot touch.

  The calibration and the fixtures show nondeterminism PASS and races FAIL.
- **Option, cost only:** a deterministic merge (fixed-order or exact FP64 accumulation), CLAIMED about 2-4 % at T8 /
  1-3 % at T32, would make M0c bit-repeatable like stock at T <= 8. Details: `box/README.md`, "Round 12 changes".
- **Frozen.** Round 11 is in `reviewed_r11/` (`MD5SUMS_R11`).

## Round 11 (2026-11-03 ~13:45 UTC): box script only, after Sol's r10 review

- **Review.** Sol `REVIEW_RS_sol_r10.md`: the three r9 blockers are CLOSED; one P2 (B-R10-1) remained. All five M0c arms
  were mandatory for presence, but only stock and the default arm had their timing validated.
- **Fix.** The timing stage and the summary's re-check now require, at every serving T, valid durations and medians for
  stock and every M0c configuration including the A/A arm, and finite positive ratios for M0c / stock, every
  configuration / default and A/A / default. The control pairs stay report only.
- **Evidence.** 322/322 CPU fixtures; the frozen r10 driver REPORTs / PASSes each new must-FAIL input. Run C skipped on
  MEASURED unchanged matrix inputs. Local preflight A/B/D OK (`box/local_preflight_r11.log`).
- **Frozen.** Round 10 is in `reviewed_r10/` (`MD5SUMS_R10`). Details: `box/README.md`, "Round 11 changes".

## Round 10 (2026-11-03 ~13:00 UTC): box script only, after the round-9 reviews

- **Reviews.** Kimi `REVIEW_RK_kimi_r9.md`: OK TO RUN, no blockers. Sol `REVIEW_RS_sol_r9.md`: BLOCKED on three findings,
  fixed here; the modules stay frozen.
- **B-R9-1 (P1).** Local plumbing mode (stub kernel, relaxed gates) follows the detected hardware. On box hardware (H100 /
  H200 / GH200, compute capability 9.0), or without a GPU, it is refused with exit 2 before anything runs: in the
  launcher, in every stage process and in env_check. The stub and the opened bounds raise unless local mode is verified.
  The summary and nsyscheck FAIL any run whose recorded mode contradicts its recorded hardware, and a local run is
  labelled LOCAL PLUMBING ONLY.
- **B-R9-2 (P2).** Nsys must hold exactly the planned ranges: every serving T x stock, all five M0c configurations and the
  available controls, each once, with the right kernel and no foreign one; nothing unplanned.
- **B-R9-3 (P2).** The small-T records carry per-row norms; the summary re-derives every candidate row and pool (and
  stock's) and FAILs on any failure or inconsistency. A failing control is accepted only when UNAVAILABLE and never
  measured.
- **Evidence.** 305/305 CPU fixtures; the frozen r9 driver PASSes Sol's reproductions, round 10 FAILs them. Local
  preflight A/B/C/D OK (`box/local_preflight_r10.log`): this card is derived as local plumbing and labelled so, and nsys
  covers all 8 planned local ranges.
- **Frozen.** Round 9 is in `reviewed_r9/` (`MD5SUMS_R9`). Details: `box/README.md`, "Round 10 changes".

## Round 9 (2026-11-03 ~12:00 UTC): box script only, after the round-8 reviews

- **Reviews.** `REVIEW_RS_sol_r8.md` and `REVIEW_RK_kimi_r8.md`: M0c CLEAN-WITH-RISKS, box batch BLOCKED on B-R8-1
  (stock output and timing evidence never validated: NaN stock or zero stock durations gave REPORT, and the summary PASS
  without any timing data) and B-R8-2 (the pre-timing check lacked the module's pooled small-T gate).
- **Modules frozen** (md5s as round 8). Changed: `box/m0_box.py`, `box/run_m0_qual.sh`, `box/local_preflight.sh`,
  `box/PINS.md5`, `tests/box_fixtures_cpu.py`, the READMEs.
- **B-R8-1.** Stock and M0c are mandatory timing / nsys arms.
  - The stock capture must be finite, shaped like M0c's, and within round 5's stock floors (fixed now) of BOTH M0c's
    output and its oracle; otherwise INVALID.
  - Timing REPORTs only with finite positive stock / M0c durations and medians and an `m0c/stock` ratio at every serving
    T. The summary re-checks it from the JSON.
  - Nsys is OK only when its per-range kernel summary shows the WGS kernel in every M0c range and stock Marlin in every
    stock range.
- **B-R8-2.** Before timing and nsys every arm is captured on the T = 1..7 inputs and its 28 rows pooled at 1.0e-3,
  exactly as the module does. The candidate is INVALID on failure, a control UNAVAILABLE.
- **Report only.** Per-layer small-T margins next to the bounds; the round-8 rule does not catch every localized small-T
  defect (Sol: a 4e-3 T = 1-only error passes).
- **Evidence.** 208/208 CPU fixtures; the frozen r8 driver REPORTs the NaN-stock, zero-duration and 1.1e-3-small-T
  inputs. Local preflight A/B/C/D OK (`box/local_preflight_r9.log`): run A QUALIFICATION PASS with the nsys content
  check on both mandatory ranges; run D's injected nsys content-check failure is judged NOT OK by launcher and summary.
  MEASURED on an earlier H200 nsys export: the per-range report attributes the graph-replayed `okc::moe_fused` to its
  NVTX range, so the content check applies on the box.
- **Frozen.** Round 8 is in `reviewed_r8/` (`MD5SUMS_R8`). Details: `box/README.md`, "Round 9 changes".

## Round 8 (2026-11-03 ~11:00 UTC): small-T self-test rule, control arms, chain

- **The M0c box run.** Build, numerics (453/453) and soak PASSED. Timing went INVALID before any round: its pre-timing
  gate judged the M0b control's ONE-row T = 1 output (1.24e-3) against the 1.2e-3 batch bound. M0c is identical there
  and would have failed the same way.
- **Self-test rule (all three modules, host side only; device code IDENTICAL to round 7).** Below 8 rows a batch is
  gated per row (5.2e-3), and all 28 small-T rows are pooled under a tighter 1.0e-3 aggregate. MEASURED basis: one row
  exceeds 1.2e-3 with probability 0.062; 28 pooled rows exceed 1.0e-3 with probability 0.0001. A 1e-2 one-row bug
  still fails.
- **Box.** The same rule is applied in the pre-timing gate (round 9 correction: only its row half; round 9 adds the
  pooled half). Failing control arms are UNAVAILABLE, not fatal. Timing / nsys failures no longer skip controls /
  startup.
- **Frozen.** Round 7 is in `reviewed_r7/` (`MD5SUMS_R7`). Details: `box/README.md`, "Round 8 changes".

## Round 7 (2026-11-03 ~09:30 UTC): M0c, the round-5 rule restored, an independent reference, stricter clocks

- **Reviews.** Both round-6 reviews confirmed the diagnosis and found round 6's rule A UNSOUND (`REVIEW_RS_sol_r6.md`,
  `REVIEW_RK_kimi_r6.md`). T3 dropped it: the round-5 bit floor applies exactly.
- **New candidate M0c** (`out_m0c/`, module `cf8bebca...`, patch `085e63c6...`). M0b plus stock Marlin's first rounding
  at stock's own 2^-119 accumulator scale (`-DOKC_MRND=2`, epilogue only). It reproduces stock's write() bit for bit.
  MEASURED on real stock Marlin (sm_120): 4 x 16,384 / 16,384 crafted outputs.
- **Equivalence and checks.** M0c is token-identical to M0b elsewhere. Built with MRND=1 its device code is identical to
  M0b's. On the box's case set the M0c oracle passes the unchanged round-5 rule vs real stock 116 / 116; at the
  round-5 failing case it matches 0.993 (M0b 0.874).
- **Independent reference.** The box's reference shares no helper with the module and must equal the candidate's
  module oracle on every case.
- **Clocks.** The expected-clock anchor, the exact serving-size inventory and NVML failure -> INVALID are in.
- **8-GPU capture.** A report-only numerics capture is added to the 8-GPU helper.
- **Frozen.** Round 6 is in `reviewed_r6/` (`MD5SUMS_R6`). Details: `box/README.md`, "Round 7 changes".

## Round 6 (2026-11-03 ~07:45 UTC): numerics rule and clock rules after the H200 rerun

- **What the rerun found.** Stage 1 passed, LUT builds included. Stage 2 failed only the bit-identical rule, at
  late@96 x2^-8_T32 (0.8846 vs a 0.90 floor). Every L2 bound passed.
- **Cause.** Stock, not M0b. Stock Marlin keeps its NVFP4 accumulator at 2^-119 x the true value, and its `write()`
  rounds there to BF16. Below |acc| = 2^-7 that is the BF16 subnormal grid. At that case 30 % of the down-GEMM outputs
  are there. MEASURED on sm_120 (`tests/stock_subnormal_probe.py`, `tests/out/stock_subnormal_probe.json`):
  - the exact model matches stock on 0.874 of the outputs;
  - the exact model plus ONLY that rounding matches stock on 0.993;
  - M0b equals the exact model on 0.98 of the outputs (box).
- **Rule change, pre-registered.** M0b's bit-identical share vs stock must be >= min(stock A/A, exact model vs stock)
  - 0.10, admissible only where the stock-scale model reproduces stock. Every L2 / row / expert bound is unchanged.
  - Wrong kernels still fail on the unchanged oracle gates.
  - A deviation shared by the oracle and the kernel still fails, because the stock-scale model then does not reproduce
    stock.
- **Clocks.** The P4 logs of the correctness stages are reported, not gated: the numerics log was INVALID from a 0.4 s
  power-cap dip. Timing uses a per-round NVML clock rule. Both are one-line switches back to round 5.
- **Also.** Kimi's r5 nits: the matrix receipts are kept, and a failed build keeps its original child's output with no
  rebuild. The module and patch are unchanged.
- **Frozen.** Round 5 is in `reviewed_r5/` (`MD5SUMS_R5`). Details: `box/README.md`, "Round 6 changes".

## Round 5 (2026-11-03 ~05:50 UTC): the LUT build fix after the first H200 run

- **What the box run found.** It failed at stage 1: both M0b LUT builds hit `identifier "sc1" is undefined`.
- **Root cause.** A latent parent board bug. The LUT (non-PRMT) branch of `fat_compute` uses `sc1`, declared only for
  `OKC_NW == 8`; serving builds are `OKC_NW = 16`. M0's LUT build fails the same way (MEASURED locally). Round 2's local
  pairs used the same defines but compiled device code only (`-cubin`), where the template is never instantiated.
- **Fix.** In the generator, both variants: those lines go behind `#if OKC_NW == 8`, exact-once and reversible
  (asserted), as the PRMT branch already does. Module diff vs round 4: that block plus one docstring line.
- **New md5s.** M0b `b3c522868335d0232812f2584137616b` (patch `3697f3f7…`); M0 `6c0e104fc47873afa0bfa6bca7376343`
  (patch `060c623e…`); generator `e612fb7f…`. The tail is unchanged.
- **New check.** The local preflight now compiles the box's whole build matrix in full first (`tests/box_build_matrix.sh`,
  12 builds). Round 4 is frozen in `reviewed_r4/` (`MD5SUMS_R4`). Details in `box/README.md`, "Round 5 changes".

## Round 4 (2026-11-03 ~04:55 UTC): box scripts and the 8-GPU helper only

- **Reviews.** Round-3 delta reviews: `REVIEW_RS_sol_r3.md` (box BLOCKED: B-R3-1, B-R3-2; helper BLOCKED) and
  `REVIEW_RK_kimi_r3.md` (box OK TO RUN; helper BLOCKED).
- **Fixes.** The numerics inventory (453 planned M0b cases) is enforced; mixed-soak synced-only failures keep raw
  witnesses; a report-only real-weight scan runs with `--real-ckpt`; the floor-basis text is corrected; the helper
  checks its required inventory on both sides, gates TTFT p90 per group, and never pulls images.
- **Unchanged.** The M0b module and patch. Round 3 is frozen in `reviewed_r3/` (`MD5SUMS_R3`).
- **Details.** `box/README.md`, "Round 4 changes".

## Round 3 (2026-11-03 ~03:50 UTC): box scripts only

- **Reviews.** The round-2 delta reviews (`REVIEW_RS_sol_r2.md`, `REVIEW_RK_kimi_r2.md`) both found M0b
  **CLEAN-WITH-RISKS** and the box batch **BLOCKED**.
- **What round 3 changes.** Only `box/` (the launcher, stage driver, local preflight, pins, README, 8-GPU helper) and
  new tests (`tests/box_fixtures_cpu.py`, `tests/tiny_activation_probe.py` / `.sh`).
- **Unchanged.** The M0b and M0 modules and patches: M0b `7af36a5d`, `6688354c`. Round 2 is frozen in `reviewed_r2/`
  (`MD5SUMS_R2`).
- **Details.** See `box/README.md`, "Round 3 changes".
- **New MEASURED finding** (`tests/out/tiny_activation_probe.json`, local sm_120). Stock Marlin itself is 1.00 rel L2
  from the exact double-rounding model at inputs scaled by 2^-20 (0.999 at 2^-16, 1.5e-2 at 2^-12). The cause is its
  2^-119 decode offset; it is accurate from 2^-8 upward.
- **T3 decision, recorded before any box run.** The batch's `x2^-20_T32` case is gated against the double-rounding
  oracle, and stock's divergence there is reported as a stock defect (`box/README.md`, "Tiny-activation case"). Every
  other case is gated against both the oracle and stock.

## Verdicts and what changed (round 2)

| review item | round 2 |
|---|---|
| R-S B1 (both variants): `_build_module` re-entered `load_inline` in the parent, outside the child's deadline | The child reports the exact module name and library path (`MSFM_BUILT {json}`). The parent checks the name against this source's hash and variant, then loads the library **import-only** (`ExtensionFileLoader`). It registers it under `_ext`'s key (with DQ7) and sets PDL off. No `load_inline`, ninja or build lock in the parent. Inert regression test: `tests/b1_import_check.py` (below). |
| R-K: one deadline for the whole per-layer startup | `prepare_layer` runs build wait + repack + self-test under one per-layer deadline (`_LAYER_DEADLINE_S` = 1200 + 300 s). It is checked at every expert repack, every oracle expert and every self-test batch; the child build gets the remaining time. A miss keeps the layer stock **and latches every later layer to stock** (`_GIVE_UP`), so at most one deadline is spent per process. A device hang cannot fall back: a watchdog thread exits the process (code 70, with a log line) if a call is still blocked 300 s after the deadline. |
| R-K B1: M0 numerics vs stock (5.8-6.0e-3, 28-30 % bit-identical) | **M0 is out as a serving candidate.** It stays only as a numerics / timing control arm in the box batch. **M0b is the serving release candidate.** |
| R-K: self-test strength | Per-row and per-expert gates join the batch bound (below). Two isolation batches (T = 32, 128: T / 32 tokens per local expert, routed to it alone) give per-expert errors for both builds. If any expert or row misses, the layer stays stock. The H200 compares M0b with stock Marlin directly (box stage 2). |
| R-K / R-S risk 2: one forward lane | Host-side guard at load, no per-call device work: `--enable-two-batch-overlap`, `--enable-single-batch-overlap` or `--enable-pdmux` keep the layer stock. So does a server config that cannot be read. The supported flags are listed below. |
| T3 item 5: Arm A per build (main vs b4), default main on / b4 off | Implemented as **per chunk-size range** (mapping below): `SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A` (default on) for chunks outside 4..32 tokens and `SGLANG_MUSE_SPARK_FAST_MOE_EAGER_DONE_A_SMALL_T` (default off) for chunks of 4..32 tokens. Both states of every build are preflighted, and the box times all four combinations. |
| T3 item 6: box batch | `box/` rewritten: build (8 racing ranks) -> numerics -> soak -> timing + nsys -> controls -> startup; Kimi items 1-4 and 6; item 5 as an 8-GPU script (`box/README.md`). |

## Two artifacts, one generator

| variant | role | module md5 | patch (git format vs a55ab7d) | rounding of each completed expert GEMM output |
|---|---|---|---|---|
| **M0b** (`out_m0b/`) | **release candidate** | `7af36a5da90cd6a4e7c3a1116cf182cd` | `patch_m0b.diff` `6688354c…` (219,629 B) | **stock Marlin's**: `bf16(acc)`, then `* bf16 g` -> `bf16` |
| M0 (`out/`) | control arm only | `096fc67138b94cfbd1dc6cc14c05e6e9` | `patch_m0.diff` `a9b99510…` (218,605 B) | the body's own: `bf16(acc * g)`, one rounding |

- **Generator and tail.** Generator `make_port_m0.py` `d09679ac…` (`--check` reports staleness); tail `port_tail_m0.py`
  `fbfc5746…`. The body is `problems/moe_w4a16/smallt_onelayout_20261102/cand_wgs_armA.py` (`feadf4d1`).
- **Copied text.** CUDA_SRC, CPP_SRC, the host helpers (`_ext` .. `_make_scratch`) and the constants are byte-identical
  to round 1 in both variants (MEASURED, block compare). Round 2 changes only the tail, the generator's import list and
  one env line.
- **Hooks**, the same in both:
  - `_process_weights_for_marlin` calls `prepare_layer(layer, group_size=...)` before the Marlin repack and frees the six
    checkpoint parameters on success;
  - `_forward_marlin` returns `fast_moe.forward(...)` after the stock pre-expert norm;
  - `environ.py` adds `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE` (True) and the two Arm A switches.
- `MuseSpark1xMoE._reduce_and_unpool` and its real all-reduce (`models/muse_spark.py:760`) are untouched.

**M0b moves numerics TO stock, not to lower precision.**
- It reproduces stock SGLang's own rounding: Marlin's `write()` does `res = bf16(acc); res = __hmul2(res, global_scale)`.
- Only M0b's CUDA text has the `OKC_MRND` define, which defaults to 0; only the serving tail passes `-DOKC_MRND=1`.
- In `wgs_epi_tile` the change is `bf16(d4 * gsc)` -> `bf16(float(bf16(d4)) * gsc)`, for phase-A gate/up and phase-B y.
  `d4 = acc * 2^-62` and `gsc = g * 2^62`, so for `|acc| >= 2^-64` this equals `bf16(bf16(acc) * g)`.
- Stock's own `2^-119` accumulator offset makes Marlin subnormal for `|acc| < 2^-7` (R-S risk 3). The box measures that
  region with activations scaled by 2^-20, report only. Real accumulators are far above it: scales 0x44..0x7E,
  RMS-normalized inputs.

## Arm A per range: how T3's "main vs b4" maps onto the serving module

- **The serving module has one WGS build for every T, and no b4 build.** It holds the MoE board's MAIN; `B4FIN` / `PT`
  exist only in the decode file's MoE source (MEASURED: no `OKC_B4FIN` in `cand_wgs_armA.py`).
- So the decode file's dispatch (`_moe()`: b4 at 4 <= M <= 32, main otherwise) becomes a dispatch by kernel chunk size.
  Chunks of 4..32 tokens run the small-T build, every other chunk the main build, with the Arm A state of its range.
- The two builds are the same source, differing only in `-DOKC_WGSDAI`, and read **the same bank**: one layout (B3).
  When both states agree they are one build.
- They share the scratch set. The launch-parity zeroing and the doneA counts do not depend on DAI (source:
  `moe_fused` launch parity / MF zeroing), so either build leaves the scratch ready for the other (CLAIMED).
- The box's mixed soak and the T = 400 self-test (384 main + 16 small-T in one forward) exercise that hand-off.
- **Defaults:** main on, small-T off, per the decode A/B (fa8d0cd4 vs 1f2681b0): main T=256 -5.2 / -5.1 µs; b4 T=16
  +3.95 and T=8 +1.23 µs.
- **Caveat:** that b4 slowdown came from the decode file's B4FIN build. On the MoE board's own main build, Arm A at bs16
  was within A/A (1.2 µs). The small-T default is therefore T3's conservative choice. Box stage 4 times all four
  combinations to decide it.

## Supported SGLang configuration

| flag / mode | status |
|---|---|
| The judge's flags (`serving/RULES.md`): `--tp-size 8 --ep-size 8 --quantization modelopt_fp4 --moe-runner-backend marlin`, DFLASH (8 draft tokens), hierarchical cache, `--chunked-prefill-size 16384`, `--max-running-requests 32`, `--cuda-graph-max-bs-decode 32` | **supported**: the fast path sits in the Marlin branch only. Each EP rank holds 32 contiguous experts; prefill chunks are split into 384-token kernel chunks. |
| CUDA graphs on / off; the default scheduler overlap (forwards on one forward stream); the router side stream (joins before the experts) | supported (`_run` does host-side metadata checks only) |
| `--enable-two-batch-overlap`, `--enable-single-batch-overlap`, `--enable-pdmux` | **refused at load**: the layer stays stock, because one scratch set per device cannot serve concurrent MoE forwards |
| server config not published or unreadable at load | refused (stock) |
| non-SM90 device, expert TP, group size != 16, shapes other than 32 local experts x 4096 x 4096 top-8, a non-contiguous expert map, fewer than 64 global experts, a norm other than the weight-first eps-1e-8 one, inexact norm gain | refused (stock), before anything is freed |
| SP prefill on SM90 | stock raises for Marlin already (`forward_dispatched`); unchanged |

## Startup safety (tail)

- **Build.**
  - A child process in its own session builds under `min(1200 s, remaining layer deadline)`; on timeout its process
    group is killed.
  - The parent imports the reported library by path (B1 fix).
  - MEASURED (`tests/b1_import_check.py`): the judge image's torch 2.14.1 builds under an fcntl flock on
    `<build dir>/lock` (filelock), which the kernel releases if its holder dies. So a stale lock no longer deadlocks,
    but a live builder still blocks any `load_inline`, which the parent now never calls.
  - MEASURED (local sm_120): the build child creates **no CUDA primary context** on any device. R-S risk 1 does not
    occur there; box stage 1 re-measures it on the H200.
- **Deadline / latch / watchdog:** see the first table. A layer refused for its own reason (shape, norm, a self-test
  miss) does not latch; a build failure or a deadline miss does.
- **Self-test.**
  - Kernel vs the oracle with the kernel's own rounding (FP64), on the layer's real weights.
  - First layer per (device, builds): mixed batches at T = 1, 4, 8, 16, 17, 32, 128, 256, 385, 400. Later layers:
    T = 16 and 128.
  - Always: isolation batches at T = 32 and 128 (per expert), and a batch without local routes (exact zeros).
  - Bounds, all three MEASURED-based: **batch rel L2 < 1.2e-3, every row < 5.2e-3, every isolated expert < 2.8e-3.**
    Basis: `tests/out/image_check_m0b.json`, stock Marlin vs the M0b oracle. Marlin's own worst is 5.96e-4 (batch),
    2.55e-3 (row, an isolation batch) and 1.37e-3 (expert); each bound is 2x that, rounded up, by the rule
    pre-registered in `tests/image_check_m0.py`.
  - **Round 1's 6e-4 batch bound had no margin:** Marlin itself reaches 5.96e-4. A kernel exactly as accurate as
    Marlin could have failed its startup and silently served stock.
  - Real bugs (a wrong scale, expert or row) move >= 1e-2. The row and expert gates catch localized errors that the
    batch norm hides: tested with a perturbing stub (below).

## Evidence (local; the WGS kernel is sm_90a-only and has NOT been executed)

- **Patch rules (MEASURED):** `serving/tools/check_patch.py` reports CLEAN for both patches: 30.4 % / 30.5 % of the
  720 KB limit, longest added line 367.
- **Applies to the pinned base (MEASURED):** `patch -p1` on the three a55ab7d hook files (`git show`, read-only)
  reproduces all four overlay files of each variant byte for byte.
- **Token-level proof (generator asserts, unchanged).** Both variants copy CUDA_SRC verbatim except 9 asm lines that
  are wrapped with whitespace only. M0b's kernel text is M0's plus the `OKC_MRND` define and two `#if` blocks; taking
  every `#else` gives back M0's text byte for byte. The CUDA text is byte-identical to round 1.
- **Preflight matrix** (MEASURED, judge nvcc 13.0.88, `preflight/*.preflight.log`). Round 1 rows still hold, since the
  CUDA text is unchanged. Round 2 adds the missing states.

| build | compared with | result |
|---|---|---|
| M0, Arm A on, SC6 / plain | `cand_wgs_armA.py` (judge fdd88134) | device code IDENTICAL / IDENTICAL (r1) |
| M0, Arm A off, SC6 / plain | base `cand_keell_p.py` (judge 1c51e51c) | IDENTICAL / IDENTICAL (r1) |
| M0b, `OKC_MRND` at its default 0, SC6 | M0, Arm A on | IDENTICAL (r1) |
| M0b, MRND=1, Arm A on, SC6 / plain | M0 | PASS: regs 96, spill 0; sync / memory instruction counts unchanged; instr +864 (r1) |
| M0b, MRND=1, Arm A off, SC6 | M0, Arm A off | PASS, +864 instr (r1) |
| **M0b, MRND=1, Arm A off, plain** | M0, Arm A off, plain | **PASS (r2)**: regs 96, spill 0, instr 24,249 -> 25,113 |
| **M0b, MRND=1, Arm A on / off, LUT (non-PRMT scales)** | M0 LUT, same Arm A state | **PASS (r2)**: the LUT build spills 4 / 24 B (Arm A on) and 20 / 72 B (off), stack 8 / 16. **M0's LUT build spills identically** (`compile_m0_lut*.preflight.log`), so this is the parent's LUT path, not MRND. Real scales take SC6 (no LUT). |

- **Judge image on this PC's sm_120 card** (MEASURED, `tests/image_check_m0.py --variant m0|m0b`, final modules,
  `tests/out/*_r2final.log`): both variants OK on A, the FP64 spot check, B, C and the bounds rule.
  - **A** (oracle vs actual stock Marlin, unchanged rule): M0b 2.25-5.96e-4 and 97.0-99.6 % bit-identical; M0
    5.8-6.0e-3.
  - **A, new isolation cases** (T = 32 / 128 at offsets 0 / 96 / 224): M0b vs Marlin batch 2.4-4.4e-4, worst row
    8.2e-4 / 2.55e-3, worst expert 8.8e-4 / 1.37e-3 (local expert 10 at every offset), bit-identical 98.6-99.5 %.
  - **C** (14 round-2 contracts):
    - chunk dispatch main / small-T over T = 1..800;
    - the guard refuses unpublished configs and each of the three flags, and accepts the defaults;
    - `prepare_layer` under two-batch overlap: stock, no build, weights kept;
    - the give-up latch: one build attempt, then stock;
    - the 64-expert floor;
    - an exact oracle-writing stub passes the full sweep;
    - a past deadline raises `_StartupDeadline`;
    - **one expert off by 3.8e-3** (between the expert and row bounds): the expert gate catches it, while the batch
      (6.6e-4) and row gates pass;
    - **one row off by 7.8e-3:** the row gate catches it, while the batch (6.8e-4) passes;
    - the hang watchdog exits with code 70 in 4.4 s.

    The perturbation targets are derived from the bounds, and each fixture checks that its measured error lands in the
    intended band before the gate test counts.
  - The JSONs `tests/out/image_check_{m0,m0b}.json` are these final runs; the round-1 logs stay next to them.
- **Stock Marlin is not run-to-run bit-deterministic** (MEASURED, local box preflight, controls stage, sm_120). Two
  stock runs on identical weights (md5-equal) and inputs differed by up to 2.1e-4 rel L2 (99.87 % bit-identical); other
  pairs were exactly equal. CLAIMED cause: fp32 atomic reductions. So "match stock" cannot mean bit equality even for
  stock itself. M0b's 2-6e-4 gap to the oracle is the same order as stock's own run-to-run spread.
- **B1 regression check** (MEASURED, `tests/b1_import_check.py`, both variants OK, `tests/out/b1_import_check_*`):
  - the parent never called `load_inline`;
  - it imported the child's library in 0.00 s while another process held torch's build flock;
  - the library is registered under `_ext`'s key with DQ7, PDL off, and runs;
  - control: a fresh process on the old path (`_ext` -> `load_inline`) is still blocked after 25 s;
  - a 2 s build deadline raised `_StartupDeadline`, leaving no live process in the child's group;
  - **round 1's code turns the check red** (it calls `load_inline` in the parent).

## CLAIMED cost of M0b (unchanged) and of the per-range switch

- **Epilogue only.** +2 instructions per completed output value (one F2F to BF16, one BF16 widen). CLAIMED <= 0.2 µs per
  MoE call at T=256. Box stage 4 measures it as `m0b/m0` (R-K item 6).
- **Codegen.** +864 instructions (+3.5 %), so an i-cache / scheduling term of either sign is possible.
- **Per-range switch.** With the defaults a process builds two extensions (DAI on and off) instead of one: one more cold
  build per node (~70-90 s CLAIMED, timed in box stage 1) and one more child start per process (~5 s). The forward is
  one host comparison per chunk.

## Still to do

- **H200 batch** (`box/`, Yannic's GO via T3), after the delta reviews.
- **8-GPU full-depth agreement** (`box/full_depth_8gpu.sh`, NOT RUN) or the official serve check: real-weight 60-layer
  output match, exactly 220 tokens per request, TTFT <= 2x stock, rank-specific startup and memory.
- **Arm A defaults** per range, from box stage 4.
