# SMALL_T = (4, 32) and the second build: options (not implemented)

Written 2026-11-08, `date -u` 23:53 UTC, by the implementation sub-agent (Opus 5.5) for T3. Yannic decides. The
reshaped bytes in `patch.diff` keep SMALL_T and both builds exactly as before; nothing here is applied.

MEASURED = read from a retained record (cited `file:line`) or computed here by script from one; CLAIMED = derived,
predicted or inferred.

## What SMALL_T does today

- `runner.py` (`patch.diff`:2334-2338, 2472-2475): a chunk of 4..32 tokens runs the **small** build; every other
  chunk runs the **main** build.
- `build.py` (`patch.diff`:594-600): both builds compile the same source and read the same bank. They differ in one
  switch, `WGS_EAGER_RELEASE` (old `OKC_WGSDAI`):
  - main = eager: a whole phase-A unit releases phase B's readiness flag (doneAs) at its own segment end;
  - small = deferred: the flag release waits for the next segment's first stage.
  It moves a flag release; it changes no arithmetic and no summation order (CLAIMED, from reading `wgs_seg` /
  `wgs_flush`).
- The self-test calibrates the two builds separately: `MAIN_BLOCK_BOUNDS` and `SMALL_BLOCK_BOUNDS`, the latter from
  stage 3 Part A. Each cold process builds one extra extension: 64.2 s on one H200 (MEASURED,
  `h200/results/m0e_20261108T210612Z/raw_results/01_warm/run/stage_warm.json`, `built` 67.7 → 131.9 s).
- The reviewers' objection (`serving/m0e_final_20261108/REVIEW_final_sol.md` issue 2,
  `REVIEW_final_opus.md` M6): with 8-token DFlash verification, the scored concurrencies c = 1 / 4 / 16 / 32 are widths
  8 / 32 / 128 / 256. The boundary puts c = 1, 4 on one build and c = 16, 32 on the other, and the source comment says
  no serving measurement backs it.

## Where (4, 32) came from (MEASURED, records)

- **Decode board.** The decode file had a separate "b4" build for 4 <= T <= 32 with **other device features**: a
  single-pass column-parallel final (B4FIN) and early weights (WGSEI)
  (`problems/moe_w4a16/smallt_onelayout_20261102/NOTES.md:299-311, 349`). On that file the eager release was slower at
  the b4 shapes: judge 1f2681b0 against fa8d0cd4, d16 full +3.95 ± 2.05 µs, v1 sliding +1.23 ± 0.84 µs
  (`dev/kb/judge_checks.md:77`). Decode-board equal-work drift reaches about ±6 µs per shape with no MoE change
  (`dev/kb/judge_checks.md:76`).
- **The serving port.** On that basis T3 set "Arm A per build, main on / b4 off"
  (`serving/m0_20261103/README.md:218`). The serving port kept the (4, 32) range but none of b4's other features. The
  serving small build is the main build with the deferred release.
- **MoE board.** The same WGS code without b4's features, eager minus deferred: the eager release was faster or equal at
  every width. bs1 −0.46 µs, bs8 −0.98, bs16 −1.87 / −1.52 / −0.64, bs32 −0.76 / −1.12 / −0.25, bs128 −2.91 / −2.86 /
  −2.01, bs256 −1.00 / −0.90 / −0.43 µs. A/A spread up to 1.20 / 0.91 / 0.87 / 0.51 µs; beyond the spread only at
  bs128 (`problems/moe_w4a16/smallt_onelayout_20261102/NOTES.md:497-512`).

So (4, 32) rests on a decode-board measurement of a **different** build.

## The serving kernel itself: all four configurations on one H200 (MEASURED)

**Source.** `h200/results/m0qual_20261104T001640Z/04_timing/run/stage_timing.json` (md5 `5ff403f3…`). Summary table:
`h200/results/m0qual_20261104T001640Z/OPERATOR_REPORT.md:97-141`.

**Setup.**
- M0d, whose CUDA is byte-identical to M0e's, and the reshape is SASS-identical to M0e (`REPORT.md` §4).
- One H200, synthetic weights, MoE op only, CUDA-graph replay, event-timed, clean-clock rounds only.

**Arms.** Defined in `serving/m0_20261103/box/m0_box.py:92` as `CONFIGS` = (main eager, small eager):
| arm | main | small | what it is |
|---|---|---|---|
| m0d | eager | deferred | the shipped split |
| on | eager | eager | eager everywhere: option (b) |
| off | deferred | deferred | |
| swapped | deferred | eager | |
| aa | eager | deferred | a second copy of the default, as an A/A control |

The table below was copied by script (`tools/small_t_extract.py` → `evidence/small_t_m0d_timing.md`). It shows
median [p10, p90] of the paired per-round ratio:

| T | clean rounds | m0d median µs | small build at this T | on / m0d | aa / m0d | off / m0d | swapped / m0d |
|---|---|---|---|---|---|---|---|
| 1 | 300 | 45.76 | no | 0.9816 [0.8610, 1.1460] | 0.9955 [0.9634, 1.0314] | 1.0017 [0.8628, 1.1461] | 0.9972 [0.9653, 1.0331] |
| 4 | 300 | 63.36 | yes | 0.9730 [0.9454, 1.0005] | 0.9560 [0.9408, 0.9697] | 0.9731 [0.9445, 1.0055] | 0.9674 [0.9422, 0.9974] |
| 8 | 1000 | 88.88 | yes | 0.9842 [0.9607, 1.0102] | 0.9722 [0.9590, 0.9845] | 0.9866 [0.9609, 1.0076] | 0.9863 [0.9557, 1.0134] |
| 16 | 300 | 84.54 | yes | 0.9815 [0.9395, 1.0217] | 0.9530 [0.9376, 0.9654] | 0.9813 [0.9463, 1.0122] | 0.9785 [0.9385, 1.0166] |
| 32 | 1000 | 113.15 | yes | 0.9952 [0.9795, 1.0096] | 0.9830 [0.9721, 0.9938] | 0.9915 [0.9754, 1.0057] | 0.9941 [0.9757, 1.0100] |
| 64 | 300 | 158.14 | no | 0.9992 [0.9861, 1.0100] | 0.9983 [0.9868, 1.0094] | 0.9889 [0.9762, 1.0032] | 0.9895 [0.9812, 0.9965] |
| 128 | 1000 | 176.80 | no | 0.9986 [0.9789, 1.0179] | 0.9946 [0.9809, 1.0114] | 0.9920 [0.9681, 1.0163] | 0.9901 [0.9751, 1.0056] |
| 256 | 1000 | 220.61 | no | 0.9953 [0.9845, 1.0063] | 0.9936 [0.9826, 1.0049] | 0.9902 [0.9784, 1.0041] | 0.9892 [0.9779, 1.0001] |
| 385 | 300 | 263.18 | no | 0.9988 [0.9920, 1.0058] | 0.9985 [0.9898, 1.0060] | 0.9964 [0.9878, 1.0045] | 0.9954 [0.9879, 1.0040] |
| 1024 | 300 | 718.91 | no | 0.9993 [0.9948, 1.0046] | 0.9990 [0.9941, 1.0035] | 0.9906 [0.9849, 0.9963] | 0.9927 [0.9877, 0.9977] |

**How to read it.**
- At T = 4..32, "off" runs the same code as the default arm, and "on" and "swapped" run the eager code. Outside that
  range, "on" runs the same code, and "off" and "swapped" run the deferred code.
- The default arm reads slowest at small T even against its own A/A copy: aa / m0d is 0.956 at T4, 0.972 at T8,
  0.953 at T16 and 0.983 at T32. This is a position effect, also noted in `serving/release_m0d_20261104/MANIFEST.md:35`
  ("A/A offset 0.972 / 0.983 at T8 / T32, cause unestablished"). Ratios against the default arm are therefore biased;
  the cleaner contrast is between two non-default arms, on / off.
- **On / off** (CLAIMED: a ratio of the two medians above):
  - inside 4..32 (eager / deferred): T4 0.9999, T8 0.9976, T16 1.0002, T32 1.0037;
  - outside (eager / deferred, main build): T64 1.0104, T128 1.0066, T256 1.0052, T385 1.0025, T1024 1.0087.
  Every one is inside its arms' p10..p90 spread. **No width shows a resolvable difference between the two builds on
  the serving kernel.** At T >= 64 the deferred release reads about 0.25-1 % faster here; the MoE-board judge measured
  the opposite at bs128 (above). The evidence conflicts, and both effects are small.

## Options

### (a) Keep both builds and SMALL_T = (4, 32)

- **MEASURED backing on the serving kernel:** none. The record above shows no benefit at T = 4..32 (on / off 0.9976 at
  T8, 1.0037 at T32). The range's origin is a decode-board result for a build with other features.
- **Cost:**
  - one extra JIT build per cold process (64.2 s MEASURED, one H200);
  - a second calibrated bounds pair (`SMALL_BLOCK_BOUNDS`) and the Part A stage that produces it;
  - the boundary the reviewers read as load-level tuning. A comment cannot fix that, and Sol says so explicitly
    (`REVIEW_final_sol.md`, issue 2 "Smallest fix").
- **To defend (a):** a box width sweep (T = 1..64 plus the serving buckets, graph replays, A/A arms, alternating order)
  would have to show that the deferred build wins inside the range. The data above predicts it will not (CLAIMED).

### (b) Drop the second build: the main (eager) build for every width — recommended

**Speed** (CLAIMED, derived from the MEASURED record above):

| T (concurrency) | effect of (b) | basis |
|---|---|---|
| 8 (c = 1) | about −0.2 % (≈ −0.2 µs of 88.9 µs per MoE call) | on / off = 0.9976 |
| 32 (c = 4) | about +0.4 % (≈ +0.4 µs of 113.2 µs) | on / off = 1.0037 |
| 128 (c = 16) | 0 by construction: the code is unchanged | MEASURED same-code ratio on / m0d 0.9986 |
| 256 (c = 32) | 0 by construction: the code is unchanged | MEASURED same-code ratio on / m0d 0.9953 |

- Against the default arm directly: T8 0.9842 (−1.4 µs) and T32 0.9952 (−0.5 µs). That comparison carries the default
  arm's position offset, so it is not a gain claim.
- Both T8 and T32 effects are below what a single box run resolves.

**Startup:** one JIT build fewer per scale format: −64.2 s per cold process on one H200 (MEASURED increment).

**Code** (CLAIMED, not built):
- removed: SMALL_T and the second `kernel_defines` entry; `WGS_EAGER_RELEASE` and its deferred `#else` branch in
  `wgs_seg`, which only the small build compiles; the build-pair keys in `admission._MIXED`; the small entry of `exts`;
- unchanged: the three remaining main builds, SASS-identical to today's main builds. This packet's harness can prove
  it (`tools/sass_build.py`, `tools/sass_compare.py`).

**Self-test:**
- Keep the 32-row runner calls in `_check_blocks`. They exercise the T = 32 work split (c = 4) and now go through the
  main build.
- If eager and deferred produce bit-identical outputs, the calibrated `SMALL_BLOCK_BOUNDS` keep their meaning under a
  width-based name (for example `CHUNK32_BLOCK_BOUNDS`). This is CLAIMED: the switch moves only a flag release. It is
  unverified: no record compares the two builds on the same inputs.
- Settle it by a box comparison of both builds at T = 32 (bitwise), or by re-running Part A in the next stage 3. Part
  A has to run anyway, because the bytes change.
- `_EMPTY_TOKENS` and `_MIXED_TOKENS` keep their widths; their comments ("one small-build launch") change.

**Gates:** the next box run re-earns stages 1-3. The reshape already changes bytes, so `serving/tools/STAGES.md`
restarts at stage 1 either way. One box run can carry both changes.

**Effect on the review:** the load-split line goes away, and so does `SMALL_BLOCK_BOUNDS`' extra calibration path.
This removes the reviewers' most-likely-to-be-flagged item (Opus M6: "the first one to fix").

### (c) Other options

- **(c1) Deferred release everywhere (one build).**
  - For: the record above reads the deferred release 0.25-1 % faster at T >= 64 (on / off 1.0025-1.0104; CLAIMED,
    inside p10..p90).
  - Against: the MoE-board judge found the eager release 2.0-2.9 µs faster at bs128, beyond its A/A spread. Choosing
    (c1) would change the code that serves c = 16 / 32 today.
  - Not recommended without a dedicated, pre-registered A/B with A/A arms at T = 128 / 256.
- **(c2) Keep two builds but derive the boundary from a width sweep.** It costs a box sweep, and the data predicts no
  crossover. It also keeps a width-shaped dispatch that reviewers must still accept. Not recommended.
- **(c3) Make eager / deferred a kernel argument instead of a second build.**
  - It changes both builds' SASS (a runtime branch), with no measured benefit to choose between.
  - It still needs requalification. Not recommended.

## Recommendation

**(b)**: one build (the current main, eager release) for every width.
- It is the only option the serving kernel's own measurements support or are neutral to.
- It leaves the code that serves c = 16 / 32 untouched.
- It removes a JIT build, a calibration path and the reviewers' load-split objection.

Build it as a separate, small patch step on top of these reshaped bytes, with the same SASS proof for the three main
builds. Then run stages 1-3 once for both changes together.
