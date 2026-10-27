# bf16_proj r12 NOTES (m=128/256 GEMMs; 2026-10-27, 18:00 UTC stop lifted)

## SCORE FIRST
- Board row: dev/r11/cand_r11_b.py (md5 2543c8d7), scored 22ea3f25cceb483b **1.367x**. Router stays as it is.
  Scored m=128/256 times (judge us, ours / SGLang / floor):
  - m=128: qkv 16.2/17.2/8.4, o 7.4/7.3/4.0, pooler 23.8/25.8/14.6, unpooler 19.2/19.7/14.6
  - m=256: qkv 20.0/19.8/9.8, o 9.4/9.2/4.5, pooler 29.1/31.3/17.4, unpooler 24.7/24.5/17.4
- Those eight shapes are level with SGLang. Routes today: frozen cuBLASLt for pooler 128
  `(1, (66, 21, 4, 2, 0, 3, 35, 0, 5))`, pooler 256 `(0, (66, 135, 1, 0, 0, 2, 35, 0, 7))`,
  qkv 128 `(1, (66, 28, 4, 2, 0, 0, 35, 0, 4))`; qkv 256 and o 128/256 are plain `cublas`;
  unpooler 128 is `cublas_t`, unpooler 256 is `cublas`.
- The r10 LT sweep (check 68a48925, workspace 32 MB, heuristic top-48, split-K only on the first 6)
  is what froze those three. H200 ncu of the pre-LT kernels (cz7_f3) showed 2.0-3.3 TB/s, long_scoreboard
  on top, ~13% occupancy. o is CTA-starved (K=1024). lsk/lzk `MAX_ROWS=2` and max NB=4 so m <= 64.
- Checks used by this track are counted below. No `okc submit`.

## Check L1 hypothesis (written before launch)
File: dev/r12/cand_r12_lab.py = cand_r11_b.py + a prepare-only lab. The scored route is not changed.
Prepare times candidates against `kernel_fn` at the 8 shapes: CUDA graph replay, 512 MB flush between
replays, order alternated each round, median of cand/inc. Every timed candidate is checked against an
FP64 reference (same bar as the frozen LT apply: rel L2 <= max(5e-4, 1.25 x F.linear), finite, and for
LT the one-hot probe rows bit-exact). A graph replay must actually write the output (buffer poisoned
first) before a win is recorded.

- (H1) cuBLASLt, workspace 192 MB, both layouts, heuristic top-32, then one-knob mutations of the best
  heuristic config per layout (tiles 64/80/96/128/160/192/256, stages 64x4..128xAUTO, clusters 1x1..1x4
  and 4x2, split-K 1..16, reduction inplace and FP32, swizzle 0..2, custom 0..3). At least one of
  o128, o256, qkv256, unp256, poo256 beats the r11 route by >= 3% paired. qkv128 / poo128 may gain
  another >= 3% from a different tile or a larger split than the frozen one. Refute: every config is
  within +-3% of the incumbent (the installed heuristic is already the best Lt algorithm here).
- (H2) quack 0.6.5 SM90 CuTe BF16 GEMMs, explicit GemmConfig, `gemm_tuned.fn` (no autotuner, no process
  pool). swap-AB puts the weight on tile M and the batch on tile N; split-K SERIAL 2/4/8. Tried first on
  o256, qkv256, o128, qkv128 (furthest from the floor), at most a handful of compiles so prepare stays
  under ~270 s. A config beats the route by >= 3% on o or qkv. Refute: every tried config is slower, or
  the launch is not graph-correct.
- (H3) existing lsk/lzk: `_lsk_ok` / `_lzk_ok` are false for every variant at m=128 and m=256
  (m <= 2 * 4 * 8 = 64). The lab prints that and does not bypass the guard. Refute: some variant
  launches and beats the route by >= 3%.

Decision: freeze a (layer, m) into cand_r12_a.py only when the confirmed paired median cand/inc <= 0.97
and the candidate is not the incumbent. Otherwise the r11 route stays. A frozen choice that fails its
prepare self-check keeps the current route. No runtime autotune.

Accept for L1: 9/9 tests, prepare under 300 s, score within noise of 1.367 (the lab does not change
the scored graphs).

Method locked before launch (the hypotheses above are unchanged):
- LT workspace 192 MB. Per shape, graph the library calls (cublas / cublas_t / addmm), the installed
  LT algo, and up to 6 heuristic hits per layout (heuristic asks for 32). Mutation bases are the
  fastest graphed heuristic per layout, plus any heuristic algo id 66. One-knob mutations, split-K
  first (1..16, reduction inplace or FP32), then tiles, clusters, stages, swizzle 0..2, custom 0..3.
  Screen is 4 paired reps; confirm is 16. A LABWIN requires confirm ratio <= 0.97, not the incumbent,
  and a poison-replay of the graphed output (nan, then replay) that passes the precision bar.
  LT candidates must also match the one-hot probe rows bit-exactly, the same bar `_lt_err` uses.
- First four shapes get 13 s, the last four 8 s. The LT search stops at 205 s from prepare start so
  quack still fits. Quack is at most 3 compiles (stop after one that took > 25 s, none started after
  255 s): explicit GemmConfig, `gemm_tuned.fn`, swap-AB, split-K SERIAL. No autotuner.
- lsk/lzk are only probed through `_lsk_ok` / `_lzk_ok`. The guard is not bypassed.

## Deadline
The 18:00 UTC stop is lifted. The H200 dev session is 2026-10-27, target start 16:15–16:30 UTC.
The agenda is the section below, written at 15:06 UTC. Cap stays at 4 bf16 checks per UTC day.
This track has used 4 of 4 on 2026-10-27, so the session measures and does not `okc check`.
When `okc problems --json` shows the quota rolled over, the new day gets its own 4. Never
`okc submit`. Local GPU jobs only through `dev/gpurun`.

## Checks
Track cap: 4 bf16 checks per UTC day. One in flight. Never `okc submit`.

- L1 `7db044329627417b` — `dev/r12/cand_r12_lab.py` (md5 0c5fd61c). Done. passed, 9/9,
  speedup 1.38116, CI [1.3604, 1.4019], score_us 3497.65, baseline 4830.8. Prepare 102.7 s.
  The CI covers the board 1.367x. Scored route unchanged (no LABWIN). No `cand_r12_a.py`.
  Log: `dev/r12/profiles/cand_r12_lab.7db044329627417b.log`.
- L2 `9085c5444b1a463d` — `dev/r12/cand_r12_lab2.py` (md5 2cefdf1b). Done. passed, 9/9,
  speedup 1.37046, CI [1.3499, 1.3910], score_us 3524.95. Prepare 136.1 s. Scored route
  unchanged (the lab restores the table). Log:
  `dev/r12/profiles/cand_r12_lab2.9085c5444b1a463d.log`.
- A `a2299f3c4d3b4a3f` — `dev/r12/cand_r12_a.py` (md5 fb695806). Done. passed, 9/9,
  speedup 1.39417, CI [1.3733, 1.4151], score_us 3464.99, baseline 4830.8. Prepare 102.1 s.
  Both new LT algos installed (`[lt]` poo128 `LTt:66/15/k1r0/s1c3/st35/cl5` err 2.1e-04,
  poo256 `LTt:66/17/k1r0/s0c0/st35/cl5` err 2.1e-04). qkv128 stayed `LTt:66/28/k4r2`.
  Judge pooler m=128 is 20.91 µs (1.206x vs SGLang 25.23); pooler m=256 is 24.20 µs
  (1.260x vs 30.50). The board row was 1.3665. Log:
  `dev/r12/profiles/cand_r12_a.a2299f3c4d3b4a3f.log`.
- B `6771fc588ad440b2` — `dev/r12/cand_r12_lab3.py` (md5 de4c1c8b). Done. passed, 9/9,
  speedup 1.38394, CI [1.3632, 1.4047], prepare 107.1 s. Scored route unchanged
  (check A pooler LT blobs). No LABWIN. Best SA=1 ratio was 1.4552 at router m=32
  sc=16. The other five were 1.57–2.42. Precision held (err ~3e-06). Not frozen.

### L1 verdict (appended after the run; hypotheses above are unchanged)
- (H1) partial. The slice that ran (library + <=6 heuristic graphs per layout + split-K mutations
  of those bases) has no confirmed >= 3% win. Tiles, stages, clusters, swizzle, and custom were
  not built: each shape hit `R12_GRAPH_CAP=32` in 0.1–0.2 s, and the queue is splits-first.
  32 graphs in 0.2 s is about 6 ms/graph, so a cap near 700 is a few seconds per shape.
  Heuristic tiles outside `R12_TILES` did show up (184, 193) and cluster 9 showed up.
- (H2) refuted for the three swap-AB + SERIAL split-K 4/8 configs that compiled. Precision was
  fine. They were 4.0–5.6x slower. Compile was 1.2–1.4 s, not ~30 s. No-swap, sk=1 is still open.
  `LABQ stop compiled=3` at 102.7 s because the cap was 3.
- (H3) confirmed. `LSKMAX` / `LZKMAX` launchable at m=128/256: NONE. Guard stays.

Closest confirms (lab cold-L2 ratio, not judge microseconds). None cleared 0.97:
- o256 inc cublas. cublas_t confirm 0.9760 (2.40%). NULL on that shape was 0.9896. Not frozen.
- qkv128 inc frozen LTt 66/28/k4r2. Best screen LTt 66/17/k3r1 0.9752, confirm 0.9887.
- poo128 best confirm LTt 66/18/k2r2 0.9882.
- poo256 screen-tied cublas_t, confirm 1.0625. Do not switch.
- qkv256, o128, unp256, unp128: nothing faster than the incumbent on confirm.

Judge microseconds of this same route (profile, ours/SGLang): m=128 qkv 15.54/16.75,
o 7.11/7.34, pooler 23.21/25.79, unpooler 18.87/19.81; m=256 qkv 19.40/20.02, o 9.17/9.42,
pooler 28.46/30.96, unpooler 23.59/24.11.

## Check L2 hypothesis (written before launch)
File: `dev/r12/cand_r12_lab2.py` = cand_r11_b.py + a new prepare-only lab. `cand_r12_lab.py` is left
as the L1 record. The scored route is not changed (the lab snapshots `state["table"]` and restores it).

- (H1b) The cross L1 did not run. Per shape, both layouts. Bases: the incumbent LT attrs if any,
  plus heuristic algo id 66 (else the first heuristic row) per layout. Wave A: tiles =
  base tiles, then heuristic tiles (so 184 and 193 are included), then `R12_TILES`, crossed with
  splits {1, 2, 4, 8} and reduction {0 if split==1 else 1 and 2}. Stages, cluster, swizzle,
  custom, and inner stay at the base. Wave B, on the best two LT configs with screen ratio
  <= 1.10 (distinct tile/split): stages {35, 18, 17, 16, 36, 34} crossed with clusters
  {0..9}, then swizzle 0..2 and custom 0..3 as one-knob changes. Graphs are dropped after the
  6-rep screen. Confirm is a fresh capture, 20 reps, only for screen ratio <= 1.03 (at most 4).
  A LABWIN is still confirm ratio <= 0.97, not the incumbent, poison-replay clean.
  At least one of o128, o256, qkv256, unp256, poo256, qkv128, poo128 beats its r11 route by
  >= 3% paired. Refute: every confirm is inside 3%.
- (H2b) quack, same `gemm_tuned.fn` call, no autotuner. Eight compiles, no-swap first, one swap
  with sk=1 at the end. Not the three L1 configs. Stop only on device death, a compile over 20 s,
  or the time cap. A no-swap config beats the route by >= 3% on o or qkv. Refute: all eight are
  slower or fail precision.
  Plan: o256 128x256 c1x2 coop sk1; o256 256x128 c1x2 coop sk1; o256 128x128 c1x2 pingpong sk1;
  o256 128x256 c1x2 coop sk2; qkv256 128x256 c1x2 coop sk1; qkv256 256x128 c1x2 coop sk1;
  qkv128 128x128 c1x2 pingpong sk1; o256 128x256 c1x2 coop swap sk1 (the swap control).
- (H4) splitKreduce, folded into this same check (no extra `okc check`). Judge profile of the
  board row `cand_r11_b.22ea3f25cceb483b`: qkv m=128 is 2.8 µs of 15.8 in
  `cublasLt::splitKreduce_kernel` (profile 20), pooler m=128 is 3.3 µs of 25.9 (profile 22,
  the sweep's line 158). Those incumbents are the frozen split-K algos (qkv128 k4, pooler128 k4).
  Wave A times split 1 (no reduce kernel) on every tile. A no-split or in-place algo beats that
  route by >= 3% paired on qkv128 or pooler128. Refute: the k=1 confirms stay inside 3%.
  Sweep claim, checked against `dev/r11/profiles/cand_r11_b.22ea3f25cceb483b.log` before launch:
  the quoted `[lt] poo128 … err 1.1e-04` is line 18, `LTt:66/21/k4r2/s0c3/st35/cl5`. That is
  split-K 4, reduction 2. Line 20 installs it. It is the kernel the profile shows next to
  `splitKreduce`, not an unused no-reduce alternative. The log has no other poo128 lt line.
  The no-reduce form of that same tile is wt=1, attrs `(66, 21, 1, 0, 0, 3, 35, 0, 5)`. The
  qkv twin is wt=1, `(66, 28, 1, 0, 0, 0, 35, 0, 4)`. L2 builds those two before the rest of
  the cross and confirms them even when the screen is outside 3%. `LABH4` records it. A freeze
  still needs confirm ratio <= 0.97.
- (H5) `rk::rk_zero`, folded into this same check. Profile: router m=32 is 0.7 µs of 4.2
  (profile 14), m=128 is 0.8 of 6.2 (profile 24), m=256 is 0.8 of 7.5 (profile 29). The scored
  route is tmap, and PDL is already on: `rk_zero` calls `griddepcontrol.launch_dependents` at
  its first instruction, and `_tmap_kernel` is launched with `launch_pdl=True` and waits
  (`gdc_wait`) only before the atomic. Option (a) is the incumbent, not a new candidate.
  Option (c) cannot launch from this file: `RK_VARIANTS` is empty, so there is no rk kernel
  to switch onto the cluster/DSMEM path. The lab measures wall-clock, because the profile total
  is the sum of kernel durations and would count a zero that PDL already hides.
  Two probes, router m=32, 128, 256 only:
  - diag: the existing tmap kernel with the zero done before the timed replay, so the replay
    has no `rk_zero`. This is a measurement, not a freezable route (the zero would sit outside
    the judge's timed call). Printed as `LABR`, never `LABWIN`.
  - tz: a store kernel, same tile as the frozen tmap config, split forced to 1, plain `tl.store`,
    no `rk_zero` and no atomic. The output is fully written by that one launch. This one can
    freeze. `LABWIN router {m} {pct:.2f} tz {bm} {bn} {bk} {nw} {ns} {sw}` only if the 12-rep
    paired ratio <= 0.97 and the fp32 reference check plus poison replay pass.
  A legal no-zero path beats tmap by >= 3% on one of those three shapes. Refute: diag and tz
  both stay inside 3%, which means the fill is already off the wall clock or the split is
  earning more than the launch costs. An in-kernel semaphore zero (option b) is not in this
  check: a stuck spin would fail prepare and take the LT result down with it. It is the next
  step only if diag shows a >= 3% wall-clock gap and tz does not capture it.

Caps so prepare stays under 300 s: shape deadline 16 s, LT stops starting shapes at 230 s from
prepare start, graph cap 700 with the last 140 reserved for wave B, quack only if elapsed < 268 s,
router only if elapsed < 286 s. Screen drops a graph immediately. Eager filter stays
`eager > inc_us * 2.2 + 30`. lsk/lzk are only printed through the guards.

Accept for L2: 9/9, prepare under 300 s, score within noise of 1.367, and the log shows wave A
and wave B actually ran (LABWAVE lines) plus the quack and router lines or an explicit skip.

### L2 verdict (appended after the run; hypotheses above are unchanged)
Check `9085c5444b1a463d` passed, 9/9, prepare 136.1 s, score 1.370x (route unchanged, so this is
still the r11 route). Wave A and wave B ran on all 8 shapes. NULL on o256 was 0.9872.
- (H1b) partial, two freezes. Confirmed paired wins, poison-clean, not the incumbent:
  pooler m=256 `LTt:66/17/k1r0/s0c0/st35/i0/cl5` ratio 0.8534 (14.66%), workspace 0.
  Two siblings of that tile confirmed 13.19% and 9.23%. Incumbent was `LT:66/135/k1r0`.
  pooler m=128 `LTt:66/15/k1r0/s1c3/st35/i0/cl5` ratio 0.8944 (10.56%), workspace 0.
  Siblings confirmed 10.12% and 9.92%. Incumbent was `LTt:66/21/k4r2`.
  Everything else stayed inside 3% on confirm. o256 screen 4.52% fell to confirm 1.0024.
  qkv128 best confirm was 0.9709 (2.91%, tile 15 k1 cluster 6), under the bar.
  unp256 best confirm was 0.9713 (2.87%). Neither is frozen.
- (H2b) refuted. All eight quack configs compiled (1.2–1.5 s for the first, then cached) and
  missed precision nowhere. Best was o256 128x128 pingpong sk1 at ratio 1.066. The rest were
  1.37x to 3.56x slower.
- (H4) the pinned same-tile no-reduce clones lost. qkv128 `LTt:66/28/k1r0` confirm ratio 1.7337.
  pooler128 `LTt:66/21/k1r0` confirm ratio 1.6591. Removing the reduce on the incumbent tile is
  slower. A different tile with split 1 did win on pooler 128 (the 10.56% line above) and is
  the freeze. qkv128 has no freeze.
- (H5) diag (zero outside the timed replay) is 13.27% / 9.92% / 8.02% at router m=32 / 128 / 256.
  That gap is real and is not freezable: the zero would sit outside the judge's timed call.
  tz (split forced to 1, plain store) is 2.70x / 4.84x / 4.37x slower, so the split is earning
  more than the launch costs. No router LABWIN. An in-kernel zero that keeps the split is still
  open, and it is not in the freeze file.

## Check A hypothesis (written before launch)
File: `dev/r12/cand_r12_a.py` (md5 fb695806), cand_r11_b.py plus the two LT overrides. No other
route changes. qkv128 stays `LTt:66/28/k4r2`. Local routing gate passed (`replay` and `gate`
ALL OK). On sm_120 every frozen LT blob is rejected, the restore path ran
(`[r12] restored previous lt poo128 poo256`), and the pre-LT route still matched the replay.

- Pooler m=128 installs `LTt:66/15/k1r0/s1c3/st35/cl5` (wt=1). Pooler m=256 installs
  `LTt:66/17/k1r0/s0c0/st35/cl5` (wt=1). Each already passed the lab's bit-exact probe, rel-L2
  bar, and poison replay on H200. If the new blob is rejected or fails `_lt_err`, prepare
  installs the previous frozen algo (pooler 128 `LTt:66/21/k4r2`, pooler 256 `LT:66/135/k1r0`).
  The pre-LT `cublas_t` entry is only what remains if that restore also fails.
- Expect the judge pooler m=128 and m=256 rows to drop by about the lab ratios (0.89 and 0.85
  against the cold-L2 incumbent) and the other scored rows to stay on the r11 route. 9/9,
  prepare under 300 s. Refute: `[lt]` keeps the old entry, or the score is not above the
  unchanged-route noise band around 1.37.

## Check B hypothesis (written before launch)
File: `dev/r12/cand_r12_lab3.py` = cand_r12_a.py plus a prepare-only probe. The scored route stays
the check A route. Job `6771fc588ad440b2`, queued 2026-10-27 14:21 UTC, after A finished and the
local smoke did not fault the device. This is check 4 of 4.

L2 already measured `rk_zero`. PDL is the incumbent. Taking the zero out of the timed replay was
8–13% faster (LABRHEAD), so the 0.7–0.8 µs is on the wall clock. The split-1 store kernel was
2.7–4.8x slower, so the split stays. `RK_VARIANTS` is empty, so `rk_clusters` cannot launch from
the base module. This probe instantiates two copies of the existing `rk_kernel` (var 0: TN 64,
MT 32; var 1: TN 64, MT 128) and launches them with SA=1, SC in {8, 16}. SA=1 reduces inside the
cluster and stores once: no `rk_zero`, no atomic. The zero is not a separate launch, and the
output does not depend on a previous call.

- Router m=32 uses var 0. Router m=128 and m=256 use var 1. A LABWIN requires a 12-rep paired
  ratio <= 0.97, fp32 reference within max(5e-5, 4× incumbent error), and a poison replay.
- The table is not written. Expect the judge score to match check A within noise, and the log
  to show `LABRK` lines or a build failure. Refute: every SA=1 launch is inside 3% or fails
  precision. A win is recorded and not installed (no 5th check today to freeze it).

### Check A verdict
`a2299f3c4d3b4a3f` passed, 9/9, prepare 102.1 s, speedup 1.39417, CI [1.3733, 1.4151].
The CI sits above the board row 1.3665. Profile 22 (pooler m=128) is one nvjet kernel,
20.4 µs, no splitKreduce. Profile 27 (pooler m=256) is one kernel, 25.6 µs. Router still
launches rk_zero (0.8 µs at m=128).

Local smoke of lab3 (`dev/r12/logs/smoke_lab3.log`): built in 10.5 s, router m=32 sc=8
err 3.3e-06, graph and poison passed, LABDONE, SMOKE CALL OK. The local ratio was 1.10
(this GPU is sm_120). H200 is the measurement.

### Check B verdict
`6771fc588ad440b2` passed, 9/9, prepare 107.1 s, speedup 1.38394, CI [1.3632, 1.4047].
The scored route is the check A route (`[r12] no override`, both pooler LT blobs installed).
Judge pooler m=128 is 20.74 µs and pooler m=256 is 24.59 µs, next to check A's 20.91 and 24.20.
Router m=128 is 7.43 µs and router m=256 is 8.18 µs. The lower point estimate sits inside
check A's CI. No router change was installed.

SA=1 cluster stores are precise (err 2.6e-06 to 3.3e-06) and slower than tmap on every shape.
No LABWIN. Best of the six was router m=32 sc=16, ratio 1.4552. The others were 1.57 to 2.42.
Refute stands: keeping the split inside a cluster does not pay for replacing tmap. Do not freeze
an rk route from this log. The 0.7 µs `rk_zero` is still on the wall clock.

### Local router-zero probes (not checks)
`dev/r12/probe_router_zero.py` on the 5070 Ti (70 SMs). Scored grids are 132 and 128 CTAs,
so they cannot all be resident here. m=32 tmap needs 172 KB of shared memory; this GPU allows 101 KB.

- tma ATOMIC=2 (workspace tile, last CTA copies it out and re-zeros it). Precise and poison-clean.
  m=128 ratio 1.0777. m=256 ratio 1.0556. Slower than tmap. The copy costs more than `rk_zero`.
  Do not spend a check on it.
- First-writer store, 128-trip spin, same tile as tmap but at a split that fits (m=128 split 17,
  m=256 split 8). Precise, poison-clean, counters reset to 0. m=128 ratio 1.0000. m=256 ratio
  1.0625. The protocol gives back what dropping the zero saved. A shorter spin is the follow-up
  in `dev/r12/logs/probe_router_zero_spin16.log`. Not a check. Cap is 4 of 4.
  The shorter spin (16) was ratio 1.0071 at m=128 and 1.0625 at m=256. Same conclusion.
- Prologue zero (split 0 stores zeros, then every split atomic-adds). Precise and poison-clean.
  Same-split ratios 1.0881 at m=128 and 1.1250 at m=256 (`dev/r12/logs/probe_router_pz.log`).
  Slower than the first-writer. Not the next check.

## Check C hypothesis (written before launch, not launched)
File: `dev/r12/cand_r12_lab4.py` (md5 8b6e7187) = cand_r12_a.py plus a prepare-only first-writer
probe. The scored route stays the check A route. This is the first check of the next UTC day.
Today's cap is 4 of 4, so it is not launched on 2026-10-27.

L2 showed that deleting `rk_zero` outside the timed call is 8–13% faster, and that PDL does not
hide it. Check B showed a cluster store that keeps the split is 45–140% slower. Two local
protocols that keep the tmap main loop:
- tma ATOMIC=2 was 5–8% slower. The copy-out costs more than the zero. Not in this file.
- First-writer at the same split as tmap tied at m=128 (ratio 1.00) and lost 6% at m=256, on
  splits that fit in 70 SMs. Counters reset, poison passed, err ~3e-06.
The smoke of this file (`dev/r12/logs/smoke_lab4.log`) repeats that: m=128 split 17 against the
scored split-33 tmap printed ratio 0.9167, and m=256 split 8 against split 16 printed 0.9552.
That gap is the split change. The same-split probe did not show it. m=32 does not launch here
(172 KB shared memory, 101 KB limit). No LABWIN is printed unless the split is the scored one.

On H200 the scored grids are 64, 132, and 128 CTAs against 132 SMs, so they are resident and
this probe runs them unchanged. A LABWIN requires a 12-rep paired ratio <= 0.97, fp32 error
within max(5e-5, 4× incumbent), a poison replay, and counters back at 0. The table is not
written. Expect the judge score to match check A within noise. Refute: every scored shape is
inside 3%, or the launch faults. A win is recorded and installed only by a later check.
The H200 agenda runs this probe on the dev VM first. If that log has no LABWIN, do not launch
this check.

## H200 dev session agenda

AGENDA READY 18

Target start 16:15–16:30 UTC. `bash h200/remote_dev.sh up` is already done before this list
(clock lock 1980 MHz) and is not part of the 18 minutes. Confirm `bash h200/remote_dev.sh status`
shows `okc_dev` up. The GPU lock is `~/okc_dev/run.lock`: one `run` at a time. `--timeout` kills
the command (exit 124) and releases the lock. Do not `okc check` or `okc submit`.

Incumbent: `dev/r12/cand_r12_a.py` (md5 fb695806), check `a2299f3c4d3b4a3f`, speedup 1.39417,
CI [1.3733, 1.4151], vs row 1.3665. Pooler on that check is 20.91 µs at m=128 and 24.20 µs at
m=256. Paired ratios below are against this file on the same run. The idea-doc gates 25.9 µs
and 30.2 µs are behind this file.

Issue B1, then B6. That is the 18 minutes (8 + 10). B4 is the B1 command. B8 is a gated extra
of 10 minutes and is not in the 18. Do not issue B2, B3, B5, B7, B9, or B10.

Labs already green on the 5070 Ti:

- `dev/r12/run_lab4.py` drives `dev/r12/cand_r12_lab4.py` (md5 8b6e7187) with the smoke flag
  unset. Log `dev/r12/logs/run_lab4.log`: m=32 caught the 172 KB shared-memory fault, m=128
  skipped `grid 132 > 70`, m=256 skipped `grid 128 > 70`, `LABDONE`, `LAB4 RUN OK`. Prepare 1.0 s.
- `dev/r12/lab6_cheap.py` log `dev/r12/logs/lab6_cheap.log`: sibling lzk built in 11.3 s for
  sm_120a. Pooler encode q=54, 4604 exceptions, max 31 per 16-row block. Variant 80 (BN=64, S=2)
  rel L2 1.486e-03 / 1.496e-03 / 1.484e-03 at m=32 / 40 / 128, probe rows bit-exact, `LAB6 GREEN`.
  Variant 81 (BN=128, S=2, 160 KB) returned cuda error 1 because opt-in shared memory is 101376.
  BN=256 is 327680 bytes at WK=8 and S=2 and is not in the binary.
- sm_120a resources of that cubin: `<NB=4,RBW=8,D=1,MINB=1,GM=2>` REG 255 STACK 272;
  `<4,4,1,1,2>` REG 218 STACK 0. sm_90a can differ. The H200 build directory is the `LAB6 SO` line.

### B1 drop rk_zero — 8 min

Same measurement as B4. PDL is already the incumbent and still leaves the zero on the clock.
rk_clusters lost on check B (best ratio 1.4552). Local tma ATOMIC=2 and prologue-zero lost.
This run is the first-writer at the scored split.

```bash
bash h200/remote_dev.sh run --timeout 15m -- python3 dev/r12/run_lab4.py
```

Decision: a keep is a `LABWIN router <m>` line (12-rep paired ratio <= 0.97 at the scored
split, poison-clean, counters back at 0). Record it. Do not okc-check today, and do not treat
`cand_r12_lab4.py` as the install: the probe does not write the table. The next UTC day's
check is a new freeze written from that LABWIN. If every scored shape has ratio > 0.97, or
the launch faults, stop the router-zero line and do not launch check C.

### B2 qkv m=128 no-split — 0 min

Closed by check `9085c5444b1a463d`. Same-tile `LTt:66/28/k1r0` ratio 1.7337. Best other tile
in that set was 0.9709.

```bash
bash h200/remote_dev.sh run --timeout 20m -- python3 h200/judge_replica.py dev/r12/cand_r12_lab2.py --problem bf16 --shapes-re 'layer=qkv_gate.*m=128' --vs dev/r12/cand_r12_a.py --no-tests --max-reps 4 --flush-mb 512 --json h200/results/dev/b2.json
```

Decision: do not issue. That tile set is closed.

### B3 pooler m=128 no-reduce sibling — 0 min

The sweep line was the installed split-K algo. Tile 15 is the frozen winner in `cand_r12_a.py`.
Tile 21 with k=1 lost (ratio 1.6591).

```bash
bash h200/remote_dev.sh run --timeout 20m -- python3 h200/judge_replica.py dev/r12/cand_r12_a.py --problem bf16 --shapes-re 'layer=pooler.*m=128' --no-tests --max-reps 4 --flush-mb 512 --json h200/results/dev/b3.json
```

Decision: do not issue. Re-timing the frozen file does not test a new algo.

### B4 in-kernel rk_zero — 0 min

Same command as B1, same decision. The prologue-zero kernel (local ratios 1.0881 and 1.1250)
stays out of the file.

```bash
bash h200/remote_dev.sh run --timeout 15m -- python3 dev/r12/run_lab4.py
```

Decision: do not issue a second copy. One B1 run covers B4.

### B5 router 32-to-23-bit escape count — 0 min

Offline CPU count of how often the low plane escapes. No kernel until that count exists.

```bash
bash h200/remote_dev.sh run --timeout 2m -- python3 -c 'print("B5 is a CPU escape-rate count. Do not occupy the H200 lock.")'
```

Decision: do not issue.

### B6 cheap half, BN=128 S=2, no TMA, pooler m=128 and m=256 — 10 min

`dev/r12/lab6_cheap.py`. Variant 81 is NB=4, RBW=8, D=1, MINB=1, GM=2 (in-loop patch, no TMA,
no patch buffer, 160 KB). S=2 is the cluster K-split already in lzk. The frozen module cannot
express this: its max BN is 32 and `LZK_MAX_ROWS=2` caps m at 64. BN=256 is not compiled.

```bash
bash h200/remote_dev.sh run --timeout 20m -- python3 dev/r12/lab6_cheap.py --time --reps 12
```

Decision: a keep is both `LAB6 pooler 128` and `LAB6 pooler 256` with ratio <= 0.97, no
`poison` line, and both `LAB6 bn128 m=128` / `m=256` errors under 5e-3. Record the LABWIN
lines. Do not okc-check today. Anything else (a `SKIP`, a ratio > 0.97, a poison line, a
`time FAIL`) stops the item. Do not start the wgmma kernel in this session. Local sm_120a
already spills the BN=128 kernel (255 regs, 272 bytes stack). If the H200 cubin also has
STACK > 0 and the ratio loses, this source is spill-bound and the byte model is still open.
The stop on wgmma still holds for this session. Read resources with the B8 command only when
the keep rule hits; otherwise the `LAB6 SO` path in the log is enough to inspect later.

### B7 rANS on the 4-bit plane — 0 min

Needs an offline compressed-size ratio and a decode-cost estimate before any kernel.

```bash
bash h200/remote_dev.sh run --timeout 2m -- python3 -c 'print("B7 needs an offline rANS ratio first. Do not run a kernel.")'
```

Decision: do not issue.

### B8 SASS / i-cache of the B6 cubin — 0 min unless B6 keeps

The scored m=128/256 route is cuBLASLt. A dump of today's lsk/lzk does not move that route.
The dump that can matter is the sibling that just ran, and only after B6 keeps both shapes.

```bash
bash h200/remote_dev.sh run --timeout 10m -- python3 h200/sass_sizes.py /tmp/okc_lzk_b6_latest
```

Decision: do not issue unless both B6 pooler ratios are <= 0.97. If it is issued, record the
sizes and stop. Do not rewrite the kernel from the dump in this session. This 10 minutes is
outside the 18.

### B9 qkv m=32 onto the compressed path — 0 min

Lost in r2, cz7, and r7. One small-m row, off the m=128/256 target.

```bash
bash h200/remote_dev.sh run --timeout 15m -- python3 h200/judge_replica.py dev/r12/cand_r12_a.py --problem bf16 --shapes-re 'layer=qkv_gate.*m=32' --no-tests --max-reps 4 --flush-mb 512 --json h200/results/dev/b9.json
```

Decision: do not issue.

### B10 evict_last on x, evict_first on W — 0 min

pooler and unpooler at m=16/32. Off the m=128/256 target. An ncu sector split is the only
measurement that would settle it, and this session does not spend the lock on it.

```bash
bash h200/remote_dev.sh run --timeout 15m -- bash h200/ncu.sh --cand dev/r12/cand_r12_a.py --problem bf16 --shape 'm 16, layer pooler' --set fast --count 3 --out /tmp/ncu_b10 --name poo16
```

Decision: do not issue.

### E1 v10 vs the plain o route — queue with E0

Kernel edits stay paused until E0 is back. This is the other profile to queue
in that same session, not a check. v10 (WK=4, BN=32, S=1) was the least-bad
compressed `o` tile and still lost: m=1 ratio 1.1447, m=8 ratio 1.1338, check
`7aec9601928249de`. The question is whether that loss is extra instructions
per byte (the 12-bit decode) or the same stalls as the plain route
(long_scoreboard, not_selected, occupancy).

Four ranges, in order, one eager launch each. Warmup and a 512 MB flush sit
outside the range. Plain is `kernel_fn`: m=1 is lsk `L0` (`lsk_kernel<1, 1, 2, false, 2>`),
m=8 on that check was `D16/64/256/s1/w4/st4S`. v10 is
`lsk_kernel<1, 2, 2, false, 2, true, 4>`. `--clock-control none` so ncu does
not lock the base clock. `--cache-control none` so x can hit L2. A higher
`inst/dramB` at the same top stall is decode cost. The same inst/byte with a
higher long_scoreboard or lower occupancy is the fixed-overhead story.
`ERR_NVGPUCTRPERM` means the container has no counters; skip, do not retry
on this pod.

```bash
bash h200/remote_dev.sh sync okc-h200 dev/r12/ncu_e1_v10.py dev/r12/ncu_e1_v10.sh dev/r12/lab_e1.py dev/r12/cand_r12_a.py
bash h200/remote_dev.sh run --timeout 20m -- bash dev/r12/ncu_e1_v10.sh
```

Read `NCUV10` and the stall table in the run log. The csv is
`h200/results/dev/e1v10/e1v10_raw.csv` (fetch that path). If the row count is
not 4, a plain launch emitted an extra kernel; match names to the `NCUV10 RANGE`
lines and do not trust the four labels. No `okc check`. Do not submit.

## H200 session results (2026-10-27, queue)

Submitted row, reported by the orchestrator: run `9a6aabaa811e487f` of `cand_r12_a.py` scored 1.376×.
This session did not `okc check` or `okc submit`. B8 was not queued.

- `0003-bf16-lab4` rc=0, 13 s. Log `dev/r12/logs/h200_0003_lab4.tail.log`. Scored first-writer
  ratios 1.2462 (m=32, 10.37 vs 8.45 µs), 1.2212 (m=128, 13.15 vs 10.88 µs), 1.2175 (m=256,
  14.69 vs 12.22 µs). Precise (err ~2.6e-06). No LABWIN. Decision: refute. Stop the router-zero
  line. Do not launch check C. Do not write a freeze.
- `0004-bf16-lab6cheap` rc=0, 26 s. Log `dev/r12/logs/h200_0004_lab6.tail.log`. BN=128 S=2 launched
  on the H200 (opt-in 232448, smem 160 KB) and was precise (err 1.485e-03 / 1.476e-03). Paired
  against the frozen LT route: m=128 ratio 4.7373 (110.82 vs 23.26 µs), m=256 ratio 7.6425
  (207.17 vs 27.81 µs). No LABWIN. Decision: not a keep. Do not start the wgmma kernel. Do not
  queue B8. The sm_120a cubin of this source spills (255 regs, 272 B stack); the loss is large
  enough that this variant is closed either way.

## U1–U3 hypothesis (written before the H200 lab)

File: `dev/r12/lab_u123.py`. Imports `cand_r12_a.py` read-only. One prepare, then paired
cold-L2 graph A/B. Does not install a route, does not `okc check`, does not submit.
cuBLASLt stream-K is not re-swept: the r10/r12 library search at m=256 did not confirm a
≥3% algo. This lab uses the repo `_sk` MODE, which has never been timed at qkv m=256.

- (U2) qkv bucket 256, timed at m=160, 192, and 256 because the bucket is m=129–256.
  Incumbent is cublas (nvjet grid 8×12 = 96 CTAs). Candidates, all through `_sk` directly
  so a failed `_sk_ok` cannot fall back to cublas and look like a tie:
  - `skG132/bm128`: STREAM MODE 1, G=132, BN=64 BM=128 BK=256 (72 tiles, nkb=32, legal).
  - `skG132/bm64`: same with BM=64 (more M tiles at m=160/192).
  - `skG132/bm32`: BM=32 BK=128 stages=2. Fills 132 SMs and fits the local opt-in smem,
    so a numeric bug is caught before the queue. Also timed on the H200.
  - `sks2/bm128`: split-K=2, STREAM off, MODE 0 (workspace slot per split, deterministic
    in-place reduce, no output atomics). 144 CTAs.
  Keep only if one cfg has worse-of-two-orders ratio ≤ 0.97 at all three m, rel L2 inside
  the freeze bar (`max(5e-4, 1.25 × F.linear)` plus the probe-row check), and the second
  call left MODE 1's workspace zero. Expect about +1%, which can miss 0.97. Refute: every
  cfg is slower, OOMs at stages=2, or fails numerics.
- (U3) Dispute settler. `('o', 128)` and bucket edge m=65, incumbent cublas, launched
  through `_tma` directly (atomic=0, so the router-only fallback cannot hide a miss):
  - `tma128x64` (128, 64, 128, 1, 4, 4, 0, 0), 128 CTAs at m=128.
  - `tma64x128` (64, 128, 128, 1, 4, 4, 0, 0), 128 CTAs at m=128.
  - `tma64s2` (64, 64, 128, 1, 4, 2, 0, 0), the local-smem canary (256 CTAs).
  Stages drop to 2 on OutOfResources and the dropped cfg is what gets timed. Keep only if
  one cfg is ≤ 0.97 at both m. Either result settles the dispute.
- (U1) New kernel, 132 CTAs, cp.async of the whole W strip, one commit, wait, then x.
  Unpooler m=1 and m=8 (N=1024, K=4096, max 8 rows, 64 KB). o m=1 (max 63 rows, 129 KB)
  only when opt-in smem holds it; it does not gate the unpooler keep. Incumbent is lsk.
  o m=16/32 are not re-timed. Keep the unpooler pair only if both ratios are ≤ 0.97 with
  the same numerics and a nan-fill replay.

Decision: no freeze from this lab. A LABWIN is recorded for a later check, after the
bf16 day rolls. No fifth check on 2026-10-27.

## U1–U3 result (0066-bf16-u123, rc=0, 49s)

Log `dev/r12/logs/h200_0066_u123.log`. H200, 132 SMs, opt-in 232448. Paired cold-L2
graphs, 11 reps, worse of the two orders. No LABWIN. No freeze. No `okc check`.

- U2 refute. `_sk` launched and was precise (err ~1.3–1.9e-04), and MODE 1 left the
  workspace zero. Filling 132 SMs did not match cuBLAS per SM. Worst ratios:
  skG132/bm128 (stages 2, g=132, 72 tiles) 2.0759 / 2.1091 / 2.0634 at m=256/192/160
  (44.64 vs 21.50 µs at m=256); skG132/bm64 1.8482 / 1.5022 / 1.5121; skG132/bm32
  5.4548 / 4.0873 / 3.8366; split-K=2 MODE 0 (g=144, stages 2) 3.0521 / 3.2692 / 3.0544.
  Do not spend a check on this Triton stream-K.
- U3 settled, no keep. `_tma` on ('o', 128) is precise (err ~7e-05). The 128-CTA tile
  `tma128x64` is a tie at m=128 (0.9969, 10.18 vs 10.21 µs; the other order was 0.9845)
  and loses the bucket edge m=65 (1.3541). `tma64x128` 1.1821 / 1.2539, `tma64s2`
  1.2724 / 1.5385. Do not route ('o', 128) to `_tma_kernel`.
- U1 no keep. The 132-CTA cp.async prologue is bit-exact (err 0) and slower than lsk:
  unpooler m=1 1.1646 (8.86 vs 7.97 µs), m=8 3.0565 (24.29 vs 8.06 µs). Optional o m=1
  1.4093 (12.77 vs 9.34 µs, 129 KB, ran). The FFMA prologue does not beat the tensor-core
  incumbent. Do not check it.

## E1 hypothesis (coverage, before any timing)

Prediction. The 12-bit lskc format already exists and already missed these shapes at
WK=8: o K=1024 gives each of 8 K-split warps two 64-wide chunks, and BN=16 is 512 CTAs,
so the fixed per-CTA cost eats the byte win (r7 o1 +2%, cz7 o1 −0.26 µs, both against
older incumbents). `dev/r12/lab_e1.py` forks that kernel. cand_r12_a.py stays untouched.
WK is a template parameter. Exception entries and the BN+1 row offsets are loaded in the
epilogue with `t += WK*32`, because BN=64 needs 65 offsets and a WK=2 block has 64
threads. Planes, Q window, cap 256, and the decode mirror stay the existing lskc format.
S=1 on every E1 row (a cluster would split this K further). o14 has not published a
K=1024 geometry; this note will record one only after a variant launches and the one-hot
probe rows match.

Jobs, all S=1, adopt only if the worse of the two order-swaps is ≤ 0.97 against today's
`kernel_fn`, probes bit-exact, poison replay clean. New ids (NB, RBW, D, MINB, WK):
1 (1,2,2,2,WK2) BN32, 2 (1,4,1,2,WK2) BN64, 3 (1,4,1,2,WK1) BN64, 4 (2,4,1,2,WK2),
5 (2,2,2,2,WK2), 6 (4,2,1,2,WK4), 7 (4,4,1,1,WK2), 8 (2,1,2,2,WK4), 9 (4,1,1,2,WK4),
10 (1,2,2,2,WK4), 11 (1,1,2,2,WK2), 12 (1,1,2,2,WK4). WK=8 controls through the frozen
launch: o1 C132/C116, o8 C102, o16 C116, o32 C108/C116, qkv32 C108, unp1 C132, unp8 C102.

Expect o m=1 to clear 0.97. 4.19 MB at the achieved ~2.7 TB/s is ~1.5 µs, and WK=8 only
ever showed ~0.26 µs of that. qkv32 is the 9.4 MB row, −0.5..−1.0 µs if the m=32 patch
stays cheap (the old geometry lost +3.8 µs to `_sk`). unp1/8 is ~2.1 MB, about −0.3 µs,
and can miss 0.97. Refute the shape if every config on it, controls included, is above
0.97 or fails the probe. A miss is not checked. No `okc check` until an H200 ratio is
≤ 0.97.

E0 is the next H200 agenda item. Counters are off on this pod, so the command is
prepared and not queued. Question: is pooler m=16/32 at 3.2–2.7 TB/s occupancy-bound
(`long_scoreboard`, warps/SM, regs) or access-pattern-bound (sectors/request on the
3×16 B plane loads, L2 hit on x)?

```
bash h200/remote_dev.sh run --timeout 25m -- ncu --set full --kernel-name regex:lzk_kernel --launch-count 4 python3 h200/judge_replica.py dev/r12/cand_r12_a.py --problem bf16 --shapes-re 'layer=pooler.*m=(16|32)' --max-reps 2 --flush-mb 512 --json h200/results/dev/e0.json
```

## E1 numerics (local sm_120, 2026-10-27)

Log `dev/r12/logs/e1_local_check.log`. RTX 5070 Ti, reps=0. `DECISION E1 numerics-ok`.
Every listed config launched, rel L2 inside the bar, one-hot probe rows bit-exact.
o packed at q=54, 964 exceptions (0.0115%), 12.58 MB of planes. qkv m=32 q=54,
2641 exceptions. Unpooler slice n=1024 q=54, 382 exceptions. No `okc check`: the
rental VM (195.242.31.170) is stopped, and a ratio has to come from an H200.
Local µs are not an adopt decision. cand_r12_a.py was not modified (md5
fb6958060bac55180b4e5bd698186ef2).

### K=1024 geometry for o14 (decode `o`, same lskc planes)

Numerically verified, not yet timed. o14's o11b rows are the WK=8 variants
(C132/C102/C104/C108). Those still match bit-exactly, and they are the 2-chunk
geometry that already missed. The WK change is what to reuse.

Format is unchanged: `_lskc_pack` planes and `_lskc_exc(lc, BN, S=1)`. Cap 256.
Device decode is the existing `dec8` prmt. Two kernel edits, both in
`dev/r12/lab_e1.py`'s fork of the lskc source:

1. `WK` is a template parameter on `smem_bytes`, `lsk_kernel`, `launch`, and
   `occupancy`. Delete `constexpr int WK = 8`. The K loop is already
   `c0 = c_lo + warp; load(c0 + d * WK)` with `warp = threadIdx.x >> 5`, so a
   warp count other than 8 covers every 64-wide chunk once.
2. Do not keep one exception record in a register per thread. A WK=2 block has
   64 threads and a BN=64 tile needs 65 row offsets. After the acc store into
   `red` and before the epilogue `__syncthreads()`:

```
const size_t gi = (size_t)tile * S + rank;
for (int t = (int)threadIdx.x; t < cap; t += WK * 32)
  es[t] = ldg_i(xent + gi * cap + t);
for (int t = (int)threadIdx.x; t <= BN; t += WK * 32)
  os[t] = ldg_i(xoff + gi * (BN + 1) + t);
```

S=1 on K=1024. A cluster splits K again and brings the 2-chunk problem back.
`static int smem_set` only grows the dynamic-smem attribute.

o tiles that passed probes (N=8192, K=1024, S=1, evict=1). Chunks/warp = 16/WK:

| id | NB | RBW | D | MINB | WK | BN | CTAs | chunks/warp |
|----|----|-----|---|------|----|----|------|-------------|
| 2  | 1  | 4   | 1 | 2    | 2  | 64 | 128  | 8 |
| 3  | 1  | 4   | 1 | 2    | 1  | 64 | 128  | 16 |
| 1  | 1  | 2   | 2 | 2    | 2  | 32 | 256  | 8 |
| 10 | 1  | 2   | 2 | 2    | 4  | 32 | 256  | 4 |

m=8 uses ids 1, 2, 3 (MT=8). m=16 uses id 4 (NB=2, RBW=4, D=1, MINB=2, WK=2,
BN=64, MT=16) and id 5 (NB=2, RBW=2, D=2, MINB=2, WK=2, BN=32). m=32 uses id 4,
id 5, id 6 (NB=4, RBW=2, D=1, MINB=2, WK=4, BN=32, MT=32) and id 7 (NB=4, RBW=4,
D=1, MINB=1, WK=2, BN=64). Same binary, any m that fits `m <= 2 * NB * 8`.

First H200 timing, once the VM is up (hypothesis is the E1 section above).
o m=1 first. Adopt only a worse-order ratio ≤ 0.97. Command:

```
bash h200/remote_dev.sh sync okc-h200 dev/r12/lab_e1.py dev/r12/cand_r12_a.py
bash h200/remote_dev.sh queue okc-h200 --label bf16-e1 --timeout 1200 -- python3 dev/r12/lab_e1.py --time --reps 11
```

## B5 hypothesis (router 24-bit, before any timing)

Prediction. `dev/r12/codec_b5.py` stores hi=bf16(W) and lo=bf16(W−hi) in 3 bytes.
Q is the argmax 8-window of hi7=exp_hi>>1 (seed 5151 on CPU: Q=54, 329 escapes,
1.569e-4, max 4 per (16, 64) chunk, cap 8). Bits, low first: b0, hi7−Q (3), hi
mantissa (7), hi sign, lo sign, j (4), lo mantissa (7). A chunk over the cap
returns None (checked: 9 overflows). Planes are uint8 [N/16, K/64, 4, 3, 32, 8]
in the lsk fragment order. `dev/r12/lab_b5.py` is the lsk HILO kernel with that
load patched in, WK=8, S=8, variants 10/12/13. m=128 and m=256 have no kernel.

Expect router m=1 to drop ≥ 0.3 µs on H200 (8.39 → 6.29 MB). Adopt a row only
at a worse-order ratio ≤ 0.97 against today's `kernel_fn`, probes inside the
router tolerance, poison replay clean. Stop the item if m=1 misses 0.3 µs.
Local sm_120 is a bit-exact compare against the same-geometry lsk, not an adopt.

## B5 numerics (local sm_120)

Log `dev/r12/logs/b5_local_check.log`. `DECISION B5 numerics-ok`. Codec on the CUDA
seed-5151 router: q=54, 312 escapes, max 2 in a (16, 64) chunk, 6,291,456 bytes
(3 B/weight). Round trip bit-exact. The kernel matches `lsk_launch` bit for bit
at m=1 (var 10, S=8), m=8 (var 10, S=8), m=9 and m=16 (var 12, S=8), m=32
(var 13, S=8). m=128 and m=256 have no kernel. CPU codec: seeds 5151 and 99,
Q=54, rates 1.57e-4 and 1.55e-4, and 9 overflows in one chunk return None.
No H200 ratio, no `okc check`. Adopt still requires ≤ 0.97, and the m=1 stop
is a drop of ≥ 0.3 µs, neither of which this GPU can decide.

## B7 codec only (11-bit, no kernel yet)

`dev/r12/codec_b7.py` round-trips. A block of 32 BF16 values is 11 uint32s:
8 words of sign||mantissa, 3 words of 3-bit exponent codes. Codes 0..6 index
the 7 most common exponents. Code 7's true exponent is in a side array
addressed by the per-block popcount prefix. Gaussian 256×8192: 2.25% outliers,
LUT exponents 120, 119, 121, 118, 117, 116, 115. A block containing every
exponent, including inf, round-trips (249 of 256 are outliers). The
length-limited prefix coder is not written. Neither format is in a GEMM
kernel, so there is no ratio and no `okc check`.

## B7 prefix codec (CPU, before any device decode)

`dev/r12/codec_b7_prefix.py`. Global canonical code, max length 8, on the same
4-bit symbols as lzk (symbol 0 keeps a codeword). LSB-first. 256-entry peek
table. Per (16, 64) block, 32 byte-aligned lane streams. A uint8 length per
lane (warp prefix-sum) plus one uint32 block offset. Not the 64-byte uint16
offset table: that added 0.53 bits/symbol.

CPU, seed 5151. Full pooler: q=54, 4650 exceptions, 2.6915 bits/symbol,
2.9727 with the length header and block offset, max lane 16 bytes, mean 11.20.
Lengths 8,8,8,6,5,3,2,8,8,8,8,6,5,2,2,8. Kraft 1. 256×8192 round-trips
(2.6926 bits/symbol) and its code plane matches `_lzk_encode`. Brute-force
lengths agree on small alphabets. No H200 ratio and no `okc check`.

## B7 prefix decode hypothesis (before the sm_120 kernel)

Prediction. The device decoder copies the 256-entry table into smem, prefix-sums
the 32 lane lengths in the warp, then peeks 8 bits LSB-first. It must match the
CPU symbols on the 256×8192 gaussian and on one adversarial block. A mismatch is
a bit-order bug. This is not a timing run and not an adopt. No GEMM yet, so
pooler m=1 still has no µs and the 0.3 µs stop does not apply to this launch.

## B7 prefix decode (local sm_120)

Log `dev/r12/logs/b7_prefix_decode.log`. `DECISION B7 prefix-decode numerics-ok`.
Build sm_120a `/tmp/okc_b7_120a_c22130b852`. The smem table plus the warp scan
matched the CPU symbols on the 256×8192 gaussian (2048 blocks, q=54, max lane
16) and on the adversarial block. No GEMM, so there is still no ratio and no
`okc check`. The 11-bit format and this prefix format are both lossless on
CPU; only the prefix plane has a device decoder. Pick stays a µs question.

## Lab 5 hypothesis (E1 + B5, before the judge check)

Prediction, before `okc check` of `dev/r12/cand_r12_lab5.py`. The file is
`cand_r12_a.py` (md5 `fb6958060bac55180b4e5bd698186ef2`) plus a prepare-only
tail. `kernel_fn` and `state["table"]` are not rewritten. The ratio is the
judge's own H200, inside untimed `prepare`, same method as the L2 lab.
Protocol: 12 reps, order rotates each rep, 512 MB flush outside the timer,
worse of the two order medians, CI at the ~10th and ~90th of the 12 ratios.
Adopt only at ≤ 0.97 with a clean poison replay and clean one-hot probes.
A miss is not frozen. B7 is not in this check.

E1 is the lskc kernel with WK as a template and the exception list loaded
strided into smem (a CTA of WK=1 or 2 cannot hold BN+1 offsets in registers).
Ids 1–12 go through `e1_launch`, not stock `lskc_launch` (those ids collide).
All jobs are S=1. o m=32 on tiles 2/3/1/10 is NB=1, and NB=1 is legal only
through m=16, so those four print SKIP. o m=32 is timed on tiles 4/5/6/7.

- o m=1, tiles 2 and 3 (WK=2 and WK=1, BN=64, 8 and 16 chunks per warp).
  Today's plain lsk is 6.12 µs. Dropping 4.19 MB at ~2.7 TB/s is ~1.5 µs, so
  the byte ceiling is near 0.75 and a real kernel lands above that. WK=8 only
  ever showed ~0.26 µs against an older incumbent. Expect tile 2 or 3 to
  clear 0.97. Tiles 1 and 10 (BN=32) are less likely.
- o m=8/16 must beat today's `_tma` (5.93 / 6.28 µs). The byte win shrinks as
  m grows. m=8 may clear; m=16 may miss.
- o m=32 must beat `_tma` 6.17 µs on a legal NB≥2 tile. More likely a miss
  than m=1, because the epilogue patch is a larger share of a short kernel.
- qkv m=32 must beat `_sk` 12.93 µs. About 9.4 MB leaves the weight. If the
  patch stays cheap the ratio is about 0.92–0.96. Tiles 6/7/8/9.
- Unpooler slice m=1/8 is ~2.1 MB against ~4.83 µs. Expect a ratio near 0.94,
  or a miss of 0.97. Tiles 11/12/1/2 at m=1 and 11/1/2 at m=8.

B5 is the 24-bit router kernel, WK=8, S=8, variants 10/12/13, the same
geometries as today's lsk route. m=1 is 8.39 → 6.29 MB against 4.92 µs.
Expect a drop if the decode hides in the MMA; adopt only at ≤ 0.97. A drop
under 0.3 µs at m=1 is inside noise and is not frozen. m=8/16/32 are against
4.85 / 5.32 / 5.70 µs.

Host prepare on the last check was ~102 s. Two cold nvcc builds follow.
The tail stops at 280 s so the judge's correctness tests still run. Jobs are
ordered o m=1 first, then the rest of E1, then B5. The check's score should
stay near the current row, because the timed path is unchanged. LABWIN lines
are the measurement. Local sm_120 times are not an adopt.

## Lab 5 result (judge H200, check 7aec9601928249de)

Check `7aec9601928249de` passed. speedup 1.37248, CI [1.35189, 1.39307],
score_us 3519.76, prepare 155.6 s. Log
`dev/r12/profiles/cand_r12_lab5.7aec9601928249de.log`. No LABWIN. Nothing
frozen. `cand_r12_a.py` md5 stays `fb6958060bac55180b4e5bd698186ef2`.
Not submitted. B7 was not started.

Worse-order ratio, 12 reps. Every row is above 0.97.

- o m=1: v2 1.6815 [1.5485, 1.6833], v3 2.5747 [2.4727, 2.5808], v1 1.3754 [1.2901, 1.4762], v10 1.1447 [1.0779, 1.1447]
- o m=8: v2 1.6743 [1.5552, 1.7065], v3 2.5921 [2.2923, 2.6054], v1 1.3800 [1.2897, 1.4046], v10 1.1338 [1.0810, 1.1386]
- o m=16: v2 1.7051 [1.6115, 1.7399], v3 2.6971 [2.2928, 2.6971], v1 1.5033 [1.3533, 1.5033], v10 1.2417 [1.1900, 1.2754]
- o m=32: tiles 2/3/1/10 SKIP (NB=1, max m=16). v4 1.9175 [1.8116, 2.0000], v5 1.5844 [1.5202, 1.6319], v6 1.3987 [1.2865, 1.3987], v7 2.5248 [2.3272, 2.5364]
- qkv m=32: v6 2.4165 [2.2032, 2.4243], v7 5.8209 [5.4321, 5.8299], v8 1.8681 [1.7105, 1.8681], v9 2.0470 [1.9093, 2.0553]
- unpooler m=1: v11 3.0038 [2.6689, 3.0590], v12 1.8692 [1.7324, 1.8699], v1 3.3609 [3.1021, 3.3609], v2 4.4302 [4.0068, 4.4739]
- unpooler m=8: v11 3.0875 [2.8062, 3.1015], v1 3.5736 [3.2021, 3.5736], v2 4.3755 [4.1131, 4.4415]
- router 24-bit: m=1 3.0679 [2.8350, 3.0679], m=8 3.0936 [2.8964, 3.1429], m=16 3.0573 [2.8439, 3.0573], m=32 3.0162 [2.8479, 3.0959]

Best o tile is still WK=4 v10, 13–24% slower than `kernel_fn`. The 24-bit
router is about 3× the plain lsk route at every m≤32, so the m=1 stop
(a drop of ≥ 0.3 µs) is missed in the other direction. Local smoke
(`dev/r12/logs/smoke_lab5.log`) only confirmed the path; its o1-v2 LABWIN
was 2 reps on sm_120 and was not an adopt.
