# (b) Energy waste in our MoE kernel: inventory, local energy, nanosleep / suspend-hint prototype, H200 box arm

Sub-agent (b), Opus 5.5, 2026-10-30 21:43 – 23:05 UTC. Blind to a / c and to KernelLab's power notes. Facts given: `dev/research/serving_waitshift_2026-10-30/RESULT.md`.
Labels: **MEASURED** (here or in a cited box job), **DERIVED** (arithmetic on MEASURED numbers), **CLAIMED** (not measured; a hypothesis or an estimate).
Local numbers come from the RTX 5070 Ti (sm_120, 70 SMs, GDDR7 ~0.9 TB/s, 300 W limit). They give DIRECTION only, not H200 numbers.

## 0. Answer: ranking and key numbers

1. **Rank 1: the hint-less `try_wait` spin in `mbar_wait`** (c1b:1025; serving port :1008). It is the only wait primitive of every TMA ring: the 16 WGS consumer warps per CTA and both WGS producers (serving), and the skinny compute and helper warps (kernel track).
   - **Per waiting warp (MEASURED, sm_120):** this loop costs **9.9 mW**, as much as a hot `test_wait` spin and 37 % of a warp doing back-to-back FMAs. The same wait with CUTLASS's suspend hint (0x989680) costs **0.26 mW**; the requested ≤ 100 ns exponential nanosleep 4.2 mW; `bar.sync` ≈ 0.
   - **In c1b itself (MEASURED, 5070 Ti):** the hint cuts energy per MoE call by **10.5 / 10.1 / 7.3 %** at bs1 / 8 / 16 (−0.94 / −1.21 / −2.36 mJ). µs per call is unchanged, all 15 paired rounds are negative and 14 of 15 lie below the A/A's lowest round (bs8: 4 of 5), outputs are identical up to c1b's own float-atomic order, and the sm_90a preflight PASSes. The nanosleep variant saves −4.7 / −6.9 / −4.9 % and costs +0.38 µs at bs1. A second process replicated the hint (−0.82 / −2.41 mJ at bs1 / 16), and with a GEMM after the MoE in the same graph the saving stays the same (−0.81 / −3.41 mJ): nothing moves into the next kernel. With the hint on both sides, c1b costs 13-22 % more energy per call than a pure stream of its own weight bytes.
   - **H200 exposure (MEASURED from stamps):** at WGS start all 16 consumer warps of every CTA spin ≈ 5 µs per call (box 0547), plus phase-B readiness stalls; skinny consumers spin 1.25-7.4 µs per call (box 0640).
   - **H200 size: CLAIMED, unmeasured.** Plausibly largest at c1 (WGS at 8 tokens per job does little math per stage, so the consumers wait on the weight stream), where our arm drew +73 W over stock at nearly the same clock (692 W at 1815 MHz vs 619 W at 1830 MHz, RESULT.md §2). One H200 fact cuts against it: ncu put a mostly waiting WGS arm at 13 % issue (box 0527).
2. **Rank 2: split-expert re-reads** at c32 / c16. MEASURED on H200: 25 MB DRAM and 7.4 µs per extra job. MEASURED routing counts: 5.7 % of streamed bytes at bs256, 1.5 % at bs128. No cheap fix is known; earlier fixes lost time.
3. **Ranks 3-5 are small:** flag polls (≤ 2 polling lanes per CTA; the fixed 32 / 64 ns sleep barely matters, MEASURED), MMA on padding columns, and L2 re-reads / atomics (CLAIMED small).
4. **Not waste (MEASURED local):** the dequant + MMA (the no-math arm used as much energy per call: its warps spin instead) and `bar.sync` waits.

Context:
- **Our energy per serving step is already lower than stock's (DERIVED):** both arms run at ~695 W under the cap and ours is 23-39 % faster, so it uses 19-28 % less energy per step (1 − 1/1.23 … 1 − 1/1.39). The lever is the energy spent inside our MoE that buys nothing, which the governor takes out of the clock.
- **The stock-like Triton reference is not Marlin.** It used 3.9-5.2× more energy per call while 6-7.4× slower and drawing 14-35 % less power; it cannot stand in for stock.
- **The 5070 Ti never hit its own cap** (event reasons 0x0, ≤ 164 W of 300 W), so every local comparison is at the same ~2.8 GHz clock.
- **Next:** box arm §6, ~30 min for the decisive part (wait microbenchmark on Hopper + energy at bs128 / 256 under the cap), ~66 min with every gate. Its scripts have never run: a smoke job goes first.

## 1. Scope: which build runs where

- **Serving runs the WGS build at every batch size.** The serving port's default layout is `wgs` (`serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py:4275-4276`, `_pick_ext` `:4339-4347`), compiled with `MAIN_DEFINES` (`:4055`: NW=16, WGS=1). So c1, c16 and c32 all run WGS: 16 consumer warps (4 warpgroups, wgmma) + 1 weight-producer warp + 1 x-producer warp per CTA, 1 CTA per SM.
- **The serving CUDA is c1b's CUDA.** `CUDA_SRC` of the serving port and of `problems/moe_w4a16/unitready/cand_push_c1b.py` differ only in line wrapping of 9 wgmma asm blocks (MEASURED, difflib). WGS line numbers are equal in both files from ~2930 on; earlier lines are 12-17 lower in the serving port. Below: `c1b:L` (serving `:L'` where it differs).
- **The kernel track (decode) uses the skinny WS builds at bs ≤ 16** (TINY bs ≤ 4, TINY2 bs ≤ 8, MID bs ≤ 16: 8 compute warps + 1 helper warp), WGS above.
- **WGS cannot run on sm_120** (wgmma is sm_90a only). Every local energy number below is from the skinny WS builds (TINY bs1, TINY2 bs8, MID bs16), localized as the feed probe does (`dev/probes/feed_probe_2026-10-29/fp_common.py:33-41`: 1-slot ring, FAST1 1, FT_T 16, 32 experts, grid 70). They use the **same wait primitive** (`mbar_wait`) as WGS, so the wait mechanism transfers; the share of time spent waiting does not (local: memory-bound, 1-slot ring; H200 skinny builds: consumer-bound, 7 % weight-wait; H200 WGS: near the stream rate at ≤ 16 tokens per job; 3-slot rings on H200).

## 2. Static inventory (desk; durations from existing H200 stamp data)

**The one wait primitive.** Every TMA-ring wait goes through `mbar_wait` (c1b:1025-1035, serving :1008-1018): a tight `mbarrier.try_wait.parity` loop, **no suspend-time hint, no backoff**, executed by every lane of the waiting warp. `wgs_wait` (c1b:2796-2810) calls it in release builds. The flag polls (`ld.acquire.gpu`) already sleep 32 or 64 ns per iteration, fixed (no exponential growth). §3.1 measures what each style costs per waiting warp.

WGS (serving at every batch; kernel track bs ≥ 17), 1 CTA per SM, 18 warps per CTA:

| # | site | who waits (per CTA) | primitive / backoff | when it spins | H200 time per call (source) |
|---|---|---|---|---|---|
| W1 | consumer `wgs_wait(BW_F)` weights landed, c1b:3203 | 16 consumer warps, all 32 lanes | try_wait loop, no hint | (a) from the join until the first stage lands; (b) every stage the weight stream is late (stream-bound stages); (c) a phase-B stage whose weights are late | (a) **MEASURED** box 0547 (fixedcost/HANDOFF §1): join → first MMA 4.4→9.7 / 5.8→11.0 / 8.7→13.3 µs = **≈ 5.3 / 5.2 / 4.6 µs** at bs32 / 128 / 256 (the first weights land ~4 µs after the join because all 132 CTAs burst at once). (b) NOT stamped. Indirect: box 0527 (bs256/HANDOFF probe) base − "stream" arm (no wgmma, no dequant) is only 7.0 / 11.9 µs at judge-like bs128 / 256 (188.0 vs 181.1, 231.1 vs 219.2 µs), so the consumer math hides mostly under the stream and the consumers wait for weights for part of most stages; ncu base N8: issue 65 %, ALU 52 %, tensor 12 %, DRAM 77 %. CLAIMED: tens of % of consumer warp-time at bs ≤ 128 |
| W2 | consumer `wgs_wait(BX_F)` x / inter landed, c1b:3209 | same 16 warps | try_wait, no hint | phase-B stages whose inter is not yet published (the x producer is held at the doneAs poll, W5) | MODELED from MEASURED decode-0415 stamps (unitready/DESIGN.md §1): B is gated by global readiness; an ideal no-stall model saves 0.5-1.3 (T32), 1.2-2.5 (T128), 0.2-0.5 (T256) µs per call |
| W3 | weight producer `wgs_wait(BW_E)` slot free, c1b:2951 | 1 warp (lane 0; lanes 1-31 exit at :2938) | try_wait, no hint | whenever the 3-slot ring is full = consumer-bound stages | not stamped; at most the consumer-bound share of the main loop |
| W4 | x producer `wgs_wait(BX_E)`, c1b:2989 | 1 warp (lane 0) | try_wait, no hint | x ring full | not stamped |
| W5 | x producer polls `xready` (c1b:2994) and `doneAs` (c1b:2997) | lane 0 of 1 warp | ld.acquire + `__nanosleep(32)` | phase-A job start (gather not complete); phase-B stage not published | inside W2's stall |
| W6 | stream-K finisher polls `fc`, c1b:3139 | thread 0 of a warpgroup (127 threads in `bar.sync` :3140) | ld.acquire + `__nanosleep(32)` | phase-B designated finisher (OKC_WGSDFIN 2) waits for the other shares of its split unit | ≤ 1 split unit per CTA boundary; not stamped |
| W7 | grid barrier, c1b:3728-3736 | thread 0 polls; all other threads in `bar.sync` (CTA_SYNC); producer warps have exited | ld.acquire + `__nanosleep(64)` | early CTAs wait for the last CTA's phase-B end | **MEASURED** B-end spread (max − median) 4.45 / 6.22 / 5.15 µs, barrier pass 0.83-1.06 µs (M-HOLES-BOUND, box 0564). Waiting threads sit in `bar.sync`: ≈ free (§3.1) |
| W8 | final-pass imbalance | CTAs without (another) token | exit | bs128: 4 of 132 CTAs have no token; bs256: 8 CTAs do 1 token, 124 do 2 | final 4.0 / 7.5-9.6 µs at bs128 / 256 (M-R2B-WGS-READFLUSH, box 0653); exited CTAs draw nothing |

Skinny WS builds (kernel track bs ≤ 16), 9 warps per CTA:

| # | site (c1b / serving) | who waits | primitive | when | H200 time per call |
|---|---|---|---|---|---|
| S1 | compute warps wait for the ring slot, c1b:2395 / :2383 | 8 warps, all lanes | try_wait, no hint | stream-bound units; the first units after entry | **MEASURED** box 0640 c1b stamps: weight-wait share of phase A 0.065 / 0.076 / 0.077 and of phase B 0.043 / 0.046 / 0.060 at bs1 / 8 / 16 → **DERIVED 1.25 / 2.25 / 7.4 µs per warp per call** (4.5 / 5.1 / 6.4 % of the 28.0 / 43.8 / 114.8 µs CTA exit), plus part of first_a 3.2-3.9 µs |
| S2 | compute warps wait `wsre` (helper consumed the partial buffer), c1b:2453 / :2441 | 8 warps | try_wait, no hint | the helper is NRB = 4 units behind | not stamped (rare by design) |
| S3 | WS helper waits `wsrf` (partials ready), c1b:2624 / :2612 | 1 warp, all lanes | try_wait, no hint | between units: the helper sums 8 partials and stores one epilogue per unit, so it idles here most of the kernel | CLAIMED from code: most of the call |
| S4 | phase-B entry polls `doneA`, c1b:2373 / 2384 (:2361 / 2372) | lane 0 of each compute warp (lanes 1-31 in `__syncwarp`) | ld.acquire + `__nanosleep(64)` | the job's phase A is not complete everywhere | **MEASURED** A → B wait 0.86 / 2.05 / 2.19 µs (M-R2-STAMP) |
| S5 | grid barrier (= W7) | thread 0 | ld.acquire + `__nanosleep(64)` | B-end spread | **MEASURED** 0.90 / 2.09 / 2.46 µs, barrier 0.42 µs (box 0640) |

Redundant traffic:

| # | what | where | size (MEASURED unless marked) |
|---|---|---|---|
| R1 | **WGS split-expert re-read**: an expert with > 64 tokens becomes ceil(n / 64) jobs and every job streams the expert's full 28.3 MB (phase A 18.9 + B 9.4) | `route()` c1b:830 (`nfj = tot > SK_T ? ceil(tot / FT_T) : 0`) | box 0572 (M-SPLIT-REREAD): **+7.41 ± 0.90 µs and ≈ 25 MB DRAM per extra job** (bs256). Routing (this study, `b_work/routing_stats.py`, 200 judge-like seeds, MEASURED counts): bs128 30 % of calls split, 0.32 extra jobs, **1.5 % of streamed bytes**; bs256 71 %, 1.47 extra jobs, **5.7 %**; the judge's own bs256 seed 3 extra = 85 of 679 MB (**12.5 %**) |
| R2 | MID split (kernel track bs 9-16): > 8 tokens → ceil(n / 8) jobs, each re-streaming the expert | `route()` c1b:828 (OKC_SPLIT) | judge bs16 seed: 0 extra; seeds: 0.36 extra jobs per call (≈ 3 % of MID's bytes, DERIVED) |
| R3 | WGS pads each job to a multiple of 8 tokens (xA rows, wgmma N) | `wgs_gather` / `WGSMMA<NTT>` | 36 % (bs128 judge seed) / 16 % (bs256) of wgmma N columns are padding (seed means 35 % / 21 %). Tensor work only; weights stream once per job regardless. Energy CLAIMED small (tensor 12 % at N8, ncu box 0527) |
| R4 | WGS final pass reads each route's y row twice (sum of squares, then weighted sum) | c1b:3756-3808 | pass-2 re-read ≈ 1.0-1.2 µs per token round (M-HOLES-FINX, box 0589); L2 hits, not DRAM |
| R5 | stream-K fixups: `red.global.add.v4.f32` of split-unit partials, read back and zeroed | c1b:3287, 3157-3166 | ≤ 2 split units per CTA per phase × NTT × 8 KB; L2 atomics |
| R6 | x gather into xA, SwiGLU output into xB | `wgs_gather`, `wgs_epi_tile` | 8 KB per routed row (bs256 judge: 481 rows ≈ 3.9 MB written + TMA-read), mostly L2 |

Stock, for comparison (source facts): Marlin's split-K reduction hot-spins one thread per CTA on `ld.global.acquire.gpu` with **no sleep** (`serving/sglang/python/sglang/kernels/jit/csrc/gemm/marlin_moe/marlin_template.h:241-248, 254-278`), and stock writes and re-reads its intermediate caches through HBM (`problems/moe_w4a16/baseline.py:126-151`: cache1 [M·8, 8192] bf16, cache2, cache3).

## 3. Local energy measurements (RTX 5070 Ti, sm_120; DIRECTION only)

Method (all runs): NVML `nvmlDeviceGetTotalEnergyConsumption` via ctypes (`b_work/nvml_energy.py`; the counter ticks every 100 ms, MEASURED, so each window is interpolated between ticks); a 10 ms sampler logs power, SM / memory clock, temperature, utilisation and `clocks_event_reasons`. Every sample is ≥ 10 s of back-to-back work (MoE: CUDA graphs of 16 calls replayed back to back, 11.7-18.4 s and 19k-105k calls per sample); 5 rounds, arm order rotated per round; an idle window of the same length (GPU idle) before each round; J per call = (E − median idle W × t) / calls. **J/µs is reported as W above idle (µJ per µs of call).** GPU shared with the desktop: idle 26-30 W.
**The 5070 Ti never reached its power cap**: every MoE sample read clocks_event_reasons 0x0, SW-cap fraction 0, at most 164 W of 300 W, SM clock median 2797-2827 MHz in every sample, memory 13801 MHz in every sample, 55-64 °C. So J/call and µs/call here are at the same clock for every arm.

### 3.1 What a waiting warp costs (`b_work/waitbench.py`; MEASURED)

70 SMs × 16 waiting warps (1,120 warps) per mode, plus one releaser lane per SM that wakes them after 20 ms (`%globaltimer`); launches back to back for 10 s; 5 rounds; deltas paired against `none` (a resident kernel with no waiting warps) in the same round.

| wait style (the c1b sites that use it) | W total | W over `none`, paired (min..max) | mW per waiting warp |
|---|---|---|---|
| none (resident kernel, no waiters) | 29.37 | 0 | 0 |
| `bar.sync` (CTA_SYNC: everyone but thread 0 during the grid barrier, W7 / S5) | 29.42 | +0.10 (−0.04..+0.32) | 0.09 |
| **try_wait loop, no hint (= c1b `mbar_wait`: W1-W4, S1-S3)** | 40.47 | **+11.07 (+10.67..+11.40)** | **9.88** |
| try_wait + suspendTimeHint 0x989680 (prototype bw2) | 29.66 | +0.29 (−0.03..+0.81) | 0.26 |
| try_wait + `__nanosleep` 16..100 ns exponential (prototype bw1) | 34.11 | +4.71 (+4.66..+5.36) | 4.21 |
| test_wait hot loop (reference: a true busy spin) | 40.57 | +11.14 (+10.78..+11.97) | 9.95 |
| lane 0 `ld.acquire.gpu` poll, no sleep | 35.05 | +5.70 (+4.96..+7.40) | 5.08 |
| lane 0 `ld.acquire.gpu` + `__nanosleep(32)` (= W5, W6) | 34.83 | +5.48 (+5.25..+6.25) | 4.89 |
| lane 0 `ld.acquire.gpu` + `__nanosleep(64)` (= S4, W7 / S5 poller) | 34.27 | +4.89 (+4.29..+6.35) | 4.37 |
| lane 0 volatile smem poll, no sleep | 43.84 | +14.42 (+13.92..+15.36) | 12.87 |
| lane 0 `__nanosleep(1000)` loop | 30.13 | +0.76 (+0.61..+1.71) | 0.67 |
| every lane a dependent FMA chain (reference: busy work) | 59.16 | +29.70 (+29.19..+31.39) | 26.52 |

Reading (MEASURED, sm_120 at ~2.83 GHz): **a hint-less `try_wait` loop is a busy spin here.** It costs as much as `test_wait` and **37 % of a warp doing back-to-back FMAs**. The suspend hint removes 97 % of that cost; the ≤ 100 ns exponential nanosleep removes 57 %. A `bar.sync` wait is free. The flag polls' fixed 32 / 64 ns sleep barely helps (−4 / −14 % vs no sleep): the acquire load's round trip dominates.

### 3.2 Our MoE kernel vs its wait variants, the no-math and pure-stream arms, and a stock-like reference (`b_work/moe_energy.py`; MEASURED)

Judge seeds; the build c1b's kernel_fn picks (bs1 TINY, bs8 TINY2, bs16 MID, localized); weights streamed per call 84.9 / 141.6 / 424.7 MB. Arms: `c1b` (the unmodified module), `bw0` (the c1b_bw.py copy at OKC_BWAIT 0 = the same code in another module: the A/A), `bw1` / `bw2` (§4), `nomath` (feed probe V2: every load, flag, barrier and ring kept, dequant + MMA compiled out), `stream` (feed probe V3: exactly c1b's traced weight units in c1b's per-CTA order, no routing / flags / barrier; its waits are the same hint-less try_wait loop), `stock` (§3.3). Δ = paired against c1b in the same round, median (min..max over 5 rounds).

| bs | arm | mJ / call (min-max) | Δ mJ / call vs c1b | µs / call (back-to-back) | Δ µs | W total | W above idle (µJ/µs) |
|---|---|---|---|---|---|---|---|
| 1 | c1b | 8.97 (8.69-9.32) | — | 112.4 | — | 106.5 | 79.6 |
| 1 | bw0 (A/A) | 8.92 | +0.02 (−0.40..+0.15) | 112.4 | −0.3 | 106.4 | 79.6 |
| 1 | bw1 | 8.40 | −0.42 (−0.92..−0.28) | 112.9 | +0.4 (+0.1..+0.9) | 101.1 | 74.3 |
| 1 | **bw2** | **7.75** | **−0.94 (−1.35..−0.41)** | 112.3 | +0.1 (−0.4..+0.3) | 95.7 | 68.8 |
| 1 | nomath | 9.28 | +0.31 (−0.19..+0.58) | 109.2 | −3.4 | 111.8 | 85.0 |
| 1 | stream | 13.47 (11.26-14.70) | +4.50 (+2.46..+5.38) | 107.0 | −5.5 | 152.8 | 126.0 |
| 1 | stock-like | 35.05 | +26.1 | 829.6 | +717 | 69.1 | 42.2 |
| 8 | c1b | 11.93 (11.61-12.46) | — | 182.7 | — | 94.1 | 66.3 |
| 8 | bw0 (A/A) | 12.21 | +0.35 (−0.53..+0.70) | 181.7 | −0.6 (−5.3..+2.8) | 95.0 | 67.2 |
| 8 | bw1 | 11.24 | −0.82 (−1.66..−0.21) | 181.3 | −1.9 (−6.1..+2.9) | 89.8 | 62.0 |
| 8 | **bw2** | **10.82** | **−1.21 (−1.65..−0.45)** | 182.0 | −0.9 (−5.7..+3.2) | 88.5 | 60.7 |
| 8 | nomath | 12.49 | +0.51 (+0.03..+1.08) | 177.5 | −5.7 | 98.6 | 70.8 |
| 8 | stream | 11.12 | −0.82 (−1.51..−0.41) | 175.4 | −6.5 | 92.7 | 64.9 |
| 8 | stock-like | 62.02 | +49.7 | 1353.7 | +1169 | 73.4 | 45.6 |
| 16 | c1b | 32.53 (31.25-33.40) | — | 525.6 | — | 90.2 | 61.1 |
| 16 | bw0 (A/A) | 32.98 | +0.80 (−0.23..+1.19) | 529.9 | +0.1 (−5.7..+5.8) | 91.2 | 62.1 |
| 16 | bw1 | 30.55 | −1.60 (−2.60..−0.98) | 529.7 | +1.4 (−12.0..+9.3) | 87.0 | 57.8 |
| 16 | **bw2** | **30.38** | **−2.36 (−2.72..−1.16)** | 529.1 | −1.2 (−3.8..+20.8) | 85.9 | 56.8 |
| 16 | nomath | 33.25 | +0.01 (−0.15..+3.83) | 521.5 | −8.7 | 92.9 | 63.8 |
| 16 | stream | 28.20 | −4.15 (−5.20..−3.03) | 520.9 | −9.2 | 82.8 | 53.6 |
| 16 | stock-like | 152.53 | +119.1 | 3139.7 | +2607 | 77.7 | 48.5 |

Cold-L2 µs per call (CUDA events, 256 MB flush before each call, 30 rounds; same build, no other change): c1b / bw0 / bw1 / bw2 = 127.0 / 126.7 / 127.0 / 127.0 (bs1), 190.3 / 190.5 / 190.5 / 190.5 (bs8), 528.4 for all four (bs16). Outputs: c1b against a second c1b run is bit-equal at bs1 and differs in 0.009 % / 0.002 % of elements at bs8 / 16 (max 1.5e-5 / 1.2e-4: its own float-atomic order); bw0 / bw1 / bw2 stay inside that (bw2: 0.006 % / 0 %), and every output passes the reference check.

Reading:
- **The suspend hint saves 7-11 % of the energy per MoE call at unchanged time** (paired: −10.5 % bs1, −10.1 % bs8, −7.3 % bs16; all 15 rounds negative, 14 of 15 below the A/A's lowest round). The nanosleep backoff saves about half of that and adds ~0.4 µs at bs1. MEASURED.
- **Removing the math saves no energy** (nomath: +0.01 to +0.51 mJ per call while 3-9 µs faster). Waiting warps here burn about what dequant + MMA burn. MEASURED.
- **The pure-stream reference is not an energy floor.** Its waits are also hint-less spins, and at bs1 it drew 153 W (+50 % energy per call vs c1b) with a large spread (132-164 W per sample); at bs8 / 16 it used 7-13 % less than c1b. §4.3: the hint cuts the stream's own energy by 12-14 %, so part of that is spin; the bs1 spread stays unexplained.
- **J per µs falls with batch size** (79.6 → 66.3 → 61.1 W above idle for c1b, MEASURED), and so does the hint's share (10.5 → 10.1 → 7.3 %). Why is not measured here (three different builds; 33 / 55 / 165 units per CTA).

### 3.3 The stock-like reference: which, and why it is only partly comparable

Stock Marlin (`moe_wna16_marlin_gemm`) is a tvm-ffi / sgl_kernel JIT kernel; neither is installed in `.venv-judge`, so it cannot run here. `b_work/stockref.py` mirrors **stock's structure** with SGLang's own generic Triton MoE GEMM (`fused_moe_kernel_gptq_awq`, copied, Apache-2.0): capture-safe moe_align → GEMM1 → silu_and_mul on local routes → GEMM2 → SGLang's post-expert-norm weighted sum (copied; torch path below 32 tokens, as stock). **Same bytes per call** (the NVFP4 nibbles read as int4 codes in the gptq_awq [E, N, K/2] layout, bf16 scales per 32 = 1 B per 16 elements, as NVFP4's fp8 per 16), same FLOPs and routing, BLOCK_SIZE_M rule of `baseline.py` (minimum 16 for `tl.dot`), GEMM configs tuned per M over 12 configs. Not comparable in numerics (int4, not E2M1) and **not in speed: it is 6-7.4× slower than c1b here** (830 / 1354 / 3140 µs), so its J per call (3.9-5.2× c1b's) is dominated by its run time. It draws 14-35 % less power than c1b while doing the same work far slower. That shows only the general pattern (a faster kernel concentrates power and can still use less energy per call), not a Marlin-vs-c1b number. The real comparison is box job J3 / J4 (§6).

### 3.4 What this means for the H200 serving observation (DERIVED / CLAIMED)

- **Energy per serving step is already lower for ours (DERIVED).** Under the cap both arms sit at ~695 W (RESULT.md §2) and our step is 23-39 % faster (RESULT.md §3), so our energy per step is 700 W × T: **19-28 % below stock's.** The lever is not "our MoE uses more energy than stock"; it is energy we spend inside our own MoE that buys nothing, which the governor takes out of the clock.
- **The WGS consumers on H200 do wait in this spin** (MEASURED exposure, W1): ≥ 5 µs per call for all 16 consumer warps of every CTA at WGS start, plus phase-B readiness stalls, plus an unmeasured main-loop share. That share is CLAIMED to be large at c1 (WGS at 8 tokens per job does little math per stage, so the consumers wait on the weight stream) and smaller at c16 / c32.
- **CLAIMED, to be measured (box J2-J4):** whether Hopper's hint-less `try_wait` spins as hot as sm_120's, and how many W per MoE call the hint removes at the serving shapes. Not claimed: any size of the clock or step gain.

## 4. The nanosleep / suspend-hint prototype

### 4.1 What was changed (`b_work/make_bw.py` → `c1b_bw.py`, md5 46d36384; box files `c1b_bw1.py` 7f300b4a, `c1b_bw2.py` 9f5529cb)

Only `mbar_wait` (c1b:1025), behind `OKC_BWAIT`; nothing else in the file changes (diff = the `#if` block):
- `OKC_BWAIT=1` (bw1, the requested shape): `try_wait`; on failure `__nanosleep(ns)` with ns = 16, 32, 64, then 100 (exponential, capped at 100 ns), and try again.
- `OKC_BWAIT=2` (bw2): `mbarrier.try_wait.parity ... , suspendTimeHint` with 0x989680 ns. That is CUTLASS's own default wait (`ClusterBarrier::wait`, `cutlass/include/cutlass/arch/barrier.h:418-437` in the local clone `/tmp/kos_src/cutlass`: "Arbitrarily large timer value after which try-wait expires and re-tries"). **Our decode stack's bf16 projection already waits this way** (`mbar_wait_sleep`, `problems/decode_layer/stack/stack9/cand_stack9.py:9615`, used for its TMA rings at :12240 / :12258). The thread can sleep in hardware until the phase completes; the hint is an upper bound on the sleep, not a delay.
- **Preflight, judge nvcc 13.0, sm_90a, `c1b_bw2.py` vs c1b (MEASURED, `b_work/c1b_bw2.preflight.json`): VERDICT PASS.** Registers unchanged (WGS 96, TINY 142, TINY2 141, MID 144), 0 new spills, war counts unchanged (WGS 3), MBAR 113 in WGS. Only the instruction counts grow: WGS 23,568 → 23,718 (+0.6 %, the hint operand at each wait site), skinny builds +8 to +13.

Because `mbar_wait` is the only ring wait, this one edit covers W1-W4 (WGS consumers and both producers) and S1-S3 (skinny compute warps and the helper). The flag polls (W5-W7, S4-S5) are untouched: §3.1 shows they cost ~5 mW per polling lane whatever the fixed sleep, and only 1-2 lanes per CTA poll.

### 4.2 Result (MEASURED locally, §3.2; outputs inside c1b's own float-atomic variation, every reference check passes)

| bs (build) | bw2 Δ mJ / call | bw2 Δ µs / call (back-to-back; cold) | bw1 Δ mJ / call | bw1 Δ µs / call | A/A (bw0) Δ mJ / call |
|---|---|---|---|---|---|
| 1 (TINY) | **−0.94 (−10.5 %)**, range −1.35..−0.41 | +0.06; cold 127.0 = 127.0 | −0.42 (−4.7 %) | +0.38 (+0.12..+0.85) | +0.02 (−0.40..+0.15) |
| 8 (TINY2) | **−1.21 (−10.1 %)**, −1.65..−0.45 | −0.9 (noise ±5); cold 190.5 vs 190.3 | −0.82 (−6.9 %) | −1.9 (noise) | +0.35 (−0.53..+0.70) |
| 16 (MID) | **−2.36 (−7.3 %)**, −2.72..−1.16 | −1.2 (noise ±20); cold 528.4 = 528.4 | −1.60 (−4.9 %) | +1.4 (noise) | +0.80 (−0.23..+1.19) |

- **bw2 dominates bw1**: more energy saved, and no time cost at bs1, where bw1 adds +0.38 µs (+0.3 %). The ≤ 100 ns nanosleep wakes late by up to its sleep; the hinted `try_wait` does not. That is why the box arm carries bw2, not bw1.
- **Energy or time moved into the next kernel: none detected** (follow-up below). With the MoE call followed by a bf16 [M, 4096] × [4096, 4096] GEMM in the same graph, the hint saves at least what it saves on the MoE alone. Locally there is no PDL and no cap, so nothing can shift except through the next kernel's start time, which did not move. Under the H200 cap the shift would go through the clock instead: that is box J3.

### 4.3 Follow-up: replication, the pure stream with the hint, MoE + next GEMM (`b_work/moe_energy2.py`; MEASURED; a separate process 25 min after §3.2)

Same method (5 rounds, ≥ 10 s per sample, idle windows, paired within the round):

| bs | B vs A | Δ mJ / call | Δ W total | Δ µs / call | A → B mJ / call |
|---|---|---|---|---|---|
| 1 | bw2 vs c1b (replication) | −0.82 (−1.64..−0.08) | −7.5 | +0.01 (−0.22..+0.50) | 8.94 → 7.94 |
| 1 | stream with hint vs stream | −1.09 (−1.55..−0.85) | −10.1 | −0.06 | 7.86 → 7.00 |
| 1 | bw2 + GEMM vs c1b + GEMM | −0.81 (−1.14..−0.60) | −5.6 | +0.48 (−0.37..+0.52) | 11.21 → 10.14 |
| 16 | bw2 vs c1b (replication) | −2.41 (−4.09..−1.99) | −5.1 | −0.43 (−9.9..+3.8) | 33.00 → 30.15 |
| 16 | stream with hint vs stream | −3.51 (−4.86..−2.06) | −6.9 | −0.10 | 28.19 → 24.77 |
| 16 | bw2 + GEMM vs c1b + GEMM | −3.41 (−3.78..−1.68) | −5.7 | −0.69 (−2.20..−0.16) | 38.58 → 35.99 |

- **The c1b result replicates** in a second process: −0.82 vs −0.94 mJ at bs1, −2.41 vs −2.36 mJ at bs16.
- **The pure-stream kernel saves as much or more with the hint** (−12 to −14 %). So its waits were spins too, and the honest "same bytes, no structure" floor is the hinted stream: 7.00 / 24.77 mJ per call. **With the hint on both sides, c1b costs 13 % (bs1) and 22 % (bs16) more energy per call than streaming its own weight bytes.** That is the price of the dequant, MMA, epilogues, routing, barrier and final pass, not waste. DERIVED.
- **The composite's saving is not smaller than the MoE-only saving**, and its time does not grow beyond noise (+0.48 µs median at bs1, ≤ 0.3 % of 153-157 µs; −0.69 µs at bs16). No energy or time moves into the following GEMM.
- Unexplained, reported as is: the unhinted stream arm's power at bs1 varies a lot between samples and runs (101-164 W at 104-107 µs per call). Its hinted twin moves with it within each round, so the paired deltas hold.

## 5. Ranking of energy-waste candidates (from this study's measurements and inventory)

| rank | candidate | evidence | size | fix / cost |
|---|---|---|---|---|
| **1** | **Hint-less `try_wait` spin in `mbar_wait`** (W1-W4 WGS consumers + producers; S1-S3 skinny compute + helper) | MEASURED local: 9.9 mW per waiting warp (= a hot `test_wait` spin, 37 % of an FMA warp); with the hint 0.26 mW. In c1b itself the hint cuts **7-11 % of J per call at unchanged µs** (bs1 / 8 / 16; replicated in a second process), outputs identical, preflight PASS on sm_90a. MEASURED H200 exposure: all 16 WGS consumer warps per CTA spin ≈ 5 µs per call at start (box 0547), plus phase-B readiness stalls; skinny consumers 1.25-7.4 µs per call (box 0640) | H200 size **CLAIMED, unmeasured.** Large where the consumers wait on the weight stream: WGS at c1 (8 tokens per job: little math per stage). Smaller at c16 / c32. One H200 fact points the other way: the WGS no-math "stream" arm ran at 13 % issue on ncu (box 0527), so waiting warps there did not issue at a spin's full rate | one-line change (`c1b_bw2.py`); box arm §6 measures it in ~30 min |
| 2 | **Split-expert re-reads** (R1) | MEASURED H200: ≈ 25 MB DRAM and +7.41 µs per extra job (box 0572); routing MEASURED here: 1.5 % of streamed bytes at bs128, 5.7 % at bs256 (12.5 % on the judge's bs256 seed) | CLAIMED ∝ bytes: ~5 % of the MoE's DRAM energy at c32 plus 7.4 µs × 1.47 of whole-GPU time per call; ~1-2 % at c16 | known lever, no cheap fix: time-oriented fixes LOST (M-B256-L2R, M-REREAD-SONNET / -KIMI) |
| 3 | Flag polls with a fixed 32 / 64 ns sleep (W5-W7, S4, S5) | MEASURED local: ~4.4-5.1 mW per polling lane, the fixed sleep saves only 4-14 % vs no sleep; c1b has 1-2 polling lanes per CTA for ≤ ~5 µs per call | CLAIMED negligible (≤ 264 lanes for microseconds) | not worth a change; the waiting CTA's other threads already sit in `bar.sync`, which is free (MEASURED) |
| 4 | MMA on padding columns (R3) | MEASURED counts: 16-36 % of wgmma N columns are padding at bs128 / 256 | CLAIMED small: tensor work only (ncu tensor 12 % at N8), weights stream once per job anyway | none proposed |
| 5 | L2 re-reads and atomics (R4 final pass re-read, R5 stream-K fixups, R6 x / inter copies) | MEASURED R4 ≈ 1.0-1.2 µs per token round; R5 / R6 sizes from code | CLAIMED small (L2, not DRAM; MBs vs the 0.6-0.7 GB weight stream) | none proposed |

Not waste (MEASURED local): **the dequant + MMA** (removing it saved no energy: the warps then spin instead), and **`bar.sync` waits** (free). Not compared here: Marlin itself (§3.3). Stock also spins: Marlin's split-K lock is a no-sleep `ld.acquire` loop, one thread per CTA (source fact).

## 6. H200 box-arm spec (PREPARED, NOT RUN; to be proposed to Yannic)

Questions it answers, in order: (Q1) does a hint-less `try_wait` spin cost power on Hopper as it does on sm_120; (Q2) how much energy per call does WGS spend in it at the serving shapes, and does removing it raise the clock under the 700 W cap; (Q3) is the change free on the kernel track (1830 MHz flat) and at batch 1.

Files (all in `dev/research/power_cap_2026-10-30/b_work/`): `box_jobs.sh` (the modes below), `box_energy.py` (energy / timing / nsys passes), `waitbench.py` (`WB_ARCH=90a`), `nvml_energy.py`, `box_warm.py`, `c1b_bw2.py` (md5 9f5529cb: c1b + `mbar_wait` with suspendTimeHint 0x989680, own load_inline prefix `c1bbw2`), `c1b_bw1.py` (7f300b4a, nanosleep variant, not in the default box arms). Neither box script has run anywhere: they need sm_90a (wgmma) and sgl_kernel (stock Marlin). Hence the smoke job first.

Arms: `stock` = `problems/moe_w4a16/baseline.py` kernel_fn (SGLang Marlin MoE, the serving stock arm's MoE), `c1b` = c1b kernel_fn, `c1b_aa` = the same call in its own slot (energy A/A), `bw2` = `c1b_bw2.py` kernel_fn, `c1b_wgs` / `bw2_wgs` = the WGS build forced at bs ≤ 16 (what the serving port runs at c1). Shapes bs8 (c1: one 8-token verify block), bs128 (c16), bs256 (c32), the judge's case seeds.
Method: exactly §3's (≥ 10 s of back-to-back graph replays per sample, 5 rounds rotated, idle window before each round, NVML energy interpolated, clocks / power / temperature / event reasons sampled every 10 ms). nsys runs in its own pass and is never used for J/call.

Queue lines (`h200/next_window/queue.txt` format `LABEL|TIMEOUT|LANE|SYNC|COMMAND`; SYNC = `dev/research/power_cap_2026-10-30/b_work problems/moe_w4a16`). **Queue order J0, J2, J1, J3, J4, J5, J6, J7**: a leading `+` is the fail-stop chain on the line above, so the smoke runs after the microbenchmark and the long energy pass only after a clean smoke:

| # | label | lane | timeout | est. GPU min | command | gate / output |
|---|---|---|---|---|---|---|
| J0 | b-pcap-warm | cpu | 30m | 0 (CPU, ~5) | `bash dev/research/power_cap_2026-10-30/b_work/box_jobs.sh warm` | BOX_WARM_OK |
| J1 | +b-pcap-smoke | x | 10m | 2 | `bash .../box_jobs.sh smoke` | every BE_CHECK ref_ok; `bw2_bit_equal_frac_vs_c1b` = c1b's own self-agreement (1.0 or its float-atomic level); else STOP |
| J2 | b-pcap-waitbench | x | 15m | 8 | `bash .../box_jobs.sh waitbench` | **Q1**: `waitbench_h200.json` mW per waiting warp for trywait vs trywait_h vs bar.sync |
| J3 | +b-pcap-energy-cap | x | 25m | 19 | `bash .../box_jobs.sh energy-cap` | **Q2 under the cap**: per shape mJ/call, µs/call, SM MHz, SW-cap fraction for stock / c1b / c1b_aa / bw2 (+ WGS-forced at bs8) |
| J4 | b-pcap-energy-lock | x | 20m | 13 | `bash .../box_jobs.sh energy-lock` (sets `-lgc 1400,1400`, restores 1980 on exit; on PCB_LOCK_FAILED lock host-side and rerun with `--env PCB_LOCKED=1`) | **Q2 at equal clock**: W and mJ/call at 1400 MHz, cap flag must read 0 |
| J5 | b-pcap-nsys | x | 15m | 5 | `bash .../box_jobs.sh nsys` | gh100 metrics per NVTX range: SM issue %, tensor %, DRAM BW for c1b vs bw2 (explains a J3 / J4 difference) |
| J6 | b-pcap-timing | x | 15m | 4 | `bash .../box_jobs.sh timing` | **Q3 batch 1 / c1 serving path**: bw2_wgs / c1b_wgs and bw2 / c1b paired ratio at bs1, bs8 in both processes: 95 % CI upper bound ≤ 1.005 |
| J7 | b-pcap-ab-bw2 | x | 30m | 15 | `bash .../box_jobs.sh ab` | **Q3 kernel track at the flat 1830**: `abstat.py`: no REAL LOSS on any key (6 scored shapes + extra seeds), aggregate not a REAL LOSS |

Total ≈ 66 min of exclusive GPU time plus ~5 min overhead. **Minimum useful subset ≈ 30 min: J0, J1, J2, J3 at bs128 / 256 only** (`--env BE_SHAPES=128,256`); run J4-J7 only if J2 / J3 show a gain. Afterwards: `bash h200/remote_dev.sh fetch <box> h200/results/power_cap_b` and, after J4, the clock read-back (`h200/clock_gate.sh`).

Pre-registered reading (written before any H200 number):
- **Q1 positive** if waitbench_h200 `trywait − none` ≥ 3 × (`trywait_h − none`) and ≥ 2 W in total. Negative → Hopper's default try_wait already suspends: close the hint idea for energy (it stays a free hygiene change only if J6 / J7 are clean).
- **Q2 positive** if bw2's mJ/call is below c1b's in ≥ 4 of 5 paired rounds at bs128 AND bs256 in J4, by more than the |c1b_aa − c1b| paired spread; and in J3 bw2's median SM clock is ≥ c1b's with µs/call ≤ c1b's. The size that matters: J4's ΔW at 1400 MHz per MoE call, and J3's clock gain.
- **Adopt for serving only after** J6 and J7 pass AND a serving rehearsal A/B (bw2 arm vs today's ours arm, busy-only clocks per RESULT.md §2) shows a higher c16 / c32 clock at equal or better step time. No kernel-track submit unless J7 is a REAL WIN; a NOISE result keeps c1b on the board (the change is energy-only).
- Not decided by this arm: whether the clock gain converts into step time (that is the rehearsal's job), the 1400 MHz falsifier itself (study c).

## 7. Files (all under `dev/research/power_cap_2026-10-30/b_work/`)

| file | what |
|---|---|
| `nvml_energy.py` | NVML over ctypes: energy counter, power, clocks, temperature, event reasons; 10 ms sampler with tick interpolation |
| `waitbench.py`, `waitbench_out.json`, `waitbench.log` | §3.1 wait-style microbenchmark (`WB_ARCH=90a` for the box) |
| `make_bw.py` → `c1b_bw.py` (local, switch default 0), `c1b_bw1.py`, `c1b_bw2.py` (box A/B files) | the prototype (§4.1); `c1b_bw2.preflight.json` / `preflight_bw2.log` = the sm_90a preflight |
| `stockref.py` | §3.3 stock-like Triton reference (SGLang code copied, Apache-2.0, attributed in the file) |
| `moe_energy.py`, `moe_energy_out.json`, `moe_energy.log` | §3.2 (`--build` = CPU-only prebuild) |
| `fp_stream_hint.py`, `moe_energy2.py`, `moe_energy2_out.json`, `moe_energy2.log` | §4.3 follow-up: replication, stream arm with the hint, MoE + next GEMM |
| `routing_stats.py`, `routing_stats.json`, `routing_stats.log` | R1-R3 counts (200 judge-like seeds per shape) |
| `analyze.py` → `analyze_out.md` | every table above, regenerated from the JSONs |
| `box_jobs.sh`, `box_energy.py`, `box_warm.py` | §6 (PREPARED, NOT RUN) |

Nothing outside `b_work/` and this file was written. Read-only uses: `fp_common.py` / `fp_c1b.py` / `fp_stream.py` (feed probe), c1b, the serving port, the KB, box result files. The extension builds live in `/tmp/okc_b_energy_ext`.
