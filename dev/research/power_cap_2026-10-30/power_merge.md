# Power-cap research: T3 merge of (a) literature, (b) our energy waste, (c) falsifier (2026-10-31 ~00:20 CET)

**Inputs:** `a_literature.md` (Sonnet 5.5 high, web), `b_energy_waste.md` + `b_work/` (Opus, local 5070 Ti measurements), `c_falsifier.md` (Kimi K3.1 Pro). All three were written blind to each other and to KernelLab's power notes. The shared fact base was `serving_waitshift_2026-10-30/RESULT.md`.
**Merge rule (Yannic):**
- all agree = CONFIRMED;
- a disagreement is listed with the causal test that settles it;
- no majority vote.

Labels: MEASURED / DERIVED / CLAIMED (as in the sources). Nothing here has run on the H200.

## 0. Bottom line for Yannic
1. **The mechanism is real and public; the size for us is open.**
   - Under the 700 W cap the SM clock is the free variable, so a power-heavy kernel slows its neighbours. Evidence: NVML 0x4 semantics, arXiv 2604.11391, DeepGEMM issue #120.
   - Our RESULT.md data fit it. Ours runs at 1485 / 1425 MHz vs stock's 1680 / 1650 at c16 / c32. The non-MoE GEMM ratios sit within [1.0, clock ratio], except post_expert_proj at c16 (1.153 vs 1.127).
   - Causation is NOT proven. That is study (c)'s job.
2. **Ours already uses 19-28 % less energy per serving step than stock** (DERIVED by b: both arms sit at ~695 W, ours 23-39 % faster). So the lever is not "use less than stock". It is the energy inside our own MoE that buys nothing, which the governor takes out of the clock for everyone.
3. **The best lead is one line: a suspend hint on our TMA-ring wait (`mbar_wait`).**
   - (a) found the vendor practice: CUTLASS waits with a suspending `try_wait`; there is no public GPU power measurement of spinning.
   - (b) MEASURED it locally:
     - a hint-less `try_wait` loop costs 9.9 mW per waiting warp, like a hot spin;
     - with the hint, 0.26 mW;
     - in c1b, **−7 to −11 % energy per call at unchanged time**, replicated, outputs inside c1b's own float-atomic variation, sm_90a preflight PASS.
   - **Hopper is the open question:** one H200 ncu fact (a mostly-waiting WGS arm at only 13 % issue) hints that Hopper's hint-less `try_wait` may already suspend. One ~8-min box microbenchmark settles it.
4. **Proposed next box window ("C", NOT in window B):** b's decisive subset (~30 min) + c's falsifier (~24-34 min), ordered so the 1400 MHz lock never touches the kernel-track gates. ≈ 1-1.7 h ≈ $4-7 at today's $3.89 / GPU-h. It needs a small release helper first (§5.3). Your GO, after KernelLab's review.
5. **Not ours to use:** the one documented "leading team raises clock under the cap" trick is a system knob (the NVML boost slider, +4 % in NVIDIA's MLPerf H100 note). It is unverified on H200 and not settable on the organizers' serving box.

## 1. CONFIRMED (two or three studies agree, no contradiction)

| # | finding | a | b | c | strength |
|---|---|---|---|---|---|
| C1 | Under the cap the SM clock is the dependent variable; power-heavy kernels lower everyone's clock | rows 2, 9, 21 (NVML docs, 2604.11391, DeepGEMM #120) | §3.4 (works from RESULT.md) | §1 hypothesis; existing read "consistent" (§4 fallback 1) | public M + our M (correlational); causal test = (c) |
| C2 | The metric is **J per step** (energy counter), not W | row 1: faster kernels draw more HBM watts at the same J/byte | §3.4: ours −19-28 % J/step vs stock (DERIVED) | §5: energy fixes judged on J / serving step | agreed |
| C3 | A waiting warp should suspend, not spin | rows 18-19: CUTLASS `ClusterBarrier::wait` = `try_wait` + 0x989680 ticks; row 16: no public GPU power data | §3.1 MEASURED (sm_120): hint-less 9.9 mW / warp, hinted 0.26, `bar.sync` ≈ 0; §3.2: c1b −7-11 % J/call; **our own decode stack already waits this way** (`mbar_wait_sleep`, stack9:9615) | — | local M; H200 unmeasured |
| C4 | Nanosleep backoff is the worse variant | row 26: only the incremental spin power is saveable (Wattchmen idle floor) | §4.2: bw1 (≤ 100 ns exponential) saves −4.7-6.9 % and adds +0.38 µs at bs1; bw2 (hint) saves more at no time | — | local M |
| C5 | Energy fixes must not lose time: gate on the kernel track (flat 1830), c1 latency, serving validity | — | §6 J6 / J7 gates | §5 gates 1-3 | agreed (thresholds differ slightly: §2 D3) |
| C6 | Every clock / energy measurement needs ≥ 2 s windows, event-reason logging (0x4, 0x8, 0x200 separately), busy-only samples | rows 9, 24, 34, 35 (NVML energy counter ~10 Hz; power.draw is a 1 s mean; ±5 % sensor gain) | §3 method: ≥ 10 s windows, idle baseline, 10 ms sampler | §2.3: busy = util ≥ 50 %, every busy sample checked | agreed |
| C7 | Redundant HBM traffic is a real power term, but small for us | row 1 (HBM ~220 W at full BW), rows 22 / 31 (L2 reuse, claim only) | rank 2: split-expert re-reads 1.5 % (bs128) / 5.7 % (bs256) of bytes; time-fixes LOST before | — | small; no cheap fix |

## 2. Disagreements and open points (each with its causal test)

| # | point | positions | causal test (none is decided by vote) |
|---|---|---|---|
| D1 | **Does Hopper's hint-less `try_wait` spin hot?** | (b) sm_120: yes, 9.9 mW / warp (MEASURED). (a) row 18: the CUDA guide says `try_wait` "may be suspended ... following a system-dependent time limit" even without a hint (D). (b) itself cites H200 ncu box 0527: a mostly-waiting WGS arm at 13 % issue | **b J2 `waitbench` on the H200** (8 min): mW / warp for trywait vs trywait+hint vs bar.sync. Pre-registered (b §6): positive if `trywait − none ≥ 3 × (trywait_h − none)` and ≥ 2 W total |
| D2 | **Lock value for the falsifier: 1400 MHz or lower?** | (c): 1400 with strict validity (every busy sample exactly 1400, every busy sample < 700 W, 0x4 ≤ 1 % and zero in profiled turns, else INVALID). (a) row 33: ours' busy clock at c32 is 1425 (RESULT.md table; c's profiled-turn reading is 1470), so 1400 sits only 25-70 MHz below and may stay capped; suggests ≤ 1300-1350 | **Pre-registered step-down in the SAME window (T3 merge):** run c's pair at 1400. If the pair is INVALID on the power / 0x4 checks only, repeat it once at 1300 MHz with identical rules. 1300 moves further from the real operating point (c §7), so a 1300 GO says "same-clock explains it at 1300", labelled as such |
| D3 | c1 latency gate threshold | (b) J6: kernel-level paired ratio 95 % CI upper ≤ 1.005. (c) §5.2: serving c1 decode-step latency + TTFT, `fix / current` upper bound ≤ 1.00 | Not a conflict: different measurements. **Both apply**: J6 at kernel level, then (c)'s serving c1 gate before any serving adoption |
| D4 | Size of the H200 serving gain | (b): CLAIMED largest at c1 (WGS consumers wait on the weight stream at 8 tokens per job), smaller at c16 / c32; but at c1 ours already runs near 1815 MHz, so a clock gain there is small. (a): the field lowers clocks to save energy; nobody publishes "cut kernel power to hold clock" | **b J3** (energy and clock per call under the cap, stock / c1b / A/A / bw2 at bs128 / 256), then a serving rehearsal bw2 vs ours (c16 / c32 busy clock + step time). No size claimed before that |
| D5 | Is the c16 post_expert_proj residual (1.153 vs clock 1.127, ~0.6 µs) a power effect? | (a) open Q3: the governor may react to the MoE burst (then MoE-adjacent GEMMs lose more). (c): the residual is an endpoint that cannot be dropped | **(c)'s 8-ratio endpoint**: if all ratios ≤ 1.02 at the same clock, the residual was clock (burst or average); if post_expert_proj stays > 1.03, it is an arm effect (e.g. L2 / data state left by our MoE), to be localized |

## 3. What is NOT waste (MEASURED by b, local)
- **The dequant + MMA:** removing them saved no energy, because the warps then spin instead.
- **`bar.sync` waits:** free.
- **With the hint on both sides,** c1b costs only 13-22 % more energy per call than streaming its own weight bytes. That margin buys the routing, dequant, MMA, epilogues and barrier.
- **Stock spins too:** Marlin's split-K lock is a no-sleep `ld.acquire` loop (source fact).
- **"Time moved, not removed": checked.** With a bf16 GEMM after the MoE in the same graph, the hint's saving stays the same, and the next kernel's start doesn't move (b §4.3). So nothing moves into the next kernel locally. Under the cap the shift would go through the clock: that is J3.

## 4. Relevance to the two tracks
- **Kernel track (decode / MoE board):** the hint is energy-only at the flat 1830 MHz box clock (local: µs unchanged). No board gain is expected; b's J7 A/B only checks "no loss". A REAL WIN would be a surprise. The judge's clock and power state are unknown.
- **Serving (prize track, Nov 5-19):** the capped c16 / c32 rungs are where a lower J / call could raise the clock for every kernel. RESULT.md's own upper bound (if our MoE ran at stock-like power): c16 ~1680 instead of 1485 MHz, worth ~5-7 % of the step via the non-MoE kernels. The hint can only recover the spin part of that. CLAIMED, unmeasured.

## 5. Proposed box window "C" (after window B; needs KernelLab's review, then Yannic's GO with the price)

### 5.1 Order (so the 1400 MHz lock never touches the kernel-track gates)

| step | what | min (est.) | gate / reading |
|---|---|---|---|
| 1 | b J0 warm (cpu), b J2 waitbench, b J1 smoke | ~10 | D1 (Q1) |
| 2 | b J3 energy under the cap, bs128 / 256 only (`BE_SHAPES=128,256`) | ~19 | Q2 under the cap (pre-registered in b §6) |
| 3 | only if J2 / J3 positive: b J6 timing (c1 / bs1 / bs8) + J7 A/B at the flat 1830 | ~19 | no loss (C5) |
| 4 | **host lock 1400** (after `up`, never before; `clock_gate.sh --sm 1400 --tol 0` under load), then b J4 energy-lock + c's pair (ourswgs → stock, c16 / c32) | ~13 + 24-34 | b Q2 at equal clock; c's 8 ratios (decision table c §3); step-down to 1300 per D2 if INVALID on power / 0x4 only |
| 5 | restore `-lgc 1980,1980 / -lmc 3201,3201`, loaded readback 1830, fetch, stop | ~3 | |

Total ≈ 55-100 min ≈ $4-7 at $3.89 / GPU-h (fresh price at the GO). b J5 (nsys) is optional, only if J3 / J4 disagree.

### 5.2 Gates before any adoption (merged b §6 + c §5)
1. Kernel track: J7 no REAL LOSS (abstat, A/A, 6 blocks).
2. J6 c1 / bs1 / bs8 paired upper bound ≤ 1.005.
3. Serving c1 step latency + TTFT, `fix / current` upper bound ≤ 1.00 (c §5.2).
4. A serving rehearsal bw2 vs ours: higher c16 / c32 busy clock at equal or better step time.
5. No kernel-track submit unless J7 is a REAL WIN.

### 5.3 Build items before window C (desk)
- **A release helper for the host lock.** `release_batch.sh` calls `up`, which re-applies 1980, so it can't hold a 1400 lock by itself (c §2.2). Steps 4-5 need a script:
  1. lock on the host after the window's other groups finish;
  2. run the loaded gate;
  3. unhold the locked labels;
  4. restore and read back.
- Queue lines for b J0-J7 (b's own table) and c's two lines, with the step-down variant (two more labels at 1300, held).
- KernelLab review of b's box scripts (never run; smoke first) and c's `post_proj_read.py` root swap.

## 6. Open questions that only measurement settles (from a §3, still open after b / c)
1. Governor response time on H200, and whether the clock follows the step average or the MoE burst (D5 is a partial test).
2. Real-weight vs rehearsal-data power. The rehearsal uses random weights, and data changes power by up to ~100 W on H100 / H200-class parts (a rows 3, 25). This changes ABSOLUTE watts, not the same-data A/B.
3. The 8×H200 serving box: the enforced power limit there, and NVLink all-to-all power (a row 36, Q7). Only the organizers' box can answer this; log `enforced.power.limit` in every serving check.
