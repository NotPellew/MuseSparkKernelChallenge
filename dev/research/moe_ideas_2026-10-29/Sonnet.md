# MoE bs1/8/16: "overfused?" study (Sonnet 5.5, independent run, 2026-10-29, desk + CPU replay only)

Labels: **MEASURED** = a number read from a result file (path given); **DERIVED** = arithmetic or a CPU replay on MEASURED stamps; **ESTIMATE** = my forecast.
Scratch (scripts + outputs): `dev/research/moe_ideas_2026-10-29/sonnet_scratch/` (`out/*.txt` = the printed results of every script quoted below).
No H200 box, no okc. One local GPU job (`dev/gpurun`, routing of the three judge seeds; no timing).
Independence kept: no `GROKBOT_answer_*zx/zz/zza`, `structural_gap_*`, `d1_replay_*`, `mailbox/`, no other session's file. (A grep of the repo for "DYNK" printed one-line snippets from `GROKBOT_answer_29b/29c/29n`; those are older than the banned ones, and I read nothing else from them.)

## 0. Summary (10 lines)

1. **Not overfused.** Splitting at A|B (PDL edge 0.512 us MEASURED) looks 0.2-0.5 us *better* than the in-kernel credit chain in a replay (DERIVED), but the replay leaves out the relaunch of the straggler SM (+1.5-2.5 us ESTIMATE). Net: a wash or a loss. The A->B bubble is mostly slack: the critical CTA waits only ~0.9 us (MEASURED/DERIVED).
2. **The ledger says where the time is.** Above a pure stream (V3) c1b is +6.6 / +10.6 / +16.8 us (MEASURED). The big items are the consumer cadence (~1.6 / 2.3 / 7.4 us), a fixed end structure of ~3 us (last unit + flush + barrier + final), the topk->first-weight prologue (~1.0-1.5 us), and straggler/wait terms of ~1 us.
3. **Idea 1: job-local end-game pool** (finer handout in the tail only, TINY2 + MID): replay gain **+1.2-2.5 us at bs8 and bs16, 0 at bs1** (switch cost 0.5 -> 0). Realistic 1.0, best 2.4 us. Decode +0.27 % realistic, +0.65 % best. 3-4 build days.
4. **Idea 2: release diet** (fence.sc + relaxed atomic -> `red.release`, at the A credit and at the barrier arrival): realistic -0.15 / -0.4 / -0.4 us, best -0.3 / -0.8 / -0.8. Decode +0.14 % / +0.28 %. 0.5 day.
5. **Idea 3: helper epilogue / MIO diet** (K1L-class, re-motivated by two new MEASURED facts: unit cadence grows with the job's token count in V1 but not in V2fs; ncu mio_throttle max/avg is 16-25x). Existing K1L estimate 2.1 us at bs16. Decode +0.37 % realistic, +0.49 % best. Falsify with an ablation ladder first.
6. **Stacked** (1 + 2 + 3): realistic ~0.8 % decode, best ~1.4 %. Nothing in the schedule class alone reaches +1.5 %.
7. **Dead by my replays:** token-cost-weighted static partition (~0, unit granularity), balanced combined unit counts (0-0.5 us), "bubble to zero" (<= 0.9 us), fully dynamic cross-job queue as built (the job-switch cost removes the gain at J = 15).
8. **ILP:** the data say the compute warps are latency-bound, not issue-bound (heavy helper arm costs ~0), so the leftover ILP lever is the helper's MIO-class work (Idea 3), not more unrolling.
9. **Debunked on the way:** "CTA 0 is the critical CTA" is a tie-break artifact (exit stamps are quantized to 0.256 us; `argmax` returns the first tie).
10. File: `dev/research/moe_ideas_2026-10-29/Sonnet.md`.

## 1. Time ledger (bs1 / bs8 / bs16)

Data: `h200/results/round2_opus1/stp_h200_p1/p2.json` and `stp_cta_h200_p1/p2.npz` (box job 0640, read-only flush, judge seeds, 150 replays x 2 processes, stamps from the earliest CTA start). Event-timed totals include ~3.7 us of launch/event overhead; the judge subtracts about 4 us.

### 1.1 Gap above a pure stream (MEASURED, event-timed, us)

| | bs1 | bs8 | bs16 |
|---|---|---|---|
| V1n c1b (clean) | 31.14 | 47.10 | 115.50 |
| V2f no math, no final | 30.56 | 45.22 | 108.19 |
| V3 pure stream of the same units | 24.54 | 36.54 | 98.75 |
| gap V1n - V3 | **6.6** | **10.6** | **16.8** |
| of which structure V2f - V3 | 5.98 | 8.26 | 9.39 |
| of which math + final V1n - V2f | 0.54 | 1.88 | 7.33 |
| stamp cost V1s - V1n (paired) | 1.14 | 1.52 | 3.94 |
| units per CTA (A+B), min/med/max | 14/18/18 | 28/29/30 | 87/87/89 |
| jobs J (experts), tokens per job | 3: [1,1,1] | 5: [1,8,1,2,1] | 15: [1,5,1x10,5,2] |

(J and tokens: `sonnet_scratch/routing.json`, rebuilt from `reference.generate_input` with the judge seeds on the local GPU, MEASURED; J matches the stamps' unit counts 2304 / 3840 / 11520.)

### 1.2 Median-CTA timeline of c1b (stamped V1s, us, sums to exit_max) — `out/ledger2.txt`

| segment | bs1 | bs8 | bs16 | critical or slack? |
|---|---|---|---|---|
| prologue: start -> first A unit landed (V3: 2.30) | 3.33 | 3.33 | 3.84 | critical, +1.0 / +1.0 / +1.5 over V3 |
| A stream (first -> last A landed) | 13.31 | 21.50 | 67.58 | critical |
| A tail (last A landed -> A_done) | 1.02 | 1.02 | 1.02 | critical (one unit of compute) |
| A->B wait (A_done -> first B consumed) | 1.02 | 2.82 | 2.82 | **mostly slack** (see 1.3) |
| B stream | 6.14 | 10.50 | 34.05 | critical |
| B tail (last B landed -> B_done) | 1.28 | 1.28 | 1.28 | critical |
| B_done -> barrier arrive (WSBL epilogues, fence, join) | 0.51 | 0.51 | 0.51 | critical |
| straggler: last arriver - median arriver | 0.90 | 2.30 | 2.56 | critical for the straggler |
| barrier (last arrive -> pass) | 0.51 | 0.51 | 0.51 | critical |
| final + exit | 0.77 | 0.77 | 1.02 | critical |
| sum / observed exit_max | 28.80 / 28.42 | 44.54 / 44.54 | 115.20 / 115.46 | |

(Timer quantum 0.256 us, so single entries are +-0.13.)

The end structure after the last weight is consumed (B tail + arrive gap + barrier + final) is **~3.1 / 3.1 / 3.3 us on every shape** (DERIVED). V3 pays ~0.3-0.9 for the same point. This fixed ~2.5 us is the largest piece that does not scale with bytes.

Per-unit cadence (design_opus1 section 5.1, MEASURED): V1s 1.21 / 1.21 / 1.19 us vs the stream 1.07 / 1.08 / 1.055. Unstamped (minus 0.045-0.06 per unit of stamp cost) the excess is ~0.08-0.09 us per unit, i.e. ~1.6 / 2.3 / 7.4 us over 18 / 29 / 87 units (DERIVED). That is "consumer-bound by 8 %", with weight-wait 6.5 / 7.6 / 7.7 % (MEASURED).

### 1.3 What is critical and what is slack (DERIVED, `out/gate0_replay.txt`, `out/straggler.txt`)

* **The A->B wait is slack for most CTAs.** Setting every CTA's spin to 0 saves only **0.86-1.14 / 0.90-0.93 / 0.90-1.14 us**, because the last arriver spins little (0.93 / 1.2-1.3 / 0.9-0.96 us) while the median CTA spins 0.86 / 2.05 / 2.2 us (MEASURED). With the x/inter job-entry load folded in the bound is 0.9 / 1.4-1.7 / 1.7-1.95 us.
* **The straggler's lateness is made of work, not of waiting.** Last arriver minus median CTA (V1s): A stream +0 / +1.0 / +1.8 us, B stream +0.3 / +0.8 / +1.3 us, wait 0 / -0.5 / -1.0 us. At bs16 the last arriver has the maximum unit count (89 = A59 + B30) in **85 % of replays (random baseline 9 %)**; those 12 CTAs arrive +1.0 us after the median (MEASURED, `out/unitcounts.txt`). At bs1 the last arriver has the max count (18) in 100 % of replays, but 100 of 132 CTAs have it (random baseline 76 %).
* **Per-CTA lateness is persistent**: the per-CTA arrival offset (units regressed out) correlates **0.99 / 0.98** between two independent processes at bs8 / bs16 (0.80 at bs1) and carries 86 % / 60 % of the arrival variance at bs8 / bs16 (12 % at bs1) (MEASURED, `out/persist.txt`). Same routing in both processes, so this is "CTA-index + work" persistence, not a hardware claim.
* **Part of that persistence is the job's token count** (new): the per-unit cadence (V1s) is 1.166 us for 1-token jobs, 1.195 (A) / 1.223 (B) for the 8-token job at bs8, and 1.180 / 1.184 for the 2-token job. The no-math arm V2fs shows **no** such dependence (1.05 for every job). So the helper epilogue (stores, atomics, shuffles per token) feeds back into the compute cadence (`out/jobcadence.txt`, MEASURED). A regression of per-CTA span on units and units x tokens lifts R^2 from 0.28 to 0.84 (bs8) and 0.25 to 0.70 (bs16) (`out/tokencost.txt`).
* **CTA 0 is not special.** `argmax(exit)` returns CTA 0 in 134/150 replays at bs1 only because the exit stamps tie at the 0.256 us quantum. Excluding CTA 0 does not change exit_max (`out/cta0.txt`). The earlier scratch `ledger.py` histogram should not be read as "CTA 0 is slow".

### 1.4 Class bounds from the replays (DERIVED, us; relative to the replay's own static model, which sits 1.15 / 0.54 / 0.79 below the observed B_done_max)

| class | bs1 | bs8 | bs16 | file |
|---|---|---|---|---|
| A->B spin to 0 (critical path) | 0.9 | 0.9 | 0.9-1.1 | `out/gate0_replay.txt` |
| credit lag 1.0 -> 0.5 / 0 | 0 | 0.5 / 1.0 | 0.5 / 1.0 | `out/sim_lc.txt` |
| combined A+B unit-count balance (36 CTAs at 88 instead of 12 at 89) | -0.9..0 | -1.0..0 | 0.0-0.5 | `out/balance_replay.txt` |
| token-cost-weighted static partition | n/a (1-token jobs) | -0.4..+0.1 | -0.2..0 | `out/sim_costpart.txt` |
| per-CTA offsets calibrated away (upper bound, ignores unit granularity) | 0.0 | 1.3 | 1.1 | `out/persist.txt` |
| fully dynamic cross-job queue, switch cost 0, claim latency hidden | 0.5 | 3.5 | 3.8 | `out/sim_dyn.txt` |
| job-LOCAL end-game pool, E = 1-2 units per CTA and phase, switch 0.5 -> 0 | -1.0 (off) | **+1.2-2.4** | **+1.3-2.5** | `out/sim_local.txt` |
| cross-job end-game pool, E = 1-2 (switch 0.5 -> 0) | -1.0 | +0.3-2.7 | +0.5-3.2 | `out/sim_local.txt` |
| A|B kernel split (edge 0.512), before relaunch penalty | n/a | -0.5 | -0.2 | `out/sim_split.txt` |

Static integer partitions cannot fix an imbalance that is about one unit (1.15-1.2 us): the fix moves a whole unit to a CTA that then becomes the new straggler (this is why the token-weighted partition replays to ~0 although the regression says token cost explains most of the offsets).

## 2. Ranked ideas

### Idea 1 (rank 1): job-local end-game work pool in the WS skinny builds (TINY2 bs8, MID bs16; off at bs1)

**Mechanism.** Keep c1b's contiguous static ranges. For each phase, cut the last E = 1-2 units of every CTA's range out and make them a pool per job (per-job counter in global memory, `atomicAdd`, self-reset like the existing `ctr` pattern). A CTA that finishes its static part claims pool units of **its own job** (zero x/inter reload), with one claim in flight (the old non-WS skinny ring already does exactly this: `take()` at `cand_push_c1b.py:1132-1146`, `OKC_DYNK = 4`; it is compiled out of the TINY/WS builds by `static_assert(!SKDYN)` at 3500, so it was dropped when the WS helper came, not refuted by data in the KB). Fast CTAs take more pool units, persistently slow CTAs fewer. The A pool also shortens the group's A end (less wait), the B pool shortens the B end. Per-job readiness for B counts pool units in the credit (one `red.release` per pooled unit or one batched credit).

**Why it should work (data).** The critical CTA is the one with the most (units x cadence) (section 1.3); the persistence is 0.98 across processes; the pool lets cadence differences wash out online. Ceil bound for any static integer split: max - mean >= 0.65 / 1.05 / 0.90 us (frac(units/G) x 1.2 us), observed straggler 0.9 / 2.3 / 2.6 us.

**Estimates (us saved; replay `out/sim_local.txt`, quoted vs the replay's static model).**

| | bs1 | bs8 | bs16 |
|---|---|---|---|
| best (switch 0, E = 2) | 0 (off; replay +0.5 at best) | 2.4 | 2.5 |
| realistic (switch 0.25-0.5 outside the job, claim and credit overhead) | 0 | 1.0 | 1.0 |
| worse case (cross-job steals, switch 0.5) | -1.0 if left on | 0.3 | 0.5 |

Switch cost is not measured for A. For B the x/inter job-entry cost is MEASURED as 0.16 / 0.67 / 0.67 us (own_a_to_b minus spin, `out/gate0_replay.txt`). The earlier Opus guess of 0.4-1.3 us per job switch is consistent with it; the job-local pool is designed so that it is mostly not paid.

**Effect.** MoE geomean = (1/6) sum saved_i / t_i with the judge times 25.6 / 68.4 / 99.8 / 125.5 / 182.6 / 222.5 us: realistic (0, 1.0, 1.0) = **+0.41 %**, best (0, 2.4, 2.5) = **+0.98 %**. Decode = sum w_s x saved with w = 0.217 (d1), 0.164 (v1 = bs8), 0.108 (d16) % per us (NEXT_LEVERS, MEASURED stack8b): realistic 1.0 x 0.164 + 1.0 x 0.108 = **+0.27 %**, best 2.4 x 0.164 + 2.5 x 0.108 = **+0.66 %**.

**Build and risk.** 3-4 days: pool units in `ws_issue`/`ur_unit` (the helper and the consumer index units by `q`; pool units need a per-slot unit id like `S.uslot`), per-pooled-unit doneA credit, WSBL's last-unit constants (preloaded one unit ahead; the pool's next unit is known one claim ahead), counter reset, TG interplay at bs1 (off there). Risks: any edit reschedules the skinny hot loops (design_opus1 4.5), so the A/B needs a codegen twin; register headroom exists (142-153 vs a cap of 227 at 288 threads); +1 L2 atomic round trip per CTA and phase, hidden by the one-ahead claim only if it stays under ~1.1 us.

**Falsifier (box, <= 10 min, no candidate build).** "V3p": `fp_stream.py` (97e6ea4a) plus a job-local pool of the last E = 2 units per CTA and phase, claimed with one atomic in flight; arms V3 and V3p; bs8 and bs16 judge seeds; read-only flush; 2 processes x 120 rounds; stamp exit_max and exit_median. Pre-registered now, before any data: **GO** if V3 - V3p on exit_max is >= 0.6 us at bs16 AND >= 0.4 us at bs8 in both processes; **FAIL** if <= 0.2 us at bs16 in either process (claims eat the dispersion); anything else INCONCLUSIVE. This is a feed-side upper bound: it contains the claim cost and the dispersion cut, not the x-reload cost. Rider: the same arm with the pool forced cross-job to read sw off the 8-token job.

**Relation.** Independent of K1 / K1L / H-HMIO (those change the per-unit consumer path; this changes who runs the last 1-2 units). Overlaps the "calibrated offsets" and "bubble" gains, so do not add them. Not the closed items: M-HOLES-BCUT (static geometry), M-MEGA-B-SINGLEOWNER (WGS, whole 18-33 us units), M-UNITREADY-TG / M-D1-LAG (reorders every CTA's phases; this adds only a 1-2 unit tail), M-SK / r13 (old K2-era designs, r13 lost to spills in a different kernel).

### Idea 2 (rank 2): release diet at the two protocol points

**Mechanism.** Two release points use `__threadfence()` (MEMBAR.SC) followed by a relaxed `atomicAdd`: the A credit (`cand_push_c1b.py:2648` TG path and `:2657` non-TG path, after the last A epilogue) and the barrier arrival (`ws_helper` tail `__threadfence(); WS_JOIN();` at 2688-2689, then the grid barrier). Replace each by `__syncwarp()`/`WS_JOIN()` + one `red.release.gpu.global.add` from one lane, the pattern WGS already ships (`red.release.gpu.global.add.s32 [doneAs]`, lines 3124 / 3175). Also drop the `__nanosleep(64)` from the readiness poll if a profile shows it is quantized.

**Data.** Credit lag 0.86-1.38 us MEASURED (stamps: helper last A epilogue - consumer a_done), B_done -> arrive 0.51 and barrier 0.42-0.51 MEASURED. Replay with the credit lag cut by 0.5 us: **-0.5 us at bs8 and bs16, 0 at bs1** (TG hides it there) (`out/sim_lc.txt`).

| | bs1 | bs8 | bs16 |
|---|---|---|---|
| best | -0.3 | -0.8 | -0.8 |
| realistic | -0.15 | -0.4 | -0.4 |

The physical store-ack drain stays; only the SC fence cost and the extra round trip go.

**Effect.** MoE realistic (0.15/25.6 + 0.4/68.4 + 0.4/99.8)/6 = **+0.26 %**; decode realistic 0.15 x 0.217 + 0.4 x 0.164 + 0.4 x 0.108 = **+0.14 %**, best **+0.28 %**. Build 0.5 day. Risk: memory-model review (cumulativity over other lanes' stores through `__syncwarp` is the same argument WGS already relies on; get the two-vendor reviews), codegen reschedule (twin).

**Falsifier (box, ~5 min).** The stamp harness `stp_c1b.py` with `OKC_CREDREL` (about 12 lines at the two sites); read `credit_lag` and `B_done -> arrive -> pass` from the existing stamps plus V1 totals at bs8 / bs16, 2 processes x 150 rounds. Pre-registered: **GO** if credit_lag falls by >= 0.25 us at bs8 AND bs16 and the V1 total falls by >= 0.15 us at both, in both processes; **FAIL** if credit_lag changes by < 0.10 us; else INCONCLUSIVE.

**Relation.** Same family as the K1 plan's "doneA credit" protocol piece (design_opus1 5.3), but it touches no warp roles, so it does not depend on H-HMIO.

### Idea 3 (rank 3, speculative): helper epilogue / MIO diet (re-motivation of K1L; ablation ladder first)

**New evidence.** (a) V1 cadence grows with the job's token count (+0.03 us per A unit and +0.057 per B unit for the 8-token job, 0 in V2fs): the helper's per-token stores / shuffles / atomics change the *compute warps'* unit time even though the compute warps do identical work. (b) ncu: `mio_throttle` max/avg = 16.4 (bs8) / 25.4 (bs16), intra-SM 15.8 / 24.8; `short_scoreboard` 2.2 / 2.5 (`h200/results/round2c_opus1/ncu2_summary.json`, MEASURED). (c) helper-lite cuts 0.033 us per unit, helper-heavy ALU costs ~0 (round 2b), H-HMIO LDS-only arm +0.6 us INCONCLUSIVE. Together: the MIO-class queue on the helper's sub-partition is the coupling; plain issue slots are not.

**Mechanism (two options).** (A) K1L as already designed (design_opus1 5.3: 12 warps, helper h runs units q = h mod 4). (B) Cheaper first step: shrink the per-unit MIO-class traffic of the one helper: stage the B-phase y tile and the per-token sum of squares in shared memory across the CTA's B range and flush once per job (`ybuf` rows of consecutive units are contiguous: 16 rows per unit, a CTA's B range is 10-30 units of one job) with `cp.async.bulk` and one atomic per token per job; keep the A epilogue's inter stores (8 bf16 per token per unit) but batch them 2-4 units. Flush adds a tail, so net depends on the B range length (positive at bs16, marginal at bs8).

**Estimate (us).** From helper-lite's measured cut (-0.4 / -1.0 / -3.1 with stamps, ~-0.3 / -0.8 / -2.75 clean) times 3/4: realistic -0.2 / -0.6 / -2.1, best -0.3 / -0.8 / -2.75 (the K1L table in design_opus1 6.4). Option (B) alone: -0.1 / -0.3 / -0.9 (ESTIMATE, token-slope scale). **Decode:** realistic 0.2 x 0.217 + 0.6 x 0.164 + 2.1 x 0.108 = **+0.37 %**, best **+0.49 %**. MoE realistic +0.63 %.

**Build.** K1L half a day to a day (already planned); option (B) 1-2 days. Risk: spill / reschedule, the new cross-warp credit protocol (K1L), flush tail (B).

**Falsifier (box, ~5-8 min), a cheaper ladder than K1L.** Wrong-output ablation arms on the stamp harness: E1 = no A-epilogue `inter` stores, E2 = no B-epilogue `ybuf` stores, E3 = no `ss` shuffles + atomic; bs8 and bs16, 2 processes. Pre-registered: **GO** (build K1L or option B) if E1+E2+E3 together lower V1 by >= 1.5 us at bs16 AND >= 0.5 us at bs8 in both processes; **FAIL** if < 0.5 us at bs16 in any process (the coupling is not the epilogue memory ops; K1/K1L stay closed together with M-R2B); else INCONCLUSIVE. Rider (free): the 8-token job's CTAs vs 1-token CTAs under E1-E3 should lose their cadence gap.

**Relation.** This is K1L, re-opened by the token-slope and the ncu stall data, with a cheaper first falsifier than a 12-warp build. It is closed if the ladder FAILs.

### Stack arithmetic (DERIVED; ideas overlap only weakly, so add with a haircut)

| | bs1 | bs8 | bs16 | decode % realistic | best |
|---|---|---|---|---|---|
| Idea 1 | 0 | 1.0 | 1.0 | 0.27 | 0.66 |
| Idea 2 | 0.15 | 0.4 | 0.4 | 0.14 | 0.28 |
| Idea 3 | 0.2 | 0.6 | 2.1 | 0.37 | 0.49 |
| sum | 0.35 | 2.0 | 3.5 | **0.78** | **1.43** |

(The best column adds to ~1.4 %; it needs all three to land at their best, which I would not bet on. The +1.5-1.8 % target is not reachable from this study alone.)

## 3. Have we overfused? Explicit answer

**No. Splitting does not pay, finer handout pays a little in the tail, ILP is a helper/MIO problem.**

* **Split into 2-3 kernels (route | W1 | W2 | final).**
  * Edge prices (MEASURED riders R2): PDL edge 0.512 us, in-kernel flag 0.768 us, one-CTA finish >= 3.7 us.
  * In-kernel costs of the fused design: credit lag 0.9-1.4 + poll, of which only ~0.9 us is on the critical path at bs8/16; barrier 0.42-0.51; final 0.77-1.02 (MEASURED stamps).
  * Replay of A|B: B ready = last A of all CTAs + 0.512 vs the fused per-job credit: **-0.5 us (bs8), -0.2 us (bs16)** before the second edge; a B|final split adds 0.512 + a final kernel against the barrier's 0.42: +0.1. Net -0.4 / -0.1.
  * Not in the replay: the K_B CTA on the straggler's SM can only start when that SM's K_A CTA exits, so its first B unit has to be fetched after the wait (+1.5-2.5 us, ESTIMATE: relaunch >= 0.5 + first-unit DRAM latency ~1.2), where fused c1b already holds 3 B units in the ring. Also K_B needs the route tables (recompute 2.2-2.7 us pre-wait, or an L2 round trip after it). It wins only if B is handed out dynamically (then it is Idea 1 with an extra edge).
  * Splitting off route alone exposes the 2.2-2.7 us route that FAST1 hides today (first weight at 3.3-4.0 us).
  * Verdict: **-0.4 / -0.1 us in the model, +1 to +2 us after the relaunch penalty. Reject.**
* **Stream-K style finer handout.**
  * Fully dynamic cross-job queue: idealized gain 0.5 / 3.5 / 3.8 us, but each job switch costs 0.16-0.67 us (MEASURED B job entry) and a CTA touches ~3 jobs per phase at J = 3, ~15 at J = 15. At J = 15 and 0.5 us the gain is gone (`out/sim_local.txt`, cross-job pool at sw 0.5: +0.9 / +0.5 at E = 1 / 2 and -0.3 / -0.4 at E = 3 for bs8 / bs16).
  * Tail only and job-local (Idea 1): +1.2-2.5 us at bs8 and bs16, 0 at bs1. Static variants (token-weighted partition, balanced counts) replay to ~0 because the imbalance is about one unit.
* **More ILP per warp.**
  * Compute warps are latency-bound: +240 ALU/unit on the helper's sub-partition costs +0.03..+0.08 us (bs8) and +0.43..+0.53 us (bs16) (round 2b MEASURED); SMSP 0 is not issue-saturated.
  * What does move the cadence is MIO-class helper work (helper-lite -0.033 us/unit; token slope; mio_throttle 16-25x), i.e. Idea 3, not more unrolling.
  * Unit pairing (sync every 2 units) is a candidate only on paper: the older U2 lost on icache/code size (M-U2) and the cold instruction cache costs ~1 us per launch (source comment at `muldiv_g`).

## 4. Rejected, with numbers

| idea | number | why |
|---|---|---|
| A|B (or A|B|final) kernel split | -0.4 / -0.1 us model, +1..+2 after straggler-SM relaunch (ESTIMATE) | see section 3 |
| Cluster per expert, inter through DSMEM | no number | J = 3 / 5 / 15 experts on 132 SMs: clusters of <= 16 give unequal work (6-vs-5 clusters per expert = +12 % of the stream, ~2.7 us at bs1), and an expert spanning clusters needs the global inter again |
| Fused column strips / split-K B (no A->B wait) | atomics: bs1 ~540K fp32 red (~0.8-3 us), bs16 ~4.6M (~27 us) | scales with tokens; matches M-FSK (combine 6.3-11.2 us) |
| Static combined-count balance (88 instead of 89) | 0 / <=0 / +0.0-0.5 us | `out/balance_replay.txt` |
| Token-cost-weighted static partition | -0.4..+0.1 / -0.2..0 | whole-unit granularity (`out/sim_costpart.txt`) |
| Calibrated per-CTA offsets (prepare-time speed table) | upper bound 0 / 1.3 / 1.1, replays to ~0 | integer units, and the offsets depend on routing (M-MP5: fresh routings 0.41-0.63) |
| Bubble removal alone ("remove the A->B bubble" class) | <= 0.9 us | the last arriver spins little (1.3) |
| Fully dynamic cross-job single-unit queue | idealized 0.5 / 3.5 / 3.8, realistic <= 0 at J = 15 | job switches (x reload 0.16-0.67 us) |
| Credit lag to 0 | 0 / 1.0 / 1.0 | physical store-ack drain stays; only half of it is removable (Idea 2) |
| Prologue topk->first-weight chain | upper bound 1.0 / 1.0 / 1.5 us over V3 | needs the routing result before any weight address; cross-kernel L2 prefetch of first units is the D-RF-PF1/PF2/PP family (REAL LOSS); in decode the MoE runs after `griddepcontrol.wait` at its first line (`cand_stack8d.py:8588`), so nothing weight-related can be staged earlier |
| Scale compression M10 (-4.17 % bytes) at bs <= 16 | ~0 us | the kernel is consumer-bound by 8 % (weight-wait 7 %), fewer bytes do not shorten the consumer; extra scale decode makes it worse |
| Sub-tile mbarriers inside a unit (start compute on first sub-tile) | 0 | the consumer is not waiting for the last unit's data: lastB -> B_done is one unit of compute |
| L1 (final into the unpooler) | target 1.15 / 1.33 / 1.40 us (V1s exit_max - arrive_max) | the unpooler's 128 CTAs each re-read the pairs' y rows: bs8 ~25 MB of L2 reads (ESTIMATE ~5 us) kills it; bs1 marginal. Existing lead, not mine; I do not rank it |
| Last-arriver per-token combine (no grid barrier) | n/a | M-FZ / M-FC-L1B lost; bs1 one CTA = 3 x 16 KB reads serial ~1.5-2 us > barrier + final 1.15 |

## 5. HANDOFF

**Checked (all CPU on MEASURED stamps, scripts in `sonnet_scratch/`):**
`ledger2.py` (timeline), `gate0_replay.py` (bubble bounds), `straggler.py` (last arriver vs median), `unitcounts.py` + `balance_replay.py` (unit-count rounding; 85 % of bs16 replays have the 89-unit CTA as the last arriver), `persist.py` (persistence across processes), `tokencost.py` + `jobcadence.py` + `routing.py` (token effect; routing via one local `gpurun` job), `sim_costpart.py` (token-weighted partition), `sim_dyn.py` / `sim2.py` / `sim_local.py` (dynamic queue, hybrid and job-local pool), `sim_lc.py` (credit lag), `sim_split.py` (kernel split), `cta0.py` (the tie artifact).

**Unverified:**
* The replay's static model is 0.5-1.15 us *below* the observed B_done_max, so every gain is quoted against the model, not the observed value. The observed baseline being higher might mean more room, or unmodeled costs that a pool would also pay.
* Unit cost per job in the replay is the CTA's own measured cadence (it contains the token effect and the tail share of 1.2 us per phase end spread over the units).
* Switch cost `sw` (A-side x reload, B-side inter reload) is not measured per switch; I used 0 / 0.25 / 0.5 us. The B job-entry cost 0.16 / 0.67 / 0.67 us is DERIVED as own_a_to_b minus spin.
* Claim latency is not in the replay (assumed hidden by one-ahead claiming; true only if the L2 atomic round trip stays below ~1.1 us under load).
* Stamps cost 1.1 / 1.5 / 3.9 us end to end; cadences in 1.2 are stamped values minus the stamp cost per unit from design_opus1 5.1.
* The decode shapes' expert counts differ from the standalone judge seeds (decode MoE increments 28.9 / 49.8 / 73.4 us vs standalone 31.1 / 47.1 / 115.5 event-timed), so Idea 1's gain at d16 may be smaller (fewer jobs, fewer CTAs per job); it scales with the group size and with the spread, not with bytes.
* Idea 2's cumulativity argument (release after `__syncwarp`) is a review item; Idea 3's mechanism is a hypothesis (H-HMIO still INCONCLUSIVE). No candidate was built, no SASS was inspected in this run.
* The three judge-seed J values were rebuilt locally from `reference.generate_input` (CUDA philox); unit counts match the stamps, so I trust them, but the token split per job was not cross-checked against a box dump.
* Independence note: the first partial run's `ledger.py` printed a "crit idx" histogram that I now treat as a tie artifact; `gate0_replay.py` and `sim_dyn.py` came from that run and were re-run (their outputs are in `out/`); `sim_dyn.py` was superseded by `sim2.py` (validated static model, switch costs, pool variants).

**If you can run only one box measurement:** Idea 1's "V3p" (section 2). If the dispersion cut on the pure stream is below 0.2 us at bs16, drop the pool and keep Ideas 2 and 3.
