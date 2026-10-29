# GROKBOT answer 2026-10-29zza: CPU replay of D1 (expert-lag MoE schedule)

Asked: replay the current schedule and D1 (plus D3, and D2 where the data allows) from the per-CTA stamps, validate the replay first, then give predicted µs, score deltas, hazards, flag design, and a kill rule for a later box A/B. Zero GPU cost: CPU only, no GPU job run, no box, no okc.

## Bottom line

**D1 is mostly closed, and zz overstated it.** The two-group version of D1 is already in the KB as M-UNITREADY-TG. It was measured on the box (0519 A/B):

| shape | TG vs hard5 | verdict |
|---|---|---|
| bs1 | 0.9672 | REAL WIN, in production in c1b's TINY build |
| bs8 | 1.0176 | REAL LOSS |
| bs16 | 1.0216 | REAL LOSS |

zz said D1 was "not in the KB". **That was wrong; this file corrects it.**

The replay says deeper lag (3 or more groups) is worse than the current order at bs8 and bs16, even under the most generous assumptions: free job switches, hidden pipeline drains, and zero publication lag. The zz estimate for D1 (MoE +0.8–2.5%) is withdrawn.

What is left:
- **bs32+ (WGS):** a readiness ceiling of 0.1–1.8% per shape, from the KB's 0415 re-analysis. That is MoE +0.05…+0.9%, decode +0.03…+0.6%. WGS is already per-stage ready.
- **D3 (early combine):** a separate bound of MoE ≤ +0.7%, decode ≤ +0.4%. The data needed to check it is MISSING.

I do **not** recommend spending box time on D1 lag ≥ 3. A conditional job spec is below in case T3 still wants to close it.

## Data

- Stamps: `h200/results/round2_opus1/stp_cta_h200_p{1,2}.npz`, key `V1s_bs{1,8,16}`, shape (150 replays, 132 CTAs, 19 slots).
- Fits use p1. **p2 is a holdout.**
- **There are no stamps at bs32, bs128, or bs256.** Those shapes run the WGS build. So D1 at bs32+ has no replay, and D2 is MISSING from the stamps.
- The build at bs1 is TG (OKC_UR, order A(G0) A(G1) B(G0) B(G1)). The build at bs8 and bs16 is the plain phase order.

## Model (dev/research/d1_replay_2026-10-29/replay.py)

Per CTA, segments follow the real muldiv split. The costs are:
- A segment: `cA0 + cA1·units + cA2·jobs`. Least squares across the 132 CTAs, plus a per-CTA residual.
- B segment: the same form, fitted on (B span − later readiness spins).
- A→B transition: `own` = the 5th percentile of the measured (first B − A done).
- B of job j waits for `ready(j) + L`. `ready(j)` is the max over owner CTAs of their credit time. Credit is posted at the end of the A run (as in c1b, where `dync` is credited at the end of phase A). L is fitted so the median first-B stamp matches.

The lag-NG order is A(G0), then [A(Gg), B(Gg−1)] for g = 1…NG−1, then B(G_last). With NG = 2 this is exactly TG.

## Validation

### Step 1: does the current order reproduce the measured times?

| shape | measured B-end max (p2) | replay err, p1 fit | replay err, **p2 holdout** | median first-B err (p2) | L |
|---|---|---|---|---|---|
| bs1 (TG) | 26.88 µs | −0.62 | **−0.72** | +0.00 | 0.80 |
| bs8 | 42.50 | −0.62 | **−0.42** | −0.02 | 1.70 |
| bs16 | 113.41 | −0.38 | **−0.23** | −0.05 | 1.80 |

**Stated error: the current order is reproduced within −0.2…−0.7 µs (0.5–2.7%).** The replay is consistently slightly optimistic. The earlier version also had per-CTA correlation 0.98–1.00. **Step 1 passes.**

### Step 2: does it predict a change we have already measured?

Step 1 is not enough. A model fitted to one order can still mispredict a different order. The only measured change of order is TG vs hard5, so the counterfactual check is: predict (TG − phase) and compare with the 0519 A/B, where the measured delta is (ratio − 1) × probe time.

| shape | measured (0519 A/B) | fitted model, swx 0–1.5 | generous model (job term 0) | generous error |
|---|---|---|---|---|
| bs1 | −0.93 µs (win) | +0.6…+3.6 (**wrong sign**) | +0.03 | +0.96 (misses the win) |
| bs8 | +0.78 (loss) | +2.34 | +0.82 | +0.04 |
| bs16 | +2.49 (loss) | +2.0…+3.1 | +1.21 | −1.28 |

Reading the checks:
- **The fitted model fails at bs1 and bs8.** Its per-job term is inflated, because job count correlates with residual waits across CTAs. Per the rule, I don't trust its D1 numbers there.
- The generous model sets the switch term to 0. It is unbiased at bs8. At bs16 it is optimistic: it says the loss is smaller than measured. At bs1 it is pessimistic and misses the TG win.
- **I use the generous model as the D1 predictor, with a stated error band of ±1.3 µs per shape.** It errs toward D1 looking better at bs8 and bs16, which is the safe direction for a negative conclusion.

## Predictions (Δ B-end vs the current order; + = slower; probe µs)

| order | bs1 (vs TG) | bs8 | bs16 |
|---|---|---|---|
| lag2 = TG | 0 (in production) | +0.82 (measured +0.78) | +1.21 (measured +2.49) |
| lag3, generous | +0.90 | +2.61 | +3.61 |
| lag3, generous + hidden later drains | +0.30 | +1.43 | +2.47 |
| lag5 / lag15, generous + hidden drains | n/a | +1.90 (lag5) | +2.93 (lag5) / +3.38 (lag15) |
| lag3, fitted model (fails validation) | +1.48 | +5.76 | +5.19 |

With the ±1.3 µs band:
- the best case for lag3 at bs8 is +0.13 µs (still not a win);
- at bs16 it is +1.17 µs (a loss);
- at bs1 it is −1.0…+0.9 µs vs TG.

**No NG ≥ 3 order beats the current order at any stamped shape, even in the most generous case.**

### Why lag loses

Each extra group adds one A↔B transition per CTA. The measured TG cost of that transition at bs1 is about 0.9–1.0 µs (`own_a_to_b`, with no wait). Each group's per-CTA share is only about 4–6 µs at bs8. So the bubble that lag hides (A-end spread, ~2 µs) is smaller than the transitions it adds.

There is a second reason. The spread is mostly systematic per CTA (DESIGN.md). A CTA that is slow on A(G_k) is also slow on A(G_k+1). So lag cannot absorb the spread; it can only re-pay it once per group.

### Score deltas

Method: sc.py on `/tmp/gap29q.json`, probe µs scaled to judge µs by fraction of time; loads mapped as decode1→bs1, decode16→bs16, decode32→bs32, verify1→bs8, verify16→bs128, verify32→bs256.

| case | MoE | decode |
|---|---|---|
| lag3, generous + hidden drains (central) | **−1.01%** | **−0.57%** |
| lag3, most favourable edge of the band | +0.33% | +0.05% |
| lag3, fitted model | −3.37% | −1.86% |
| bs32+ readiness ceiling 1.8% (KB 0415) | +0.91% (ceiling) | +0.57% |
| bs32+ readiness floor 0.1% | +0.05% | +0.03% |
| D3 bound (0.5 / 0.8 / 1.1 µs at bs1 / 8 / 16) | ≤ +0.72% | ≤ +0.36% |

### D2 and D3

- **D2:** MISSING from the stamps, because bs128/256 run WGS and are not stamped. The KB priors are both against it: M-SPLIT-REREAD costs 7.41 µs per extra read, and M-B256-L2R was REJECTED.
- **D3 (early combine):** an upper bound only. It is limited by the `post` term (exit_max − B-end max ≈ 1.79 / 1.79 / 2.05 µs), minus the barrier (≈ 0.42 µs) and the combine work. The per-token routing-to-finish map is MISSING, so it cannot be replayed. D3 does not depend on D1.

## Dependency hazards and flag design (if anyone builds NG ≥ 3)

1. **What W2(e) waits on.**
   - B (W2) of job j reduces over the full K = inter of that job, so it needs every W13 unit of j from every owner CTA. That is `doneA[j] == RA` (512 units), not per-unit readiness.
   - Under the lag order, B(Gg−1) must not wait on any A(Gg) unit. That holds when groups are contiguous job blocks.
   - **This is new code, not a flag value.** c1b's `skinny_ring_ws` is templated per phase and handles only two segments per phase (`wsr[8]`, OKC_UR). NG ≥ 3 needs a phase-interleaved loop and a ring/x reload at every A↔B switch. Builds for NG ≥ 3: MISSING.
2. **Publication.**
   - Credit each A segment at its end, not at the end of phase A as `dync` does today. Otherwise B(Gg−1) waits for all of A.
   - Producer: `__threadfence()`, `__syncwarp`, then a relaxed `atomicAdd(&doneA[gen][j], k)`.
   - Consumer: an `ld.acquire.gpu` poll until the counter reaches `RA`.
   - One counter per job, padded to its own 128 B line so polls on job j don't fight A credits for job j+1.
3. **Graph capture.**
   - No host branching: the targets RA and RB are constants, and job counts come from device routing.
   - Use per-launch generation-indexed counters (c1b already has `gen` and the barrier generation) or reset them in the kernel's own exit barrier. Never reset with a host memset between replays.
   - No data-derived values cached across replays.
4. **Deadlock freedom without co-residency.**
   - c1b is safe because the grid is 132 = `multi_processor_count`, persistent, with one CTA per SM, so every spinning CTA's producers are resident.
   - **The lag order breaks that argument if residency fails.** Every CTA has A work after its first B wait (A(Gg+1) follows B(Gg−1)'s wait on A(Gg−1)). If one CTA owning part of A(Gg−1) is not resident, the resident CTAs spin forever.
   - Required: at prepare time, check `cudaOccupancyMaxActiveBlocksPerMultiprocessor ≥ 1` and that grid ≤ SMs × that number. This is a lossless prepare-time check with no per-replay host branch. Also keep grid equal to the SM count.
   - Alternative that survives non-residency: a ticket queue where each A unit is claimed by atomic ticket before any CTA may claim a B unit, so every claimed A unit belongs to a running CTA. That costs one atomic per unit and changes the static split.
   - A cooperative launch would also guarantee residency, but check capture support before relying on it. The harness launch path is unverified here.
5. **Bounded spin.** An OKC_DEBUG-only spin counter with a trap after N iterations, for the A/B build only; never in production.

## Recommendation for T3, and kill rule

**My recommendation: no box A/B for D1 lag ≥ 3.** It is predicted to lose at bs8 and bs16, and it needs new code. TG is already in production where it wins (bs1).

If T3 still wants to close it on the box, here is a conditional job spec for T3 to put to Yannic. KernelLab does not request box time.

- **Build:** c1b plus a new interleaved-phase skinny path, lag NG = 3, per-segment `doneA` credit. Shapes bs8 and bs16 only; bs1 stays TG.
- **Arms:** c1b (control) vs c1b-lag3, with the same OKC_DEBUG=0 timing binary. Then one OKC_STP stamp run per arm, to get phase times.
- **Run:** the usual round2 A/B protocol (interleaved arms, same replay count as 0519), plus the occupancy check log line.
- **Kill rule:**
  - **Kill** unless bs8 or bs16 is a REAL WIN (ratio ≤ 0.99 outside noise) and no shape is a REAL LOSS worse than +0.5%.
  - **Also kill** if the stamps don't show B-end max earlier, or show phase A end later by more than half the B-end gain.
  - **Pre-registered expectation:** kill (replay central estimate +1.4…+2.6 µs at bs8, +2.5…+3.6 µs at bs16).

Better uses of the same budget, in order:
1. A bs32+ WGS readiness check (ceiling +0.9% MoE), but only if the KB 0415 per-stage-ready analysis is re-read first.
2. The D3 early-combine bound, once a routing-to-finish map exists. It needs an OKC_STP run that stamps per-token last-B time, which T3 can bundle with any other box job.

## Files

- `dev/research/d1_replay_2026-10-29/replay.py`: the model (fit, sim, segs).
- `run.py`: the validation and TG check. It imports from `/tmp/d1`; change the `sys.path` line to this folder to rerun.
- `ceil.py`, `ceil2.py`: the generous variants.
- `output.txt`: the full output.
