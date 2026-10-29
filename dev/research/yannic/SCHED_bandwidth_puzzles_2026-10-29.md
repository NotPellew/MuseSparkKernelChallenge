---
tags: [puzzle, decode_layer, moe_w4a16, bandwidth, scheduling, judgment]
date: 2026-10-29
source: "[[ROOFLINE_np2b]] [[COUNT]] [[decode_layer]] [[moe_w4a16]]"
---
# Where the GPU time goes: four judgment puzzles

These four puzzles are the ones a swarm of models cannot settle by trying things. Each one needs a call: which model
of the hardware to believe, which of two conflicting measurements to trust, or where to draw a stop line. The
plug-in arithmetic behind them went to a separate model race (`model_race_2026-10-29b/`, report
`MODEL_RACE_sched_puzzles_2026-10-29.md`). Every number below is measured; the source file or job is next to it.
`dev/research/tools/sched_puzzles_check.py` recomputes every derived number.

Words used throughout:
- **incr** = how much later the layer ends because of this kernel (end of kernel minus end of previous kernel). That is
  what the score sees. **dur** = how long the kernel itself runs; under PDL kernels overlap, so dur > incr.
- **floor** = the fastest the kernel could possibly run. **lost** = incr − floor.
- **Score gain** of saving s µs on a shape: (w/372)·ln(span/(span − s)), summed over shapes. Weights 46 (sliding) and
  16 (full); spans from ROOFLINE_np2b (job 0235).

<!-- PUZZLES START -->

## H1. Which floor is the real floor for the unpooler (K8) at T ≤ 8?

**Why you, not a swarm:** four floors fit the same kernel and each is "correct" for some model of the memory system.
Choosing one is a judgment about what the hardware does for a 6 MB kernel. A swarm would compute all four and stop.

**Analogy.** A delivery van's top speed is 160 km/h, but a 2 km trip through town never reaches it. Asking "how fast
could this trip be" means asking how fast *short* trips go, not what the speedometer says.

**Given (measured).**

| | d1s / d1f | v1s / v1f | source |
|---|---|---|---|
| bytes read | 6.33 MB | 6.39 MB | ROOFLINE_np2b, job 0235 |
| dur (kernel alone on the timeline) | 5.62 µs | 4.66 / 4.64 µs | same |
| incr (what the score sees) | 3.01 µs | 3.44 / 3.30 µs | same |

- A lone kernel streaming S MB from DRAM reaches 2.45 TB/s at 4 MB, 3.37 at 12.6 MB, 4.45 at ≥ 520 MB (curve, job 0245).
  The nominal peak is 4.8 TB/s.
- 132 CTAs × 16 KB in flight reach only 2.0–2.8 TB/s; ≥ 32 KB per SM reaches 4.2–4.4 (dev/h200_lab/RESULTS.md).
- An older note in the repo says "K8 takes 4.6 µs against a 1.3 µs floor".

Four candidate floors for d1 (6.33 MB), in µs:

$$
\underbrace{\tfrac{6.33}{4.8}=1.32}_{\text{peak}}\quad
\underbrace{\tfrac{6.33}{4.45}=1.42}_{\text{asymptote}}\quad
\underbrace{2.20}_{\text{lone 6 MB curve}}\quad
\underbrace{1.0+1.42=2.42}_{\text{latency + stream}}
$$

**Question.** Which floor should drive the decision "is K8 worth more work", and how much is really at stake? What is
wrong with "4.6 vs 1.3"?

**Hint.** Ask two things of each floor: was this speed ever *observed* for a kernel this small, and is the number
on the other side of the subtraction (dur or incr) the one the score sees?

> [!success]- Answer
> 1. **Subtract from incr, not dur.** Under PDL, K8 starts about 1.7 µs before K7 ends (COUNT.md), so 5.62 µs of dur
>    includes time hidden under K7. The score sees 3.01–3.44 µs.
> 2. **Peak and asymptote are out.** Nothing this small ever reached 4.45 TB/s on this GPU. The curve says a lone
>    4 MB kernel gets 2.45 TB/s and a 12.6 MB one 3.37. The reason is Little's law: with ~1 µs of DRAM latency
>    (implied 0.77–1.08 µs by the 16 KB lab runs), a short kernel spends a fixed ~1 µs filling the pipe before it
>    streams at full rate.
> 3. **Curve vs latency+stream.** Both encode the same fill cost. The latency+stream floor (2.42) assumes nothing
>    overlaps the fill; the curve (2.20) is what a real lone kernel achieved. Under PDL, K8 can already prefetch
>    before K7 ends, so part of the fill can hide. Trust the **measured curve, 2.20–2.22 µs**: it is observed, and it
>    is the more generous of the two honest floors.
>    Interpolation (linear in time): $t(4)=4/2.45=1.633$, $t(12.6)=12.6/3.37=3.739$,
>    $t(6.33)=1.633+\tfrac{6.33-4}{12.6-4}(3.739-1.633)=2.20$.
> 4. **At stake:** lost = 3.01 − 2.20 = **0.81 µs** (d1s, d1f), 3.44 − 2.22 = **1.22** (v1s), 3.30 − 2.22 = **1.08** (v1f).
>    Score gain if all of it were removed: **0.35 %**. Using the asymptote would claim 0.63 %, and "4.6 vs 1.3" would
>    claim 3.3 µs per shape, about 1.2 %: four times too much.

**So what:** 0.8–1.2 µs per T ≤ 8 shape, ≤ 0.35 % in total. Open. "4.6 vs 1.3" is retired: 4.6 is dur and 1.3 is a speed
never seen at 6 MB.

---

## H2. The K7 → K8 handoff: which model of "who gets the SM when" is right?

**Why you, not a swarm:** the fix depends on how K8's CTAs reach SMs while K7 is still finishing. That is a
modelling choice: one calibration fits both shapes, and the wrong model sends every trial towards the wrong knob
(more prefetch stages, bigger CTAs). Trials cost GPU hours; picking the model costs thought.

**Analogy.** A shift change in a factory. The night shift (K7) leaves one worker at a time; each day worker (K8) can
only take a station when someone leaves. Each day worker has a fixed pile of 8 boxes. The last to arrive still has a
full pile, so the shift ends when the latest arrival finishes. Prefetching (unpacking boxes before the night worker
leaves) only helps workers who already have a station.

**Given (measured).**
- MoE (K7) uses all shared memory, so a K8 CTA can only land on an SM after a K7 CTA leaves it. K7 grid = 132 CTAs.
- K8 = 128 CTAs × 8 rows = 48 KB of weights each (config slice8_r192, cand_v2bw4.py). Up to BFP_PDL_N = 2 weight
  stages are issued before `griddepcontrol.wait` at T ≤ 32 (cand_v2bw4.py l.12783).
- nsys (o7splitk/COUNT.md), v2bw4: d1: K8 starts 1.73 µs before K7 ends, ends 2.82 / 2.93 µs after. v1: starts
  1.04 / 1.22 before, ends 3.71 / 3.52 after. stack8b (longer pre-wait streaming) d1: starts 0.93 before, ends 3.82 after.
- Per-SM DRAM share at 4.45 TB/s: 33.7 GB/s, so 48 KB takes 1.46 µs. Latency ~1.0 µs (H1).
- Raising BFP_PDL_N to 4 / 16 **globally** cost −0.84 / −1.66 % because qkv and the boundary kernel slowed down under the
  extra traffic (KB D-RF-PF2, job 0293).

```mermaid
gantt
    title d1, v2bw4 (1 µs drawn as 1 s, t = 0 at K7 start)
    dateFormat x
    axisFormat %S
    section K7 MoE
    132 CTAs working       :k7, 0, 30200
    section K8 unpooler
    first CTAs land (PDL)  :k8a, 28470, 30200
    tail after K7 ends     :crit, k8b, 30200, 33020
```

**Question.** Take the "last worker" model: the latest K8 CTA lands at about K7's end and then needs
latency + 48 KB of streaming + an epilogue. (a) Does that model fit both d1 and v1 with sensible numbers? (b) Would
more pre-wait stages, or 64 bigger CTAs, help? (c) What layout *would* move K8's end earlier, and by about how much?

**Hint.** Calibrate the epilogue from the data instead of guessing it. Then ask what a late-landing CTA does with
its time compared with an early one.

> [!success]- Answer
> **(a) Calibrate.** Static work of the last CTA = 1.0 + 1.46 = 2.46 µs. Epilogue = measured end-after minus 2.46:
> d1 0.36–0.47 µs, v1 1.06–1.25 µs. Positive, below 1.3 µs, and larger at v1 (8 tokens of output, not 1). It fits.
> stack8b fits too: it streamed more before the wait, which helps only CTAs that already landed, and the extra
> traffic slowed K7's tail (overlap fell 1.73 → 0.93), so it ended *later* (3.82).
>
> **(b) No.** Pre-wait stages help early landers, but the end is set by the latest lander, who still holds a full
> 48 KB. 64 CTAs × 96 KB is worse: the last of them needs 1.0 + 2.92 = 3.92 µs after landing; with an average lead of
> about half the overlap, the end lands near 3.4 µs (d1) and 4.4 µs (v1) after K7, against 2.82 and 3.52 today.
>
> **(c) Dynamic row claiming.** Let K8's CTAs take rows from a shared counter instead of owning 8 fixed rows. Early
> landers then stream more, late landers less, and everyone finishes together. If landings are spread evenly over
> the measured overlap, the common finish time after K7's end is
> $$T^\* \approx L + \frac{6.29\ \text{MB}}{132 \cdot 33.7\ \text{GB/s}} - \frac{\text{overlap}}{2}$$
> d1: 1.0 + 1.41 − 0.87 = 1.55, plus epilogue 0.36–0.47 → **1.91–2.02 µs vs 2.82–2.93: about 0.9 µs saved.**
> v1: 1.80–1.89 + 1.06–1.25 → **2.87–3.15 vs 3.52–3.71: about 0.56–0.65 µs saved.** Total ≈ **0.27 %**.
>
> Catches, in order of risk:
> 1. **Granularity.** One 8-row unit = 1.46 µs, as long as the whole tail. Units must be ≤ 2 rows (0.36 µs), or
>    split along K, and sk2 has no cross-CTA reduction today.
> 2. **Claim cost.** A dependent claim is ~0.39 µs (KB D-RF-GFF). It must be issued one unit ahead (claim-one-ahead,
>    the FA3 trick) or it eats the gain.
> 3. **Prefetch depth must change for K8 only.** It only works if early landers may stream all their rows before the
>    wait. 0293 changed N for every kernel and lost; the per-kernel version is untested, and the extra traffic
>    lands during K7's combine (the 28e caveat).
>
> **Note (Grok Bot, 2026-10-29, `GROKBOT_answer_2026-10-29zd_k7_smem_early_release.md`).**
> - At d1 only 4 K7 CTAs have final items. The other 128 exit at the barrier, so all 128 K8 CTAs land in one wave
>   about 1.7 µs before K7 ends. Row claiming has no spread to balance there: d1 ≈ 0. v1 (28 late landers) stands at
>   ~0.4–0.65 µs, about +0.06–0.10 %.
> - Freeing or shrinking K7 smem so K8 co-resides is dead. Smem is freed only at exit, and even a shrunk K7 leaves
>   ≤ 48 regs/thread for K8 (K7 145 regs × 288 threads).
> - The salvage is non-final K7 CTAs arriving at the barrier and exiting without spinning (~5 lines). That is worth
>   0–0.8 µs at d1 only. Add per-CTA K7 exit and K8 land/wait/finish stamps to this probe; no separate job.

**So what:** ~0.9 µs at d1, ~0.6 µs at v1, about +0.27 %. Open, desk-only. First test: per-CTA K8 land/finish
stamps, to check the "latest lander decides" model before building anything.

---

## H3. MoE phase-A spread: noise or structure, and when do two papers disagree?

**Why you, not a swarm:** two KB entries disagree about whether the slow CTAs are predictable. Before any rebalancing,
someone has to decide whether the two measurements are about the same thing, and then which spread model to use.
A swarm would happily tune a rebalancer against the wrong one.

**Analogy.** 132 checkout lanes. If the last lane closes 15 minutes after the median one, is it bad luck, or does
one lane always get the families with full carts? Bad luck you fix by letting lanes share customers; a pattern you
fix by assigning carts differently.

**Given (measured).**
- Phase A per CTA, sliding shapes (ROOFLINE_np2b §4, job 0252): median / spread (max − median), µs:
  d16 40.2 / 4.1, d32 60.2 / 4.4, v16 87.9 / 11.3, v32 114.7 / 15.8.
- Rep-to-rep sd of a CTA's end: 0.3–0.8 µs; the random-spread model uses sd 0.4–0.9 µs (KB M-HOLES-BCUT, decode 0415).
- **29c / M-TAIL-RULING** (standalone c1b, bs32, job 0353): the slowest CTA is predictable from the split position (90 %).
- **M-HOLES-BCUT** (decode build, job 0415): geometry explains only R² 0.03–0.22 of B-end variance; at T256, 40–56 % of
  the B variance comes from when the CTA's A phase ended; a static rebalance is worth ≤ 0.5 µs.
- The KB notes the builds differ: the decode build orders work-groups by expert, standalone c1b puts fat chunks first.
- Dynamic tail tickets were measured: T = 32 went 104.1 → 118.9 µs (+14 %, KB D-DYNTAIL, job 0471).
- One dependent claim ≈ 0.39 µs (KB D-RF-GFF). Board lever "spread removed" ≈ ×1.011 (holes/bound.py, box 0564).

**Question.** (a) Is the v16/v32 spread mostly random? (b) Do 29c and BCUT contradict each other? (c) If you used
work stealing, with chunk size c and an unhidden claim cost h, how small could the overhead get, and what does that
say about the 0471 result?

**Hint.** For (a) you need the expected spread of 132 *random* lanes; for (c) write overhead as "number of claims ×
cost + one chunk of tail" and minimise.

> [!success]- Answer
> **(a) Mostly structure.** The expected max of 132 independent normals is 2.61 σ above the mean, so pure noise gives
> 2.61 × 0.4–0.9 = 1.0–2.3 µs. v16 measures 11.3 (4.8× the noisy end), v32 15.8 (6.7×). At d16/d32 the ratio is only
> 1.7–1.9, so there the spread is close to noise. The big spread is a verify-shape property.
>
> **(b) No contradiction; different questions.** 29c asks "can you predict the slowest CTA from its split position"
> in a build that puts fat chunks first: yes. BCUT asks "does geometry explain B-end variance in the decode build,
> which orders by expert": barely, because there the variance is inherited from A. Both can be true. What you may
> *not* do is carry the 90 % number into the decode build.
>
> **(c) Square-root rule.** Overhead(c) = (W/c)·h + c, minimum at $c^\*=\sqrt{W h}$, value $2\sqrt{W h}$.
> v16: $\sqrt{87.9 \times 0.39} = 5.9$ µs chunks, overhead 11.7 µs. That equals the whole spread being removed (11.3),
> so **naive stealing gains nothing**, which matches 0471 losing 14 %. Stealing only wins if the claim cost is
> hidden (claim one ahead), which turns the cost into ~c alone. Even then the ceiling is the board's spread lever,
> ≈ ×1.011, and the sliding-only upper bound (spread minus noise, v16 + v32) is ≈ 1.1 %.

**So what:** ≤ ~1 % ceiling, only with hidden claims and only at T ≥ 128. Open, but first build-specific: measure
whether decode-build A-end order is stable across reps before touching the scheduler.

---

## H4. A stop rule for small T ≤ 8 wins

**Why you, not a swarm:** a swarm will happily report "+0.2 %, faster!" forever. Deciding what counts as real, and
which ideas are allowed to queue for a submit, is a policy call about noise, cost of a GPU run and stacking.

**Analogy.** A bathroom scale that wobbles ±0.3 kg. Losing 100 g is real but invisible on it. You need either a
bigger change or many weigh-ins, and you should not buy new clothes (submit) until the change clears 1 kg.

**Given (measured).**
- The four T ≤ 8 shapes (d1s, d1f, v1s, v1f) carry 124/372 = 1/3 of the score weight; spans 83.3 / 89.0 / 104.7 / 105.3 µs.
- Shared A/A noise on the decode score: ±0.26 % (job 0375). Submit rule: the CI low end must clear +1 % vs v2bw4
  (GROKBOT 29zb).
- K8's whole incr at T ≤ 8 is 3.0–3.4 µs (H1). H2's best K8 idea saves ~0.6–0.9 µs.

**Question.** Write a stop rule for any idea that only speeds up the T ≤ 8 shapes: (a) the µs it must save on each of
the four shapes to be *visible* in one A/B; (b) to clear the submit bar alone; (c) what to do with a K8-only idea.

**Hint.** Turn the two % thresholds into µs with the score formula, then compare them with the most K8 could ever give.

> [!success]- Answer
> Solve $\sum_{T\le8} \tfrac{w}{372}\ln\tfrac{\text{span}}{\text{span}-s} = p$ for equal s:
> - 0.26 % (A/A) → **s ≈ 0.73 µs** per shape. Visible with margin (2 × A/A, 0.52 %) → **≈ 1.45 µs**.
> - 1 % (submit) → **s ≈ 2.77 µs** per shape.
>
> Rule:
> 1. Below 0.7 µs per shape: do not run a dedicated A/B; it cannot be seen. Only measure it as part of a stack.
> 2. 0.7–1.5 µs: one A/B is suggestive, not proof. Repeat, or measure with per-kernel stamps instead of the score.
> 3. A T ≤ 8-only idea needs ~2.8 µs per shape to pass the submit bar alone. K8's *entire* incr is 3.0–3.4 µs, and
>    the realistic prize is 0.6–0.9 µs. **No K8-only change can ever clear 1 % alone. K8 work is stacking-only:**
>    build it, verify it with stamps, park it, and submit it with something big.

**So what:** this closes the "should we submit the K8 fix" question before it is asked: no, not alone. Closed as a
policy.

<!-- PUZZLES END -->

## Dropped from this set (they went to the swarm race)
- K8 roofline sweep over T = 1..8 (plug-in; the judgment part is H1).
- qkv waves and tail (96 CTAs = 0.73 waves; closed by 0395 / 0414: 132 CTAs saved 0.18 µs of a predicted 2.7).
- Overlap max-vs-sum arithmetic and plain Little's-law bytes in flight.
- K8 early start under PDL as pure arithmetic.
- L2 reuse (measured small: o 3.87 → 3.63 µs with its whole stream in L2).
- Score-formula arithmetic (the policy part is H4).
