# Four judgment puzzles: where GPU time goes in one H200 decoder layer

Context: one decoder layer of a model runs as a chain of GPU kernels on an NVIDIA H200 (132 SMs, 50 MB L2, DRAM
nominal 4.8 TB/s). The score is a weighted sum over 12 shapes; saving s µs on a shape gives
(w/372)·ln(span/(span − s)) of score, w = 46 (sliding) or 16 (full). Spans (µs): d1s 83.3, d1f 89.0, v1s 104.7,
v1f 105.3, v16s 252.1, v32s 322.6. "d1" = decode with 1 token, "v1" = verify step with 8 tokens, v16 = 128 tokens,
v32 = 256 tokens. Kernels overlap under programmatic dependent launch (PDL).

Words: **incr** = how much later the layer ends because of this kernel (end of kernel minus end of previous kernel);
**dur** = the kernel's own run time (dur > incr under PDL); **floor** = the fastest the kernel could run;
**lost** = incr − floor.

Every number below is measured on the real GPU; the source job is named. There is no single plug-in answer: each
puzzle asks you to choose a model of the hardware, reconcile conflicting measurements, or set a decision rule, and
to justify the choice. Answer H1 to H4 in order, under `## H1` ... `## H4`. For each: state your choice or rule
first, then the reasoning and the numbers it rests on, then what measurement would prove you wrong.
## H1. Which floor is the real floor for the unpooler (K8) at T ≤ 8?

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

---

## H2. The K7 → K8 handoff: which model of "who gets the SM when" is right?

**Analogy.** A shift change in a factory. The night shift (K7) leaves one worker at a time; each day worker (K8) can
only take a station when someone leaves. Each day worker has a fixed pile of 8 boxes. Workers who already have a station may start
unpacking boxes before the night worker formally hands over.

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

---

## H3. MoE phase-A spread: noise or structure, and when do two papers disagree?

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

---

## H4. A stop rule for small T ≤ 8 wins

**Analogy.** A bathroom scale that wobbles ±0.3 kg. Losing 100 g is real but invisible on it. You decide when to
believe the scale and when to buy new clothes (submit).

**Given (measured).**
- The four T ≤ 8 shapes (d1s, d1f, v1s, v1f) carry 124/372 = 1/3 of the score weight; spans 83.3 / 89.0 / 104.7 / 105.3 µs.
- Shared A/A noise on the decode score: ±0.26 % (job 0375). Submit rule: the CI low end must clear +1 % vs v2bw4
  (GROKBOT 29zb).
- K8's whole incr at T ≤ 8 is 3.0–3.4 µs (H1). Use your own H2 answer for what a K8 idea could save.

**Question.** Write a stop rule for any idea that only speeds up the T ≤ 8 shapes: (a) the µs it must save on each of
the four shapes to be *visible* in one A/B; (b) to clear the submit bar alone; (c) what to do with a K8-only idea.
