# Tie-break, MoE part (b): barrier-free MoE (Opus #1, 2026-10-29, desk / CPU only, no box)

Inputs:
- the race: BRIEF_kernellab_2026-10-29.md, design_kimi.md §5 / §7 / §8, design_grok.md §3.3 / §5,
  idle_budget_sonnet.md, prior_art_gemini.md items 3 / 5;
- KernelLab's GROKBOT_answer_2026-10-29ze_moe_redesign_study.md;
- my lane's measured history (dev/kb/moe_w4a16.md, problems/moe_w4a16/{fixedcost,unitready,holes}/HANDOFF.md).

New CPU evidence written for this note: `opus_singleowner_sim.py` (this directory).
Labels: **MEASURED** (job given), **DERIVED** (arithmetic on MEASURED inputs, script given), **ESTIMATE**, **CLAIMED**
(a model's statement I could not check).

## Verdicts

1. **Kimi's (b) is mostly the measured losses under new names.** Of its six mechanisms:
   - two already exist in c1b / decode;
   - two are killed by KB rows;
   - single-owner B is killed by a new CPU replay (+0.2..+12.7 us later B end);
   - only the dynamic A-priority queue is untested, and its nearest relatives lost (TG at bs8/16, the coarse ticket).
2. **A barrier-free MoE can remove ~0..0.5 us per shape realistically and 1..3 us at best.** That is **2.1261 realistic /
   2.1480 best** (+0.15 % / +1.18 %) vs Kimi's 2.1392 / 2.1705.
3. **First probe:** Grok's TINY same-CTA pipeline is the better first probe (narrow, a separate build, d1 only), with a
   desk + compile gate before any box. Kimi's M1 does not isolate its one untested piece and should not be built as specified.
4. **The decode leaders' gap is more plausibly in the MoE interior than in the boundaries, but in its feed rate, not its
   barrier.** The standalone MoE board has no kernel boundaries and still shows the leaders x1.11-1.16 ahead.

## Q1. Kimi's (b), mechanism by mechanism

| Kimi mechanism (§5) | what we have / measured | KB row(s) | verdict |
|---|---|---|---|
| WGS `doneAs[job][slab]` per 256-col slab; B stage waits per slab, not per grid | **already in c1b and decode**: per-(job, stage) doneAs; B's x producer waits per stage; the weight producer runs ahead "by the whole ring even while x waits" (source, c1b wproducer comment). Re-analysis of decode 0415: starting every CTA's B at its own A end would save only 0.5 / 1.3 us (T32), 2.5 / 1.2 (T128), 0.5 / 0.2 (T256) = 0.1-1.8 % | unitready DESIGN §1, M-UNITREADY-TG note, M-TAIL-RULING | exists; ceiling measured small |
| small builds publish per unit instead of at the CTA's whole phase-A end | a skinny B unit needs its job's WHOLE K (4096) of inter, and A ranges are contiguous per CTA. Per-unit (or per-256-col) publication cannot make a B unit ready before its owners finish A | M-CHUNK **REAL LOSS 1.0135** (bs1 +6.4 %, bs8 +2.4 %); unitready DESIGN §1 | **killed** |
| A tickets ordered "early B slab first", dynamic A-priority claiming, no fixed G0 / G1 | in skinny builds this means job-major A order, i.e. TG with J groups instead of 2. TG measured: bs1 0.9672 WIN, **bs8 1.0176 / bs16 1.0216 REAL LOSS**, phase A +2 us at bs16 (0518 / 0519). The A-stream loses more than the earlier B start buys above bs1. Dynamic tickets: the coarse-ticket tail lost ~14 % (M-TAIL-RULING) | M-UNITREADY-TG, M-TAIL-RULING, M-PUSH-C1 (TG kept at TINY only) | **untested in its dynamic form; every measured relative lost above bs1** |
| one CTA owns a whole B unit and accumulates all 16 K stages in registers (no stream-K split, no fixup) | skinny builds: **already the case** (a B unit = 16 output rows x whole K, warps split K, smem reduce). WGS: a unit is 16 stages of 1.1-2.0 us = **18-33 us** (fit below). CPU replay with MEASURED A ends, fitted stage costs, LPT order, free readiness and zero claim cost: the B end comes **+8.6 / +12.7 us later at T=32, +9.3 / +10.1 at T=128, +0.2 / +1.2 at T=256** than today's measured stream-K | M-TAIL-RULING (29c: units are split for balance), M-HOLES-BCUT (the residual spread is not geometry); **DERIVED** `opus_singleowner_sim.py` | **killed** (granularity) |
| B weight producer TMA-fills its ring ahead of the readiness wait (W2 streams while late A finishes) | WGS: already (weights ahead by the ring). Skinny: the ring flows A -> B continuously; a **deeper** ring to stream more W2 into the bubble made every T <= 16 shape slower. Earlier weight issue at WGS was NOISE: the start is x-gated | M-RINGNS **REJECTED** (-0.56 / -1.16 % weighted), M-FC-EG NOISE, M-B256-ES NOISE | exists; "more of it" measured negative |
| token-ready counters + free CTAs claim (token, column-segment) final tickets, no grid barrier | = L1b with a ready queue. Pure last-arriver = M-FZ concentration (11-52 combines on one CTA). The queue variant gains ~0.2 us at T32 / 128 and 1.5-2.7 at T256 (most rows complete only with the last B units). The per-round final cost is not the lever: FFPI NOISE. In decode the final is already **hidden** behind the unpooler's early start: K8 starts 0.9-1.7 us before K7 ends at T <= 8 and **4.7-4.8 us** before at T=32 | M-FC-L1B (MODELED), M-FZ, M-ZGC **REJECTED**, M-HOLES-FFPI NOISE, D-L1-O7SPLITK (MEASURED nsys) | **killed** at T <= 32; <= +0.25 % at T >= 128 |

Two factual corrections to design_kimi.md:
- "T=1 has fewer A units than CTAs" is **wrong** (source). A skinny job has 512 A units, so ~3 jobs at T=1 give
  ~1,300-1,500 A units, about 10-12 per CTA.
- The "3-4.5 us A -> B DRAM-idle bubble" (np2b PM) is not idle DRAM that a fill can use: M-RINGNS filled it and lost.
  - The current c1b stamps (0564, judge seeds) give a median A -> B gap of **2.5 / 3.8 / 3.1 us** at bs1 / 8 / 16
    (TG already at bs1).
  - At WGS it is **1.1-1.6 us**, where stages already overlap A and B across CTAs.

Kimi's claimed difference from M-CHUNK is real only for the dynamic queue. The per-slab flags, the per-unit publication and
the B ring are M-CHUNK / TG / RINGNS ground. Its single-owner B is new and loses on paper (above).

## Q2. Where the MoE's in-kernel time goes, and what a barrier-free design can remove

**Standalone c1b** (MEASURED box 0564, judge seeds, DBG stamps; us from the first CTA start):

| bs (build) | start -> 1st MMA | phase A (1st MMA -> median A done) | A->B gap (median) | phase B (median) | B spread (max - med) | barrier | final (max) | span |
|---|---|---|---|---|---|---|---|---|
| 1 (TINY) | 4.0 | 17.1 | 2.5 | 8.3 | 1.2 | 1.06 | 0.64 | 34.8 |
| 8 (TINY2) | 3.9 | 24.1 | 3.8 | 11.6 | 2.7 | 1.01 | 0.88 | 48.0 |
| 16 (MID) | 4.4 | 71.2 | 3.1 | 35.5 | 3.0 | 0.96 | 0.96 | 119.1 |
| 32 (WGS) | 9.9 | 70.2 | 1.1 | 32.8 | 4.4 | 0.86 | 4.03 | 123.5 |
| 128 (WGS) | 10.9 | 105.9 | 1.3 | 47.3 | 6.2 | 0.83 | 3.87 | 176.3 |
| 256 (WGS) | 13.1 | 125.0 | 1.6 | 62.2 | 5.2 | 0.83 | 7.58 | 215.6 |

**Decode MoE** (MEASURED 0252, DBG, np2b-era; `dev/research/moe_phase_table.csv`):
- T=1: route 2.3, W13 14.9, W2 + bubble 9.6, tail 1.0 (B spread 0.2), combine 2.1-2.2.
- T=8: route 2.4, W13 23-27, W2 + bubble 15-17, tail 1.7 (B spread 0.65), combine 0.9-1.3.
- T=16: route 2.9, W13 40-48, W2 + bubble 24-27, tail 3.3-3.6, combine 0.9-1.0.
- T=32: route + gather 4.2, W13 51-60, W2 + bubble 25-30, tail 3.4-3.9, combine 5.3-5.4.
- T=128: route + gather 5.8, W13 87-88, W2 + bubble 42-43, tail 5.3-7.3, combine 4.9-5.0.
- T=256: route + gather 7.6, W13 109-115, W2 + bubble 53-57, tail 5.7-6.9, combine 7.9-8.1.
- Above all of it: the W13 / W2 **stream rates**, 3.47-3.90 / 2.94-3.5 TB/s (29u), vs a 4.07-4.45 ceiling.

What a barrier-free design can touch, element by element (ESTIMATE, each on its cited evidence):
- **A -> B gap at T <= 16 (2.5-3.8 us).** The whole-K dependency stays. Only job-major ordering can move it, and that
  lost above bs1 (TG). At T=1, TG already took its share. Realistic 0..0.5, best ~1.5 (the fsk loads-only kernel streamed
  9-11 us faster before its combine gave it back, M-FSK).
- **A -> B at WGS (1.1-1.6).** Readiness already exists; the measured ceiling is 0.5-2.5 us (0415).
- **B spread (1.2-6.2).** Not removable statically (M-HOLES-BCUT). Dynamic single-owner makes it worse (sim). The fluid
  bound is 2.9-6.5 us (sim), and no design reaches it.
- **Barrier (0.8-1.06).**
  - Removable standalone.
  - In decode, partly paid back: K8 loses its overlap with S5 (D-L1-O7SPLITK: net ~+0.5 us at T <= 8).
  - At T=32 the whole MoE tail is already overlapped by K8 (4.7-4.8 us).
- **Final (0.64-7.6).** Hidden in decode at T <= 32. At T >= 128 the queue variant is worth 0.2 (T128) to 1.5-2.7 (T256).

Per-shape decode savings, us (sliding = full):

| | d1 | d16 | d32 | v1 (T=8) | v16 (T=128) | v32 (T=256) | decode score |
|---|---|---|---|---|---|---|---|
| **Opus realistic** | 0.5 | 0 | 0 | 0 | 0.3 | 0.5 | **2.1261 (+0.15 %)** |
| **Opus best** | 2.0 | 1.5 | 1.0 | 1.5 | 2.0 | 3.0 | **2.1480 (+1.18 %)** |
| Kimi realistic / best (§7) | 2 / 4.5 | .5 / 3 | .5 / 2 | 1 / 3 | .5 / 2 | 1 / 3 | 2.1392 / 2.1705 |
| reference: 1 us on every shape | | | | | | | 2.1371 (+0.67 %) |

Scores use the exact model of IDLE:37 / design_kimi §7 (L = 46 t_s + 16 t_f, judge base times, geomean of six loads).
Kimi's realistic column is above my best at T=1 (2 vs 2.0): it counts the 3-4.5 us bubble as fillable and the final as
exposed. RINGNS and the K8 overlap say neither holds.

## Q3. First probe: Grok's TINY same-CTA W2 pipeline vs Kimi's dynamic scheduler

**What Grok's residue really is.** Each CTA computes a chunk of a job's intermediate columns, then multiplies W2's matching
K-slice into a 4096-wide fp32 partial y, and the combine sums the partials. That is **fsk-in-kernel**: split-K over inter
with fp32 partials. The right prior is **M-FSK** (r21b / r21c, not M-CHUNK / M-RINGNS):
- fsk's loads-only kernel streamed **9-11 us faster** than the board;
- its consumer cost **+6.6-12.3 us** and its combine **+6.3-11.2 us**;
- the post-expert RMS norm needs the summed y before scaling, so the combine stays 2-pass (WGS's 2-pass final measures
  2.5-3 us per round vs TINY's 0.64 us single pass today).

The residue is still the better *first* probe:
- one separately compiled build;
- d1 only;
- no WGS codegen risk;
- its kill rule is cheap.

Kimi's scheduler as specified should not be built. Its WGS core (single-owner B) is DERIVED-negative, and its skinny core
repeats TG / M-CHUNK.

**Exact go / no-go for the TINY probe** (local compile only, dev/tools/nvcc13, one compile at a time):
1. **Desk gate (chunk geometry), before writing code.**
   - With W inter columns per chunk and E distinct experts at T=1 (judge mean 2.56, KernelLab ze §1):
     - **balance:** E x 4096 / W >= 132 chunks, so W <= 79 -> W = 64 (164 chunks, 1.24 per CTA);
     - **combine traffic:** chunks x 16 KB of fp32 partials per token <= 2 MB, i.e. ~2.6 MB at W = 64.
   - **GO** only if one W meets both (W = 64 is borderline). **NO-GO** if the partial traffic exceeds 3 MB.
2. **Register gate.**
   - Today's TINY build serves M <= 4: a 4096-wide fp32 accumulator per token at 256 threads is 16 regs per token, so 64 at
     M = 4.
   - TINY is at 142 regs with 9 warps; 3 warps on one SM sub-partition cap it at 168. 142 + 64 = 206 > 168 is a
     **NO-GO** for the existing build.
   - So the probe needs a new **M == 1-only build** (decode T=1, standalone bs1).
   - **GO:** regs <= 160, 0 spills, stack 0, war <= TINY's (2); TINY2 / MID / WGS / fallback SASS byte-identical; any
     MBAR / FENCE delta explained.
3. **Box (only after KernelLab review).**
   - **GO:** d1 MoE incr <= base - 1.5 us, the phase-A W13 rate within -2 % of base (Grok's own falsifier: W2 issue
     sharing the TMA unit), and the final <= base + 0.8 us.
   - **NO-GO:** MoE incr > base - 0.5 us, or a phase-A slowdown > 3 %.
4. **Value if it passes:** +0.11 % realistic / +0.44 % best (DERIVED from 0.5 / 2.0 us on both d1 shapes).

**Does M1 test the right thing? No.** M1 = one-slab readiness + single-owner B + A-priority queue. It bundles:
- one mechanism that already exists (slab readiness at WGS; meaningless in skinny builds, where a B unit needs the whole K);
- one that the CPU replay already shows losing (single-owner B: +8.6..+12.7 us at T=32, +9.3..+10.1 at T=128);
- the only untested piece, the dynamic A-priority queue.

The cheap falsifiers for that piece are free:
- **T <= 16:** re-read TG's 0518 phase stamps at bs8 / 16 (as KernelLab ze §4B also proposes). If job-major ordering
  costs phase A more than it moves the B start, which TG measured as +2 us of A at bs16 against an earlier B, the dynamic
  form inherits the loss plus the claim atomics (~0.3-0.5 us per L2 round trip).
- **T >= 32:** extend `opus_singleowner_sim.py` to stream-K-sized pieces with a dynamic tail. Its ceiling is the fluid
  bound (2.9-6.5 us), so it only matters if a design can find the non-geometric cause of the spread (MP5 / bcut: still unknown).

## Q4. Is the decode leaders' gap in the MoE interior or the boundaries?

**More plausibly the MoE interior, specifically its feed rate.**
- **The standalone MoE board has no kernel boundaries.** Yet the MoE leaders sit at 2.58-2.69x vs our 2.3226x (29e,
  484c9891): a x1.11-1.16 better MoE kernel exists on the identical problem.
- **Size of that in decode:** moe_fused is 45.7 % of decode GPU time on the judge (profile 95fec000). An x1.11-1.16
  interior is -4.5..-6.3 % of decode time, roughly +5..7 % of the ~15 % decode gap (ESTIMATE, unweighted).
- **Inside the MoE, the barrier-shaped holes are small:**
  - corrected upper bound x1.05 (M-HOLES-BOUND, KernelLab confirmed);
  - barrier-free realistic +0.15 % decode (this note).
- **The feed is the large lever:**
  - W13 3.47-3.90 / W2 2.94-3.5 TB/s;
  - touched-expert TMA feed MEASURED 3.84-4.05 vs LDG 3.17-3.55 TB/s (R-FEED);
  - ceiling 4.42-4.45;
  - KernelLab ze §0: "the only lever large enough to reach the leader (x1.08-1.09, MODELED)".
- **Boundaries are real but yield little per edge:**
  - tier 1 is 10-29 us per shape (Sonnet);
  - every measured fold except O1 lost (F1 / F2, B2FOLD, np2rr v1);
  - O1 realized 2.2-2.6 us at T <= 8;
  - the L1 and T=32 desk counts found the work hidden or moved, not removed.

Recommendation for the MoE side of any partition: keep the phase barrier, and spend the probe on the feed (ze §5.2's
four-arm stream decomposition), not on barrier-free scheduling.

## Evidence index

- **Stamps:** problems/moe_w4a16/holes/results/stx_c1b_0564.log (0564); dev/research/moe_phase_table.csv (0252);
  decode 0415 per-CTA records problems/decode_layer/moegap/results/phase_exact.json + exact_{i}.pt.
- **CPU replay (this note):** dev/research/megakernel/opus_singleowner_sim.py.
  - Fitted us per B stage by n-tiles (MEASURED fit, residual sd 1.0-2.6 us per CTA): T32 1.33-1.42, T128 1.17-1.68,
    T256 1.14-2.04.
- **KB rows (dev/kb/moe_w4a16.md):**
  - readiness / ordering: M-UNITREADY-TG, M-CHUNK, M-RINGNS, M-FC-EG, M-B256-ES;
  - combine / final: M-FC-L1B, M-FZ, M-ZGC, M-FSK, M-FC-FINSS0, M-HOLES-FFPI;
  - tail / spread and bounds: M-TAIL-RULING, M-HOLES-BCUT(-C1B), M-HOLES-BOUND.
- **Decode KB:** D-L1-O7SPLITK, D-T32-ROUTE-DESK.
- **Not verified (CLAIMED):** MonoMoE / FlashDMoE numbers (prior_art_gemini items 3 / 5). KernelLab ze §3 reports MonoMoE
  at 21-58 % of H200 peak bandwidth at B 1-8 (below our 3.5-3.9 TB/s), and its atomicAdd-into-output combine is
  incompatible with our per-pair post-expert RMS norm.
