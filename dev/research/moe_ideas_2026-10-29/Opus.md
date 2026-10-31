# MoE at bs1 / 8 / 16: have we overfused? (Opus study, 2026-10-29 ~20:15-21:20 UTC)

Independent study. I did not read the other session's file, KernelLab's zx / zz / zza answers, structural_gap, d1_replay or
the mailbox (a broad grep once printed a few mailbox header lines; I did not use them). Desk + CPU + local only: no box,
no okc. Scratch: `dev/research/moe_ideas_2026-10-29/opus_scratch/`.

Labels: **MEASURED** (result file), **DERIVED** (my arithmetic or CPU replay on MEASURED data), **ESTIMATE** (judgement).
All box numbers are at 1830 MHz, read-only flush, the judge seeds (J = 3 / 5 / 15 jobs at bs1 / 8 / 16), unless noted.

## Summary (also sent to the orchestrator)

1. **Not overfused.** A two-kernel split (A | B via PDL) replays **+2.1…+3.0 µs slower at bs1** and **+1.0…+1.8 µs at bs8 / bs16**
   (DERIVED, split.py). The PDL edge saves only 0.26 µs over an in-kernel flag. It also loses the B units already in the ring at
   the A end and TG's mid-A readiness. The last 3-launch MoE was 8-9 µs slower at bs1 / bs8.
2. **Ledger, c1b minus a pure stream of the same bytes = 6.6 / 10.5 / 16.8 µs.** Of that:
   - the consumer cadence (per-unit math, not the feed) is 2.5 / 3.7 / 9.7 µs;
   - the A→B boundary is 0.9 / 2.4 / 3.0;
   - the end (tail, spread, barrier, final) is 2.1 / 3.5 / 2.2;
   - the prologue is 1.1 / 1.0 / 1.8.
3. **The consumer is stall-bound, not pipe-bound.** ncu issue-active is 52 % (busiest sub-partition 61 %) at bs16 (MEASURED).
   SASS gives ~1,064 issue slots and ~1,040 ALU-pipe cycles per unit per sub-partition, against ~2,100 cycles per unit (DERIVED).
4. **Idea 1 (rank 1, cheapest):** 16 compute warps in the skinny builds, plus a skinny-only smem budget.
   - MEASURED locally: 96 / 96 / 95 regs, 0 spills, war ≤ c1b; sm_120 check 30/30 OK.
   - Saved µs, decode-like bs1 / 8 / 16: best 2.2 / 2.9 / 5.5, realistic 0.9 / 1.2 / 2.2. Decode +0.62 % realistic, +1.54 % best.
   - It can also lose (up to +3…+7 µs at bs16).
   - Falsifier: an NW=16 stamp arm in round2/stp_run.py, about 10 box minutes.
5. **Idea 2 (rank 2, biggest structural):** staged job switches, then a dynamic stream-K-style B tail, then TG in TINY2 / MID.
   - Gate 0 (DERIVED): 1.8-2.0 / 3.6-4.0 / 4.0-4.3 µs fluid bound; realistic 1.1 / 2.2 / 2.5. Decode +0.87 % realistic, +1.54 % best.
   - Build: 3-4.5 days. Falsifier: a TG-at-bs8/16 stamp arm (existing OKC_UR code), then a replay, about 5 minutes.
6. **Idea 3:** a paired-unit consumer (more ILP per warp, one barrier per two units).
   - It is Idea 1's fallback if NW=16's sync costs eat the gain. Decode +0.46 % realistic.
7. **Why TG lost at bs8 / 16 (DERIVED):** a job switch costs +0.3…+0.9 µs (MEASURED) and TG adds about one per phase.
   - With switches staged in smem (~0.1-0.15 µs), TG would net +1.2-1.5 µs.
8. **Rejected:** route / gather as its own launch, a separate final kernel, a barrier-free end, Kimi's K1, a deeper expert lag,
   a static total-balance alone, a row-split consumer, two CTAs per SM. Numbers in section 4.

## 1. Time ledger (where bs1 / 8 / 16 time goes)

Source: the round-2 stamp probe, box 0640 (`h200/results/round2_opus1/stp_h200_p{1,2}.json` for the event medians and
`stp_cta_h200_p{1,2}.npz` for per-CTA stamps, 2 processes × 150 replays). Reduced by `opus_scratch/ledger2.py` (DERIVED;
the stamp cost of 0.043-0.063 µs per unit is removed from the cadence).

### 1.1 Totals (µs, event time per graph replay)

| | bs1 | bs8 | bs16 | label |
|---|---|---|---|---|
| c1b V1n | 31.18 | 47.06 | 115.50 | MEASURED |
| no-math V2f | 30.58 | 45.18 | 108.14 | MEASURED |
| pure stream V3 (c1b's unit lists) | 24.56 | 36.56 | 98.74 | MEASURED |
| fixed, outside the kernel (event − last CTA exit), c1b / V3 | 3.78 / 3.70 | 3.80 / 3.84 | 3.95 / 3.70 | DERIVED |
| **c1b − V3** | **6.62** | **10.50** | **16.76** | DERIVED |

### 1.2 The c1b − V3 gap in four groups (µs)

| group | bs1 | bs8 | bs16 | what it is (DERIVED from the per-CTA stamps) |
|---|---|---|---|---|
| prologue | 1.10 | 0.98 | 1.79 | first weight landed 3.33 / 3.33 / 3.84 µs vs V3's 2.30. The cold top-k load comes first; MID's per-expert split count adds +0.5 |
| **consumer cadence** | 2.54 | 3.69 | **9.71** | A: 1.147 / 1.172 / 1.144 µs per unit vs V3's 1.047 / 1.070 / 1.061; B: 1.185 / 1.122 / 1.173 vs 0.90-1.0 |
| A→B boundary | 0.90 | 2.41 | 2.97 | A tail 1.02, plus own A done → first B landed 0.77 / 2.30 / 2.94 (readiness spin 0.87 / 2.05 / 2.22), minus one stream step |
| end | 2.08 | 3.45 | 2.18 | B tail 1.18 / 1.28 / 1.28 + B-end spread 0.96 / 2.30 / 2.56 + arrive 0.58 / 0.51 / 0.51 + barrier 0.64 / 0.64 / 0.77 + final 0.51 / 0.77 / 0.64, minus V3's own end spread 1.79 / 2.05 / 3.58 |

- **Idle SM time (DERIVED).** The median CTA idles 0.87 / 2.05 / 2.22 µs at its B-entry spin. It idles another 1.28 / 2.62 / 3.07 µs
  waiting at the barrier for the slowest CTA. That is 7.6 / 10.5 / 4.6 % of its in-kernel time.
- **Variance (DERIVED, spread.py).** The per-CTA A / B end variance is about half systematic and half random at bs16:
  - B done: sd 0.59-0.61 µs systematic, 0.69-0.76 random;
  - the systematic part tracks unit counts. Per-phase muldiv gives 12 CTAs 89 units against a mean of 87.3.
- **The consumer is stall-bound.**
  - The weight-wait fraction is 0.065-0.077 (MEASURED, M-R2-STAMP).
  - ncu, MEASURED: `smsp__issue_active` / `smsp__cycles_active` = 96.8k / 185.3k = **52 %** at bs16, busiest SMSP 113.0k (61 %);
    bs8 49 % / 57 % (`round2b_opus1/ncu_idx1.csv`, `ncu_idx3.csv`).
  - SASS per unit per warp (MEASURED, judge nvcc 13.0, PRMTSC build, `loopmix.py`): 530-534 instructions = 32 HMMA,
    257-263 ALU-pipe (LOP3 / SHF / PRMT), 78-84 IMAD, 140 FP (HMUL2 / FADD), 9 LDS.
  - Per SMSP per unit (DERIVED) that is 1,064 issue slots and ~1,040 ALU-pipe cycles (16-lane pipe) against ~2,100 cycles per
    unit. Neither the issue port nor the ALU pipe is near full; latency or sync stalls set the pace.
  - Helper-heavy (+240 ALU per unit on SMSP 0) cost only +0.006 µs per unit (MEASURED, M-R2B-K1L), which agrees.
- **Judge vs box routing.**
  - Judge-like routing has **J = 2.52 / 8.43 / 12.14** jobs on average (DERIVED, `sim_j.py`: 400 seeds of
    reference.generate_input with MID's 8-token split). The box seeds have 3 / 5 / 15.
  - So at the judge, per-unit pieces scale with units per CTA: 14.6 / 49 / 71 vs the box's 17.5 / 29 / 87. Per-phase pieces stay.
  - Decode's MoE (49.8 µs at T8, 73.4 at T16, MEASURED stack8b spans, NEXT_LEVERS.md) sits near J ≈ 5 and J ≈ 9-10.

**Score formulas used below.**
- Decode Δ% ≈ 0.217·s1 + 0.164·s8 + 0.108·s16, with s = µs saved per MoE call at T = 1 / 8 / 16. These are sliding + full
  weights from `problems/decode_layer/stack/NEXT_LEVERS.md:13-17` (MEASURED spans, DERIVED weights).
- MoE Δ% ≈ 100/6 · (s1/25.08 + s8/66.24 + s16/96.59), from c1b's judge times
  (`problems/moe_w4a16/unitready/profiles/cand_push_c1b.484c98915dbc4045.txt:13-18`).

## 2. Ranked ideas

### Idea 1: two more compute warps per sub-partition (NW = 16 in TINY / TINY2 / MID + a skinny-only smem budget)

- **Mechanism.** Same units, ring, WSB barrier, helper, TG, final.
  - The 8 → 16 compute warps each take half the K-slice per unit (NCH 8 → 4). Each sub-partition then runs 4 compute warps
    instead of 2.
  - Issue work per SMSP per unit rises 10 % (1,064 → 1,172 slots, MEASURED SASS 291-295 instructions per warp per unit). The
    hardware then interleaves 4 independent instruction streams.
  - If issue use rises from ~50 % to ≥ 60 %, the consumer gets faster than the 1.05-1.07 µs-per-unit stream and the CTA becomes
    feed-bound. That attacks the largest ledger group (consumer cadence).
- **Enabling fix (host only, 3 lines).** The skinny builds reserve the never-used fat ring: smem = Smem + max(skinny ring
  108 KB, fat 175.6 KB) = 215,808 B (MEASURED ncu `launch__shared_mem_per_block`).
  - With NW = 16 the partials buffer doubles (+16 KB), giving ~231 KB, above the 227 KB limit (DERIVED).
  - Locally the cooperative launch failed with "too many blocks" until I reserved only the skinny ring when
    `OKC_TINY && OKC_WS` (ESTIMATE ~161 KB on the H200).
- **MEASURED locally** (`opus_scratch/c1b_nw16.py` 4625a050, `preflight_nw16.log`, `local_check_nw16b.log`):
  - preflight vs c1b (PRMTSC): regs 145 / 149 / 153 → 96 / 96 / 95, 0 spills, war 2 / 8 / 10 → 2 / 8 / 8, instr −8 %;
  - local sm_120 check (1-slot ring): 30 / 30 cases reference-OK, max |cand − hard5| ≤ 3.9e-3 (summation order);
  - local timing is meaningless: DRAM-bound with a 1-slot ring.

| µs saved | bs1 | bs8 | bs16 | label |
|---|---|---|---|---|
| best (consumer reaches the stream cadence, tails −0.2 each), box J | 2.2 | 2.9 | 8.6 | DERIVED from the ledger |
| best, decode-like (T16 ≈ 55 units per CTA) | 2.2 | 2.9 | 5.5 | DERIVED |
| best, judge J (bs8 8.4, bs16 12.1) | 1.8 | 4.7 | 7.0 | DERIVED |
| realistic (40 % of best), decode-like | 0.9 | 1.2 | 2.2 | ESTIMATE |
| plausible loss if the stalls are barrier / helper-bound: +10 % issue, 16-way barrier | −0.5 | −1.5 | −3…−7 | ESTIMATE |

- **Effect.** Decode realistic 0.217·0.9 + 0.164·1.2 + 0.108·2.2 = **+0.62 %**; best **+1.54 %**. MoE realistic +1.4 %, best +3.6 %.
- **Build.** 0.5 day: a generator with 3 define edits and 1 host hunk, gates, two reviews. Add 0.5 day to port the same hunks into
  cand_stack8d's MoE TU.
- **Risks.**
  - The per-unit barrier now waits for the slowest of 16 warps.
  - Helper partial reads double (+8 LDS.128 per unit; H-HMIO's +0.6 µs per +16 LDS.128 at bs16 gives ESTIMATE +0.3 µs).
  - Per-warp fixed work becomes a larger share.
  - Codegen reorder of the hot loop: the A/B itself is the control.
  - WGS and fallback are untouched.
- **Falsifier (≤ 10 box min, rule written before data).**
  - Add an NW = 16 V1n / V1s pair to the round-2 stamp harness beside c1b's: read-only flush, judge seeds, 2 processes × 150.
  - Add one ncu line at bs16 with the warp-state stall breakdown.
  - **GO:** NW = 16 V1n ≤ c1b V1n − 2.0 µs at bs16, and ≤ c1b + 0.3 µs at bs1 and bs8, in both processes. Then build the candidate
    and run the usual A/B.
  - **STOP:** bs16 NW = 16 V1n − c1b > −0.5 µs in either process. The latency-hiding route is closed.
  - **INCONCLUSIVE:** anything else. No build; read the per-unit cadence and the stall split; Idea 3 decides.
- **Relation to K1 / K1L / H-HMIO.**
  - It is the opposite of Kimi's K1 (4 compute warps): with a stall-bound consumer, one compute warp per SMSP hides even less.
  - Unlike K1L it adds compute warps, not helpers. K1L's falsifier showed helper issue is off the critical path.
  - H-HMIO's small, inconclusive MIO cost bounds the helper-side penalty.

### Idea 2: readiness-free, balanced B (staged job switches + dynamic B tail + TG in TINY2 / MID)

The "finer work handout" design. Three parts, in build order.

1. **Staged job switches.**
   - The helper (or a 10th warp) knows the CTA's job sequence. It polls `doneA` for the CTA's next B job in the background.
   - Once that job is ready, it TMA-copies the job's `inter` rows (cnt × 8 KB, contiguous) into an smem x buffer. It stages the
     A-phase x rows the same way.
   - At a switch the compute warps only `mbar_wait` and LDS their x0 slice.
   - Today a switch costs **+0.3…+0.9 µs per extra job in a phase** (MEASURED stamps, DERIVED by `switch.py`, same unit count,
     1 vs 2 jobs): A: bs8 +0.77 / +0.90, bs16 +0.32 / +0.51; B: bs8 +0.90 / +0.83, bs16 +0.77 / +0.83. The B spin barely differs,
     so the cost is the L2 reload of x / `inter` under load.
   - Staged switch: ESTIMATE 0.1-0.15 µs.
2. **Dynamic B tail.**
   - The last ~25 % of B units go to a job-ordered pool. Units are claimed one at a time by an atomic ticket, at least 2 units
     ahead, by the stager.
   - Granularity is one 36 KB unit (1.2 µs), not WGS's 18-33 µs stages. D-DYNTAIL lost at T32 with those coarse stages and
     on-path tickets (decode_layer.md:360).
3. **TG in all skinny builds.** The code exists under `OKC_UR`. B(G0) is credited mid-A, so every CTA starts B at its own A end.
   - TG lost at bs8 / 16 (0519: 1.0176 / 1.0216; 0518 phase A +2 µs).
   - DERIVED: TG adds about one switch per phase per CTA, i.e. +0.8…+1.8 µs at the measured switch cost. That matches its loss.
     With staged switches that becomes ~0.2-0.3 µs.

**Gate 0 (CPU replay on the 0640 stamps, DERIVED).** Scripts `replay2.py` / `replay3.py`; d = staged switch cost.

| model, gain vs today's last exit (µs) | bs1 | bs8 | bs16 |
|---|---|---|---|
| M1: TG + staged switches, static B (d 0.1 / 0.2 / 0.4) | 1.2 / 1.0 / 0.8 | 1.5 / 1.2 / 0.6 | 1.5 / 1.2 / 0.6 |
| M2a: dynamic B alone, today's B start (0 / 0.05 µs per claim) | 0.9 / 0.9 | 1.6 / 1.5 | 1.8 / 1.5 |
| **M2: both, fluid (d 0.1 / 0.2)** | **2.0 / 1.8** | **3.9 / 3.6** | **4.3 / 4.0** |
| realistic (~60 % of M2) | 1.1 | 2.2 | 2.5 |

Both parts together pay more than their sum. With TG, the A-end spread becomes B-start spread, and dynamic B absorbs it.
Per-phase pieces like these stay about the same at judge J.

- **Effect.** Decode realistic 0.217·1.1 + 0.164·2.2 + 0.108·2.5 = **+0.87 %**; best (M2) **+1.54 %**. MoE realistic +1.7 %, best +3.1 %.
- **Build.** 3-4.5 days, tight before Nov 4:
  - stage 1 (staging + dynamic tail): ~2 days;
  - stage 2 (TG in TINY2 / MID): ~0.5 day;
  - gates and reviews: ~1 day;
  - decode port: 0.5-1 day.
  - bs1 alone (TG already there) gets M1's ~1.0 µs from staging only, the cheapest first slice.
- **Risks.**
  - A new protocol: claims, background readiness, and `fence.proxy.async.global` before the `inter` TMA after the acquire.
  - Staged `inter` at cnt 8 needs 2 × 64 KB. Fall back to today's direct loads above cnt 4.
  - Hot-loop codegen reorders, so a codegen twin is required.
  - B now overlaps the stragglers' A on DRAM.
  - KB history: TG, CHUNK, RINGNS, C1 and K2 all lost 1-6 % at bs8 / 16.
- **Falsifier (~5 box min, rule written before data).**
  - Run a stamp arm "c1b + `-DOKC_UR=1` in TINY2 and MID" (TG at bs8 / 16, existing code; 0517 smoke passed) beside c1b.
  - Replay its stamps with each measured switch cost replaced by d = 0.15.
  - **GO for stage 2** if all three hold at bs8 and bs16:
    - the TG arm's extra switch cost (A segment + B segment) is ≥ 0.8 µs per CTA;
    - the B(G0) entry spin is ≤ 0.3 µs median;
    - the replay predicts ≥ 1.0 µs gain over c1b.
  - **STOP** otherwise.
  - Stage 1 has passed Gate 0 only (M2a). Its box check needs the build: GO only if the stamps show a B-end spread ≤ 1.0 µs at
    bs8 / bs16.
- **Relation to K1 / K1L / H-HMIO.** No consumer change, so it is independent of all three.
  - Complementary to Idea 1: Idea 1 shrinks per-unit time; Idea 2 removes idle time.
  - C1 failed because HBM was not idle during the wait. Idea 2 instead fills idle SMs with ready work.

### Idea 3: paired-unit consumer (more independent work per warp)

- **Mechanism.** Each warp runs its K-slice of two consecutive units of the same job in one pass: shared x0, NACC 2 per unit.
  - One CTA barrier and one helper handshake per pair.
  - Ring NS 3 → 4 (fits once the fat reservation is dropped, as in Idea 1).
  - A lone last unit of a phase takes the single-unit path; otherwise each phase tail grows from 1.0 to ~1.6 µs.
  - This is the ILP twin of Idea 1, for when Idea 1 lowers the cadence but loses on its 16-way barrier or doubled helper reads.
- **Estimates.** Same ceiling as Idea 1 (best decode-like 2.2 / 2.9 / 5.5 µs). Realistic 30 % (ESTIMATE): 0.6 / 0.9 / 1.7 µs.
  Decode **+0.46 %**, MoE ~+1.1 %.
- **Build.** 1-1.5 days plus gates.
- **Risks.** +16-30 registers (cap 227), two loop bodies (instruction cache), side effects like M-RINGNS's.
- **Falsifier.** Idea 1's stamp arm plus the ncu stall split.
  - Build Idea 3 if NW = 16 lowers the cadence by ≥ 0.04 µs per unit but its V1n does not win.
  - Close both if the cadence does not move and the split is not dependency / wait-dominated.
- **Relation.** As Idea 1.

**Stacking (ESTIMATE).** Ideas 1 + 2 are not additive: a faster consumer shrinks the µs spreads that Idea 2 recovers.
Realistic about +1.2-1.4 % decode, best about +2.5 %. That is near the +1.5-1.8 % needed, and only if Idea 1 passes its falsifier.

## 3. Have we overfused?

**No.** Each split adds more than it removes:

| alternative | handoff it replaces (MEASURED) | net effect (µs) |
|---|---|---|
| A kernel \| B kernel (PDL) | credit lag 1.0-1.3 + spin 0.9-2.2; PDL edge 0.512 vs in-kernel flag 0.768 (D-HANDOFF-R2, decode_layer.md:397) | **+2.1…+3.0 at bs1, +1.0…+1.8 at bs8 / 16** (DERIVED, split.py) |
| route / gather as its own launch | route ends 2.46 / 2.43 / 2.94, before the first weight lands at 3.23 / 3.39 / 3.90 (MEASURED 0640), so it is off the critical path | ≥ +0.5: a PDL edge in front of the first weight issue (DERIVED) |
| final as its own kernel | barrier 0.64-0.77 + final 0.51-0.77 (MEASURED) | about 0 to +0.3: PDL 0.51 plus the same final, minus the FINPF loads issued before the barrier (DERIVED) |

Why the A | B split loses:

- **No pre-landed B units.**
  - Today a CTA's first B units are in its ring when it finishes A.
  - A split B kernel cannot be co-resident: 215,808 B smem and 160 allocated registers × 288 threads per CTA (MEASURED ncu). So it
    starts streaming only after the A CTA on that SM exits.
- **No early readiness.**
  - Per-job flags become whole-grid completion.
  - At bs1 the split also loses TG's mid-A readiness. That is the +2-3 µs.

History (MEASURED, not a clean A/B):
- r20_fc ran 3 launches (K1 / K2 / K3, PDL + DFL) and took 32.95 / 75.30 / 104.78 µs at bs1 / 8 / 16.
- Its combine kernel alone took 3.0 / 8.7 / 13.7 µs (`problems/moe_w4a16/VJEUX_vs_OURS.md:29-32`).
- The fused family takes 25.08 / 66.24 / 96.59.

What the "structure" really is:
- not fusion;
- a stall-bound consumer (Idea 1 / 3);
- per-job A→B readiness plus 0.3-0.9 µs job switches (Idea 2);
- a static split with about 1 µs of per-CTA variance at the phase ends (Idea 2);
- per-phase tails.

## 4. Rejected (with numbers)

| idea | why not |
|---|---|
| 2-3 kernels (A \| B \| final, or route \| rest) | +1.0…+3.0 µs per shape (section 3, DERIVED) |
| Kimi's K1 (4 compute + 4 epilogue warps) | 52-61 % issue with 2 compute warps per SMSP (MEASURED): one per SMSP hides less. Epilogue issue is off the path: helper-heavy +0.006 µs per unit (MEASURED). DERIVED loss |
| K1L revival | closed by its own falsifier (M-R2B-K1L); Idea 1 adds compute warps instead |
| barrier-free end (per-token last arriver) | it removes barrier 0.64-0.77 µs but adds an atomic round trip (~0.5-0.8, ESTIMATE) and a one-CTA final: ≤ 0.3-0.5 µs. M-FZ / M-ZGC / M-FC-L1B lost or modelled ~0 |
| deeper expert lag (> 2 groups) | TG's B(G0) work per CTA is 2.3-18 µs (bs1 with J = 2 is the tight case), against a 0.5-2.3 µs A spread + 1.0-1.5 µs credit (DERIVED). More groups only add switches. D1 closed (KB :394) |
| dynamic A tail | with TG + dynamic B, the A spread is absorbed by B (in M2); no extra gain (DERIVED) |
| static total (A + B) balance alone | M1b replay: +0.4-0.8 µs at bs16 (box seed), ≤ 0 at bs1 / bs8 with a unit-count rule (DERIVED). Folded into Idea 2, where dynamic B subsumes it |
| row-split consumer (each warp owns whole 16-row units, no cross-warp reduction) | needs x from smem (+32 LDS per unit per warp) and ~8 resident units (288 KB) or a sub-unit ring: a new consumer engine, fsk-like risk. Only if Ideas 1 / 3 both fail |
| two CTAs per SM | 2 × 288 × 160 regs = 92 K > 64 K (MEASURED ncu regs): spills |
| speculative weight issue before top-k | the gap is one dependent cold load: first weight 3.33 vs 2.30 µs (MEASURED), ~1.0 µs (DERIVED). Speculating over 32 experts wastes DRAM; the prologue group is 0.98-1.79 µs total |
| C1 / K2 / RINGNS / CHUNK / M-TG as-is | already closed in the KB (:385, :386, :310, :297, :316); Idea 2 changes TG's cost, not its order |

## 5. HANDOFF

**Checked.**
- Read: TASK, reference, c1b source (WS ring, helper, TG, barrier, final, builds), the KB rows named in the brief, design_opus1 /
  design_kimi, the megakernel SYNTHESIS, the decode KB rows, NEXT_LEVERS.
- Stamp and replay scripts in `opus_scratch/`, md5 prefixes:
  - `tl.py` a67eeab2: shared loader and ranges;
  - `ledger2.py` d519ea33: the ledger;
  - `spread.py` fa3c5c0d: systematic vs random spread;
  - `switch.py` ec354928: job-switch cost;
  - `replay2.py` bbd9d5dd: M1 / M1b / M2;
  - `replay3.py` 5514c8b4: M2a;
  - `split.py` 0d9536eb: kernel split;
  - `sim_j.py` ce33cf87: judge J distribution;
  - `loopmix.py` f4f5ebcc: SASS loop mix.
  - `replay.py` / `ledger.py` are superseded; old ledger.py mislabels the spin-count slot.
- Local compiles (judge nvcc 13.0, CPU): `c1b_prmt.py` 69546f24 (c1b + PRMTSC in its define tuples, SASS only),
  `c1b_prmt_nw16.py` 2de6acb9, `c1b_nw16.py` 4625a050 (NW = 16 + skinny smem budget + extension prefix c1bz_). Logs
  `preflight_prmt.log`, `preflight_nw16.log`; SASS in `sass_prmt/`, `sass_nw16/`.
- Local sm_120 check of `c1b_nw16.py`: `local_check_nw16b.log` (OK). The first try, `local_check_nw16.log`, failed on smem before
  the fix.

**Unverified (all ESTIMATE until a box run).**
- NW = 16's effect on the H200 cadence and its barrier / helper costs; the stall breakdown (ncu collected only mio_throttle and
  short_scoreboard).
- The fluid replay's realism: claim latency, job-ordered pool switches, DRAM contention when B starts early.
- The 60 % / 40 % / 30 % realistic factors.
- The TG-arm switch costs (the Idea 2 falsifier measures them).
- The decode-side MoE prologue (no decode MoE stamps exist; s8d_stamp has clock logs only).
- The cause of the systematic per-CTA speed (MP5 open).
- Judge-J scaling assumes per-unit pieces scale with units per CTA.

**Next, if Yannic agrees.** Idea 1's stamp arm first (smallest build, biggest single lever at bs16). Then Idea 2's TG stamp arm in
the same box window. No candidate builds before their GO.

**Round 3 build (2026-10-29 ~21:00-21:50Z, orchestrator + Yannic GO; local / CPU only).** The falsifier arms for ideas 1
and 2 are in `problems/moe_w4a16/round3/` (README there: files, arms, rules, local results); queue lines `opus-r3-arms` and
`opus-r3-ncu` are #HOLD at the end of `h200/next_window/queue.txt`, results to `h200/results/round3_opus/`.
- Idea 2's rule was amended BEFORE any data. The "spin ≤ 0.3 µs" bound above cannot be met by a READY job: bs1 TG's
  first-entry spin is 0.576 µs (MEASURED 0640), one ld.acquire round trip. It is now ≤ max(0.8, a0 + 0.25) µs, with a0 =
  that spin measured in the same run. The "switch cost ≥ 0.8 µs" condition is reported, not gated, because the replay
  gain already uses the measured costs. The replay keeps real readiness waits.
- Idea 1's rule is unchanged.

## 6. Round 3 results and V1z (2026-10-30 ~08:40-09:05 UTC; box job 0664 data, local CPU analysis only)

Verdicts (MEASURED, `h200/results/round3_opus/decide.txt`): IDEA1 STOP, IDEA2 STOP, RELDIET FAIL, ABLATION INCONCLUSIVE,
D3 VALID. The one survivor is the control arm V1z: c1b + the skinny-only smem budget alone (OKC_SKSM=1, NW stays 8).

### 6.1 Why V1z is faster

- **V1z changes only the launch's dynamic smem request.** OKC_SKSM touches only the host function `okc_smem_bytes()`.
  Device code is the same: REG 145 / 149 / 153 at bs1 / 8 / 16 for both V1n and V1z, no stack, no local (MEASURED,
  res_usage). The request falls from 214,784 to 147,200 B (MEASURED: ncu dynamic smem for c1b, 214,784; local compile
  probe, 214,784 → 147,200).
- **Timing** (MEASURED; V1z − V1n median paired difference; 2 processes × 150 interleaved rounds):

  | shape | V1z − V1n (µs) |
  |---|---|
  | bs1 | +0.064 / 0.000 |
  | bs8 | −0.832 / −0.864 |
  | bs16 | −0.592 / −0.704 |

  The bracketed values in the JSON are the per-round Q1..Q3, not CIs. The median's standard error, derived from the IQR,
  is ≈ 0.15 µs at bs8 and ≈ 0.08 µs at bs16. Both are 5-8 SE from 0, and the two processes agree.
- **Carveout.** On c1b, ncu reports `launch__shared_mem_config_size` 233,472 B (MEASURED). That is the 228 KB carveout,
  leaving 28 KB of L1. With the skinny-only budget, the NW=16 arm requested 164,608 B dynamic (MEASURED) and got the
  167,936 B (164 KB) config, leaving 92 KB of L1. V1z's 147,200 + 1,024 driver bytes also land in 164 KB (DERIVED: the
  smallest config that fits, because 132 KB = 135,168 B is too small). Occupancy is 1 CTA/SM either way: ncu reports the
  smem limit and the register limit both = 1.

  **So the one thing V1z changes is L1: 28 KB → 92 KB.**
- **Why L1 size matters here: job entries.** Each job entry loads the job's tokens into registers:
  - x in phase A, via `__ldg`;
  - inter in phase B, via `__ldcg`;
  - 8 KB per token per CTA (HD = ID = 4096 bf16). That is 16 × LDG.128 per lane for 8 tokens at NW = 8.

  An entry is therefore 8 / 16 / 40 / 64 KB at 1 / 2 / 5 / 8 tokens. While in flight, global loads, cached or not, are
  staged in the L1 data store. A 28 KB L1 holds less than half of an 8-token entry, so that entry takes 2-3 L2 round
  trips instead of 1. A 92 KB L1 holds all of it.

  L1 hit rate plays no part: each CTA reads each element once per entry. Also ruled out: occupancy, SASS and the smem
  layout (the ring is at the same offset).
- **Stamps.** MEASURED stamps from 0664, grouped (DERIVED) by the token count of each CTA's first job under the
  judge-seed routing (`sonnet_scratch/routing.json`). Values are means over CTAs × replays × 2 processes, in µs:

  | entry | arm (L1) | 1 tok (bs8 / bs16) | 2 tok (bs8 / bs16) | 5 tok (bs16) | 8 tok (bs8) |
  |---|---|---|---|---|---|
  | A: slot 8 − slot 1 | V1s c1b (28 KB) | 0.96 / 1.02 | 0.95 / 1.05 | 1.18 | 1.455 |
  | A | V1ws (92 KB) | 1.16 / 1.24 | 1.16 / 1.24 | 1.30 | 1.29 |
  | B: slot 12 − slot 11 | V1s (28 KB) | 0.28 / 0.31 | 0.28 / 0.30 | 0.58 | 0.887 |
  | B | V1ws (92 KB) | 0.25 / 0.28 | 0.25 / 0.27 | 0.38 | 0.461 |

  V1ws is NW16 + SKSM, so its 92 KB L1 is confounded with NW = 16; no V1z stamp arm exists. The token-dependent penalty
  shrinks as follows:
  - bs8 (8 tok − 1 tok): A 0.50 → 0.13 and B 0.61 → 0.21. That is 0.77 µs of V1z's 0.83-0.86 µs kernel gain.
  - bs16 (5 tok − 1 tok): A 0.16 → 0.05 and B 0.27 → 0.10. That is 0.29 of the 0.59-0.70 µs; the second job entries
    are not stamped.
  - bs1: all jobs have 1 token (8 KB), so there is nothing to remove, which matches the measured ~0.
- **Status: leading explanation, consistent with all the data, not proven.** A clean falsifier (optional, one arm): the
  SKSM build with `cudaFuncAttributePreferredSharedMemoryCarveout = 100`. That forces the 228 KB config back with the
  same SASS and the same request. If L1 is the cause, the gain disappears.

### 6.2 Decode: the same unused reservation (MEASURED), estimated gain +0.21 % central

- **Sources.** stack9's `MOE_CUDA_SRC` (cand_stack9.py md5 79af7d41) is byte-identical to stack8d's (cand_stack8d.py
  1c738817). It is c1b's source plus three things: np2rr (`frs[16]` in Smem, rr loads in the prologue), the WAR fence
  name, and one UB guard. Nothing past the ring changes.
- **The reservation.** `okc_smem_bytes()` (stack9 :9046-9054) returns base + max(xa, xb), with
  xb = NSF·36,864 + 2·FT_T·XP_FT·2 = 178,176 B. That is the fat ring, and the WS tiny builds never touch it:
  - `if (nF > 0) __trap();` at :8522 and :8563;
  - `skinny_ring_ws` gets only the ring;
  - the X1P region is for SKT > 8, which WS forbids (static_assert at :5684).
- **Bytes per build** (MEASURED: judge nvcc 13.0 compile of stack9's MoE source with each build's defines plus
  NS=3 NSF=3 DQ7 PRMTSC, host sizeof; the same probe on c1b reproduces ncu's 214,784). Scratch: `opus_scratch/v1z/`.

  | build (T range) | sizeof(Smem) | dynamic smem now → V1z | + 1 KB driver | carveout (DERIVED) | L1 |
  |---|---|---|---|---|---|
  | TINY (T ≤ 4, scored T1) | 36,664 | 214,912 → 147,328 B | 215,936 → 148,352 | 228 → 164 KB | 28 → 92 KB |
  | TINY2 (T ≤ 8, scored T8) | 36,648 | 214,912 → 147,328 B | same | same | same |
  | MID (T ≤ 16, scored T16) | 36,648 | 214,912 → 147,328 B | same | same | same |

- **Gain (ESTIMATE).** The kernel effect transfers as far as decode's T8 / T16 jobs are as large as moe_w4a16's
  judge-seed jobs: one 8-token job at bs8, two 5-token jobs at bs16. These are the same serving loads (verify 1 =
  bs8, decode 16 = bs16). Decode's own routing comes from the judge's router seed, whose task.yml targets are not in the
  repo, so its job sizes cannot be reproduced locally. With NEXT_LEVERS %/µs (MEASURED stack8b spans):
  - T8: 0.85 µs × 0.164 = 0.14 %;
  - T16: 0.65 µs × 0.108 = 0.07 %;
  - T1: 0.

  **Central: +0.21 % of the decode score.** If decode's largest T8 / T16 jobs have ≤ 3 tokens (≤ 24 KB per entry,
  which fits in 28 KB), the gain is ≈ 0. Either way it is below the 1 % decode check noise, so the box A/B decides, not
  `okc check`.
- **Risk.** Decode launches the T ≤ 32 MoE with PDL (`ext.okc_set_pdl(1 if _pdl(T) else 0)`, PDL_MAX_T = 32). The
  carveout change could also shift its early launch / overlap with the pooler kernel, and only the in-layer A/B shows
  that.

### 6.3 The edit (for stack10 = stack9 + V1z). Files in `opus_scratch/v1z/edit*.txt`; apply bottom-up

1. After cand_stack9.py:5684 `static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");`:
   ```
   #ifndef OKC_SKSM
   #define OKC_SKSM 0  // V1z: the WS tiny builds (TINY / TINY2 / MID) reserve only the skinny ring as dynamic smem
   #endif
   #if OKC_SKSM && !(OKC_TINY && OKC_WS)
   #error "OKC_SKSM: WS tiny builds (TINY / TINY2 / MID) only"
   #endif
   ```
2. Before cand_stack9.py:9053 `  return base + (xa > xb ? xa : xb);` (inside `okc_smem_bytes()`):
   ```
   #if OKC_SKSM && OKC_TINY && OKC_WS
     (void)xb;
     return base + xa;  // V1z: the WS tiny builds never run fat units (nF > 0 traps): reserve only the ring (L1 28 -> 92 KB)
   #endif
   ```
3. After cand_stack9.py:9208 `MOE_MID_MAX_M = 16`:
   ```
   MOE_TINY2_DEFINES = MOE_TINY2_DEFINES + ("-DOKC_SKSM=1",)  # V1z: skinny-only dynamic smem 214,912 -> 147,328 B (carveout 228 -> 164 KB, L1 28 -> 92 KB)
   MOE_MID_DEFINES = MOE_MID_DEFINES + ("-DOKC_SKSM=1",)      # V1z: the same for the T <= 16 build
   ```

- **TINY stays unchanged** (recommended). There is no gain to expect at 1-token jobs, and bs1 measured +0.064 / 0.000.
  T1 carries the highest weight, and leaving TINY alone keeps its build byte-identical and cached.
- **Checked (MEASURED, local).** With edits 1 and 2 verbatim:
  - TINY: 214,912;
  - TINY2 + SKSM: 147,328;
  - MID + SKSM: 147,328;
  - the WGS main build + SKSM hits the `#error`.

  The patched copy passes `py_compile`. Device code is untouched, but the module names change (the tag gains
  `okc_sksm1`), so TINY2 and MID rebuild and need a box warm-up.
- **For the A/B.** Run T8 and T16 paired against stack9, plus A/A. Also histogram the tokens per local expert of each
  timed case from the returned expert ids (output 3, int32 [T, 8]; local = [local_start, +32)). That is a CPU-only step
  after the run, and it says whether decode's jobs are big enough for the mechanism.
