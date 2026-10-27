# Cross-cutting ideas: public state of the art mapped onto the five board files

2026-10-27 · read-only survey · crosscut track (DeepSeek V4.1 Flash)
Sources: the five board profiles, `problems/*/NOTES.md`, `dev/*/NOTES.md`, `dev/research/OVERHEAD_SWEEP_2026-10-27.md`,
`dev/research/RENTAL_2026-10-27.md`, and the public papers/repos listed in §8. Every "tried before?" claim below was
checked by grep against this repo; where a note says a thing was measured, the number quoted is the note's number.

**What this file is not.** It is not a kernel design, and it does not propose anything that runs outside the timed call.
Every entry was checked against the two hard constraints that killed earlier ideas: (a) all work inside the timed
`kernel_fn` replay, nothing cached from `data`, nothing moved into `prepare()` except input-independent weight repacking
at the same bit width; (b) no precision below the rules, no skipped keys, no timing/harness contact.

---

## 0. One-paragraph summary

The cross-cutting survey changes the priority order in three places. (1) **MoE is the whole board.** It is 78–79 % of
`decode_layer` at T16/T32 and its own problem sits 36 % behind its leader, so one MoE bandwidth/instruction fix pays
twice and is worth ~+10 % overall — more than everything else in this file combined. (2) **Attention's full-context
shapes are already at 61–74 % of HBM peak and are instruction-issue-bound, not memory-bound**: the remaining lever is
the *consumer stage ring* (the two consumer warpgroups are phase-locked on one barrier, which is exactly what FA3's
ping-pong removes), not more bandwidth tricks. (3) **`decode_layer` has no independent lever left.** The chain tax
experiment already took the launch overhead below the sum of the isolated stages (80.98 < 84.00 µs), so a decode
"fusion round" is not where the remaining 30 % is — the MoE rows are.

---

## 1. Board arithmetic: what one percent is worth

| problem | board | leader (10-27) | gap | lever type |
|---|---|---|---|---|
| muse_bf16_proj | 1.3665 | 1.637 | +20 % | GEMM engineering; m≥128 is 2 of the 6 loads, both weakest |
| attention_decode | 2.1278 | 3.032 | **+42 %** | fixed cost on 6 of 12 shapes + issue-bound main loop |
| muse_moe_w4a16 | 1.930 | 2.620 | +36 % | one kernel family, every shape |
| muse_decode_layer | 1.7944 | 2.399 | +34 % | 78 % MoE at T16/T32, 44 % attention at T32/full |
| prefill_layer | 1.4652 | 2.025 | +38 % | **off the overall board** |

- The overall board is the four-way combined speedup, so **+4 % on one problem ≈ +1 % overall**, and every "overall Δ"
  column below is `(own-board geomean gain)/4`.
- Attention is a geomean over **12** shapes: +10 % on one shape is +0.8 % on the board; +10 % on the six full-context
  shapes is +4.9 %.
- MoE is a geomean over **6** shapes: +10 % on one shape is +1.6 % on the board.
- bf16 is a geomean over **6 loads** of 5 shapes each; `pooler` is 32 % of the verify-16 load's measured time
  (23.82 of 73.91 µs) and 39 % of verify-32, so pooler moves that board more than qkv does.
- MoE work counts twice: at T32/sliding `moe_gemm`×2 + `moe_combine` = 132.5 of 170.9 µs (78 %); at T16/full ≈ 79 %.

---

## 2. Seven measurements that bound every idea below

Read these first: M1 and M4 kill the two most obvious fixes, M2 and M7 reprice the attention board, and M5 is the largest
single gap on any board.

**M1 — the TMA cost model is measured on the judge (MoE NOTES L100–118).** Each TMA warp-instruction costs the issuing
warp **110–130 ns**. One lane issuing 2 KB ops = 2.38 TB/s; ≥8 KB ops, or 8 lanes in one instruction, or 4 independent
issuers = **4.38–4.41 TB/s**; LDG U4–8 256–512 thr × 4 CTA/SM = 4.31–4.37; `cp.async` 128 thr = 4.38–4.41. A 128-B
tensor-map *row* copy serialises at **28–51 ns per row per SM**.
*Consequence:* any weight ring whose stage costs 4 TMA instructions is at 2.4 TB/s no matter how deep it is. This is the
single most useful number in the survey — it explains why several rings plateaued at ~3 TB/s.

**M2 — attention at full v16 is at 61 % of DRAM and issue-bound; v32 is at 74 % by arithmetic** (327 MB / 113.6 µs and
655 MB / 184.8 µs). No pipe saturated: XU 43 %, ALU 48 %, FMA 23 %, LSU 19 %, tensor 21 %, issue 57 % (attention NOTES
§"R11 instruction budget"). So +30 % exists on paper but not from more bandwidth.

**M3 — MoE K1 at bs16/32 is at 66–72 % of DRAM with stalls mostly "wait"/"selected" and almost no memory waits**
(RENTAL §4); bs256's dequant-once K1 runs **221 registers, 12 % occupancy, 46 % of DRAM**. So the large-batch shape is
losing to occupancy, not to the memory system. And bs32's K1 is *already* the best-bandwidth shape on the board
(78.3 µs for 296 MB = 3.78 TB/s): what makes bs32 the worst bucket (1.520) is its **K2 at 3.0 TB/s** (49.3 µs for
148 MB) plus combine (16.8 µs, 11.6 %), not skew.

**M4 — the decode chain tax is already retired** (decode NOTES L741–748): plain 91.17 → PDL 88.24 → **PDL + 32 KB
pre-stage 80.98** → 64 KB 83.06 → megakernel 82.98 µs, sum of isolated stages **84.00**. The chain now runs *below* the
sum of its parts. Anything that only reshuffles launches is fighting for ≤1 µs.

**M5 — bf16 m=128/256 is at 2.0–2.7 TB/s** (RENTAL §5), i.e. ours 16.17 µs (qkv 128) and 23.82 µs (pooler 128) against
floors of 8.42 / 14.64. That is the largest pure-bandwidth gap on any board, and it is a *plain dense GEMM* — no excuse.

**M6 — cold instruction fetch is real and quantified.** 32 KB of SASS ≈ +2 µs cold, 128 KB ≈ +31 µs cold (MoE NOTES
L889); SL decode is 2,272 SASS instructions = 36 KB and `ver_kernel` is 124–125 KB (attention NOTES L47, L701).

**M7 — at sd1 the cold chain is ~2.5–3.5 µs of the 7.32 µs**: three dependent DRAM trips (`seq` → page table → KV rows
at ~0.77 µs each) plus code (attention NOTES L47–48). That, not bandwidth, is the sliding-shape floor.

---

## 3. Ideas

Format: **Targets · Mechanism · Why it beats us · Gain · Effort/risk · Rules · Tried before · Venue.**
Venues: *local* = RTX 5070 Ti sm_120, correctness only (no wgmma, no TMA cluster paths); *check* = `okc check` on the
judge; *H200* = tomorrow's 2–3 h dev session (sanitizers + ncu + nsys, `h200/DEV_SESSION_2026-10-28.md`).

### A. attention_decode

#### XA1 — Split the stage ring per consumer warpgroup so softmax and PV overlap (FA3 ping-pong)

- **Targets** attention_decode full shapes: v16 full (106.46 µs), v32 full (194.97), d16 full (94.40), d32 full (184.77);
  same kernels inside decode_layer (wv9 113.0 / 217.2 µs at T16/T32 full).
- **Mechanism** FA3's warp-specialised ping-pong gives each consumer warpgroup its *own* pipeline so that WG0's
  softmax (MUFU-heavy) overlaps WG1's wgmma (tensor-heavy) on the same SM. In WV9 the two consumer warpgroups are one
  per KV head but share a single full/empty barrier pair, so they enter each phase together. Give each KV head its own
  stage ring (or a single ring with per-WG `full` barriers phase-offset by one stage) and let the loader fill them
  independently.
- **Why it beats us** the profile already names this as the cause: "both consumer WGs run the same phase at the same time
  (same full barrier, shared tensor core), so the MUFU-bound exp phase (~1,024 cycles per SMSP) and the MUFU-idle phases
  (QK wait ~440, max chain + shuffles, rescale) add up instead of overlapping". MUFU stalls are 29 % of samples and
  FMNMX 17 %; tensor is only 21 % and issue 57 %. The intended OVL overlap does not exist in the binary either — ptxas
  hoists `wgmma.wait_group 0` to the head of the softmax (SASS 1348 vs source order).
- **Gain** +8–15 % on the six full shapes, +1–3 % on the verify-sliding shapes that use the same kernel → attention
  +5–7 % → **overall +1.3–1.8 %**. If the overlap works, the next binder is the transposer (2,014 of 2,540 cycles per
  tile in r9's PROF of full v16), which is a follow-on, not a prerequisite.
- **Effort/risk** M (2–3 days: new barrier set, `ST`/`kf0` arithmetic in two independent rings, then the SASS gate) /
  medium. Register pressure is *not* the risk here (each WG keeps its own accumulator) — the risk is a stage-ring
  deadlock, which is caught by `racecheck` + the existing 78-replay local harness.
- **Rules** none touched. Every key still attended; FP8 KV; queries E4M3. All inside the timed call.
- **Tried before?** The *related* attempts are recorded and must not be confused with this one: vote-based deferred
  rescale / lazy max (DR/LZ/LZW) were 2–3 % **slower** because the consumer is latency-bound and the vote serialises max
  and exp; double-buffered P was slower because ptxas serialises all wgmma at that register pressure (attention NOTES
  §"Measured and rejected"). A *per-WG stage ring* is neither of those: it changes who waits on which barrier, not the
  softmax algorithm. Not tried.
- **Venue** H200 (wgmma only). Build it as an `r12`-style lab config behind a new VAR bit so the board configs keep
  compiling to identical SASS, exactly as `r11/mk_wv9src.py` does.

#### XA2 — Cut the loader's address arithmetic (490 of 528 instructions per tile are address math)

- **Targets** the same WV9 shapes; biggest effect where the loader is on the critical path (full v16/v32) and on the
  verify-sliding shapes.
- **Mechanism** the loader issues 32 `LDGSTS` + **~490 64-bit address instructions per tile per warp** (attention NOTES
  §"Other roles"). The consumer already got this treatment (32-bit `LD` offsets, −96 instructions). Do the same on the
  producer side: one warp per CTA walks the page table once and writes a 32-bit `smem`-relative offset table (or the
  pre-shifted descriptor words, as `DS` did) for the next N tiles; the remaining loader warps read offsets, not
  addresses. Same trick as Hazy's no-bubbles "offset table" and TRT-LLM XQA's `pageTable` pre-decode.
- **Why it beats us** the loader is 522 instructions per tile per warp against the consumer's 441, and the note's
  measured ceiling for removing the loader *entirely* is "only 9–12 % faster" — so ~4 % of that is issue cost, the rest
  is DRAM latency. A 4× instruction cut should capture most of the issue half.
- **Gain** +3–5 % on full shapes, +1–2 % elsewhere → attention **+2–4 %** → overall +0.5–1.0 %.
- **Effort/risk** M (1–2 days) / low; purely arithmetic, bit-identical addresses, covered by the existing 264-replay
  judge-like gate.
- **Rules** none.
- **Tried before?** Partially: `LD` (32-bit loader offsets) is *already shipped* in r11 and gave part of the loader win;
  `DS` (descriptors from a pre-shifted base) applied to the consumer. A persistent page-offset table has not been built.
  `TR` (transposer index hoisting) is the same pattern applied to a different role and gave +6–7 % alone — evidence the
  pattern pays here.
- **Venue** H200 lab (needs the real page table + 128-CTA geometry); correctness on local.

#### XA3 — Merge the split-KV partials in-cluster (LeanAttention / FlashDecoding++ reduction), not in a second kernel

- **Targets** fB1L1 (`sl_merge` 2.5 µs), sB1L8 (`wv_merge` 2.6), fB1L8 (`wv_merge` 5.2), fB16L8 (`merge_tu` 10.5),
  fB32L8 (`merge_tu` 11.7); the vendored copies in decode_layer (T1 full `sl_merge` 6.0, T128/T256 `merge_tu` 10.0/9.4).
- **Mechanism** two variants, both from published designs: (a) LeanAttention-style — the split partials for a row are
  reduced by the *last-arriving* CTA of the row's cluster using DSMEM (`cluster.map_shared_rank` + `st.async`), which
  the codebase already uses for the bf16 DSMEM reduce; (b) FlashDecoding++-style — keep the separate kernel but drop
  `nsplit` one notch on the two B1 shapes and route B1 through the warp-per-row `merge_t` instead of the 132-split
  `wv_merge` (which reads 4.3 MB of fp32 partials through one 256-thread CTA per row).
- **Why it beats us** the merges are 2.3–11.7 µs and 6–29 % of those shapes; the sweep puts the whole item at 4.0 %
  geomean (OVERHEAD_SWEEP #3, #5). Part of that has already been claimed by the r11/r12 work, so I discount it.
- **Gain** +2–3 % attention today (the remainder of the sweep's 4.0 %), and it also removes ~1 % from decode_layer's
  full shapes.
- **Effort/risk** M / medium (a wrong split is a silent numeric error; every shape is covered by `okc check`).
- **Rules** none.
- **Tried before?** **This is backlog item A2** (already assigned to the Opus attention agent). Re-listed only so the
  cross-cut ranking is complete — no new work here. Note the related refutation: "XQA last-arriver merge" was measured
  *slower* (attention NOTES L405) — that was a whole-grid last-arriver in the MoE/bf16 kernels, where the last CTA
  serialised most tokens' combines; a cluster-scoped merge is bounded by ≤8 CTAs and cannot serialise more than one
  row's partials.
- **Venue** check (all shapes covered) then H200 for the cluster timing.

### B. muse_moe_w4a16 (+ decode_layer through the same kernels)

#### XB1 — One bulk copy per stage, ≥8 KB, plus a wgmma consumer: the r20 engine, generalised to every shape

- **Targets** every MoE bucket, with the largest recoverable gaps at bs1 (2.326, 33.04 µs), bs16 (1.774, 106.38) and
  bs32 (1.520, 136.23); the same kernels at T16/T32 inside decode_layer.
- **Mechanism** the measured TMA model (M1) says: aggregate the per-row weight fetches into one `cp.async.bulk` per
  stage of ≥8 KB (ideally 16–32 KB), issued by 1 lane with 4–6 stages, *or* by 8 lanes in one instruction; move the
  dequant+MMA into a wgmma consumer warpgroup so the consumer's instruction count per FLOP drops ~4×. This is r20's
  `wsk` design; the survey's contribution is the *rate card* that tells you which part of it matters: stage-block
  layout first, ring depth second. A 4-instruction stage can never beat 2.4 TB/s regardless of depth.
- **Why it beats us** K1 is at 3.78 TB/s on w13 at bs32 (best shape) while bs1/bs16 run at 2.2–2.5 TB/s on the same
  bytes; these are the same kernel with different stage geometry. Getting every shape to the bandwidth the best shape
  already achieves is the plan's own estimate: **"all shapes at 3.7 TB/s = 2.518×"** (MoE NOTES r9 roofline), and the
  leader is 2.620. r20's first checks already returned 1.927–1.933× vs the 1.930 board (no regression), so the vehicle
  exists; the missing piece is the shape coverage + the bs1/16 geometry.
- **Gain** MoE 1.93 → 2.45–2.55 (**+27–32 %**), decode +10–14 % (MoE is 78 % of T32/sliding) → **overall +9–11 %**.
  Risk-adjusted (P ≈ 0.75) this is still the largest item in the file by a factor of three.
- **Effort/risk** L (the engine exists; the work is geometry per bucket + the wgmma consumer for bs≤32 where dequant-once
  does not pay) / medium.
- **Rules** weights stay NVFP4 in memory; dequant happens inside the kernel. No precision change.
- **Tried before?** The TMA ring has been built three times (r14 BK, r15 PT, r20 wsk) and plateaued at ~3 TB/s — the
  notes attribute it to "a TMA throughput cap", and **r20b refuted that cap** (4.40 TB/s with 8 lanes or ≥8 KB ops).
  So the failure was the *op size and issuing lanes*, not the mechanism. Do not re-run the old geometry.
- **Venue** check for the per-shape table; H200 for ncu confirmation (`dram__bytes`, `smsp__inst_executed`, occupancy at
  bs256).

#### XB2 — Fold the combine into K2's epilogue, on **both** boards in one change

- **Targets** MoE bs256 (combine 36.0 µs), bs128 (20.3), bs16 (20.4); decode T32 (21.6), T16 (13.3), T128/T256 (20–29).
- **Mechanism** the fused tail already exists in both files (`combine_token`, arrival counters, the `fz` branch at
  MoE kernel 2330 and decode `_ms_fused`), it is just gated off (`FEATURES['FUSE']=0`; `_ms_fused2` ignores `fz`).
  Flip it per bucket where the prepare-time self-test passes and add the `fz` branch to the `bs ≥ 256` path.
- **Why it beats us** it is a separate kernel that re-reads the fp32 expert output `y` [bs·8, 4096] — 33 MB at bs256 —
  after K2 wrote it. 11.6–15.8 % of the MoE kernel sum, 9.4 % at decode T32.
- **Gain** MoE +1.5 %, decode +1.9 % → **overall +0.85 %**; the single best gain-per-effort item in the survey.
- **Effort/risk** S–M (the code path exists in both; the risk is the arrival-counter bug, and both files already carry a
  self-test for it) / medium.
- **Rules** none.
- **Tried before?** Yes, twice, and both are recorded: **overhead-sweep items #1 (MoE `M1`, assigned low-prio) and #1
  (decode `D1`)**. The earlier loss was `FEATURES['FUSE']` before `mkw` existed (ring-load stalls), which is why the
  retest is scoped to bs ≥ 256 on MoE and T ≥ 128 on decode.
- **Venue** check (both problems, same source change, two checks).

#### XB3 — Fix bs256/bs128 occupancy: 221 registers, 12 % of occupancy, 46 % of DRAM

- **Targets** MoE bs256 (300.06 µs, 2.084) and bs128 (227.26, 2.093).
- **Mechanism** the dequant-once K1 holds the dequantized expert weights in `smem`, so it runs **1 CTA/SM** at 221
  registers; the fix is to make the staging budget fit two CTAs (halve the per-CTA expert staging and let the ring
  refill, or stage in `smem` as NVFP4 and dequantize into the wgmma fragment). Marlin's answer to the same problem is
  the opposite trade — dequantize in *registers* per fragment, never in `smem` — which costs more dequant work but keeps
  occupancy. For bs256 the CTA already covers many m-tiles, so the register route's extra work amortises.
- **Why it beats us** at 46 % of DRAM the kernel is leaving 55 % of the memory system idle purely because one CTA per SM
  cannot keep enough requests in flight. bs16/32 already reach 66–72 % with the same bytes.
- **Gain** K1 at bs256 188.2 → ~130 µs, bs128 136.6 → ~110 → MoE **+3.6 %** → overall +0.85–1.0 %.
- **Effort/risk** M / medium (occupancy vs staging is a real trade; must A/B both routes per bucket, which the existing
  per-bucket table machinery already supports).
- **Rules** none.
- **Tried before?** "Dequant-once" itself was a deliberate win at bs128/256 (it is why bs128 is at 2.09); the occupancy
  consequence was measured in the rental ncu (RENTAL §4) but never acted on. The `SASS diet` line in MoE NOTES L889 is
  about a different cause (icache), not this.
- **Venue** H200 ncu (occupancy + `dram__throughput` at bs128/256), then check.

#### XB4 — K2's streaming geometry: the same bytes at 3.0 TB/s while K1 does 3.78

- **Targets** MoE bs32 (K2 49.3 µs / 148 MB = 3.0 TB/s), bs16 (42.1), bs8 (32.0), bs128 (71.5); decode T32 (50.5).
- **Mechanism** K1 and K2 read the same experts' weights at a fixed 2:1 byte ratio, but sit at different rates, which on
  this hardware is almost always the *stage size* rather than the kernel logic (M1: rate is set by bytes per TMA op and
  by issuing lanes, not by ring depth). K2's output width is **half** K1's (4096 vs 8192 — `w2` is [4096, 4096], `w13`
  is [8192, 4096]), so for the same tile shape its weight tile per stage is half as big — exactly the direction that
  falls off the ≥8 KB cliff. Re-derive K2's stage bytes/tile from the ≥8 KB rule (wider tile, or two stages per op) and
  give it 2 independent issuing lanes rather than 1.
- **Why it beats us** 148 MB at 3.78 TB/s would be 39.2 µs instead of 49.3 — 10 µs on bs32 (−7.6 % of the shape),
  ~6 µs on bs128, ~8 µs on bs16. Every one of those is measured on the same kernel family, so this is not a new
  mechanism, just the rate card applied to the kernel that did not get it.
- **Gain** MoE **+2.5–3.5 %**, decode +1 % → overall **+0.7–1.0 %**.
- **Effort/risk** S–M (a stage/tile table change plus one lab sweep of `op size × lanes × stages` on K2 only) / low:
  r20b's microbenchmark already measures exactly this matrix, so the sweep is cheap and the answer is a table entry.
- **Rules** none.
- **Tried before?** K2 has had stream-K (neutral: hybrid balanced 0.96–0.98 but no faster, pure stream-K 5–17 % slower;
  MoE NOTES L1176–1181), `KS4 +2.5`, `K2 at 1 CTA/SM +20.8` (a real win, already shipped). The *stage-byte* sweep on K2
  alone has not been run since r20b produced the cost model.
- **Venue** check (the sweep is a lab append; the winner is a table entry).

#### XB5 — Where the dequant lives: registers (Marlin) vs `smem` (dequant-once), per bucket

- **Targets** MoE bs1–bs32 and the same kernels in decode_layer.
- **Mechanism** Marlin's dequant is register-resident and fused into the fragment load: `LOP3`/`PRMT`/`SHF` on the
  packed 4-bit word, interleaved so that the result lands in the operand layout the MMA wants, with the group scale
  applied once per 16/32-element group. The codebase already has an exact-NVFP4 variant of this in the 12-bit
  compressed-GEMM work (6 integer ops per 4 weights, decode at 3.9 TB/s) and in prefill's `ckw` (which reads packed
  NVFP4 and dequantizes in-kernel). The open question is only *where* it should happen per bucket.
- **Why it beats us** the dequant-once design is why bs128/256 are the two best shapes, and the register design is why
  bs1 is not; a per-bucket choice (once for m≥128, register for m<64) gets both.
- **Gain** MoE +1–3 % on the small buckets; overlaps XB3, so do not count them additively.
- **Effort/risk** M / medium — it is a second code path in the same kernel, and the exactness argument is already
  written down for `ckw`/`czk`.
- **Rules** weights stay 4-bit in memory; the dequant is inside the kernel.
- **Tried before?** Both halves exist separately (`ckw` in prefill, dequant-once in MoE); the *per-bucket selection* has
  not been tried.
- **Venue** H200 (wgmma), then check.

### C. decode_layer

#### XC1 — Finding: there is no independent decode lever left; the boundary kernels are a trap unless the timeline shows gaps

- **Targets** decode_layer T≤8 loads (T1 sliding 82.07 µs) and T32 (170.90).
- **Mechanism** the only remaining candidates are the two boundary kernels (`bnd::attn_bnd` 2.8–9.7 µs,
  `bnd::ffn_bnd` 2.6–8.4) and `_qkv_post_kernel` (6.9 at T32/sliding). The one genuinely new design from the
  no-bubbles work is to run the boundary in a *dedicated warp* inside the neighbouring GEMM, started during the GEMM's
  prologue rather than after its epilogue drain, so it overlaps the weight streaming instead of following it.
- **Why it beats us** measured: `fuse_boundary` (folding the boundary into the o/pooler epilogues) was **worse
  everywhere** — T1 +17 µs, T32 +46 µs — and the chain already runs below the sum of isolated stages (M4). A boundary
  kernel that follows the GEMM pays only its own 2–4 µs; one that overlaps the DRAM ramp could pay zero.
- **Gain** +1–2 % decode if the timeline shows real gaps (**overall +0.3 %**); zero otherwise.
- **Effort/risk** M / high (this is a re-attempt of a design that has already failed once in a different form).
- **Rules** none.
- **Tried before?** Yes: `fuse_boundary`/moments (overhead-sweep #4, decode NOTES L1021) and the persistent megakernel
  (M4) both lost. Do not start this before **O3** (the nsys chain timeline) shows the gaps; if O3 shows none, drop it.
- **Venue** H200 O3 first, then check.

#### XC2 — A megakernel with *dynamic* tile dispatch (Mirage/MPK/ForgeMegakernel), not static phase partitioning

- **Targets** the whole decode chain at T1–T32 (14 launches, 80.98 µs best chain).
- **Mechanism** the 2026 megakernel literature converges on one idea the failed attempt did not have: the megakernel's
  cost is its *static* partition (each phase's CTA count is fixed, so any phase with fewer tiles idles the rest).
  Mirage/MPK/ForgeMegakernel dispatch work items from a single global counter and let each SM pull the next item
  regardless of phase, with `smem` paged between phases (no-bubbles: 13 × 16 KB pages) and per-chunk arrival counters
  instead of a whole-kernel PDL wait.
- **Why it beats us** the measured megakernel was 82.98 vs 80.98 for PDL + pre-stage — 2 µs *worse*, with 264 CTAs and
  a static schedule. A dynamic dispatcher removes exactly the idle-phase cost that produced the 2 µs, and smem paging
  lets the next phase's weights start during the current phase's drain (which is what the 32 KB pre-stage already proves
  is worth 7.26 µs).
- **Gain** +2–3 % decode at best (**overall +0.5–0.75 %**), and it needs the MoE rows inside it to matter at all.
- **Effort/risk** L (a real second attempt at a 14-kernel fusion) / high — the first attempt is the base rate.
- **Rules** inside the timed call only; PDL predecessors' outputs must not be read before `griddepcontrol.wait`
  (a dynamic dispatcher makes this constraint *easier*, since each item polls its own counter).
- **Tried before?** The static megakernel: decode NOTES L741–748 (2.0 µs slower, H7 REFUTE). Dynamic dispatch: never.
- **Venue** H200 (needs real launch latencies), after XB1/XB2 — if the MoE rows shrink, this idea shrinks with them.

### D. muse_bf16_proj

#### XD1 — The weight-stationary TMA ring with x multicast at m = 128/256 (design exists, never built)

- **Targets** qkv m=128 (16.17 µs vs 8.42 floor), pooler m=128 (23.82 vs 14.64), unpooler m=128 (19.18 vs 14.64),
  and the m=256 equivalents (19.98/9.77, 29.06/17.37, 24.67/17.37).
- **Mechanism** CTA tile 128(N) × 128–256(M on wgmma-N) × 64(K), TMA 2D for W plus `x` multicast across a 2–4 CTA
  cluster along N, split-K 2–4 reduced in-cluster via DSMEM, 1 producer + 2 consumer warpgroups. This is the W4 design
  already written down (dev/tough NOTES L72) and never implemented; the multicast halves the `x` traffic that made the
  zg variant 20–25 % slower, and the in-cluster DSMEM reduce removes the separate `splitKreduce` kernel.
- **Why it beats us** M5: cuBLAS is at 2.0–2.7 TB/s and the floor is 4.8. Nothing about these shapes is hard — a 40 MB
  weight streamed once with 128 rows of activation — so a 4 TB/s kernel would take qkv 128 from 16.17 to ~10.5 µs.
- **Gain** bf16 **+3–4 %** on the board (v16/v32 loads +10–12 % each) → overall +0.9 %. Note this partly overlaps the
  assigned B2/B3 (which only remove the `splitKreduce` kernel, +0.6/0.5 %).
- **Effort/risk** L (2–3 days of wgmma/TMA debugging on the H200 only) / medium-high: this shape has already absorbed
  three attempts (lzx, zg, wstream) that each lost to cuBLAS.
- **Rules** none (BF16 in, BF16 out, FP32 accumulate).
- **Tried before?** W4 itself: never (dev/tough NOTES L72). The neighbouring attempts are all recorded losses: lzx
  (x-in-`smem` `mma.sync`) −2..−8 µs everywhere; zg (compressed swap-AB wgmma) 1.6–1.8× slower, with its multicast
  variants **filtered out by a co-residency check and never measured** (dev/r10/NOTES L7–9, L18–21); wstream's LDGSTS
  producer refuted (a TMA-vs-LDGSTS question, not a bandwidth one). Given that record, the cheap first step is to
  measure an in-image kernel (XD2) before writing this.
- **Venue** H200 (wgmma + cluster multicast do not exist on sm_120).

#### XD2 — Measure, don't assume, the in-image BF16 GEMMs (`deep_gemm.bf16_gemm_nt`, `flashinfer.gemm.mm_bf16`, CuTe DSL)

- **Targets** qkv/pooler/unpooler at m=128/256; potentially every m≥64 bucket.
- **Mechanism** the judge image ships `deep_gemm 0.2.1.post1+muse`, `flashinfer 0.7.0.post1`, `cutlass` DSL 4.8.0 and
  `sgl_kernel 0.4.9` (dev/tough NOTES L52). `deep_gemm` exposes `bf16_gemm_nt/nn/tn/tt` and `m_grouped`;
  `flashinfer.gemm` has `mm_bf16` and `tinygemm_bf16`. **Their times on this die at these exact shapes have never been
  measured** — the earlier conclusion ("nothing in the image is a drop-in") was reached from documentation, for FP4/W4
  kernels, not for BF16 dense.
- **Why it beats us** cuBLAS at 2.0–2.7 TB/s is the incumbent to beat, and both of these are hand-tuned BF16 GEMMs that
  were designed for m≥64 (unlike our lsk/lzk, which are m≤32 specialists). DeepGEMM's SM90 path also uses PDL and
  warp-specialisation, so it is a fair comparison.
- **Gain** 0–8 % on the two verify loads (unknown, hence the measurement); **+0.8 % overall if it lands** (P ≈ 0.25, as
  a *measurement* it is the cheapest way to decide XD1).
- **Effort/risk** S (one lab check: time each callable at m=64/128/256 against the incumbent, on fresh inputs, in a
  graph, and record the JIT cost inside `prepare`) / low. The real risk is the JIT: a compile in `prepare` can blow the
  300 s budget on a cold container (the decode track already hit a 217 s ninja compile), so the lab must record
  `prepare` time, not just kernel time.
- **Rules** fine — these are libraries the image already provides; the rules only reject patching the harness.
- **Tried before?** Not measured. Documented as unavailable for *FP4/W4* only (`dev/research/moe_opus.md`,
  `moe_kimi.md`; MoE NOTES L889). Note also that a Triton/cuBLAS sweep already covers m≤32 well; this is an m≥64 item.
- **Venue** local (import + JIT feasibility, no wgmma needed) then check (timing) — but only if the lab shows a win.

#### XD3 — Reduce split-K inside the epilogue (CUTLASS universal stream-K, example 47) instead of a second kernel

- **Targets** qkv m=128 (`splitKreduce` 2.8 µs = 17.3 % of the shape), pooler m=128 (3.3 µs = 13.9 %).
- **Mechanism** stream-K assigns each CTA a contiguous slice of the *total* MAC work, so the reduction happens in the
  finishing CTA's registers/first-wave partials rather than a global fp32 workspace plus a reduce kernel. CUTLASS's
  example 47 (universal stream-K, SM90) and the `lt` route already built for `poo128` both implement pieces of this.
- **Why it beats us** the reduce kernel is pure overhead on a shape where the main GEMM is 13.0 µs; the cheapest fix is
  to route to the existing non-split-K `lt` variant (already compiled, precision already checked: `err 1.1e-04`), and
  the *general* fix is to stop paying a separate launch whenever a bucket picks split-K.
- **Gain** +0.6 % (qkv) + 0.5 % (pooler) on bf16 → overall +0.3 %.
- **Effort/risk** S (table change) / low. **This is backlog B2/B3** — re-listed, not new.
- **Rules** none.
- **Tried before?** Assigned (B2, B3). The *stream-K* mechanism itself was measured in MoE and was neutral-to-worse
  (hybrid stream-K K2 balanced 0.96–0.98 but was no faster; pure stream-K 5–17 % slower — MoE NOTES L1176–1181). That
  result is about a *persistent* MoE kernel with a tail; it does not transfer to a 13 µs cuBLAS GEMM whose alternative is
  a 2.8 µs reduce kernel.
- **Venue** check.

### E. All five

#### XE1 — Instruction-cache diet (the cheapest per-shape win on the small shapes)

- **Targets** attention sd1/sv1/fd1 (SL decode 36 KB of SASS), attention verify (124–125 KB), MoE bs256 K1 (75 KB).
- **Mechanism** specialised compact kernels per route (decode-only: no VER/push/ncl paths, rolled loops, no 64-bit
  division subroutines), which is exactly the R12-2 compact-SL plan; and for MoE, splitting the bs256 template
  instantiation so the cold path is not in the same code object.
- **Why it beats us** M6: 32 KB ≈ +2 µs, 128 KB ≈ +31 µs cold; a 6.1 µs kernel paying 1–2 µs of cold icache is a 20–30 %
  tax on the shape. The R12-1 lab's hypothesis (1) is "cold − codewarm ≥ 1.0 µs at sd1 and fd1" — that is a direct
  measurement of the prize.
- **Gain** attention +1.5–3 %, MoE +0.5–1 % (bs256 only) → **overall +0.5–0.9 %**.
- **Effort/risk** M / low (mechanical once the split is decided; the risk is that the compact kernel loses a config).
- **Rules** none.
- **Tried before?** The hypothesis is written down (attention NOTES L47, R12-1 hypotheses) and the MoE lab measured the
  32/128 KB costs, but no compact kernel has been built. Related and different: the R11 instruction *budget* work cut
  instructions per tile without cutting code size.
- **Venue** check (the cold-replay harness already measures cold vs codewarm vs warm).

#### XE2 — The Hopper free-win bundle (see §5): `__grid_constant__`, explicit smem carveout, cluster scheduling policy

- **Targets** every kernel with a big params struct or a cluster launch.
- **Mechanism** three one-line launch/declaration changes, none of which alters a single instruction's semantics.
- **Gain** +0.1–0.5 % overall, mostly on the small shapes; the value is that it is nearly free and it removes a source of
  run-to-run variance (the carveout heuristic) that makes A/B comparisons noisier than the effects being chased.
- **Effort/risk** S / very low.
- **Tried before?** None of the three is present anywhere in `problems/` or `dev/` (grep counts in §5).
- **Venue** check (batch all three into one run, with a paired in-run A/B so a ±1 % effect is measurable).

#### XE3 — Lossless compression beyond the current 12-bit format (DFloat11 / ZipNN)

- **Targets** bf16 m=1/m=8 shapes; MoE is already 4-bit so there is nothing there.
- **Mechanism** DFloat11 (exponent-split, ~70 % of BF16 size at 100 % accuracy) and ZipNN (per-tensor codec choice:
  byte-group entropy coding vs delta) are the two published designs. The repo already ships `cz7`/`lzk` at 12 bits per
  weight, which is 75 % of BF16 — i.e. already better than DFloat11's 70 % and with a 3.9 TB/s decoder.
- **Why it beats us** it does not: at 12 bits there are 4 bits per weight left, and each one costs decoder instructions
  on a kernel that is already at 1.38–2.1×. 11 bits would save 8 % of the weight bytes on the two smallest loads, which
  are not where the board's 20 % gap is.
- **Gain** +0.5–1 % bf16 at best → overall +0.2 %; **not recommended**.
- **Effort/risk** M / medium.
- **Tried before?** Shipped (cz7 12-bit + `lzk`); `dev/compress/NOTES.md` has the format and the decoder rate. The
  remaining idea (per-tensor codec selection) is new but small.
- **Venue** local measurement of bytes vs decode cost first; do not spend a judge run.

#### XE4 — One shared GEMM engine for four problems (strategic, not this week)

- **Targets** lsk/lzk (bf16), `moe_gemm` (NVFP4), `ckw` (prefill), K2 (decode) — four hand-written families that all do
  "stream a big weight, multiply, reduce".
- **Mechanism** generate the tile from CUTLASS 4.x's CuTe DSL (present in the image) with per-problem epilogues, instead
  of maintaining four engines. This is what ThunderKittens/CuTe DSL are for, and it is the only way the *nearby-shape*
  risk (m=192 at 0.93×, bucket edges m=33/129/257 at 0.95×) gets fixed once rather than per family.
- **Gain** no board gain this week; risk reduction on the final review's nearby-shape rerun, which the challenge says
  can move positions.
- **Effort/risk** L / medium.
- **Tried before?** No. Worth a design note, not a round.
- **Venue** after the current round.

### F. prefill_layer (off the overall board)

#### XF1 — Fused W4A16 GEMM instead of the per-call NVFP4→BF16 dequant scratch

- **Targets** turn-4 sliding (331.9 µs = 14.7 % of the shape), turn-4 full (441.8 = 11.8 %), first turn (372–407).
- **Mechanism** `_dequant_p_kernel` materialises the whole touched-expert weight set at BF16 into scratch every call,
  then the GEMM reads it: a 2× weight-sized write+read inside the timed call. Marlin's pattern (dequant in registers,
  fused into the GEMM's weight tiles) removes the round trip; prefill's own `ckw` already reads packed NVFP4.
- **Gain** ~6 % prefill, **0 % overall** (off the board).
- **Effort/risk** L / medium.
- **Rules** prepare-time dequant is forbidden (wider weights); in-kernel dequant is explicitly allowed.
- **Tried before?** **Backlog P1**, not started. `ckw`'s history (decode-once NVFP4 RS-wgmma) shows the machinery works.
- **Venue** check (prefill only), after the on-board work.

#### XF2 — `_boundary_kernel` at 1.3 TB/s (536 MB/call)

- **Targets** first-turn shapes (824.9–846 µs, 4.8–8.4 % each).
- **Mechanism** fold the residual/post-norm/pre-norm/moments into the o/unpooler epilogues (the decode `fuse_boundary`
  idea, which lost there but prefill's shapes are much larger so the serialisation argument is weaker); at minimum keep
  the 268 MB fp32 `s1` intermediate in bf16.
- **Gain** ~3 % prefill, **0 % overall**. **Backlog P2**.
- **Effort/risk** M / medium (the decode version of the same fold lost; prefill's shapes are larger, so the serialisation
  argument is weaker but not absent).
- **Rules** none; all inside the timed call.
- **Venue** check.

---

## 4. Top 15 by risk-adjusted overall-board gain per unit effort

Effort points: S = 1, S–M = 1.75, M = 2.5, L = 5 (the scale used in `OVERHEAD_SWEEP`, with S–M interpolated).
"Board Δ" is the geomean gain on that problem's own board; "overall Δ" is `board/4` (or `(a+b)/4` when an item pays on
two boards); "P" is the probability the item lands at all, and the rank uses `overall Δ × P / effort`. Items already
assigned in `BACKLOG_2026-10-27.md` are flagged in the last column and ranked anyway so the ordering is complete.

| # | id | idea | problem(s) | board Δ | overall Δ | P | effort | ratio | dup |
|---|---|---|---|---|---|---|---|---|---|
| 1 | XB1 | one ≥8 KB bulk copy per stage + wgmma consumer (r20 generalised) | MoE, decode | +27–32 %, +10–14 % | **+9–11 %** | 0.75 | L | **1.50** | in progress (r20) |
| 2 | XA1 | per-warpgroup stage ring → softmax/PV ping-pong | attention, decode | +5–7 %, +1–2 % | +1.3–1.8 % | 0.70 | M | 0.43 | — |
| 3 | XB2 | fold combine into K2's epilogue, both boards | MoE, decode | +1.5 %, +1.9 % | +0.85 % | 0.85 | S–M | 0.41 | M1, D1 |
| 4 | XA2 | page-offset table: cut 490/528 loader instructions | attention | +2–4 % | +0.5–1.0 % | 0.80 | M | 0.30 | — |
| 5 | XB4 | K2 stage-byte/lane sweep (3.0 vs K1's 3.78 TB/s) | MoE, decode | +2.5–3.5 % | +0.7–1.0 % | 0.60 | S–M | 0.29 | — |
| 6 | XB3 | bs256/128 occupancy (221 regs, 12 %, 46 % DRAM) | MoE, decode | +3.6 % | +0.9 % | 0.60 | M | 0.22 | — |
| 7 | XE1 | icache diet: 36 KB SL, 124 KB verify, 75 KB MoE K1 | all | +1.5–3 %, +0.5–1 % | +0.5–0.9 % | 0.60 | M | 0.21 | — |
| 8 | XD2 | measure in-image bf16 GEMMs (`deep_gemm`, `flashinfer`) at m≥64 | bf16 | 0–8 % | +0.8 % (if it lands) | 0.25 | S | 0.20 | — |
| 9 | XA3 | in-cluster / last-CTA split-KV merge | attention, decode | +2–3 % | +0.5–0.75 % | 0.60 | M | 0.14 | A2 |
| 10 | XB5 | dequant in registers (Marlin) for m<64, once for m≥128 | MoE, decode | +1–3 % | +0.25–0.75 % | 0.50 | M | 0.10 | — |
| 11 | XD1 | weight-stationary ring + x multicast at m=128/256 (W4) | bf16 | +3–4 % | +0.9 % | 0.50 | L | 0.09 | — |
| 12 | XC1 | boundary in a dedicated warp (only if O3 shows gaps) | decode | +1–2 % | +0.3 % | 0.40 | M | 0.05 | — |
| 13 | XE2 | free-win bundle (§5) | all | +0.2–0.5 % | +0.1–0.2 % | 0.30 | S | 0.05 | — |
| 14 | XC2 | megakernel with dynamic tile dispatch | decode | +2–3 % | +0.5–0.75 % | 0.35 | L | 0.04 | — |
| 15 | XF1 | fused W4A16 GEMM (no dequant scratch) | prefill | +6 % | 0 (off board) | 0.60 | L | 0 | P1 |

Not ranked: XD3 (dup B2/B3, +0.3 %), XE3 (compression, +0.2 %, not recommended), XE4 (strategic), XF2 (dup P2, off board).

**If the H200 session is short, do these three in this order: XB1 (geometry only — the ≥8 KB stage first, wgmma
consumer second), XB2 (one change, two boards), XA1 (the only attention item with double-digit upside).** The ratio
column answers "what can be finished today"; the absolute column answers "what decides the board".

**Caveat on #1.** XB1's +9–11 % overall is the plan's own "all shapes at 3.7 TB/s = 2.518×" estimate, not a new
measurement. It is the only item in this file whose down-side is bounded by *doing nothing* — r20's checks already
return 1.927–1.933× on the untouched board.

---

## 5. Hopper free wins

Ordered by (expected gain)/(risk), all of them one-liners and all inside the timed call.

| id | what | present in repo? | expected | why |
|---|---|---|---|---|
| FW1 | `__grid_constant__` on the big params structs (the five `struct Params` kernels in the attention file: `sl`, `wv8`, `wv9`, `wv9t`, `bnd`) | **0 uses** | 0–0.5 µs on the small shapes | guarantees the param blob is read from the constant bank rather than copied per thread; matters for structs that are addressed or larger than 4 KB |
| FW2 | `cudaFuncAttributePreferredSharedMemoryCarveout`, set explicitly per bucket | **0 uses** | 0–0.3 %, mostly variance | removes the driver's per-launch L1/smem heuristic. The real value is reproducibility: two runs of the same bucket currently may get different carveouts, which is part of why ±1 % A/Bs are noisy |
| FW3 | `cudaLaunchAttributeClusterSchedulingPolicyPreference = Spread` on the cluster kernels | **0 uses** | 0–2 % on 8–15-cluster kernels | with 132 SMs and 8–15 clusters of 8, the default `LoadBalancing` packs clusters onto the same GPCs (and therefore the same L2 partitions); `Spread` distributes them. One extra launch attribute next to the existing `cudaLaunchAttributeClusterDimension` — cheap to A/B |
| FW4 | one-wave grid audit: `cudaOccupancyMaxActiveClusters` per bucket, assert grid ≤ SMs × CTAs/SM | used (580 files) but not asserted | finds bugs, not speed | the R9 notes record a real instance: "LOADONLY 2.8 TB/s ran 2 waves". A 2-wave grid on a 3 µs kernel costs a full extra round trip |
| FW5 | `mbarrier.try_wait.parity` → `test_wait` + `__nanosleep(20)` on the already-passed fast path | used, spin form | 0–0.5 % | Hazy's measurement: an async barrier costs ~60 ns even when already passed; the spin form pays it on every arrival |

Checked and **rejected** (do not spend a run):

- `cudaGraphInstantiateFlagUseNodePriority` / `cudaLaunchAttributePriority` — all five boards replay one stream; priority
  only reorders concurrent work, so it is a no-op. (`0 uses`, correctly.)
- `cudaLaunchMemSyncDomain` / remote memsync domains — no NVLink peers in the timed call.
- `cudaLimitMaxL2FetchGranularity` — a **device-wide** limit, not a per-launch one: set inside our call it persists into
  the next replay, including SGLang's, so it can change the *other* side of a paired ratio. That is exactly the class of
  device state we should not touch. It would also not help: the KV rows are 64 B and the pages are scattered, so a
  coarser fetch would pull rows this CTA did not ask for.
- `cudaGraphUpload` / instantiate flags — affects the first launch only; replay is what is timed.
- `cudaStreamSetAttribute` sync policy, `cudaFuncAttributeRequiredClusterWidth` — no effect on a captured graph.
- Clock locking / power hints — outside the timed call and explicitly not ours to touch.

---

## 6. L2 access-policy windows: the verdict

**Short answer: in-call, yes and already done; cross-call, no — both illegitimate and ineffective.**

1. **Legitimate, already in use.** Setting a policy *inside* the timed call is ordinary work: `createpolicy.fractional
   .L2::evict_first` is already emitted in the three streaming kernels (`cand_r19_fc.py` MoE, `cand_o10k_cz_frozen.py`
   decode, `dev/r11/cand_r11_b.py` bf16 — grep hits in all three), and `evict_last` in two of them. It is per-call,
   input-independent, and does not observe the harness. Nothing to fix.
2. **`cudaStreamSetAttribute` + `accessPolicyWindow` inside the call** is equally legitimate: the window is attached to
   the stream for the duration of the replay, has no effect outside it, and is not derived from `data`. It is not worth
   much here, though: `evict_first` on the weight stream is the only direction that helps, and the MoE experiments
   measured it neutral-to-worse (the "do not repeat" list in the backlog).
3. **Cross-call persistence is not legitimate.** Two forms exist and both should be refused:
   (a) `cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize)` + a window installed in `prepare()`, so weights or the KV
   window stay resident across replays. This exists to defeat a documented harness property — TASK.md states "Every
   timed replay starts with a cold L2: the judge reads a buffer larger than L2 just before it". Defeating that is
   tampering with the timing methodology, which the rules prohibit independently of any per-call caching question.
   (b) relying on buffer state from an earlier call — the same clause covers it ("don't cache anything derived from
   `data`").
   It is also *ineffective*: the flush buffer is larger than L2, so a persisted window cannot survive it, and the
   set-aside would shrink the normal partition for everything else, making the cold replay slower.
4. **`L2::cache_hint` on `cp.async`** is a separate matter: it faulted on the judge (illegal instruction) and must not be
   reintroduced. `createpolicy` + `ld.global.L2::cache_hint` is the form that works, and that is what the repo uses.

One nuance worth recording: the sliding attention window *does* fit in L2 (2,048 × 2 heads × 64 B × 2 = 0.5 MB per
request), so an in-call `evict_last` window over the KV rows could in principle help the 16 query heads' re-reads — but
the kernel already shares those rows in `smem` per KV head, so the L2 re-read factor is small. Expect ~0; do not spend a
run on it.

---

## 7. Mapped and rejected (so nobody rebuilds it)

| library / technique | verdict for us | reason (verified) |
|---|---|---|
| **FlashInfer** (`BatchDecodeWithPagedKVCacheWrapper`, `plan()`) | not callable | `plan()` needs a host copy of lengths and a reused plan corrupts on fresh lengths; XQA path needs page 16–128, we are page 1 (attention NOTES L701, `dev/research/attention_opus.md` L16, L112) |
| FlashInfer `mm_bf16_fp4`, `mm_bf16` | FP4 path SM100/120 only; **`mm_bf16` unmeasured** → XD2 | `moe_opus.md`/`moe_kimi.md`; the BF16 entry point has no such restriction and has never been timed |
| FlashInfer cascade / POD attention | **invalid** | skips keys by block/weight; the attention rules require every key in the window |
| **FA3** | callable, and already beaten | FA3-h128 was the r2 winner at 160.96/295.98 µs; our wgmma kernel is now 106.46/194.97. Its *ping-pong idea* is still the live one (XA1) |
| **FlashMLA** | n/a | Hopper support was dropped in the 2026.09.30 release; hdim 64 + page 1 is not its case |
| **XQA** (TRT-LLM `decoderXQA`) | design source only | page 16–128; SPEC_DEC design already transplanted as wv9 (R3). Its last-arriver merge was measured slower (attention NOTES L405) |
| **FlashDecoding++** | partially valid | unified-max is the "lazy max" idea, measured 2–3 % **slower** here; split-KV reduction is XA3 |
| **LeanAttention** | valid for XA3 | cluster-scoped reduction of split partials; our merges are whole-grid |
| **Marlin / Machete** | design source only | Machete is not in the image (and not in NOTES at all). Marlin's int4 path cannot represent FP4 E2M1 exactly: E2M1's values are {0, 0.5, 1, 1.5, 2, 3, 4, 6} = {0,1,2,3,4,6,8,12} in half-units, and 12 > 7 ⇒ no int4 code × scale reproduces it. The *dequant placement* lesson is XB5 |
| **DeepGEMM** FP4 / `mega_moe` | SM100 only | MoE NOTES L889; its PDL + stage-block layout lessons are in XB1 |
| **CUTLASS** 3.x/4.x, examples 47/48–56 | valid | universal stream-K (47) → XD3; Hopper WS GEMM (48–56) is the template for XA1/XD1; CuTe DSL 4.8.0 is in the image → XE4 |
| **ThunderKittens** | substrate only | its value is the register-tile + pipeline abstraction for a megakernel (XC2), not a faster kernel by itself |
| **Mirage / MPK** | valid for XC2 | the "dynamic dispatch inside a fused kernel" mechanism is exactly what the failed megakernel lacked |
| **MegaFlux / Mixture-of-Kittens / Weave / ForgeMegakernel / Ada-MK / "One Megakernel is Not Enough"** | survey context + one rejection | the convergent megakernel lesson is dynamic work stealing + smem paging + per-chunk counters (→ XC2). **MegaFlux's hot-expert replication does not transfer here**: the existing `mkw` wide-tile path already runs hot experts at 128 pair-rows and only switches on when an expert has **> 32 pairs** (MoE NOTES L143–145), which no expert reaches below bs 256 — at bs32 the average is ~6 pairs/expert, so there is no hot expert to replicate. bs32's 1.520 is K2 + combine, not skew (see M3) |
| **no-bubbles (Hazy)** | valid, three parts | smem paging and per-chunk counters → XC2; "GEMV better on CUDA cores than tensor cores" and the ~1.3 µs graph-node launch → the m=1 shapes are already CUDA-core kernels (lsk), so nothing to move |
| **DFloat11 / ZipNN** | marginal | we already store 12 bits/weight losslessly (cz7), better than DFloat11's 70 %; see XE3 |
| **DSMEM / `setmaxnreg` / PDL / TMA** | already in use | grep hits in every board file; the open questions are *geometry* (XB1) and *overlap* (XA1), not availability |
| **SM100 features** (trtllm-gen, FA4, tcgen05) | n/a | judge is H200 (sm_90a) |

---

## 8. Sources and what each one actually gave us

Verified by fetching on 2026-10-27; the URLs that 404'd are listed at the end and were not used.

| source | what it contributed |
|---|---|
| FlashInfer, arXiv 2501.01005 (MLSys 2025) | the plan/workspace split and why it is disqualified here; cascade/POD is rule-invalid |
| FA3, arXiv 2407.08608 | ping-pong warpgroups, `wgmma.wait_group` discipline → XA1 |
| FlashDecoding++, arXiv 2311.01282 | unified softmax max (measured slower here) and split-KV reduction → XA3 |
| LeanAttention, arXiv 2405.10480 | cluster-scoped reduction of split partials → XA3 |
| ThunderKittens, arXiv 2410.20399 | register-tile/pipeline abstraction → XC2, XE4 |
| Mirage, arXiv 2405.05751; MPK, arXiv 2512.22219 | dynamic per-SM dispatch inside a fused kernel → XC2 |
| MegaFlux 2610.00671; Mixture-of-Kittens 2609.36070; Weave 2609.21483; ForgeMegakernel 2609.12379; Ada-MK 2605.11581; RaMP 2604.26039; "One Megakernel is Not Enough" 2610.35336 | 2026 megakernel cluster: dynamic dispatch, smem paging, per-chunk counters → XC2 |
| Hazy, "Look Ma, No Bubbles!" (blog + `HazyResearch/Megakernels`) | 1.3 µs graph-node launch, smem paging, ~60 ns barrier cost, GEMV-on-CUDA-cores → §5, XC2 |
| DeepGEMM README | Mega MoE, PDL, stage-block layout; FP4 kernels are SM100 → XB1, §7 |
| Marlin README; vLLM `csrc/quantization/machete/` | LOP3/PRMT dequant and the group-scale layout → XB5; Machete's absence confirmed |
| TRT-LLM `cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/` | XQA's page-table pre-decode and warp-per-(head, KV-block) split → XA2, XA3 |
| CUTLASS examples 47, 48–56 | universal stream-K → XD3; Hopper WS GEMM → XA1, XD1 |
| DFloat11, arXiv 2504.11651; ZipNN, arXiv 2411.05239 | lossless compression baselines → XE3 (we are already ahead) |

Dead links encountered (do not cite): `IST-DASLab/machete` (404), `sgl-project/sgl-kernel` (404), the NVIDIA PDL and
L2-persistence blog posts (404), arXiv 2311.01947 / 2402.11480 / 2504.14508 / 2504.11609 (wrong papers).
