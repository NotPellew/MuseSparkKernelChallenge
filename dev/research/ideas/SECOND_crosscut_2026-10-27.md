# Cross-cut idea list — independent second opinion

2026-10-27 · second verifier · scope: `dev/research/ideas/IDEAS_crosscut_2026-10-27.md` against the five board
rows, `problems/*/NOTES.md`, the five per-problem idea files, the judge profiles, the backlog and the rules in
`TASK.md`/`AGENTS.md`. Read-only except this file. No GPU, no `okc`, no ssh. I did not read any other
`VERIFY_*`/`SECOND_*` file. Where I say "overall" I use the crosscut's own `own-board / 4` yardstick; that model is
itself unverified — see §0.1.

## 0. Bottom line

1. **The board arithmetic is right; the weighting model is not.** Attention and bf16 are six-load boards with a
   46:16 sliding:full weight inside a load, not flat 12-/30-shape geomeans, and the overall board is not documented
   as a flat four-way geomean. The per-shape conclusions move by up to ~1.6×.
2. **§0 is wrong on both numbers that set the file's priority.** MoE is **58 %** of `decode_layer` at d16s/d32s and
   **34–35 %** at full, not 78–79 % (the 78–79 % is PDL-inflated profile rows divided by the scored wall). And
   "decode has no independent lever" ignores the projections: 16–39 % of the call at 1.5–3.1 TB/s, priced at
   **+5.0 % decode** in `IDEAS_decode` I1.
3. **XB1 is mispriced.** r20a/r20b's 1.927–1.933× were `timed = FC` with wsk **off** — the old board path. The
   wsk K1-alone ran at **1.75–2.09 TB/s** vs the board's 3.0–3.1. The TMA rate card is real; the engine is not
   built; and +27–32 % MoE is the sum of three plans (engine + bs256 + bs1), not one. Corrected **+3.5–6 % overall,
   prob ≈ 0.4**, not +9–11 % at prob = 0.75.
4. **Four ideas are dead on the record, not on arithmetic:** XA1 (both FA3 overlaps — OVL and PP — built and
   measured slower), XC1 (finding contradicted by decode I1/I2), XC2 (closed by decode I12), XB4 (TMA rate card
   applied to a register-LDG ring). FW1 (`__grid_constant__`) is present 78× in the repo, and the closest
   comparison (a lab build carrying it) is **+2.5 µs (+10 %) worse** at full B1 — confounded, but not a win.
5. **What survives is still useful, but the rank order changes.** The crosscut's best items are the r20 producer
   test (XB1), bs256 2-CTA/SM (XB3), the MoE combine fold (XB2), the loader address math (XA2), and the cheap
   in-image BF16 measurement (XD2). Two omitted per-problem items are bigger than most of the file: **decode
   projection bandwidth** (+5.0 % decode) and the **MoE bs1 tile** (+2.7–4.8 % MoE).

### 0.1 How "overall" is computed here, and why it is not settled

The crosscut's "+4 % on one problem ≈ +1 % overall" assumes the overall board is a flat four-way geomean of the
four decode-step boards. That is **not documented, and I could not reproduce it**:

| board | ours | leader | to first | our rank / entries |
|---|---|---|---|---|
| bf16_proj | 1.3665 | 1.6367 | +19.8 % | **234 / 1149** (20th pct) |
| attention_decode | 2.1278 | 3.0316 | +42.5 % | **111 / 866** (13th pct) |
| moe_w4a16 | 1.930 | 2.6196 | +35.7 % | **221 / 909** (24th pct) |
| decode_layer | 1.7944 | 2.3986 | +33.7 % | **166 / 789** (21st pct) |
| prefill_layer | 1.4652 | 2.0252 | +38.2 % | 196 / 515 (own board; excluded from overall) |

- `TASK.md` L128 says the overall board "ranks by how much your best runs together would speed up a decode step",
  which fixes the set (bf16, MoE, decode, attention; prefill has its own scored board but is not in this aggregate)
  but not the weighting.
- Root `NOTES.md` L519 records the opposite behaviour at an earlier sitting: it "ranks by 'rank across the
  problems' … our weakest ranks (then MoE 285, decode 191) dominate".
- Our overall rank is **166**. Joining the five leaderboard JSONs by team and scoring the 721 teams that appear on
  all four decode-step boards gives 130 for an equal-weight geomean, 121 for sum-of-ranks, 122 for mean percentile
  and 84 for weakest-link — none is 166, so the real aggregate is weighted in a way the published rows do not
  expose (the `value` column is not a per-call time: 3535 for a 1803 µs baseline).

Consequences I do use: the **ratio gap and the rank deficit point at different problems** — bf16 has the smallest
ratio gap (+19.8 %) but the worst rank (20th percentile) because its field is dense, attention the reverse; and an
item that pays on two boards is worth more than the same gain on one (the projection GEMV is shared by decode and
bf16). So I keep the /4 model only so the numbers are comparable with the file under review, and I report the
own-board gain for every item.

## 1. Verdict table

`Gain` = corrected own-board gain, `ov` = own-board/4. `pri` = priority: **P1** = do it in the 10-28 H200 session or
the next check window; **P2** = this round, after the P1s; **P3** = later, or only once a named prerequisite lands.
`prob` = my probability it lands at the corrected gain. Effort S/M/L. Venues: **local** = RTX 5070 Ti sm_120,
correctness only (no wgmma); **check** = one `okc check`, costs daily quota; **H200** = `h200/DEV_SESSION_2026-10-28.md`.

### attention / MoE

| id | claim | verdict | corrected gain | pri | prob | venue |
|---|---|---|---|---|---|---|
| XA1 | per-WG ring → softmax/PV ping-pong, +8–15 % full | **ALREADY-TRIED** (both effects built; slower) | 0–2 % / 0–0.5 % | P3 | 0.1 | none — do not build |
| XA2 | loader 490 address instr → +2–4 % attention | **PARTLY** | +1.0–1.6 % / +0.25–0.4 % | P2 | 0.6 | check (fv32 first) |
| XA3 | in-cluster / last-CTA split-KV merge, +2–3 % | **VERIFIED, ALREADY-ASSIGNED (A2)** | +1.5–2.5 % / +0.4–0.6 % | P2 | 0.6 | do not duplicate Opus; check + H200 cluster timing |
| XB1 | one ≥8 KB bulk copy/stage + wgmma consumer, MoE +27–32 % | **PARTLY** (gain is three plans; "vehicle exists" wrong) | MoE +10–20 %, decode +5–9 % / **+3.5–6 %** | **P1** | 0.4 | H200 r20c lab → check |
| XB2 | fold combine into K2, MoE +1.5 %, decode +1.9 % | **PARTLY** (decode number refuted; MoE already tried) | MoE +1.4–2.2 %, decode +0.27 % / +0.4–0.6 % | P2 | 0.5 | one check (MoE only) |
| XB3 | bs256/128 occupancy, 221 regs/12 %/46 % DRAM, +3.6 % | **PARTLY, duplicate MoE I1** | +2.1–3.1 % MoE / +0.5–0.8 % | **P1** | 0.45 | H200 K1-alone lab → check |
| XB4 | K2 stage-byte/lane sweep, +2.5–3.5 % MoE | **WRONG mechanism** | 0–2 % MoE / 0–0.5 % | P3 | 0.2 | drop as scoped; real version = MoE I6 inside XB1 |
| XB5 | register vs smem dequant per bucket, +1–3 % | **PARTLY / diagnosis backwards** | 0–1.5 % MoE / 0–0.4 % | P3 | 0.3 | H200 + check, and only after XB3 |

### decode / bf16

| id | claim | verdict | corrected gain | pri | prob | venue |
|---|---|---|---|---|---|---|
| XC1 | no independent decode lever; boundary warp +1–2 % | **WRONG finding; boundary idea ≈0.4 %** | 0–0.4 % decode / ~0 | P3 | 0.2 | O3 timeline first; do not build |
| XC2 | megakernel with dynamic tile dispatch, +2–3 % | **PARTLY / closed by decode I12** | 0–1 % decode / 0–0.25 % | P3 | 0.1 | none before decode I1 |
| XD1 | weight-stationary ring + x multicast at m=128/256, +3–4 % bf16 | **PARTLY** (gain column vs target list inconsistent) | +3–6 % bf16 / +0.75–1.5 % | P2 | 0.3 | H200; cheap half first (BN 128/256, S=2) |
| XD2 | measure in-image BF16 GEMMs at m≥64 | **VERIFIED as a cheap measurement** | 0–8 % bf16 / 0–2 % | **P1** | 0.2 | H200 10 min (record prepare/JIT) |
| XD3 | in-epilogue/stream-K reduce instead of splitKreduce | **PARTLY, duplicate B2/B3** | +0.1–0.15 % bf16 / +0.03 % | P3 | 0.3 | already in flight (r12) |

### all / prefill / free wins

| id | claim | verdict | corrected gain | pri | prob | venue |
|---|---|---|---|---|---|---|
| XE1 | icache diet, attention +1.5–3 %, MoE +0.5–1 % | **PARTLY** (measured 3–10× smaller) | att +0.3–0.8 %, MoE +0.1–0.2 % / +0.1–0.25 % | P3 | 0.4 | check (cold-replay harness) |
| XE2 | FW1–FW3 bundle, +0.1–0.5 % overall | **PARTLY / WRONG on FW1** | 0–0.2 % / 0–0.2 % | P3 | 0.2 | one check, paired A/B only, without FW1 |
| XE3 | DFloat11/ZipNN beyond 12-bit | **VERIFIED as "do not do"** | ≤+0.2 % / ≤+0.05 % | P3 | 0.1 | none |
| XE4 | one shared GEMM engine for four problems | **VERIFIED as strategic, not this week** | 0 this week; nearby-shape risk only | P3 | — | after 10-28 |
| XF1 | fused W4A16 instead of dequant scratch, ~6 % prefill | **VERIFIED, off the overall board; already backlog P1** | +5.7–6.3 % prefill / not in overall | P3 | 0.6 | H200 (ckw cp.async ring) → check |
| XF2 | boundary kernel at 1.3 TB/s, ~3 % prefill | **PARTLY, off the overall board** | +1–2 % prefill / not in overall | P3 | 0.5 | H200 micro at T=16384 |
| FW1 | `__grid_constant__`, "0 uses", +0–0.5 µs | **WRONG** | 78 repo uses; closest build **+2.5 µs (+10 %) worse** at full B1 (confounded) | P3 | — | do not ship as a gain |
| FW2 | smem carveout, "0 uses" | **VERIFIED absent** | unmeasured; variance claim unproven | P3 | 0.2 | one paired check at most |
| FW3 | cluster scheduling policy, "0 uses" | **VERIFIED absent** | 0–2 % claimed, unmeasured | P3 | 0.2 | one paired check at most |
| FW4 | one-wave grid audit | **VERIFIED used (456 source files)** | finds bugs, not speed | P3 | — | free diagnostic |
| FW5 | `test_wait` + `__nanosleep(20)` | **VERIFIED already used** (`__nanosleep` 535 files, `try_wait` 469) | 0–0.5 %, unmeasured | P3 | 0.2 | cheap paired check |

No idea in the file reaches **RULE-RISK**: every surviving one is in-call, keeps the reference precision, and touches
no harness state. The only rule-adjacent item the survey is associated with (packed f16x2 / no-max softmax) is not in
the file at all — see §4(d) and §8.

## 2. The load-bearing measurements (M1–M7)

- **M1 — VERIFIED, with two corrections.** The rate card is real and is at `problems/moe_w4a16/NOTES.md`
  **L115–125** (table) and **L126–129** (cost model), not L100–118. 1 lane × 2 KB = 2.38/2.33 TB/s; 8 lanes = 4.40;
  1 lane 4/8/32 KB = 4.14–4.41; cp.async 4.38–4.41; ldg 4.31–4.37; 128-B rows 28.4–50.6 ns. The cost-model line says
  **2** independent issuers or 8 lanes, not 4. It is measured on the H200 judge (r20b `78ea6fad54d24821`); the same
  lab on sm_120 was DRAM-bound at 0.84 TB/s. Crucially, it explains the *TMA* rings (r14 BK, r15 PT, r20 wsk), **not
  the board's ~3 TB/s register-LDG rings**, whose cap is the scoreboard/latency issue in §XB4.
- **M2 — VERIFIED.** Full v16 is ~61–67 % of DRAM and issue-bound; the pipe mix (XU 43, ALU 48, FMA 23, LSU 19,
  tensor ~21, issue 57) is the attention NOTES instruction budget. The conclusion "more bandwidth is not the lever"
  holds.
- **M3 — mostly VERIFIED, byte count slightly off.** bs32 K1 is 78.3 µs for ~301.5 MB = 3.85 TB/s (the per-problem
  table), not 296 MB/3.78. The profile's K1 row is PDL-inflated: at bs256 the profile's rows sum to 480 µs while the
  scored wall is 300.06 and the profiled wall is 357.7. Use the per-problem table for kernel rates.
- **M4 — VERIFIED.** 91.17 → PDL 88.24 → PDL+32 KB 80.98; sum of isolated stages 84.00. The chain is below the sum,
  so launch-only work is ≤1 µs. This does not bound projection bandwidth.
- **M5 — number VERIFIED, framing too strong.** qkv128 16.17 µs = 37.75 MB / 16.17 = 2.33 TB/s; pooler 23.82 =
  2.82; unpooler 19.18 = 3.5. But the shape is not "a plain dense GEMM with no excuse": it carries a split-K
  reduce (2.8 µs), and at m=256 the shapes are FLOP-bound (`sol` 9.77/17.37 µs). The per-problem bf16 byte model's
  x re-reads are L2 hits, not DRAM — the weight stream is the lever, and the crosscut is right about that.
- **M6 — probe VERIFIED, transfer refuted.** `dev/h200_lab/RESULTS.md`: 32 KB ≈ +2 µs, 128 KB ≈ +31 µs cold,
  +11–13 µs on a second launch. But the R12-1 lab measured our own cold−codewarm icache component at **0.13–1.31 µs
  per shape** (sd1 0.26, fd1 0.32, fv16 1.31), not 1–2 µs on a 6 µs kernel. The straight-line probe does not
  transfer to graph replays that reuse the code.
- **M7 — plausible.** The sd1 decomposition (seq 0.80, page table ~0.35, KV land 2.02, tiles 3.07, merge 4.64,
  store 5.86) supports ~2.5 µs of dependent DRAM/code; "3.5" is the top of the range.

## 3. Idea-by-idea

### A. attention_decode

**XA1 — split the stage ring per consumer warpgroup (FA3 ping-pong). ALREADY-TRIED (both effects).**
The structural premise is **right**: `wv9` has "one barrier triple per stage (landed / full / empty)", one ring, and
both consumer WGs (one per kv head) wait on the same `full[s]` and each thread arrives on `empty[s]`
(`problems/attention_decode/cand_r11_frozen_b.py` L5548 "one barrier triple per stage (landed / full / empty)",
`mb_init(fullb/emptyb)` at L5893–5894 with `emptyb` count `256 + 32*NTR` = both consumers + the transposer,
`mb_wait(fullb(st_))` at L6319/6325, `release = mb_arrive(emptyb(stg(k)))` at L6331). So they do
enter each phase together, exactly as the crosscut says. What is not right is the step from that to +8–15 %:

1. **Both effects a per-WG ring could buy have already been built and measured.** FA3's *intra*-WG overlap is
   `MODE 1 OVL` ("QK(k) and PV(k−1) in flight together; wait<1>; softmax(k); wait<0>; release k−1") and FA3's
   *inter*-WG ping-pong is `VAR 256 PP` (`bar.sync 3+kh, 256` / `bar.arrive 4-kh, 256`, WG1 pre-arrives so WG0 goes
   first) — both in `cand_r9_lab7.py`. R9-3 measured both **slower** than the board's `MODE 0 SYNC`:
   fB16 sync 132.83 / ovl 133.76 / ovl+pp 134.46 / sync+pp 142.50; fB32 250.30 / 253.25 / 255.20 / 270.24;
   ovl+pexp+pp+fmask 153.47 / 294.78 (`problems/attention_decode/r9/profiles/cand_r9_lab7.2acd2b3032bc43ca.log`).
2. **The profile says there is almost nothing to recover.** fB16 `sync/prof/fmask`: consumer wait **222**, QK 280,
   softmax+pack **1514**, PV 504, consumer total **2539**; loader 2420 (wait 523, issue 1613); transposer 2480. The
   ring wait is 8.7 % of the consumer, and once it is gone the transposer (2480) is the binding role, so the absolute
   ceiling for *any* consumer-side de-phasing is 2539/2480 = **+2.4 %** — and OVL, which is supposed to overlap the
   MUFU-heavy phase with tensor work, made softmax+pack **worse** (1749 vs 1514) while PV fell to 11. Overlap moves
   the time into the softmax; it does not remove it.
3. The one thing not literally built — two physically separate rings fed by two loader stage-sets — doubles KV smem
   (or halves `ST`) and makes the loader, already 2420 cycles/tile at 1613 issue, interleave two rings.
4. **The "ptxas hoisted `wgmma.wait_group 0`" evidence is a mode artefact.** The board's frozen configs are
   `s8/(128, 4, 2, 0, 0)` at fB16 and `s4/(128, 4, 2, 0, 0)` at fB32 — the fourth field is `MODE = 0`, whose source
   comment is literally "QK -> wait -> softmax -> PV -> wait -> release". So the missing overlap in the SASS is the
   selected mode, not compiler misbehaviour, and the team already picks `MODE 1` where it wins: fB1 is
   `s132/(64, 6, 2, 1, 0)`, i.e. OVL (lab 21.8 µs vs board 24.96). Overlap is on the shapes where it pays and off
   where it does not; there is no unclaimed overlap left.

Corrected gain **0–2 %** (hard ceiling 2.4 %, and the two measured proxies are −0.5…−7 %), prob 0.1. Do not build.

**XA2 — loader address math. PARTLY.**
The census is right: 522 instructions/tile/warp, 32 `LDGSTS` + ~490 address instructions (NOTES L110–111). The
per-problem file prices the same change (522 → ~120) at **+1.6 %** with −5 µs at fv16 and −9 µs at fv32
(`IDEAS_attention` IDEA 2); the crosscut's +2–4 % roughly doubles it. The "removing the loader entirely = 9–12 %"
is a ceiling, not the issue share, and the loader is not the sole binder (transposer 2,014 cycles, consumers
2,540). Corrected attention +1.0–1.6 %, overall +0.25–0.4 %, prob 0.6. Cheap and low-risk: local address-equality
check + one `okc check`, fv32 first (largest signal).

**XA3 — in-cluster split-KV merge. VERIFIED but already assigned (A2).**
The merge rows are real: `sl_merge` 2.5, `wv_merge` 2.6/5.2, `merge_tu` 10.5/11.7 µs. The per-problem attention
file's idea 4 (B1 split-count cut + in-cluster merge) is +2.9 %, and the crosscut's "remainder of the sweep's
4.0 %" at +2–3 % is a fair haircut. This is **backlog A2, Opus attention**; list it for completeness, do not
double-count it. Corrected +1.5–2.5 % attention, overall +0.4–0.6 %, prob 0.6. Venue: check (all shapes) + H200 for
cluster timing. Note the "XQA last-arriver merge was slower" caveat is about a whole-grid merge; a ≤8-CTA cluster
merge is a different bound.

### B. muse_moe_w4a16 (+ decode_layer)

**XB1 — one ≥8 KB bulk copy per stage + wgmma consumer. PARTLY; the #1 rank is not supported as stated.**
Three separate corrections:
1. **"r20's first checks already returned 1.927–1.933× (no regression), so the vehicle exists" is wrong.** Both
   were `timed = FC`, i.e. the old board path with wsk off (`problems/moe_w4a16/NOTES.md` L85–86, L104, L115).
   The wsk K1-alone was **1.75–2.09 TB/s** vs the board's 3.00–3.11 at bs16/32, and the best wsk FULL was +42.7 µs
   (V4, bs16) / +66.5 µs (V6, bs32) vs the board. Nothing has yet beaten the board.
2. **The gain is three plans, not one.** `IDEAS_moe`'s engine plan (I7 consumer diet + I6 K2 first, or I8) is
   +10–21 %; the bs256 plan (I1+I2+I3) is +7–9 %; the bs1 plan (I4+I5+I9) is +5–8 %; together ≈ 2.56×. The r9
   roofline's "all shapes at 3.7 TB/s = 2.518×" is the sum. XB1 as written (engine generalised to every shape)
   should be priced at **MoE +10–20 %, decode +5–9 %, overall +3.5–6 %**, prob 0.4 — still the largest single item,
   but not +9–11 % at prob 0.75.
3. **The target shapes are the wrong ones.** The per-problem headroom table says the max-speedup headroom is
   bs256 1.86×, bs1 1.60×, bs128 1.51×, bs16 1.32×, bs8 1.31×, bs32 1.28×. r20 covers bs8–128, i.e. the three
   shapes with the *least* headroom; bs1 and bs256 have nothing in flight. "Largest recoverable gaps at bs1, bs16,
   bs32" conflates bad score with bad bandwidth: bs32 has the *best* K1 rate (3.85) and the worst score (1.520)
   because of K2+combine, while bs1 has the *best* score (2.326) and the worst K1 rate (1.66).
The rate-card half is solid and cheap to test: in the existing r20c lab, A/B the producer alone (1 lane × 2 KB vs
8 lanes vs 8/16/32 KB per op) at bs8/16/32. If the producer reaches ≥3.5 TB/s, build the wgmma consumer; if not,
stop. Venue: H200 lab (one slot) then check; the consumer half needs sm_90a.

**XB2 — fold the combine into K2. PARTLY.**
The decode half is refuted: `IDEAS_decode` I4 prices the same fold at **+0.27 %** and explicitly says "Not the
'+1.9 %' in `OVERHEAD_SWEEP` #1: that number compared chained rows whose times include the predecessor wait —
`moe_combine` is 8.4 µs at T=1 for 131 KB of work." The fold is dead at T ≤ 32 (`y` is ≤4.2 MB); at T=128/256 the
v32s/v32f sensitivities are 0.0245/0.0085 %/µs, so even 6–8 µs is 0.15+0.07 = 0.22 % before the v16s term. The MoE
half (+1.4–2.2 %, `IDEAS_moe` I2) is plausible, but the fused path already lost on mkw buckets (ring-load stalls,
`OVERHEAD_SWEEP` #1) and `_ms_fused2` ignores `fz` exactly as stated. Corrected MoE +1.4–2.2 %, decode +0.27 %,
overall +0.4–0.6 %, prob 0.5. Venue: **one** check on MoE; the decode check is not worth 0.27 %.

**XB3 — bs256/128 occupancy. PARTLY; duplicate of MoE I1.**
221 regs / 12 % occupancy / 46 % DRAM is verified (RENTAL §4). The crosscut's own deltas (K1 188.2→130, 136.6→110)
would give (1.240×1.132)^(1/6) = +5.8 % MoE, so its +3.6 % is conservative — but the deltas are a plan, not a
measurement, and the profile's 188.2 µs includes PDL wait (the profiled bis256 wall is 357.7 vs the scored 300.06).
The per-problem file's I1 is the careful version: a3 at 2 CTA/SM, +2.1–3.1 %, prob 0.45. Corrected +2.1–3.1 % MoE,
overall +0.5–0.8 %, prob 0.45. Venue: H200 K1-alone a2/a3/a4 × 1/2 CTA/SM at bs256/128 (~4 min), then check. This is
the biggest headroom shape on the board; keep it high.

**XB4 — K2 stage-byte/lane sweep. WRONG mechanism.**
K2 does **not** issue TMA ops: it is the board's register-LDG ring (`ld.global.nc` prefetch, d2U2PW variants). The
M1 rate card is about TMA warp-instruction cost and does not apply. The measured reason K2 sits at 3.0 TB/s is the
r14 SASS finding: ptxas puts all ring prefetches on one dependency scoreboard (SB5), so the effective prefetch
depth is ~1 super-step; the loads-only probe equals the full kernel at bs16/32 (~3.0 TB/s at 74 KB in flight,
~3 µs latency), and IL/IL2 page-locality layouts were neutral (`MoE NOTES` L1290–1325). The right version of this
idea is `IDEAS_moe` I6: put K2 on the new engine first (+9.4 % MoE at 4.2 TB/s, prob 0.4), which is already part of
XB1. Corrected as scoped: 0–2 % MoE, prob 0.2; drop the stage-byte sweep. Also note the bytes are ~2 % low: 148 MB is the
0.75 routing-share figure, the true K2 stream is ~150.7 MB, i.e. 39.9 µs at 3.78 TB/s, not 39.2.

**XB5 — register vs smem dequant per bucket. PARTLY; the diagnosis is backwards.**
The claim "dequant-once is why bs128/256 are the two best shapes, and the register design is why bs1 is not"
contradicts the board: bs1 is the **best** score (2.326), bs128/256 are 2.093/2.084, and bs32 (register dequant) is
the worst (1.520). Both halves of the mechanism exist (`ckw` in prefill, dequant-once in MoE); a per-bucket choice
may be worth +0–1.5 %, but it overlaps XB3/MoE I1 and MoE I8 (+9–11 %, prob 0.3), and the *placement* is not the
large lever. Corrected 0–1.5 % MoE, overall 0–0.4 %, prob 0.3, P3.

### C. decode_layer

**XC1 — "no independent decode lever left". WRONG as a finding; the boundary warp is a re-attempt.**
M4 only rebuts launch/fusion overhead. The decode stage-share table (`IDEAS_decode` §0.3) says projections are
**16–39 %** of the call at T ≤ 32 (39 d1s, 36 d1f, 30 d16s, 23 d16f, 29 d32s, 16 d32f — the per-problem file's own
prose says "24–39 %", which is a slip; its table is 16–39 %), and the four projection GEMVs stream at
**1.5–3.1 TB/s** while the MoE streams at 4.6 (the one stage above the 4.17 floor). `IDEAS_decode` I1 prices running
them at 4.4 TB/s at **+5.0 %** (range +2–9); I2 prices the cuBLAS 128/256 re-tune at +1.5 %. The bulk of the decode
gap is projection bandwidth, exactly
the opposite of "no lever". The H200 agenda already has **O3b** to measure it. The boundary-warp mechanism itself
is a re-attempt of `fuse_boundary` (worse everywhere: T1 +17, T32 +46 µs), and the per-problem decode I5 prices the
boundary epilogue at **+0.4 %**, not +1–2 %. Corrected 0–0.4 % decode, prob 0.2; do O3/O3b first and drop the warp
unless the timeline shows a gap.

**XC2 — dynamic-dispatch megakernel. PARTLY; closed by decode I12.**
The post-mortem is quantitative: the chain tax the megakernel can remove is 7.17 µs, PDL already removed 2.93,
leaving 4.2; the static build won back 2.0 and paid 2.0 elsewhere. The causes are the G=264 2-CTA/SM cap (the MoE
wants 132×2–3), 11 grid-wide barriers, and I-cache — **not** static partition idling. A dynamic dispatcher does
not fix the occupancy cap or the barriers, and the same post-mortem says "do not build it before I1"; the ceiling
is +5 % at d1s and ~1 % at v32. Corrected 0–1 % decode, overall 0–0.25 %, prob 0.1; drop until decode I1 lands.

### D. muse_bf16_proj

**XD1 — weight-stationary ring + x multicast at m=128/256. PARTLY.**
The weight-rate arithmetic is right: qkv128's GEMM is 13.0 µs for 37.75 MB = 2.9 TB/s, and a 4 TB/s stream is
~9.4 µs + the reduce, so ~10.5 µs is plausible **if** the 2.8 µs splitKreduce is also fused (XD3's mechanism).
The gain column is where it breaks: "v16/v32 loads +10–12 % each" is consistent with fixing qkv only — qkv128 is
19.98 of the 91.89 µs verify-32 load (21.7 %), and the target list (pooler 29.06, unpooler 24.67, and the m=128
twins) is 58 % of that load, so the same mechanism applied to all of them implies +7–10 % bf16, not +3–4 %.
`IDEAS_bf16` I3 values the design family at +11.7 % model / **+7.0 % mid**. The backlog marks the hand-kernel
version DISPUTED (B6). Corrected **+3–6 % bf16, overall +0.75–1.5 %, prob 0.3**, central +4 %. The x multicast is
not the main lever (x re-reads are L2 hits per the bf16 review); the weight stream and the reduce are. Venue: H200
only (wgmma/cluster multicast); cheap half first — BN 128/256, S=2, no TMA on poo128/poo256 — before the full W4.

**XD2 — measure in-image BF16 GEMMs. VERIFIED as a cheap measurement.**
`deep_gemm 0.2.1.post1+muse`, `flashinfer 0.7.0.post1`, `cutlass` DSL 4.8.0 and `sgl_kernel 0.4.9` are in the image
(`dev/tough/NOTES` L52; `dev/h200_lab/RESULTS.md` L12 lists the exact entry points). The crosscut is right that the
m64–256 library battery was never timed: `dev/r2/NOTES.md` L29 lists "DeepGEMM bf16_gemm_nt … mainly m64..256" as
**never timed**, and the only flashinfer timing is `tinygemm_bf16` at unpooler m1/m8, which *loses badly at m ≥ 16*
(`dev/h200_lab/RESULTS.md` L24). `dev/tough/NOTES` L85–88 adds the reason it should be a lab run, not a check:
"JIT cost unknown, so not tried blind in a scored check". Record the **prepare/JIT time** as well as the kernel
time — the decode track already hit a 217 s ninja compile, and the 300 s prepare limit is the real risk. Gain
0–8 % bf16, overall 0–2 %, prob 0.2, effort S. Venue: H200 10 min on the judge image (sm_120 cannot run the SM90
path). This is the cheapest way to decide XD1/XD3.

**XD3 — reduce split-K in the epilogue. PARTLY; duplicate B2/B3, and 10× smaller than claimed.**
The full 2.8/3.3 µs is not recoverable: the no-split tile was measured 1.73× slower, so the achievable saving is
**≈0.5 µs**, and "expected B2/B3 small" is the verified conclusion (backlog L53). Corrected +0.1–0.15 % bf16,
overall +0.03 %, prob 0.3. The r12 lab is already doing this; do not open a second front. The crosscut's +0.6/+0.5 %
assumes the reduce kernel disappears without slowing the GEMM.

### E. all five

**XE1 — icache diet. PARTLY; the prize is 3–10× smaller than stated.**
The SASS sizes are right (SL 2,272 instr = 36 KB, attention NOTES L61; ver_kernel 124–125 KB, L755/L837; MoE
bs256 K1 75 KB vs 26–35 KB for bs1–32, MoE NOTES L1005), but the transfer is not:
R12-1 measured cold−codewarm at sd1 0.26, fd1 0.32, sv1 0.26, sv16 −0.32, fv1 0.13, sd16 0.29, sd32 0.19,
sv32 −0.38, fv16 1.31 µs (`problems/attention_decode/r12/profiles/cand_r12_lab1.b713e7fa502f43bc.log`). The "1–2 µs
on a 6.1 µs kernel = 20–30 % tax" is the refuted hypothesis (H1) of that same lab. Corrected attention +0.3–0.8 %,
MoE +0.1–0.2 % (bs256 only), overall +0.1–0.25 %, prob 0.4. Keep as a P3; the compact-SL work is already R12-2.

**XE2 — FW1–FW3 bundle. PARTLY; FW1 is wrong and negative.**
`__grid_constant__` is used **78 times** in `problems/`+`dev/`+`h200/` (0 in the four current board files), and
the closest measurement — a lab `wv.cu` carrying `__grid_constant__ Params`, two CUtensorMaps and extra fields —
was **+2.5 µs (+10 %) worse** at full B1, which the note attributes to the bigger parameter block/code
(`h200/notes/attention_decode_lab_r7.md` L45). That is lab-vs-board, so it is confounded; it is not evidence of a
win either way. FW2 (carveout) and FW3 (cluster scheduling policy) are genuinely 0 uses outside the crosscut file,
but their mechanisms (per-launch carveout jitter, GPC/L2 packing) are unverified. Corrected 0–0.2 % overall,
prob 0.2; at most one paired check, and drop FW1 from the bundle.

**XE3 — compression beyond 12-bit. VERIFIED as "do not do".**
cz7 is 12 bits/weight (75 % of BF16; 3.9 TB/s decoder), already ahead of DFloat11's ~70 %. Eleven bits would save
~8 % of weight bytes on the two smallest loads, which are not where the 20 % gap is; the decoder cost lands on
already issue-bound kernels. Corrected ≤+0.2 % overall, prob 0.1. Drop.

**XE4 — one shared GEMM engine. VERIFIED as strategic.**
No board gain this week; it is a risk-reduction play for the nearby-shape rerun. Note the nearby-shape fix is
already partly handled by the r12 untuned-m→`F.linear` fallback (RENTAL §2). P3, after 10-28.

### F. prefill_layer (off the overall board, but its own board is scored and is our weakest percentile: 196/515)

**XF1 — fused W4A16 instead of the dequant scratch. VERIFIED, already backlog P1.**
The ~6 % is the dequant-only floor: backlog P1 is +5.7–6.3 %; the per-problem P1 is +16 % only if the fused GEMM
also reaches 60–70 % of peak (honest range +8.3 to +22.7 %). The crosscut's scope is the conservative, already
verified one. Corrected +5.7–6.3 % prefill (own board only), prob 0.6. Venue: H200 first (the fused kernel does not exist
locally; use the **ckw cp.async ring**, not TMA — ckw2 measured TMA slower), then one check. Do it after the four
decode-step problems.

**XF2 — boundary kernel at 1.3 TB/s. PARTLY, off the overall board.**
The backlog's P2 (one boundary epilogue, take `f` from `_wsum`) is +1–2 %; the per-problem P5 (boundary pair
24→16 B/elt) is +1.87 %. The crosscut's ~3 % is 1.5–3× high; the 536 MB/call and 1.3 TB/s numbers are not
reproduced in the per-problem file. Corrected +1–2 % prefill (own board only), prob 0.5, P3.

### §5 free wins

FW1 is covered above (wrong + negative). FW2/FW3 are absent but unmeasured; FW4 is already used in 456 source
files (700 including binaries) — keep as a diagnostic, not a speed item; FW5's `try_wait.parity` + `__nanosleep`
spin form is already used in 535 files (`__nanosleep`) and 469 (`try_wait`), so the 0–0.5 % is an A/B question,
not a new mechanism.

## 4. Answers to the specific questions

### (a) Is MoE 78–79 % of decode_layer at T16/T32, and is one MoE fix ≈ +10 % overall?

**No to 78–79 %: the real share is 58 % at d16s/d32s and 34–35 % at full. And +10 % overall is not one fix — it
needs the whole +27–32 % MoE plan, which is three unbuilt items.**

- The 78–79 % is `(60.4+50.5+21.6)/170.90 = 77.5 %` at d32s and `(56.2+43.3+13.3)/143.67 = 78.5 %` at d16s — so
  the arithmetic reproduces, but those kernel rows **include the PDL wait for the predecessor** (the profile
  header says so), and dividing them by the scored wall double-counts the chain. The lab decomposition
  (`IDEAS_decode` §0.3) gives **58 %** at d16s/d32s, **34–35 %** at d16f/d32f, 39–43 % at d1 and 50–72 % at
  verify. The 78–79 % is a profile artifact, not a shape: at full the same rows are 90.0/229.88 = 39 % and
  144.1/343.42 = 42 %.
- The crosscut's own chain is arithmetically self-consistent, but it hangs on the MoE number. Take its /4 model and
  its MoE +27–32 %: the decode board then follows at +9–19 % (MoE is 34–35 % of the full shapes, 58 % of the sliding
  ones), and with bf16 and attention flat the overall lands at +9–11 %. So the "+10 % overall" is not an error in the
  weighting — it is entirely the claim that **one** MoE item delivers +27–32 %. That number is the sum of three
  unbuilt plans (engine + bs256 + bs1 ≈ 2.56×), and the per-problem file's individual items are I1 +2.1–3.1 %, I2
  +1.4–2.2 %, I4 +2.7–4.8 %, I6 +9.4 % at 4.2 TB/s, I7 +9.2 % K1, I8 +9–11 % (prob 0.3).
- Realistic single-fix range: **+0.5–0.8 % overall** for I1 or I2; **+3.5–6 %** for the engine plan (XB1 + I6);
  **+9–11 %** only if the engine, bs256 and bs1 all land together. Treat +10 % as the ceiling of the best case.

### (b) Is the TMA rate card real, and was it measured on the H200?

**Yes, with a line-cite and wording correction.** The table is at `problems/moe_w4a16/NOTES.md` **L115–125** and
the cost model at **L126–129** (not L100–118). It is from judge run **`78ea6fad54d24821` (r20b) on the H200**; the
same lab on the local sm_120 card was DRAM-bound at 0.84 TB/s, so it is not a local number. Verified values:
ldg 4.31–4.37; TMA 1 lane × 2 KB 2.38/2.33 (4.25 at 2 CTA/SM); 8 lanes 4.40; 1 lane 4/8/32 KB 4.14–4.41; TMA with
4/16 consumer warps 4.36–4.40; cp.async 4.38–4.41; 128-B rows 28.4–50.6 ns. The note's cost-model sentence says
**2** independent issuers or 8 lanes, not 4. The important limitation: this card explains the *TMA* rings (r14 BK,
r15 PT, r20 wsk), not the board's register-LDG rings at ~3 TB/s (see XB4).

### (c) Does WV9 really share one full/empty barrier, and would FA3 ping-pong help?

**Yes to the barrier description, no to ping-pong helping: both FA3 overlap mechanisms were built and both lost.**
The code has "one barrier triple per stage (landed / full / empty)" (`cand_r11_frozen_b.py` L5548), one ring:
both consumer WGs wait on the same `full[s]` (`mb_wait(fullb(st_))`, L6319/6325) and each thread arrives on
`empty[s]` after its reads (L6331; the `emptyb` init count is `256 + 32*NTR`, i.e. both consumer warpgroups plus the
transposer), so the slot cannot be refilled until both heads are done and both heads do enter each phase together —
the crosscut's premise is correct, and the note's "same full barrier" is not loose language. What the crosscut gets
wrong is the consequence:

- **FA3's intra-WG overlap is `MODE 1 OVL`, and it is in the tree**: "QK(k) and PV(k−1) in flight together;
  wait<1>; softmax(k); wait<0>; release k−1". Measured at R9-3: fB16 sync **132.83** vs ovl **133.76**; fB32
  250.30 vs 253.25 — overlap is 0.7–1.1 % *slower* than the board's `MODE 0 SYNC`.
- **FA3's inter-WG ping-pong is `VAR 256 PP`** (`bar.sync 3+kh, 256` / `bar.arrive 4-kh, 256`, WG1 pre-arrives so
  WG0 goes first) and is also **slower**: fB16 ovl+pp 134.46, sync+pp **142.50**; fB32 255.20 / 270.24;
  ovl+pexp+pp+fmask 153.47 / 294.78.
- **Why**: fB16 `sync/prof/fmask` cycles/tile are consumer wait **222**, QK 280, softmax+pack **1514**, PV 504,
  consumer 2539, loader 2420, transposer 2480. With the wait removed the transposer binds, so the whole ceiling for
  consumer de-phasing is 2539/2480 = **+2.4 %**; and OVL made softmax+pack *worse* (1749 vs 1514) — the overlap
  defers PV into the wait and pushes cost into the MUFU path rather than hiding it.

**No, FA3 ping-pong would not help.** The remaining attention levers are the loader/transposer instruction diet and
the B1 latency shapes (A1/A2), not the consumer barrier.

### (d) Is "packed f16x2 exp refuted, sm_90a has no packed MUFU" correct?

**Yes.** I re-ran the check with CUDA 13.4: `ex2.approx.f16x2` on `-arch=sm_90a` lowers to
`MUFU.EX2.F16 R0, R2` + `MUFU.EX2.F16 R7, R2.H1` + `PRMT` — two scalar MUFUs and a permute, no packed MUFU. So it
does not halve the exp issue budget. This refutes `IDEAS_prefill` P2's premise (+7.3–11.1 %); the repo's own
`ex2_poly` (FMA pipe) is the real offload and measured +3/+6 % *slower*. One bookkeeping note: the crosscut does not
actually contain this claim — there is no f16x2 or exp proposal anywhere in the file — so the item is a non-issue
for this review. It matters only because it kills `IDEAS_prefill` P2, which the backlog already lists as
do-not-repeat (`BACKLOG_2026-10-27.md` L39). The no-max variant is additionally a precision-rule risk: the logit
bound is ~43.8, so fp16 exp overflows.

### (e) Are `__grid_constant__`, smem carveout and cluster scheduling policy really absent?

**One of the three is wrong, and it is the one with a measurement.**
`__grid_constant__` appears **78 times** under `problems/`+`dev/`+`h200/` (e.g. the r20 labs, `h200/candidates/.../
wv.cu`), though 0 times in the four current board files. The one A/B — a lab `wv.cu` with `__grid_constant__
Params` — was **+2.5 µs (+10 %) worse** at full B1 (bigger param block/code), so there is no measured win to ship.
`cudaFuncAttributePreferredSharedMemoryCarveout`: **0 uses**, genuinely absent. `cudaLaunchAttributeCluster
SchedulingPolicyPreference`: **0 uses** outside the crosscut file, genuinely absent. Their claimed mechanisms
(carveout jitter, GPC/L2 packing) are plausible but unverified. FW4 (`cudaOccupancyMaxActiveClusters`) is used in
456 source files, and FW5's spin+`__nanosleep` form is used in 535 — both "already used", not new.

### (f) Where does the crosscut contradict the per-problem files?

| # | crosscut | per-problem / NOTES | correction |
|---|---|---|---|
| 1 | XA1 per-WG ring, "not tried", +8–15 % | both effects built and slower: OVL 133.76 vs sync 132.83 (fB16), PP 142.50 (sync+pp); consumer ring wait only 222/2539 cycles | ALREADY-TRIED, gain 0–2 % |
| 2 | XA2 +3–5 % attention | `IDEAS_attention` IDEA 2: same 522→~120 change, **+1.6 %** | halve the gain |
| 3 | XB2 decode +1.9 % | `IDEAS_decode` I4: **+0.27 %**, "not the +1.9 %", dead at T≤32 | 7× lower; drop the decode half |
| 4 | §0/XC1 "no independent decode lever" | `IDEAS_decode` I1 **+5.0 %** (projections 1.5–3.1 TB/s, 16–39 % of the call), I2 +1.5 % | finding is wrong; O3b decides |
| 5 | XC2 dynamic megakernel +2–3 % | `IDEAS_decode` I12: closed; chain tax left 4.2 µs; 2-CTA cap/barriers, not static partition; revisit only after I1 | 0–1 %, prob 0.1 |
| 6 | XB3 +3.6 % MoE, prob 0.6 | `IDEAS_moe` I1 +2.1–3.1 %, prob 0.45 (same a3/2-CTA idea) | same item, lower prob |
| 7 | XB4 K2 stage-byte sweep +2.5–3.5 % | `IDEAS_moe` I6: K2 on the new engine first **+9.4 % at 4.2 TB/s**; measured cap is SB5/scoreboard, not TMA op size | wrong mechanism; fold into XB1 |
| 8 | XB1 +27–32 % MoE for one item | `IDEAS_moe` I7 +9.2 % K1, I6 +9.4 %, I8 +9–11 %; "three plans ≈ 2.56" | one item = +10–20 %; +27–32 % is the sum |
| 9 | XB5 "dequant-once makes bs128/256 best, register makes bs1 not" | board: bs1 **2.326** is best; bs32 1.520 is worst; bs128/256 2.093/2.084 | diagnosis backwards |
| 10 | XE1 attention +1.5–3 % | `IDEAS_attention` IDEA 10 +1.0 %; `IDEAS_bf16` I9 +1.4 %; R12-1 icache 0.13–1.31 µs/shape | 3–10× lower |
| 11 | XD1 +3–4 % bf16 | `IDEAS_bf16` I3 +11.7 % model / **+7.0 % mid**; backlog B6 DISPUTED | narrow version +3–6 % |
| 12 | XF2 ~3 % prefill | backlog P2 +1–2 %; `IDEAS_prefill` P5 +1.87 % | 1.5–3× high |
| 13 | §0 MoE 78–79 % of decode | `IDEAS_decode` §0.3: 58 % at d16s/d32s, 34–35 % at full | PDL-inflated rows |
| 14 | §1 pooler 39 % of verify-32 | 29.06/91.89 = **31.6 %** (the five layer times sum to 91.89: qkv 19.98 + o 9.38 + pooler 29.06 + unpooler 24.67 + router 8.80) | arithmetic |
| 15 | §1 attention is a 12-shape geomean | 6 loads × 46:16 (reproduces 2.1278 exactly) | weighting |
| 16 | XA1 "wv9 113.0/217.2 at T16/T32 full in decode" | decode d16f/d32f use `c1::dec_kernel` 95.9/187.9; wv9 is at **v16f/v32f** | mislabeled load |
| 17 | FW1 `__grid_constant__` "0 uses" | 78 repo uses; the lab build carrying it is +2.5 µs worse at B1 (lab-vs-board, confounded) | wrong; no measured win |
| 18 | M1 "4 independent issuers"; L100–118 | note says **2** issuers or 8 lanes; table L115–125, model L126–129 | citation/wording |

Minor arithmetic: bs32 K1 296 MB/3.78 should be ~301.5 MB/3.85; K2 148 MB is the 0.75-routing-share figure
(true ~150.7 MB → 39.9 µs at 3.78, not 39.2); bs256 K1 188.2 µs is PDL-inflated (profiled wall 357.7 vs scored 300.06).
The §6 L2 verdict is consistent with the repo (`evict_first` already in the three streaming kernels; cross-call
persistence illegitimate) — no correction there. §7's rejections are mostly sound; the Marlin "12 > 7" int4
argument is loose (signed int4 range), but the conclusion (not a drop-in) is right for the block-16 NVFP4 format.

## 5. Ranked shortlist (corrected)

Ranked by corrected `overall × P / effort`, crosscut survivors and omitted per-problem items together. The
omitted items are marked **(omitted)**; they are not in the crosscut but outrank most of it. #2 and #3 are within
noise of each other on that product (0.25 vs 0.29) — I keep decode I1 ahead because its honest range is wider
(+2–9 %), its kernel is shared with the bf16 board, and the H200 agenda already has the measurement slot (O3b).

| rank | item | corrected gain | prob | pri | effort | venue / first step |
|---|---|---|---|---|---|---|
| 1 | **XB1** r20 producer geometry first (op size × lanes), then wgmma consumer | overall +3.5–6 % | 0.4 | **P1** | L | H200 r20c lab: K1-alone 1 lane×2K vs 8 lanes vs 8–32 KB at bs8/16/32; stop if <3.5 TB/s |
| 2 | **decode I1** projection GEMV bandwidth **(omitted)** | decode +5.0 % → overall +1.25 % | 0.5 | **P1** | S→L | H200 **O3b** first (dram bytes + rate); then lsk D=2/3/4 × S=1/2/4/8 in the prepare lab |
| 3 | **MoE I4** bs1 W32 tile / tail split-K **(omitted)** | MoE +2.7–4.8 % → overall +0.7–1.2 % | 0.6 | **P1** | S–M | host arithmetic (165 tasks/1.25 waves), then H200 K1-alone W32 vs W128 (2 min), then check |
| 4 | **XB3** bs256/128 a3 at 2 CTA/SM | MoE +2.1–3.1 % → overall +0.5–0.8 % | 0.45 | **P1** | M | H200 K1-alone a2/a3/a4 × 1/2 CTA/SM at bs256/128 (~4 min), then check |
| 5 | **XD2** measure `deep_gemm`/`flashinfer` BF16 at m=128/256 | 0–8 % bf16 → overall 0–2 % | 0.2 | **P1** | S | H200 10 min on the judge image; record prepare/JIT time |
| 6 | **XB2** fold combine into K2 (MoE only) | MoE +1.4–2.2 %, decode +0.27 % → overall +0.4–0.6 % | 0.5 | P2 | S–M | one check on MoE; skip the decode check |
| 7 | **XA3** split-KV in-cluster merge (already A2) | attention +1.5–2.5 % → overall +0.4–0.6 % | 0.6 | P2 | M | do not duplicate Opus; check all shapes + H200 cluster timing |
| 8 | **XA2** loader address math | attention +1.0–1.6 % → overall +0.25–0.4 % | 0.6 | P2 | M | local address-equality + one check, fv32 first |
| 9 | **XD1** bf16 wide tile, cheap half only | bf16 +3–6 % → overall +0.75–1.5 % | 0.3 | P2 | L | H200 BN=128/256, S=2, no TMA on poo128/poo256; full W4 only if the cheap half wins |
| 10 | **XE1** compact SL SASS | overall +0.1–0.25 % | 0.4 | P3 | M | local STAMP, then one check |
| — | **attention A1** `_pre_kernel_r` non-PDL **(omitted)** | attention ~+4 % → overall ~+1 % | — | — | — | already assigned to Opus; do not duplicate |

If the H200 session is short, do **#1 (producer-only A/B) and #4 (bs256 K1-alone)** — one lab file, two columns,
and they decide the two largest headroom shapes. #2 is already on the agenda as O3b; read it before spending
anything else on XC1. #3 is host arithmetic plus a 2-minute lab. #5 is 10 minutes and decides XD1/XD3.

## 6. Dropped / do-not-build list

| item | verdict | reason |
|---|---|---|
| XA1 per-WG ping-pong | ALREADY-TRIED | OVL 133.76 vs sync 132.83, PP (sync) 142.50 at fB16; ring wait only 222/2539 cycles; roles balanced |
| XB4 K2 stage-byte sweep | WRONG mechanism | K2 is a register-LDG ring, not TMA; measured cap is SB5/scoreboard; IL/IL2 neutral |
| XB2 decode half | refuted | decode I4: +0.27 %, not +1.9 %; dead at T≤32 |
| XC1 boundary warp | wrong finding | decode has a lever (projections); boundary epilogue worth +0.4 %, and `fuse_boundary` lost |
| XC2 dynamic megakernel | closed | decode I12: 2-CTA cap/barriers, not static partition; ceiling +5 % at d1s; only after I1 |
| XD3 split-K reduce | duplicate, 10× high | ≈0.5 µs achievable (no-split tile 1.73× slower), not 2.8/3.3 µs; B2/B3 in flight |
| XE3 compression | not recommended | 12-bit already ahead; 8 % of two small loads; decoder cost on issue-bound kernels |
| XE4 shared engine | strategic only | no board gain this week |
| XE2 free-win bundle | FW1 not a win | `__grid_constant__` is used 78× already and the lab build carrying it was 2.5 µs slower; FW2/FW3 unverified |
| XF1/XF2 prefill | off the overall board | own board is scored and is our weakest percentile (196/515); keep as backlog P1/P2 for a prefill round; XF1 ~6 % not +16 % |
| XB5 per-bucket dequant | diagnosis backwards | bs1 is best, bs32 worst; overlaps I1/I8; 0–1.5 % |

## 7. What the crosscut missed that is actually on the per-problem shortlists

- **Decode I1 (projection bandwidth) +5.0 %, I2 (cuBLAS 128/256) +1.5 %** — the biggest omission; the H200 agenda
  already has O3b for it. This is the decode round's real lever, not a fusion round.
- **MoE I4 (bs1 tile granularity) +2.7–4.8 %, MoE I5 (routing once per call) +1.5–3.0 %, MoE I3 (x staged once at
  bs≥128) +4.1 %** — the crosscut's XB1 covers bs8–128 only, which the per-problem file says is "the three shapes
  with the least headroom".
- **Attention A1 (`_pre_kernel_r` non-PDL, ~+4 %) and A2 (split-KV merge, ~+4 %)** — already assigned; the crosscut
  re-lists A2 but not A1.
- **Attention IDEA 1 (`cp.async.bulk` row loads, +9.0 % claimed)** is omitted, but do **not** treat it as a free
  win: the nearest measurement (TMA per-row `/t`) was 2.1× slower, and the +9.0 % is a model. It belongs in the
  same H200 lab as XA2, not ahead of it.
- **bf16 B2/B3 (splitKreduce)** are in flight and worth ~0.1 %, not +0.6/+0.5 %; **bf16 I1** (wide BN + split-K)
  is marked dropped in the backlog (measured 4×, lost). Do not resurrect either as a large item.

## 8. Rules check

No surviving idea breaks a rule. The crosscut is careful on the important ones: in-call only, no cached outputs,
no prepare-time dequant, no precision below the reference, PDL reads only after `griddepcontrol.wait`, and the §6
refusal of cross-call L2 persistence is correct. XF1's in-kernel dequant is explicitly allowed; XD2's libraries are
in the image; XC2's single kernel is legal. The one rule-adjacent idea in the neighbourhood — prefill P2's packed
f16x2 / no-max softmax — **is not in this file** and is already dropped for overflow and SASS reasons; nothing to
flag here. XF1's and XB1's in-kernel dequant keep the reference precision, and XD2's libraries are already in the
judge image, so neither adds a rule exposure.

---

**One-line summary:** the crosscut's five board rows (ours vs leader vs gap) and its L2/rule sections are sound, but
its priority story rests on a PDL-inflated 78–79 % MoE share, a misread r20 result and a false "no decode lever",
and its per-shape weighting plus a handful of small figures (pooler 31.6 % not 39 %, attention 6 loads not 12
shapes, 301.5 MB not 296, 150.7 MB not 148) need correcting; after correction the best crosscut items are the r20
producer test, bs256 2-CTA/SM, the MoE combine fold, the loader address math and the in-image BF16 measurement, and
the two biggest omitted items are decode projection bandwidth and the MoE bs1 tile.
