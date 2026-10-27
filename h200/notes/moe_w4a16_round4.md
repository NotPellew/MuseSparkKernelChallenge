# moe_w4a16 round 4 (track agent, 2026-10-24 08:20-14:30 UTC)

Files: `h200/candidates/moe_w4a16/round4/` (pinned copies, line 2 `# h200: ...`; sources in `problems/moe_w4a16/`).
Track NOTES: `problems/moe_w4a16/NOTES.md` section "Round 9".

## New in this round
- **r10** (`moe_cuda_src_r10.py`, `driver_r10.py`): hardening. K2 reads `inter` (K1's output, PDL predecessor) only after
  griddepcontrol.wait through volatile asm and never via `ld.global.nc` (per-variant flavor: dss + 256*xld, 1 = .cg,
  2 = plain L1-cached ld.global); fallback/generic K2 variants use the safe flavor; self-test covers bucket 16 and a
  >256 bucket; `r10/sass_dep10.py` audits sm_90 SASS (K2 inter loads incl. cp.async and K3 y loads after ACQBULK).
- **r11** (`moe_cuda_src_r11.py`, `driver_r11.py`, `freeze_r11.py`): x (hidden_states / inter) staged a full k256
  super-step ahead in shared memory by cp.async instead of one k32 chunk ahead in registers. dss + 1024*xr:
  xr1 per-warp 2-slot ring (each lane copies exactly what it reads -> no cross-lane sync); xr2/xr3 one ring per k-slice
  group shared by its RBG warps (warp r copies chunks j%RBG==r; wait_group + named barrier per super-step), 2 or 3 slots.
  Local: eager/graph/judge-like replays/dup experts PASS, racecheck 0 hazards, synccheck 0 errors, 0 hoisted loads.
- **r12** (`moe_cuda_src_r12.py`, `driver_r12.py`, `freeze_r12.py`): hybrid stream-K K2 option (dss + 4096): full waves
  round robin, the last partial wave's tasks split into equal contiguous super-step shares added into y with fp32 RED
  (K1 zeroes the local pairs' y rows). Local (sm_120): balances K2 (busy 0.87-0.93 -> 0.96-0.98) but is NOT faster;
  pure stream-K was 5-17% slower (atomics + lost L2 weight sharing between neighbouring CTAs). Measured on H200 only
  inside lab r12b.

## Judge results (round 4)
- C1 d5f97824bc2948be (lab/r10a_lab.py): timed board table with K2 inter loads plain = 1.632x (= board 1.635).
  K2 cg loads +4..19% (use plain); XD2/4 -1..2.5% FULL; 1024+ bucket needed (cp.async drops to 1 CTA/SM at bs>=896).
- C2 2f27007a895f40e5 (lab/r11a_lab.py): timed xs3 guess table 1.625x (xs3 loses to xs2); in-prepare tuned table
  (-> 10_r11_f1.py) FULL -1.6..-4.6% vs the board table at every bucket.

- C3 ab40b4e47a574fa2 (10_r11_f1.py exact file): **1.672x [1.647, 1.697]** (bs1 2.203 | bs16 1.493 | bs32 1.313 |
  bs8 1.627 | bs128 1.781 | bs256 1.746).
- C4 8b9b4b391c224eec (lab/r12b_lab.py): timed F1 table on r12 1.657x (2nd F1 sample); in-sweep picks -> F2.
- C5 7940a2c6efd34ac9 (20_r11_f2.py exact file): 1.660x [1.635, 1.685]: bs16 1.545 (real +3.5%: K2 d1m2 XD4), bs1 worse
  (38.2 vs 36.2/35.2 us), bs32 adaptive K1 no gain under judge routing.
- C6 1d9780b0f6f24c10 (15_r11_f3.py = F1 + bs16 K2 only): **1.677x [1.652, 1.702]** (bs1 2.186 | bs16 1.539 | bs32
  1.311 | bs8 1.623 | bs128 1.773 | bs256 1.752) -> **submit candidate**.

## Candidates
| file | what | judge |
|---|---|---|
| `10_r11_f1.py` | C2-tuned table: shared x super-step ring (xs2) / XD x prefetch, register r2n2+xs2 at 128/256, 512 bucket cp.async x4, 1024 bucket bf16nw shapes; K2 inter loads plain after the PDL wait | C3 **1.672x**, C4 (same table, r12 build) 1.657x |
| `15_r11_f3.py` | **submit candidate**: F1 + bs16 K2 (8,1,1,1,641,0,2): one-stage register ring at 128 regs, XD4 | C6 **1.677x** |
| `20_r11_f2.py` | F3 + bs1 (K1 xs2 d1m3c3, K2 d1m2 XD4) + bs32 (adaptive K1 + K2 d1m2 XD4) | C5 1.660x |
| `lab/r13b_dyn_adapt_lab.py` | NOT run: dynamic task fetching (dy) on F2 + adaptive widths at 16-256 (sweep printed in prepare) | - |
Rental use: (1) paired duel 15_r11_f3 vs 10_r11_f1 vs round3/10_r8_f1cpa (board) on scored shapes, many fresh routings
(bs1 and bs16 differ between them; judge routing moves bs1 +-3%); nearby bs 2..2048 vs the board (bs 513-1024 now run
the bf16nw shapes, 384-512 cp.async x4). (2) r13b lab: does dynamic task fetching cut the 20-30% CTA end-time spread on
the H200 despite its register spills? (3) ncu on bs16/bs32 K1/K2 (issue vs latency) with the x ring in place.

## Pre-submit review + fix stage (12:30 UTC)
PRESUBMIT_opus_r4.md: CLEAN; fix stage made no new file. **Submit `problems/moe_w4a16/cand_r11_f3.py` (not the pin:
`15_r11_f3.py` has the line-2 comment, so its hash differs).** Rental to-dos from the review:
- 512 bucket at its real sizes (cp.async x4, bs 363-724; locally only forced at bs <= 300 because of the 99 KB smem cap):
  `python problems/moe_w4a16/r11/judgelike.py problems/moe_w4a16/cand_r11_f3.py 400,489,600,724 100` (fresh inputs, cold L2, reference check every replay).
- Time bs 300 and 362 (shared x ring config, H200 timing missing in 257-362) against round3/10_r8_f1cpa; a 0-3% loss
  there is acceptable, more would mean moving the 256/512 bucket boundary at the next freeze.
- Next freeze cleanup (needs a new check): strip MOE_TIM timer code, the dead mega()/moe_mega path, unused TUNE
  constants and the stale "C3 sweep" comments.

## H200 plan refresh (2026-10-24 ~14:20 UTC, plan `next`, h200/PLAN_NEXT.md)
`15_r11_f3.py` RE-PINNED byte-identical to problems/moe_w4a16/cand_r11_f3.py (sha256 a55d3c87..., okc content_hash
c92cd948387f = scored run 36d19a1c / check 1d9780b0; the old pin's line-2 comment is gone; SOURCES.json updated). It is the
board file in h200/BOARD.json. Next-session items: `moe.nx.nearby.board` (anchors bs16/32 + 12 nearby + bs 40/300/362/489/
724/1100), `moe.nx.ncu.board_multi` (bs1/16/32/256), `moe.nx.port_probe_t753`, `moe.nx.lab.bulkring`,
`moe.nx.calib.board` + `moe.nx.tournament_r5` (round-5 drop zone `round5/[1-9][0-9]_*.py`), `moe.nx.stress.board_512`
(problems/moe_w4a16/r11/judgelike.py at 400/489/600/724/1100:skewed x 100 = the review's to-do), `moe.nx.lab.r13b_dyn`.
Answered by the judge, not planned: 10_r11_f1 / 20_r11_f2 vs 15_ (within noise).
