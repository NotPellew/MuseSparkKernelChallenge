# MoE fixed cost (lever 1). HANDOFF (Opus #1, from 2026-10-29 04:48 UTC)

Base: c1b (`unitready/cand_push_c1b.py` md5 832a2eae; orchestrator steer 05:1x UTC). c1's bs16 → WGS lost on the judge seeds. Lab only, no okc check.
Inputs:
- KernelLab 29f (`dev/research/GROKBOT_answer_2026-10-29f_moe_fixed_cost.md`): inventory from job 0285, lever-1 design.
- The orchestrator's steers on L1b vs M-FZ / M-ZGC.

## 1. Wait-point inventory (MEASURED, box 0547)

Source: stamp copy of c1, `stx_c1.py` md5 5ae4248e, OKC_DEBUG + OKC_STX; judge case seeds; µs from the earliest CTA start, CTA medians; debug-inflated.

| bs | build | route end | x gather (dur.) | join | weights issued | 1st weight landed | 1st x landed | 1st MMA (med / max) | last MMA → exit | outside the kernel |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | TINY | 2.2 | — | — | at entry (FAST1) | 4.0 | — | 4.0 | 3.0 | 3.5 |
| 8 | TINY2 | 2.3 | — | — | at entry | 3.8 | — | 3.8 / 6.1 | 3.2 | 3.3 |
| 16 (c1 = WGS) | WGS | 1.9 | 2.1 | 4.1 | 4.3 | 8.7 | 9.4 | 9.7 / 10.8 | 5.7 | 3.4 |
| 32 | WGS | 1.9 | 2.3 | 4.4 | 4.6 | 8.8 | 9.4 | 9.7 / 10.8 | 6.3 | 3.6 |
| 128 | WGS | 2.6 | 3.0 | 5.8 | 6.0 | 10.1 | 10.7 | 11.0 / 11.9 | 6.4 | 3.5 |
| 256 | WGS | 3.4 | 5.0 | 8.7 | 8.8 | 12.5 | 13.0 | 13.3 / 14.3 | 9.5 | 3.6 |

- "Outside" = event − kernel span; that is the graph launch, which the judge subtracts (~4 µs).
- vj_ab default seeds give the same picture (`h200/results/opus_fixedcost/stx.log`).
- WGS tail (last MMA → exit = epilogue + barrier + final): one token's two-pass final takes up to ~4.6 µs at bs32 (exit max − barrier pass), and 7.3 µs for two tokens at bs256.
- Reading:
  - The small builds already stream from entry.
  - In WGS, DRAM is idle until the weight producer starts at the join (4.3–8.8 µs). The first stage then lands ~4 µs later because all 132 CTAs burst 3 × 36 KB at once, and x lands just after the weights.

## 2. L1b (per-token last-arriver combine): concentration model

Model: `l1b_model.py`, desk only, MODELED on MEASURED decode 0415 per-CTA A / B ends and the exact routings `exact_{4,5,8,9,10,11}.pt`. It covers the WGS job split, stream-K B ranges and split-unit finishers.

| case | routed tokens | CTAs that are last arrivers | max combines on one CTA | tail today (barrier + final) | pure last-arriver L1b | L1b + global ready queue |
|---|---|---|---|---|---|---|
| T32 (2 caps) | 27–29 | 6–8 | 11–16 | 3.0 | 30–45 | 2.8 |
| T128 | 99–102 | 12–16 | 41–43 | 3.0 | 115–120 | 2.8 |
| T256 | 196–199 | 20–22 | 32–37 | 5.5 | 88–98 | 2.8 |
| judge-like T256 (one 256-token expert) | 256 | 18 | 52 | 5.5 | 143 | 4.0 |

Tails are µs after the latest B end, at a combine cost of 2.5 µs per token (1.5 / 3.5 in l1b_model.json).
- **Pure L1b is M-FZ again**: few, systematically late CTAs finish the last unit of most jobs.
- **A ready queue fixes the concentration**, but it gains only ~0.2 µs at bs32 / 128 (M ≤ 132: one token per CTA either way) and ~1.5–2.7 µs at bs256, i.e. ≈ +0.1–0.25 % geomean.
- **Not built.** Cutting the tail at all WGS shapes needs a cheaper per-token combine (e.g. `OKC_WGSFINSS=0`: sum of squares in the B epilogue, single-pass column-parallel final; never A/B'd here, upstream default 1). That is a knob-only test, offered to the orchestrator.

## 3. Candidate: EG (lever 1a), `cand_eg.py` md5 aff8cc55 (`make_eg.py` 3770a996)

- **Change:** c1b + the WGS weight producer starts on named barrier 8. The consumers arrive after their x-gather loop (loads landed, stores issued); the x producer arrives after `wgs_ranges` + `fence.cta`.
  - Before, it started at the CTA-wide join after the whole gather, proxy fence and xready.
  - Barrier 2 now counts NT + 32. TINY / TINY2 / MID untouched.
- **v1 (arrive right after the gather loads were issued) had war 5**: ptxas moved a consumer release, as with L2R v3. v2 (after the loop) has war 3.
- **Gates:**
  - preflight vs c1b: WARN only for MEMBAR 113 → 114 (the fence.cta);
  - WGS war 3 = hard5's three sites (2 consumer + 1 producer, same instructions);
  - regs 96, 0 spills, BAR +2; 8 / 10 kernels identical to c1b;
  - localwarm OK (release + stamp copy).
- **ESTIMATED:** the weight stream starts ~1–2 µs earlier at bs32 / 128 and ~2–3 µs at bs256; the gain is capped by the 3-stage ring (~3.6 µs of streaming) before x is ready.
  - ≈ −1 / −1.5 / −2.5 µs at bs32 / 128 / 256, ≈ +0.3–0.5 % geomean.
  - ES (start at the ranges, before the gather loads) was NOISE (0525), probably because its burst delayed the x reads.
- **Box lines (HELD in next_window, released on the orchestrator's go):**
  - opus-fc-warm (cpu);
  - opus-fc-stx-c1b and opus-fc-stx-eg (stamp runs: do the weights really issue earlier?);
  - opus-fc-eg-smoke;
  - opus-fc-eg-ab: vs c1b, AB_SEEDS = judge + 4242+bs + 2 extra seeds at bs32 / 128 / 256; 8 blocks + A/A (prefix c1b_ → c1bxa_).

## 4. Judge case seeds' split experts (MEASURED on the box, 0539 find_split_seeds.py)

- bs128 (seed 8498750377324535095): 21 experts, **0** extra chunks, max 25 tokens.
- bs256 (seed 8498773459171259540): 21 experts, **3** extra chunks: one expert gets **all 256 tokens** (4 jobs of 64).
- vj_ab default seeds: 0 / 0 (bs256 max 39).
- L2R's judge-seed key bs256.j was NOISE (1.0014) even with the 4-chunk expert. So the chunks' weight re-reads are either L2 hits already (the 4 adjacent jobs stream the same expert at nearly the same time) or off the critical path.
- **Multicast verdict:** split-expert multicast's upside at the judge sits only in bs256's one hot expert. Check its DRAM bytes (ncu dram__bytes_read on bs256.j vs the 21-expert model) before building anything.

## RESUME STATE (checkpoint 2026-10-29 05:28 UTC, before the PC restart)

**Files (md5):**
- base c1b `unitready/cand_push_c1b.py` 832a2eae; dev/tools/vj_ab.py 1b5f45a7 (seed knob);
- EG `cand_eg.py` aff8cc55 (`make_eg.py` 3770a996): preflight vs c1b done, localwarm done;
- FINSS0 `cand_finss0.py` e6606143 (`make_finss0.py`): **generated only. NOT yet preflighted / localwarmed / queued**;
- stamp copies `stx_c1b.py` 13d9a5d2, `stx_eg.py` dba58587; `stx_run.py` 0ecc2e61, `jobs.sh` (modes warm / stx / smoke / ab), `l1b_model.py`.

**Box jobs (released by the orchestrator, flushed 05:25Z):**
- 0553 opus-fc-warm (cpu);
- 0554 opus-fc-stx-c1b and 0555 opus-fc-stx-eg (x): read the `| bs | seed |` tables. Compare the `prod_first_issue` / `first_w` / `first_mma` columns at bs32 / 128 / 256: EG's weight issue should move earlier than c1b's.
- 0556 opus-fc-eg-smoke (s): `LOCAL_CHECK OK` expected.
- 0557 opus-fc-eg-ab (x): vs c1b, judge + 4242+bs + 2 extra seeds at bs32 / 128 / 256, 8 blocks + A/A. Read the `blocks 8` abstat block (aggregate + per key). Outputs under h200/results/opus_fixedcost/ (stx_c1b.log / .json, stx_eg.*, smoke_cand_eg.log, ab_cand_eg.json).
- My watcher died at 05:26Z on an ssh drop (rc 255, not job failures). Read with `bash h200/remote_dev.sh log --host okc-h200p <id>`, or `wait --host okc-h200p --timeout 3000 <id>`.

**Next steps after the restart:**
1. Preflight FINSS0 vs c1b. Gates: war ≤ hard5, 0 spills, TINY / TINY2 / MID / fallback identical. Then localwarm (`warm_ur.py`).
2. Append to the END of h200/next_window/queue.txt:
   - `opus-fc-finss0-warm` (cpu, warm_ur.py);
   - `opus-fc-finss0-smoke` (s, `jobs.sh smoke problems/moe_w4a16/fixedcost/cand_finss0.py`);
   - `opus-fc-finss0-ab` (x, 30m, `jobs.sh ab problems/moe_w4a16/fixedcost/cand_finss0.py`).
   Tell the orchestrator the md5.
3. Read 0554–0557 and report the EG verdict (REAL WIN needed; the orchestrator runs any okc check; I never run okc).
4. KB: L1b queue variant = modeled-not-built (orchestrator 05:2x: ≤ +0.25 % for real protocol risk); multicast = nearby-shape-only (judge bs128 0 splits, bs256 one 256-token expert, L2R NOISE there). Both are done in the KB at this checkpoint.

## 2026-10-29 06:01 UTC (after the PC restart)

- **FINSS0 (cand_finss0.py md5 e6606143): REJECTED at preflight vs c1b.**
  - WGS spills 0 → 40 stores / 108 loads, war 3 → 4, instr +3,427.
  - Not queued. Making the final cheaper would need an epilogue rewrite that keeps the sum of squares off the 96-register budget. Not a define.
- **EG box jobs:** the VM was preempted at 05:27Z, while 0553 (warm) and 0554 (stx-c1b) were running; 0555–0557 were queued.
  - The orchestrator requeues the dead ones in batch 2. Find the new ids with `bash h200/remote_dev.sh jobs --host okc-h200p`, then wait on stx-c1b, stx-eg, eg-smoke and eg-ab.

## 2026-10-29 06:20 UTC: EG verdict (MEASURED, batch 2)

- **0556 smoke:** `LOCAL_CHECK OK`.
- **0555 stamps** (EG, judge seeds; µs from the first CTA start):
  - **bs32:** weights issued at 4.48 vs the join at 4.45. c1 0547 issued at 4.58, so no move.
  - **bs128:** issued at 5.86 = the join.
  - **bs256:** issued at 8.83, 3.5 µs before the join, but the gather stretched 5.0 → 8.4 µs (the burst delays its remaining x traffic). x lands at 15.2 instead of 13.0 and the first MMA is 15.6 instead of 13.3.
  - **Reading:** the gather is load-latency-bound, so moving the arrive after the loop gains nothing. The first MMA is x-gated (DeepSeek's review predicted this).
- **0557 multi-seed A/B vs c1b** (judge + 4242+bs + 2 extra seeds at bs32 / 128 / 256, 8 blocks + A/A): **NOISE 1.0011 [1.0002, 1.0019]**.
  - A/A-corrected 1.0012, p = 0.14. All 18 keys NOISE after Holm.
  - Raw-only losses at bs128.j / s777128 / s777129 (+0.2–0.4 %).
  - **EG REJECTED.**
- **Lever-1 status:**
  - Not built: L1b (pure last-arriver = M-FZ; the queue variant ≤ +0.25 %).
  - Rejected: EG (NOISE), FINSS0 (spills), ES (NOISE), FINC / FIN2 (loss / spills).
  - **No lever-1 candidate remains.** The exposed WGS start is x-gated (route + x gather ≈ 4.4–8.7 µs before any useful MMA).
  - The only remaining start lever is a structural x path: the x producer reads its job's token rows straight from p.x for the first stages, skipping the global gather + xready. That is a large change; not proposed in the push window without a go.
- 0564 (c1b stamp baseline, requeued) is pending; read it for the bs16-on-MID inventory when it lands.
- **0564 c1b stamp baseline (MEASURED, judge seeds, same box):**
  - First MMA: c1b 9.89 / 10.94 / 13.10 µs vs EG 10.66 / 11.44 / 15.55 at bs32 / 128 / 256.
  - Weights issued: c1b 4.67 / 6.14 / 9.09 vs EG 4.48 / 5.86 / 8.83.
  - x landed: c1b 9.57 / 10.62 / 12.61 vs EG 10.30 / 11.14 / 15.20.
  - **EG's earlier burst delays x and pushes the first MMA LATER** at every WGS shape (+0.5 … +2.5 µs). The WGS start is x-gated.
  - bs16 (MID, c1b): route 2.66, first unit landed 4.4 (FAST1).
