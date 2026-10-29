# MoE holes (tail + combine, wait + route) on c1b 832a2eae. HANDOFF (Opus #1, from 2026-10-29 08:55 UTC)

Task: orchestrator 09:45 CET (Yannic unfroze MoE). Basis: KernelLab 29u (62c0b694). Desk bound first, then ONE candidate if >= +1 %.

## Desk bound (bound.py; stamps = box 0564, c1b stamp copy, judge + vj_ab seeds, DBG build; results/stx_c1b_0564.log)
MEASURED holes (us): see bound.py's table. Removable = ESTIMATED floors (random B spread 1.6, barrier 0.5, one L2 round per
final item 1.0). Score = geomean over the 6 board loads (board times MEASURED, 29u s3).
- route: bs1/8/16 OFF the critical path (route ends 2.2-2.7 us, the FAST1 weights land 3.7-4.4 us; first MMA = first
  weight landed). WGS: weights issue only at the join 4.5/6.1/9.1 us; first MMA x-gated (EG/ES MEASURED NOISE). Upper
  (issue at route end + direct x path) x1.011; structural.
- B spread (WGS only; skinny units are equal-cost, 29c): MEASURED 4.45/6.22/5.15 (judge), 3.70/5.02/8.50 (vjab) at
  bs32/128/256 -> upper x1.011 (both seeds) if the static split-geometry part (29c) were fully removed.
- barrier (last B done -> pass): MEASURED 0.83-1.25 -> upper x1.007.
- combine: skinny 0.64-1.18 (single-pass FINCOL + FINPF, ~floor); WGS 2-pass 3.9-4.7 max at bs32/128, 6.8-7.6 at bs256
  (2.5-3.0 us per token round, median) -> single-pass upper x1.013 (judge) / x1.014 (vjab), before the cost of producing
  the sum of squares before the barrier (FINSS0 spilled, FINC lost via the main loop).
- 29u's "overlap tail + combine with W2 (x1.071)": not reachable by readiness (l1b_model: ~0.2 us at bs32/128, 1.5-2.7 at
  bs256; a token's row completes only with the last of its job's 16 column units). The reachable tail is the B spread.

## 09:06 UTC correction (source reading, before any build)
- **FIN1 as proposed is dead:** FINSS0 (-DOKC_WGSFINSS=0) already IS the lean epilogue ss (epi_B + ss_reduce_add: 3 shuffles
  per token, g == 0 atomics) and it spilled 40 / 108 B. A single-pass WGS final needs ss before the barrier, and every way to
  get it puts work or registers in the 96-register main loop (or a post-B per-CTA ss pass, ESTIMATED net ~+0.8 % at best).
- **New (source fact):** the WGS final reads p.topk_w only in pass 2, after the barrier and 2 CTA syncs (l.3793); the input
  is fp32 already, so kernel_fn's .to(float32) is a no-op and the read is cold (judge flushes L2). The skinny builds avoid
  this with OKC_FINPF=1 (Oct 26 win); WGS has no equivalent. ESTIMATED 0.4-0.6 us per token round (DRAM vs L2 latency).
- **Revised best single candidate ("WGS final fast path"):** topk_w prefetch (prefetch.global.L2 or smem at route time) +
  FINC's register reuse moved into a __noinline__ final (FINC's loss came through the main loop's register allocation).
  ESTIMATED ~0.9-1.1 us per round -> bs32 ~1.0, bs128 ~1.0, bs256 ~2.0 us -> about +0.4 % MoE (+ decode T >= 32). Below +1 %.
- B-spread static rebalance: upper x1.011, realistic unknown (29c sized only phase A at bs32).
- Waiting for the orchestrator's go (rule: build only at >= +1 %).

## 09:15 UTC: option 2 queued, option 3 done
- Option 2 `opus-holes-finx` queued at the END (orchestrator #HOLD into KernelLab's batch): finx_c1b.py 3c7f5ae2 (make_finx.py
  7ec45baf), finx_run.py 4ddcba9c (also dumps per-CTA A / B done + routing of the base arm), jobs.sh 1d4a8621; WGS debug modules
  localwarmed + pushed (96 regs, 0 local; TWPF arm +2 CCTL prefetches).
- Option 3 (bcut.py, CPU, decode 0415): cut model VERIFIED (expert job order; 3960 / 3960 packs). B-end spread is systematic but
  NOT cut geometry (R2 0.03-0.22; 29c class gap <= 0.6 us in B). Static geometry rebalance <= ~0.5 us -> CLOSED. Re-check on
  standalone c1b (fat-first order) from finx's base-arm dump when it lands.
- Option 1 (final fast path) waits for finx: build if TWPF drops p2 and / or p1 + p2 show >= ~0.4 us per round removable.
  When built: __noinline__ final; check STL / LDL around the call (KernelLab), main-loop SASS unchanged, portable to decode.

## 09:37 UTC: 0589 finx read (MEASURED) -> build decision
- Per round: zeroing 0.5-0.6, pass 1 1.6-1.9, reduce 0.5-0.9, pass 2 1.4-1.6, store 0.2-0.35 us (stamp overhead ~0.3-0.5 per
  interval). TWPF: pass 2 unchanged -> dropped. bcut_c1b.py on the base dump: B-spread rebalance closed on standalone c1b too.
- **Option 1 GO without TWPF:** reuse pass-1 y registers in pass 2 inside a __noinline__ final (FINC's register idea, isolated
  from the main loop), flag zeroing moved after the final. Gates: preflight vs c1b (main-loop SASS unchanged, STL / LDL around
  the call, 0 spills, war <= 3, skinny builds identical), localwarm, then smoke / stamp / A/B (judge + default + extra seeds + A/A).

## 10:40 UTC: option 1 built -> FFPI queued
- make_ffp.py (292fb5a0) default mode = __noinline__ FFP (cand_ffp.py 0bd6a58c): REJECTED at preflight (whole-kernel reschedule,
  68 % opcode match, war 3 -> 4). `inline` mode = **cand_ffpi.py b13c6952**: same smem y cache edited into c1b's final in place.
  Preflight PASS; main loop byte-identical (sass_diff.py), war 3 same sites (war_sites.py), 0 spills; localwarmed + pushed.
- Queued at the END: opus-ffpi-smoke, opus-ffpi-ab (fixedcost/jobs.sh smoke / ab). Next: read them; REAL WIN -> gate
  (unitready/jobs.sh gate) + reviews (Kimi main, DeepSeek extra) before any okc check; then decode port (T >= 32).

## 10:57 UTC: FFPI standalone result (MEASURED, box 0613 / 0614)
- 0613 smoke: LOCAL_CHECK OK; WGS bs32 / 33 / 128 / 256 bit-identical to the base (max diff 0). No launch error.
- 0614 A/B vs c1b (judge + default + extra seeds, 8 blocks + A/A, abstat v2.1): **NOISE 0.9992 [0.9979, 1.0005]**,
  A/A-corrected 0.9993 p = 0.33, paired 0.9993 [0.9983, 1.0003] p = 0.14. All 18 keys NOISE after Holm; raw wins at
  bs32.s777033 (0.9932) and bs128.s777128 (0.9966), raw loss at bs32.j (1.0055); bs256 ~1.000.
- **FFPI NOT ADOPTED; decode port not started** (conditional on a REAL WIN). Expected ~-1 us per round did not show:
  finx's pass-2 interval (1.4-1.6 us) carried stamp overhead (STX1 reads the slot before writing) and other per-round costs,
  so the L2 re-read itself was worth ~0.1-0.3 us. Lesson for stamp probes: time intervals with write-only stamps.
- Holes lane status: route at bs <= 16 off the critical path; B-spread rebalance closed; TWPF refuted; FFPI NOISE;
  L1 (O7-splitK) closed at the desk. Left: the WGS structural x path (route + gather before the weight issue, upper x1.011).
