# Attention single-phase sliding lane (KernelLab lever 3; 29g lever order: SP-b1, SP-2c, SP-q8pp)

Owner: Opus sub-agent, started 04:50 UTC 2026-10-29 (orchestrator; Yannic approved structural avenues). Git read-only,
no okc, <= 3 compiles. Base for any build: problems/attention_decode/rebase/cand_vj_hard4.py (hard3 CUDA + q_len route).
KILL RULE (orchestrator 10-29): a candidate must reach sd1 <= 4.6 us and sv1 <= 6.6 us (ncu / dev scale; hard3 now
4.90 / 7.30), else the lane stops.

## What is already settled (MEASURED, cited)
- hard3's sliding path is ONE launch: prologue (q-norm, RoPE, new rows) -> split-KV, one 64-key tile per CTA at b1
  (32 / 33 CTAs) -> global workspace merge + last-CTA / cooperative finalize (cand_vj_hard3.py _plan 5207-5276).
- hard3 already has the merge-free variant KernelLab proposed: cluster mode (cs CTAs per request, ncl = 1, DSMEM
  reduction, no workspace), and vjeux measured it slower on every scored sliding shape (_plan comments: b1 q1 plain 6.5
  vs clusters 6.6 judge-like; b1 q8 plain coop 10.2 vs clusters 13.0; b16 / b32 q8 17.2 / 21.1 vs clusters of 8 19.0 /
  22.0; b32 q1 13.1 vs clusters of 4 14.4). Cluster mode also forgoes the plain path's OKC_ONE / OKC_SPEC builds.
- Fewer CTAs with deeper rings lose: sliding lane 0310 ring4 / ring6 REAL LOSS 1.067 / 1.090 (b16 / b32 +5…+21 %).
- Phase table 0276 (sliding/HANDOFF.md): first-tile compute 0.51–0.99 us for ONE 64-key tile; request wait 0.9–1.6 us,
  finalize 0.6–1.4 us. 29g: sd1 ~45 % dependency chain, ~15 % compute, ~30 % merge.

## SP-b1 estimate (ESTIMATED, 04:59 UTC)
SP-b1 = cs 8 per request (4 tiles per CTA) with an mbarrier st.async push to rank 0 instead of hard3's cluster epilogue
(cluster barrier -> DSMEM pull of RPC rows from every peer -> second cluster barrier -> each CTA finalizes its slice).
The push removes at most the two cluster barriers and turns the pull into one hop: ~0.3–0.6 us. It does not touch the
per-tile chain cluster mode adds (4 tiles per CTA instead of 1).
- sd1: 4.90 + (cluster - plain, ~+0.1…+0.5; vjeux judge-like +0.1) - push 0.3…0.6 = **4.4…5.1, central ~4.75** -> the
  4.6 kill line is reached only in the optimistic corner (~1 in 3).
- sv1: cluster mode at q8 was +2.8 us over plain (13.0 vs 10.2): 4 serial tiles x ~0.45 us softmax + the 128-row
  reduction; the push saves ~0.5 -> **~8.5…9.5 us vs the 6.6 kill line: fails.**
- So SP-b1 is ESTIMATED at about +0.3 % attention from sd1 and a loss at sv1: below the +5 % build gate. No build yet.
SP-2c (b16 / b32, 2-CTA clusters, 16 tiles per CTA) carries the same per-tile chain (16 serial tiles per CTA vs 2–4
today) and those shapes are worth only 0.22–0.44 %/us (29g). SP-q8pp (ping-pong + 128-key tiles) attacks exactly the q8
softmax chain; it is the one lever the chain argument does not rule out, but it is a large kernel rewrite.

## The one measurement that decides SP-b1 (queued: opus-att-sp-calib, last line of h200/next_window/queue.txt, 10 min)
`calib_b1.py`: frozen hard3, plan overrides only (no build), sd1 and sv1, reference-checked, interleaved cold-L2
graph replays (h200/replica_core, 512 MB flush + gate), 40 reps:
  default plan | plain 16 / 8 splits (2 / 4 tiles per CTA: the per-extra-tile chain cost) | cluster cs 4 / 8 / 16
  (hard3's existing epilogue: the baseline a push must beat).
Decision: build SP-b1 only if cl8 - default <= ~+0.3 us at sd1 AND (plain_n8 - default) / 3 <= ~0.25 us per extra tile
at sv1 (then a push could reach the kill line); otherwise the lane stops here without a build.

## Next-candidate evaluation: Astra survey #1, scheduled reduction tree for FULL q8 b16 / b32 (05:03 UTC, ESTIMATED)
Source: dev/research/ext_survey/attn_gemv_astra.md item 1 (2–5 us/call, central 3). Checked against the record:
- MEASURED (loadpath 0438, hard3): b16 / b32 q8 base 98.19 / 181.52 us; base - nofin (merge + finalize removed
  entirely) 8.18 / 8.30 us. b32 profile: grid wait mean 13.3 us (max 28.3), **final work mean 1.35 us**, **slowest-CTA
  tail 10.0 us**. So most of the 8.3 us is the grid barrier waiting for the slowest CTA's stream (imbalance), not the
  reduction itself.
- Tried and lost (KB / loadpath / sliding): last-CTA finalize (+1.2 / +0.4 us; more copies worse), nc2/nc4 copies (no
  win), more splits / grid4 / grid6 (-7…-19 %), SEGK 300 / 900 / 1200 (no robust win, worse tail), yield 32…256 (monotonic
  loss), dynamic-chunk scheduler (preflight: 212–222 spill stores, never timed), sliding "ready" per-split flags (REAL LOSS).
- What a reduction tree can still remove: per-request finalize as soon as that request's partials are in (instead of after
  the grid barrier) overlaps the 1.35 us of final work with other requests' streaming, and drops the barrier
  propagation (~0.5 us); it does NOT shorten the slowest CTA, whose own request still finalizes after it. Per-request
  readiness needs the counters / acquire spins that made last-CTA and "ready" lose. A small tail scheduler (static head,
  ticketed last ~10 % of segments) is the only part that attacks the 10 us imbalance; it is the dynamic scheduler again
  in a lighter form (its register pressure was the failure).
- **ESTIMATED per shape:** v16 full q8 98.2 -> 96.5…97.7 (save 0.5…1.7, central ~1.0); v32 full q8 181.5 -> 177.5…180.5
  (save 1…4, central ~2; the tail scheduler is what could reach the upper end).
- **Score:** with the survey's own central 3 us on both shapes: attention +0.6 % (load sums 2118 / 3585 us, weight 16),
  decode +0.07 % (v16 / v32 full spans 337.6 / 487.1 us, weight 16); with 5 us on both: attention +1.0 %, decode +0.11 %.
  My central (1 / 2 us): attention +0.3 %, decode +0.04 %. **All far below the build gate (+5 % attention or +1 %
  decode): not built.** Each us saved on a full q8 shape is worth only ~0.1–0.2 % attention (weight 16 of 62 per load).

## RESULT — calibration job 0548 (05:06 UTC 10-29), MEASURED; lane STOPPED on the kill rule
frozen hard3, plan overrides only, sd1 / sv1, every config reference-checked (rel L2 4.3e-3 / 6.0e-2, bound 0.15),
40 interleaved cold-L2 graph replays (h200/replica_core, 512 MB flush + gate), medians. Raw: results/calib_b1.json.

| config | tiles / CTA | sd1 us | sv1 us |
|---|---|---|---|
| default plan (plain, 32 / 33 splits; sv1 coop finalize) | 1 | **5.25** | **7.17** |
| plain 16 splits | 2 | 6.43 (+1.18) | 9.66 (+2.49) |
| plain 8 splits | 4 | 7.78 (+2.53) | 10.34 (+3.17) |
| cluster cs 16, ncl 1 (DSMEM, no workspace) | 2 | 7.78 (+2.53) | 10.99 (+3.82) |
| cluster cs 8 | 4 | 8.80 (+3.55) | 11.90 (+4.73) |
| cluster cs 4 | 8 | 11.52 | 14.75 |

- **Per extra pipelined 64-key tile per CTA: ~0.85–1.2 us at sd1, ~1.1–2.5 at sv1.** The per-tile compute chain, not the
  merge, sets the b1 sliding time; hard3's one-tile-per-CTA plan is the right point.
- **The cluster epilogue costs MORE than hard3's global merge** at equal tiles / CTA: cs 16 vs plain 16 splits +1.35 us
  (sd1), +1.33 (sv1).
- SP-b1 (cs 8 + mbarrier push): even a zero-cost epilogue on 4 tiles / CTA is >= plain 8 splits minus its merge
  (~6.8 / ~9.3 us) vs the kill line 4.6 / 6.6. **Kill rule fails by > 2 us on both shapes: SP-b1 not built; SP-2c
  (16 tiles / CTA) is worse by the same mechanism.** SP-q8pp would need a shorter per-tile chain at one tile per CTA,
  i.e. a different compute pipeline for the 0.5–1 us single-tile chain — not a merge / single-phase change.
- Survey #1 (reduction tree, full q8) evaluated above: ESTIMATED +0.3…+1.0 % attention, < +0.11 % decode: below gate.
**Lane closed. No candidate, no check.** (Calibration rule from the 04:59 estimate: build only if cl8 <= default + 0.3 us
and <= 0.25 us per extra tile; measured +3.55 us and ~1 us.)
