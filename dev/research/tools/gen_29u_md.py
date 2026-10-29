import json
d=json.load(open('dev/research/moe_phase_table.json')); s=d['summary']; rows=d['rows']; calc=d['calc']
o=[]
P=o.append
P("""# 29u: MoE stream, phase by phase (CPU-only analysis)

(Renamed from 29s_moe_stream; 29s is T3's split re-read write-up: `GROKBOT_answer_2026-10-29s_split_reread.md`.)

Extends Yannic's Q1.4-style analysis (T = R + MB/BW) by splitting R and BW into the kernel's real phases.
No box jobs, no okc runs: everything here is arithmetic on artifacts already in the repo.
Every number is marked **[M]** = MEASURED on H200 earlier (job id given) or **[Mod]** = MODELED (arithmetic on [M]).

Reproduce (CPU):
- `.venv/bin/python dev/research/tools/split_reread_counts.py` (torch, CPU) -> `dev/research/split_reread_counts.json`
- `python3 dev/research/tools/moe_phase_table.py` (stdlib) -> `dev/research/moe_phase_table.csv` + `.json`

## 1. Setup and assumptions

- Bytes per expert [Mod, exact from shapes]: W13 = 8192x4096 x (0.5 B code + 1/16 B FP8 scale) = 18.874 MB; W2 = 4096x4096 x 0.5625 = 9.437 MB; total 28.31 MB (scales = 1/9 of it).
- Phase stamps [M, job 0252]: decode-layer MoE (`moe_fused`, same TINY/MID/WGS builds per T as the standalone MoE), DBG timestamp build, median of 12 cold replays, per-CTA min/med/max (`problems/decode_layer/rebase/lab/results/fusion/moe_phases.json`).
- Local experts per shape [M, job 0245, exact routings]: `route_stats.json`. Uninstrumented kernel time + ncu DRAM bytes [M, job 0235]: `roofline_np2b.json`. Stamped totals are within 0.5-1.9 us of uninstrumented.
- Phases (telescoping; they sum exactly to the last CTA's exit):
  - **wait+route**: launch to routing tables done (median CTA).
  - **gather**: routing to WGS ranges done (T >= 32 only).
  - **W13**: from gather/route done to phase A done (median CTA). Bytes n x 18.87 MB.
  - **W2**: from A done to B done (median CTA; includes the A->B bubble). Bytes n x 9.44 MB.
  - **tail**: from B done (median) to grid barrier released (B spread + barrier).
  - **combine**: from barrier to the last CTA's exit.
  - **split re-read** (new, its own line): extra full-weight reads when a busy expert is cut into chunks. It sits *inside* the W13/W2 times, so it is split out of their excess (2/3 W13, 1/3 W2 by bytes).
- Split rule, read from the kernel source (`cand_vj_np2b.py` l.5915-5932; c1b identical):
  - WGS (T >= 32): an expert with more than FT_T = 64 tokens becomes ceil(n/64) jobs.
  - MID (T = 16, `OKC_SPLIT=1`): more than SK_T = 8 tokens becomes ceil(n/8) skinny jobs.
  - TINY (T = 1, 8): no split.
  - Each extra job re-streams the expert's weights.
- Re-read cost [M, T3 box 0572]: 7.41 +/- 0.90 us per extra read, ~25 MB, ~90% to HBM.
  - d16 instead uses its own ncu DRAM excess [M]: d16s reads 24.0 MB over its needed bytes (about 21.6 MB of re-read, ~76% of an expert), so about 6.9 us at 3.13 TB/s [Mod]. d16f reads only 2.5 MB over, so its re-read hit L2 (~0 us).
  - Same kernel, same split count, opposite outcomes: whether the re-read survives depends on when the second chunk runs.
- Ideal = bytes / 4.45 TB/s (best DRAM stream measured, >= 520 MB). The judge node aa9d638b's 512 MB ceiling was 4.04-4.09 TB/s [M].
- Leader-implied time = ours x 2.3226/2.6888 = 0.8638x. This assumes the leader's lead is uniform across shapes [Mod].
- Small-T caveat: TINY/MID pre-issue the first weight tiles before routing finishes, so W13 TB/s at T <= 16 is slightly flattered.

## 2. Phase table (decode-layer MoE, 12 shapes)

Durations in us. Phase durations are [M]; TB/s, ideal and losses are [Mod].

| shape | T | experts [M] | needed MB [Mod] | DRAM MB [M] | extra reads [Mod] | wait+route | gather | W13 us / TB/s | W2 us / TB/s | (re-read inside) | tail | combine | total [M] | ideal@4.45 | loss | gap to leader |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|""")
for r in rows:
    P(f"| {r['shape']} | {r['T']} | {r['local_experts']} | {r['mb_needed']} | {r['mb_dram_ncu']} | {r['extra_reads']} | {r['loss_wait_route']} | {r['us_gather']} | {r['us_w13']} / {r['tbs_w13']} | {r['us_w2']} / {r['tbs_w2']} | {r['us_reread']} | {r['us_tail']} | {r['us_combine']} | {r['us_total_stamped']} | {r['us_ideal_445']} | {r['loss_total']} | {r['us_gap_to_leader']} |")
P("\nLoss vs 4.45 TB/s by phase (us) [Mod]. The columns sum to the total; stream excess excludes the re-read:\n")
P("| shape | wait+route | gather | W13 rate | W2 rate | split re-read | tail | combine | total |\n|---|---|---|---|---|---|---|---|---|")
for r in rows:
    P(f"| {r['shape']} | {r['loss_wait_route']} | {r['loss_gather']} | {r['loss_w13']} | {r['loss_w2']} | {r['loss_reread']} | {r['loss_tail']} | {r['loss_combine']} | {r['loss_total']} |")
P("""
Cross-check of the re-read against bytes [M]:
- DRAM minus needed is 10.5 MB at v128 (0 splits; activations and partials).
- v256s (1 split) is 36.5 MB over, about 10 + 26 MB, so 1 re-read.
- v256f (2 splits) is 59.7 MB over, about 10 + 50 MB, so 2 re-reads.
- T3's 25 MB per read checks out on the decode routings too.

## 3. Mapped onto the standalone MoE board (6 judge loads)

Board times, SGLang times and touched MB are [M] (29n §1, c1b era; geomean SGLang/ours = %.4f vs board 2.3226).
Per-T rates and hole sizes come from §2 (mean of sliding/full) [Mod]. Model = holes + MB_A/rA + MB_B/rB.

Split re-reads on the board [Mod] come from 200 CPU seeds of `reference.generate_input`. That is the judge's distribution; the GPU RNG picks other concrete routings.

| bs | mean extra reads | median | share of calls with a split |
|---|---|---|---|""" % d['geomean_base'])
spl=json.load(open('dev/research/split_reread_counts.json'))['standalone']
for bs in ('16','128','256'):
    v=spl[bs]; P(f"| {bs} | {v['mean']} | {v['median']} | {int(v['frac_pos']*100)}% |")
P("\nbs1/8 (TINY) and bs32 (max count < 64) never split. T3 found the judge's own bs256 seed has 3 extra reads (about 22 us) [M].\n")
P("| load | bs | ours us [M] | SGLang us [M] | MB [M] | W13 TB/s | W2 TB/s | holes us | re-read us (mean) | model us | residual |\n|---|---|---|---|---|---|---|---|---|---|---|")
for c,h in zip(calc,s['holes_all']['per_shape']):
    P(f"| {c['name']} | {c['bs']} | {c['ours']} | {c['sglang']} | {c['mb']} | {c['rA']} | {c['rB']} | {h} | {c['reread_mean']} | {c['model']} | {c['resid']} |")
lab={'loss_wait_route':'wait+route -> 0','loss_gather':'gather -> 0','loss_w13':'W13 rate at 4.45 TB/s (re-read excluded)','loss_w2':'W2 rate at 4.45 TB/s (re-read excluded)','reread_mean_view':'split re-read -> 0 (mean view)','reread_median_view':'split re-read -> 0 (median-of-ratios view)','loss_tail':'tail (B spread + barrier) -> 0','loss_combine':'combine -> 0','holes_all':'all holes -> 0 (route, gather, tail, combine)','w13_at_4.3':'W13 at 4.3 TB/s (incl. re-read)','all_ideal':'everything ideal @4.45'}
P("\nScore effect if ONE phase went to ideal on every load [Mod] (geomean multiplier; the leader needs x%.4f):\n" % s['leader_needed_gain'])
P("| phase | us saved (d1, d16, d32, v8, v128, v256) | score x |\n|---|---|---|")
for k,v in s.items():
    if k in lab: P(f"| {lab[k]} | {', '.join(str(x) for x in v['per_shape'])} | {v['gain']} |")
rd=s['reread_decode']
P(f"""
At the judge node's 4.07 TB/s ceiling (instead of 4.45), the stream-rate losses shrink to about x1.04 (W13) and x1.05 (W2) [Mod]. The holes and the re-read do not depend on the node.

**Re-read on the decode board [Mod]:** saves 6.9 us (d16s), 7.4 us (v256s) and 14.8 us (v256f), against layer spans [M, 0235] of 138.8 / 322.6 / 487.1 us.
- If the decode score is a geomean over the 12 shapes (assumption): x{rd['gain_all12']} with d16s included, x{rd['gain_T256_only']} for the T=256 shapes alone.
- That confirms T3's +0.3-0.5% for T=256, and adds about +0.4% from the MID split at d16s.
- T=32 and T=128 decode routings never split (max 16 / 43 tokens < 64).

## 4. Findings

1. **The leak is the holes, not one stream.** Non-streaming time (wait+route, gather, B tail + barrier, final combine) is 5.2-21.8 us per load, 7-22% of each load.
   - Removing it would be worth **x{s['holes_all']['gain']}** on the board.
   - It is node-independent.
   - Worst relative hit: decode 1 (5.6 of 25.6 us = 22%).
2. **Largest single phase: the W13 stream (phase A).** It runs at 3.47-3.90 TB/s at T >= 16 and is worst at T=256 (3.47-3.62 TB/s).
   - Rate alone: x{s['loss_w13']['gain']} at 4.45; about x1.04 at the judge node's 4.07.
3. **W2 is the slowest stream per byte at small T:** 2.95 TB/s at T=1 and 3.1-3.5 at T=8/16. The A->B bubble and ramp are not amortised over 9-28 MB.
   - x{s['loss_w2']['gain']} at 4.45; about x1.05 at 4.07.
4. **The split re-read is a small but clean line item.** It is x{s['reread_mean_view']['gain']} (mean view) or x{s['reread_median_view']['gain']} (median view) on the MoE board, almost all at bs256. On decode it is x{rd['gain_all12']}.
   - It's the cheapest fix to reason about: scheduling only, and d16f shows the L2 can already absorb a re-read when the chunks run close together.
5. Holes, plus both streams at the node ceiling, plus the re-read would give about x1.13 x 1.04 x 1.05 x 1.01, roughly x1.24. That is more than the leader's x1.158, so the leader's lead fits "fewer holes + a slightly better stream" without needing a faster node.
6. **Attack first:**
   - (a) Overlap the tail and combine with the W2 stream: x1.071 together. Combine at T >= 32 is 5-8 us.
   - (b) The W13 stream at T=128/256.
   - (c) Route, 2-3 us on every load (x1.035).
   - (d) The split re-read reorder (about +0.6-1.2% MoE, +0.9% decode), the cheapest to try.
7. Bytes: DRAM reads exceed the needed weight bytes by 2-6% [M vs Mod], and most of that excess at T=256 and d16s is the split re-read.

## 5. Caveats

- The decode-layer stamp rows and the standalone board use different routings. Rates and hole sizes are transferred by T.
  - Residual at decode 32 is -9.9 us: standalone c1b is faster there than this model.
- The stamps come from a DBG build (inflation <= 1.9 us vs uninstrumented).
- Median-of-ratios scoring: shape gains are mean-shape estimates unless marked median view.
- MID re-read cost per split on the board is set to 3.3 us (the average of d16s 6.9 and d16f ~0) [Mod].
""")
open('dev/research/GROKBOT_answer_2026-10-29u_moe_stream.md','w').write("\n".join(o))
