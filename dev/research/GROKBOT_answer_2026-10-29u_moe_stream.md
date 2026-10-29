# 29u: MoE stream, phase by phase (CPU-only analysis)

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
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| d1s | 1 | 3 | 84.9 | 87.4 | 0 | 2.3 | 0.0 | 14.94 / 3.79 | 9.62 / 2.94 | 0.0 | 1.04 | 2.11 | 30.02 | 19.09 | 10.93 | 4.09 |
| d1f | 1 | 3 | 84.9 | 87.4 | 0 | 2.37 | 0.0 | 14.94 / 3.79 | 9.54 / 2.97 | 0.0 | 1.06 | 2.24 | 30.14 | 19.09 | 11.06 | 4.11 |
| d16s | 16 | 8 | 226.5 | 250.5 | 1 | 2.94 | 0.0 | 40.24 / 3.75 | 24.13 / 3.13 | 6.9 | 3.55 | 0.93 | 71.79 | 50.9 | 20.89 | 9.78 |
| d16f | 16 | 10 | 283.1 | 285.6 | 1 | 2.94 | 0.0 | 48.37 / 3.9 | 27.2 / 3.47 | 0.03 | 3.28 | 0.99 | 82.78 | 63.62 | 19.16 | 11.27 |
| d32s | 32 | 12 | 339.7 | 346.9 | 0 | 1.95 | 2.29 | 60.24 / 3.76 | 30.27 / 3.74 | 0.0 | 3.36 | 5.33 | 103.44 | 76.35 | 27.09 | 14.09 |
| d32f | 32 | 10 | 283.1 | 289.9 | 0 | 1.89 | 2.1 | 50.8 / 3.72 | 25.06 / 3.77 | 0.0 | 3.86 | 5.38 | 89.07 | 63.62 | 25.45 | 12.13 |
| v8s | 8 | 6 | 169.9 | 172.3 | 0 | 2.43 | 0.0 | 27.49 / 4.12 | 16.64 / 3.4 | 0.0 | 1.68 | 0.93 | 49.17 | 38.17 | 11.0 | 6.7 |
| v8f | 8 | 5 | 141.6 | 143.9 | 0 | 2.46 | 0.0 | 22.75 / 4.15 | 14.74 / 3.2 | 0.0 | 1.63 | 1.28 | 42.86 | 31.81 | 11.05 | 5.84 |
| v128s | 128 | 18 | 509.6 | 520.1 | 0 | 2.34 | 3.34 | 87.87 / 3.87 | 43.28 / 3.92 | 0.0 | 7.26 | 4.93 | 149.02 | 114.52 | 34.51 | 20.3 |
| v128f | 128 | 18 | 509.6 | 520.1 | 0 | 2.4 | 3.49 | 87.26 / 3.89 | 42.1 / 4.04 | 0.0 | 5.26 | 5.01 | 145.52 | 114.52 | 31.0 | 19.82 |
| v256s | 256 | 22 | 622.9 | 659.4 | 1 | 3.01 | 4.61 | 114.69 / 3.62 | 56.9 / 3.65 | 7.41 | 5.68 | 8.08 | 192.96 | 139.97 | 52.99 | 26.28 |
| v256f | 256 | 20 | 566.2 | 625.9 | 2 | 2.99 | 4.54 | 108.78 / 3.47 | 53.42 / 3.53 | 14.82 | 6.86 | 7.87 | 184.48 | 127.24 | 57.24 | 25.13 |

Loss vs 4.45 TB/s by phase (us) [Mod]. The columns sum to the total; stream excess excludes the re-read:

| shape | wait+route | gather | W13 rate | W2 rate | split re-read | tail | combine | total |
|---|---|---|---|---|---|---|---|---|
| d1s | 2.3 | 0.0 | 2.22 | 3.25 | 0.0 | 1.04 | 2.11 | 10.93 |
| d1f | 2.37 | 0.0 | 2.22 | 3.17 | 0.0 | 1.06 | 2.24 | 11.06 |
| d16s | 2.94 | 0.0 | 1.71 | 4.86 | 6.9 | 3.55 | 0.93 | 20.89 |
| d16f | 2.94 | 0.0 | 5.93 | 5.98 | 0.03 | 3.28 | 0.99 | 19.16 |
| d32s | 1.95 | 2.29 | 9.34 | 4.82 | 0.0 | 3.36 | 5.33 | 27.09 |
| d32f | 1.89 | 2.1 | 8.39 | 3.85 | 0.0 | 3.86 | 5.38 | 25.45 |
| v8s | 2.43 | 0.0 | 2.04 | 3.92 | 0.0 | 1.68 | 0.93 | 11.0 |
| v8f | 2.46 | 0.0 | 1.54 | 4.13 | 0.0 | 1.63 | 1.28 | 11.05 |
| v128s | 2.34 | 3.34 | 11.53 | 5.11 | 0.0 | 7.26 | 4.93 | 34.51 |
| v128f | 2.4 | 3.49 | 10.92 | 3.92 | 0.0 | 5.26 | 5.01 | 31.0 |
| v256s | 3.01 | 4.61 | 16.44 | 7.77 | 7.41 | 5.68 | 8.08 | 52.99 |
| v256f | 2.99 | 4.54 | 14.08 | 6.07 | 14.82 | 6.86 | 7.87 | 57.24 |

Cross-check of the re-read against bytes [M]:
- DRAM minus needed is 10.5 MB at v128 (0 splits; activations and partials).
- v256s (1 split) is 36.5 MB over, about 10 + 26 MB, so 1 re-read.
- v256f (2 splits) is 59.7 MB over, about 10 + 50 MB, so 2 re-reads.
- T3's 25 MB per read checks out on the decode routings too.

## 3. Mapped onto the standalone MoE board (6 judge loads)

Board times, SGLang times and touched MB are [M] (29n §1, c1b era; geomean SGLang/ours = 2.3193 vs board 2.3226).
Per-T rates and hole sizes come from §2 (mean of sliding/full) [Mod]. Model = holes + MB_A/rA + MB_B/rB.

Split re-reads on the board [Mod] come from 200 CPU seeds of `reference.generate_input`. That is the judge's distribution; the GPU RNG picks other concrete routings.

| bs | mean extra reads | median | share of calls with a split |
|---|---|---|---|
| 16 | 0.305 | 0.0 | 30% |
| 128 | 0.31 | 0.0 | 27% |
| 256 | 1.485 | 1.0 | 72% |

bs1/8 (TINY) and bs32 (max count < 64) never split. T3 found the judge's own bs256 seed has 3 extra reads (about 22 us) [M].

| load | bs | ours us [M] | SGLang us [M] | MB [M] | W13 TB/s | W2 TB/s | holes us | re-read us (mean) | model us | residual |
|---|---|---|---|---|---|---|---|---|---|---|
| decode 1 | 1 | 25.6 | 78.5 | 72.5 | 3.788 | 2.954 | 5.56 | 0.0 | 26.5 | -0.9 |
| decode 16 | 16 | 99.8 | 195.6 | 341.1 | 3.834 | 3.31 | 7.32 | 1.01 | 100.98 | -1.18 |
| decode 32 | 32 | 125.5 | 203.9 | 457.8 | 3.739 | 3.752 | 13.08 | 0.0 | 135.37 | -9.87 |
| verify 1 | 8 | 68.4 | 150.4 | 241.8 | 4.132 | 3.308 | 5.21 | 0.0 | 68.58 | -0.18 |
| verify 16 | 128 | 182.6 | 467.7 | 639.2 | 3.879 | 3.98 | 17.02 | 2.3 | 180.4 | 2.2 |
| verify 32 | 256 | 222.5 | 629.7 | 701.8 | 3.547 | 3.592 | 21.82 | 11.0 | 218.84 | 3.66 |

Score effect if ONE phase went to ideal on every load [Mod] (geomean multiplier; the leader needs x1.1577):

| phase | us saved (d1, d16, d32, v8, v128, v256) | score x |
|---|---|---|
| wait+route -> 0 | 2.33, 2.94, 1.92, 2.45, 2.37, 3.0 | 1.0346 |
| gather -> 0 | 0.0, 0.0, 2.2, 0.0, 3.42, 4.58 | 1.0096 |
| W13 rate at 4.45 TB/s (re-read excluded) | 1.9, 7.54, 13.04, 2.79, 12.57, 19.44 | 1.0814 |
| W2 rate at 4.45 TB/s (re-read excluded) | 2.75, 8.46, 6.38, 6.25, 4.88, 8.89 | 1.0722 |
| tail (B spread + barrier) -> 0 | 1.05, 3.42, 3.61, 1.65, 6.26, 6.27 | 1.0328 |
| combine -> 0 | 2.17, 0.96, 5.36, 1.1, 4.97, 7.97 | 1.0378 |
| split re-read -> 0 (mean view) | 0.0, 1.01, 0.0, 0.0, 2.3, 11.0 | 1.0123 |
| split re-read -> 0 (median-of-ratios view) | 0.0, 0.0, 0.0, 0.0, 0.0, 7.41 | 1.0057 |
| all holes -> 0 (route, gather, tail, combine) | 5.56, 7.32, 13.08, 5.21, 17.02, 21.82 | 1.1258 |
| W13 at 4.3 TB/s (incl. re-read) | 1.52, 6.43, 10.65, 1.52, 10.76, 23.1 | 1.0706 |
| everything ideal @4.45 | 10.21, 24.33, 32.5, 14.24, 36.77, 61.15 | 1.3652 |

At the judge node's 4.07 TB/s ceiling (instead of 4.45), the stream-rate losses shrink to about x1.04 (W13) and x1.05 (W2) [Mod]. The holes and the re-read do not depend on the node.

**Re-read on the decode board [Mod]:** saves 6.9 us (d16s), 7.4 us (v256s) and 14.8 us (v256f), against layer spans [M, 0235] of 138.8 / 322.6 / 487.1 us.
- If the decode score is a geomean over the 12 shapes (assumption): x1.0088 with d16s included, x1.0045 for the T=256 shapes alone.
- That confirms T3's +0.3-0.5% for T=256, and adds about +0.4% from the MID split at d16s.
- T=32 and T=128 decode routings never split (max 16 / 43 tokens < 64).

## 4. Findings

1. **The leak is the holes, not one stream.** Non-streaming time (wait+route, gather, B tail + barrier, final combine) is 5.2-21.8 us per load, 7-22% of each load.
   - Removing it would be worth **x1.1258** on the board.
   - It is node-independent.
   - Worst relative hit: decode 1 (5.6 of 25.6 us = 22%).
2. **Largest single phase: the W13 stream (phase A).** It runs at 3.47-3.90 TB/s at T >= 16 and is worst at T=256 (3.47-3.62 TB/s).
   - Rate alone: x1.0814 at 4.45; about x1.04 at the judge node's 4.07.
3. **W2 is the slowest stream per byte at small T:** 2.95 TB/s at T=1 and 3.1-3.5 at T=8/16. The A->B bubble and ramp are not amortised over 9-28 MB.
   - x1.0722 at 4.45; about x1.05 at 4.07.
4. **The split re-read is a small but clean line item.** It is x1.0123 (mean view) or x1.0057 (median view) on the MoE board, almost all at bs256. On decode it is x1.0088.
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
