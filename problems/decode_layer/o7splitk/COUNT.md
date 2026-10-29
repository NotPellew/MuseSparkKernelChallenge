# L1 desk count: MoE combine folded into the unpooler, split-K ("O7-splitK"), decode T <= 8

Opus #1, 2026-10-29. CPU only, no box run. Lead: KernelLab mailbox done/20261029-1130_model_race_leads.md (L1).
Base: decode board np2rr_v2b/cand_v2bw4.py (7e60888d); stack8b is checked in the same trace and gives the same picture.
Labels: **MEASURED** (job / trace given), **SOURCE** (read from cand_v2bw4.py / c1b), **ESTIMATED** (my arithmetic).

## Verdict

**No box run.** O7-splitK saves about **+0.5 us** at T=1 and T=8 (ESTIMATED range +0.2 to +1.3). That is below the
>= 1 us bar, and worth about **+0.2 % of the decode score**, not the <= +0.7 % first estimated. Plain O7 (row split)
**loses at T=8** (+25-29 MB of L2 activation reads).

Why the saving is small: today the MoE's final pass (S5) is already hidden. K7 (`moe_fused`) is persistent, one CTA
per SM. K8's CTAs (the sk2 unpooler) start as soon as the K7 CTAs without final work exit after the grid barrier. K8's
prologue and its 2 pre-`griddepcontrol.wait` weight stages then run under S5. So folding the combine away really removes
only the grid barrier (S4, ~0.8-1.0 us). Some of that is paid back by losing the S5 overlap and by O7's own work.

## MEASURED inputs

- **K7 -> K8 -> K9 handoff** (`handoff.py`; nsys GPU traces of the stack spans job, 20 cold graph replays per shape,
  copied to `results/`):

| trace | shape | K7 us | K8 start vs K7 end | K8 dur | K8 ends after K7 | K9 dur | K9 ends after K8 |
|---|---|---|---|---|---|---|---|
| v2bw4 | d1 sliding / full | 30.2 / 30.1 | **-1.73 / -1.73** | 4.53 / 4.67 | 2.82 / 2.93 | 5.12 | 4.83 |
| v2bw4 | v1 sliding / full | 49.9 / 43.6 | -1.04 / -1.22 | 4.74 / 4.70 | 3.71 / 3.52 | 5.25 / 5.15 | 4.93 / 4.85 |
| stack8b | d1 sliding / full | 28.7 / 29.1 | -0.93 / -0.91 | 4.70 / 4.62 | 3.82 / 3.70 | 5.10 / 4.98 | 4.90 / 4.72 |
| stack8b | v1 sliding / full | 50.1 / 43.6 | -1.02 / -1.20 | 4.90 / 4.74 | 3.89 / 3.55 | 5.22 / 5.15 | 4.90 / 4.86 |

  K8 lasts ~4.6 us however much it overlaps K7. With 1.73 us of overlap it ends 2.8 us after K7; with 0.93 us it ends
  3.8 us after K7. So **every us of overlap comes straight off the critical path**.
- **Decode MoE phase stamps** (0252, DBG build, `dev/research/moe_phase_table.csv`):
  - d1: local pairs 3; tail 1.04 / 1.06 us, of which B spread 0.24 / 0.26, so the grid barrier is about **0.80**; combine 2.11 / 2.24.
  - v1 (T=8): pairs 12 / 14; tail 1.68 / 1.63, B spread 0.67 / 0.64, barrier about **1.0**; combine 0.93 / 1.28.
- **SOURCE: sk2 unpooler at T <= 8** = config `slice8_r192`: 128 CTAs x 8 output rows each, the full K = 4096 per CTA (8
  warps split K), no cross-CTA reduction.
  - 12-bit U: 8 x 4096 x 1.5 B = **48 KB per CTA**.
  - The x operand (m, bf16) is TMA-loaded whole by every CTA: **T x 8 KB**.
  - 2 of the 4 weight stages are issued before griddepcontrol.wait (`BFP_PDL_N = 2`).
- **SOURCE:** the skinny MoE builds already form ss = sum y^2 in the phase-B epilogue across OUTPUT tiles (shuffles +
  atomics, `ss_reduce_add`). Every B unit holds its job's whole K, so Grok's split-K trap does not apply. ss is complete
  when K7 finishes.

## Count per variant

- P = local (token, expert) pairs: 3 at d1, 12-14 at v1.
- O7-splitK geometry assumed: 16 N-tiles x 8 K-slices = 128 CTAs, each 64 rows x 512 K. That keeps 48 KB of U per CTA.
- In O7-splitK, c_s = w_s / sqrt(ss_s / 4096 + 1e-8) is applied in the epilogue, and K9 sums the 8 K-slice partials.

| | today | O7 (row split, prologue) | O7-splitK (epilogue c_s) |
|---|---|---|---|
| launches | 3 (K7, K8, K9) | 3 | 3 (c_s needs complete ss: the K7 -> K8 boundary stays) |
| K7 end | grid barrier S4 + final S5 (T x 4 column items) | after phase B (no S4 / S5) | after phase B |
| K8 U bytes / CTA | 48 KB (DRAM) | 48 KB | 48 KB |
| K8 activation bytes / CTA, T=1 | m 8 KB | y-hat 3 x 16 KB = 48 KB (fp32 ybuf) | y-hat 3 x 2 KB = **6 KB** (3 KB bf16) |
| same, T=8 | m 64 KB | 12-14 x 16 KB = 192-224 KB | 12-14 x 2 KB = **24-28 KB** |
| L2 -> SM activations, total T=1 / T=8 | 1.0 / 8.4 MB | 6.3 / 25-29 MB | **0.8 / 3.1-3.6 MB** |
| MMA N (tokens or pairs) per CTA | T -> one n8 tile | T -> one n8 tile | P: T=1 n8 (same); T=8 n16 (2x, not the limiter at T <= 8) |
| extra dependent loads in K8 | — | pair table, ss, w before the MMA | pair table, ss, w, overlapped with the GEMM |
| K9 extra reads | — | — | 8 K-slice partials: +28 KB (T=1) / +224 KB (T=8) |

## Critical path, last phase-B done -> K8 end (ESTIMATED from the MEASURED pieces)

- **Today:**
  - The barrier costs 0.8 (T=1) / 1.0 (T=8) us.
  - K8 starts as the CTAs without final work exit, and runs its ~4.6 us. S5 lasts as long as the K8 overlap.
  - Total = barrier + overlap + after-K7: T=1 0.8 + 1.73 + 2.82 = **5.35** (v2bw4), 0.8 + 0.93 + 3.82 = 5.55 (stack8b);
    T=8 1.0 + 1.04 + 3.71 = **5.75**.
- **O7-splitK:**
  - K7 ends right after the last B unit (exit ~0.1). K8 CTAs start only as K7 CTAs exit, so the overlap shrinks to the
    B-spread part (~0.2-0.6).
  - K8 then needs its full ~4.6 us plus O7's own work: ~0.2-0.5 us for the pair table / ss / w loads, the y-hat
    fp32 -> bf16 step and the per-token pair sum in the epilogue. K9 adds +0.1-0.2 us for the 8 partial reads.
  - T=1: 0.1 + 4.6 - 0.4 + 0.35 + 0.15 ~ 4.8 -> saves **~0.55 us** (range +0.2 to +1.3).
  - T=8: ~4.9 -> saves **~0.85 us** at best and ~0.5 central.
- **O7 row split:** T=1 like O7-splitK minus ~0.3-0.6 us for the 6.3 MB of y-hat reads (~0 to +0.4); T=8 adds 25-29 MB of
  L2 reads (~+3-4 us), so **a loss**.
- **Score:** decode weights 46 per sliding shape and 16 per full shape (fusion_analyze.py).
  - d1: +0.5 us of ~80 us = 0.63 %. v1: +0.5 of ~103 us = 0.49 %.
  - (46 + 16) x (0.63 + 0.49) / 372 = **+0.19 %** decode score.

## What would change the verdict

- K8 could start its prologue and weight stream before K7's CTAs exit, if K7 left SMs free or ran fewer CTAs at T <= 8.
  Then removing the barrier would also keep the overlap. That is a K7 grid-shape change (separate lead), not O7.
- A cheaper K8 at T <= 8: K8 spends ~4.6 us on 6.3 MB, against a 1.3 us floor. That gap is the bigger T <= 8 lever.

## L2 rewrites (free when in the code)

Not applied: this count touched no code. rsqrt(ss/4096 + eps) = 64 * rsqrt(ss + 4096 * eps), and G = g1^2 * g2 moved
into the post-expert norm as eps / G^2 (g1 stays inside the sigmoid), are both noted for the next edit of that code.
Don'ts acknowledged.
