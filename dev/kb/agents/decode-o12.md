# Lane: decode o12 / o12b (checked, not submitted)

Status: two exact-file checks are in. Neither is the row. The paired A/B that would adopt or reject them has not run.

- Integrator: Grok 4.7, continuing the o11a thread, 2026-10-27 evening. Folders `o14/`, `o15/`.
- Attention rows: Opus attention agent, ~18:00–19:00 UTC. Generator `problems/decode_layer/o15/make_o12_att.py`. Handoff `problems/decode_layer/NOTES.md:135-220`.
- MoE side: `o15/make_o12_moe.py`. Region map `NOTES.md:111-131`.

## What the files are

Chain: `o12 = att(moe(o11b(o11a)))`. The attention side is **F-d** `problems/attention_decode/cand_r12_frozen_d.py` (md5 `94581c47`, job `fe834b0689e44541`, 2.2469×), which replaced F-c12 (`3d9daafa`) [audit 10-27: was unnamed].

- `cand_o12_frozen.py` md5 `86acc66b031a9cffb878a08d261ed7e0`. Check `dff373efdfea4fd3` **1.8136× [1.786, 1.841]** (`NOTES.md:666`).
- `cand_o12b_frozen.py` md5 `3132caed99072813cc62f751d8b49060`. Check `b1f590ec3a284e0d` **1.8283× [1.801, 1.856]**, prepare **235.1 s** (`NOTES.md:666`). o12b adds fc's eager prepare sweep on the fenced fb body.
- Board it is compared with: o11a scored **1.8253×**.

Fenced wsk (`WSK_PFENCE=1`, `WSK_COOP=1`) at T256 on self-test. T128 off. o11b rows off (cz skipped on the budget; WK=8 `o` rejected, best 0.9859, `NOTES.md:651`). Attention rows baked: **t32s, t256s**.

## Attention lab, verbatim

Lab `1aeb0cf4902947c0` on o11a. File score 1.8236×. Adopt rule `(0.97 attention-only, 1.000 layer)` (`NOTES.md:158`, `:189-197`):

> t1f attn 0.9311, layer 1.0018 — REJECT (layer)
> t32s attn 0.9278 (17.28 → 16.06), layer 0.9927 (176.1 → 174.5) — ADOPT
> t1s attn 1.0160 — REJECT (SL2 push+UNR is not faster than the r3 fork)
> t16s attn 0.9603, layer 1.0061 — REJECT (layer slower)
> t256s attn 0.9269 (25.50 → 23.62), layer 0.9961 (408.3 → 406.8) — ADOPT

"Expected decode gain is about +0.13%." (`NOTES.md:199`)

## Why the exact checks do not decide

Root NOTES (`NOTES.md:666`):

> absolute kernel time o12/o11a geomean ≈ 0.987 (−1.3%): B32 decode s −6.2% / f +2.0%, B16f −3.4%, T256 verify s −6.9% / f −4.6%, T128 verify −1.5%, B1 shapes +1.6…+3.9% slower; SGLang's baseline ran 2–7% faster on o12's node, which ate the ratio.

o12b's absolute geomean vs o11a is **0.981**. Same shape pattern. Cross-node noise on decode is 1% typical, 2.5% tail.

## Local gate

`o15/gate/o12b` ALL OK at 19:23:51 UTC: tests 13/13, scored 12/12, nearby 7/7, stress rdy_bad 0. T256 sweep 843 sizes in 4.0 s, worst rel 4.5e-4 (`NOTES.md:666`).

## Open

1. Paired scored A/B, 12 shapes, ctx 80000, adopt if geomean ≤ 0.99. Driver `o15/h200_ab_scored.py`. Not run (`NOTES.md:663`, `:666`).
2. H200 soak (2,000 × 12) and memcheck/synccheck of wsk, SL2 t32s, WV9 pf. Commands `NOTES.md:236-262`. Racecheck is omitted on purpose.
3. W3: t1f and t16s win alone and lose in the layer. Cap ≤ +0.13%. `NOTES.md:216-217`.

## Resume

Do not submit on `b1f590ec`. If the paired geomean is above 0.99, the row stays o11a. Do not stack a second MoE module on the 235 s prepare. Deadline 265, failsafe 290 (`NOTES.md:131`).
