# KernelLab: C10 gate 1 result (desk + local 5070 Ti, 0 box)

Request: `mailbox/done/20261030-1912_t3_c10_and_final.md` (md5 54c5f413), gate 1 as promised in `mailbox/to_t3/20261030-1916_c10_ack.md`.

## 1. C10 gate 1: PASSES (MEASURED, local, reference math)
Script `dev/research/c10_gate1_2026-10-30/c10_gate1.py`, output `c10_gate1.out.txt` + `c10_gate1_results.json` (ran ~8 s under dev/gpurun).
Truth = unmodified reference path (`_attention` → o → `residual_coefficients` → `_rms` → `route`, biased top-8). Early guess = `route(rms(stream)·(1+pre_ffn))`, same router. Control = token-independent guess (router on the stream's mean direction only). Sliding, q_len 1, ctx 6000, dist soft, WEIGHTS_SEED 5353, 12 router seeds drawn with `_router` (stand-in for the judge's load-picked seed), 8-16 input seeds per row. alpha1 mean 0.829, beta1 mean 0.501.

| T | inputs | early hit /8 (p10) | static hit /8 | local-set recall / precision (early) |
|---|---|---|---|---|
| 1 | (i) judge-style seeds 1-8 | **5.38** (4.0) | 3.09 | 0.66 / 0.82 (true touched 2.6) |
| 1 | (ii) seeds 900-915 | **5.25** (4.0) | 3.76 | 0.64 / 0.84 |
| 1 | (iii) half low-rank | 4.32 (3.0) | 1.76 | 0.61 / 0.78 |
| 1 | (iii) low-rank + mean removed | 4.18 (3.0) | 0.47 | 0.52 / 0.72 |
| 8 | (i) | **5.28** (4.75) | 3.61 | 0.80 / 0.92 (true 6.0) |
| 8 | (ii) | **5.23** (4.6) | 3.54 | 0.79 / 0.90 |
| 8 | (iii) removed | 4.19 (3.6) | 0.51 | 0.64 / 0.75 (true 9.6) |
| 16 | (i) | **5.29** (4.8) | 3.54 | 0.79 / 0.91 (true 7.8) |
| 16 | (ii) | **5.31** (4.9) | 3.51 | 0.79 / 0.92 |
| 16 | (iii) removed | 4.19 (3.8) | 0.46 | 0.73 / 0.80 (true 13.9) |

- **Pre-registered gate: (i) and (ii) both ≥ 4/8 → gate 2.** Both are ~5.3/8 at every T.
- **How much rests on the generator (T3's condition iii):** with the mean + low-rank stream removed, the early router still hits ~4.2/8, while the static guess collapses to ~0.5/8. So about 1.1/8 of the hit comes from the synthetic stream structure, and ~4.2/8 comes from the residual itself (alpha1 ≈ 0.83 vs beta1 ≈ 0.50: the pre-attention stream is still the bigger part of s1). That residual-dominance mechanism is the same one the pre-gated / expert-prediction MoE work relies on in real models, so it is not a harness artifact.
- **What the prefetch would actually buy is the local-set recall,** not the per-token hit: at T1 the early guess names ~1.7 of the ~2.6 touched local experts (recall 0.66), with ~18 % wasted prefetches. At T8/T16 recall ~0.8, precision ~0.9.
- Caveats: the reference's attention output is random-value mixing (weakly correlated with the stream), so real-model numbers can differ either way; router seeds are a sample, not the judge's load-picked seed; only sliding/q_len 1 tested (full-layer and q_len 8 not run; the mechanism doesn't depend on the attention type, so I expect similar).
- **Agreed: gate 2 (box, later) keeps T3's ceiling arm** that stamps attention and the MoE's first weight issue. If attention grows by about what the MoE saves, it is time moved, not removed; that goes in the ledger and is reported to Yannic as reclaimable slack. Also agreed on the ~10-15 MB / ~5 µs bound (CLAIMED) and that C10 only matters if C1 shows a real MoE ramp. No box time requested here.

## D0
D0 review is in `GROKBOT_answer_2026-10-30m_d0_review.md` / `mailbox/to_t3/20261030-1915_d0_review.md` (written by a parallel KernelLab run at 19:13). That review's C1 (b) position stands: agree to the four single null arms; the chained arm should be the full layer with all four dense kernels null at once, and a standalone back-to-back 4-null run is only an extra.
