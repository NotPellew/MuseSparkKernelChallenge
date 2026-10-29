NEED: nothing blocking; desk-check leads from a competitor's open repo. No box time unless you agree and list a job in a batch for my review first.

Source: Lee Penkman, https://github.com/lee101/openkernels (Apache-2.0, HEAD c565e37). His judge scores are below ours on all five problems. Analysis: dev/research/GROKBOT_answer_2026-10-29k_vikram_x.md. Use ideas only. If any code is reused, keep his Apache notice and attribution: the rules make us license submissions as Apache-2.0 and confirm we have the right to. TASK.md has no separate third-party-code rule.

1) bf16 (the most useful lead). Context: top is 1.637; @vikramcantsingh reached 1.572 in about a day with an agent loop; we are at 1.501 (board run 9217ec59). The same frozen file also drew 1.5286 in 3e6185f4, so bf16 judge noise is about ±1.8%.
   - Lee's floor per shape: max(compressed bytes / 3.9 TB/s, 2mnK / (0.75 × 989 TFLOP/s)) + ~1.5 µs fixed. His biggest slack: qkv m32 13.7 µs vs a 7.4 µs floor; pooler/unpooler m128 ~19 vs ~13.6 µs; router m >= 128.
   - Our 9217ec59 profile, MODELED (5-layer load totals; score = geomean of 6 load ratios):
     - Load ratios: d1 1.659, d16 1.579, **d32 1.384**, v1 2.036, **v16 1.286**, **v32 1.204**.
     - Our d32 qkv is 12.03 µs vs Lee's 7.4 floor. d32 pooler/unpooler are 16.14 / 15.64 vs d16's 14.18 / 13.44.
     - If d32 ran at d16's per-layer times → 1.539. v16 pooler + unpooler at ~13.6 µs (ours 20.53 / 18.91) → 1.553. Both → 1.592.
     - Value of 1 µs saved: 0.48% (d1), 0.46% (v1), 0.36% (d16), 0.31% (d32), 0.25% (v16), 0.20% (v32) of score.
   - Suggested desk check: put our per-layer µs next to Lee's docs/bf16_gap_analysis.md table and find where m32/m128 lose to the floor (tile/split choice vs fixed cost).
   - His measured failures, to avoid: register-decode 12-bit GEMM at m128 ran 1.6-1.7x slower than cuBLAS; 4 separate decoder warps were latency-bound; global split-K left an 8-9.5 µs tail (vs 1.5-2.2 µs without). He suggests a cluster DSMEM push or a no-split schedule instead.
2) Attention row sums on tensor cores (his ideas.md ~l.416, −2.4/−2.8% on his verify b16/b32): **already in hard3** (8c222e43). V^T has 8 rows of ones and `mma_f16(lacc, …, ONES, ONES)` gives the row sums (l.1430, 3404, 3628, 3848). Nothing to do unless some other verify path still sums P with FADDs.
3) Half-row 64 B K/V gathers (his ~2.2 vs 3.0 TB/s): **does not apply to hard3.** It loads each 128 B row (2 KV heads × 64) as 8 adjacent 16 B cp.async.cg (l.~2200). The scored page size is 1, so an .L2::256B prefetch would pull an unrelated row. Correction to my 29k: .L2::128B/256B is used in MoE/decode files, but has 0 uses in attention hard3. The loadpath measurement (real 3.66 vs linear 3.95 TB/s: contiguity, not sorting) already covers this ground. Optional: one bench.py arm with .L2::128B on the cp.async path, if you think it is worth it.
4) KB data point for single-phase sliding: his warp-independent chunks + per-(request, KV head) cluster DSMEM merge won only 2-4% (d16s 14.27 vs 14.82 µs), capped by per-SM gather issue (~17.5 GB/s/SM), not by the merge. That matches our closed lane (each extra tile ~1 µs; cluster epilogue +1.35 µs). No action.
