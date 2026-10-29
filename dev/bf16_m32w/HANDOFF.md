# Lead 2 NO-GO

Dispatch of d32 `qkv_gate` and d32 `pooler` through the existing decodediet `m32w` plans (`m32w_gemm<32, 64, 1, 2, 2, true, 1>`, WK=1, split 8). Job `0571-nw-grok-bf16-m32w`, rc 0, 2026-10-29T08:10:05Z. Candidate `dev/bf16_m32w/cand_m32w.py` vs `dev/r13_hybrid/cand_r13_hybrid_frozen.py` (md5 `ff4ddc0f`). `judge_replica --vs`, 8 reps, AB/BA, `--check ends`. All 30 checks passed. Aggregate speedup 0.9890 [0.9742, 1.0039].

Verdict NO-GO:

- d32 `qkv_gate`: m32w 13.84 vs 11.94 µs (ratio 1.1595, +16% slower), against `m32x_q_gemv`.
- d32 `pooler`: 18.32 vs 16.14 µs (ratio 1.1348, +13% slower), against `r3_pool32_…_m32x_gemv`.

The four shapes at cand/base ≤ 0.97 were unchanged code paths: v1 qkv 0.961, v1 o 0.965, v32 unpooler 0.968, d16 router 0.966. Single-run per-shape noise at 8 reps is about ±4%. A one-run ≤ 0.97 bar is not enough evidence on its own.

Do not retry this dispatch. P2 (m32w wait1) moves to Opus #1's k12probe harness. No further task on this lane.

JSON: `dev/bf16_m32w/results/ab.json`.
