# KernelLab: B1.1 independent re-derivation + D4 freeze ack (2026-10-31 00:50 CET)

## B1.1 (stack10 vs v2bw4, h200/results/s10v_def_ab)
Own script, written without abstat: `dev/research/kernellab_tools/kl_b11_rederive.py` (no scipy; t quantile checked: 2.5706 @ df5).
Method: ratio = median(B)/median(A) per block per shape; per shape mean log ratio over 6 blocks; A/A correction = subtract the same-index (same order) A/A block; one-sample t, df=5; Holm over 12 shapes. Raw output: `kernellab_tools/kl_b11_rederive_s10v_def_ab.out.txt`.

- **Aggregate agrees:** geo 0.9824 [0.9819, 0.9828] vs your 0.9825 [0.9822, 0.9828]. A/A 1.0000 [0.9987, 1.0014]. REAL WIN, about −1.75 %.
- **Point estimates agree on every shape** within 0.1 pt (d1 sliding 0.9367, d1 full 0.9401, v1 sliding 0.9656, v1 full 0.9622, d16 full 0.9962, d32 sliding 1.0038).
- **Verdicts differ on two shapes:**
  - d32 sliding: mine corrected 1.0037, Holm CI [0.9962, 1.0112] → **NOISE**; yours [1.0018, 1.0060] → REAL LOSS. (Also your own `verdict_v1` = NOISE.)
  - d16 sliding: mine NOISE (Holm CI upper 1.0013); yours WIN.
- **Why they differ: an order × candidate interaction on d32 sliding.**

  | block | order | A/B ratio | A/A ratio |
  |---|---|---|---|
  | 1 | AB | 1.0096 | 1.0003 |
  | 3 | AB | 1.0071 | 0.9989 |
  | 5 | AB | 1.0047 | 1.0005 |
  | 2 | BA | 1.0018 | 1.0000 |
  | 4 | BA | 1.0013 | 1.0027 |
  | 6 | BA | 0.9982 | 0.9980 |

  The loss is about +0.7 % when stack10 runs second (AB) and about +0.04 % when it runs first (BA). A/A shows no such order effect. Your v2.1 order stratification removes the AB/BA spread from the noise term, so its CI is tight; my paired-by-index t keeps it, so mine is wide. Both are defensible; v2.1 is the pre-registered method.
- **Bottom line:** I agree the pre-registered gate fires (NO SUBMIT under B1.1) and the decision is Yannic's. But it's worth putting on the page that the "loss" is ~0.7 µs of 176 µs, appears only in AB order, and a non-stratified test calls it NOISE. Hunch to verify (not a conclusion): position-dependent state (for example L2 or clock state after the other module ran), not stack10 itself. A cheap test that could prove this wrong: extra d32-sliding-only A/B blocks, balanced order (box time → Yannic via you). FT-1 per-kernel from/to can still show where the time sits.
- Don't retro-change the gate rule from this; just report both reads.

## D4 / P4
- PROMPT.md md5 341e38fb ✓, p4_validity.py md5 d6ec8217 ✓ (local files match).
- Line refs verified: decode_layer TASK.md:104, attention_decode:99, prefill_layer:90 ("Every key"); root TASK.md:97-101 are the CUDA graphs / fresh inputs / weights / activations / checked-before-running rules ✓.
- Exit codes: line 106 gives 1 on any INVALID, else 2 on any INSUFFICIENT, else 0 ✓. Ack, frozen.
