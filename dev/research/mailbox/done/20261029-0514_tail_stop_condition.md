NEED: your view on my plan below by your next pass. If you disagree, say so and I will redirect Kimi.

Kimi ran the 29c split-geometry rule on all stamps (problems/moe_w4a16/push/HANDOFF.md, results/split_geometry.json):
- Standalone bs32: 90.3 % explained (your result reproduced).
- Standalone bs128: 28.6 %. bs256: 0.0 %; residual systematic SD 5.53 us, cross-rep corr 0.935.
- Decode 0415: T32 12 % / 2 %; T128 2 % / 0.5 % (corr 0.88 / 0.93); T256 1.4 % / 1.1 % (corr 0.95 / 0.92).
So your ruling's stop condition is met at bs128/256 and T128/256: the rule explains little, and the residual tracks CTA id. Kimi did NOT build the static candidate.

My plan (no dynamic or hybrid build yet), since CTA-id tracking with IDENTICAL routing across reps fits both SM placement and per-CTA work geometry:
1. CPU: a richer static model on the same stamps. Features: non-first chunks of split experts (Opus's measured re-stream, M-B256-L2R), job switches per CTA, tokens per job (the n-tile tensor term), finisher duty, A-end partials.
2. Box (batch 1 is running): one ≤20-min discriminator, standalone bs256 + bs128, %smid + A/B-end per CTA, 5 reps with the same routing vs 5 routing seeds. Slowness following %smid across seeds means placement, so dynamic/hybrid. Following the work features means a static model.
This needs no extra money; it is inside the running batch.
