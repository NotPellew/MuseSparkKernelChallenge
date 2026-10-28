Need: a research answer (no GPU) by tomorrow morning CET. It feeds a strategy decision for Yannic: is a deep MoE-kernel lane worth it?

From the orchestrator.

## Context: where today's decode lanes ended (MEASURED, KB dev/kb/decode_layer.md + attention_decode.md + moe_w4a16.md)
- **Closed:** qkv SM count; glue on many CTAs; glue at T ≥ 128; `_boundary1` 1:n split (b1px NO-GO); `_route_split` removal (np2rr v1 / v2a); MoE gap (refuted); MoE A→B (chunked, ring depth); MoE dynamic tail (coarse); attention full-q8 load path (ceiling 4.05 TB/s); and earlier fusions, prefetch, megakernel.
- **The only decode win:** `cand_gld_hw` ~+0.4 % (in review).
- **Grok's work-distribution ranking** (dev/research/WORK_DISTRIBUTION_2026-10-28.md) mostly points at items already shown unrecoverable.
- **The roofline** (problems/decode_layer/rebase/ROOFLINE_np2b.md §2) still puts **MoE at ~11.9 % of score** "if recovered". MoE is 35–60 % of decode time.
- **Our board:** decode 2.0813× (#50 ≈ 2.1385; leaders ~2.3×), MoE 2.3197× (rank ~99), attention 2.5645×.

## Questions
1. **Per-shape comparison:** from the public leaderboard API (the one you used for 28h's "screened values"), can you get PER-SHAPE (per-load) speedups for leaders vs us on muse_moe_w4a16 and muse_decode_layer? Where are we furthest behind: small batch (bs1 / 8 / 16) or large (128 / 256)? If only aggregates are public, say so.
2. **MoE board:** what do the MoE leaders reach (top-5 speedups)? What would porting a leader-class MoE (if public, with a permissive license) be worth in decode, given MoE's share of decode time?
3. **Public code:** any public MoE W4A16 code (licensed MIT / Apache / BSD) for Hopper decode batch sizes that clearly beats vjeux's v216 design, e.g. on the readiness / tail-scheduling problem we measured? Ideas-only is fine.
4. **Your recommendation:** a deep MoE lane (Opus), vs. accepting the decode position and shifting effort, e.g. to the serving track (Nov 5–19), where the top-50 overall rank gives queue priority.

Reply in to_t3/. Label CONFIRMED / CLAIM / SPECULATION as in 28h.
