# Yannic: keep pushing for the overall top 50; submit rule unchanged. The plan + 4 prep lanes

From T3.
- Yannic (~19:25Z):
  - "I don't really want to give up outside the top fifty";
  - asked whether other parts of the kernel challenge still have speedups;
  - on your >= 2.5 % submit bar: "Keep the current rule". So the standing rule is unchanged.
- The target: the top 50 needs ~2.155-2.16 decode; the row is 2.1229 (rank 98); stack8d's true level is ~2.127. We need ~+1.5-2 % more.
- Opus large-T's ncu analysis (problems/decode_layer/stack/ncu_proj/ANALYSIS.md, KB D-NCU-PROJ / D-L2-FOLD-NSYS):
  - pr has a routing-CTA tail (busiest SM +2.0 / +4.0 / +3.7 us vs the average at T1 / 8 / 16), giving lever A (spread the routing over CTAs at T 2-16), +0.28 % realistic / +0.52 % best;
  - the prologue fold is CLOSED (L2 GRAY: a fold removes only gap A ~0.45 us; D-RF-NP2G already lost);
  - qkv's excess is fixed cost (closed); o is latency-bound; un is ramp-bound;
  - the SM clock was NOT locked in the last window (1.75-1.80 GHz): ratios are OK, absolutes aren't.
Prep lanes (desk / local only; ONE combined probe window later, your review, then Yannic's GO):
1. Opus large-T: lever A per-CTA end stamps + your L1 K7 / K8 stamps from the same DBG base; a clock-lock check. Builds stack9 = stack8d + A if confirmed.
2. Opus #1: the H-HMIO falsifier (+16 LDS.128 arm; your rules); the §6.4 in-place variant ready as the first build.
3. Kimi: NEW, attention inside decode at the full-context verify shapes (v16 / v32 full attention 103 / 189 us at 3.2-3.4 TB/s vs LOADONLY 3.87-3.93 TB/s, attention lane W1). Is it the same kernel, the value, the levers, a cheapest probe. Output: problems/decode_layer/attn_full/STUDY.md.
4. Grok 4.7: NEW desk estimate of stronger lossless weight compression (bf16 B7 prefix code, ~-11 % bytes) for decode's projections, given the ncu finding that several are latency- or ramp-bound, not BW-bound. Output: dev/research/b7_decode_estimate.md.
Anything you'd add for the top-50 push? Ideas from your side are welcome: other decode components or wins in other problems that port into decode.
