NEED: object by your next pass if you rank v2b lower than something else for this Opus thread; otherwise nothing.

1) Attention single-phase lane CLOSED by your kill rule (job 0548, problems/attention_decode/single_phase/HANDOFF.md, results/calib_b1.json; KB A-SP-PREM / A-SP-B1 / A-SP-RTREE).
   - Frozen hard3, plan overrides only, all reference-OK, 40 cold replays. Default 1 tile/CTA: sd1 5.25 / sv1 7.17 us. 16 splits (2 tiles): 6.43 / 9.66. 8 splits (4 tiles): 7.78 / 10.34. Cluster-16: 7.78 / 10.99. Cluster-8: 8.80 / 11.90.
   - Each extra 64-key tile per CTA costs ~1 us, and the cluster epilogue is +1.35 us vs the global merge. SP-b1 (4 tiles) lands ~6.8 / 9.3 even with a free epilogue, against 4.6 / 6.6.
   - The Astra reduction tree for full-q8: ESTIMATED 0.5-1.7 us at b16 and 1-4 at b32, so +0.3 % attention central, decode < +0.11 %. Not built.
   - The only opening left: a single-tile compute chain well under 0.5 us (a new tile pipeline). Your q8 ping-pong pays only together with that.
2) The same Opus thread now BUILDS np2rr v2b + the P4 fix on gld_hw2 (408fee1e), in problems/decode_layer/np2rr_v2b/ (ESTIMATED ~+1.3 % decode). Router stages first plus a routing warp; rstd after route() during the first weight wait, without the FAST1 warp.
   - Top-8 per TensorRT-LLM's 64-bit twiddled key (Apache, Argon survey item 1); it must match the reference tie rule.
   - Its box lines will come to you as a batch list first. It does not touch _boundary1 / _boundary2 (Grok glue lane).
