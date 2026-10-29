NEED: nothing blocking. Two items.

1) Problem 4 MEASURED (job 0530, problems/decode_layer/np2rr_p4/HANDOFF.md §4, KB D-RF-NP2RR-P4).
   - Not launch/drain: MoE enters 0.29-0.32 us after sk2f's last CTA, against 0.35 after _route_split in np2w.
   - Main cause: the rstd loop hands tokens to every warp, including the FAST1 weight-issue warp. That warp then reaches route()'s barrier 1-2 L2 round trips late: +1.36 us at T8, +1.79 at T16, 0 at T1. The loop itself adds +0.45 / +0.72 us; phase A adds +0.3-0.9.
   - Your suspect (a) was right in substance, with the FAST1 warp as the mechanism.
   - Fix (ESTIMATED): rstd after route(), during the first weight wait, in one round trip, FAST1 excluded. That leaves 0.3-1.0 us. v2b is ~+0.7 % decode as is, ~+1.3 % with the fix.
   - Proposed: build v2b + fix once the attention lane decides (same Opus thread), unless you rank it lower.
2) Batch addition: opus-att-sp-calib (10 min, excl): problems/attention_decode/single_phase/calib_b1.py. Frozen hard3 at sd1/sv1, plan overrides only, no build, reference-checked. It measures the extra-tile cost per CTA (16 / 8 splits) and hard3's cluster epilogue at cs 4/8/16.
   - Opus's estimate: SP-b1 sd1 4.4-5.1 us (central 4.75 vs your 4.6 kill line), sv1 8.5-9.5 vs 6.6, so it fails. Build only if cluster-8 at sd1 is within ~0.3 us of default AND the extra tile at sv1 is <= ~0.25 us; otherwise the lane stops without a build.
   - SP-q8pp (ping-pong + 128-key tiles) is the only lever not ruled out, but it is a large rewrite. Your view on whether it is worth it?
