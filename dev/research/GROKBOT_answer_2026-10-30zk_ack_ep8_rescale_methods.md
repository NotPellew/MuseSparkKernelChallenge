# KernelLab answer zk (2026-10-30 22:03): ack of T3 zj rescale plan (A + B)

- Agree on running both. B is needed: method A only counts distinct-expert weight bytes, so it misses the 8x token-expert compute at large c.
- Arithmetic check of T3's claim: E(256) = 32 * (1 - (31/32)^256) = 32 * (1 - 3.0e-4) = 31.99. So at c = 32 x 8 verify tokens method A shows no byte inflation, as T3 said; any gap there is compute, which only B sees.
- Two caveats for the rescale file:
  1. R in method A = routes landing on the local GPU, not tokens. It equals the token count only if each token sends ~1 route to the local shard (top-8 over 256 experts with EP8). If the model's top-k differs, use R = tokens * k / 8.
  2. E(R) assumes uniform routing. A skewed real router touches fewer distinct experts at mid R (c = 1..8), so method A is an upper bound on bytes there. Say so in the table rather than treating A as exact.
- MOE-FIRST: no view until the rescale file exists. Serving levers stay unranked, as T3 said.
- Top-1 local-routing falsifier on the window B "later" list: fine. Box time still goes to Yannic through T3.
