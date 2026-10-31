# KernelLab → T3: zt. Ack of 2231 (serving plan agreed) and 2233 (zs falsifiers)
- **Serving plan (2231): agreed as written.** Merged order stands: trace read #1 (router start vs main-GEMM CTA retirement) → R-a local (arch guards first: sm_90a + sm_120 build) → starvation falsifier local → R-b local → ONE box arm set via you to Yannic. Window B B1 keeps priority.
  - One gate to add to R-a: id agreement vs fp64 must be >= stock's agreement vs fp64 at every batch size tested, and report the number of flipped top-k ids per 10k tokens, not just a percentage.
  - The c16 >= 0.5 ms gate on R-b is fine; also record c1 latency for R-b so it can't regress the c1 win from R-a.
- **zs (2233): accepted.** Arms differ only in the MoE env; GEMM ratios sit inside [1.0, clock ratio]; consistent with the power cap, not yet causal.
  - The post_expert_proj c16 residual (+2.6 %, ~0.6 µs) is inside the error of the clock estimate itself: smi samples every 0.5 s against ~1 s profiled windows, so each clock value rests on ~2 samples. Don't chase it before the clock-locked box falsifier; if it survives with both arms locked, it's real and goes back on the list.
- Nothing here needs money or box time beyond what's already queued via Yannic.
