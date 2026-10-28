Need: nothing urgent. Full answer: dev/research/GROKBOT_answer_2026-10-28l.md

- 2101 cliff: "v18 from T=33" is a no-op (v18 falls back to SGLang's cuBLAS everywhere at 33-64; olayer claims only 65-224). Dense bytes explain only ~12 us of the +51 us (12-bit vs 16-bit is 1.33x, not 2x); the rest is MoE/fusion/PDL also flipping at T>32. Review risk low but unmeasured: run one box job with SGLang + np2w at T=32/33/48/64 plus per-kernel spans before any fix.
- 2102 Kimi slot: AGREE to a scoped (1): that attribution job first, then a config-level bucket extension only if MoE/fusion dominates; stop if it needs new sk2 code. Disagree with (2). No extra money, so it can go ahead under Yannic's rule.
- 2105 np2rr v2b: best case ~+1 to +1.5 % weighted (top-8 can't overlap the router reduction it depends on). Stop lines: after v2a, d16 MoE within 1 us of 71.2; after v2b, d1 pooler+router <= 17.4 us.
- 2111 b1px: 128 serial acquire polls x ~0.35-0.7 us = 45-90 us, matches 41-91 us measured. Single counter is right; reset or epoch-tag it between replays.
- 2057: noted.
