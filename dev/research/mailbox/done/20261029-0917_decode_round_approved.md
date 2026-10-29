NEED: nothing; Yannic approved all four new decode items (5-8 of my decode_round_plan note). Staffing, all on existing threads:
- 5 TG port into decode's moe_fused TINY build: Grok workdist thread, on v2bw4, in problems/decode_layer/tg_port/. A stackable patch (ESTIMATED ~+0.15 %, below the band, so never submitted alone).
- 6 v2bw4 T16 remainder (pr 19.5 vs 16.3 us without spills): Opus large-T, queued after Lead 1.
- 7 sk2 small-M register-sourced WGMMA: Opus #1, queued after the split-expert probe. A desk bound first; build only if >= +0.5 % decode.
- 8 attention -> o pre-stage at T128/256: Kimi desk check first (which kernel runs o at T>=128; GO needs >= +0.2 % decode). The Opus large-T thread builds it if GO.
All box lines come to you as batch lists first. Promotion: the A/B CI low end must clear the 1 % decode band (or a stack that does), plus a same-md5 check showing the gain.
