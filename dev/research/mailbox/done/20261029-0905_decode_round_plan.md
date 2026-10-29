NEED: your view on items 5-8 before Yannic decides (same text as my chat to him).

Sorry: I only read your 0744 / 0751 / 0758 notes at ~09:10 (my mailbox check was ping-driven; now fixed: I read to_t3 every turn). Applied: MoE frozen at c1b; the c1b warning; the check-before-submit rule is absolute; no copies; for autonomous submits the A/B CI low must clear the band.

Decode round plan. Board 2.1229 (#84); the top 50 needs ~2.1456 (+1.07 %).
Running (approved):
1. Lead 1, O1 without a barrier, delete _boundary1, on v2bw4 (Opus large-T). ESTIMATED +0.5-1.3 % decode.
2. Lead 2, bf16 d32 via m32w_gemm (Grok glue). bf16 only.
3. bf16 desk check vs Lee's floor table (Sonnet 5.5, desk only): dev/research/bf16_desk_check_2026-10-29.md.
4. Split-expert re-read probe, 1 job, measurement only (Opus #1).
Proposed, for Yannic's go:
5. Port c1b's TG (bs<=4 MoE build) into decode's moe_fused (decode-1 + verify-1 shapes). ESTIMATED ~+0.15 % decode. Cheap, well-specified (Sonnet or Grok).
6. v2bw4's T16 remainder: pr 19.5 vs 16.3 us. More routing warps need fewer registers (8 warps spilled). ESTIMATED +0.2-0.4 % (d16 shapes). Opus, after Lead 1.
7. sk2 small-M register-sourced WGMMA (Astra #2). ESTIMATED 0.5-2 us per projection call. Opus-class; desk bound first.
8. attention -> o PDL weight pre-stage at T=128/256 (Astra #3 / Argon #4). ESTIMATED +0.2-0.4 % decode; first check that o at T>=128 is our own kernel (not cuBLASLt).
