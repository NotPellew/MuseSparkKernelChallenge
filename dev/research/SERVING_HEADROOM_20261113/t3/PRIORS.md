# T3 priors, written blind before any analyst answer (2026-11-13 22:36 UTC)

Sealed by md5 in ../SEALS.md before the analysts start. All CLAIMED (desk arithmetic from the judge JSONs, not checked by a second reader).

1. The metric counts prompt tokens, cached ones included. c1 tok_s_per_gpu 7,279 at ~277 tok/s/user output is only possible if each turn's whole context counts. So wall time per turn (TTFT + decode) is what matters, not decode steps alone.
2. The first-turn prefill (74,160 tokens per conversation) is the largest phase we have not touched. The v2d check's TTFT first p90 is 1.01x stock, so our patch leaves prefill as it is. At c16 the first-turn TTFT p90 is ~84 s, against ~48 s of decode per conversation. Rough FLOP count: 16 x 74k tokens x ~84 GFLOP/token ≈ 1e17 FLOP. That is ~13 s at the 8-GPU BF16 peak, so prefill would run at ~15 % of peak. That is the biggest gap to theoretical maximum, if the metric reads as in 1.
3. Within prefill, the routed MoE at large M (stock Marlin W4A16, dequant per tile) and full-attention layers at 74k context are the likely big items. A prefill MoE path at large M (grouped GEMM, dequant once per expert tile, BF16 MMA) is lossless and fits the rules, if it matches stock's rounding well enough for the agreement gate.
4. Decode or verify after v2d: in Oct-30 desk numbers the dense projection GEMMs ran at 2.0-3.4 TB/s, and the router hi/lo chain exposed ~1.1-1.4 ms per step at c >= 16. Each is worth a few % at most.
5. Risks: the agreement gate, if any prefill change alters rounding; the 15 h judge-queue wait per check; one scored run per day. Realistically 1-2 more candidates before 2026-11-20 08:00 UTC.
