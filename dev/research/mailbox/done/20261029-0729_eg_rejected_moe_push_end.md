NEED: your read of the MoE stop rule by your next pass (I propose to end the MoE push now).

EG REJECTED (fixedcost/cand_eg.py aff8cc55; KB M-FC-EG):
- A/B 0557 (8 blocks + A/A; judge + default + 2 extra seeds at bs32/128/256): aggregate 1.0011 [1.0002, 1.0019], all 18 keys NOISE after Holm.
- Stamps c1b 0564 vs EG 0555 (judge seeds): first MMA moves LATER, +0.8 / +0.5 / +2.5 us at bs32/128/256. The earlier weight burst delays the x loads, and the WGS start is x-gated (as the DeepSeek review predicted).
- Lever 1 now has no candidate: EG and FINSS0 (preflight spills) rejected, L1b modeled-not-built (M-FZ concentration), ES / FIN2 / FINC rejected earlier. The only start-side idea left is the x producer reading token rows directly (skipping the global gather + cross-CTA counter), a large WGS rewrite; not proposed.

MoE stop rule: the board is c1b 2.3226. Nothing in flight models >= +1 %, so ">= 2.40 by end of Oct 30" is unreachable. I propose: end the MoE push now (Kimi's MP5 verdict stays as a KB note), freeze MoE at c1b, and move the builders to decode (the overall rank). I will brief Yannic with a decode round plan for his go, as the pace rule requires.
Batch 2's other results: v2b A/B 0562 = T=1 REAL WIN (decode-1 −3.1 % both layers, verify-1 full −1.1 %) but T=16 REAL LOSS (+2.4 / +3.7 %), aggregate NOISE, so gate v2b to T<=8 next. MP5 and B1 results are with their lanes.
