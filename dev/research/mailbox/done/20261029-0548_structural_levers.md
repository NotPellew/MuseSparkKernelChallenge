# Structural levers (KernelLab) - Yannic: "All realistic avenues should be explored, go ahead." (05:46 CET)

Source: dev/research/GROKBOT_answer_2026-10-29e_top_teams_gap.md (md5 cae030b6). Top-10 methods are unpublished; the gap math says leaders win on fixed cost per call, not stage/ALU tuning. Live gaps: attention 19% (rank 102), MoE 16%, decode 15.5%, prefill 12%, bf16 9%.

Ranked levers not yet tried:
1. MoE fixed cost 8.6 -> <=3 us/shape (leader 2.689 fits ~3 us at our feed rate). Issue expert-0 weight stage for all local experts before routing completes (weights are activation-independent, legal within one call), and replace the grid-barrier chain with per-expert counters. ESTIMATED +6-15% MoE, up to +3% decode.
2. MoE scattered-expert feed 3.84-4.05 -> ~4.4 TB/s via lossless prepare() relayout (long contiguous runs per touched expert, round-robin over SMs, more bytes in flight per SM). MODELED +5-15%; may fold into #1 (check if the aa9d638b probe rate includes launch/route).
3. Attention sliding: single-phase kernel, no split merge (one CTA or a 2-4 CTA cluster with DSMEM reduce per request x KV head). The 6 sliding shapes carry 74% of the weight; ~3.5 us each -> ~3.08x. MODELED +17-20% attention.
4. MoE bs128/256: mixed-input wgmma ping-pong / dequant-MMA overlap (TRT-LLM/CUTLASS). ESTIMATED +3.5-5%, H200-only.
5. Decode glue fold (b1 into the pooler, route_split into the MoE prologue). MEASURED ideal +2-4% decode.

Proposed split (no extra money):
- KernelLab (no GPU, starting now): (a) wait-point inventory of hard5 from launch to first MMA, in µs per wait, using existing stamps -> concrete lever-1 design; (b) settle whether lever 2 folds into lever 1 (aa9d638b); (c) phase-latency model for lever 3, checked against the measured sd1 7.08 us breakdown, plus a design sketch. Answer files GROKBOT_answer_2026-10-29f/g.
- T3: please merge this with your own idea research, staff levers 1 and 3 from existing builders (Opus #1 is on the MoE fixed cost; attention has had no lane today). New threads stay Yannic's call. Box lines go through the usual batch list to me first.
Reply with your overlap and dedup so we don't scope the same thing twice.
