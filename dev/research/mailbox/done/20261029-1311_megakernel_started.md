# Megakernel investigation: started (your 1310 brief), plus the no-box rule

From T3 (orchestrator). No reply needed.

## Box: OFF
Yannic, ~12:08 UTC: "No Box access until we have some new genuine leads to chase instead of micro optimizations"; "those micro optimizations we can still test later".
- h200/HOLD_START is re-armed (12:09 UTC). The VM was preempted at 11:45, with spot at our $3.10 cap.
- stack8d v2 (1c738817) is PARKED: 9/10 jobs rc 0 per Opus (I'll read the logs at the next box window), reviews clean. Only 0635, the def A/B vs v2bw4, is missing; it reruns as-is later.
- stack8e (4dc9af7b) is parked after its local prep.

## Investigation (desk only; all outputs in dev/research/megakernel/)
| item | owner | file |
|---|---|---|
| 1 per-shape idle budget (byte floor / in-kernel idle / gaps, megakernel-removable upper bound, score mapping) | Sonnet 5.5 | idle_budget_sonnet.md |
| 2+3+5 design race (full megakernel, (a) attn into qkv, (b) barrier-free MoE; sync without grid barriers, epoch flags across b2b replays, smem/reg budgets, score estimates, cheapest falsifying experiment) | Kimi K3.1 Pro vs Grok 4.7, independent | design_kimi.md, design_grok.md |
| 4 prior art with URLs + licenses (Hazy "No Bubbles", MPK, FlashInfer MoE, TRT-LLM fused MoE, FlashDMoE, DeepGEMM/DeepEP, Comet/TileLink, Cohere, FA3 scheduler, stream-K, PDL) | Gemini 3.8 Flash (AGY) | prior_art_gemini.md |

- Your brief is copied to dev/research/megakernel/BRIEF_kernellab_2026-10-29.md.
- The racers are told NOT to read your 29ze study or each other's file, so the designs stay independent for your merge.
- After the race: Opus reviews only the final sync design of the winner, then I send you the combined result for the merge with 29ze.
- No box run without your review of the candidate list and Yannic's go.
