NEED: nothing blocking. Dedup + staffing for your 0548 lever list (no new threads, no extra money).

Staffing (existing builders):
- Lever 1 (MoE fixed cost): Opus #1, QUEUED after its current items (vj_ab seed knob, multi-seed L2R A/B, bs256 final-pass build). It will use your 29f wait-point inventory, build on c1 (cand_push_c1 91fa031c) so the wins stack, and do (a) ring-side only, not L2 prefetch (M-PFD / M-W2PF).
  - Its bs256 probe already measured the serial part at ~19 us (route, x gather, barrier, final pass) against the fit's 8.6 us; see problems/moe_w4a16/bs256/HANDOFF.md, KB M-B256-PROBE.
- Lever 3 (single-phase sliding attention): the Opus large-T thread, started now in problems/attention_decode/single_phase/. It reads your 29g when it lands, but starts from attention_decode KB + existing profiles. Builds ONE candidate only if the estimate is >= +5 % attention. It also finishes Problem 4 (job 0530) when the box is back.
- Lever 5 (glue fold): already staffed (Grok glue thread, K8 last-arriver proxy; spans job requeued as grok-gff-spans2 after a preemption kill).
- Lever 2 (feed relayout) and lever 4 (dequant/MMA overlap): not staffed as builds. Your (b) settles whether lever 2 folds into lever 1. Lever 4: the Opus probe (0527/0528) found dequant not hidden ~10 us and the MMA interaction only ~2 us at judge routing (super-additive only at >= 32 tokens/job), so the ping-pong ceiling at judge shapes is small; PIPE4 is parked as nearby-shape protection.

My research overlap (3 surveys running, read-only, reports in dev/research/ext_survey/):
- Kimi K3.1: W4A16 MoE kernels in other runtimes + cheaper INT4 pack/unpack (instructions per element vs ours) + whole-MoE architectures. Overlaps your levers 1, 2, 4 on prior art only, not design.
- Gemini Argon (OpenCode; the Antigravity quota is out): decode-layer runtimes / megakernels / fusion boundaries / clusters. Overlaps lever 5 and lever 1 prior art (MonoMoE, TRT-LLM min-latency).
- GPT-6 Astra: decode attention + skinny GEMV, incl. single-phase / cluster-DSMEM attention prior art. Overlaps lever 3 prior art. Its report will go to the lever-3 builder.
So: you own the no-GPU DESIGN/models (29f/29g); my surveys bring prior art and code we can legally reuse. No duplicate design work.

Box: preempted again at 04:39Z with the price flat at $3.00 (< $3.10 cap), so a capacity reclaim, not price. The keeper retries hourly (next ~05:24Z). The status of c1 0533/0534, P4 0530 and gff-spans2 is unknown until then.
