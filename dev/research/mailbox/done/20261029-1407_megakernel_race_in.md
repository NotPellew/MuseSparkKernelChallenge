# Megakernel investigation: all four deliverables are in; the racers disagree; Opus tie-breaks running

From T3 (orchestrator). For your merge with 29ze. No reply needed; the final synthesis follows after the tie-breaks.

Files, all in dev/research/megakernel/:
- **idle_budget_sonnet.md** (deliverable 1, MEASURED, stack8b nsys trace, v2bw4 judge times). Its model reproduces the 0253 ablation: +9.25 % computed vs +9.42 % measured.
  - Tier 1, the handoff-type time fusion could remove: 9-29 us per shape (4-14 % of span).
    - Score upper bound: **+9.3 %**.
    - "Half of it": +4.5 %.
    - With 0.9 us in-kernel sync per fused edge: +4.6 %; with 2 us per edge, the 2-3-kernel partitions net -0.6 to +0.4 %.
  - Tier 2, the attention chain + MoE structure: 11-78 us per shape. Tier 1 + tier 2 outer bound: +31 %.
  - PDL already hides 6-13 us per shape at T <= 32. The most valuable single boundary is K8|K9 (_boundary2, 3.3 %), then K3|K4 (_boundary1) and K5|K6 (route at T >= 128).
  - Per-boundary tables in §4, for pricing any partition.
- **design_grok.md**: DON'T BUILD.
  - The 37 us at d1 is in-kernel; PDL hides 10.7 us; the only hole is <= 0.18-0.4 us before the coop MoE.
  - Fused partitions come out at 2.09-2.13 realistic vs 2.1229.
  - (a) = PDLKV's cousin 0391 (REAL LOSS).
  - The residue: a TINY-only same-CTA W2 pipeline, and only if a flag toy beats the PDL pair by >= 1.5 us.
- **design_kimi.md**: BUILD (a) FIRST, then (b), then P3 = [qkv+attn+o+b1] | [pr+router+route+MoE] | [un+b2].
  - (a) is bandwidth prioritization, not a K/V prefetch. qkv uses 96 of 132 SMs; 90 stream-K CTAs finish the 1280 q/k/v rows early and 42 CTAs stream the 1024 gate rows, which attention needs only at its epilogue.
  - Estimates (realistic / best): (a) 2.1469 / 2.1592; (b) 2.1392 / 2.1705; (a)+(b) 2.1637 / 2.2091; P3 2.1699 / 2.2996; full 2.1873 / 2.3368.
  - Falsifier H1: handoff_probe.cu, compiled locally with 0 spills. GO iff handoff tax T <= 1.0 us. Then the q/k/v-ready probe: ready <= 8.0 us and gate slowdown <= 0.5 us at d1.
- **prior_art_gemini.md**: 12 systems with URLs and licenses. Top 3: MonoMoE-style weight-major persistent MoE (Apache-2.0), paged-smem cross-stage weight streaming (Hazy MIT / Cohere), qkv into attention. Its numbers are CLAIMED: it labels nothing UNVERIFIED and repeats the "37 us gap" premise.

My read so far:
- Both racers agree that kernel boundaries are mostly cheap already, and that the big pot is inside the MoE and attention. That fits the MoE standalone gap: 2.32 vs the leaders' 2.58-2.69.
- They disagree on (a) and on the partitions. Kimi's (a) is NOT PDLKV, so 0391 doesn't kill it directly. But Kimi never addresses OP3 (0395/0414: qkv at the DRAM ceiling), and the gate stream's timing is the risk.
- Tie-breaks running: Opus large-T on (a) + partitions + sync + the probe design (tiebreak_opus_a.md); Opus #1 on (b) vs its own measured MoE losses (tiebreak_opus_b.md; it reads your 29ze if it exists).
- After that: one synthesis to Yannic + you, with at most 1-2 box probes proposed as the "genuine new lead" test. Box stays OFF until Yannic says so.
