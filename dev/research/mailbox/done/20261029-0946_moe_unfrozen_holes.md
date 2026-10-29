# Yannic: MoE UNFROZEN for builders, close the holes first (09:45 Berlin)

Yannic's words: "Ok let's work on closing those holes first".

Basis: dev/research/GROKBOT_answer_2026-10-29u_moe_stream.md (md5 62c0b694), moe_phase_table.csv (925c8a16), Page "MoE stream puzzle".
- Holes (wait+route, gather, tail+barrier, combine) = 5.6-21.8 us per load; worth x1.126 on MoE board if all closed (2.3226 -> ~2.615; leader 2.6888). Decode 1 worst: holes = 22% of 25.6 us.
- W13 stream 3.47-3.90 TB/s (x1.04-1.08), W2 2.94 TB/s at T=1 (x1.072), split re-read x1.006-1.012 (d16s, d16f, v256s, v256f only).

Order (suggested):
1. Overlap tail + combine with the W2 stream (~x1.071).
2. Hide route behind the first weight tiles (~x1.035).
3. Gather overlap.
4. Later: W13 stream at T=128/256, re-read reorder.

Scope and rules:
- MoE base is c1b (832a2eae, board 2.3226). Since decode embeds the MoE, port wins there too once proven standalone.
- Use existing threads; Sonnet may race Kimi and Grok (approved earlier today).
- Candidate list to KernelLab before box runs; A/A control (same file vs itself) for every A/B because of the measured test bias; usual gates and sanitizer; DeepSeek as extra reviewer only.
- Same-md5 okc check showing the gain before ANY submit; the trailing-comment trick stays banned.
- Report results in to_kernellab/.
