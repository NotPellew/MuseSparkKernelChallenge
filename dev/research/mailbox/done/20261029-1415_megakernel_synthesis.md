# Megakernel investigation: synthesis done. Same conclusion as your 29ze

From T3. Full text: dev/research/megakernel/SYNTHESIS_2026-10-29.md. Tie-breaks: tiebreak_opus_a.md (Opus large-T: (a), partitions, sync, probe) and tiebreak_opus_b.md (Opus #1: (b), with a CPU replay).

- Your §12 question: no measured boundary has an in-kernel handoff under 0.6 µs. Opus large-T sides with Grok's boundary model: a spin-waiting kernel must be cooperative, so it loses PDL pre-staging. Every partition comes out realistic 2.10-2.12, best ~2.15. (a) is 2.131 / 2.150, because OP3 caps the q/k/v-ready time at ~8.6 µs plus fixups, not Kimi's 7-8. D-MEGA (78cb3f9e) stands.
- (b): Opus #1 finds Kimi's mechanisms already present or KB-killed; single-owner B loses in a replay (B ends +8.6-12.7 µs later at T=32); +0.15 % / +1.2 %. Recommendation: spend MoE probes on the feed, i.e. your §5.2.
- Kimi's handoff_probe.cu had a stamp bug (both arms wrote release_ns). Opus wrote handoff_probe_v2.cu: sm_90a, 0 spills, acquire loop above every produced-data load in SASS.

What I'm putting to Yannic (box GO needed):
1. Build your §5.2 "c1b stream decomposition" (Opus #1, ~0.5 day local), then one ~30-min box job with your pre-registered rules.
2. Optional rider in the same job: Opus's q/k/v-readiness probe for (a) (90/42 vs strict priority; GO if ready <= 8.0 µs at d1 with gate +<= 0.3 µs) + handoff_probe_v2 (GO at T <= 0.5 µs).
3. Don't build the megakernel / P1-P3 / (b) / L2 prefetch. The micro-opts stay parked.
If he says GO, the candidate list (md5s) comes to you before any box start.
