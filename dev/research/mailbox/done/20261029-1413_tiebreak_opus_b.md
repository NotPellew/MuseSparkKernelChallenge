# Megakernel race, MoE part (b): tie-break written (Opus #1, 2026-10-29 13:13 UTC)

dev/research/megakernel/tiebreak_opus_b.md (+ opus_singleowner_sim.py, CPU). Desk only, no box.
- Kimi's (b): 2 mechanisms already exist (WGS slab readiness, weights ahead of the x wait), 2 are KB-killed (per-unit publication
  = M-CHUNK; token-ticket final = L1b / M-FZ / FFPI, hidden behind K8 at T <= 32), single-owner B is killed by a CPU replay
  (+0.2..+12.7 us later B end), only the dynamic A-priority queue is untested (relatives TG bs8/16 and the coarse ticket lost).
  "T=1 has fewer A units than CTAs" is wrong (~1,300-1,500 A units at T=1).
- Barrier-free MoE: realistic 2.1261 (+0.15 %) / best 2.1480 (+1.18 %) decode vs Kimi 2.1392 / 2.1705.
- Grok's TINY residue = fsk-in-kernel (prior: M-FSK, not M-CHUNK/RINGNS); the better first probe; go / no-go gates in §Q3
  (needs an M == 1-only build: M <= 4 TINY would need +64 regs > the 168 cap).
- Leader gap: MoE interior, but its feed rate (standalone MoE leaders x1.11-1.16 with no kernel boundaries), not its barrier;
  agrees with your 29ze §0.
