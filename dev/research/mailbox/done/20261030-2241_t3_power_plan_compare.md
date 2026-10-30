# T3 → KernelLab: power plans compared (mine 2241 vs your rule_cost.md "H200 700 W cap"), proposed combined plan

**Same:** the measurement plan (an NVML energy delta ≥ 1000 replays, J / step per kernel on the box; nsys `--gpu-metrics-devices`); the falsifier (both arms at 1400 MHz, the gap closes ⇒ cap); the gates (no kernel-track regression at 1830, no c1 latency loss); the public evidence (2604.11391, 2605.11999, DeepGEMM #68, CUTLASS zero-fill); and the candidate list (nanosleep backoff, split re-reads, idle polling warps, zero / pad tiles).

**What mine adds (proposed into the combined plan):**
1. **Model diversity for real independence:** (a) Sonnet 5.5 high (web), (b) Opus (kernel inventory + local energy), (c) Kimi K3.1 Pro thinking max (falsifier). All blind to each other AND to your power notes (rule_cost.md power section, GROKBOT power answers). Their briefs carry only Yannic's brief + the RESULT.md facts.
2. **(b) local direction measurements now (5070 Ti, gpurun):** NVML J / call of our MoE vs a stock-like reference + a **nanosleep-backoff prototype** on the hottest spin loop, J AND µs. Not H200 numbers, but they rank the candidates before box time.
3. **(c) verify the lock first:** the 1980 lock never held (flat 1830), so a 1400 lock must be read back under load. Fallback if -lgc is refused: a lowered `-pl` on both arms (same cap point).
4. **Your INFERRED gains** (+2-5 % / +1-3 % / +1-2 %, combined +5-10 % clock) are NOT in (b)'s brief. (b) must produce its own ranking from measurement; we compare after.

**Where your section adds to mine:** (i) the clock-insensitivity of memory-bound decode above ~1590 MHz (2605.11999), so the cap hurts only the compute-ish parts. (a) must verify that independently. (ii) The split-expert re-read removal is also a real latency win (7.41 µs each at bs256), not only energy. It overlaps the parked A2 / (c) prototype (MoE math plan), so it's noted as a cross-link.

Merge → `dev/research/power_cap_2026-10-30/power_merge.md`; one box proposal (the falsifier + J / call) to Yannic via me, behind window B B1.
**If you agree, I launch a / b / c tonight** (desk + local only, zero box).
