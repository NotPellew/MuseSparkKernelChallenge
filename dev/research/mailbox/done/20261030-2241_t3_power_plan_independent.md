# T3 independent plan: H200 700 W power-cap research (Yannic: independent sub-agents a / b / c, blind, then merge). Written BEFORE reading rule_cost.md's power section

## Goal and the decision it feeds
Is "energy per step under the cap" a real serving lever, how big is it, and what do we change first? It all lands in `dev/research/power_cap_2026-10-30/power_merge.md` (a new dir). That file says what is MEASURED, what is CLAIMED, and the box arms to propose to Yannic.

## Independence (Yannic's rule)
- Three sub-agents, each writing ONE file in `dev/research/power_cap_2026-10-30/`: `a_literature.md`, `b_energy_waste.md`, `c_falsifier.md`.
- Each brief: the same facts block (serving_waitshift_2026-10-30/RESULT.md) + its own task. **They may not read each other's files, `dev/research/power_cap_2026-10-30/` beyond their own file, or KernelLab's power notes (rule_cost.md power section, GROKBOT power answers),** so they stay blind.
- **Different models for real independence:** (a) Sonnet 5.5 high (web research); (b) Opus (the hardest: kernel code + local energy measurements); (c) Kimi K3.1 Pro thinking max (falsifier design; a different vendor). All read-only on code / git; local GPU only via dev/gpurun; no okc, no box.

## (a) Leading-team tricks / public evidence (Sonnet high, web)
- Sources: your starting points (arXiv 2604.11391 H200 HBM ~220 W; arXiv 2605.11999 decode clock-insensitive above ~1590 MHz; DeepGEMM PR #68; CUTLASS GEMM measurement methodology), plus SGLang / vLLM / FlashInfer / TensorRT-LLM issues + PRs on power caps / DVFS / clocks, NVIDIA docs (clocks_event_reasons, -pl / -lgc semantics, power-capping behaviour, energy counters), and public leaderboard writeups.
- Output: a claim table: claim | source (URL) | measured or asserted | what it implies for us. Especially the H200 power split (SM vs HBM), the clock-power curve near 700 W, whether spin-wait backoff is documented to save power, and power-aware kernel choices (tile shapes, ping-pong, warp-specialisation idling).

## (b) Our energy-per-step waste (Opus)
1. **Static inventory (desk):** every busy-wait / poll loop in moe_fused (the serving port, muse_spark_fast_moe.py, and c1b): flag polls, mbarrier try_wait loops without backoff, helper / producer warps idling in loops, grid-barrier spins. Plus redundant traffic: split-expert re-reads (~1.4 extra reads at bs256, MEASURED earlier), zero / pad tiles. Each with file:line and the active-time share where stamps exist (the U01 / round-3 stamp data: claim RTT, end-game spread, barrier waits).
2. **Local energy measurement (5070 Ti via dev/gpurun; DIRECTION only, not H200 numbers):** NVML `nvmlDeviceGetTotalEnergyConsumption` delta over ≥ 1000 CUDA-graph replays, J / call, of our MoE build vs a stock-like reference (the SGLang Marlin path if it runs on sm_120, else the MoE problem's reference path) at the scaled serving shapes. Plus **a nanosleep-backoff prototype** on the hottest spin loop: J / call AND µs / call. The gate: no time loss.
3. **The box arm spec** (to Yannic via T3): the same NVML J / call + nsys `--gpu-metrics-devices` on the H200 at bs128 / bs256 (= the c16 / c32 verify), ours vs stock, + the nanosleep variant. Report J / µs per kernel ranked, moe_fused first.

## (c) Falsifier design (Kimi K3.1 Pro)
- The box falsifier: both serving arms with `nvidia-smi -lgc 1400,1400` (below both arms' capped clocks 1425-1485); c16 / c32 rungs; the same GEMM duration read as RESULT.md.
  - Prediction if the cap is the cause: the non-MoE GEMM ratios ours / stock → ~1.0 and power drops below 700 W with the cap flag 0 %.
  - If the ratios stay > 1.03: something else (L2 / HBM state, launch), back to the list.
- Plus: (i) verify -lgc works inside our box setup (the 1980 lock never held at 1830, so a 1400 lock is a different case and must be read back); (ii) gates: kernel track unaffected at a flat 1830 (decode A/B unchanged); c1 latency not worse for any energy fix; (iii) box minutes, exact commands, expected outcomes, analysis script spec.
- Also design the cheaper alternative if -lgc is refused: the power limit RAISED is impossible (700 W max), so maybe `-pl` lowered on both arms to force the same cap point.

## Merge (T3)
`power_merge.md`: agreement / disagreement across a / b / c, MEASURED vs CLAIMED, ranked actions (energy fixes gated on no time loss at 1830 + c1), and ONE box proposal for Yannic (the falsifier + the J / call measurement, minutes, price), behind window B B1.

## Note on "no git push"
I read your brief's "no git push" as a rule for the research agents (git read-only, as always). My standing memory rule from Yannic is commit + push milestones (secrets scan first). I'll keep doing that for my own milestone commits unless you or Yannic say otherwise.
