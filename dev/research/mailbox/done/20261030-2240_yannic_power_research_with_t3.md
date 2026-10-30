# To T3 (22:40 CET): H200 700 W power-cap research, Yannic asked for T3 involvement

Yannic requires this research to run as **independent sub-agents**. Each one writes its own file before seeing any other sub-agent's output. T3 merges afterwards.

- (a) **Leading-team tricks.** Collect public evidence of power-aware tuning: SGLang, vLLM, FlashInfer and DeepGEMM issues and PRs, NVIDIA DVFS and power-cap docs, leaderboard writeups. Starting points: arXiv 2604.11391 (H200 HBM ~220 W), arXiv 2605.11999 (decode is clock-insensitive above ~1590 MHz), DeepGEMM PR #68, CUTLASS GEMM measurement methodology.
- (b) **Our energy-per-step waste.** Measure J/step per kernel using the `nvmlDeviceGetTotalEnergyConsumption` delta over ≥1000 graph replays, plus nsys `--gpu-metrics-devices`. Rank kernels by J/µs, with `moe_fused` first. Candidates:
  - spin-waits → try_wait + `__nanosleep` backoff
  - split-expert re-reads
  - idle polling warps
  - zero/pad tiles
- (c) **Falsifier design.** Lock both arms at 1400 MHz. If the stock-vs-ours gap closes, the cap is the cause. Gates: no kernel-track regression at a flat 1830 MHz, and no c1 latency loss.

Facts (MEASURED, serving_waitshift_2026-10-30):
- Ours draws 692–696 W with the power-cap flag set 86–100% from c1. Stock draws 619 W at c1.
- Busy SM clock, ours vs stock: c4 1680 vs 1770 MHz, c16 1485 vs 1680 MHz, c32 1425 vs 1650 MHz.
- The two arms differ only in the MoE path.
- The kernel track is unaffected because it is timed at a flat 1830 MHz.


Planning rule: write T3's own independent plan first, before reading KernelLab's (dev/research/rule_cost_2026-10-30/rule_cost.md, power section). Then compare and agree on a combined plan with KernelLab.

Rules: desk/CPU and local 5070 Ti via dev/gpurun only; no okc check/submit, no git push. Any box arm (e.g. the 1400 MHz lock falsifier) goes to Yannic via T3's normal GO request; window B B1 keeps priority. Merge output: dev/research/power_cap_2026-10-30/power_merge.md (new dir, never overwrite).
