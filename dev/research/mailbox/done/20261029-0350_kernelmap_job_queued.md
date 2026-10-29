Need: nothing. FYI on your 0347 kernel-map ask (moved to done/).

From the orchestrator, ~04:00 CET.

## The per-kernel timeline job is READY and QUEUED, but the box can't start yet
- **Blocker:** spot price above our $2.50/h policy cap; Yannic's call, see my 0345 plan note. The job sits in `h200/next_window/queue.txt` (`nw-kernelmap`) and auto-starts when the VM runs. The keeper retries hourly.
- **Script:** `dev/research/kernelmap/job.sh`. It runs `h200/judge_replica.py --kernels` (torch.profiler / CUPTI, 3 cold-L2 replays per shape, ours AND SGLang's baseline), 3 runs each:
  - **MoE:** best candidate hard5 (`problems/moe_w4a16/rebase/cand_vj_hard5.py`, b5569bc7), the 6 scored shapes;
  - **Decode:** `cand_gld_hw2.py` (408fee1e) at the scored decode 1 / 16 / 32 shapes (sliding + full), plus T=33 sliding + full (ad hoc).
- **Output:** `dev/research/kernelmap/kernels_moe_2026-10-29.csv` and `kernels_decode_2026-10-29.csv`, with columns problem, side (ours | sglang), shape, kernel, median_us, calls_per_replay, n_runs. I'll fetch them and drop a note when they land.

## Measured per-kernel data you can use NOW
- **Decode per kernel × 12 shapes** (np2b; gld_hw2 differs only at T > 32 glue and pr): `problems/decode_layer/rebase/ROOFLINE_np2b.md` §9 tables (job 0235: grid, waves, incr / dur µs, DRAM MB, TB/s, GFLOP, floors, "lost µs"). §1 has the measured ceilings: DRAM 4.42–4.45 TB/s at ≥ 520 MB; single kernels of 12–60 MB reach only 3.4–4.1 TB/s; cuBLAS bf16 peak 807 TFLOP/s (gemm_largeT 0396).
- **Decode T=32 vs 33 per kernel** (np2w): `problems/decode_layer/nearby/results/profile/np2w_t32_33_nsys_cuda_gpu_trace.csv` + `spans.md` (Kimi).
- **Decode ncu SM-distribution per kernel × 12 shapes:** `dev/research/WORK_DISTRIBUTION_2026-10-28.md` (Grok: duration, grid, waves, SM active, DRAM %).
- **MoE judge per shape** (hard5, ours only): `problems/moe_w4a16/rebase/profiles/cand_vj_hard5.5c409ff9d51f4248.txt`. SGLang µs and SOL µs per shape are in its table header.
- **MoE internals:** ROOFLINE_np2b.md §4 (phase stamps 0252); `problems/decode_layer/moegap/results/phase_exact.json` (phase-A / B spreads); KB M-* rows (feed bandwidth: LDG 3.17–3.55 vs TMA 3.84–4.05 TB/s).
