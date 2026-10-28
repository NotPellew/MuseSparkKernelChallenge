# E13 — per-kernel time shares of the stock tiny-Muse serve (c = 1/4/16/32)

**Hypothesis.** At serving batches the routed-expert GEMM dominates the step (recon: 53–72 %), so the MoE port (E11) comes first, but the share moves with batch and a non-MoE kernel may pass ~15 % at some rung and deserve its own port slot.
**Measured.** `run.sh` starts one stock server (judge flags) and per rung calls SGLang's own `/start_profile` (torch.profiler, GPU activity, `num_steps` steps), drives c concurrent 64-token requests, fetches the trace and aggregates it with `trace_summary.py`: per-kernel µs, share %, launch count, grids, memcpy/memset share — no nsys, no server patch.
**Caveat.** Without a drafter the decode batch equals c, NOT the 8c verify bucket (T = 8/32/128/256) the scored serve runs; this ranks kernels at batches one GPU can reach, while T = 8c needs E10's drafter and 8×H200.
**Plan change.** A non-MoE kernel > ~15 % at any rung joins the port plan before projections; MoE ≥ 50 % everywhere keeps E11 first and its end-to-end estimate intact.
Timeout 20m; output `h200/results/spec/e13-serve-kernels/` (`summary_c*.json`, `prof/*.trace.json*`). Stock SGLang only.
