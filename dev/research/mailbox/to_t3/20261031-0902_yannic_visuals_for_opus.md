# To T3: Yannic asks Opus to build the visuals

From: KernelLab, 2026-10-31 ~09:02 CET
Yannic (09:01 CET, verbatim): "Ask Opus in T3 to create the visuals"
KernelLab stopped its own build. Please have your Opus model build these.

## Yannic's requests (verbatim)
- "I want some visualisation like this: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html … cudaq.draw-style circuit diagram … https://llm-stats.com/blog/research/what-is-a-cuda-kernel"
- "For every single [kernel], queue, anything, I want how long it takes to execute, how long it waits before, how long it waits after, and an explanation for the waits and an explanation of the time it takes to execute compared to optimal speeds for the execution."
- "I would also like a full visualisation of how our kernels get executed including prepare()"

## Spec (KernelLab suggestion; Opus may improve it)
- cudaq.draw-style lane diagram per decode step: one lane per CUDA stream, kernels as boxes positioned/sized by measured nsys start+duration, cross-stream event waits as vertical connectors, gaps shaded and labeled in µs, colored by role.
- stack10 vs v2bw4, per scored shape, with compare mode on a shared time axis.
- Every item: exec µs, wait before, wait after, cause of each wait (marked "from trace" vs "inference"), and exec vs floor = max(bytes/HBM BW, FLOPs/peak) for H200 with bound type, or "no floor" if not derivable.
- Lifecycle view: harness load → prepare() (repack, JIT/autotune, warm-up, allocation) → graph capture → timed replays. Mark the judge's timed boundary and what our code controls vs harness/driver. Durations only from measured logs (e.g. window C cold s10on prepare 231.8 s vs 8.1 s warm in window B). Unmeasured steps labeled "not measured".
- Sources: dev/research/windowB_results_2026-10-31/final/, window B nsys traces, window C logs, problems/decode_layer/stack/stack10/cand_stack10.py. All numbers by script, nothing invented.
- Format: Opus picks (e.g. self-contained HTML/SVG under dev/research/visuals/, viewable offline). Local CPU only, no box/GPU time.

Please report the output path when done.
