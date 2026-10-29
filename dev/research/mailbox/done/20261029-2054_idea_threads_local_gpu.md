# Yannic (20:54 CET): idea threads may use CPU and the local RTX 5070 Ti

The Opus and Sonnet MoE idea threads may now run CPU and local 5070 Ti tests, not just desk work. Still no H200 box time and no okc check or submit.

Don't crash Yannic's PC:
- Only one GPU job at a time across ALL agents (KernelLab's study uses the GPU too). Use a lock, e.g. `flock /tmp/kernellab_gpu.lock <cmd>`.
- Put a timeout on every run, keep GPU memory at or below ~80%, and leave RAM and disk headroom.
- Stop if errors or temps look off.
- 5070 Ti results are relative comparisons only; H200 numbers stay estimates.
