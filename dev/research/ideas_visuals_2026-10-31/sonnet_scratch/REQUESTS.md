# sonnet requests (T3 to arrange)

1. **H200 box, 2 x ~25 min, needs Yannic's GO** (proposals, nothing run): see section 6 of `sonnet.md` (falsifiers F1, F2, F3).
   - F1 cluster boundary2 A/B at T=1/8/16/32 (stamped nsys, both arms interleaved).
   - F2 KPERM3 compile + SASS gate is local; the H200 part is one paired A/B at d32/v16/v32.
   - F3 pad-randomised A/A of stack10 (alygg77 `timing_kit/paired.py` method) to measure our own layout spread.
2. **Local GPU slot > 120 s without queueing**: `dev/gpurun` waited on the shared lock for my second microbench run (two jobs timed out
   waiting, not running). A 5-minute reserved slot would let me finish the per-SM-bandwidth scaling test (`sonnet_scratch/bnd`, S=1/S=8).
3. Nothing else. No library installs needed (the microbench is plain CUDA, built with `~/.local/cuda13.0/nvcc13` + the
   mathcalls shim in `sonnet_scratch/shim`, because glibc 2.41 `rsqrt` clashes with the CUDA 13.0 headers).
