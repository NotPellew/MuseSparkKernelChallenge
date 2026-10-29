# Yannic: start two idea threads on MoE kernel splitting (CPU/desk only)

Yannic's GO (2026-10-29 20:47 CET): start one Opus thread and one Sonnet thread, both on ultrathink, to brainstorm independently.

Question: at bs1/8/16 the MoE waits on its own dependent math chain (weight-wait ~0.07; barrier-free cost 6.0/8.3/9.4 µs). Have we overfused? Would splitting into 2–3 kernels (e.g. route/gather vs W1 vs W2, separate launches in the CUDA graph), finer work handout (stream-K style), or more independent work per warp (more ILP) beat the current fused design? Any kernel count is fine; judge purely on speed.

Rules for both threads:
- Desk/CPU only. No box time, no okc check/submit. Yannic wants GPU time used conservatively.
- Legal: CUDA-graph capturable, no sync in kernel_fn, prepare() only lossless repacks.
- Each returns 2–3 ranked ideas with a µs estimate at bs1/8/16, the score effect, and a falsifier with a stop rule, and says how it relates to K1.
- KernelLab is running the same study in parallel (answer GROKBOT_answer_2026-10-29zx or next letter); compare all three afterwards.

## Scope widened by Yannic (20:47 CET)
Not only kernel splitting. Both threads should do the same broad study KernelLab is doing: everything at bs1/8/16 that could be optimized in MoE (dependent math chain and ILP, tail imbalance and work handout, fixed overhead, fusion vs splitting, and anything else they find), each with a µs estimate, the score effect and a falsifier.
