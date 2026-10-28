# E3 — nsys timeline: kernel durations and inter-kernel gaps, ours vs vjeux decode

**Hypothesis.** Under CUDA-graph replay the GPU still pays a gap between consecutive kernels; positive gaps ≥ ~2 µs per call, or a > 1 µs gap before a fusable pair, would give graph-level PDL (E3) or a fusion (E9) a target.
**Measured.** `e3_gaps.py` runs `h200/nsys.sh` (`--cuda-graph-trace=node`, 3 replays, cold L2) for `problems/decode_layer/cand_o11a_cz_frozen.py` and `h200/vjeux_cmp/vjeux/muse_decode_layer.py` at the same scored shape, then parses `*_cuda_gpu_trace.csv`: span, busy sum, every prev→next gap (negative = overlap), top gaps, per-kernel medians with shares and grids — same node, same session, so paired.
**Plan change.** Gap sum ≥ 2 µs or a > 1 µs gap before a fusable pair → number E3/E9 and explain vjeux's 4 fewer kernels by dispatch; gaps ~0.1–0.3 µs → drop graph-level PDL and keep only fusions that remove real kernel time.
Timeout 20m (`prepare()`s ~165 s + ~331 s); output `h200/results/spec/e3-nsys-gaps/`. nsys absent → SKIP in under a minute (no CUPTI fallback: its per-node overhead corrupts the gap signal).
