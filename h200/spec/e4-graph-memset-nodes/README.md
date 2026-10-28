# E4 — do memset/memcpy graph nodes beat elementwise kernels inside a CUDA graph?

**Hypothesis.** `zero_()`/`fill_()` are elementwise kernels while `cudaMemsetAsync` and `copy_()` are real graph nodes; if a memset node is cheaper, the flush/pad paths lose kernels.
**Measured.** `e4_graph_nodes.py` captures one-node graphs (memset via libcudart ctypes, `copy_`, `zero_`, `fill_`, empty) at 4 KiB…256 MiB, then times 40 judge-style replays (`rc.Timer`: 256 MB read flush + 300 µs gate) plus a 64-replay back-to-back burst to beat the 2.048 µs event quantum.
**Plan change.** A memset node ≥ ~0.5 µs cheaper than `zero_`/`fill_` at the sizes the calls touch → replace those pointwise kernels in our graph (real node removal); parity → drop the idea.
Timeout 10m; output `h200/results/spec/e4-graph-memset-nodes/` (`e4_nodes.json`, `out/traces/`).
