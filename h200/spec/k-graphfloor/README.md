# k-graphfloor — K-10 / E1: CUDA-graph launch floor vs kernel-node count (with/without PDL)

**Hypothesis.** vjeux beats us partly by kernel *count* (MoE 1 vs our 3, decode 9 vs our 13). If one extra graph
node costs ≫0.1 µs, fusion has a launch-tax ROI worth ranking; if it costs ~0.05 µs, fusion only pays through
in-kernel work and the 13→9 decode gap is not a launch-count story.

**What is measured.** N = 1..16 trivial kernels captured in one CUDA graph, replayed judge-style (300 µs gate +
256 MB cold-L2 read flush + events, median of 40), in three launch modes: plain; PDL
(`programmaticStreamSerializationAllowed`) with `launch_dependents` at entry and no wait; PDL with `wait` at
entry, the payload, then `launch_dependents` (the pattern a consumer uses when it reads its predecessor). All
three modes are replayed **interleaved** for every N, order reversed on odd reps. A batched column (32 replays
per event pair, 15 samples) resolves the sub-0.5 µs CUDA-event quantum; the per-node floor is the *slope* of
`us(N)`, so the graph launch cost cancels. `h200/results/spec/k-graphfloor/graph_floor.{json,md}`.

**What result changes our plan.** node ≥ 0.3 µs, plain: fusing 4 decode kernels is worth ≥1.2 µs (≈0.6% of the
203 µs decode shape) → K-02/K-04 move up and the MoE 3→1 path (dormant `moe_mega`) is worth wiring. node ≤ 0.1 µs
or PDL already collapsing the chain: close launch-count work and spend the effort on in-kernel latency (K-01/K-08).

**Legality.** Microbench with its own kernels and buffers; no model work, no cross-call caching, no L2 persistence
between calls, nothing timed outside the replay.

**Run.** `python3 h200/spec/k-graphfloor/micro_graph_floor.py --out h200/results/spec/k-graphfloor` (repo root,
`okc_dev`, ≤ 3 min including the one-file extension build).
