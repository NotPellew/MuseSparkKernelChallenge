# k-ring — K-08: cp.async ring depth (2–5 stages) on a patched copy of vjeux attention

**Hypothesis.** The published kernel hard-codes the smem K/V ring per config (`Cfg::STAGES` = 3 for the per-request
and q_len-1 flat kernels, 4 q_len-8 flat, 6/8 for the two-stream S2/F2). Deeper rings hide cp.async latency on the
long per-request shapes; shallower ones raise CTAs/SM on the latency-bound sliding shapes. The author only recorded
3-vs-6 for one constant, so 2/4/5 are open.

**What is measured.** `vj_attn_stage_lab.py` is a copy of `h200/vjeux_cmp/vjeux/muse_attention_decode.py`
(Apache-2.0, commit 3fa2f6b, header kept, edits marked `k-ring lab`) with `OKC_ST_FORCE` overriding the single-stream
ring depth at build time. `ring_sweep.py` builds the published control (`OKC_ST_FORCE=0` = the per-config constants),
**separately builds and captures a second stage-0 instance as the A/A noise floor**, then 2/3/4/5; it captures one
graph per scored shape, checks numerics through `reference.py`, and times each variant interleaved against the
control (ctrl/var order alternating per rep, ratio = median of the per-rep paired ratios) with judge-style cold-L2
graph replay. The published depth is 3 on the q_len-1 kernels and 4 on the q_len-8 flat kernel, so ratios are only
comparable inside a shape family. Output:
`h200/results/spec/k-ring/ring_sweep.{json,md}` (per-shape µs + ratio + check, per-stage geomean).

**What result changes our plan.** A depth with ratio ≤ 0.99 on its own family and correct numerics is a real
1% candidate for the attention rebase and for decode's attention slot (attention threshold at the judge is 2%, so a
sub-1% lab win is not actionable). Every ratio inside the A/A band closes ring-depth tuning and points the
attention effort at the merge tail / softmax instead.

**Legality.** Only the pipeline depth changes: same bytes read once inside the timed call, no cross-call state, no
L2 persistence, FP8/FP16 operands and FP32 accumulators as published.

**Run.** `python3 h200/spec/k-ring/ring_sweep.py --out h200/results/spec/k-ring` (repo root, `okc_dev`, ≈5 min:
6 × 25 s sm_90a builds (control + A/A + 4 depths) + 12 shapes). Local box: sm_90a-only → `compile_sm90_lab.py` compile-check only.
