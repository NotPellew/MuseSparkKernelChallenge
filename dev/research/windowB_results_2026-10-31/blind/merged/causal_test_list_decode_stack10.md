# Causal-test list from the blind reasons pass: decode_stack10 (DESCRIPTIVE; all rows DISAGREE, no vote)

Source: `dev/research/windowB_results_2026-10-31/final/decode_stack10_agent.csv` (GROUP rows only, sorted by `gain_ach_sum_us` = time above the achievable floor summed over the table's shapes); reviewers kimi, deepseek, codex, kernellab.
`cuttable n/4` counts reviewers answering needed=cuttable. Falsifiers are quoted from the reviewers (first 160 chars), never merged into one.

| # | row | op / role / phase | gain_ach_sum_us | gain_nom_score_pct_sum | ratio_nom_median | needed (k/d/c/KL) | cut_kind (k/d/c/KL) | cuttable n/4 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | kernel / moe /  | 79.6601 | 7.4596 | 1.4941 | cuttable/cuttable/unknown/cuttable | fewer_flops/overlap_hide/tile_occupancy/overlap_hide | 3 |
| 2 | 6 | kernel / attn /  | 55.7635 | 3.5589 | 4.8498 | cuttable/cuttable/unknown/cuttable | overlap_hide/overlap_hide/tile_occupancy/fuse_fewer_launches | 3 |
| 3 | 12 | kernel / glue /  | 36.6744 | 2.9855 | 21.6797 | cuttable/cuttable/unknown/cuttable | fuse_fewer_launches/fuse_fewer_launches/fuse_fewer_launches/fuse_fewer_launches | 3 |
| 4 | 19 | phase / moe / work (median wait return -> last CTA end) | 7.7499 | 2.1203 | 1.4571 | cuttable/cuttable/unknown/cuttable | fewer_flops/overlap_hide/tile_occupancy/overlap_hide | 3 |
| 5 | 21 | phase / o / PDL wait (median CTA: entry -> griddepcontrol.wait returned) | 7.344 | 0.8545 |  | cuttable/needed/needed/unknown | overlap_hide/none/overlap_hide/overlap_hide | 1 |
| 6 | 22 | phase / moe / PDL wait (median CTA: entry -> griddepcontrol.wait returned) | 4.64 | 0.6327 |  | cuttable/needed/needed/unknown | overlap_hide/none/overlap_hide/overlap_hide | 1 |
| 7 | 23 | phase / pooler / PDL wait (median CTA: entry -> griddepcontrol.wait returned) | 4.496 | 0.4977 |  | cuttable/needed/needed/unknown | overlap_hide/none/overlap_hide/overlap_hide | 1 |
| 8 | 24 | kernel / qkv /  | 4.4569 | 1.0309 | 1.3041 | cuttable/cuttable/unknown/cuttable | fewer_bytes/tile_occupancy/tile_occupancy/overlap_hide | 3 |
| 9 | 25 | kernel / router /  | 4.3053 | 0.2663 | 2.8061 | cuttable/cuttable/unknown/cuttable | fewer_bytes/fuse_fewer_launches/fuse_fewer_launches/fuse_fewer_launches | 3 |
| 10 | 26 | phase / unpooler / PDL wait (median CTA: entry -> griddepcontrol.wait returned) | 3.056 | 0.353 |  | cuttable/needed/needed/unknown | overlap_hide/none/overlap_hide/overlap_hide | 1 |
| 11 | 27 | phase / qkv / PDL wait (median CTA: entry -> griddepcontrol.wait returned) | 2.688 | 0.3165 |  | cuttable/needed/unknown/unknown | overlap_hide/none/overlap_hide/overlap_hide | 1 |
| 12 | 28 | kernel / unpooler /  | 2.0013 | 0.5952 | 1.0323 | needed/cuttable/needed/needed | none/fuse_fewer_launches/none/fewer_bytes | 1 |

## Falsifiers proposed per row (top rows)

**1. row 0: kernel / moe / ** (gain_ach_sum_us 79.6601)
- kimi (untested_hypothesis, cuttable, fewer_flops, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (measured, cuttable, overlap_hide, conf high): -
- codex (untested_hypothesis, unknown, tile_occupancy, conf medium): Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the ex
- kernellab (untested_hypothesis, cuttable, overlap_hide, conf medium): bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this

**2. row 6: kernel / attn / ** (gain_ach_sum_us 55.7635)
- kimi (untested_hypothesis, cuttable, overlap_hide, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, overlap_hide, conf medium): stamps arm on attn_kernel splitting work, barrier_wait and load at decode 32 full: if the 33.1152 µs excess is the unhidden KV dequant the barrier bracket shoul
- codex (untested_hypothesis, unknown, tile_occupancy, conf medium): Run a bytes-only causal arm preserving actual page addresses, transactions and staging on the full-context member: if gather transport is the limiter, expect it
- kernellab (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and th

**3. row 12: kernel / glue / ** (gain_ach_sum_us 36.6744)
- kimi (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full 
- codex (untested_hypothesis, unknown, fuse_fewer_launches, conf medium): Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. I
- kernellab (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the li

**4. row 19: phase / moe / work (median wait return -> last CTA end)** (gain_ach_sum_us 7.7499)
- kimi (untested_hypothesis, cuttable, fewer_flops, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (measured, cuttable, overlap_hide, conf high): -
- codex (untested_hypothesis, unknown, tile_occupancy, conf medium): Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the ex
- kernellab (untested_hypothesis, cuttable, overlap_hide, conf medium): bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this

**5. row 21: phase / o / PDL wait (median CTA: entry -> griddepcontrol.wait returned)** (gain_ach_sum_us 7.344)
- kimi (measured, cuttable, overlap_hide, conf medium): -
- deepseek (measured, needed, none, conf high): -
- codex (measured, needed, overlap_hide, conf high): -
- kernellab (untested_hypothesis, unknown, overlap_hide, conf medium): Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait s

**6. row 22: phase / moe / PDL wait (median CTA: entry -> griddepcontrol.wait returned)** (gain_ach_sum_us 4.64)
- kimi (measured, cuttable, overlap_hide, conf medium): -
- deepseek (measured, needed, none, conf high): -
- codex (measured, needed, overlap_hide, conf high): -
- kernellab (untested_hypothesis, unknown, overlap_hide, conf medium): Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait s

**7. row 23: phase / pooler / PDL wait (median CTA: entry -> griddepcontrol.wait returned)** (gain_ach_sum_us 4.496)
- kimi (measured, cuttable, overlap_hide, conf medium): -
- deepseek (measured, needed, none, conf high): -
- codex (measured, needed, overlap_hide, conf high): -
- kernellab (untested_hypothesis, unknown, overlap_hide, conf medium): Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait s

**8. row 24: kernel / qkv / ** (gain_ach_sum_us 4.4569)
- kimi (untested_hypothesis, cuttable, fewer_bytes, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, tile_occupancy, conf medium): stamps arm on the qkv kernel at decode 32 full with the work phase bracketed: if the excess is prologue and tail the work phase should stamp under 9.6462 µs and
- codex (untested_hypothesis, unknown, tile_occupancy, conf medium): Run bytes-only and compute-only causal arms with the same tile grid, plus stamps for startup/main-loop/tail. If arithmetic or ring scheduling causes the excess,
- kernellab (untested_hypothesis, cuttable, overlap_hide, conf low): bytes-only arm of the kernel: if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this hypothesis is wrong; 

**9. row 25: kernel / router / ** (gain_ach_sum_us 4.3053)
- kimi (untested_hypothesis, cuttable, fewer_bytes, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm: compute the router in the pooler epilogue and drop the launch; if launch and tail are the cost the decode 32 full slot should fall by about 
- codex (untested_hypothesis, unknown, fuse_fewer_launches, conf medium): Use a kernel-removed causal arm with the exact router math and logits produced in a fused pooler launch, plus a bytes-only control of the separate router. If se
- kernellab (untested_hypothesis, cuttable, fuse_fewer_launches, conf low): kernel-removed arm (router folded into the pooler as at the other shapes): if its time is within 1 us of the measured kernel time, bytes or the chain (not math)

**10. row 26: phase / unpooler / PDL wait (median CTA: entry -> griddepcontrol.wait returned)** (gain_ach_sum_us 3.056)
- kimi (measured, cuttable, overlap_hide, conf medium): -
- deepseek (measured, needed, none, conf high): -
- codex (measured, needed, overlap_hide, conf high): -
- kernellab (untested_hypothesis, unknown, overlap_hide, conf medium): Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait s

**11. row 27: phase / qkv / PDL wait (median CTA: entry -> griddepcontrol.wait returned)** (gain_ach_sum_us 2.688)
- kimi (measured, cuttable, overlap_hide, conf medium): -
- deepseek (measured, needed, none, conf high): -
- codex (untested_hypothesis, unknown, overlap_hide, conf medium): Use a causal stamps arm immediately before and after GDC wait and a dependency-satisfied barrier-removed control for the first node, with graph input ordering p
- kernellab (untested_hypothesis, unknown, overlap_hide, conf medium): Kernel-removed arm of the previous kernel (or an arm that issues launch_dependents earlier in it): if the layer time drops by less than 0.3 us while this wait s

**12. row 28: kernel / unpooler / ** (gain_ach_sum_us 2.0013)
- kimi (at_floor, needed, none, conf high): -
- deepseek (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the decode 1 sliding slot shou
- codex (untested_hypothesis, needed, none, conf high): Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled unpooler, 
- kernellab (at_floor, needed, fewer_bytes, conf medium): -

