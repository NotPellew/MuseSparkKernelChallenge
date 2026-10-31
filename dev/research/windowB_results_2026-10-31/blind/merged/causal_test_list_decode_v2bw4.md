# Causal-test list from the blind reasons pass: decode_v2bw4 (DESCRIPTIVE; all rows DISAGREE, no vote)

Source: `dev/research/windowB_results_2026-10-31/final/decode_v2bw4_agent.csv` (GROUP rows only, sorted by `gain_ach_sum_us` = time above the achievable floor summed over the table's shapes); reviewers kimi, deepseek, codex, kernellab.
`cuttable n/4` counts reviewers answering needed=cuttable. Falsifiers are quoted from the reviewers (first 160 chars), never merged into one.

| # | row | op / role / phase | gain_ach_sum_us | gain_nom_score_pct_sum | ratio_nom_median | needed (k/d/c/KL) | cut_kind (k/d/c/KL) | cuttable n/4 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | kernel / moe /  | 79.8211 | 7.5146 | 1.4955 | cuttable/cuttable/unknown/cuttable | fewer_flops/overlap_hide/tile_occupancy/overlap_hide | 3 |
| 2 | 6 | kernel / attn /  | 56.2275 | 3.604 | 4.9785 | cuttable/cuttable/unknown/cuttable | overlap_hide/overlap_hide/tile_occupancy/fuse_fewer_launches | 3 |
| 3 | 12 | kernel / glue /  | 45.1213 | 4.2097 | 24.353 | cuttable/cuttable/unknown/cuttable | fuse_fewer_launches/fuse_fewer_launches/fuse_fewer_launches/fuse_fewer_launches | 3 |
| 4 | 22 | kernel / router /  | 4.7213 | 0.2851 | 2.9251 | cuttable/cuttable/unknown/cuttable | fewer_bytes/fuse_fewer_launches/fuse_fewer_launches/fuse_fewer_launches | 3 |
| 5 | 23 | kernel / qkv /  | 4.1539 | 0.9999 | 1.2777 | needed/cuttable/needed/needed | none/tile_occupancy/none/fewer_bytes | 1 |
| 6 | 24 | kernel / unpooler /  | 1.7613 | 0.5171 | 1.0128 | needed/cuttable/needed/needed | none/fuse_fewer_launches/none/fewer_bytes | 1 |
| 7 | 29 | kernel / pooler /  | 1.1509 | 0.963 | 1.1251 | needed/needed/needed/needed | none/none/none/fewer_bytes | 0 |
| 8 | 33 | kernel / o /  | 0 | 0.2234 | 1.1261 | needed/needed/needed/needed | none/none/none/fewer_bytes | 0 |
| 9 | 39 | phase / qkv / other |  |  |  | unknown/unknown/unknown/unknown | other/other/other/other | 0 |
| 10 | 40 | phase / attn / other |  |  |  | unknown/unknown/unknown/unknown | other/other/other/other | 0 |
| 11 | 41 | phase / o / other |  |  |  | unknown/unknown/unknown/unknown | other/other/other/other | 0 |
| 12 | 42 | phase / glue / smem_load |  |  |  | unknown/needed/unknown/unknown | fewer_bytes/overlap_hide/layout_repack/layout_repack | 0 |

## Falsifiers proposed per row (top rows)

**1. row 0: kernel / moe / ** (gain_ach_sum_us 79.8211)
- kimi (untested_hypothesis, cuttable, fewer_flops, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, overlap_hide, conf medium): stamps arm on moe_fused at decode 32 full bracketing the dequant loop: if the conversion is the limiter the dequant bracket should measure about 35.6514 µs; if 
- codex (untested_hypothesis, unknown, tile_occupancy, conf medium): Run paired bytes-only and compute-only causal arms with the same expert/job list and a stamped finalization arm. If scheduling/decode/finalization causes the ex
- kernellab (untested_hypothesis, cuttable, overlap_hide, conf medium): bytes-only arm (same weight loads, no dequant/MMA): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and this

**2. row 6: kernel / attn / ** (gain_ach_sum_us 56.2275)
- kimi (untested_hypothesis, cuttable, overlap_hide, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, overlap_hide, conf medium): stamps arm on attn_kernel splitting work, barrier_wait and load at decode 32 full: if the 33.2112 µs excess is the unhidden KV dequant the barrier bracket shoul
- codex (untested_hypothesis, unknown, tile_occupancy, conf medium): Run a bytes-only causal arm preserving actual page addresses, transactions and staging on the full-context member: if gather transport is the limiter, expect it
- kernellab (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): bytes-only arm (same KV loads, no softmax/MMA/merge): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the limit and th

**3. row 12: kernel / glue / ** (gain_ach_sum_us 45.1213)
- kimi (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm: fold each boundary repack into the producing kernel's epilogue so the graph drops the launches; if launches are the cost the decode 32 full 
- codex (untested_hypothesis, unknown, fuse_fewer_launches, conf medium): Compare a kernel-removed causal arm in which the same boundary computation is performed by a correct adjacent fused epilogue, with a geometry-matched control. I
- kernellab (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm (empty kernel keeping the dependency chain): if its time is within 1 us of the measured kernel time, bytes or the chain (not math) are the li

**4. row 22: kernel / router / ** (gain_ach_sum_us 4.7213)
- kimi (untested_hypothesis, cuttable, fewer_bytes, conf medium): Run matched bytes-only and compute-only causal arms, then a preserving-output ablation of the implicated work; if this hypothesis explains the floor gap, the ap
- deepseek (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm: compute the router in the pooler epilogue and drop the launch; if launch and tail are the cost the decode 32 full slot should fall by about 
- codex (untested_hypothesis, unknown, fuse_fewer_launches, conf medium): Use a kernel-removed causal arm with the exact router math and logits produced in a fused pooler launch, plus a bytes-only control of the separate router. If se
- kernellab (untested_hypothesis, cuttable, fuse_fewer_launches, conf low): kernel-removed arm (router folded into the pooler as at the other shapes): if its time is within 1 us of the measured kernel time, bytes or the chain (not math)

**5. row 23: kernel / qkv / ** (gain_ach_sum_us 4.1539)
- kimi (at_floor, needed, none, conf high): -
- deepseek (untested_hypothesis, cuttable, tile_occupancy, conf medium): stamps arm on the qkv kernel at decode 32 sliding with the work phase bracketed: if the excess is prologue and tail the work phase should stamp under 9.6462 µs 
- codex (at_floor, needed, none, conf medium): -
- kernellab (at_floor, needed, fewer_bytes, conf medium): -

**6. row 24: kernel / unpooler / ** (gain_ach_sum_us 1.7613)
- kimi (at_floor, needed, none, conf high): -
- deepseek (untested_hypothesis, cuttable, fuse_fewer_launches, conf medium): kernel-removed arm: fold the unpooler into the _boundary2 repack that follows it; if the fixed cost is in the launch and epilogue the verify 1 sliding slot shou
- codex (untested_hypothesis, needed, none, conf high): Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled unpooler, 
- kernellab (at_floor, needed, fewer_bytes, conf medium): -

**7. row 29: kernel / pooler / ** (gain_ach_sum_us 1.1509)
- kimi (at_floor, needed, none, conf high): -
- deepseek (at_floor, needed, none, conf high): -
- codex (untested_hypothesis, needed, none, conf high): Add causal stamps carrying matrix-dimension/call-site tags without changing dispatch. If the identity diagnosis holds, the raw node currently labeled pooler, wh
- kernellab (at_floor, needed, fewer_bytes, conf medium): -

**8. row 33: kernel / o / ** (gain_ach_sum_us 0)
- kimi (at_floor, needed, none, conf high): -
- deepseek (at_floor, needed, none, conf high): -
- codex (at_floor, needed, none, conf medium): -
- kernellab (at_floor, needed, fewer_bytes, conf medium): -

**9. row 39: phase / qkv / other** (gain_ach_sum_us )
- kimi (untested_hypothesis, unknown, other, conf low): Run a causal ablation after source-level attribution of the mixed bucket on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel
- deepseek (untested_hypothesis, unknown, other, conf low): instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 4.8067 µs; if the brackets com
- codex (untested_hypothesis, unknown, other, conf low): Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative sh
- kernellab (untested_hypothesis, unknown, other, conf low): stamps arm splitting the kernel into prologue / main / tail of the qkv kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase 

**10. row 40: phase / attn / other** (gain_ach_sum_us )
- kimi (untested_hypothesis, unknown, other, conf low): Run a causal ablation after source-level attribution of the mixed bucket on batch=32 ctx=80000 layer=full load=decode 32 spread=agentic; a supporting result is 
- deepseek (untested_hypothesis, unknown, other, conf low): instruction-level stamps over the 'other' range at verify 1 sliding: if the bucket hides real work a bracket should measure about 6.669 µs; if the brackets come
- codex (untested_hypothesis, unknown, other, conf low): Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative sh
- kernellab (untested_hypothesis, unknown, other, conf low): stamps arm splitting the kernel into prologue / main / tail of the attn kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase

**11. row 41: phase / o / other** (gain_ach_sum_us )
- kimi (untested_hypothesis, unknown, other, conf low): Run a causal ablation after source-level attribution of the mixed bucket on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel
- deepseek (untested_hypothesis, unknown, other, conf low): instruction-level stamps over the 'other' range at decode 1 sliding: if the bucket hides real work a bracket should measure about 1.9916 µs; if the brackets com
- codex (untested_hypothesis, unknown, other, conf low): Run a causal stamps arm at source-defined region boundaries plus a diagnostic ablation of the identified control/reduction region on the cited representative sh
- kernellab (untested_hypothesis, unknown, other, conf low): stamps arm splitting the kernel into prologue / main / tail of the o kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase is

**12. row 42: phase / glue / smem_load** (gain_ach_sum_us )
- kimi (untested_hypothesis, unknown, fewer_bytes, conf low): Run a bytes-only causal arm for shared-memory traffic on batch=1 ctx=80000 layer=sliding load=decode 1; a supporting result is a whole-kernel reduction above re
- deepseek (untested_hypothesis, needed, overlap_hide, conf medium): bytes-only arm (loads kept, MMA removed) at decode 1 sliding: if staging is the limiter the slot should stay near 2.168 µs; if it drops to the load-only time th
- codex (untested_hypothesis, unknown, layout_repack, conf low): Run a diagnostic shared-load-ablation arm with register-supplied fragments and unchanged global traffic, alongside an identical-layout control on the cited repr
- kernellab (untested_hypothesis, unknown, layout_repack, conf low): compute-only arm (resident data, shared-memory path kept) of the glue kernel at each shape: if the kernel's clean time changes by less than 0.5 us, this phase i

