# decode_layer lab r7 (2026-10-24, check 78cb3f9e43a043e7; information only)

File: problems/decode_layer/cand_r7_lab.py (md5 55135293) = board file cand_r4c_frozen.py (lines 1-7137 byte-identical)
+ problems/decode_layer/r7/make_lab_r7.py appendix (MoE r14_fm kernels under an _mt_ prefix, chain_tax.py kernels,
r7/lab_r7_tail.py). kernel_fn = the board's; prepare() runs the labs after the board prepare (guard 245 s) and restores
plans / _ms_moe. Result: 1.644x [1.619, 1.668], 13/13 (board run 1.632x: same kernels, noise).

## Chain tax (h200 research T2), H200 judge GPU
d1-sliding weight chain: qkv 37.7 MB -> attn (16 CTAs) -> o 16.8 -> pooler 67.1 -> 2 experts W13 37.7 -> W2 18.9 ->
unpooler slice 8.4 (187 MB; ideal 43.5 us at 4.3 TB/s). Graph replay, 512 MB flush per replay, 30 reps, tiny graph
(5.38 us) subtracted; all variants bitwise equal to plain, last stage 2e-3 vs a torch FP32 chain.

| variant | us | vs plain |
|---|---|---|
| plain (7 kernels) | 91.17 | - |
| PDL | 88.24 | -2.93 |
| PDL + 32 KB pre-stage per CTA | **80.98** | -10.19 |
| PDL + 64 KB pre-stage | 83.06 | -8.11 |
| persistent megakernel (G = 264, 64 KB pre-stage, grid barrier) | 82.98 | -8.19 |
| sum of isolated stages | 84.00 | (tax = 7.17) |

Isolated stages: qkv 19.09, attn 2.46, o 7.33, pooler 21.94, w13x2 16.37, w2x2 11.28, unp_slice 5.54 us.

Rules (research doc): H3 pre-staging pays: best(pre) - pdl = -7.26 <= -6 -> **CONFIRM**. H7 megakernel: best(pre) -
mega = -2.0 (|.| < 5) -> **REFUTE**.

Decision: do not build a persistent megakernel. Put a ~32 KB-per-CTA weight pre-stage (cp.async into smem, issued before
griddepcontrol.wait; weights never depend on the predecessor) into the layer's dependent weight-streaming kernels (lsk
qkv/o/pooler/unpooler/router, MoE K1/K2), on top of PDL. The pre-staged chain runs below the sum of its isolated stages
(each stage's DRAM ramp overlaps the predecessor's tail). 64 KB is worse than 32 KB (occupancy / longer prologue).

## MoE r14_fm vs r8 inside the layer (second lab check 5a3a6944b3724547, cand_r7_lab_moe.py, MoE part only)
The first lab check skipped it (prepare guard: board prepare 164 s + chain-tax 37 s). The decode check limit was raised
to 20/day, so the MoE part ran alone: 1.624x [1.599, 1.648], 13/13 (kernel_fn = board's); board prepare 136.6 s, r14
build 40.4 s (11 variants), lab done at 178.7 s.

In-layer, sliding ctx 80K, synthetic routing, us incl. ~5 us graph base. moe-only = MoE stage on the layer's captured
inputs (K1 not PDL-launched on either side). layer = whole layer: r14 with K1 PDL-launched as the plan says (k1pdl = 1 in
every bucket), r14np with K1 not PDL-launched. All r14 outputs agree with r8 (MoE output bit-identical).

| T | local slots | moe-only r8 -> r14 | layer r8 | r14 | r14np |
|---|---|---|---|---|---|
| 1 | 0 (no local hit; not meaningful) | 12.1 -> 11.9 | 64.9 | -0.2 | +1.9 |
| 8 | 7 | 55.5 -> 52.4 | 112.2 | -3.4 | +2.2 |
| 16 | 13 | 115.0 -> 108.4 | 187.6 | -9.4 | -7.5 |
| 32 | 26 | 113.5 -> 105.7 | 196.6 | -8.8 | -5.3 |
| 128 | 92 | 210.3 -> 203.2 | 327.5 | -1.4 | -12.4 |
| 256 | 233 | 278.6 -> 272.9 | 432.9 | -0.7 | -8.0 |

Decision: integrate the MoE track's newer kernels into the layer (r14 measured; r15_f1 is the MoE board file now, +2.8%
over r14 standalone -> snapshot r15). K1 PDL-launched at T <= 32, not PDL-launched at T128/256. Expected -3..-12 us per
layer at T >= 8, roughly +2-3% decode_layer geo; T1 needs a routing seed that hits local experts.

## Summary of decisions
- Megakernel: no (H7 REFUTE, 2 us slower than PDL + 32 KB pre-stage).
- Weight pre-staging before griddepcontrol.wait: yes (H3 CONFIRM, -7.3 us over PDL on the d1s chain; 32 KB per CTA).
- MoE r14/r15 integration: yes (in-layer -3..-12 us at T >= 8; K1 PDL off at T128/256).
