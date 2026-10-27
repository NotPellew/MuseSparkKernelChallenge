# decode_layer round 3 (decode_layer agent, 2026-10-24 from 04:48 UTC)

Folder: `h200/candidates/decode_layer/round3/` (pinned copies; sources in `problems/decode_layer/`).

## `_tune3_cand_r3a.py` (= problems/decode_layer/cand_r3a.py, TUNE3 = True; check 68e303b0b8714e2c)
What it changes vs the submit candidate cand_f1b_bf16nw.py (3b1b92185e764d92, 1.498x): the bf16_proj track's lean
register-direct split-K GEMM "lsk" (pinned from dev/r2/lsk2.py; cand_r2g's frozen table, variants 0/1/4/5/8/10/12/13;
W prepacked = lossless permutation, still BF16) for the m <= 32 projections qkv / o / pooler / unpooler / router hi+lo
(router: FP32 out, FP32 accumulate, no atomics, no zero-fill), with optional PDL (first W chunks issued before
griddepcontrol.wait); qkv at T=32 as the same Triton split-K with the unrolled one-round-trip reduce (bf16 sk MODE 0);
cuBLAS on a transposed unpooler copy at T=16/32. prepare() A/Bs these in-layer per bucket (T 1/8/16/32; sliding+full,
5 interleaved graph-replay rounds, cold L2) against the f1b plan and adopts a variant only if its summed relative time
beats f1b by 0.3%; prints `[r3]` rows and `[plans_r3]`. Every other bucket and every other plan key = f1b.
Local: tests/scored/nearby ALL OK with graph replay (all subs forced and default), lsk unit test vs fp32 matmul for every
table entry at m = 1..32 (rel 1.7e-3 = bf16 rounding), nvcc -arch=sm_90a: 64-128 regs, 0 spills.
On the H200 it is useful as-is (it re-decides per run); the `[r3]` rows give PDL vs no-PDL and leave-one-out per key.
Next submit candidate if: the frozen file built from its `[plans_r3]` (problems/decode_layer/freeze_r3.py) beats
1.498x (cand_f1b_bf16nw) by more than the noise (CI half-width ~1.5%), i.e. >= ~1.52x on the judge, or wins a
same-session duel vs cand_f1b_bf16nw on the 6 sliding shapes + d1 full.

## `_tune3ab_cand_r3ab.py` (= problems/decode_layer/cand_r3ab.py = patch_r3b.py applied to cand_r3a2.py; TUNE3 + TUNE3B)
cand_r3a2 = cand_r3a with lsk's x loads coherent (ld.global, not .nc: x is written by the PDL predecessor; perf-neutral).
patch_r3b adds "cluster boundaries": the attention boundary, the pre-expert RMSNorm and the FFN boundary (one CTA per
token in f1b: a latency-bound single-SM pass with two block reductions, ~4.7 us stage at T=1 on the judge) as CUDA
kernels with a thread-block cluster of 8 CTAs per token (row sums exchanged over DSMEM in fixed order, same bf16
rounding points, PDL with weight slices loaded before griddepcontrol.wait). Plan key cbnd = (attn, rownorm, ffn).
prepare(): first the TUNE3 lsk A/B, then TUNE3B (all / leave-one-out vs the adopted plans, buckets 1/8/16/32/128/256),
then stage attribution of the adopted plans ([r3b] STG rows). Local: bit-identical to the Triton kernels except 1-2 bf16
flips per 8K row; tests/scored/nearby ALL OK with cbnd forced on every bucket (graph); 100 fresh-input graph replays 0 bad;
5070 Ti in-layer -4..-12 us per layer at T 1/8/16. Found on the way: a `const T* __restrict__` load of the predecessor's
output was hoisted above griddepcontrol.wait by nvcc (stale reads only under real PDL overlap) -> asm volatile loads.
Next submit candidate if: its frozen form (freeze_r3.py ... r3b on top of the r3 freeze) beats the frozen lsk file in a
same-session duel on the T<=32 shapes, or >= ~1.53x on the judge.

## Check R3-1 result (68e303b0b8714e2c, TUNE3): 1.505x [1.483, 1.528] (f1b_bf16nw 3b1b9: 1.498x)
H200 in-sweep: lsk WITHOUT PDL wins every bucket; PDL on lsk costs 2-7 us per layer. Adopted: T1 all lsk except o; T8, T16,
T32 all subs no-PDL (T32 qkv = unrolled-reduce split-K). Judge per shape vs f1b_nw: d1 s 103.1->99.6, d1 f 112.1->106.9,
d16 f 258.1->249.9, d32 s 211.7->207.9, d32 f 378.9->374.7; d16 s and v1 within the f1b-family run-to-run spread (the
judge draws router weights per run: v16 f moved 13 us on an unchanged bucket).

## `10_cand_r3_frozen_v.py` / `11_cand_r3_frozen.py` / `_lab_cand_r3_frozen_lab.py`
- `_lab_cand_r3_frozen_lab.py` = the file of check R3-2 (61dea5d63f884a69): R3-1's plans frozen (freeze_r3.py on
  cand_r3a2.py) + patch_r3b in LAB mode (cluster-boundary A/B incl. PDL on/off + stage attribution printed; kernel_fn keeps
  the frozen plans, cbnd off).
- `10_cand_r3_frozen_v.py` = that file with TUNE3B = False (one flag; identical timed path) -> the proposed submit
  candidate if R3-2 confirms >= ~1.50x. Local: tests/scored/nearby ALL OK with graph replay.
- `11_cand_r3_frozen.py` = the same frozen plans without the cluster-boundary code (clean; same kernels on the timed path).
Next submit candidate if: R3-2 passes at >= the f1b_bf16nw level (1.498x) — the lsk decode-shape gains are consistent
(-3.5..-8 us on d1/d16f/d32); on the H200: duel 10_ vs cand_f1b_bf16nw on the 12 scored shapes, 60 reps on d1.

## `20_cand_r3b_guess_p.py` / `21_cand_r3b_guess_n.py` (UNMEASURED guesses for the tournament)
10_ + cluster boundaries (attention boundary, pre-expert RMSNorm, FFN boundary; 8-CTA clusters, DSMEM row sums) on
buckets 1/8/16/32, with (20_) / without (21_) their own PDL launch. Local: tests/scored ALL OK with graph replay, 40
fresh-input graph replays 0 bad. Replace by the frozen file built from R3-2's lab rows when it returns:
`python problems/decode_layer/freeze_r3.py problems/decode_layer/cand_r3_frozen_lab.py <R3-2 log> <out> 61dea5d63f884a69 r3b`
(takes the [plans_r3b] line = the per-bucket winners of the lab A/B).
Next submit candidate if: a guess (or the R3-2-based freeze) beats 10_ in a same-session duel on the T<=32 shapes by
more than the duel's noise; then it needs its own okc check before any submit.

## `_tune3bc_cand_r3bc.py` (H200 experiment; = problems/decode_layer/cand_r3bc_tune.py)
The frozen lsk plans + in-prepare A/Bs that adopt winners: TUNE3C = cuBLAS on transposed pooler/unpooler copies at T=128/256 (bf16 track m>=128 winners) and lsk PDL modes (R3-1 found PDL mode 1 = W loads
before griddepcontrol.wait LOSES 2-7 us/layer vs no PDL; mode 2 = wait first, PDL hides only the launch latency,
trigger after the wait; mode 3 = mode 2 without the early trigger), then TUNE3B = cluster boundaries (all/leave-one-out,
PDL on/off, buckets 1-256), then stage attribution. Prints [r3c]/[r3b] rows and [plans_r3c]/[plans_r3b].
Local: modes 2/3 forced with cbnd: tests ALL OK (graph), 40 fresh-input graph replays 0 bad; sm_90a compile clean.
Next submit candidate if: its adopted plans (freeze with freeze_r3.py; for r3c take the [plans_r3c] line by hand)
beat 10_ in a same-session duel; then an okc check of the frozen file.
