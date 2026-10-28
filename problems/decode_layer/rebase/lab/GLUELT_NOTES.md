# T >= 128 glue: tokens per program and occupancy (REJECTED)

2026-10-28. Lab only. Fork of `cand_vj_np2b.py` (md5 `37a338910e963c3c0c5640f288f0051c`), not np2w: the change is the Triton glue at T >= 128, and `lab/ab_np2b.sh` compares against np2b. np2w (md5 `f94e8b59fd6080533f379383e6506085`) is the published decode base; its delta vs np2b is the skinny_tma WAR, a different kernel, so a glue delta measured against np2b stays valid on np2w.

Generator `lab/make_gluelt.py` -> `lab/v_gluelt.py` (md5 `903b0acc9309651ac40e6df0ad694374`). `NP_GLUELT` selects the arm. CUDA strings are untouched. Do not hand-edit the generated file.

## Arms

- `base`: np2b's one token per program.
- `t2` / `t4`: 2 or 4 tokens per program at T >= 128 when T is divisible by that count. Shared weights once, token loads interleaved, then each token's own 1-D `tl.sum` at the original `num_warps` (16 / 8 / 16). Separate kernels, not one constexpr body.
- `occ` (`b1=occ`): `_boundary1` only, `maxnreg=64`, `num_warps` stays 16, so two CTAs fit the 65536-register file. Route and boundary2 are already at or under one wave.

T < 128 stays on the original kernels. PDL is already off above T = 32, so a glue `incr` change is the span change.

## Correctness (MEASURED)

Local sm_120 and H200 sm_90a (job 0462, judge Triton): every scored arm is bit-identical to the 1-token kernel, including fp32 and bf16 P, permuted and plain route, and the T = 32 gate (t2 does not engage). `num_warps=8` is not an arm: H200 54394 elements differ, max abs 4.768e-7. Fusion-driver output check OK on all four arms (rel 1e-2 vs the reference).

Preflight vs np2b: PASS, device code identical (94 kernels). The Triton glue is not in those cubins.

H200 register file (n_regs, n_spills), from `lab/gluelt_check.py` inside 0462:

| kernel | base | t2 | t4 | occ |
|---|---|---|---|---|
| boundary1 fp32 | 84, 0 | 128, 0 | 128, 48 | 64, 10 |
| boundary1 bf16 | 84/83, 0 | 128/127, 0 | 128, 48/30 | 64, 10 and 64, 8 |
| route plain | 48, 0 | 80, 0 | 128, 0 | (not applied) |
| boundary2 bf16 (scored) | 64, 0 | 127, 0 | 128, 50 | (not applied) |

boundary2 fp32 base is 78 regs with 0 spills; the scored graphs use bf16 P.

## Spans (MEASURED)

Job `0462-gluelt-spans`, one session, 20 cold-L2 graph replays, median of the last 18. In-chain `incr` is microseconds. Columns are qkv, attn, o, bnd1, pr, route, moe, un, bnd2. Only verify 16 (T = 128) and verify 32 (T = 256) take the new kernels.

Score-weighted gain vs the same-session base, all 12 shapes (weights 46 sliding / 16 full, sum 372):

| arm | all 12 shapes | T >= 128 only | T < 128 only |
|---|---|---|---|
| t2 | −0.03% | −0.24% | +0.21% |
| t4 | −1.82% | −1.99% | +0.17% |
| occ | +0.11% | −0.003% | +0.11% |

The T < 128 column is unchanged machine code. Its swing is session noise. occ's +0.11% headline is that noise; the shapes the arm changes contribute −0.003%.

Glue `incr` (µs), base then the arm:

| shape | weight | base bnd1 / route / bnd2 | t2 | t4 | occ bnd1 |
|---|---|---|---|---|---|
| verify 16 sliding | 46 | 6.0 / 5.3 / 6.1 | 7.4 / 7.6 / 7.6 | 12.4 / 13.5 / 13.4 | 6.8 |
| verify 16 full | 16 | 6.1 / 5.2 / 6.3 | 7.6 / 7.6 / 7.6 | 12.4 / 13.5 / 13.4 | 6.9 |
| verify 32 sliding | 46 | 10.4 / 6.2 / 8.7 | 9.0 / 8.0 / 8.7 | 13.2 / 13.7 / 14.3 | 9.4 |
| verify 32 full | 16 | 10.1 / 6.2 / 8.6 | 8.8 / 8.0 / 8.7 | 13.0 / 13.6 / 14.2 | 9.1 |

Spans for those shapes (µs): base 249.4 / 337.6 / 321.5 / 485.2. t2 saves −4.8 / −5.5 / +1.6 / +0.2. t4 saves −21.5 / −22.4 / −14.4 / −17.5. occ saves −1.6 / +0.2 / +1.6 / +1.3. Positive saves means the arm is faster.

## Why there is no combo and no A/B

Route t2/t4 and boundary2 t2/t4 are slower or flat. Those kernels are already at or under one wave (route ~5 CTAs/SM at 48 regs, boundary2 bf16 exactly 64 regs). Doubling the token chain does not overlap enough to pay for the longer program, and t4 spills.

boundary1 is the only kernel with a wave problem (84 regs × 512 threads, one CTA per SM; T = 256 is 1.94 waves). t2 drops it to one wave with 0 spills: −1.3 to −1.4 µs at T = 256, and +1.4 to +1.5 µs at T = 128 where the grid falls to 64 CTAs and half the SMs go idle. occ (8–10 spills) is the same split, smaller: −1.0 µs at T = 256, +0.8 µs at T = 128.

ESTIMATED score if only boundary1's `incr` delta is applied to the base span, other kernels left at base: t2 −0.02%, occ −0.00%. Both still lose on verify 16, weight 46. No mix of these arms is faster on every T >= 128 shape. A combo span would add deltas that are already isolated. No A/B was queued (same call as 0431). There is no abstat line and no A/A-corrected aggregate.

## Verdict

REJECTED. np2b and np2w stay as they are. The T >= 128 glue time does not yield to more tokens per program or to a 64-register cap. KB row D-RF-GLUELT.
