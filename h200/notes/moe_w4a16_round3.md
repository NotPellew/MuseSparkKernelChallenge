# moe_w4a16 round 3 (track agent, 2026-10-24 04:48-07:45 UTC)

Files: `h200/candidates/moe_w4a16/round3/` (pinned copies; line 2 `# h200: ...` added; sources in
`problems/moe_w4a16/`, see the table). Track NOTES: `problems/moe_w4a16/NOTES.md` section "Round 8".

## READ FIRST: the pinned `../10_hyb_r6_c6big.py` and `../20_hyb_r7_c6big.py` are broken on the H200
Root cause of every "~1.00x" newer MoE check (r5a 25c33973, r6c8 f868e0f2, r6_c3t 3166ada8): the log says
`[prepare] fused path unavailable: self-test failed bs=40 normal: rel err ~0.5` -> SGLang Marlin fallback.
K3 (`moe_combine`) reads y through `const float* __restrict__ y` with plain loads; nvcc makes them invariant
`LDG.E.128.CONSTANT` loads and may schedule them across `griddepcontrol.wait` (an asm "memory" clobber does not order
invariant loads). After the r5 duplicate-expert edit of K3 the sm_90 schedule put one y load ABOVE `ACQBULK`, so with
PDL K3 read y before K2 had finished. sm_120 builds schedule differently, so local tests never saw it. The submitted
file (cand_tune3_frozen_bf16nw.py) and r4a have ACQBULK first and are fine. **Every r5/r6/r7-source file has the bug,
including both pinned hybrids** (`tools/sass_dep.py` reports 2 128-bit loads above ACQBULK for them = nw + one y).
Fix (moe_cuda_src_r8.py): y is read with `asm volatile ld.global.cg.v4.f32`, all 16 loads issued right after the wait;
verified in the sm_90 SASS (0 y loads above ACQBULK, 16 back-to-back `LDG.E.128.STRONG.GPU` after it).
Check: `MOE_ARCH=9.0 dev_compile.py <file>` then `python round3/tools/sass_dep.py <file>` (cwd problems/moe_w4a16).

## Judge results (round 3)
- **a4e2cc35372e4944 (lab/r8a_lab.py, times the 10_r8_f1cpa table): 1.642x [1.618, 1.667], passed, fused path ok**
  (incumbent cand_tune3_frozen_bf16nw: 1.578x). Per shape sglang -> ours us (x): bs1 77.6->36.7 (2.114) | bs16
  186.8->131.1 (1.425) | bs32 203.3->158.1 (1.286) | bs8 142.2->85.9 (1.654) | bs128 457.1->263.1 (1.737) | bs256
  636.8->361.3 (1.762). Gains: cp.async ring at bs128/256 (+7/+9%), lean r6/r8 build at bs8/bs32 (+4/+5%, same table).
- In-prepare sweep (same run): all small-bs alternatives within 1.7% of the table (noise level); compact cp.async rings
  with 4-8 stages lose 5-10% to the register ring at every bs <= 32 -> deeper smem rings (more bytes in flight per warp)
  are not the small-bs lever; the bulk/TMA ring (research S1) is therefore unlikely to pay at bs <= 32 either unless it
  also cuts the per-warp work. Next small-bs hypotheses: x-chunk latency (lab/r9b_xd_lab.py) and the task tail (T/G =
  5.2 K1 / 2.6 K2 tasks per CTA at bs8 -> last partial wave; stream-K style balancing).
- **22f682fdee9147f0 (10_r8_f1cpa.py itself, the exact frozen file): pending** (queued 06:10 UTC behind ~7 team jobs).
  Its 12 kernels have byte-identical sm_90 SASS to the same kernels in check A's build (local nvcc), so A's 1.642x
  already measures them; B only confirms the exact file (no sweep harness, 12 instead of 68 compiled variants).

## Candidates
| file | source | what it changes | local status |
|---|---|---|---|
| `10_r8_f1cpa.py` | `cand_r8_f1cpa.py` (freeze_r8.py r8/tables/f1_cpa128_256.log --noknobs --strip) | **submit lead.** r8 lean build (all knobs compiled out, BF16 post_norm_w, dup-expert fix, K3 PDL-load fix); F1 table at bs1/8/16/32 + C6's cp.async ring winner k2r2n2s2m2c2 for K1 and K2 at bs128/256 (S=2 ring unrolled like the r4 code C6 measured) | eager all shapes x2 PASS, graph replay all x2 PASS, duplicate experts PASS, bs 48-1100 PASS, sm_90 build 25 s, SASS 25-50 KB (bs256 K1 49.5 KB vs incumbent 75 KB), K3 order OK |
| `20_r8_hyb_c6big.py` | `r8/cand_r8_hyb_c6big.py` | fixed twin of `../10_hyb_r6_c6big.py`: same table (bs16 = C6 k4d1m3c3 + k2d2m2c2) on r8 | same gate, all PASS |
| `30_r8x_f1cpa.py` | `r8/cand_r8x_f1cpa.py` | as 10 on r8x = r7 + fix (cp.async kernels prefetch x XD=2 k32 chunks ahead) | same gate, all PASS |
| `40_r8x_hyb_c6big.py` | `r8/cand_r8x_hyb_c6big.py` | fixed twin of `../20_hyb_r7_c6big.py` | same gate, all PASS |
| `50_r8_sweepA.py` | `r8/cand_r8_sweepA.py` | 10 with A's sweep picks at bs1/8/16 (k8d1m3c3 both / w4k4d1m6c6 + k4d1m3c3 / k4d1m3c3 both; each <= 1.7% better in-sweep) | same gate, all PASS |
| `lab/r8a_lab.py` | `cand_r8a_lab.py` | = judge check a4e2cc35372e4944 | ran on the judge |
| `lab/r9b_xd_lab.py` | `cand_r9b_lab.py` | r9 = r8x with the x-prefetch depth per variant (dss + 64 -> XD 2, +128 -> XD 4, +192 -> XD 1); sweeps XD 1/2/4 on A's top-2 shapes per bs and the CPA shape at 128/256, prints `bsN Kk all | ...` per candidate and a freezable [table] (freeze_r9.py); times the 30 table | all 53 variants correct at bs 1/8/33/130 (`tools/allvariants.py`); XD4 on register-ring shapes spills (STACK up to 232 B) |

What makes one the next submit candidate:
- `10_r8_f1cpa.py`: judge check 22f682fd >= 1.62 with 5/5 and `fused path ok` in its log -> submit (Yannic). On the
  rental: paired duel vs the incumbent >= 1.03 (A says ~1.04) with CI low > 1.0 and no shape slower; nearby shapes
  (2..1024) no shape > 3% slower than the incumbent (96-1024 now run the cp.async ring).
- `50_r8_sweepA.py`: only if a paired duel vs 10 gives >= 1.01 on bs1+bs8+bs16 with CI low > 1.0.
- `30`/`40` (r8x): adopt r8x only if bs128+bs256 improve >= 1% vs 10/20 with the rest equal.
- `lab/r9b_xd_lab.py`: per bs, if an XD 2/4 shape beats the XD 1 shape by >= 2% in FULL, freeze the [table] with
  `python3 freeze_r9.py <log> <out> --noknobs --strip` (cwd problems/moe_w4a16) and duel it against 10.
