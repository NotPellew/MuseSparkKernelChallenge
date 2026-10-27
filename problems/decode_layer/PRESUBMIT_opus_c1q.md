# PRE-SUBMIT REVIEW (Opus): cand_o10h_cz_frozen.py (C1 hi/lo query split + scale fold + early cp.async)

**Verdict: CLEAN.** There are no blockers and nothing to fix before submitting. Two NITs are listed at the end; both are for upstreaming only.

- No checks were spent, nothing was submitted, and the file was not modified.
- Scripts are in /tmp/rev_c1q/ and logs in /tmp/rev_c1q/out/.
- Every GPU job ran through dev/gpurun on the local sm_120 card.
- Kimi's presubmit notes were not read.

## 1. Identity

- `dev/okc_hash.py d30c85243acd40b6 cand_o10h_cz_frozen.py` gives **MATCH** (muse_decode_layer, done).
- Regenerating the file reproduces it byte for byte:
  - `o12/make_o10g.py cand_o10f_cz_frozen.py` gives md5 ed7c6af7.
  - `o12/make_o10h.py --fold --early` on that output gives md5 ef6539b6.
  - `cmp` against the frozen file shows they are identical.
- The `_C1_CU` string is identical between `cand_o10h_frozen.py` (plain) and `cand_o10h_cz_frozen.py`. So the local gate the agent ran on the plain twin covers the same C1 bytes.

## 2. Diff against the board file (cand_o10f_cz_frozen.py): only C1 plus its plumbing (PASS)

`diff` gives 100 lines in 15 hunks:

- Docstring: lines 42-48.
- C1 header comment: 4549-4550.
- `C1_QSPLIT = True` (4554): a module-level flag that nothing in the file reads.
- Everything else is inside `_C1_CU`:
  - kernel comment;
  - `Q_SPLIT_SCALE` (4711);
  - `dec_tile`'s two accumulators and the score sums (4854-4868);
  - the fold (4876-4877, 4886, 4903-4904);
  - the moved prologue (5116-5123, removed at old 5139-5145);
  - the hi/lo query prep (5124-5142);
  - `sc` (5166).

No Python routing, budget, launch, cz, plan or fallback code changed. `ver_kernel` and `c1_launch` are byte-identical.

**PDL:** C1 is launched with plain `<<<>>>` (no PDL attribute), and nothing that launches it changed, so the PDL launch order is unchanged.

**Fallbacks:**
- If the csl2/C1 build fails, `state["c1"]` is None and the route falls back to K1, exactly as on the board.
- Verify (q_len > 1) never routes to C1 (`_c1_ok` requires q_len == 1).

## 3. Numerics (PASS)

**Indexing.**
- Row `h&7` holds hi and row `(h&7)+8` holds lo. The byte column is `(h>>3)*64 + 8*(tid&7)`.
- 128 threads x 2 x 8 B = 2048 B, which writes every byte of `qs` exactly once.
- m16n8k32 accumulator layout: c[0..1] is row g and c[2..3] is row g+8.
  - `c0` (k-steps 0-1, bytes 0-63, kv head 0) gives `c0[0]+c0[2]` = hi + lo of q head g.
  - `c1` (k-steps 2-3, kv head 1) gives q head 8+g.
- `s[nt][0..3]` keeps the board's meaning (head g / 8+g, tokens 2t/2t+1), so the softmax and PV code is untouched.
- hi and lo sit in separate A rows, so each is its own dot product in the MMA's accumulator, added in FP32 afterwards. lo is never absorbed into a large hi partial sum.

**Range.**
- C1's q RMSNorm has no weight. sum(x²) = 64·ss/(ss+64·eps) ≤ 64, so |x_i| ≤ 8.
- RoPE rotates pairs, so |component| ≤ the pair norm ≤ 8.
- So |32q| ≤ 256 < 448, plus at most a few ulp from rsqrtf/sincosf.
- Neither hi nor lo can saturate.

**Exhaustive bit-level test (/tmp/rev_c1q/qsplit_exhaustive.py).** It runs the kernel's exact device code (the `__nv_fp8_e4m3` ctor, `f4_to_e4m3x4`, and the fp32 subtract) on sm_120. It covers every fp32 v = 32q with |v| ≤ 272, both signs: 2,265,972,738 values, including ±0, the e4m3 subnormal range and ties.

| property | violations |
|---|---|
| hi byte from `f4_to_e4m3x4` != ctor byte used for lo | 0 |
| `lo = v - hi` not exact (Sterbenz) | 0 |
| err(hi+lo) > err(hi) | 0 |
| err(hi+lo) > err(board e4m3(q)) | 0 (element-wise never worse than E4M3) |
| hi or lo saturated / non-finite | 0 / 0 |

- Max relative error for |32q| ≥ 1 is **1.89e-3 (2^-9.05)**, against 5.9e-2 for E4M3.
- Max absolute error is 1.6e-2 in q units, against 0.5.
- Small values are also handled better than the board: e4m3(q) flushes |q| < 2^-10 to 0, while hi/lo keeps them.
- Queries are therefore strictly finer than E4M3, the FP8 KV path is unchanged (new_kv8 and dec_issue untouched), and the key ranges and masks are unchanged.

**Scale.**
- `sc = sm_log2·ksc/32` exactly undoes the ×32, because a power of two is exact.
- m, l and lse stay in the same scaled-log2 units as on the board.

**Fold.**
- `fmaxf(S.m, max(s)·sc)` equals `max(s·sc)` exactly, because RN multiplication by sc > 0 is monotone.
- `ex2(fmaf(s, sc, -mu))` differs from `ex2(fl(s·sc) - mu)` only by the single rounding, at most about 1 ulp in the exponent argument. At the row max the argument is the tiny rounding residual, so p ≈ 1 and then rounds to f16.
- Masked entries: `fmaf(-inf, sc>0, -mu)` = -inf, so p = 0. This is the same as the board.
- If all entries are masked, mu = 0 and the result is the same as the board.

## 4. Early K/V prologue: no hazard (PASS)

- The ST-1 cp.async groups write only `sm + warp*WARP_B` (stage slots in [0, NW·WARP_B)).
- `qs`, `nk`, `nv` and `sflag` start at NW·WARP_B, so the regions are disjoint.
- Nothing in smem is read before the loop's `cp_wait<ST-2>` and `__syncwarp`.
- The commit-group count is unchanged: the prologue still always commits ST-1 groups, and `cp_commit` sits outside the `if`.
- The prologue still comes after the `s_id >= nsp` early return.
- The warp merge, which reuses `sm`, is still behind `cp_wait<0>()` + `__syncthreads()`.
- The cp.async source rows are cache rows below seq. The new row at cache_loc that split 0 stores is a different row and is attended from smem.

**Sanitizers** (dec_kernel only, 4 shapes x 4 configs covering ST 2/3/4, page 1/16/64, sliding/full, kv 1/64; /tmp/rev_c1q/san_c1.py):

| check | clean | positive control (mutant) |
|---|---|---|
| racecheck | 0 hazards | `nosync` (drop the `__syncthreads` before the aq loads): 524,660 errors. `nowait` (drop the main-loop `cp_wait`): "RAW hazard (invalid memcpy_async synchronization)", which proves racecheck tracks cp.async. |
| synccheck | 0 errors | `divbar`: "Barrier error detected. Divergent thread(s)". |
| memcheck | 0 errors | `oob` (lo store +256 KB): "Invalid __shared__ write of size 8". |

**Registers and spills** (nvcc 13.4 `-Xptxas -v` on `_C1_CU`):

| arch | dec_kernel<4,ST> regs, o10f → o10h | spills |
|---|---|---|
| sm_90 | 164/163/162 → 167/160/163 | 0 |
| sm_120 | 167/154/154 → 190/163/154 | 0 |

At 128 threads this does not change occupancy.

## 5. Judge-like replays (PASS)

Method (/tmp/rev_c1q/dl_stress.py):
- `prepare()` of the cz file.
- `kernel_fn` is captured once into a CUDA graph.
- Each replay copies in a fresh seed's inputs, flushes 256 MB of L2, replays, then runs `reference.check_implementation` on the replay output.
- Each replay also records the KEEP stat: the largest ref margin (biased − 9th) of a dropped local top-8 expert.

**Sweep:** 28 shapes x 20 replays = 560, 0 bad.
- T = 1/8/16/32/33/64/128/256 full (c4K agentic) and sliding (c20K agentic).
- Scored-like c80K soft: B1, B16 and B32 full, B16 sliding.
- B32 c2K and B33 c2K full.
- kv_scale 1/64 at page 16/64.
- B8 c30K mixed.
- B1 c10 and c31, B7 c100 mixed.
- KEEP max was 0.0029. Routes were c1, sl and sl2 as the local plans pick.

**Routing-tolerance near-misses.** These are the 7 short-context full shapes of the agent's study (B32 c2K, also at kv 1/64; B33 c2K; B33 c20K mixed; B32 c5K mixed; B16 c20K mixed soft; B1 c3K). The same seeds went through the board and the candidate, in two independent seed ranges (seed0 820000 x 300/shape and 3300000 x 1000/shape) = 9,100 inputs per file.

| file | inputs | KEEP > 0.015 | > 0.02 | > 0.03 | check FAILs | max KEEP stat |
|---|---|---|---|---|---|---|
| board o10f_cz | 9,100 | 41 | 7 | 0 | **1** | 0.0257 |
| **o10h_cz** | 9,100 | **0** | **0** | **0** | **0** | **0.0035** |

- The board's one FAIL is at B32 c2K full, page 1, seed range 3300000: "routing: 5 of this GPU's experts touched where the reference touches 9". That is the distinct-expert slack, a second routing sub-check that the same E4M3 noise trips. o10h passes the same input.
- This reproduces the agent's claim that near-misses drop to 0, on my own seeds, and shows the board's tail is real locally.

## 6. Prepare budget (PASS)

The budget and admission code is byte-identical to o10f, which my o10f review modelled at 228.7 / 246.2 / 274.1 s worst case at x1.00 / 1.15 / 1.30 with late failures.

In G-5 (slow node):
- csl2 (C1 + SL2) built in 46.0 s, inside its 45.5·1.35 estimate. Its admission line reads "late failure + c1 alone -> 252.9 <= 290".
- The plain prepare finished at 189.0 s.
- cz was admitted at 189.0 s (predicted 230.3 ≤ 250) and the whole prepare finished at 210.7 s, which is the judge's prepare_s.

The C1 source change adds no build. Its compile time is within the noise of the board's C1 (G-3 fast node 37.0 s).

## Issues

| # | sev | where | finding | fix |
|---|---|---|---|---|
| n1 | NIT (upstream) | cand_o10h_cz_frozen.py:4711, 5133-5136 | The no-saturation argument relies on C1's weightless q RMSNorm (\|q\| ≤ 8). A model with q-norm weights above ~1.75 would silently saturate hi at 448 (satfinite) and lose precision. Not reachable here. | For upstreaming: add a comment or assert tying `Q_SPLIT_SCALE` to the norm, or derive it from the weight max. |
| n2 | NIT | 4876-4877, 4903 | The masked path now relies on sc > 0 and finite: -inf·0 would give NaN. That needs k_scale ≤ 0, which is already invalid, since the k quant divides by it. | None. |
