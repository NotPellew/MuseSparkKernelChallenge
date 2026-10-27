# PRE-SUBMIT REVIEW (Opus): cand_r10_frozen_fp.py (C1 hi/lo query split + early cp.async)

**Verdict: CLEAN.** There are no blockers and nothing to fix before submitting. One NIT is listed at the end; it is for upstreaming only.

- No checks were spent, nothing was submitted, and the file was not modified.
- Scripts are in /tmp/rev_c1q/ and logs in /tmp/rev_c1q/out/.
- Every GPU job ran through dev/gpurun on the local sm_120 card.
- Kimi's presubmit notes were not read.

The decode_layer twin review, problems/decode_layer/PRESUBMIT_opus_c1q.md, has the shared proofs: the exhaustive split test, the fold algebra and the mma layout.

## 1. Identity

- `dev/okc_hash.py 14b598ee5af748d9 cand_r10_frozen_fp.py` gives **MATCH** (muse_attention_decode, done).
- `o12/make_r10f.py cand_r10_frozen_e.py <out> --early` gives md5 ac1e5031, and `cmp` shows it is byte-identical to the frozen file.

## 2. Diff against the board file (cand_r10_frozen_e.py): only C1 plus its plumbing (PASS)

`diff` gives 76 lines:

- Docstring: lines 20-23.
- Everything else is inside `_C1_CU`:
  - kernel comment (421-424);
  - `Q_SPLIT_SCALE` (466);
  - `dec_tile`'s two accumulators and the score sums (644-658);
  - the moved cp.async prologue (1069-1076, removed at old 1097-1103);
  - the hi/lo query prep (1077-1095);
  - `sc` with the 1/32 factor (1119).
- `C1_QSPLIT = True` (1724): a module-level flag that nothing in the file reads.

Other points:
- The board's C1 already folded the scale into the exp2 FMA (`mx*sc`, `fmaf(s, sc, POFF - mu)`), so this file changes only the 1/32 factor in `sc`.
- `vf_kernel`, `ver_kernel` (verify, still E4M3 q as FA3 does), `c1_launch`, the routing table, the m1/m2 build and budget code, and every fallback are byte-identical.
- PDL usage is unchanged.
- `dec_kernel<4, ST, P8=false>` is the only instantiation. The P8 token permutation affects columns only; the hi/lo change affects rows only.

## 3. Numerics (PASS)

- The hi/lo code is identical to the decode twin. That twin's exhaustive device-code test covers all 2.27e9 fp32 values |32q| ≤ 272 with 0 violations:
  - lo is exact;
  - err(hi+lo) ≤ err(hi) ≤ err(e4m3(q)) element-wise;
  - no saturation or non-finite values;
  - max relative error 2^-9.05 for |32q| ≥ 1.
- |q| ≤ 8, because this C1 also uses a weightless RMSNorm (+ RoPE rotation), so |32q| ≤ 256 < 448.
- The FP8 KV path and the key range and masks are unchanged.

## 4. Early prologue: no hazard (PASS)

- The analysis is the same as for decode: the stage slots [0, NW·WARP_B) are disjoint from `qs`, `nk` and `nv`.
- The group count is unchanged, the prologue still comes after the early return, and the merge still sits behind `cp_wait<0>` + `__syncthreads`.

**Sanitizers** (dec_kernel only; B1 c3K, B4 c33 page 16, B3 c9K mixed page 64 kv 1/64, B2 c2.1K sliding x 4 configs covering ST 2/3/4). The clean runs used the m1 module built from the file's own source, and all 16 calls pass `check_implementation` under every tool.

| check | clean | positive control (mutant rebuilt as a fresh C1 module) |
|---|---|---|
| racecheck | 0 hazards | `nosync`: 462,140 errors. `nowait` (drop the main-loop `cp_wait`): "RAW hazard (invalid memcpy_async synchronization)". |
| synccheck | 0 errors | `divbar`: "Barrier error detected. Divergent thread(s)". |
| memcheck | 0 errors | `oob`: "Invalid __shared__ write of size 8". |

My first set of attention controls did not fire. The import-time m1 build had already filled `_C1["mod"]`, so those runs tested unmutated code. The driver now resets it, and the table shows the re-run.

**Registers and spills:**

| arch | regs, r10e → r10fp | spills |
|---|---|---|
| sm_90 | 157/156/157 → 164/164/164 | 0 |
| sm_120 | 164/156/148 → 158/168/167 | 0 |

## 5. Judge-like replays (PASS)

Method (/tmp/rev_c1q/ad_stress.py):
- Capture once per shape.
- Each replay copies in a fresh seed, flushes 256 MB of L2, replays, then runs `check_implementation`.
- Each replay records the margins m = err/tol and mrow = worst row/(5·tol).

**Sweep:** 39 shapes x 20 = 780 replays, **0 bad**.
- B1/2/4/8/16/32 full decode at ctx 500 / 3000 / 20K / 80K (page 1, agentic for B>1).
- kv_scale extremes: 1/256 (B16 c20K), 1/64 (B1 c500, B4 c3K page 16, B2 c9K, B8 c80K page 64 soft) and 4.0 (B32 c2K).
- Scored-like B16 and B32 c80K soft.
- B4 c80K mixed coherent.
- B3 c7K mixed.
- Sliding B1/B32 c3K and B16 c80K.
- B1 c1, B5 c33 page 16.

Results:
- C1 error is 3.7e-3 to 6.5e-3, against the reference's own E4M3-query error of 3.4e-2 to 9.1e-2.
- m max is ≤ 0.062, except B1 c1 at 0.13, where the 0.03 floor of the bound dominates.
- The local plans send B1 c80K full and the sliding shapes to sl; everything else above went to c1.

**Cap-tail claim, reproduced.** Same seeds through the board and the candidate (seed0 620000, 1,500 replays per shape):

| shape | board r10e m max (mrow) | **r10fp m max (mrow)** |
|---|---|---|
| B1 c500 full page 1 | 0.902 (0.597) | **0.065 (0.036)** |
| B1 c3K full | 0.901 (0.512) | **0.068 (0.045)** |
| B2 c2K full page 1 | 0.801 (0.635) | **0.059 (0.042)** |

- The board's C1 error equals the E4M3 reference's error exactly (mean 7.36e-2 vs 7.36e-2). That is why it can exceed the fixed 0.15 cap on rare inputs.
- The candidate sits at about 0.07 of the board's error, more than 10x below the bound.

## 6. Prepare (PASS)

- The build and budget code is unchanged from r10e (Opus review: worst case 245 s at +15% with late failures).
- AA-1 built m1 in 39.8 s and m2 in 31.2 s, with no "[prep] ... skipped".
- The C1 source change adds no build.

## Issues

| # | sev | where | finding | fix |
|---|---|---|---|---|
| n1 | NIT (upstream) | cand_r10_frozen_fp.py:466, 1086-1089 | The no-saturation argument relies on the weightless q RMSNorm (\|q\| ≤ 8). Not reachable here. | For upstreaming: add a comment or assert tying `Q_SPLIT_SCALE` to the norm. |
