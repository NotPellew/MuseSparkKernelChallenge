# PRESUBMIT (Opus): dev/cz7/cand_cz7_f3.py (bf16_proj, lossless 12-bit BF16 weights, "lskc")

**Verdict: CLEAN.** The file can be submitted as it is. I found nothing blocking. Three non-blocking notes are in section 5.
I did not read Kimi's review. I did not run okc check or okc submit, and I did not modify the candidate.
Every local job ran through `dev/gpurun` on the RTX 5070 Ti (sm_120a) with CUDA 13.4.

## 0. Identity
- `dev/okc_hash.py 346fc3eba6b64ebb dev/cz7/cand_cz7_f3.py` → **MATCH** (status done). The file's md5 is 342c4588.
- Judge check 346fc3eba6b64ebb: 1.336x [1.315, 1.356], 9/9 tests, prepare 54.5 s.
  - The judge log line `[cz-table]` lists all 8 frozen entries. So on the H200, with the judge's own weights, every entry
    passed the on-device `_lskc_check`: random rows, probe rows, and bit-exact probes on exception columns.
  - Judge exception rates with Q=54: qkv 0.0133 %, pooler 0.0138 %, unpooler 0.0099 %.

## 1. Diff against the board file (dev/r5/cand_r3f1_frozen.py, md5 47529d92)
- Lines 1–2585 are byte-identical to the board file. The diff is a single appended hunk (2586–3404):
  - `lskc.py`: CUDA source, packer, exception lists, dispatch, check/apply, and the dead sweep.
  - The F3 tail: `LSKC_TUNE = False` and the 8-entry `LSKC_TABLE`.
- The appended `_LSK_SRC` / `_lsk_build` replace the plain lsk module with one combined module (`okc_lskc`).
  - I diffed the plain path (`COMP=false`) of the new source against the old lsk source. It is unchanged; one
    `__syncthreads()` moved below the COMP-only smem stores, still before every cross-thread read.
  - Plain lsk entries (o1, router L10/L12) and the router HILO variants use the same kernels as before.
  - Router replays at m 1–64 pass.
- Frozen:
  - The final values of LSK_TUNE, SK_TUNE, FIN_TUNE, RK_TUNE and LSKC_TUNE are all False.
  - I wrapped `_graph_time` and counted its calls during `prepare()` on fresh weights: **0**.
  - prepare only packs and runs correctness checks. Adoption depends only on the weights, the device (occupancy), and
    synthetic x.
- CUDA is built only through `load_inline` (nvcc `-O3 -gencode sm_90a`). The file has:
  - no NVRTC, cupy, subprocess, env, network, reference import, or module editing;
  - no host sync on the kernel_fn path. The only branches are on shape, config, contiguity and 16-B alignment.
- No PDL in lskc:
  - The launch sets only the cluster attribute. Neither the source nor the sm_90a SASS contains griddepcontrol, ACQBULK
    or PREEXIT.
  - The PDL in the base (router rk / tmap) is unchanged and was covered by the r5 review.

## 2. Losslessness: independent decoder (`opus_review/common.py`, `exact_cz7.py`, log `exact_cz7.log`)
**Decoder.** I wrote my own decoder. It does not use `_lskc_decode_mirror` or `_lsk_pack`. I derived it from:
- the PTX m16n8k16 A-fragment layout: row = g + 8·((e>>1)&1), col = 2t + (e&1) + 8·(e>>2);
- the kernel's x loads, which give physical k = 64c + 16t + 4i + 2·(e>>2) + (e&1);
- `dec8`: low byte at plane `i>>1`, byte 8·(i&1)+e; code nibble at byte 4i+(e&3), nibble e>>2;
  high byte = sign<<7 | (code&7)+Q;
- the epilogue: group = tile·S + rank; entries [off[nl], off[nl+1]) apply to row tile·BN + nl;
  word = col<<16 | BF16 bits; effective value = decoded − Wa + W.

**Results:**
- **Every element of all 4 BF16 layers decodes to its original bits.** Seeds: 5151 (the repo generator), 1, and the
  fresh seed 20261024.
  - qkv: 18.9 M elements. o: 8.4 M. pooler: 33.6 M. unpooler: 33.6 M.
  - Tested on 12 (row tile, K split) geometries per layer: bn 16/32/64 × S 1/2/3/4/8. That is 144 layer×geometry×seed
    cases, all exact, with 0 mismatches.
  - Q = 54 everywhere.
- **List sanity** holds for every case:
  - no position is listed twice;
  - every listed position decodes to the Wa placeholder;
  - every entry lies inside its CTA's K range (rank);
  - offsets are monotone, and the count equals the number of out-of-window weights.
- **Storage:**
  - Exception words are int32 `col<<16 | the weight's own BF16 bits` (4 B per entry). My decoder pulls the value out
    with `& 0xFFFF`, and it is bit-exact.
  - The kernel widens it to FP32 only in registers, via `<< 16`.
  - In the state, `lc` holds only `planes` (uint8), `rows`/`cols` (int64 indices), `vals` (bfloat16), and int32 lists.
  - No FP32 copy of any BF16 weight exists anywhere in `state`. The only FP32 tensors are the router's own weights and
    the workspaces.
  - Total size: **12.01–12.33 bits/weight**, i.e. 0.751–0.771 of BF16, for every layer and geometry. The frozen
    geometries are at most 12.03.
- **End to end through the real kernel (identity sweeps):**
  - Each x row is one-hot ±2^p (p = 3..7), sweeping **every column k**. Every output must be bit-identical to
    bf16(x·W[n,k]) for every (n, k).
  - Configurations: the 8 frozen entries at their own variant/S/evict, plus o with C100 S1 and C104 S2. Seeds 5151 and
    20261024.
  - Result: **0 non-bit-exact outputs.** The only differences are signed zeros: 0–3 per layer, from exact-zero weights,
    where x·(−0) or −x·(+0) gives +0. These are numerically equal, and the judge compares numerically. cuBLAS does the
    same.
  - Random rows: rel err 1.1–1.7e-3, which is the BF16 output-rounding floor.
  - `check_implementation` passes at the bucket m and at the bucket's smallest m.
- **The MMA consumes the original BF16 bits.** sm_90a SASS of the 5 frozen instantiations (var 132/102/138/108/104):
  - `dec8` is PRMT, and its output feeds `HMMA.16816.F32.BF16` directly, with no conversion;
  - the patch is a fixed-order pair of plain `FFMA` (x·(−Wa), then x·W), with no `.FTZ`;
  - the output is `F2FP.BF16.F32.PACK_AB` (round to nearest).
  - ptxas: 62–119 registers, **0 spills** on every frozen variant. The only spills are in unused variants (107: 80 B;
    130/133: 8 B).

## 3. Adversarial weights (`adv_cz7.py`, log `adv_cz7.log`): ALL OK
**Accepted cases, which must stay exact.** For each frozen geometry I built a matrix with one (tile, rank) group of
**exactly 256 exceptions** (= LSKC_CAP_MAX) and checked it with my decoder and an identity sweep through every frozen
variant that uses that geometry.
- The exceptions were:
  - ±0 and ±subnormals (min and max);
  - the min normal, 1e-30 and 2^-40;
  - exponents 2Q−1 and 2Q+16, one step outside the window on each side;
  - 4096, −1.5e5, ±1e30 and ±BF16-max.
- Placement: one row with 120 exceptions, adjacent columns, K-split and chunk edges, and columns 0 and K−1.
- The same matrices also held the in-window extremes (e = 2Q and 2Q+15, all 128 mantissas, both signs) and ±Wa as
  genuine weights.
- Result: decode exact; identity **0 bad**.
- Random x matches cuBLAS error (1.3–1.9e-3). Overflow next to ±BF16-max weights happens in both (non-finite counts:
  lskc ≈ cuBLAS).

**Other accepted cases:**
- 0.61 % exceptions, with the rate guard lifted. All 8 frozen configurations plus 67 variant×S sweeps came out
  bit-exact. Var 115 cannot launch on this die because of smem; prepare would never pick it.
- High and low Q: weights ×2^60 give Q=84 (Wa=2^41); weights ×2^-100 give Q=4 (Wa=2^-119). Both are exact.
- K = 32768 (the maximum), with an exception at col 32767: exact.

**Rejected cases.** Each returned None, so that matrix or geometry stays plain BF16:
- +inf, −inf, NaN and sNaN ("non-finite");
- an exception rate of 1.2e-3;
- K = 32832;
- **257** exceptions in one group: that geometry gives None for all 5 frozen geometries.

## 4. Judge-like replays, sanitizers, nearby m
**Replays** (`replay_cz7.py`, log `replay_cz7.log`):
- Setup:
  - prepare ran on **fresh weights (seed 4242)**;
  - kernel_fn is captured **once** per shape;
  - every replay uses fresh `generate_input` (normal and outliers), a 256 MB read for cold L2, and `check_implementation`.
- Coverage: all 5 layers at **m 1, 2, 4, 8, 12, 16, 24, 32, 48, 64**, **100 replays each**, plus the 9 judge tests.
- All 8 frozen entries are adopted. The S>1 ones are adopted by bypassing only the lskc co-residency speed filter,
  because this die has 70 SMs; the H200 adopts them natively, per the judge log.
- Each lskc shape makes exactly 1 `_lskc_run` per call. Every lskc shape also gets 20 replays whose probe rows sit on
  **exception columns**, compared bit for bit.
- Result: **ALL OK**: 0 bad replays and 0 bad exception-column probes.

**Adversarial prepare** (`--adv`, seed 777, log `replay_cz7_adv.log`). Each layer did what it should:

| Layer | Adversarial change | prepare result |
|---|---|---|
| pooler | 2e-3 exception rate | plain on all 4 buckets, not in `lc` |
| qkv_gate | 260 exceptions in one (bn32, S4) group | qkv16 plain; qkv1/8 stay lskc with a heavy group |
| unpooler | 225 specials in one tile | unp16 stays lskc |

Replays at all m were **ALL OK**, including bit-exact exception-column probes on the specials.

**compute-sanitizer** (`san_cz7_opus.py`):
- What ran: every frozen entry at m = 1, bucket-lo and bucket, with caps up to 241, ±0, subnormals and huge values.
  Outputs are checked.
- Results:
  - memcheck: **0 errors**;
  - racecheck: **0 hazards**, both filtered to lsk_kernel and unfiltered;
  - synccheck: **0 errors**;
  - initcheck (unfiltered): **0 errors**. A kernel-filtered initcheck run reports false positives, because writes by
    uninstrumented torch kernels are not tracked.

**Nearby m timing** (`nearby_time_cz7.py`; local 5070 Ti, cold-L2 graph replay, indicative only):
- Within each lskc bucket F3 is flat. For example, pooler m 1–16 is 70.6 µs and qkv m 1–16 is 44.0–46.0 µs.
- F3 is never slower than the board file at any nearby m; on lskc shapes it is 10–23 µs faster.
- The nearby m use the same kernel as the scored m of their bucket.

## 5. Notes (none blocking)
- **N1, robustness (low).** There is no guard on Q's range.
  - When Q ≥ ~100 (weights near 2^80 and above), x·Wa can overflow FP32 for very large activations, and the patch would
    then produce inf − inf. At the low end, Q ≤ ~5 puts x·Wa near the subnormal range, where tensor-core subnormal
    handling could differ from the exact FFMA by about 1e-38.
  - Neither case is reachable with real BF16 weights (Q = 54 on every seed and on the judge).
  - Optional one-line hardening in `_lskc_pack`: return None ("window") unless −110 ≤ 2Q−127 ≤ 0.
- **N2, cosmetic.**
  - The comment "drop the exception sources" in `_post_prepare` is inaccurate: `lc` keeps `rows`/`cols` (int64) and
    `vals` (bf16), about 0.1 MB, which kernel_fn never uses. Only the unused geometries are dropped.
  - The dead in-prepare sweep (`_lskc_sweep`, `LSKC_TUNE = True`, later overridden to False by the tail) is still in the
    file. It is unreachable.
- **N3, scope.** The speedup depends on the weights' exponent concentration, as any lossless compression does.
  - With weights outside the guard (rate > 1e-3, more than 256 exceptions in a group, or non-finite), entries fall back
    to the board file's kernels. That is correct, but there is no gain.
  - This applies to held-out weights only if their distribution is much wider than N(0, 1/K). Correctness is never at
    risk.

## 6. Artifacts (dev/cz7/opus_review/)
- Scripts: `common.py` (loader and independent decoder), `exact_cz7.py`, `adv_cz7.py`, `replay_cz7.py`,
  `san_cz7_opus.py`, `nearby_time_cz7.py`.
- Logs: `exact_cz7.log`, `adv_cz7.log`, `replay_cz7.log`, `replay_cz7_adv.log`, `san_{memcheck,racecheck,racecheck_nofilter,synccheck,initcheck}.log`,
  `nearby_time_{f3,board}.log`, `ptxas_sm90a.txt`.
- SASS: `/tmp/opus_cz7/lskc90.sass`.
