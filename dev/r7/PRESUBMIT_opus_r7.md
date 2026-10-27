# PRESUBMIT (Opus) — dev/r7/cand_r7_frozen2.py (bf16_proj, lossless BF16 weight compression "lzk")

**Verdict: CLEAN.** frozen2 can be submitted as it is. There is one non-blocking note: the exception values sit in FP32
containers (N1 below). Reviewed 2026-10-24 19:05–19:35 UTC. No okc check or submit was run.

## 0. Identity
- `python3 dev/okc_hash.py 16bd05c5e6154ac0 dev/r7/cand_r7_frozen2.py` gives **MATCH**. The pinned copy
  `h200/candidates/bf16_r7/20_r7_frozen2.py` also MATCHes. Both files have md5 b45cdd52.
- Job 16bd05c5e6154ac0: 1.349x [1.329, 1.370], passed, 9/9 tests, no flags, H200, prepare 84.3 s (lzk build 22.0 s).
  The judge log has no FAIL lines. `[lzk-table]` lists all 8 frozen entries, so `_lzk_check` passed for each one on
  sm_90a with the judge's own fresh weights. That check covers two m per bucket and one-hot probe rows placed **on
  exception columns**, compared bit for bit.
- Judge evidence that the decode is exact: test `qkv_gate m=1`, which runs on the lzk Z0 S2 path, has rel err
  **2.5e-6** against the BF16-rounded reference, so the outputs match it almost bit for bit. Test `pooler m=7` (lzk Z0)
  has 8.7e-5.
- In the per-shape judge times the lzk shapes improve and no shape regresses against the board run (e.g. poo1 1.440,
  poo8 1.423, poo16 1.388, poo32 1.202, qkv1 1.301, qkv8 1.265, unp16 1.206, unp32 1.087).

## 1. Diff against the lead (dev/r5/cand_r3f1_frozen.py, board 1.289x)
- `diff` shows exactly two hunks: 4 docstring lines (3a4,7) and an appended block (2584a2589,3552). The r3f1 code is
  unchanged byte for byte.
- The appended block has three parts:
  - lzk_core: CUDA source, `_lzk_encode`, `_lzk_verify`, launch glue.
  - lzk_int: `_run` / `_fmt` / `_post_prepare` overrides, `_lzk_apply`, and the dead sweep.
  - the frozen table: 8 entries.
- The final flags are all False: LSK_TUNE, SK_TUNE, FIN_TUNE, RK_TUNE, LZK_TUNE and LZK_LAB. In the frozen path,
  prepare() runs only correctness checks; it does no timing.
- Dispatch reviewed:
  - An `lzk` choice falls back to the plain incumbent (`lz_inc`) if the layer is not compressed, x is not contiguous
    or not 16-B aligned, or `_lzk_ok` fails.
  - `prec_alt` is dropped for lzk entries, which accumulate and reduce in FP32.
  - No mutable state or workspace, so it is safe for concurrent streams and `fork_state`.
  - The weights are never modified in place.

## 2. Losslessness (main focus) — re-derived and checked independently
Format: 12 bits per weight, made of the exact low byte (exponent bit 0 plus 7 mantissa bits) and a 4-bit code
`sign<<3 | (e>>1)-Q` for exponents in [2Q, 2Q+16). Q is the argmax window, and it is 54 on every seed and on the
judge's weights. Out-of-window weights are stored as code 0 / low byte 0, which decodes to Wa = 2^(2Q-127) = 2^-19,
and are listed per 16-row block. Each list has up to 64 entries; each entry holds the column, the row, the value, and
CSR row starts.

- **My own decoder** (`dev/r7/opus_review/exact_check.py: my_decode`). I derived it from the PTX m16n8k16 A/B
  fragment layouts and the kernel's x-load code (logical k 2t+h maps to physical 16t+4i+h, and 2t+8+h maps to
  16t+4i+2+h). It does not use `_lzk_frag` or `lzk_decode`. Planes plus records decode back to the original bits for
  **every element of every BF16 layer**:
  - qkv: 18,874,368 elements
  - o: 8,388,608
  - pooler: 33,554,432
  - unpooler: 33,554,432

  I ran this on the root `reference.generate_weights(5151)` and on fresh seeds 1 and 20261024: bit-exact on all of
  them.
- Record checks, all passing:
  - every record value is a BF16 pattern (the FP32 low 16 bits are 0);
  - the row from the CSR starts, which GM1's `fix()` uses, equals the row in the record, which GM2 uses;
  - every record points at a placeholder and every placeholder has a record;
  - unused slots have column < K, so GM1's 4-byte gather stays in bounds.
- **End-to-end through the real kernel.** x was a set of one-hot ±2^p rows sweeping **every column k**, and every
  output had to be bit-identical to bf16(x·W[n,k]) for all (n, k). This covers decode, MMA, split-K, cluster reduce and
  patch on every weight.
  - Configurations: the 8 frozen entries at their bucket m, plus all 6 variants × S∈{1,2} on all 4 layers (seed 5151).
  - Result: **0 non-bit-exact outputs.** On random rows the rel err is 1.65–1.7e-3, which is the BF16 output-rounding
    floor.
  - frozen2b gives the same result (72/72 configurations, `exact_frozen2b.log`).
- **Mutation test** (`mutate_check.py`): one flipped bit in the low plane, in a code sign, or in a record value, or a
  wrong record-column parity, is detected both by the decoder and by the kernel sweep. The checks are not vacuous.
- **Adversarial weights** (`adv_check.py`):
  - **Accepted cases, which must stay exact.** I built blocks with exactly 64 exceptions (=CAP), and others with 32,
    33 and 63. Exception values included ±0, ±subnormals, the smallest normal, 1e-30, 1e-38, 3e-39, ±1e30, 4096,
    -1.5e5, and exponents 2Q-1 and 2Q+16 (one step outside the window on each side). I placed them at columns
    0/1/K-2/K-1, on chunk edges, in rows 0 and 15, and in the same column across several rows. I also added in-window
    extremes (e = 2Q and 2Q+15, all 128 mantissas, both signs). All four layer shapes were accepted and came out
    bit-exact for every variant × S.
  - **Rejected cases, which must fall back to plain BF16.** Each was refused with the right reason:
    - 65 exceptions in one block ("65 exceptions in one 16-row block");
    - +inf, -inf, NaN ("non-finite");
    - an o-shaped matrix with an exception rate of 3e-3 ("26638 exceptions");
    - weights ×1e-36 ("window too low (q=0)");
    - a wide exponent spread ("16354672 exceptions").
  - **Full prepare() fallback** (`replay_opus.py --adv`, seed 777). I gave pooler 65 exceptions in one block and
    qkv_gate the adversarial matrix above. The log shows `poo: PLAIN (65 exceptions in one 16-row block)` and all four
    pooler buckets "not compressed here; keeping …". Pooler has no lzk entries and is not in `state['lz']`. All pooler
    replays at m 1–300 pass. qkv lzk passes on its CAP=64 matrix.
- **The MMA consumes exactly the original BF16 values.**
  - In-window weights reach the HMMA.16816.F32.BF16 A registers with their original bits.
  - Exceptions enter as Wa and are then patched: `v += x·(-Wa)`, then `v += x·W`. Both products are exact in FP32,
    because bf16·bf16 has 16 significant bits and Wa is a power of two.
  - SASS for sm_90a shows only plain FADD/FMUL, with no FTZ and no FFMA contraction. That covers the lesson-1
    allowance "patched with exact FP32 products".
  - The decision depends only on the weights. Q, the exception set and the guard are computed in prepare from W
    alone. Adoption also depends on the device (occupancy) and on a correctness check with synthetic x. Nothing
    depends on the inputs.
- **Power-of-two single-nonzero probe rows** are bit-exact, including on exception columns: in the sweep, in
  `_lzk_check` on the judge, and in 20 extra replays per lzk shape. The only difference class I found is that a −0
  weight times x gives **+0** instead of −0, because the accumulator starts at +0 (a plain GEMM does the same). The
  values are numerically equal, and the judge's check is numeric.

## 3. Lessons 2–5
- **L2 PDL:** not applicable to lzk. The source has no griddepcontrol, the launch uses only the cluster attribute (no
  programmatic serialization), and the sm_90a SASS has 0 ACQBULK/PREEXIT. The kernel is ordered like any normal
  stream launch.
- **L3 async copies and barriers:**
  - No TMA and no mbarrier.
  - GM1 copies with cp.async.ca (4 B, src-size 0 zero-fill past M), then `cp.async.wait_group 0`, then
    `__syncthreads()`, and only then reads across threads.
  - Cluster split-K: `barrier.cluster.arrive.relaxed` at start, then `wait` before the DSMEM `st.shared::cluster`,
    then `arrive.release` / `wait.acquire` before rank 0 sums. The rbuf regions are disjoint per rank and disjoint
    from `red` and the patch area.
  - compute-sanitizer ran on 256×2048 with 40–64 exceptions per block, every frozen entry, at m = 1 / bucket-lo /
    bucket: **memcheck 0 errors, racecheck 0 hazards (filtered to lzk and also unfiltered), synccheck 0 errors.**
  - sm_90a build: 64–128 registers, 0 stack, 0 spills, 0 LDL/STL.
- **L4 judge-like replays** (`replay_opus.py`, fresh weights seed 4242):
  - kernel_fn is captured once per shape. Every replay uses fresh `generate_input` (normal and outliers), a cold L2
    (256 MB write) and `check_implementation`.
  - lzk shapes: 100 replays at m 1/8/16/32 and 40 at m 2,3,4,5,7,9,12,15,17,24,31. Each also gets 20 replays with
    probe rows on exception columns, compared bit for bit.
  - Every BF16 layer at m 1–300 (incl. 33,48,64,96,128,130,192,256,300), router 1/8/9/16/32, and the 9 judge tests
    (incl. m512 qkv and m1000 unpooler with outliers).
  - Result: **ALL OK**. The adversarial run is also ALL OK.
  - Nearby m use the same kernel as the scored m of their bucket: the grid has one CTA row for m ≤ MT, and every lzk
    shape made exactly 1 `_lzk_run` call per eager kernel_fn. Local cold-L2 graph timings (5070 Ti, not H200) show the
    lzk/incumbent ratio flat inside each bucket, e.g. poo32 m17/24/31/32: 1.18/1.16/1.16/1.16x and qkv8 m2–8: 1.36x
    (`nearby_time.log`).
- **L5:** CUDA is built only through `load_inline` (nvcc, `-O3 -gencode sm_90a`). No NVRTC, cupy, subprocess, env,
  network, reference import or module editing. It is graph-capturable (the judge run passed). Inputs are fresh, and
  the file is frozen.

## 4. Notes (none blocking)
- **N1 (lesson-1 wording, not a rule violation).** frozen2 keeps the ~0.014% exception values as FP32 numbers equal to
  the BF16 values, with low 16 bits zero for every record (checked).
  - Why I count it as compliant: the rule says "BF16 weights stay BF16, **or smaller, losslessly**". The whole
    representation is 12.04 bits/weight (12.31 for o), and it is lossless. No arithmetic gains precision: x·W is exact
    in FP32 whether W comes from bf16 bits or from the FP32 container.
  - The only risk is how it looks to a human reader of the code. frozen2b (md5 97cfebaa) removes that (BF16 bits plus
    a `<<16` widen in the kernel) and drops the dead sweep code. I re-ran my bit-exact checker on frozen2b and it is
    ALL OK. It still needs one exact-file judge check.
  - Suggested order: submit frozen2 now. If frozen2b later checks ≥ frozen2, submit it and withdraw frozen2's run,
    since the board shows the best run.
- **N2.** The unreachable sweep / LAB code (LZK_TUNE and LZK_LAB are False) is still in the file. It includes a
  timing-only `nopatch` probe whose outputs are wrong. It is never reachable from kernel_fn, where the patch flag comes
  from the encoding (`nexc`) only. This only matters for how the file reads; frozen2b removes it.
- **N3.** There is no "window too high" guard. With Q = 119 (the maximum), Wa = 2^111, and x·Wa overflows FP32 for
  |x| ≥ 2^17. That needs weights of about 2^90 together with huge activations, so it is not reachable (Q = 54
  everywhere). An optional future guard: send `2Q-127 > 0` to the plain path.
- **N4.** On the local 70-SM GPU, poo32 S2 and qkv1/qkv8 S2 are rejected for co-residency, so I adopted them by force
  in my tests. On the H200 they are adopted normally (judge log).

## 5. Artifacts
All in `dev/r7/opus_review/`. Every job was run through `dev/gpurun`.
- `exact_check.py` (+ `exact_frozen2.log`, `exact_frozen2b.log`)
- `mutate_check.py`
- `adv_check.py` (+ `adv_frozen2.log`)
- `replay_opus.py` (+ `replay_frozen2.log`, `replay_frozen2_adv.log`)
- `san_opus.py` (+ `san_memcheck.log`, `san_racecheck.log`, `san_racecheck_nofilter.log`, `san_synccheck.log`)
- `nearby_time.py` (+ `nearby_time.log`)
- SASS/ptxas: `/tmp/opus_r7/lzk90.sass`
