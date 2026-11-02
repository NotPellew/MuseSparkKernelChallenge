# attention_decode final push (2026-11-02): portable hard3

Owner: Opus 5.5 attention engineer (sub-agent). Started 11:39 UTC (`date -u`). No okc, git, box or child agents were used.
Labels: **MEASURED** (source named), **CLAIMED** (basis named), **MODELED** (a calculation from named inputs).

## Candidates

| file | md5 | sha256 (prefix) | what | status |
|---|---|---|---|---|
| `cand_hard3_p.py` | `3c4fdc5ad30fb83d3f01d82902059f77` | `a0508c5694b4447bbf18` | hard3 + exactly the SGLang BF16 boundaries (F3-F7) | the exact port (reference arm); expected slower than hard3, do not submit |
| `cand_hard3_pf.py` | `65c461b3e9946a845ab79a3afce69fc8` | `8e25bdecbed75f6a6752` | hard3_p with the same rounding values, issued as cheaper code (PF1-PF4) | **candidate for a judge check** |

Generators (each asserts its base md5 and does exact-once string replacements, then refuses to overwrite):
`make_hard3_p.py` (md5 `90f75ddf…`, base hard3 `8c222e43`) and `make_hard3_pf.py` (md5 `25288586…`, base hard3_p `3c4fdc5a`).
Both files keep hard3's Apache-2.0 header and vjeux attribution and add a NotPellew change block (lines 3-16).
Neither has `prepare()`, like hard3.

## What changed

### hard3_p = hard3 (board row, `8c222e43`) + BF16 boundaries
- F3: Q (both q passes) and new K are rounded to BF16 (RN-even) after the RMS norm, before RoPE.
- F4: the completed Q / new K (rotated or not) are rounded to BF16 before the FP8 / f16 cast.
- F5: the new K / V writer rounds `x * (1/scale)` to BF16 before the E4M3 cast.
- F7: `_fallback` (no scored or test shape reaches it) gets the same order, with `qk_scale_factor` moved into the
  softmax scale.
- F3-F5 and F7 are byte-for-byte the CUDA / fallback edits of `bf16_boundary_v2/board.py`. MEASURED by
  `diff board.py cand_hard3_p.py`: the only other differences are the header, F6 and `_build` (board.py disables it).
- F6: `pr8()` rounds the normalized attention output O to BF16 before rmsnorm * sigmoid(gate). This matches keell
  p's F6 and decode stack10r2 B2. All 5 output-writing sites (CUDA lines 1729, 1889, 4127, 4183, 4303) go through
  pr8. MEASURED by grep: 5 `p.out` stores, 5 pr8 sites.
- New load_inline name `okc_attn_v298h3p`.

### hard3_pf = hard3_p, same values, cheaper instructions
- PF1: the RN-even FP32 -> BF16 -> FP32 round trips are issued in pairs. `__floats2bfloat162_rn` is one
  `cvt.rn.bf16x2.f32` (`F2FP.BF16.F32.PACK_AB`) per two values. It replaces one `cvt.rn.bf16.f32` per value, which
  ptxas lowers to `F2F.BF16.F32`, the single-value conversion that runs at the CUDA table's 16/clk/SM rate.
- PF2: the post-RoPE rounding (F4) runs only when RoPE ran. Without RoPE the value is already F3's BF16 result, and
  rounding a BF16 value again returns it unchanged.
- PF3: the K / V writer converts with `e4m3x4f` (2 x `cvt.rn.satfinite.e4m3x2.f32` per 4 values) instead of 4
  single `to_e4m3` calls. Per element it is the same conversion.
- PF4: the 5 pr8 output sites round in pairs (PF1). The rmsnorm sum keeps its order.
- New load_inline name `okc_attn_v298h3pf`.

## Why keell p's sliding shapes are slower than hard3 (task 1)

**Answer: almost entirely the BF16 rounding code, not keell's plan or kernel choices.**

Evidence:
- Judge raw medians (MEASURED; `runs_ns` in the profile JSONs, replay overhead included). Sources: keell p
  `544d88ce`; hard3 `2c036777` and `73302b07`; vjeux base `8b38dff9`; vj_hard `30027165`.
- **Every q_len-8 shape** is slower in keell p than in all four vjeux-family draws:

  | shape | keell p | four vjeux-family draws | keell p delta |
  |---|---|---|---|
  | v1s | 11.39 | 10.67-10.91 | +0.5-0.7 |
  | v16s | 16.00 | 15.42-15.84 | +0.2-0.6 |
  | v32s | 19.49 | 18.74-19.07 | +0.4-0.75 |
  | v1f | 18.98 | 18.08-18.46 | +0.5-0.9 |
  | v16f | 105.54 | 104.13-104.90 | +0.6-1.4 |
  | v32f | 189.01 | 187.02-188.51 | +0.5-2.0 |

- The q_len-1 shapes are inside the vjeux-family spread: d16s 12.22 vs 12.02-12.40, d32s 14.22 vs 14.08-14.32,
  d1f 14.94 vs 14.88-15.89, d16f 90.88 vs 90.56-91.78, d32f 170.14 vs 169.74-172.13. The exception is d1s:
  9.39 vs 9.15-9.39.
- keell's q_len-8 kernels equal hard3's apart from the BF16 edits. MEASURED, preflight static instruction counts:
  keell orig `<8,0,15>` 2163 vs hard3 2167. The [bulk] merge and the missing K2 fence are q_len-1-only (AUDIT_opus.md).
- Cause, MEASURED in SASS (nvcc 13.0.88, sm_90a; `receipts/preflight_*`, per-kernel counts `receipts/sass_opcounts.txt`; raw dumps regenerated 2026-11-02 14:01 UTC in `sass/`, same file hashes, see FIXES_pf2.md): hard3_p has **96-128
  static `F2F.BF16.F32` per kernel** (0 in hard3), one per rounded value.
- MODELED cost: at the CUDA table's 16 conversions/clk/SM, the q_len-8 sliding q pass adds 32 F2F per value-row-pass:
  - 256 threads, 2 passes of 16 values, two roundings each;
  - 2 warps per SMSP x 64 F2F x 8 clk = 1,024 clk, about 0.55 µs on the prologue;
  - this matches the measured +0.5 µs on v1s/v16s/v32s.
  - d1s (q_len 1: 8 values per thread, 1 warp per SMSP): about 48 F2F x 8 clk, about 0.2 µs. MEASURED +0.23.
- Conclusion: the q_len-8 prologue (q pass) sits on the critical path. Adding XU-pipe work to it shows up 1:1 in
  the judge time.
- **No per-shape hybrid.** keell p is not faster than the hard3 family on any shape beyond the draw spread (table
  above), so routing a shape to keell's kernels has no measured basis. Its [bulk] merge on d1f/d16s/d32s is neutral
  within noise.

## SASS (MEASURED, `receipts/sass_opcounts.txt` from `sass/p_vs_hard3/` and `sass/pf2_vs_pf/`; F2F / F2FP.BF16 per kernel, static)

| kernel | hard3 instr | hard3_p instr (F2F) | hard3_pf instr (F2F, F2FP.BF16) |
|---|---|---|---|
| `<1,0,13>` (d1s) | 2028 | 2125 (56) | 2034 (0, 36) |
| `<1,0,1>` (d16s/d32s) | 2664 | 2776 (56) | 2758 (0, 36) |
| `<1,0,11>` (d1f) | 2582 | 2672 (48) | 2645 (0, 28) |
| `<1,1,0>` (d16f/d32f) | 3414 | 3527 (56) | 3526 (0, 36) |
| `<8,0,15>` (v1s) | 2167 | 2351 (96) | 2353 (0, 52) |
| `<8,0,3>` (v16s/v32s) | 2651 | 2835 (96) | 2833 (0, 52) |
| `<8,0,11>` (v1f) | 2741 | 2925 (96) | 2926 (0, 52) |
| `<8,1,0>` (v16f/v32f) | 6409 | 6664 (128) | 6651 (0, 84) |

- Preflight: no spills, no stack, MBAR / FENCE / BAR counts unchanged, war 0, on all 20 kernels of both p and pf.
- `<1,0,13>` registers 102 -> 96; the others unchanged or +1..2, with no CTA/SM change.
- Preflight prints `VERDICT FAIL` only because the BASE file hard3 has no `prepare()` (`base FAIL entry: prepare is
  required`). The candidates' own static checks PASS. hard3 is the board row without prepare.
- The q_len-8 sliding prologue before the first wgmma (`<8,0,15>`): hard3 1,012 instructions; pf 1,182 (+64 IMAD,
  +73 PRMT, +40 F2FP: the bf16x2 unpacks); p has the same count as pf but with 32 F2F per pass on the 16/clk pipe.

## CLAIMED µs per shape

Basis: the judge-measured keell p deltas above (p carries the same BF16 code), and the SASS counts with the
F2F-vs-F2FP pipe model. Not measured on an H200.

| shape (weight) | hard3 judge mean of 2 (MEASURED) | hard3_p CLAIMED | hard3_pf CLAIMED |
|---|---|---|---|
| d1s (46) | 5.22 | 5.45-5.55 (keell p 5.57) | 5.22-5.30 |
| d1f (16) | 10.83 | 10.85-10.95 | 10.83-10.88 |
| d16s (46) | 8.19 | 8.2-8.3 | 8.19-8.25 |
| d16f (16) | 87.1 | 87.2-87.5 | 87.1-87.3 |
| d32s (46) | 9.98 | 10.0-10.1 | 9.98-10.05 |
| d32f (16) | 167.4 | 167.4-168 | 167.4-167.8 |
| v1s (46) | 6.85 | 7.3 (keell p 7.30) | 6.85-7.0 |
| v1f (16) | 14.27 | 14.8 (keell p 14.78) | 14.3-14.5 |
| v16s (46) | 11.48 | 12.1 (keell p 12.12) | 11.5-11.65 |
| v16f (16) | 100.1 | 101.8 (keell p 101.80) | 100.2-100.8 |
| v32s (46) | 14.82 | 15.1-15.4 | 14.8-15.0 |
| v32f (16) | 183.8 | 185.3 (keell p 185.28) | 183.9-184.6 |
| **speedup** | 2.5796 (draws 2.5645, 2.5948) | **~2.53** (keell p 2.5323) | **~2.56-2.58** |

- **The pf check tests the cause.** p and pf have the same static size on the q_len-8 kernels (2,351 vs 2,353 on
  `<8,0,15>`). They differ only in F2F (XU pipe) vs F2FP plus ALU unpacks. vjeux's comments say these once-per-launch
  prologues run from a cold instruction cache.
  - If pf's v1s / v16s / v32s land near hard3's: the XU-pipe explanation holds.
  - If they land near keell p's (7.30 / 12.12 / 15.09): the cost is code size or cold fetch, and the next step is
    shrinking the q pass code, not its pipe mix.
- hard3_pf is CLAIMED at about hard3's level, the cheapest portable form of the board row. It is **not** CLAIMED
  to clear the 2.6312 submit gate on its own.
- Remaining CLAIMED cost vs hard3: about +0.1 µs on the q_len-8 sliding prologue (+64 IMAD / +73 PRMT unpack issue
  at 2 warps per SMSP), if fully exposed.

## Correctness evidence

- **Exhaustive helper equivalence (MEASURED, local RTX 5070 Ti, `local_exact/exact_test.out`).** The device functions
  are cut verbatim from cand_hard3_pf.py (`make_exact_test.py`) and run over all 2^32 FP32 bit patterns:
  - T1: `qk_bf16_rn2` == per-element `qk_bf16_rn`, in both halves.
  - T2: BF16 rounding is idempotent on its own results.
  - T3: the `e4m3x4f` lanes == `to_e4m3` in all 4 positions.
  - T4: the paired F5 chain == hard3_p's per-element chain.
  - **0 mismatches on all four.**
  - This is the PTX `cvt` semantics on sm_120. PTX defines `cvt.rn` the same on sm_90, but sm_90 SASS was not executed.
- The whole-kernel bit identity p == pf follows by construction. Every rounded value gets the same operation on the
  same input. The arithmetic expressions around it (x*r, RoPE, x*sc, y*inv, the ss order) are unchanged.
  MEASURED on sm_120 for the sm_80 code paths: see the local end-to-end below.
- **Local end-to-end (sm_120, non-wgmma paths), `local_exact/local_e2e.py`.**
  - The test copies drop the guard, add the `q8s` member hard3's `!OKC_SM90` Smem lacks, and build
    `compute_89` PTX assembled to sm_120 SASS (`-gencode=arch=compute_89,code=sm_120`: `__CUDA_ARCH__` 890 keeps the
    sm_90 wgmma/TMA code out and has the e4m3 cvt; `-DOKC_SM90=0`). [Corrected 2026-11-02 14:08 UTC per Kimi/Sol:
    this line said compute_80 / JIT; compute_80 failed in ptxas (`cvt.f16x2.e4m3x2` needs sm_89) and JIT PTX was
    rejected by the 13.2 driver, so the run that produced the results below used compute_89.] They also turn
    off `major >= 9`, and run under `.venv-judge` (torch 2.14.1+cu130).
  - The judge's 16 tests plus the 12 scored shapes run through `reference.check_implementation`, for p and pf, plus
    a bitwise comparison of p vs pf output and new cache bytes.
  - Shapes: the judge's 16 tests and the 12 scored shapes, **q_len 1 only (14 shapes)**. The q_len-8 kernels on the
    `!OKC_SM90` path need more dynamic shared memory per block than the 5070 Ti's 99 KB: the launch returned
    "invalid argument" (`local_exact/local_e2e_run1.out`).
  - Per shape, `reference.check_implementation` runs on p, on p again (A/A) and on pf.
  - **Result (MEASURED, 12:13 UTC, `local_exact/local_e2e_result.txt`): 14/14 pass for all three runs.**
    - The new K/V cache bytes are bit-identical p == p2 == pf on all 14 (the K/V writer has no atomics).
    - The output is bit-identical p == pf on every shape where p repeats itself.
    - On the 4 shapes where p does not repeat itself (split-K `red.global.add` order), p vs pf stays within the A/A
      spread. Max |d|: b8 dp full A/A 2.0e-3 vs pf 9.5e-7; b16 full 3.1e-5 vs 0; b32 sliding 1.5e-8 vs 1.5e-8;
      b32 full 7.8e-3 vs 0.
    - Relative L2 errors are unchanged, 4.8e-3 to 7.9e-3 against the reference.
  - Coverage: the generic q pass (F3/F4, PF1/PF2), the K/V writer (F5, PF3) and the finalizes (F6, PF4), on the sm_80
    code paths. The QP16 / wgmma q_len-8 paths are sm_90-only and are not covered locally.

## Precision / portability statement (both files)

- Scores: FP32 accumulation (wgmma / mma `.f32` accumulators), unchanged from hard3.
- Exponent: the exact `ex2.approx.f32` path, unchanged. No f16 score sums, no piecewise exp, no FP16 partials.
- Q: FP8 E4M3 on the q_len-8 sm_90 path (FA3's choice), f16 on q_len 1 (finer). Never coarser than E4M3.
- Every key in the window or context is attended. The plan, split and launch tables are unchanged from hard3.
- SGLang BF16 boundaries are all present on every routed path, in the same order as SGLang's FusedQKNorm (norm ->
  BF16 -> RoPE -> BF16), its K/V scale (BF16 divide result -> FP8) and FA3's BF16 O before rms_norm_gate.
- The new K/V cache bytes are E4M3 satfinite of the BF16 scaled value, as SGLang stores them.
- No data-dependent dispatch. The routing is hard3's, by shape and config only.
- Async / mbarrier / split-K code is untouched relative to hard3: the edits are register arithmetic in the prologue,
  the K/V writer and the finalize. hard3's 2,000-replay soak (12/12) covered that code, but the soak rule binds the
  submitted md5, so a soak of the exact submitted file is still required before any submit.
- hard3 is NOT sanitizer-clean: synccheck job 0186 reported 6,080 "divergent thread(s) in block" at
  `attn_kernel<8,true,0>+0x153a0` (inherited, unchanged by pf). Classification and the next-session command:
  `FIXES_pf2.md` (C) and `synccheck/`.
- **Superseded for submission by `cand_hard3_pf2.py`** (`FIXES_pf2.md`): pf inherits hard3's flat-kernel MAXSEG
  truncation (Kimi B1), which loses keys for full layers with batch > 64.

## Speed (task 2): what was examined, and REVISIT

No sliding-chain change is shipped. None of the bounded levers below has a CLAIMED gain near the 2 % gate. Each would
need an H200 or judge measurement first.

- **R1: q_len-1 sliding residency (d16s, d32s).**
  - MEASURED (nvcc 13.0 compile probe, `local_exact/smem_probe.py`):
    - `sizeof(Smem<1,false>)` = 57,344 B, `alignof` 1,024; `sizeof(Smem<8,false>)` = 93,184; `sizeof(Smem<1,true>)` = 61,440.
    - With `sm_n` = sizeof + 1,024 and 1 KB reserved per CTA, an L=1 per-request CTA takes 59,392 B, so 3 CTAs/SM
      fit (4 x 59,392 > 233,472).
    - That is why the plan's `target = 2 * sms` gives d16s 16 splits x 2 tiles and d32s 8 splits x 4 tiles.
  - Lever: the 1,024-byte `alignas` on `kvq` / `q8s` serve only q_len-8 wgmma tiles. For `L == 1 && !F`, align them to
    128 and set the base alignment and `sm_n` slack to `alignof(Smem)`. Then 4 CTAs/SM fit, and `_TUNED` could run d16s
    at 32 splits (one tile each, the ONE kernel `<1,0,5>`) and d32s at 16 splits (two tiles).
  - **CLAIMED about 0; not built.** vjeux's own MEASURED note (hard3 `_plan` comment) argues against it:
    - b16 at 12 splits (3 tiles) vs 16 (2 tiles) moved only 9.4 -> 9.2 µs.
    - d32s (8 tiles per SM) vs d16s (4 tiles per SM) differ by 1.9 µs.
    - So b16/b32 sliding are bound by tiles per SM and fixed latency, not by the per-CTA tile chain. The b1 figure of
      about 1.2 µs per extra pipelined tile (KB job 0548) does not transfer.
    - 4 CTAs/SM keeps the tiles per SM unchanged, and doubles the `red.global.add` merge traffic.
  - Test only if a judge check is free: a pf variant with the alignment edit plus `_TUNED` (16,1,True,1) n_splits 32
    and (32,1,True,1) n_splits 16, reading the d16s / d32s rows.
- **R2: q_len-8 sliding split counts.** 2,055 window keys make 33 tiles, so v16s (8 splits) runs up to 5 tiles per CTA
  and v32s (4 splits) 9.
  - Every split count that lowers the per-CTA maximum puts 2 CTAs on some SMs.
  - vjeux's MEASURED sweep (`_TUNED` comment): b32 q8 at 5 splits +10.6 %, 6 +3.1 %, 3 +13 %. Not retried.
- **R4: per-request q_len-8 tile pipelining (v16s / v32s).** MODELED from the judge times above:
  - v32s carries 16.8 MB of K/V, about 4.8 µs at 3.5 TB/s, yet runs 14.5 µs with up to 9 tiles per CTA at one CTA
    per SM. So each q_len-8 tile costs about 1.1 µs of in-CTA latency (QK wgmma -> softmax -> e4m3 P / V^T -> PV).
  - d32s (q_len 1, same bytes) runs 9.8 µs, near bandwidth plus fixed cost.
  - Overlapping tile i's PV with tile i+1's QK inside the CTA (FA3-style) targets that latency. This differs from
    A-FQ8-PVD, which was tested on the producer-bound FLAT kernel.
  - CLAIMED about +0.5-1 % attention, if 20-30 % of the per-tile chain overlaps (v32s 2-3 µs, v16s 1-1.5 µs).
  - Large edit to the q_len-8 consumer loop. Needs H200 per-step stamps first.
- **R3: the d1s / v1s merge chain** (KB REVISIT 5 / 7). Not touched.
  - Merge-free, cluster and deeper-ring variants are measured losses (A-SP-B1, job 0548).
  - A new single-tile pipeline needs per-step H200 stamps first.
- **Full verify q8 (v16f / v32f).** No bounded idea. The loadpath lane MEASURED a 4.05 TB/s real-paged ceiling, and its
  alternatives all lost (KB A-LP-*).

The one finding that moves time: **the q_len-8 sliding prologue is on the critical path**. The F2F cost showed up
almost 1:1 in the judge times. Any future boundary or prologue work there must count XU-pipe instructions.

## Notes for the decode port (CLAIMED)

The decode attention BF16 repair (`bf16_boundary_v2/decode.patch`, ATT7 native and the `_qk_prep` Triton path) uses
the same per-element `qk_bf16_rn` in the native code. If the decode build lowers it to `F2F.BF16.F32` too, PF1/PF2
apply there unchanged. To verify: count `F2F.BF16` in the decode attention SASS.
