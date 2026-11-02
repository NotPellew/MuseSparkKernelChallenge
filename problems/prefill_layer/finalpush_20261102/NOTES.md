# Prefill final push: hard2b_c (compliant board file) and attribution vs keell pf

Written 2026-11-02 ~12:50 UTC (after `date -u`). Builder: Opus 5.5 prefill sub-agent. No okc, git, box, installs or child
agents were used. Every number is labelled MEASURED (with its file) or CLAIMED (with its basis).

## Deliverables (all in this directory)

| file | md5 | what |
|---|---|---|
| `cand_hard2b_c.py` | `485b9d33965834a298e871590239a27d` | **candidate 1**: hard2b made compliant (NP-C1..C8). First line `# okc: problem=muse_prefill_layer`. |
| `cand_hard2b_c64.py` | `df1cc615e87fa5d05625d81b31eb3159` | **candidate 2 (optional)**: c + NP-C9 (P.V MMA N = 64 instead of 72: drops the now-dead ones-row columns). |
| `make_hard2b_c.py` | | generator: pinned input hard2b md5 `ee8a93c7…`, 49 assertion-guarded exact replacements, each tagged NP-C*. |
| `make_hard2b_c64.py` | | generator: pinned input c md5 `485b9d33…`, 9 tagged replacements. |
| `cand_hard2b_c.diff` | | full diff board file → c (394 lines). |
| `preflight_c.log`, `cand_hard2b_c.preflight.json` | | compile-only preflight c vs board file (nvcc 13.0.88, sm_90a). |
| `preflight_c64.log`, `cand_hard2b_c64.preflight.json` | | compile-only preflight c64 vs c. |
| `local_test_c.py`, `local_test_c.json/.log`, `local_test_c64.json/.log` | | local sm_120 correctness (see below). |
| `attribution.py`, `attribution.json` | | task 1: per-stage split of the two judge profiles. |
| `claimed_estimate.txt` | | CLAIMED per-shape µs for c (basis below). |

Reproduce from the repository root:
```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python problems/prefill_layer/finalpush_20261102/make_hard2b_c.py
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python problems/prefill_layer/finalpush_20261102/make_hard2b_c64.py
python3 -I problems/prefill_layer/finalpush_20261102/attribution.py
```

## 1. Attribution: hard2b (board, judge run 7ea4a2e9) vs keell pf (check 0c79d0f4)

MEASURED: the judge's per-kernel GPU times (`problems/prefill_layer/rebase/profiles/cand_vj_hard2b.7ea4a2e9681a419c.json`,
`problems/prefill_layer/pubbase_20261102/keell/profiles/cand_keell_pf.0c79d0f404f24842.json`), split into stages by
`attribution.py`. µs, H = hard2b, K = keell pf. The judge lists only the top 12 kernels per shape; "unlisted" = total −
listed (it holds small kernels such as keell's qk_prep / norm-gate / attention prep). Caveats: (1) a kernel launched with
PDL or on the side stream counts its wait, so stage sums exceed the replay time (hard2b B1 full 753: `attn_combine2`
348.6 µs is almost all waiting on the 348.4 µs forward; use "GPU busy"); (2) the two runs were on different judge GPUs:
SGLang's own time was 0.5..8 % higher in the hard2b run (e.g. 1136 vs 1052 µs at B1 sliding 753), so small deltas are
within cross-run noise.

| shape (weight) | attention H / K | qkv+o+pooler+unpooler GEMMs H / K | router GEMM+reduce+top8 H / K | MoE experts H / K | MoE gather+combine H / K | boundaries H / K | qk_prep H / K | unlisted rows H / K | GPU busy H / K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 ctx80K slid q753 (46) | 38 / 32 | 190 / 190 | 22 / 12 | 295 / 351 | 20 / 21 | 39 / 46 | 0 / 0 | 6 / 17 | 596 / 669 |
| B1 ctx80K full q753 (16) | 709* / 426 | 202 / 187 | 79 / 77 | 286 / 263 | 19 / 18 | 40 / 44 | 0 / 0 | 10 / 20 | 917 / 964 |
| B4 ctx80K slid q753 (46) | 63 / 62 | 718 / 710 | 45 / 45 | 762 / 869 | 54 / 52 | 152 / 156 | 6 / 0 | 7 / 16 | 1808 / 1910 |
| B4 ctx80K full q753 (16) | 1403 / 1629 | 720 / 702 | 130 / 50 | 744 / 822 | 51 / 51 | 150 / 154 | 0 / 0 | 8 / 16 | 3108 / 3424 |
| B1 ctx0K full q16384 (16) | 834 / 902 | 3750 / 3812 | 259 / 238 | 3756 / 4045 | 268 / 259 | 741 / 823 | 22 / 0 | 9 / 53 | 9638 / 9982 |
| B1 ctx32K slid q16384 (138) | 304 / 304 | 3881 / 3804 | 242 / 238 | 3659 / 4181 | 259 / 260 | 741 / 823 | 24 / 0 | 11 / 54 | 8968 / 9514 |
| B1 ctx32K full q16384 (16) | 3805 / 4501 | 3879 / 3716 | 241 / 258 | 3799 / 3991 | 268 / 261 | 741 / 828 | 23 / 0 | 17 / 53 | 12611 / 13608 |
| B1 ctx65K full q16384 (16) | 6714 / 8068 | 3879 / 3823 | 240 / 240 | 3836 / 3924 | 266 / 256 | 738 / 827 | 22 / 0 | 18 / 52 | 15552 / 17190 |

\* includes the overlapping `attn_combine2` wait; the forward kernel is 348.4 µs.

Where the time goes:
- **Attention** decides the full-attention shapes. Own attention (hard2b forward) is faster than FA3 by 7.5 % (16K
  ctx0: 834 vs 902), 15 % (16K ctx32K), 17 % (16K ctx64K), 14–17 % (B4 753 full: 1358 forward + 45 prep vs 1629) and
  ~18 % at B1 753 full (348 µs forward vs FA3 419 + 7 µs). On sliding windows both are equal (304 / 304 at 16K; 63 / 62
  at B4 753).
- **Dense GEMMs** (cuBLAS nvjet): equal within cross-run noise (keell −4.2 % .. +1.7 %). They run at 77–86 % of the
  989 TFLOP/s peak at 16K (CALCULATED from the FLOPs), so there is little room here.
- **MoE experts: keell is slower on 7 of 8 shapes**, by +2 % to +19 % (+56 µs at B1 753 sliding, +106 µs at B4 753
  sliding, +522 µs at 16K sliding). It is 8 % faster only at B1 753 full (263 vs 286 µs). keell carries:
  - NP-PORT-1, a full `fence.proxy.async` in every weight-ring release (the same fence cost hard1 5.25 % of the whole layer, `dev/kb/prefill_layer.md:11`);
  - per-element BF16 gate/up round trips;
  - exact SiLU;
  - fused kernel `<1>` also at T = 753, where hard2b uses `<0>`.
- **Boundaries: keell is slower on every shape**, by +3..+18 % (+82..+89 µs at 16K). It does per-element BF16 round
  trips, and its MODE-1 boundary runs at 128 threads where hard2b uses 512.
- Router, gather/combine: equal within noise. hard2b's B4 full router row (130 µs) includes a side-stream wait.
- Sum of the non-attention stages (GEMMs + router + MoE + glue + boundaries + qk_prep), keell − hard2b, in µs:
  - +54 (B1 753 sliding, w46), −37 (B1 753 full, w16), +95 (B4 753 sliding, w46), −16 (B4 753 full, w16);
  - +381 (16K ctx0 full), +500 (16K sliding, w138), +103 (16K ctx32K full), +89 (16K ctx64K full).

**Answer to "is keell's non-attention code faster than hard2b's?": No.** It is slower on the shapes that carry the score:
the sliding shapes hold weights 46 + 46 + 138, and the 16K sliding shape alone is +500 µs (+5.7 %). It is about equal
(−0.6 .. −0.9 %, within cross-run noise) on the two weight-16 full-753 shapes.
- Part of keell's MoE / boundary cost is its compliance work (NP-PORT-1..4). hard2b_c now pays most of the same
  precision costs (NP-C3..C7), but with paired conversions and without NP-PORT-1's ring fence; see §2 for why that
  fence is not needed here.
- **Task 3 (hybrid: keell non-attention + hard2b_c attention) is therefore not built.** By this table it would be
  slower than hard2b_c on the heavily weighted shapes (worse MoE and boundaries, the same GEMMs and attention). That
  is CLAIMED until a check shows otherwise.

## 2. Changes in hard2b_c (each tagged in the code)

- **NP-C1: FP32 softmax denominator (brief 2a).** `AttnState` gains `lA, lB`: each thread's FP32 sum of its 32 keys
  per row, taken from the FP32 exponentials before `pack_e4m3x4` rounds them. The update is
  `l = fmaf(l, sc, tile_sum)`, with the same online-max factor `sc` that O gets.
  - Variant 8 (`attn_step`): the sum runs after the exp loop.
  - Variant 43 (`softmax_core_rr`, delayed P.V): the sum runs after both exp loops, outside the MUFU turn, before packing. O's rescale for the same `sc` happens in `rescale_o` after P.V(t−1), so O and l carry the same factors.
  - Masked keys are `-inf`, so `exp2 = 0`.
  - The epilogue quad-reduces l (`shfl_xor` 1, 2: the 4 lanes of a quad hold disjoint key columns of the same two rows) and uses it for O/l and for the split partials.
  - The N72 ones-row columns (o[32..35]) are still computed in c, but nothing reads them. `softmax_core` (not instantiated by 8/43) was given the same sum.
- **NP-C2: only variants 8 / 43 can run.**
  - `ATTN_VARIANTS = {8, 43}` (removed 0, 1, 9, 16, 24: 1/9 used the polynomial exp).
  - A `static_assert` in `attn_fwd_kernel` admits only (NWG 3, EXPMODE 0, no OVL/PIPE2/HALF/PIPE2H/PIPE3, PIPE == RRS).
  - Dependent `static_assert`s sit in `attn_step` / `softmax_core` / `softmax_core_rr` (EXPMODE 0) and in the half-tile, PIPE2, PIPE3 and stream-K kernels (never).
  - `#error` fires if ATTN_LATEMAX or ATTN_BISECT is set.
  - Host side: only the two launches and their `cudaFuncSetAttribute`, plus a `TORCH_CHECK` on (variant, nsplit 1..16), and an assert that `ATTN_SK` is all 0.
  - The prepare race fallback can now only pick 8, 43 or FA3.
- **NP-C3: SiLU** = `x / (1.f + expf(-x))`, which replaces `tanh.approx` (brief 2b).
- **NP-C4..C8: BF16 boundaries** (brief 2c), ported from the reviewed keell pf NP-PORT-2..6:
  - NP-C4: `bf16(1 + w)` in `g1p4` and the Triton loads.
  - NP-C5: GEMM1 gate/up BF16 before SiLU·up, in all three epilogues.
  - NP-C6: Q/K prep BF16 after the norm, after RoPE and after scaling, in CUDA and the Triton twin.
  - NP-C7: the post-norm branch and the post-FFN scaled input are BF16, in boundary modes 0/1/2, the dead `boundary2_kernel` and the Triton twins.
  - NP-C8: the completed O/l is BF16 before the output RMS, in the single-split epilogue, `attn_combine2`, `attn_combine`, the in-kernel merge, and `_attention`'s FA3 output.
  - All CUDA round trips use `bf16_rne2`: one `cvt.rn.bf16x2.f32` per two values. SASS confirms 0 `F2F.BF16` in every kernel.
- Unchanged: launch order, streams, PDL, every async copy / mbarrier / fence (MEMBAR and FENCE counts identical, preflight), weight-ring release (hard2b's no-fence, consume-before-arrive ring, judged hazard-free in the 10-28 WAR triage, `dev/kb/infra.md:249`), MoE layout and kernels' tiling, cuBLASLt pins, split counts.
  → No async / mbarrier / split-K / launch-order change, so the 2,000-replay soak rule is not triggered. The soak is still required before a submit if Yannic reads it differently.
- **c64 (NP-C9)**: P.V is `m64n64k32` (SASS: 20 + 4 `QGMMA.64x64x32`, was 64x72x32). The asm fences and rescales cover o[0..31] only, and o[32..35] are dead. The V^T stage keeps its 72-row layout; an N = 64 descriptor reads its first 8 row groups.

## 3. Precision statement (conservative reading), hard2b_c and c64

| item | status | evidence |
|---|---|---|
| Softmax denominator | FP32, from the pre-E4M3 exponentials, online-rescaled with O (NP-C1); the FP8-P (N72 column 64) value is never read | source; preflight: only variants 8/43 exist in SASS |
| Partials (split-KV) | FP32 O, m, l workspace (unchanged) | `ws` float, merge kernels read float |
| QK | FP32 accumulation, `QGMMA.64x128x32.F32.E4M3.E4M3` (unchanged) | SASS |
| exp path | FP32 `exp2f` (`MUFU.EX2`, 98 / 560 static, same as board) on every score and rescale; no f16x2 exp (`MUFU.EX2.F16` 0), no polynomial (EXPMODE 0 enforced) | SASS + static_asserts |
| Q precision | E4M3 (FA3's), not coarser (unchanged) | qk_prep |
| P precision | E4M3 into the P.V MMA, as FA3 FP8 | unchanged |
| Every key | causal / window masking only; all tiles from the window start (sliding) or 0 (full) to the last key are visited (unchanged) | source; local checks vs FP32 reference incl. window 2048, page 64 |
| SiLU | x / (1 + expf(−x)) (`--use_fast_math`: ex2.approx + div.full, ~2 ulp; no tanh.approx: `MUFU.TANH` 0) | SASS |
| SGLang BF16 boundaries | qkv out, normalized/RoPE'd/scaled Q/K/V, attention O, norm·gate out, o-proj out, post-norm branches, h, (1+w) weights, pooler out, expert input, GEMM1 gate/up, SiLU·up, GEMM2 out, combine out, unpooler out, f·(1+w), hidden: all BF16; router logits and residual stream FP32 | NP-C4..C8 + unchanged code |
| One MoE layout | `_repack(w13)`, `_repack(w2)` once each (unchanged) | prepare |
| N2 / N2b | no norm statistic before an all-reduce point; no T ≤ 8 zero-column work | source |

Notes for the reviewer:
- **Why the old FP8-P denominator was numerically harmless here (CLAIMED, consistent with the MEASURED local data).** The attention output goes straight into a per-head RMSNorm, so any per-row scale of O/l cancels, apart from eps 1e-5 and the new BF16 rounding. Local errors vs the FP32 reference: c 0.0110–0.0143 vs board 0.0110–0.0142. The fix is about the method, as FA3 computes it, not about accuracy.
- **Not ported: keell's NP-PORT-7 (T ≤ 8: FP32 router + sliced unpooler).** This file has no T ≤ 8 path; neither did the board file. Prefill tests and scored shapes have T ≥ 200, so it is unreachable on this problem. A T ≤ 8 call would not follow SGLang's contract.
- **Open question, not applied (same as keell pf's reviewed standard).** SGLang's `MuseSpark1xRMSNorm` (F.rms_norm) may round x·r to BF16 before the weight multiply, in the pre-expert norm inside `moe_gather`. Keeping FP32 there is higher precision than SGLang, never lower.

## 4. CLAIMED µs per shape (c)

Basis:
- MEASURED: hard2b's two judge draws per shape (7ea4a2e9, 4ebcc126, mean) and the stage times from profile 7ea4a2e9.
- CLAIMED cost ranges per changed stage:
  - attention forward +1..+8 %: +64 FADD/thread/tile on the FMA pipe in a MUFU-bound loop; static instructions +7 % (v8) and +14 % (v43);
  - MoE experts +0.5..+4 %: the GEMM1 epilogue only; SiLU goes from 1 MUFU (tanh) to 2 (EX2 + RCP), plus the paired BF16 round trips;
  - boundaries +0..+6 %: memory-bound kernels, +17..31 % static instructions, all paired;
  - gather/combine +0..+2 %;
  - qk_prep +0..5 µs.

| shape | weight | hard2b mean µs (MEASURED) | c CLAIMED µs |
|---|---:|---:|---:|
| B1 ctx80000 sliding q753 | 46 | 587.1 | 588.7 .. 608.2 |
| B1 ctx80000 full q753 | 16 | 917.8 | 922.7 .. 964.9 |
| B4 ctx80000 sliding q753 | 46 | 1810.8 | 1815.2 .. 1861.5 |
| B4 ctx80000 full q753 | 16 | 3136.9 | 3154.2 .. 3290.3 |
| B1 ctx0 full q16384 | 16 | 9505.0 | 9532.1 .. 9776.8 |
| B1 ctx32768 sliding q16384 | 138 | 9001.4 | 9022.8 .. 9226.8 |
| B1 ctx32768 full q16384 | 16 | 12559.1 | 12616.1 .. 13070.3 |
| B1 ctx65536 full q16384 | 16 | 15617.1 | 15703.4 .. 16362.2 |

CLAIMED score: **c 1.742 .. 1.798**.
- MEASURED comparison points: hard2b mean 1.8047 (draws 1.8086 / 1.8007; recomputed from the per-shape means 1.8046); keell pf 1.6252.
- **The submit gate 1.8588 (GATES.md) is not expected to be met.** The gate compares against the non-compliant board row's mean; whether a compliant row that is slower than hard2b should replace it is Yannic's call.
- CLAIMED for c64: at or below c, by 0..3 % of the attention forward time on full-attention shapes (up to ~200 µs at 16K ctx64K). Its MMA N extent drops 6 % and it frees 4 registers per thread, but the loop is MUFU-bound, so the gain may be zero.

## 5. Local evidence (MEASURED)

- **Preflight c vs board** (`preflight_c.log`, nvcc 13.0.88 sm_90a, 22.3 s, jobs 1): all builds compile; 0 spills in every kernel.
  - Raw verdict **WARN (exit 2)**, by design, not a PASS. 8 `SETMAXREG disappeared` flags for the deliberately removed attention variants. 13 instruction-growth flags: qk_prep +20 %, boundary +17..31 %, `moe_gemm_kernel<true>` / `moe_gemm_persistent<true>` +36..37 %, `moe_fused_persistent<0/1>` +16 / +19 %, dead `boundary2_kernel` +34 %.
  - No MEMBAR / FENCE count change; no new LDS-after-arrive (lda/war identical).
  - Attention: v8 1742 → 1867 instr, v43 4507 → 5157, both 0 spill, setmaxnreg 160/24 unchanged, QGMMA shapes and counts unchanged.
- **Preflight c64 vs c** (`preflight_c64.log`): **PASS** (v8 1867 → 1861, v43 5157 → 5141, 0 spills).
- **SASS counts** (dumped by preflight, then deleted, 63 MB):
  - `F2F.BF16` 0 in every hot kernel (all BF16 conversions are paired `F2FP.BF16`);
  - `MUFU.TANH` 0 (board: 120 / 208 / 208 in `moe_fused_persistent<0>`, `<1>`, `moe_gemm_kernel<true>`);
  - `MUFU.EX2` + `MUFU.RCP` 120 + 122 and 208 + 210 in the fused kernels;
  - no `MUFU.EX2.F16`.
- **Local sm_120 correctness** (`local_test_c.py`, RTX 5070 Ti, `.venv-judge` torch 2.14 cu130; the TU is built as compute_89 → sm_120 so the files' own sm_80 emulation paths run: emulated FP8 MMAs, the real softmax / denominator / epilogue / merge code; 3 attention stages for 99 KB smem):
  - The file's own `_validate_attn([8, 43])` against the FP32 reference: worst 0.0135, both kept.
  - 9 shapes × v8/v43 × splits 1/2/3 (incl. window 2048, page 64, B3 L200, L1999 page 64, L4096) vs the FP32 reference: c rel L2 0.0110–0.0143, worst row 0.0198, no NaN/Inf. The board kernel on the same inputs: 0.0110–0.0142. c64 is identical to c in every case.
  - Boundaries vs a torch reference with NP-C4/C7: stream rel 4.3e-8 / 6.0e-8; hidden rel 1.4e-5 / 2.8e-5 (31 / 39 BF16 ties of 2.1 M). The recompute path (modes 1+2) is bit-identical to mode 0.
  - qk_prep (CUDA and Triton) vs a torch reference with NP-C6, 4 rope/scale combos: 0 mismatches except 1 K byte of 38,400 (CUDA FMA contraction). CUDA vs Triton: the same 1 byte.
  - Not runnable here: MoE kernels (163 KB smem path), the sm_90 wgmma/TMA paths, FA3, the full layer, graphs, timing.
- `local_test_c.py` gained its `--cand=` option (and a per-candidate JSON name) after the c run; the test logic is
  unchanged, and MD5SUMS lists the current version.
- Ledger: 3 preflight invocations (c, c with SASS dump, c64), 3 local test runs (one build failure: compute_80 cannot assemble the unguarded e4m3 cvt in qk_prep, fixed by compute_89), all under `dev/gpurun`, MAX_JOBS=1, `OKC_SKIP_STALE_LOCK_CLEANUP=1`, MemAvailable ≥ 18.8 GB checked before each run, one job at a time.

## 6. For the judge check (T3)

- The check log must show `ATTN own kernel validation (worst rel err): {8: …, 43: …} -> [8, 43]`. That is the H200 prepare-time check of the real sm_90 path against FA3 (threshold 0.03). Fewer variants means the file fell back to FA3, and the timing would then not test NP-C1.
  - For c64 this line is also the only sm_90 check of the N = 64 descriptor read.
- The profile should show `okc_attn::attn_fwd_kernel<3, 0, false, …>` and no `flash::` kernels.
- Suggested order: c first (it is the minimal compliant file). c64 only if Yannic wants the A/B, which costs one more check.
- Not tested anywhere yet: the H200 numerics of NP-C5 (MoE epilogue), the full layer, graphs. The first judge check is the first full-layer run.
