# Pre-submit review: cand_o8a_frozen.py (check 84932a1581d742a4, 1.672x [1.647, 1.697])

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 20:48-21:10 UTC.
- **Board file:** cand_r4c_frozen.py (scored run ebcf905a373746ca, 1.632x). Earlier reviews: PRESUBMIT_opus_r4.md (Opus, r4b) and dev/research/kimi_presubmit_decode_r4c.md (Kimi, r4c). Both found it CLEAN.
- **Budget:** I spent no okc check or submit. I ran only read-only `okc status` and did not edit the candidate file.
- **Scratch files:** in /tmp/rev_o8/:
  - SASS dumps and CFG reports: sass/
  - stress, racecheck and memcheck logs: run/
  - scripts: ms_sass.py, race_drv.py, run_*.sh

## Verdict: CLEAN (no blocker, no major)

Submit it as is. There are 6 minor/info notes and none needs a fix or a check.

All five lessons hold on the exact file:

| lesson | evidence |
|---|---|
| 1 weights | Only BF16 / NVFP4-lossless / FP32-as-given storage. The dead mega/SSQ path is BF16 too. |
| 2 PDL | sm_90 SASS, the judge's own arch, CFG-checked over all 14 built MoE variants and both combines: no predecessor-output load before ACQBULK. |
| 3 cp.async / barriers | racecheck 0 hazards on the MoE kernels across 5 nearby shapes plus the 21 warm-plan runs. memcheck: 0 device errors. |
| 4 shapes / replays | 17 nearby and scored shapes x 100 judge-like replays: 0 bad in 1,700. This adds to the implementer's 950 replays. |
| 5 rules | Frozen. No timer in the timed path. Static checks: flagged [], rejected []. |

## Hash proof: MATCH
- `python3 dev/okc_hash.py 84932a1581d742a4 problems/decode_layer/cand_o8a_frozen.py` returned **MATCH** (status=done).
  - The pinned copy h200/candidates/decode_layer/round8/10_cand_o8a_frozen.py also returns MATCH, and `cmp` shows it is byte-identical.
  - File sha256: b9aa9bd9932ee94ab3f01e4b4af5740633bccd87dfd7955bad33909955774e71.
- The board file cand_r4c_frozen.py returns MATCH against its scored run ebcf905a373746ca, so the diff below is against what is on the board.
- Judge result of 84932a: 13/13 tests passed; checks flagged [] and rejected []; prepare_s 136.8 s.
  - Its `[plans]` line differs from the board run's line only at bucket 32 (`mk=82116503c3/81112521802c2`) and in `k1p=0` at 128/256.
  - Its log has no `[o8]`, `[tune*]` or `[plans_o8]` output and no `[warm]` fallback.

## What changed vs the board (diff read hunk by hunk, 1,032 diff lines)
1. **The MS (MoE) block only.** I extracted every named source string and every Triton kernel from both files. Of the 35 blocks, 33 are byte-identical; the other two are `_ms_CUDA_SRC` and `_ms_HOST_TMPL`. So lsk, SL, C1, the cluster boundaries and all the Triton glue are exactly the board's (reviewed CLEAN twice).
   - `_ms_CUDA_SRC` and `_ms_HOST_TMPL` equal the MoE board file problems/moe_w4a16/cand_r15_f1.py (= o8/ms_snapshot_r15.py, sha256 e673cf1f..., `cmp` equal; scored 4faa57f1 1.741x; Kimi pre-submit CLEAN) except for the 3 BF16-port hunks: `GemmArgs.nw` becomes `const __nv_bfloat16*`, the SSQ epilogue forms `1.f + bf16`, and host `mega()` gets a TORCH_CHECK on bf16.
   - The Python MS driver equals r15_f1's after the `_ms_` renaming, minus the 512/1024 table rows: the layer maps T > 256 to the 256 entry, as the board did.
2. **The layer.** MS_ALTS now holds the r14 "M" table, plus `_ms_extra_variants`, which compiles plan `mk1`/`mk2` tuples, and `_ms_setup`, which adds the XLD2 fallback3/generic K2.
3. **O8_PLANS** sets: k1pdl=1 at T1/8/16/32, k1pdl=0 at T128/256, and mk1 (8,2,1,1,65,0,3) / mk2 (8,1,1,1,25218,0,2) at bucket 32. This matches check 510767a5's `[plans_o8]` line.
4. **TUNE8 machinery.** TUNE8=False, so it is dead code, and O8_MS_EXTRA = TUNE8 = False.

**Kernels the judge builds** (the `_ms_setup` keep list, reproduced by running `_ms_setup` with the build stubbed; 14 variants, which matches `[ms] ... 14 variants`):

| T range | plan bucket | K1 | K2 | k1pdl |
|---|---|---|---|---|
| 1-2 | 1 | v4 (8,8,2,1,2049) | v9 (8,4,1,1,18945) | 1 |
| 3-8 | 8 | v3 (8,4,2,1,2049) | v10 (8,4,2,1,18945) | 1 |
| 9-16 | 16 | v3 | v10 (T ≤ 11) or v6 (8,2,2,1,18945) | 1 |
| 17-32 | 32 | v13 mk1 (8,2,1,1,65) | v12 mk2 (8,1,1,1,25218) | 1 |
| 33-64 | 64 | v0 (8,2,2,1,2049) | v6 | 1 |
| 65-1024 | 128, 256 | v1 (8,2,2,2,2049) | v7 (8,2,2,2,18945) | 0 |

- Plus fallback3 (v2/v8) and generic-scale (v5/v11). These are unreachable on the H200: smem fits at every bs up to 1024 (largest is v4 at 110.5 KB, by the host formula, against 227 KB) and sf_fast=True.
- The local race driver printed the same per-T mapping (it read `_plan_for` + `_ms_pick` + mk overrides). Locally every one of these variants fits in 99 KB, so no fallback ran there either.
- Decoded DSSE fields: no CPA ring, BK/PT TMA, IL/IL2, BO/BR, LH or PR probe in any built variant. XR=2 (a shared x ring through cp.async) appears in v0/1/3/4/6/7/9/10. U2 + PW appear in v12, and PW in every 18945 K2.

## Lesson 1 (weights)
- `st["norm_w"] = post_expert_norm.to(bfloat16)` keeps the weight as given. K3 reads it as BF16 and forms 1 + w in FP32.
- The dead mega/SSQ path is BF16 as well: `GemmArgs.nw` is `const __nv_bfloat16*`, and host `mega()` is guarded by a bf16 TORCH_CHECK. No `data_ptr<float>()` of any weight remains. The FP32 pointers left are topw, y, gsc (the FP32 global scales as given, x256), ssq and z.
- `_ms_repack` is unchanged: a lossless permutation of the NVFP4 codes and E4M3 scales. `_ms_il_copy`/`_ms_il2_copy` are never called, and `_ms_setup` asserts that no built variant is IL/IL2, so no extra weight copies are made.
- Everything else (lsk packs, cuBLAS-T copies, router hi/lo, FP32 alpha/beta) is byte-identical to the board, which was reviewed.

## Lesson 2 (PDL load order): sm_90 SASS, CFG reachability
- **Method.** /tmp/rev_o8/ms_sass.py builds the exact keep-list source with the candidate's nvcc flags (-O3 -std=c++20 --expt-relaxed-constexpr -lineinfo) for sm_90 (the judge log says `arch=sm_90`) and for sm_90a. sassan.py (CFG from BRA/EXIT; the `if (a.pdl)` skip edge removed) then lists every memory op reachable before ACQBULK. Reports: sass/cfg_sm90.txt and sass/cfg_sm90a.txt. The two archs agree.

| kernel | reachable before ACQBULK | predecessor output before the wait |
|---|---|---|
| K1, all 7 (v0-v5, v13; v13 = mk1, newly PDL-launched in-layer at T17-32) | 5 LDG.E.CONSTANT (ids; routing joined main before row_norm), 5 ATOMS.OR (smem routing) | **0**: x (row_norm output) only after the wait, as LDGSTS (cp.async.ca, XR2) or LDG.CONSTANT (XR0) |
| K2 PW variants (v6, v7, v9, v10, v12) | ids, smem atomics, 5 or 10 LDG.E.NA.128. nvdisasm line info maps every one to `ldg_w_pre` (line 97 of the generated source), i.e. W2 weights | **0**: inter only after the wait (LDGSTS in XR2, plain LDG in v12) |
| K2 fallback3 / generic (v8, v11) | ids, atomics, LDG.E.NA.128.CONSTANT = `ldg_w` (line 84), weights | **0** |
| moe_combine\<true\> | 16 LDG.E.CONSTANT (ids/topw) | **0**: y after the wait |

- No GLOBALTIMER, no TMA/mbarrier (SYNCS/UBLKCP) instruction.
- The only bulk ops are 20 UBLKPF.L2. These belong to the PL2 prefetch, whose `a.pfd` is 0 in every table entry and plan (`mkn=None`), so they never execute.
- The early `return` when a CTA has no task (`my_nt == 0`) comes before the wait, as in the board. If no token hits a local expert, K1 and K2 exit without waiting and the combine writes zero rows. Nothing downstream reads xm, so this is the same chain argument as PRESUBMIT_opus_r4.md.
- T128/256 launch K1 without the PDL attribute, with a.pdl = 0 (same flag, `gemm()` host code), so stream order applies.

## Lesson 3 (cp.async, barriers, sanitizers)
- **XR2 shared x ring** (v0/1/3/4/6/7/9/10): `cp_wait<0>` then `named_bar(1+ks, RBG*32)` before any read of the current slot. The refill goes into the slot read in the previous super-step, after that barrier.
  - Barrier ids 1..KS (≤ 8) never collide with 0 (`__syncthreads`) or 15 (PT, not built).
  - The host smem formula matches the kernel layout term by term (red, mask, tok, ids8, flags, fred, x ring KS*2*NT8*4 KB).
  - This is the same code the MoE review audited in SASS (Kimi: 8 XR2 kernels, 0 errors).
- **U2 register ring** (v12): the issue past the last super-step loads from the `a.wq/a.wsf` base, which is valid memory, and leaves the cursor alone. The ring is register-only, so there is no smem hazard.
- **compute-sanitizer, CUDA 13.4, RTX 5070 Ti, exact frozen file, eager kernel_fn + reference check** (run/race_moe.log, run/memcheck_moe.log):
  - Cases: B24 sliding (T24, M kernels), B5 q8 full (T40, v0/v6 with K1 PDL), B16 q8 sliding (T128, v1/v7 with K1 non-PDL), B1 full (T1), B33 q8 full (T264).
  - The `_warm_plans` runs in prepare (T1..T256 x 3 layers) also ran under the tool, so every in-layer variant ran.
  - **racecheck `kns=moe_`: 0 hazards (0 errors, 0 warnings).** All cases PASS.
  - **memcheck `kns=moe_`: 0 device errors.** The summary shows 2 errors, both host API errors from Triton's `loadBinary` (cuFuncSetAttribute, attribute 17). They fired while JIT-compiling the local-only (no-FA3) fallback attention for the B5 q8 case on first use: Triton runtime noise, not candidate code (info i5).
- The implementer's logs agree:
  - racecheck moe_gemm on o8c (same T ≤ 128 kernels; B1/B8/B16f/B32/B2q8): 0 hazards;
  - combine on o8a: 0 hazards;
  - memcheck moe_*: 0 errors.

## Lesson 4 (span/shape guards, judge-like replays)
- The MoE choice is keyed only by T bucket. `mk1`/`mk2` apply to all of T17-32, and smem-based fallback is shape-only. The attention span guards (AD/C1/SL 0.8-1.25x) are byte-identical to the board.
- **Judge-like stress** (r4/stress.py: kernel_fn captured once; every replay gets fresh inputs, a 256 MB flush and a reference check; 100 replays per shape; seed 913000): **17 shapes, 0 bad in 1,700** (run/stress.log).

| T | shape(s) | path covered |
|---|---|---|
| 24, 20, 24 | B3 q8 sliding; B20 full agentic (C1); B24 full p16 mixed | M kernels |
| 32 | B32 sliding 80K agentic soft (scored d32s) | M kernels |
| 40, 48, 64 | B5 q8 full; B48 sliding mixed; B8 q8 p16 | bucket 64: r15 T32 kernels, K1 PDL |
| 72, 128 | B9 q8 full kv 1/64; B16 q8 sliding 20K agentic | K1 non-PDL |
| 136, 200 | B17 q8 full; B25 q8 p64 | |
| 264 | B33 q8 sliding | T > 256 |
| 2, 12, 8, 1, 32 | B2 full; B12 p64; B1 q8 80K; B1 ctx10; B4 q8 outliers | |

- Routes covered: SL, C1 and the fallback attention.
- On the H200 the judge's own tests cover T24 (B3 q8), T32 (B4 q8 x2), T33 and T40 (B5 q8). Every timed call of the 12 scored shapes is reference-checked too.
- **Error margins vs the board** (judge test phase, max of error/bound): identical within seed noise. Examples: B1 ctx3000 full 0.507 vs 0.455; B33 full 0.477 vs 0.512; B1 80K full 0.439 vs 0.397; sliding 0.06-0.09 vs 0.06-0.12.

## Lesson 5 (rules, frozen)
- Frozen: all TUNE*, `_ms_TUNE`, O8_MS_EXTRA and R4_MS_EXTRA are False, and the judge log has no tuning output.
- MOE_TIM is compiled out (`a.tim = nullptr`, no GLOBALTIMER in SASS). `_ms_FEATURES` = PF/EVF/W2PF/XPF/FUSE = 0.
- kernel_fn has no sync, no host branch on input values and no output cache. load_inline is the only build path.
- Precision is unchanged: NVFP4 experts, BF16 activations/inter, FP32 y. There are no imports of reference, subprocess or network.

## Performance sanity (judge 84932a vs the board's scored run ebcf905a, µs, ratio)

| shape | board | o8a |
|---|---|---|
| d1 s | 85.9 (1.999) | 85.6 (2.010) |
| d1 f | 101.7 (1.797) | 99.0 (1.835) |
| d16 s | 160.9 (1.605) | **148.2 (1.747)** |
| d16 f | 241.7 (1.757) | 237.2 (1.843) |
| d32 s | 196.2 (1.286) | 194.3 (1.348) |
| d32 f | 369.2 (1.650) | 360.8 (1.697) |
| v1 s | 133.5 (1.949) | 126.8 (2.047) |
| v1 f | 155.9 (1.777) | 147.0 (1.859) |
| v16 s | 348.0 (1.514) | 349.9 (1.489) |
| v16 f | 483.5 (1.440) | 479.8 (1.444) |
| v32 s | 489.9 (1.471) | 495.5 (1.449) |
| v32 f | 757.1 (1.417) | 760.9 (1.407) |

- The gain is at T1-T32 (d16s +9%, v1 +5%, d16f/d32 +3-5%). At T128/T256 the result is flat within routing noise (info i4).
- The tune twin 510767a5 gave the same 1.672x.

## Notes (none blocks submission)
- **i1 info (cleanup):** dead code ships:
  - TUNE8 (`_o8_data`, `_ab8`, `_tune8`) and MS_ALTS T1/8/16 rows;
  - the r14/r15 IL/BK/PT/BO/BR templates (instantiated by no variant);
  - `_ms_il*_copy`;
  - the mega path.

  None of it is reachable. Strip it in a later freeze if convenient (same as m2 in the r4 review).
- **i2 info (pre-existing m4, now at T17-32 too):** K1 variants without the x ring read their PDL predecessor's output (xm) with `ld.global.nc` (`ldg_xx<0>`). This now includes mk1 = v13, which runs PDL-launched at T17-32.
  - SASS puts every such load after ACQBULK, and nothing reads xm before the wait, so no stale non-coherent line can exist.
  - Optional hardening: give gated K1 an XLD=2 flavor (`ld.global` + memory clobber), as K2 got in r15.
- **i3 info:** some combinations were never timed on the H200:
  - bucket 64 (T33-64) now runs the r15 T32 kernels with K1 PDL;
  - T > 256 runs the 256 entry with K1 non-PDL.

  Both are correct (judge tests T33/T40; local 100x replays at T40/48/64/264). Structurally they are the board's paths with newer MoE kernels, so they are not expected to be slower than the board on nearby shapes.
- **i4 info:** the in-prepare A/B said that K1 without PDL saves 0.3-2.6% at T128/256 (O8-1), but the judge shows no measurable T128/256 gain vs the board's scored run. This is routing-per-run noise, not a regression signal: the deltas are ±1.2%, inside the run CI.
- **i5 info:** the 2 memcheck "errors" are Triton host API returns (above), not device errors.
- **i6 info:** in the judge log, `[warm] T1 sliding kv0.5` and `T8 sliding kv1.0` are "inconclusive" (ids0.00 / 0.25), so the prepare self-check could not compare outputs there. The cause is that routing near-ties differ with the run's router weights. Inconclusive rows depend on the run, not the code: board-lineage runs show them too (r4b e284fd06: 1 row, f1b 3b1b9218: 1, final_v2 ad39fa0a: 1), while the two r4c runs had none. It does not affect correctness: the judge tests and every timed call pass the reference.
- mk2 (v12) has an 8 B stack frame and the T128/256 variants 16 B. This is a perf observation only, the same as in the MoE board file.
