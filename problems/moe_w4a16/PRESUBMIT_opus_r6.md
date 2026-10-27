# Pre-submit review: cand_r15_f1.py (check 6d87ac45ffac4ea3 = 1.746x [1.720, 1.772], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 17:44-18:08 UTC.
- **Board file:** cand_r14_fm.py (scored run bf19a46f12814788 = 1.711x [1.686, 1.737]; check 3c73ea2804d64be1 = 1.694x).
- **Budget:** no okc check or submit spent. Only read-only `okc status` calls were made.
- **Files:** the candidate was not edited. Scratch scripts and logs are in /tmp/presub_r15/ (mkkern.py, build.sh,
  sassan.py, sasscmp.py, jl.py, forced.py, race_forced.py, abtime.py, run_all.sh, k90.sass / k90a.sass / klab90.sass,
  an_90*.txt, *.log).

## Verdict: CLEAN. No blocker, no major issue, 5 minor findings (cosmetic or informational)

Submit `problems/moe_w4a16/cand_r15_f1.py` as is. The round6 pin `h200/candidates/moe_w4a16/round6/10_r15_f1.py` and
`r15/cand_r15_f1.py` are byte-identical to it, so either can be submitted.

## Hash proof
- `python3 dev/okc_hash.py 6d87ac45ffac4ea3 problems/moe_w4a16/cand_r15_f1.py` returned **MATCH** (status done). The
  same command on `h200/candidates/moe_w4a16/round6/10_r15_f1.py` also returned MATCH.
- File sha256: e673cf1f28f7...546ea058 (cand_r15_f1.py = r15/cand_r15_f1.py = round6/10_r15_f1.py). okc
  content_hash: 2d17436d2e4d...b1038a45fe2.
- Judge result: checks ok, flagged [] and rejected []. The log shows `fused path ok, self-test worst rel err
  5.04e-04`, with no `WARNING self-test failed` and no graph-capture fallback. Prepare took 52.1 s. All 16 variants
  are at or under their register cap with 0 stack (the RB2 kernels use 125-127 registers).
- The profile confirms the frozen table, so no bucket fell back:

| bucket | K1 | K2 |
|---|---|---|
| bs1 | <8,8,2,1,2049> | <8,4,1,1,18945,m3> |
| bs8 | <8,4,2,1,2049> | <8,4,2,1,18945> |
| bs16 | <8,4,2,1,2049> | <8,2,2,1,18945> |
| bs32 | <8,2,2,1,2049> | <8,2,2,1,18945> |
| bs128 / bs256 | <8,2,2,2,2049> | <8,2,2,2,18945> (unchanged) |

- Per shape against the board run (bf19a46f): bs1 2.232 -> 2.231, bs16 1.551 -> 1.655, bs32 1.369 -> 1.392, bs8
  1.655 -> 1.732, bs128 1.812 -> 1.787, bs256 1.767 -> 1.779. The gains sit on the changed buckets. The unchanged
  bs128/256 kernels moved within noise.
- Table R1 has three samples (1.754 / 1.736 / 1.746). All three are above all 8 samples of table M (1.694-1.711).

## Diff against the board file (500 diff lines, read line by line)
**Python side.** Changes:
- `_K1_SHAPES` / `_K2_SHAPES` / `DEFAULTS` hold the new RB2 entries at bs1/8/16/32.
- `_il_copy` / `_il2_copy` / `_is_il` / `_is_il2` were added.
- `_gemm1` / `_gemm2` now pick the state keys with suffix `"" | "i" | "j"`.
- prepare builds the IL/IL2 copies only `if any(_is_il...)`.

No shipped dss has bit 262144 or 524288, so the copies are never built and the suffix is always "". FEATURES,
prepare, the self-test, `_validate_table`, kernel_fn, the guards, `_pick` and the repack are unchanged.

**CUDA side.** The added code is BK (per-warp TMA ring), PT (producer-warp TMA ring and `pt_produce`), BO/BR (task
order, `task_of`), IL/IL2 layouts, CX (cp.async weight ring sharing the x ring), the PR==3 probe, PT-aware
`build_routing<NW, XW>`, launch bounds and `nthreads`, and host `smem_bytes` terms for BK/PT/CX. All of it is gated
by dss bits or by combinations that no shipped variant has:
- **LH = 0 for every variant.** The largest shipped dss is 18945, below 32768, so the BK, PT, BO, BR, IL and IL2
  bits are all off.
- **PR = 0 for every variant.**
- **CX = CPA && XR==2 is false everywhere.** The CPA variants 146 and 658 have XR = 0, and the XR = 2 variants
  (2049, 18945) are not CPA.
- **Host side.** `xsl_` is unchanged for every shipped variant, the `bk_` / `pt_` terms are 0, and `nthreads` is
  nw*32.

Proof by SASS (nvcc 13.4, `-O3 -std=c++20`, explicit instantiation of all 16 VARIANTS plus both combines):
- **All 12 functions shared with the board file are instruction-identical** to cand_r14_fm on sm_90. The two
  combines, the fallbacks 2 and 514, the 1024-bucket kernel <8,1,2,4,1>, 146, 658, 513 x2, 18945 RB2 NT2, 18945 KS4
  m3, and K1 <8,4,1,1,1> were compared. So the added lab source changes nothing in compiled code.
- **No mbarrier or TMA code is compiled.** No function contains SYNCS, UBLKCP or UTMA instructions. The only bulk
  instruction is UBLKPF.L2, the board's runtime-dead PL2 prefetch (pfd = 0 everywhere).
- **The lab check ran the same kernels.** All 18 functions are instruction-identical to the C4 lab file
  (`r15/cand_r15d_lab.py`), whose timed table R1 measured 1.754x.
- The 5 new instantiations reuse the board's own code paths with new template parameters: the register weight ring
  with DSS 1, the XR = 2 shared x cp.async ring, RB = 2 with NT8 = 1, and the PW K2 prologue. RB = 2 with xs and PW
  already ran in the board's bs128/256 kernels. KS 4 and KS 8 with RB 2 are new combinations: named barrier ids
  1+ks (1..8 at KS 8, 32 threads each). No other named barrier id is live (the PT id 15 is compiled out).

## Lesson 1 (no widened BF16 or weights)
The repack is unchanged from the board:
- Codes and scales are lossless. Codes of groups with a zero scale are zeroed, which is exact.
- `post_norm_w` is stored as BF16; the 1 + w is formed in FP32 in-kernel.
- `*_gs` are the FP32 inputs x 256, which is exact.

The IL/IL2 copies would be lossless permutations, but they are never built. No FP32 or wider copy of any weight
exists, and the precision path is unchanged.

## Lesson 2 (PDL): sm_90 and sm_90a SASS, CFG-based
sm_90 and sm_90a SASS are instruction-identical for all 18 functions. `sassan.py` (a CFG from BRA/EXIT with only the
`if (a.pdl)` skip edge removed) and an address-order tally agree:

| K2 | before ACQBULK | after ACQBULK |
|---|---|---|
| <8,4,2,1,18945> (bs8, new) | 5 LDG.E.CONSTANT (ids), 5 ATOMS.OR (smem), **10 LDG.E.NA.128 (PW weights, RB 2 x 5)** | 24 LDGSTS.E.128 (inter x ring, cp.async .ca), 10 weight loads, all 8 STG |
| <8,2,2,1,18945> (bs16/32, new) | same: ids, ATOMS, 10 LDG.E.NA.128 | 24 LDGSTS.E.128, all STG |
| <8,4,1,1,18945,m3> (bs1, unchanged) | ids, ATOMS, 5 LDG.E.NA.128 | 24 LDGSTS.E.128 |
| <8,2,2,2,18945>, 513 x2, 514, 658 | SASS-identical to the board (see PRESUBMIT_opus_r5.md) | all inter loads after the wait |
| moe_combine<true> | ids LDG.E.CONSTANT only | all y loads after the wait |

Non-CONSTANT `LDG.E.NA.128` can only come from `ldg_w_pre`, the only weak `L1::no_allocate` asm in the file, and that
reads `wp` / `sp`, which are weights. Results:
- No inter load, no global store, and no `.nc` read of K1's output is reachable before the wait in any K2.
- K1s run with pdl = False. Their pre-wait set is only ids and ATOMS.

## Lesson 3 (cp.async / TMA / mbarrier / racecheck)
- No TMA or mbarrier code is compiled (see above).
- The new kernels use the board's XR = 2 x ring:
  - The prologue fills slot 0 and commits.
  - Each super-step runs `cp_wait<XSL-2>` (per-thread) and then `named_bar(1+ks, RBG*32)`, so every warp's copies
    have landed and the previous slot is free. It then refills slot (xsg+1)%2 and reads slot xsg%2.
  - The refill writes the slot consumed at step xsg-1, after all RBG warps have passed this step's barrier, which is
    correct.
- The KS reduction stays parity double-buffered behind `__syncthreads`, uniform per CTA, as on the board.
- compute-sanitizer results on local sm_120. Each run first goes through prepare's self-test (bs 1/5/16/40/128s/257),
  then forced bucket configs:
  - **racecheck: 0 hazards.** Configs: `1@1,1@3,1@16,1@33,8@8,8@5,8@33,16@16,16@1,16@5,16@40,32@32,32@33,32@12,32@1,
    32@100,128@128,256@64,256@256,1024@33`. All 20 were correct.
  - **synccheck: 0 errors** on 10 configs.
  - **memcheck: 0 errors** on 14 configs, including 1@2, 8@3, 8@100, 16@3, 16@257, 32@1, 32@200 and 256@257.

## Lesson 4 (span / shape guards, judge-like replays, nearby perf)
All local runs were on the RTX 5070 Ti (sm_120), each through dev/gpurun.

The judge-like runs (`jl.py`, `forced.py`) capture kernel_fn once, copy fresh inputs every replay, flush past L2,
NaN-poison the output and check against the reference on every replay.

| probe | result |
|---|---|
| harness_local --shapes all --seeds 3 (eager) / dev_graphcheck | ALL OK / ALL OK |
| **jl.py**: x100 at bs 1,2,3,4,5,8,9,12,15,16,17,20,24,31,32,33,40,48,128,128 skewed,200,256,256 skewed,257,300 and 1/8/16/32 skewed; x40 at 6,7,10,11,13,14,18,28,30,34,64,96,100,160,362,450,600; x30 at 724,725,900,1024; x20 at 1100; x10 at 2048 | **all pass**, table unchanged after prepare, all bs <= 362 run natively (no smem fallback) |
| **forced.py**: each bucket's choice forced, judge-like, 40 replays, 1/3 skewed. Buckets 1/8/16/32 (all new RB2 kernels) at 18-20 bs each in 1..257; buckets 128/256 at 8 bs each | **91/91 configs, 3640 replays pass**, all native |
| review_check: eager, extreme routings, determinism (30 replays bitwise equal, eager == graph), chunk 1025-2049, side-stream / back-to-back / after-reuse, dup ids | 182/182 PASS |
| sfgen / weird scales | ALL OK / ALL OK |
| **abtime.py**: paired CUDA-graph span board vs r15, 5 rounds, bs 1..300 (sm_120, relative only) | r15/board **0.971-1.009** at 23 bs: bs 1-20 0.988-1.009, bs 24-64 0.971-0.993, bs 128-300 0.999-1.000 |

Guards are unchanged from the board: the kernel_fn shape/config checks, BS_CHUNK, the `_smem_ok` fallback, the
per-bucket self-test fallback and the graph-capture validation. The judge self-test (bs 1/5/16/40/128s/257) covers
all four new buckets on the judge's own weights.

## Lesson 5 (rules)
- CUDA-graph capturable: validated in prepare and by every replay test.
- Fresh inputs every replay pass.
- NVFP4 stays NVFP4 and BF16 stays BF16. The weight repack is lossless (no compression).
- No router change.
- No timing in prepare: `time.time()` is used only for log lines, and TUNE = False.
- No harness or reference import (`nvfp4` is the judge's), no subprocess or network, no output caching.
- Frozen fixed table, with no in-prepare search.
- The change is a plain tiling choice. RB2 means 2 row blocks per warp per x chunk, so each activation fragment is
  amortised over twice the weight rows. That is a real, general small-batch technique and can be upstreamed. It
  measured lower loads-only time on the judge (bs16 K1 77.2 -> 67.1 us).

## Findings (all minor; none needs a check)
- **m1. More dead lab code ships (cosmetic, grows the r5 m1).**
  - What ships: the producer-warp TMA ring (`pt_produce`, full/empty mbarriers), the per-warp BK bulk ring, the
    BO/BR task orders, the IL/IL2 layouts and their Python copy helpers, CX, and the PR==3 "loads only, no
    dequant/MMA" probe. This is on top of r5's PL2 / PR / LH / MOE_TIM.
  - Why it is harmless: all of it is compile-time or runtime dead (proven above: SASS identical to the board, no
    SYNCS/UBLKCP). The NOTES line "lab-only MOE_LAB code stripped" is true only for the MOE_LAB blocks.
  - Risk: a human reviewer reading a top entry will see TMA and "probe" paths that never run.
  - Recommendation: strip them at the next freeze. That needs a new exact-file check, so it is not worth doing for
    this submission.
- **m2. Stale comments and logs (cosmetic).**
  - The DEFAULTS comment still says "= the F1 frozen table (C3 304f643c1aef4ac6 winners)", and the `_K1_SHAPES`
    header still describes C3's compiled set.
  - `_fmt_v` ignores the PW/U2 bits.
  - "fused combine disabled: RuntimeError: compiled out" is carried over (FUSE = 0, same as the board).
- **m3. Nearby shapes were not timed on an H200 (informational).**
  - The new RB2 kernels now serve bs 1-2 (bucket 1), 3-11 (8), 12-22 (16) and **23-64 (32)**, by `_pick`'s
    log-distance rule. Only the scored bs were judge-timed.
  - Local sm_120 paired spans show no slowdown anywhere in 1..300 (worst +0.9% at bs 8/10; bs 48/64 -2.4..-2.9%).
    This is weak evidence, because the local card is DRAM-bound.
  - Correctness is fully covered (jl + forced 1..257). Round6 rental to-do #1 (an exact duel at nearby shapes)
    covers the timing gap.
- **m4. Coverage carry-over (informational).** The 512-bucket kernels (146/658) are SASS-identical to the board.
  Locally they still run only via the smem fallback at bs 450-724, so they run natively only on the H200.
- **m5. Margin (informational).** The exact-file CI [1.720, 1.772] overlaps the board run's [1.686, 1.737], but:
  - All three R1 samples (mean 1.745) beat all eight M samples (mean ~1.70).
  - The per-shape gains match the changed buckets.
  - The withdraw-if-below threshold (1.711) is about 3.5 sample SDs below the R1 mean, so the expected scored run is
    ~1.74-1.75x.
