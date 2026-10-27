# Pre-submit review: r10/cand_r10_f4.py (check 06a520c982fd47fa = 1.484x [1.462, 1.506], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-26, 09:10-10:35 CET. Independent of Kimi: I did not read
  dev/research/kimi_presubmit_prefill_r10_f4.md.
- **File:** `problems/prefill_layer/r10/cand_r10_f4.py`, sha256 0f8e64e44d43d462..., okc content hash e5f21b8c....
  The pin `h200/candidates/prefill_layer/round10/10_cand_r10_f4.py` is byte-identical (cmp).
- **Budget:** no okc check, no submit. The only okc interaction was the read-only `dev/okc_hash.py`.
- **Files:** I did not edit the reviewed file. My scripts and logs are in /tmp/presub_r10f4/:
  - extract_src.py, ckw_f4.cu, ckw_f4_sm90a.cubin, ckw_k{1,2}_90a.sass, ptxas_90a.log
  - extract_r9.py, ck_r9.cu, ck_r9_sm90.cubin, ck_{r9,f4}_g{0,1}.s (ck SASS diff)
  - repack_proof.py, repack_ctl.py
  - make_twins.py (twin_s4, san_s8, san_s7, ctl_nobar, ctl_wait, ctl_oob)
  - san_ckw.py, run_san.sh, run_ctl.sh, {race,sync,mem}_*.log, plain_ctl_*.log
  - poison_f4.py, mocks.py (FA3 / Marlin / quack-config stand-ins copied from r10/t_poison10.py), poison_main.log,
    run_big.sh, poison_big.log
- quack 0.6.5 + cutlass-dsl 4.8.0 (cu13) + apache-tvm-ffi were reinstalled offline from the uv cache into
  /tmp/qk_site/site-packages, because the reboot had wiped /tmp.

## Verdict: CLEAN

`r10/cand_r10_f4.py` can be submitted as is.
- No BLOCKER, MAJOR or MEDIUM findings. Two LOW items (coverage) and six INFO notes (§8). None of them needs a code
  change before submitting.
- LESSONS 1-9 all hold (§4).
- The repack is a proven lossless permutation of the given bytes. It inverts exactly on all 64 judge matrices, and
  the kernel's per-lane decode reproduces an exact decode of the given bytes bit for bit (§3).
- The cp.async ring / proxy fence / wgmma ordering is right by construction and in the sm_90a SASS (§2).
- On the emulation path, racecheck, synccheck and memcheck report 0 on three ring geometries, including the S=8 ring.
  Three positive controls confirm that the tools instrument ckw (§5).
- **Judge-like replays:** 420 poisoned, cold-L2 layer replays over 20 shapes (T=1..5000, both bucket edges, page 64
  outliers; §6) gave 0 bad. So did 62 fixed-grid MoE replays with crafted routings (zero routes,
  one expert, P cap, 255/256/257).

## 1. Hash proof and judge facts
- `python3 dev/okc_hash.py 06a520c982fd47fa problems/prefill_layer/r10/cand_r10_f4.py` ->
  **MATCH** (problem muse_prefill_layer, status done).
- Judge result:
  - passed 5/5; checks ok, flagged [], rejected [], flags [].
  - **prepare_s 95.75** (limit 300).
  - H200, driver 580.159.03.
- Judge log:
  - `[ck] build 38.9s sm_90 ...:255r16L/occ1`. The label says sm_90, but the module is built for sm_90a; see INFO-1.
  - `[ckw] sm_90a #0(2, 1, 128, 8, 1):199r0L/169KB/occ1 #1(2, 1, 128, 8, 0):199r0L/169KB/occ1`
  - `[ckw] self-test ok [('w', 0, 1)], worst rel err 4.92e-03; ckw_ok=True`
  - `[validate]` ok at T16384, T3012 and T753, so no ck drop and no FALLBACK.
  - **The `[plan]` line equals the frozen TUNED literal.**
- The judge profile has `ckw::ckw_gemm<2,1,128,8,true/false>`:
  - t1 sliding: 311 + 153 us
  - t1 full: 337 + 165 us
  - t4: 143 + 109 us and 203 + 121 us
  - The 16K shapes run `ck::ck_gemm` (unchanged from r9_f2).
- The judge's own tests exercise ckw on H200, all within bounds and in line with r9_f2's draws:

  | test | T | path | update error | r9_f2 |
  |---|---|---|---|---|
  | 1x300 | 300 | fx all-fused | 3.14e-2 | 3.24e-2 |
  | 1x753 | 753 | all-ckw | 6.92e-2 | 7.02e-2 |
  | 2x753 | 1506 | all-ckw | 6.64e-2 | 6.68e-2 |
  | 3x200 | 600 | all-ckw | 6.38e-2 | 6.47e-2 |
  | 1x4096 | 4096 | ckw t256 + quack | 4.78e-2 | 4.87e-2 |

- **Per shape** (our median in us / speedup). r10_f4 is the reviewed check; R10-4 timed the same table
  (r10/cand_r10_lab2.py):

  | shape | r9_f2 921000ff | R10-4 57835ac5 | **r10_f4 06a520c9** |
  |---|---|---|---|
  | t1 s | 843 / 1.206 | 770 / 1.379 | **753 / 1.405** |
  | t1 f | 1210 / 1.162 | 1164 / 1.261 | **1155 / 1.281** |
  | t4 s | 2173 / 1.516 | 2208 / 1.518 | 2081 / 1.557 |
  | t4 f | 3666 / 1.304 | 3724 / 1.314 | 3709 / 1.336 |
  | ft 0 | 10961 / 1.692 | 11044 / 1.650 | 10966 / 1.662 |
  | ft 32k s | 10019 / 1.694 | 9932 / 1.692 | 10117 / 1.687 |
  | ft 32k f | 13845 / 1.512 | 14274 / 1.497 | 14270 / 1.498 |
  | ft 64k | 17178 / 1.425 | 17480 / 1.409 | 17451 / 1.424 |

  - **The t1 gain is real.** Absolute time drops 9-11% (sliding) and 4-5% (full) in both runs. This matches the
    paired in-prepare LAB (R10-4: in-layer 1x753, 737/780/780 vs 840/837/848 us).
  - t4 is neutral within noise: -4.2..+1.6% absolute.
  - The 16K shapes run identical code. Their 0..+3% moves track the baseline's own moves (ft 32k f baseline
    20931 -> 21376 us), so they are machine noise. The ratio stays within ±1%.

## 2. ckw kernel review (lines 3526-3891)

**Pipeline (ckw_pass, 3646-3789).**
- S = 8, P = S - 2 = 6. The prologue issues stages 0..5 into slots 0..5 and commits 6 groups.
- Step k does, in order:
  - `cp.async.wait_group 5`. Committed = 6 + k, so groups 0..k are complete for this thread.
  - `fence.proxy.async.shared::cta`. This thread's generic-proxy cp.async writes become visible to the async proxy.
  - `__syncthreads`.
  - Refill of slot (k+6)%8 = (k-2)%8, only if k+6 < 64.
  - An unconditional commit, which keeps the group arithmetic exact.
  - lds128 codes + lds64 scales, then the decode into A[k%2].
  - `wgmma.fence`, 4 x `wgmma.m64nNk16` (RS, B descriptor at +32 B per k16), `wgmma.commit`, `wgmma.wait_group 1`.
  - `fence_a(A[(k-1)%2])`.
- Why the refill of slot k-2 is safe:
  - Its last readers are step k-2's lds (synchronous, before step k-1's barrier) and wgmma group k-2.
  - Every warpgroup finished group k-2 in step k-1's `wait_group 1`, before arriving at step k's barrier.
  - The two warpgroups share the B tile, and the barrier covers both.
- The A double buffer:
  - A[k%2] is rewritten at step k. Its previous user, group k-2, completed at step k-1's wait.
  - `fence_a(Ap)` after the wait keeps the previous buffer's registers live, so the compiler cannot reuse them early.
- Accumulator chaining across the in-flight group k-1 is the standard same-shape wgmma ordering (CUTLASS
  K_PIPE_MMAS=1 pattern). `wait_group 0`, then `fence_f(acc)`, comes before the epilogue reads. `cp_wait<0>` plus
  the loop-top barrier free every slot before the next task.

**sm_90a SASS** (local nvcc 13.4, same flags as `_ck_build`):
- K1 and K2: 147 registers, 0 spills. The judge's nvcc reported 199 registers, 0 spills.
- No ptxas wgmma-serialization warning.
- No ACQBULK / griddepcontrol (no PDL).
- Per step, in this order: `DEPBAR.LE SB0,0x5` -> `MEMBAR.ALL.CTA; FENCE.VIEW.ASYNC.S` -> `BAR.SYNC` ->
  (`@P BRA` over the refill) `LDGSTS` -> `LDGDEPBAR` (the branch target is before it, so the commit is
  unconditional) -> `LDS.128/LDS.64` -> 16 `HMUL2.BF16` -> `WARPGROUP.ARRIVE` -> 4 `HGMMA.64xNx16.F32.BF16 R24, Ra,
  gdesc` -> `WARPGROUP.DEPBAR.LE gsb0,0x1`.
- The two steps' A operands are disjoint register ranges in every NTC class (128: R104-119 / R88-103; 64:
  R56-71 / R88-103; 16: R32-47 / R88-103). The double buffer is real in the SASS.
- The loop tail is `WARPGROUP.DEPBAR.LE gsb0,0x0` -> `DEPBAR.LE SB0,0x0` -> epilogue.

**ck kernels are unchanged.**
- ck_gemm K1/K2 SASS of the f4 module (sm_90a) and of r9_f2's module (sm_90) are byte-identical (0 diff lines).
- The only visible change is ck_gemm's static smem, 128 B -> 1024 B (INFO-2).

**Tile, descriptor, bounds.**
- B tile: row n at n*128, 16-B chunk cc at `(cc ^ (n & 7)) << 4`, stage base 1024-aligned. That is the 128B
  swizzle, with SBO 1024, LBO 1 (unused for swizzled K-major) and mode bit 62.
- `ckw_smem = S*STB + 1024` covers the manual 1024-B alignment of sbase.
- Rows n >= cn are never loaded (`xsrc = nullptr`). Their wgmma columns read stale smem, which only affects
  accumulator columns the epilogue never stores (`idx < cn`).
- cn <= NTC always: classes 128/64/32/16 by `cn >` 64/32/16, with cn <= NTMAX = 128.
- cn >= 1 always (ci < nch).
- K1 writes inter[pos, rb*8+g] (< 4096 for nrb 512). K2 writes y[pos, rb*16+g(+8)] (< 4096 for nrb 256).
- pos < start_j + cnt_j <= P.
- tpe = nrb/RBC is exact: 512/8 and 256/8.

**Scheduler.**
- tid 0 does the atomicAdd and walks the plan, with chunk fastest. The result is broadcast through s_t between
  two barriers, and `j >= na` is uniform per CTA, so every barrier is reached by all threads.
- There are no inter-CTA waits. The fixed persistent grid (nsm x occ) cannot deadlock beside quack on the other
  stream (3012 ov path).
- ck_setup zeroes ctr[0..1] and the scatter cursors on every call, inside the graph. It is unchanged from r9_f2
  (lines 3261-3293).

## 3. Weights (lesson 1)
- **The repack is lossless** (repack_proof.py). I inverted `_ckw_repack_one` exactly: the bit positions come back
  out of `_FX_POS`, which is asserted to be a bijection onto 0..31, then the permutation and the fx row order are
  undone. Against the given bytes:
  - E4M3 scale bytes: equal everywhere.
  - E2M1 codes: equal everywhere their group's scale is nonzero, and 0 in zero-scale groups.
  - Coverage: all 32 experts x (w13, w2) of `generate_weights(WEIGHTS_SEED)`, which have 0 zero-scale groups, plus
    synthetic random bytes with about 10% zero-scale groups (1646 / 831 groups).
- The only non-permutation step is that zero-scale groups' codes are zeroed. Their given value is code x 0 = ±0,
  so the value is unchanged; only -0 becomes +0. This is the fx repack's convention since round 1. It is required
  because the fast scale path maps byte 0 to a finite nonzero BF16.
- Sizes: int32 codes, `numel*4 ==` the uint8 bytes; scales are uint8 with the same count. Nothing is stored wider.
  gsc = given FP32 gs x 256 (fx's, already reviewed).
- **Decode is exact.** I emulated the kernel per lane: the `dequant` bit trick, `scale2x` (`__byte_perm` +
  `x*16 + 0x7700`), and the bf16 multiply. It matches `_torch_decode` at the (row, k) the m16n8k16 / wgmma A
  fragment assigns:
  - 0 mismatches over 4 x 262,144 judge-weight values (rb 0, 1, mid, last of 2 experts per matrix);
  - 0 mismatches over 393,216 synthetic values.
- `_torch_decode * 256 * gs` equals `reference.dequantize` to 7e-9 (FP32 rounding of the gs multiply).
- Controls: swapping the two scale rows gives 52,001 / 65,536 mismatches, and reversing the tig lanes gives 60,984.
- Held-out weights with subnormal or negative scale bytes give `sf_fast` False. Then neither ck nor ckw is built
  (line 5322), and every bucket runs the fx path.
- `state["_weights"]` (line 5321) holds the given dict only during `_ck_prepare` and is popped unconditionally
  (line 5333). The repack writes fresh tensors (no aliasing).

## 4. LESSONS 1-9

| # | lesson | finding |
|---|---|---|
| 1 | weights | **holds** (§3). |
| 2 | PDL | **holds.** ckw is launched with `<<<>>>`; its SASS has no griddepcontrol. The fx PDL chain is unchanged and now runs only for T <= 512. |
| 3 | async ordering | **holds** (§2 by construction and in SASS; §5 sanitizers). The wgmma / async-proxy part is Hopper-only (LOW-1). |
| 4 | nearby shapes | **holds** for correctness (§6). Timing: LOW-2. |
| 5 | rules | **holds.** See the notes below the table. |
| 6 | fallbacks | **holds.** See the notes below the table. |
| 7 | noise | t1 gain repeats across two judge runs in absolute us, and paired LAB evidence agrees. t4 sits inside ±3% (INFO-6). |
| 8 | prepare | 95.75 s on the judge. The ckw repack + self-test take 0.5 s ("[ckw] prepare 0.5s"). |
| 9 | nvcc strictness | **holds.** See the notes below the table. |

Lesson 5 (rules):
- Graph-capturable: every replay below is a captured graph.
- No host branch on values: `thr >= T`, P and the grids depend on shape only. There is no `.item()` or sync on the
  runtime path (lines 3460-4072).
- ctr is reset every call.
- Fresh inputs; nothing is cached across calls.
- NVFP4 stays NVFP4. BF16 activations and inter (as SGLang), FP32 accumulation and y.
- Timing events exist only in TUNE/LAB code (TUNE=False, LAB=False).
- No harness access, no reference import, no processes or network. load_inline only.

Lesson 6 (fallbacks):
- ckw fails its self-test: 753 -> `('ck_nw', 753)` is None -> fx = board path; 3012 -> `ck_nw (0,1,256)` = r9_f2.
- ck build fails, or sf_fast is False: `_ck_choice` returns None -> fx = board path everywhere.
- Validation fails: `('ck', T)` is popped -> revalidated fx cold path (board), then FALLBACK, then default.
- Judge evidence: ckw passed its self-test and all three validations.

Lesson 9 (nvcc strictness):
- The judge's nvcc built this exact source.
- Host brace-inits in `ckw_variant_info` are all cast to int64_t, and the variant initializers are int-to-int.
- load_inline adds no default `-gencode` because the cflags contain "arch". The module has one cubin, sm_90a, so
  CKW_HOPPER=1 is the only device path on the H200.
- The ckw2 names are undefined in this file, but every reference is guarded (INFO-3).

## 5. Sanitizers (emulation path: the same smem ring, barriers, plan, scatter and epilogue; wgmma -> mma.sync)

The shipped S=8 tile needs 169 KB of smem and sm_120 has 99 KB. I therefore built three twins with
make_twins.py. Each changes only the variant tuple(s), plus ck S=4 so that ck's own self-test fits. Every twin is
derived from the reviewed bytes, with each replacement asserted to match exactly once:
- **twin_s4** (2,1,128,4): the shipped NCW / RW / NTMAX, ring depth 4.
- **san_s8** (1,1,64,8): **the shipped ring depth S=8** (P=6, wait_group 5, slot k-2 refill), 89 KB.
- **san_s7** (2,1,64,7): two warpgroups sharing the B tile, odd ring depth, 92 KB.

The driver is san_ckw.py. It runs the file's own `_ckw_repack` + `_ck_build` + `_hsplit` + `_ckw_y` on the judge
weights, with every `torch.empty` NaN / -123456 poisoned. Each selected route's y row is compared with an FP32
oracle built on `reference.dequantize` (inter rounded to BF16 as in the kernel). It also checks the posc mask and
the uniqueness and range of positions.

| set | T | counts | thr | hits |
|---|---|---|---|---|
| A | 300 | 150,80,40,20,9,3,1 | all | NTC 128/64/32/16, 2-chunk expert |
| B | 300 | same | 128 | hybrid, hot expert excluded |
| C | 64 | none | all | na = 0 |
| D | 257 | 257 | all | one expert, chunks 128+128+1 |
| E | 600 | 257,256,255,129,128,127,65,64,33,32,17,16,2,1 | 256 | 3012 thresholds |
| F | 64 | 32 x 8 | all | all experts, all ranks tied |
| G | 40 | 30,12,5,1 | all | small |
| H | 1506 | 1506,900,700,300,129,1 | all | 753-bucket top edge, 12-chunk expert |

- **Plain run, all 3 twins:** ALL OK. rel 7.8e-5..1.3e-4, worst row <= 1.1e-3. Errors are identical across the
  three ring geometries.
- **racecheck** (`--racecheck-report all`, sets A,C,D,F,G): **0 hazards on all 3 twins.**
- **synccheck** (A,C,D,F,G): **0 errors on all 3.**
- **memcheck** (`--padding 4096`, `PYTORCH_NO_CUDA_MEMORY_CACHING=1`, sets A-H): **0 errors on all 3.**
- **Positive controls** (twin_s4 + one change; each also fails the plain functional run with NaN output):
  - ctl_nobar (the per-step `__syncthreads` removed): racecheck reports **100 RAW hazards** in
    `ckw::ckw_gemm<2,1,128,4,true>` (sanitizer instruments ckw).
  - ctl_wait (`cp_wait<P>` instead of `<P-1>`): racecheck reports RAW "invalid memcpy_async synchronization" hazards on the cp.async writes of ckw (summary: 3,769,242 errors, 6,230,758 warnings; 50 printed).
  - ctl_oob (K1 reads x row = pos instead of xrow[pos], so pos >= T at T=40): memcheck reports **266 invalid 16-byte `__global__` reads** at `ckw::cp_async16` (rc 6).
- initcheck is blind to cp.async source reads (r9 §5 control), so I did not rerun it. The NaN-poisoned replays
  cover that property instead.

## 6. Judge-like replays (twin_s4, poison_f4.py)
- Setup:
  - prepare once (FA3 graph-capturable stand-in, quack sm_120 tile config, Marlin mock only on fallback, never
    taken). Locally, `ckw_good={('w',0,1)}` and the T753 / T3012 validations pass.
  - kernel_fn is captured ONCE per shape with every `torch.empty` / `empty_like` NaN / -123456 filled (the fills
    are captured).
  - Each replay copies a fresh `generate_input` in (new seed, judge `local_start` via `case_fields`), negates
    256 MB (cold L2), replays, and runs `reference.check_implementation`.
  - Path counters record what each graph holds.
- NO16K: the 16K bucket is unchanged from r9_f2 (same ck SASS), and the judge ran it.

| shape | bucket / path | replays | bad |
|---|---|---|---|
| T=1 1x1 full, T=8 1x8 sliding | 753 / fx | 20 + 20 | 0 |
| T=300 1x300 sliding, T=512 1x512 full | 753 / fx all-fused | 20 + 20 | 0 |
| T=513 1x513 full ctx 2000 | 753 / **all-ckw** | 20 | 0 |
| T=753 1x753 full ctx 3000, sliding ctx 4000, full outliers | 753 / all-ckw | 60 | 0 |
| T=1000 1x1000 sliding | 753 / all-ckw | 20 | 0 |
| T=1505 1x1505 full, T=1506 1x1506 sliding, T=1506 2x753 full | 753 / all-ckw | 60 | 0 |
| T=900 3x300 page 64 outliers | 753 / all-ckw | 20 | 0 |
| T=1507 1x1507 sliding | 3012 / ckw t256 + quack | 20 | 0 |
| T=1800 3x600 page 64 outliers | 3012 / ckw t256 + quack | 20 | 0 |
| T=3012 4x753 sliding, 4x753 full, 1x3012 full | 3012 / ckw t256 + quack | 60 | 0 |
| T=4096 1x4096 sliding ctx 4096 | 3012 / ckw t256 + quack | 20 | 0 |
| T=5000 1x5000 sliding (T > FX_MAX_T, OKC_MEM=12G) | 3012 / ckw t256 + quack | 20 | 0 |

- **Total: 420 layer replays over 20 shapes, 0 bad**: 380 in poison_main.log + 20 at T=5000 + 20 more 4x753 sliding in poison_big.log.
- Harness deviation: at T >= 4096, fx b1024 has no sm_120 fit at bs 4096, so the harness returns a sentinel pick
  (counted: 2 at T=4096). The ck branch never uses the pick. On the H200 it exists: the judge ran its 1x4096 test
  through ckw.
- Checker sensitivity control (CTL=1): on the T=5000 and 4x753 graphs, check_implementation rejects a hidden output with one NaN row and one scaled x1.3 (both ok=False), so the replay check is sensitive.

**MoE-level fixed-grid replays with crafted routings.**
- `_moe_ours` is captured once per T with the bucket's real choice, poisoned. The in-graph histogram is a
  scatter_add of lid.
- Each replay copies a new `_lab_routing` lid / topk_w / x and dirties L2. The result is compared against
  `_moe_reference` (rel < 1e-2, finite). Zero routes must give an exactly-zero output.
- 2 rounds each:
  - T=512 (fx): one expert, 8 x 512, skew.
  - T=513: none, one expert (513), **8 x 513 = P cap**, 257/256/255.
  - T=753: none, one (753), 8 x 753 (cap), 32 x 23, skew, a single route.
  - T=1506: none, one (1506), 8 x 1506 (cap, 12 chunks each), skew, 32 x 128.
  - T=1507: none, 1507 + 257/256/255, 32 x 256 (cold cap).
  - T=3012: none, all hot (3012), 8 x 3012 (all hot, na = 0), the 257/256/255/129/128/127 edge + hot, 32 x 256
    (**P = 32 thr exactly**), 32 x 257 (all hot), a single route.
  - T=5000 (T > FX_MAX_T): none, 5000 + 2500 + 257/256/255 + 1, 32 x 256 (cold cap).
- **62 replays, 0 bad** (56 + 6 at T=5000). rel 4.6e-3..6.4e-3; zero-route outputs are exactly 0.

## 7. Rules lens
- This is a real kernel change: a decode-once NVFP4 W4A16 expert GEMM on Hopper RS-wgmma.
- At the 753 bucket it removes the 300 MB dequant scratch and quack entirely. At 3012 it serves the cold experts.
- Nothing touches timing, the harness, the reference, processes or the network. Nothing is cached across calls.
- Precision equals SGLang's Marlin path (NVFP4 weights decoded exactly, BF16 operands, FP32 accumulation, BF16
  inter).
- It is upstreamable as an SGLang/FlashInfer small-M NVFP4 MoE kernel.

## 8. Findings

| sev | where | finding | how confirmed | fix |
|---|---|---|---|---|
| LOW-1 (coverage) | r10/cand_r10_f4.py:3596-3613, 3723-3733 | The Hopper-only half cannot run on sm_120: HGMMA, the 128B-swizzle descriptor, `fence.proxy.async` vs wgmma reads, and wgmma wait / A-register liveness. The shipped S=8 x 128-token tile (169 KB) is also not sanitizable there. | SASS order (§2). Emulation sanitizers on S=4/7/8 rings (§5). The judge ran this exact sm_90a cubin: self-test of all 4 NTC classes (T=1100/3000, 1- to 15-chunk experts), 9+6 MoE validation replays + 2x3 layer replays at 753/3012, tests at T=600/753/1506/4096, and all timed t1/t4 replays, with no failure. | None before submit. Rental: compute-sanitizer racecheck/memcheck of the S=8 ckw pair on sm_90a. |
| LOW-2 (perf, nearby) | :5170 `('ck', 753)` thr 2^20 | All-ckw covers T=513..1506. Its H200 time vs r9_f2's hybrid is measured only at T=753 (-5..-12% in layer). | NOTES R10 data: all-ckw at T=3012 loses about 4% in layer, so parity is expected near T=1506; there is no evidence of a large slowdown. 513 vs 512 crosses fx all-fused -> all-ckw (both read every touched expert once). | None. Rental: time 1x1000 / 1x1506 / 2x753 / 1x600 vs r9_f2. |
| INFO-1 | :3436 | The `[ck] build ... sm_{arch}` line prints sm_90 although the module is built for sm_90a (the `[ckw]` line prints `garch`). Cosmetic. | judge log | later versions: print garch |
| INFO-2 | :3795 | `extern __shared__ __align__(1024)` in the same TU raises ck_gemm's static smem from 128 B to 1024 B (193 KB total). SASS is identical, occ 1 unchanged. | ptxas -v, SASS diff | none |
| INFO-3 | :4028, :4126 | `_ckw2_y` / `_ckw2_layout` / `_CKW2_PYBIND` are undefined in this file. Every use is guarded (`CKW2_VARIANTS` empty, `want2` False, no "w2" in TUNED). | read | drop the stubs in the next revision; do not touch the frozen file |
| INFO-4 | :3779 | K1's epilogue writes BF16 with 2-byte stores (60 STG.E.U16 per kernel). Perf only. | SASS | optional staged epilogue |
| INFO-5 | :4114-4135 | The ckw repack is a second permuted copy of the same NVFP4 bytes next to fx's (about 0.9 GB more device memory). Same width, not wider. | read | none |
| INFO-6 | :5170 `('ck', 3012)` | At 3012, ckw t256 replacing ck t256 is not resolvable from noise on the judge (t4 absolute -4.2..+1.6%). The paired LAB says about -2%. | judge JSONs | keep |

## 9. What stays uncovered
- The wgmma instruction path on sm_90a under a sanitizer. Covered instead by SASS and by judge runs (LOW-1).
- H200 timing at nearby shapes (LOW-2).
- The 16K bucket locally: its code is unchanged from r9_f2, and the judge ran it.
- T >= 7025 replays: 16 GB card. Covered by r9's review plus the identical ck SASS.

## 10. Reproduce
```bash
cd /tmp/presub_r10f4
python3 make_twins.py
dev/gpurun .venv-judge/bin/python repack_proof.py <file>         # + repack_ctl.py
dev/gpurun ./run_san.sh                                            # twins x racecheck/synccheck/memcheck + controls
NO16K=1 NREP=20 MOE_EDGE=1 dev/gpurun .venv-judge/bin/python poison_f4.py twin_s4.py
OKC_MEM=12G dev/gpurun ./run_big.sh                                # T=5000 + checker / sanitizer controls
```

Process note: run_san.sh was stopped by SIGTERM (exit 143) after the 9 twin runs, while racecheck on ctl_nobar was
printing. Its log already held 100 RAW hazards. The other two controls were rerun in run_ctl.sh with
`--print-limit 50`.
