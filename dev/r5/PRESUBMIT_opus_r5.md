# Pre-submit review: dev/r5/cand_r3f1_frozen.py (check b5810d1e483e47f4, 1.277x [1.258, 1.296])

- **Reviewer:** Opus pre-submit agent, 2026-10-24, about 15:25-16:10 UTC.
- **Board file:** h200/candidates/bf16_proj/10_r2g.py (= dev/r2/cand_r2g.py), run 90e5719608d64036, 1.2697x, rank 121
  (`okc leaderboard`). Its review is dev/r2/PRESUBMIT_opus_cand_r2g.md.
- **Budget:** I spent no okc check and no submit; I only ran read-only `okc status` and `okc leaderboard`. I did not edit
  the candidate.
- **Scratch:** /tmp/rv_r5/ holds the SASS dumps, sass_tmap.py, force_tmap.py (+ .log), san_tmap.py, san_*.log,
  time_nearby.py, spec_check.py, state_audit.py and gate.log. Every GPU job ran through dev/gpurun.

## Verdict: CLEAN

There is no blocker and no major issue. I have 4 info-level notes (m1-m4), and none of them needs a check.

- **Lesson 1:** there is no wide copy of any BF16 weight.
- **Lesson 2:** in sm_90a SASS, ACQBULK dominates every atomic, and nothing loads the zero-filled output.
- **Lesson 3:** there is no live cp.async code. racecheck, synccheck and memcheck report 0 device errors.
- **Lesson 4:**
  - eager: 490/490 nearby cases pass;
  - graph: 1,800/1,800 judge-like replays pass;
  - Triton compiles nothing after prepare;
  - time is flat across each bucket.
- **Lesson 5:** no rule issue.
- **Gain:** the change over the board is real and upstreamable, but small: router m32/128/256 are 0.39-0.55 us faster
  each. The geomean gain is inside the CI. Whether to submit is Yannic's call.

## 1. Hash proof: MATCH
- `python3 dev/okc_hash.py b5810d1e483e47f4 dev/r5/cand_r3f1_frozen.py` -> **MATCH** (status=done, mode check).
- Board file: `okc_hash.py 90e5719608d64036 h200/candidates/bf16_proj/10_r2g.py` -> MATCH.
- Candidate fingerprint: sha256 c5f0b7512088cfe2..., md5 47529d92.
- These copies are byte-identical (cmp/md5): dev/r3/cand_r3f1.py, dev/r5/base_r3f1.py and
  h200/candidates/bf16_r5/round5/10_r3f1_frozen.py.
- **Timing:** file mtime is 15:11:19 UTC. The job was created at 15:16:16 UTC and finished at 15:22:22 UTC.
- **Not identical:** h200/candidates/bf16_r3/round3/10_r3f1_tmap.py (sha 8a46c7e7...). It has an extra comment on line
  2, as SOURCES.json documents (see m3).

## 2. Diff vs the board: a pure append
`diff 10_r2g.py cand_r3f1_frozen.py` gives `1817a1818,2585`. Lines 1-1817 are byte-identical to the board file, so
everything the r2g review proved still holds. The appended 768 lines are:

**rk.py (1820-2281)**
- `_RK_SRC` contains:
  - `rk_zero` (1861-1865): a float4 grid-stride zero fill that runs `griddepcontrol.launch_dependents` first;
  - the uninstantiated `rk_kernel`, `launch` and `clusters` templates;
  - an empty `RK_VARIANTS`.
- `rk_launch` and `rk_clusters` return -1000.
- `RK_VARS = {}`, so `_rk_ok` is always False and the `"rk"` branch of `_run` is unreachable.
- Other functions: `_rk_build` (load_inline, sm_90a), `_rk_run`, and the `_run` / `_fmt` wrappers.

**rk_sweep.py (2282-2576)**
- `_tmap_kernel` (2285-2319) is G's `_tma_kernel` router path: the HILO and ATOMIC=1 branches inlined, with
  `tl.extra.cuda.gdc_wait()` placed right before `tl.atomic_add`.
- `_tmap` (2322-2335) launches `rk_zero` on the current stream, builds a fresh x descriptor every call, and launches
  the kernel with `launch_pdl=True`.
- `_run` guard (2341-2349): the router layer, `_RK` built, x contiguous and 16-B aligned, `_tma_ok`, and m*n % 4 == 0.
  Otherwise it falls back to `TUNED_V2` (the Triton skinny kernel).
- `_try_choice` (2364-2373).
- `RK_TUNE = False` is assigned once (2377).
- The sweep (`_rk_cands`, `_rk_sweep`) is unreachable.
- `_rk_check` (2424-2442) checks the result against FP64 at the bucket's m and at a mid-bucket m, twice. The tolerances
  are 2e-5 overall and 2e-4 per row.
- `_rk_apply` (2517-2543) adopts each frozen entry only if it runs and passes `_rk_check`. Otherwise G's entry stays.
- `_post_prepare` (2549-2576) runs G's post step, then build, packs, apply, cleanup and warm-up.

**RK_TABLE (2580-2585)** has 4 tmap router entries:

| m bucket | (BM, BN, BK) | split | stages | swap |
|---|---|---|---|---|
| 32 | 32 / 64 / 128 | 16 | 5 | yes |
| 64 | 64 / 64 / 64 | 33 | 4 | no |
| 128 | 128 / 64 / 64 | 33 | 4 | no |
| 256 | 128 / 64 / 64 | 16 | 4 | no |

The frozen state holds: `RK_TABLE` is rebound at 2580, after the empty one at 2380, and `_post_prepare` reads it as a
global at call time. `FIN_TUNE`, `LSK_TUNE` and `SK_TUNE` are False, as in the board file. The judge log (10 lines) has
no `RK `/`RKOCC`/`FIN`/`LSK`/`SK` sweep lines. `[rk] built in 17.0s for sm_90a` appears, and `[rk-table]` lists all
4 tmap entries, so all four passed `_rk_check` on the H200. Prepare took 50.6 s.

Behavioral change vs the board: router m 17-256 now runs zero fill + tmap. Router m32/64/256 previously ran G's TMA
kernel with `torch.zeros`. Router m128 previously ran the Triton skinny T64/64/128/s16 and now runs TMA BM128 s33.
Every other path is untouched.

## 3. Integrity / rules lens
- **Weights (lesson 1).** I walked the prepared state (state_audit.py). The only FP32 tensors are `router` (the
  original FP32 router, its own precision) and `ws` (the split-K workspace, inherited from the board). `rkb` is `{}`
  and `rkp` is popped.
  - `_rk_packs` creates only lossless BF16 permutations (on the H200 they alias `lp`), and these are dropped at
    2563-2566.
  - The `.double()` router copy in `_rk_apply` is a prepare-time local and is never stored.
- **Precision.** tmap computes `tl.dot(W_hi, x^T)` and `tl.dot(W_lo, x^T)` into one FP32 accumulator, then sums FP32
  atomics into FP32. x stays BF16, loaded by TMA. This is the allowed hi + lo scheme, used only for m >= 17. Router
  error is 2.5-2.9e-6 against a 1e-4 tolerance.
- **kernel_fn.** It has no host syncs. Branches depend only on shape, layer and config. The x descriptor is rebuilt
  every call; only the weight descriptors are cached. The output is a fresh `torch.empty` that `rk_zero` zero-fills
  every call, and nothing derived from `data` is cached.
- **Timing.** PDL overlaps only `rk_zero` with the GEMM inside one `kernel_fn` call.
  - `rk_zero` is a normal launch, so it waits for all earlier work, including the judge's flush.
  - tmap never triggers its dependents early, so the judge's end event waits for tmap to finish.
  - So nothing overlaps work outside the timed call.
- **Harness.** The file has no timing patches, harness access, reference import, network or subprocess use of its
  own. load_inline (nvcc) is the same compile route the board file uses for lsk. A grep for
  inspect/_getframe/subprocess/socket/os.environ/sys.modules/exec/eval/globaltimer/clock64 found nothing. CUDA events
  appear only in `_graph_time`, which only the disabled sweeps reach.
- **Upstreamability.** The kernel is a Triton TMA hi + lo router GEMM whose zero-fill node is hidden behind PDL. It is
  a plain, real latency saving.

## 4. Correctness / robustness lens

### Lesson 2: PDL in sm_90a SASS
I compiled `_tmap_kernel` for sm_90a by patching Triton's current target to cuda:90. The Triton 3.8 pipeline then emits
`.target sm_90a`. I compiled all 4 judge configs, each at both M specializations (m = bucket and bucket - 1), and
disassembled them with cuobjdump 13.4.

| config | M | ACQBULK | before it | after it |
|---|---|---|---|---|
| BM32 st5 | 32 / 31 | 0x2440 | 15 UTMALDG.2D (x, W hi, W lo) | 4 REDG.E.ADD.F32x4.STRONG.GPU |
| BM64 st4 | 64 / 63 | 0x1dd0 / 0x1de0 | 12 UTMALDG | 8 REDG |
| BM128 s33 st4 | 128 / 127 | 0x2320 / 0x22b0 | 12 UTMALDG | 16 REDG |
| BM128 s16 st4 | 256 / 255 | 0x2320 / 0x22b0 | 12 UTMALDG | 16 REDG |

- **Loads before ACQBULK:** none of them read `rk_zero`'s output. They are TMA loads of x (written before the graph
  ran) and of the weights.
- **Global memory ops:** no LDG or STG anywhere. The only global ops on `out` are the REDGs, all after ACQBULK.
- **Control flow:** a CFG check finds only one forward branch over ACQBULK per kernel. It leads to the mbarrier
  TRYWAIT retry stub, which branches back above ACQBULK, so ACQBULK dominates every REDG.
- **Triton's gdc_wait has no memory clobber.** It is `asm sideeffect` with no clobber. The SASS shows that ordering is
  kept anyway.
- **rk_zero (nvcc sm_90a).** The cubin contains only `_ZN2rk7rk_zeroEP6float4i`. PREEXIT is at 0x40, before its
  STG.128 stores.
- **No deadlock.** The dependent launches only after all `rk_zero` CTAs (at most 132 x 256 threads) have issued
  PREEXIT, so it cannot starve them.

### Lesson 3: cp.async and sanitizers
- No cp.async is compiled: `rk_kernel` is never instantiated, and the cubin has only `rk_zero`.
- compute-sanitizer 13.4 on `rk_zero` + `_tmap_kernel` (driver san_tmap.py, local stages, m 17/32/33/64/65/128/129/256,
  2 calls each):
  - racecheck: **0 hazards**;
  - synccheck: **0 errors**;
  - memcheck: **0 device errors**. Its 16 reported errors are all Triton's own `loadBinary` `cuFuncSetAttribute(17)`
    host API probe, the same as in the r2g review.

### Lesson 4: judge-like tests
These ran on the local RTX 5070 Ti (sm_120). All 4 tmap entries were forced on. Only the m32 entry needed its stages
stepped down to fit 99 KB of smem (5 -> 3); the m64/128/256 entries run at their exact H200 configs locally.
- **Eager (force_tmap.py): 490/490 pass.** That is every router m from 17 to 256 plus 257/300/384/512/1000, each with
  normal and outliers inputs, through `kernel_fn` and `reference.check_implementation`.
- **Graph: 1,800/1,800 pass.** I ran 18 values of m: 17, 20, 31, 32, 33, 48, 63, 64, 65, 96, 100, 127, 128, 129,
  160, 200, 255, 256.
  - `kernel_fn` is captured once per m, with no eager call at that m beforehand.
  - Each m gets 100 replays. Each replay copies in fresh inputs (every third one outliers), flushes L2 with a 256 MB
    read, and runs the reference check.
  - Max relative error is 2.9e-6.
  - The graph pool reuses `out` across replays, so a zero fill racing with the atomics would leave the previous
    result in it and fail the check.
- **No Triton compile after prepare (spec_check.py).** Prepare compiles 8 `_tmap_kernel` variants (4 configs x 2 M
  specializations). Calling `kernel_fn` at every m from 17 to 256 afterwards compiles nothing new, so nothing compiles
  during capture.
- **Exact-file gate (`dev/r5/gate_r5.py --mock`): ALL OK.** It ran the 9 judge tests, 260 nearby cases and graph
  replay. On this GPU the table applies tmap natively at router 64/128/256.
- **Nearby timing (time_nearby.py, local, relative only):** each bucket is flat from its low edge to its top. tmap vs
  the board entry, in us:

  | m | board | tmap |
  |---|---|---|
  | 17-32 | 14.2-14.5 | 12.7-13.7 |
  | 33-64 | 16.4-17.3 | 16.4-17.2 |
  | 65-128 | 25.4-26.8 | 22.6-24.8 |
  | 129-256 | 36.9-37.2 | 37.2-38.8 |

  No m is pathological. The grid and K loop are the same for every m in a bucket; only the epilogue mask depends on m.
- **m > 256:** the bucket is None, so it uses the default two_mm, the same as the board.

### Fallbacks
- If nvcc fails, `_post_prepare` returns early and G's table stays.
- If an entry fails to run or fails `_rk_check`, G's entry is kept and a log line says so.
- At run time, the `_run` guard falls back to the Triton skinny `TUNED_V2` path for non-contiguous or misaligned x.

## 5. Per-shape: this check vs the board run (judge us)
Only the router path changed. Judged router times, board -> candidate:
- **Router shapes that changed:**
  - m32: 5.91 -> **5.36**
  - m128: 7.97 -> **7.45**
  - m256: 9.06 -> **8.67**
  - The profile shows the overlap at m128: `_tmap_kernel` 5.2 us + `rk_zero` 0.8 us of GPU time, against 7.45 judged.
    Before, a separate fill node ran first.
- **Router shapes on unchanged code:** m1 5.06 -> 5.03; m8 5.10 -> 5.17; m16 5.84 -> 5.41 (same lsk kernel, so the
  difference is noise).

Per load, board -> candidate:

| load | board | candidate | change |
|---|---|---|---|
| decode 1 | 1.320 | 1.320 | 0.0% |
| decode 16 | 1.240 | 1.256 | +1.3% |
| decode 32 | 1.223 | 1.241 | +1.5% |
| verify 1 | 1.667 | 1.652 | -0.9% |
| verify 16 | 1.152 | 1.165 | +1.2% |
| verify 32 | 1.091 | 1.097 | +0.5% |

The geomean recomputed from the two profiles is 1.2700 -> 1.2773. The verify 1 drop comes from o8, qkv8 and poo8, whose
code is identical in both files, so it is judge noise. The same table scored 1.282-1.290x in six other checks
(aa95f4ea, d3b6bc26, 882df745, 29b06066, daadb73d, d57f8bfd).

## Findings (all info, none blocking)
- **m1 (hygiene): dead code ships.**
  - What: about 300 lines of uninstantiated CUDA (`rk_kernel`, `rk::launch`, `rk::clusters`, empty `RK_VARIANTS`),
    plus `_rk_cands`, `_rk_sweep`, `RK_SHAPES` and `_rk_run`.
  - Cost: the nvcc build of the rk module takes 17 s of prepare just for the 5-line `rk_zero`.
  - Next freeze, optional: strip the dead code, or make `rk_zero` a Triton kernel that calls `gdc_launch_dependents`,
    which needs no nvcc.
  - This alone is not worth a re-check.
- **m2 (docs): the top docstring is stale.** Lines 2-16 still describe G's router (zeroed self-resetting workspace, no
  memset). The appended headers at 1820-1833 and 2284 do describe the PDL zero-fill path. This is cosmetic.
- **m3 (provenance): submit the right copy.** Submit dev/r5/cand_r3f1_frozen.py or its byte-identical pin
  h200/candidates/bf16_r5/round5/10_r3f1_frozen.py. Do not submit h200/candidates/bf16_r3/round3/10_r3f1_tmap.py: its
  extra comment line gives a different content hash, so it is not the checked file.
- **m4 (score expectation): the gain is inside the CI.**
  - Ranges: 1.277 [1.258, 1.296] vs the board's 1.270 [1.251, 1.289].
  - Where it comes from: the systematic part is the router, -0.4 to -0.55 us on m32/128/256. Expect about +0.5-1.5%
    on the geomean.
  - Possible duplicate result: TASK.md says "the same code again returns its earlier result". If that applies across
    check -> submit, submitting this exact file may post the 1.277x of b5810d1e rather than a fresh run. I did not
    verify this.
