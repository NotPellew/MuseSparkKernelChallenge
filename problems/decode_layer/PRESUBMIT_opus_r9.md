# Pre-submit review: cand_o9h_frozen.py (check 714d4becfd0c4a6d, 1.684x [1.659, 1.709])

- **Reviewer:** Opus pre-submit agent, 2026-10-25, 02:10-02:45 UTC.
- **Compared against:**
  - the board file cand_r4c_frozen.py (scored run ebcf905a, 1.632x);
  - tonight's r8 file cand_o8a_frozen.py (84932a15, 1.672x; PRESUBMIT_opus_r8.md CLEAN).
- **Earlier reviews:** none of the o9 files (o9b, o9g, o9h) had a pre-submit review before this one. The attention track's WV9 (cand_r9_frozen_b.py) has none either. So this review covers the whole o8a -> o9h delta, and it is the first independent read of the WV9 kernel.
- **Budget:** no okc check or submit was spent. Only read-only `okc status` was used, and the candidate file was not edited.
- **Scratch files** are in /tmp/rev_o9h/:
  - SASS and res-usage: `*_sm90a.sass`, `*.res`;
  - analysis scripts: `prewait.py`, `sassan.py`;
  - logs: `run/` (stress, stress2, race_wv9, memcheck_wv9, sync_wv9, tests, nearby);
  - drivers: `run_stress*.sh`, `san_drv.py`, `build_sass.py`.

## Verdict: NEEDS FIX. One blocker (prepare time); the code itself is clean

Do not submit cand_o9h_frozen.py as is. The kernels, plans and routes are clean against lessons 1-7. The blocker is that the file's prepare() took 294.2 s of the judge's 300 s limit.

The fix is the implementer's cand_o9i_frozen.py. Its kernels, plans and routes are byte-identical to o9h; only the build structure changes (see B1). It still needs:
1. one exact-file check, with prepare_s around 180-200 s and the "[csl2]"/"[swv] ... one module" lines in the log;
2. a short review of its 109-line build diff.

Everything verified below carries over to o9i.

If no check slot is left, cand_o9g_frozen.py (1.693x, prepare 256.7 s on a slow node, 43 s margin) is the safe submit.

## Hash proof: MATCH
- `python3 dev/okc_hash.py 714d4becfd0c4a6d problems/decode_layer/cand_o9h_frozen.py` returned **MATCH** (status=done).
  - sha256 8eca314f...4af8 is the same for this file and the pinned h200/candidates/decode_layer/round9/12_cand_o9h_frozen_wv9.py.
  - The file's mtime is 01:34:29 UTC, before the job's created_at of 01:35:54 UTC.
- o9g is also a MATCH against 2b12eb58eb4d4f6b.
- Judge result: 13/13 tests passed, checks flagged [] and rejected [].
- Log of that run:
  - "[wv9] built in 37.2s (wgmma)";
  - all 8 "[a9] ... ok" lines, including T8f/T128f/T256f wv9;
  - "[lt] T256 o: lt; T256 pooler: lt; T256 qkv: lt".

## B1 BLOCKER: prepare_s 294.2 s against the 300 s limit
TASK.md says prepare "runs once, untimed, for up to 300 s". O9-10's setup record shows prepare_s = 294.208 s.

**Build times in that run (judge):**

| build | s |
|---|---|
| c1 | 41.9 |
| sl | 37.9 |
| sl2 | 39.1 |
| wv8 | 37.5 |
| wv9 | 37.2 |
| ms | 49.8 |
| lsk | 21.9 |
| lt | 13.9 |
| **total** | **279.2** |

The a9 gate, cuBLASLt checks and warm-up take the remaining ~15 s.

**The judge nodes fall into two classes.** Taken from all ten o9 result JSONs:

| node class | c1 build | sl build | runs |
|---|---|---|---|
| fast | 34.5-36.5 s | 30.9-32.2 s | O9-1/2/3/6/7/9 |
| slow | 41.5-42.9 s | 36.9-37.9 s | O9-4/5/8/10 |

O9-10 ran on a slow node. On slow nodes, o9h lands at about 292-297 s, a margin of 1-3%. The status JSON has `"dedicated": false`, so CPU contention on the node can push it over.

**PREP_GUARD_S = 360 does not help.** It gates only the a9 self-check, after all 8 builds have already run unconditionally.

**Fix, already built: cand_o9i_frozen.py (md5 4e054ab0).** I spot-checked the diff:
- `diff` is 109 lines: `_swv_module` (SL v1 + WV8 + WV9 as one load_inline), `_csl2_module` (C1 + SL2), `_build_ok` budgets (185 s for sl2/wv8/wv9 separate builds, 245 s for lt), PREP_GUARD_S 280, and the prepare call order.
- All 20 source strings (CUDA, host, decl) are byte-identical to o9h, by AST extraction. The flags are the same: SL v1, SL2 and WV8 already used `-O3 -gencode` only. The one change is that C1 goes from sm_90 to sm_90a; the implementer compared that SASS and found it identical.
- Notes for o9i's reviewer:
  - **Worst case: both combined builds fail on the judge.** Then about 80 s are wasted, but the budgets still hold prepare under 300 s:
    - c1 + sl run unconditionally (~160 s cumulative);
    - sl2 starts below 185 s;
    - wv8/wv9 and lt are skipped;
    - ms + lsk bring it to ~271 s;
    - the gate (guard 280) and warm-up end at ~285 s.

    A deterministic failure would show in the exact check anyway.
  - Expected slow-node prepare: about 294 - 3 × 38 ≈ 180-190 s.

## What changed vs o8a (the r8 file), hunk by hunk
`diff cand_o8a_frozen.py cand_o9h_frozen.py` has 12 hunks and 3,724 lines. The `[plans]` line differs from o8a's only by:
- `unp=...ep1` at T16/T32: lsk PDL mode 1;
- `qkv/o/pool=LT0` at T256: cuBLASLt.

All other plan fields are identical. Source strings `_ms_CUDA_SRC`, `_ms_HOST_TMPL`, `_C1_CU`, `_SL_CU`, `_LSK_SRC` and `_BND_SRC` are byte-identical to o8a. New code:

1. **o8e: unpooler lsk PDL mode 1 at T16/T32.** O8E_PLANS; the lsk source is unchanged.
2. **o9b: a9 routes on the bucket's scored (batch, q_len) only,** with page 1, tp8 heads, RoPE iff sliding, and span 0.8-1.25x of 2048 or 83000. Routes:
   - T1f SL-full (sl2 ncl 132);
   - T8s WV8 v3 (fused prologue);
   - T32s sl2 n7 push;
   - T128s sl2 n6 w16;
   - T256s sl2 n7 + PDL.

   Sources:
   - `_SL2_CU` is the attention board's SL v2 plus the layer PDL patch (`diff` read: K/V issue before `griddepcontrol.wait`, then q rows, new k/v and gate rows via cp.async / `ld.global.cg` asm volatile; PDL refused with ncl > 1).
   - `_WV8_CU` is the attention r8 source plus `WV8_CASE(3)`.
3. **o9d/o9g: cuBLASLt for T256 qkv/o/pooler.** Algorithms are frozen by config attributes. Prepare rebuilds them, checks them against F.linear, and routes them only at exactly 256 rows. The host code is dlsym-resolved and compiled as C++ via load_inline.
4. **o9h: WV9 on full verify.**
   - T8f s132 (64,6,2,1,0), falling back to the o9b wv8 route;
   - T128f s8 and T256f s4 (128,4,2,0,0).

   `_WV9_CU` and `_WV9_DECL` are byte-identical to problems/attention_decode/cand_r9_frozen_b.py (check c94d30f8, 1.985x). In the layer the chain is: plain qkv GEMM -> `_qkv_post_kernel` (PDL, waits first) -> wv9_kernel (`<<<>>>`, never PDL) -> wv_merge (PDL) -> o GEMM.
5. **Gate and fallback plumbing:** `_a9_choice` and `_a9_gate` (wv9 unusable -> `_fb`, gated the same way; the loop terminates because `_fb` is cleared), `_fallback_chain` clears a9_s/a9_f, and TUNE11 is a stub.

## Lesson 1 (weights): clean
- The new code stores no weight. The only new allocations are:
  - per-call FP32 attention partials (ws/wsl) in the graph pool;
  - q8 (E4M3, as FA3);
  - the 32 MB cuBLASLt workspace.
- cuBLASLt reads `state["qkv_gate"|"o"|"pooler"]` as given, in BF16.
- Everything else (router hi/lo, BF16 (1+w), the cublasT transposes) is the board's, reviewed before.

## Lesson 2 (PDL): clean
I compiled the exact extracted sources with nvcc 13.4 (`-O3 -gencode sm_90a`, torch headers). `prewait.py` lists every memory instruction on a CFG path from entry to ACQBULK.

| kernel (sm_90a) | before ACQBULK | verdict |
|---|---|---|
| wv9::wv_merge | 1 LDG.E.CONSTANT (vsc), 2 LDG.E.64 (gate rows from p.qkv) | OK: the gate rows are the qkv GEMM output (below). ws/wsl reads come after the wait (ld.global.cg). |
| wv9_kernel (both configs) | no ACQBULK; PREEXIT at entry | OK: launched with `<<<>>>`, so stream-ordered after `_qkv_post_kernel`, which itself waits for the GEMM. |
| wv8::wv_merge | 2 LDG.E.64 (gate) | OK, same argument (wv_kernel<3>/<25089> are `<<<>>>`). |
| sl::sl_kernel, 4 instantiations | seq, ksc, vsc, invf (LDG.CONSTANT), 3+1 page-table LDG.CONSTANT, K/V LDGSTS (kc/vc rows < seq), smem/mbarrier ops | OK: inputs only. The new k/v rows, q rows and gate rows come after the wait. |
| sl::sl_merge | 1 LDG.CONSTANT, 2 LDG.E.64 gate | OK: sl_kernel with ncl > 1 is never PDL-launched (TORCH_CHECK). |
| lsk::lsk_kernel, all 8 instantiations, both PDL paths | LDG.E.NA.128.CONSTANT (weights only) | OK: x (the MoE output) goes through asm-volatile `ld.global` after the wait. |

- Mode 1 now lets ffn_bnd launch while the unpooler is still running. ffn_bnd's pre-wait loads are alpha, beta, wpost and wnext (prepared state/weights; source read). f and s1 come after its wait, so this is OK.
- The gate-row reasoning: wv9_kernel starts only after `_qkv_post_kernel` has completed, and that kernel's own `griddepcontrol.wait` guarantees the qkv GEMM is complete and flushed. wv_merge cannot start before wv9_kernel has started.

## Lesson 3 (async copies, barriers, sanitizers): clean
**WV9 source read in full.** One CTA per (split, request), 384 threads:
- WG0: warps 0 and 3 are loaders, warps 1-2 are transposers.
- WG1 and WG2 are consumers, one kv head each.

**Barrier counts:**

| barrier | init count | arrivals |
|---|---|---|
| landed | 32 × NLD = 64 | `cp.async.mbarrier.arrive.noinc` per loader lane |
| full | 32 × NTR = 64 | transposer threads |
| empty | 256 + 64 | consumer and transposer threads, once each per tile in both MODE 0 and OVL |

All three match their arrivals.

**Phases:**
- The loader waits on empty with parity `(k/ST - 1) & 1` for k >= ST.
- The transposer and consumers wait on landed/full with parity `(k/ST) & 1`.

**WAR on V^T:** the transposer rewrites V^T[s] only after landed(s) for the next round. That requires the loader's empty(s) wait, which in turn requires all 256 consumers to have released s after `wgmma.wait_group 0`.

**OVL mode:**
- `wait<1>` retires QK(k) before softmax(k) touches s.
- `wait<0>` retires PV(k-1) before rescale and pack overwrite o and pa.
- `static_assert(ST >= 2)` enforces the two-stage requirement.

**Q tile:** cp.async into slot 0 before tile 0. It is tracked by landed(0) and reaches consumers through the transposers' full(0) arrive, with a consumer `fence.proxy.async` after every full wait.

**Zero-fill and empty splits:**
- Rows past seq+L have pv = -1, so src-size 0 and zero-fill, on a valid address.
- Empty splits give l = 0 and lse = -inf; the merge weights them 0.

**Every key** in [0, seq+j] is attended, with causal masking per row.

**Smem budget:**
- BN64 ST6 needs 156,840 B;
- BN128 ST4 needs 205,944 B.

Both are under 227 KB, with 1024-aligned tiles and 8-byte-aligned barriers.

**SASS:**
- QGMMA.64 (FP8 wgmma), FENCE.VIEW.ASYNC.S, ARRIVES.LDGSTSBAR and USETMAXREG are all present.
- REG 168 and 0 LDL/STL. The setmaxnreg split of 56 × 128 + 224 × 256 = 64,512 fits in 64K.

**compute-sanitizer** (CUDA 13.4, 5070 Ti, exact file, filter `kns=wv`). Cases:
- B1 q8 full ctx 20K, spread mixed (T8f route);
- B16 q8 full ctx 20K, spread mixed (T128f; seq 2,954-46,407);
- B32 q8 full ctx 70K, spread agentic (T256f).

The a9 gate's eager runs of every route ran under the tool too.

| tool | build | result |
|---|---|---|
| racecheck | WV9 rebuilt with `-DWV_EMU -DWV9_SYNC_LOAD` (sanitizer-visible mbarrier ordering) | **0 hazards** |
| memcheck | the file's own cp.async emulation build | **0 device errors**. The 2 reported errors are Triton `loadBinary` cuFuncSetAttribute(17) host-API errors (backtrace: cuda_utils.so), the same as in every earlier review. |
| synccheck | the file's own cp.async emulation build | **0 errors** |

This agrees with the implementer's o9h racecheck, memcheck and synccheck at the three scored route shapes.

**Limitation (info i2):** locally WV9 runs its WV_EMU path:
- mma.sync instead of QGMMA;
- no setmaxnreg;
- ST 3/1 instead of 6/4 (`_cid9`).

The real sm_90a path is proven only on the H200. Every timed call of v1f, v16f and v32f is reference-checked by the judge in this problem (O9-10) and in the attention problem (c94d30f8, bfec3e8c), and the a9 gate checks it in prepare.

## Lesson 4 (span/shape guards, judge-like replays): clean
**Harness:** o9/stress9h.py. kernel_fn is captured once; every replay gets a fresh input, a 256 MB L2 flush and a reference check. Seed 917000, 100 replays per shape.

**Result: 23 shapes, 0 bad in 2,300** (run/stress.log, run/stress2.log).

| route taken | shapes |
|---|---|
| wv9 (11) | B1 q8 full ctx 66.5K outliers, 103.5K kv 1/64, 80K soft, 20K mixed (~36% of the draws leave splits empty); B16 q8 full 20K mixed, 18K mixed outliers; B32 q8 full 67K agentic outliers, 21K mixed kv 1/64 |
| board route (`_attention`), as designed (6) | B1 q8 full 60K (below span); B8 q8 full 80K (not a scored batch); B16 q8 full page 16; B16 q8 full 103K agentic (pt width 110.7K > 1.25 × 83K); B16 q8 full 80K mixed (pt width 4 × ctx); B32 q8 full 50K; B31 q8 full 80K |
| sl2 (5) | B1 full 20K mixed and 70K outliers (SL-full); B32 sliding 80K; B16 q8 sliding mixed; B32 q8 sliding kv 1/64; B32 q8 sliding ctx 2000 |
| wv8 v3 (1) | B1 q8 sliding 80K |
| c1 (1) | B16 full 80K |

One more case, B32 q8 full 80K mixed (pt width 320K), ran out of the local 16 GB GPU memory in the harness's input generation. That is a local limit, not candidate behaviour.

**local_check.py, exact file, `--graph`:** tests 13/13 ALL OK and nearby 7/7 ALL OK (run/tests.log, run/nearby.log).

**Guards:**
- a9 routes need the exact scored (batch, q_len) of the bucket, page 1, and pt width × page within 0.8-1.25x of the tuned span.
- `_wv9_usable` adds: full layer, q_len 1-8, ns <= 192, power-of-two page, no FUSE/TU bits, and a compiled config.
- LT applies at exactly M = 256 only, with a contiguous x.
- Nearby shapes outside these guards run board-reviewed code.

## Lesson 5 (rules, frozen): clean
- Every TUNE* and *_ADOPT flag is False, as are O8_MS_EXTRA and R4_MS_EXTRA. `_tune11` is a stub, and no lab or tune output appears in the judge log.
- WV9 VAR = 0, so there is no PROF, FUSE, TU or diagnostic bit. The WV8 variants 25089 and 3 have no PROF (256) bit. SL_PROF is undefined.
- Grep found no reference/checks import, subprocess, socket, os.system, frame access, network or timing patch. `torch.cuda.Event` appears only inside dead TUNE code.
- Native code goes through load_inline only. cuBLASLt is reached via dlopen(RTLD_NOLOAD) of the libcublasLt torch already loaded, which is host code in a load_inline module.
- Graph-capturable: no host syncs, no branching on values. Splits and seq lengths are read on the device.
- **Precision:**
  - q is rms(q) rounded to E4M3, which the rules allow.
  - P is E4M3 × 2^8, which is FA3's FP8 PV.
  - Accumulation, partials and merge are FP32. The cache stays FP8 and the output is BF16.
  - cuBLASLt runs FP32 compute with BF16 in and out, like F.linear.

## Lesson 6 (build-failure fallbacks): clean
| failure | route instead |
|---|---|
| wv9 build fails or is unusable | T8f: the o9b wv8 route (judge-checked in O9-2 and O9-8), then the board route. T128f/T256f: the board route. |
| sl2 or wv8 build fails | the board routes |
| lt build fails or an algorithm is rejected | the plan's previous cuBLAS choice |
| an a9 gate fails | `_fb`, then the board route |

No failure drops to a slower generic path.

## Lesson 7 (noise and ranking): the gain is real
Judge µs and paired ratio per shape:

| shape | board r4c | o8a | o9g | o9h |
|---|---|---|---|---|
| v1 f | 155.9 (1.777) | 147.0 (1.859) | 146.7 (1.937) | **134.9 (2.014)** |
| v16 f | 483.5 (1.440) | 479.8 (1.444) | 488.6 (1.438) | **457.5 (1.532)** |
| v32 f | 757.1 (1.417) | 760.9 (1.407) | 749.1 (1.440) | **700.5 (1.519)** |

- All three changed shapes fall outside every earlier o9 sample: v1f was always >= 136.8 µs, v16f >= 474.4, v32f >= 738.3.
- The 9 code-identical shapes drew slow in this run, for example d16s 157.0 vs 149.9 and d32f 369.7 vs 345.8. That is why the single score of 1.684x sits below o9g's 1.693x.
- Every o9h shape is at or above the board's ratio except v16s: 1.482 vs 1.514 on the board, but 1.521 in O9-8 with the same code there, so it is routing noise.

## Notes (none blocks once B1 is fixed)
- **i1 (perf, nearby shapes): WV9 also catches "mixed" spread at ctx about 16.6K-26K.** For that spread the page-table width is 4 × ctx + 8, which falls inside the span guard.
  - Request lengths there are log-normal (16 up to about 3.5 × ctx at B16), and WV9's split is a static per-request ns (8 or 4). The longest request therefore sets the time.
  - Correctness holds (400 replays, 0 bad). The H200 time against the FA3 h128 board route on these shapes is unmeasured, and FA3 has a similar static split, so a large regression is unlikely.
  - Suggest adding "B16/B32 q8 full ctx 20K spread mixed" to the attention track's robustness lab (L3).
- **i2 (coverage):** the local WV9 evidence is emulation (above). The QGMMA/setmaxnreg path has H200 evidence only from scored-shape timed calls (two problems) and the in-prepare gate.
- **i3 (invariant to keep): wv_merge and sl_merge read the gate rows before `griddepcontrol.wait`.** That is correct only because wv9_kernel, wv_kernel, and sl_kernel with ncl > 1 are never PDL-launched. A future PDL launch of any of them would make this a lesson-2 violation. Keep the `<<<>>>` launches, or move the gate loads after the wait.
- **i4:** the cuBLASLt workspace (32 MB) is shared by the T256 qkv/o/pooler. This is safe because all three run on the main stream. Any future side-stream lt GEMM needs its own workspace.
- **i5 (cleanup, as r8 i1):** dead TUNE3-TUNE8 code (with cuda.Event), MS_ALTS rows and the IL/BK templates still ship. None of it is reachable.
- **i6 (pre-existing, as r8 i6):** the `[warm]` T1 sliding/full kv1.0 rows are "inconclusive (ids0.00)" in the judge log. That is a routing near-tie, depends on the run, and is not a correctness signal.
- **i7:** `_a9_arch` reads the env var MOE_ARCH (meant for compile-only checks; unset on the judge). It is harmless.
- **i8 (accounting):** ~36% of the B1 mixed draws at ctx 20K leave WV9 splits empty (seq < 8,440). They stress the l = 0 / lse = -inf merge path, all 0 bad. The sanitizer draws themselves had no empty split.
