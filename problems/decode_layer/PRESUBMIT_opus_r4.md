# Pre-submit review: cand_r4b_frozen.py (check e284fd065f2d4f09, 1.626x [1.602, 1.651])

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 11:12-11:50 UTC.
- **Board file:** cand_f1b_bf16nw.py (scored run c1efc65a6ada4892, 1.508x). The prior review of its parent is
  PRESUBMIT_opus_cand_f1b.md; everything since (round 3 lsk + cluster boundaries, round 4 MoE r8 + SL + SL-PDL) had no
  pre-submit review before this one.
- **Budget:** no okc check or submit spent; only read-only `okc status`. The candidate file was not edited.
- **Scratch:** /tmp/rev_r4b/ (logs, SASS dumps, race_drv.py, err_dist.py, run_*.sh).

## Verdict: CLEAN (no blocker, no major). 4 minor/info findings, none needs a check by itself.

- **Submit as is.** It beats the board (1.508x) on an exact-file check with hash MATCH. All four lessons check out:
  - **Lesson 1:** no FP32 copy of any BF16 weight.
  - **Lesson 2:** no predecessor-output load before the wait in any PDL kernel (sm_90a SASS, CFG-checked).
  - **Lesson 3:** the cp.async barriers are in place, and compute-sanitizer is clean on every new kernel: racecheck 0 hazards in 9 runs, memcheck and synccheck 0 errors.
  - **Lesson 4:** the span guards hold, and the judge-like replays had 0 bad in 2,600 (26 nearby/scored shapes x 100).
- **r4b or r4?** Choose r4b over cand_r4_frozen.py (1.622x). The SL-PDL ordering is proven in SASS and stressed. The sliding-shape gains on the SL-PDL buckets (d1s 88.6 -> 86.2 us, v1s 137.8 -> 134.0 us) are the only systematic difference. If reviewers prefer less new code, r4 is equally clean on every point below except the SL-PDL rows.
- **Minor findings (m1-m4):** two are cleanup for the next freeze and two are information only:
  - m1: a dead FP32 norm-weight path came back with the MoE r8 snapshot. It is unreachable.
  - m2: dead tuning code ships.
  - m3: pdl=True now also covers T > 256.
  - m4: the MoE K1/K2 activation loads are `.nc` under PDL. This was already in both board files, and SASS puts them after the wait.

## Hash proof: MATCH
- `python3 dev/okc_hash.py e284fd065f2d4f09 problems/decode_layer/cand_r4b_frozen.py` -> **MATCH** (status=done).
- File sha256 22bd5702...e96fc56d; mtime 10:40:08 UTC < job created_at 10:43:57 UTC (finished 11:11:32 UTC).
- The pinned copy h200/candidates/decode_layer/round4/40_cand_r4b_frozen.py is byte-identical (cmp).
- The fallback cand_r4_frozen.py also hashes MATCH against 222aae4a2cec4a42.
- cand_r4_frozen.py -> cand_r4b_frozen.py differs only in: the SL PDL patch (issue_kv lambda before
  griddepcontrol.wait, qkv reads as asm volatile ld.global.cg, launch attribute, wait_group 0 under PDL), the
  R5_PLANS block (qkv lsk PDL mode 2 at T1/8/16, sl_pdl at T1-32, pdl=True at bucket 256) and the TUNE5 code
  (flag False).

## Findings

### m1 minor (verified, rules-optics): dead FP32 (1 + post_norm_w) path came back with the MoE r8 snapshot
- **Where:** `GemmArgs.nw` is `const float*` again (:1166, "(1 + post_norm_w) fp32"), the SSQ epilogue reads it as
  FP32 (`__ldg(a.nw + row)`, :1700-1701), and host `mega()` passes `nw.data_ptr<float>()` (:2404). The board file
  had ported this dead path to BF16 (PRESUBMIT_opus_cand_f1b.md B1 fix item 3); the r8 snapshot (taken from the
  MoE board file cand_r8_f1cpa.py, which has the same dead code at :49/:1287) undid that.
- **Reachability: none.** `_ms_setup` sets `_ms_MVARIANTS[:] = []`, so `moe_mega` is never instantiated (the
  MVARIANTS table is a `{nullptr, ...}` placeholder) and nothing in the file calls `_ms_EXT.mega`. No FP32 copy of
  any BF16 weight is created: the only post_expert_norm tensor is `st["norm_w"] = ...to(torch.bfloat16)` (:2828),
  read as BF16 by `moe_combine` (1 + w formed in FP32 in-kernel) and by the (compiled-out) fused combine via `nwb`.
- **Why it matters:** a human reviewer grepping for "fp32 [HD]" next to a norm weight will flag it (lesson 1 has
  been caught 4x). It is not a violation.
- **Fix (next freeze, rides along with any other change):** delete `moe_mega`, `MegaArgs`, `grid_sync`, host
  `mega()` / `mega_max_blocks()` / `num_mvariants()` / `mvariant_info()`, their pybind lines, the SSQ epilogue and
  `GemmArgs.nw/ssq`. Same cleanup in the MoE track file.

### m2 minor (verified, process): dead tuning code ships
- TUNE, TUNE3, TUNE3B, TUNE3C, TUNE4, TUNE5, `_ms_TUNE`, `R4_MS_EXTRA` are each False and never reassigned (grep);
  `_tune*`, `_ab*`, `_graph_time` (CUDA events), `MKN_ALTS`, `SL_ALTS`, `LSK_SUBS`, `_over_guard` are unreachable.
- The judge log of e284 has only `[c1]/[sl]/[build]/[ms]/[lsk]` build lines, 21 `[warm] ... ok` self-check lines
  (no fallback) and one `[plans]` line: no `[tune*]` output, prepare_s 134 s.
- Same pattern as the board file (M2 there). Strip in the next freeze if convenient.

### m3 minor (info, perf/robustness): bucket 256 now runs with pdl=True, and so does every T > 256
- R5_PLANS[256]['pdl'] = True (TUNE5: 510.8 -> 503.8 us in-sweep). `_plan_for` returns plans[256] for every T > 256,
  so T in (256, 1024] (MS) and T > 1024 (Marlin + `_post_expert_kernel`) also chain with PDL now; k1pdl becomes
  active at T > 128.
- Structurally this is the board's T128 path (cuBLAS qkv/o/pooler/unpooler, Triton `_pdl` kernels that wait at
  their first instruction, FA3/Marlin launched without PDL), so no new ordering hazard. Covered locally by
  B32 q8 (T256) sliding/full and B64 q8 (T512) judge-like stress, 0 bad. T > 1024 is not exercised anywhere (no
  test/scored/nearby shape has it; Marlin is unavailable locally).

### m4 info (pre-existing, verified in SASS): MoE K1/K2 read their PDL predecessor's output with ld.global.nc
- `moe_gemm` loads x (K1, row_norm's output; K1 is PDL-launched in-layer via k1pdl) and inter (K2, K1's output)
  through `ldg_xx<XCG=false>` = `ld.global.nc` (:1208-1214). Formally, .nc data should be read-only for the whole
  lifetime of the kernel, and under PDL the producer is still running while the consumer is resident (this
  team's NOTES.md round-3 entry says the same).
- **Why it is safe here:** the CFG check shows these loads are only reachable after ACQBULK, in every variant.
  ptxas does hoist LDG.CONSTANT across ACQBULK in some kernels (the MoE track's r6 finding), but these loads sit
  behind the task-decode loop. Both board files (decode cand_f1b_bf16nw with k1pdl, MoE cand_r8_f1cpa) ship
  the same code. There were 0 bad replays in 2,600, and the judge's tests pass.
- **Hardening (next freeze, optional, costs a check):** instantiate the PDL-launched K1/K2 with XCG=true
  (`ld.global.cg`, already templated). Then a future ptxas cannot move them above the wait.

## Integrity / rules lens (diff vs board read hunk by hunk, 3022 diff lines)
- **Frozen:** every TUNE*/LAB flag False (m2). prepare does: weight prep (BF16 contiguous, router hi/lo, (1+w)
  norms rounded to BF16 as SGLang stores them, FP32 alpha/beta = SGLang's `precompute_coefficients`), Marlin bank,
  MS repack + build, lsk packs, transposed BF16 copies of pooler/unpooler (cublasT at T128), C1/SL/lsk builds,
  host occupancy queries, `_warm_plans` (correctness self-check vs SAFE_PLAN on synthetic ctx-600 inputs, no
  timing). Nothing input-derived is cached; `_SL_GEOM`, `_ms_OCCB` are keyed by shapes only.
- **Lesson 1 (weights):** no FP32 or wider copy of a BF16 weight. lsk packs are a lossless permutation (still BF16),
  `wT` copies are BF16 transposes, MS codes/scales are the MoE track's lossless permutation, MS global scales are
  FP32 (given FP32) x 256. post_expert_norm stays BF16 (only the dead m1 code mentions an FP32 variant).
- **Precision:** q stays f16 after RMSNorm+RoPE in SL (finer than E4M3), K/V e4m3->f16 exact, P f16; KV cache FP8;
  qkv/attention/inter activations BF16; y FP32; router lsk HILO = BF16 hi+lo, FP32 accumulate, FP32 out; NVFP4
  experts stay NVFP4. SL attends every key of the window (window/causal coverage was proven by simulation in the
  attention track's review, PRESUBMIT_opus_cand_r3_frozen.md; the kernel here is the same plus the PDL patch).
- **Forbidden stuff:** imports identical to the board (torch/triton/sglang/sgl_kernel, nvfp4 only on the local
  fallback); load_inline is the only build path; TORCH_CUDA_ARCH_LIST restored; no reference import, harness
  access, subprocess, network or timing in kernel_fn. Static checks on e284: flagged [], rejected [].

## Correctness / robustness lens

### Lesson 2: PDL load order (sm_90a SASS, nvcc 13.4, CFG-checked)
Built the exact CUDA sources of the file for sm_90a (r4/sass_pdl.py) and ran a CFG reachability check
(/tmp/presub_r8/sassan.py, plus a variant that removes only the `if (p.pdl)` skip edge for SL).

| kernel (launched with PDL in-layer) | memory ops reachable before ACQBULK | predecessor output read before wait |
|---|---|---|
| sl_kernel<false,8>, <true,8>, <true,16> (sl_pdl at T1-32, after qkv lsk mode 2) | seq, inv_freq, page table (LDG.CONSTANT), 30 LDGSTS of K/V cache rows < seq (incl. the BRA.DIV fallback copy), `@!PT LDS` padding | **0**: q cp.async, new-token k/v and gate loads (LDG.STRONG.GPU) all after ACQBULK |
| lsk_kernel, all 8 variants (mode 2 = wait first) | none | **0** |
| attn_bnd / ffn_bnd / row_norm (cluster boundaries) | 5 / 6 / 1 LDG.E.128 of alpha, beta, norm weights | **0** |
| moe_gemm K1 (k1pdl), all 5 gated variants | ids (5 LDG.CONSTANT; routing joined main before row_norm), smem ATOMS.OR, weight LDG.NA / 20 LDGSTS (CPA ring) | **0** (x after the wait) |
| moe_gemm K2, all 5 variants | ids, smem atomics, weights | **0** |
| moe_combine<true> | ids + topw (16 LDG.CONSTANT) | **0** (16 y loads LDG.STRONG.GPU after ACQBULK) |

- No global store reachable before the wait in any PDL kernel except SL's non-PDL path (not taken under PDL).
- Early trigger: lsk mode 2 triggers right after its own wait, exactly like every Triton `_pdl` kernel did in the
  board file; every PDL-launched kernel executes griddepcontrol.wait unconditionally before reading predecessor
  data, so completion stays transitive. The one grid that can finish without waiting (MoE K1/K2 when no token has
  a local expert: all CTAs `return` before the wait) reads/writes nothing downstream kernels depend on; checked
  the chain to ffn_bnd (s1 comes from attn_bnd, which the non-PDL pooler fully waited for).
- SL's pre-wait cp.async only touch cache rows < seq; the qkv GEMM writes no cache rows; SL itself writes the new
  rows (at cache_loc) after the wait, and other CTAs never read new rows from global (zero-filled, then the owner
  stores into its smem tile).

### Lesson 3: cp.async + barriers
- SL: `cp.async.wait_group 0; __syncthreads(); new-token smem store; __syncthreads()` present (the attention
  track's sync fix). Under PDL the K/V group is committed first and q second; `wait_group 0` before the in-place q
  rewrite (each thread rewrites only its own 16 B), so ordering is correct in both paths.
- MoE CPA ring: per-warp ring; `cp_wait<DSS-1>(); __syncwarp()` before cross-lane scale reads and `__syncwarp()`
  before refill; empty commit groups keep the count invariant. Only the owning warp reads its ring.
- compute-sanitizer (CUDA 13.4, RTX 5070 Ti):
  - **Setup.** I ran the exact frozen plans, with `--kernel-name` filters, through /tmp/rev_r4b/race_drv.py. It does prepare (incl. the `_warm_plans` runs of every bucket), then eager kernel_fn plus the reference check on 9 shapes:
    - B1 q1/q8 sliding;
    - B16 q1 sliding;
    - B4 q8 page 16;
    - B32 q1 sliding;
    - B16 ctx1250 q8;
    - B32 q8 sliding (T256);
    - B1 full;
    - B16 q8 full.
  - **racecheck: 0 hazards (0 errors, 0 warnings)** on sl_kernel, moe_gemm, moe_combine, attn_bnd, ffn_bnd and lsk_kernel. The MoE run includes the CPA ring variant (8,2,2,2,18): `_ms_smem_ok` is True at T128/T256 locally, so the ring really ran.
  - **SL was also forced** onto 16-warp verify configs n4, n2 and n8 on 4 extra shapes (B4 ctx1250 q8 ran n4x16 warps with PDL, the v16 H200 configuration). **0 hazards.**
  - **memcheck and synccheck** on sl_kernel and moe_*: **0 errors**. All 9 shapes PASS the reference in every pass.

### Lesson 4: span guards + judge-like replays
- SL_TABLE is used only when min(max_tok, window)/2048 is in [0.8, 1.25] (sliding work is bounded by the window);
  outside it, the attention track's heuristic, verify capped at batch 16 (else FA3). `_sl_geom` sizes smem and
  cluster size from shapes only (page-table capacity), verified feasible with cudaOccupancyMaxActiveClusters.
  AD/C1 tables keep their 0.8-1.25 guards (unchanged). MS table keyed by token bucket only.
- Local results (RTX 5070 Ti, dev/gpurun, every case eager + graph capture + fresh-input replay):
  - local_check tests (13) / scored (12) / nearby (7), `--graph`, seed 4321: **ALL OK** (32/32).
  - Judge-like stress (r4/stress.py, kernel_fn captured once, fresh inputs + 256 MB L2 flush + reference check on
    every replay), 26 shapes x 100 replays, seed 777000: **0 bad / 2600**. Shapes: B1 ctx 1/10/2047/2048(p16)/
    2049(q8), B2 80K, B3 1500 q8, B4 7000 q8 kv 1/64, B8 40K p64, B1 80K q8, B16/B24/B32 decode (40-80K agentic),
    B16 ctx1250 q8 (the shape that failed the attention board's race), B12 9000 p64 q8, B16 80K q8, B20 3000 p16 q8,
    B32 80K q8, B1 300K q8 p16, full B1 3000, B2 50K q8, B16 20K, B16 80K q8, B24 6000 q8, B40 4000 kv 1/64,
    B64 3000 q8 (T512). Routes: SL on every sliding T<=128 shape, C1 / FA3-fallback elsewhere.
  - Limits: locally SL collapses to <= 8-CTA clusters (99 KB smem, no 16-CTA clusters), so the H200's n16 (d1/v1)
    and n4x16-warp (v16) full-window geometries run only on the judge; the n8x16-warp verify kernel and the MoE
    CPA ring (smem fits at T128/T256 here) are exercised locally.
- **Error margins (judge e284 test phase):** sliding 0.05-0.12 of the bound (SL), full 0.40-0.71.
  - **The 0.71 on full B1 ctx3000 is seed noise, not a regression.** In 150 fresh seeds per shape (/tmp/rev_r4b/err_dist.py, max of the two error/bound ratios, local), candidate and board are identical on full layers:

    | shape | candidate median / p95 / max | board median / p95 / max |
    |---|---|---|
    | full B1 ctx3000 | 0.449 / 0.590 / 0.731 | 0.449 / 0.588 / 0.731 |
    | full B1 80K soft | 0.416 / 0.496 / 0.606 | 0.417 / 0.495 / 0.606 |
    | full B3 q8 outliers | 0.445 / 0.478 / 0.490 | 0.445 / 0.478 / 0.489 |

  - **Sliding layers get much safer:** B1 ctx10 max 0.276 vs the board's 0.792, because SL keeps q in f16.
  - **0 failures** in 1,200 seeds.

## Performance sanity (judge, e284 vs board c1efc65a)
All 12 scored shapes improve or tie in ratio: d1 1.692->1.985 / 1.636->1.807, d16 1.476->1.585 / 1.692->1.725,
d32 1.251->1.312 / 1.706->1.685, v1 1.709->1.948 / 1.666->1.803, v16 1.409->1.516 / 1.385->1.437,
v32 1.337->1.426 / 1.351->1.392. d32 full is the only lower ratio; it is within run-to-run noise (the same board
file scored 1.630 on d32f in run 3b1b9218; r4/r4b runs give 1.639-1.723).
