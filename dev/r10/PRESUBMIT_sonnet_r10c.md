# PRESUBMIT (Sonnet) — dev/r10/cand_r10_c.py (bf16_proj, r3f1 base + lzk/lskc lossless 12-bit weights + 3 frozen cuBLASLt algorithms)

**Verdict: CLEAN.** No correctness, losslessness, race, PDL, rules or frozenness defect found. Two LOW items (one stale comment, one
build-failure fallback that is slower than the board path but is not a generic path) and four INFO items; none blocks submission.
Reviewed 2026-10-26 (CET) on the local RTX 5070 Ti (sm_120) plus static sm_90a analysis; no `okc check` or `okc submit` was run;
the reviewed file and every existing file are untouched (all scripts and logs are in `/tmp/rev_bf16_r10c/`). I did not read
`dev/research/kimi_presubmit_bf16_r10*.md`.

## 0. Identity and delta
- `python3 dev/okc_hash.py 1adda86368324533 dev/r10/cand_r10_c.py` prints `MATCH job=1adda86368324533 ... status=done`; `md5sum` = ded9848d99c32f427bbe23f660283c27.
- Judge log of that run (`dev/r10/profiles/cand_r10_c.1adda86368324533.log`): `[lzk-table]` all 8 entries adopted, `[cz-table]` qkv16 C138 S4,
  `[lt] poo128 / poo256 / qkv128: lt` (err 9.9e-05 / 2.1e-04 / 9.4e-05 vs F.linear 2.1e-04 / 2.1e-04 / 1.3e-04), `[prec]` bad 0 everywhere,
  `[prepare] 83.6s` (builds: lsk+lskc 22.3, rk 17.1, lzk 18.2, lt 11.3).
- `diff` against the board file `dev/cz7/cand_cz7_f3.py` (CLEAN by Opus and Kimi): 6 hunks. Docstring; `LSKC_WEXP_MIN/MAX` + a 4-line window-position guard in
  `_lskc_pack` (cand:2989, 3045-3048); the lzk section (cand:3403-4202); the tables (cand:4203-4216); the lt section (cand:4220-4539).
  The board's 7 other lskc table entries are removed (they are replaced by lzk). Everything else (r3f1 base, lsk, lskc kernel, rk/tmap, Triton) is byte-identical.
- The lzk core section equals `dev/r10/lzk_core_final.py` = `dev/r9/lzk_core_final.py`. Against the Opus-reviewed `dev/r7/lzk_core_final.py` it differs only by variant 19
  (compiled, not in the table) and the window-position guard.

## 1. Lossless storage — independent decoder, own scripts (`lossless.py`, `decoder.py`; 365 checks, 0 failures)
My decoder is written from the PTX m16n8k16 A-fragment layout and the kernels' x-load addressing
(row = 16*rb + g + 8*((e>>1)&1), col = 64*ch + 16*t + 4*i + 2*(e>>2) + (e&1), high byte = sign<<7 | (code&7)+Q). It does not call `_lzk_frag`,
`lzk_decode`, `_lskc_decode_mirror`, `_lzk_verify` or `_lskc_pack`'s mirror. Exceptions are expanded from the stored records (CSR row starts for lzk,
`off` ranges for lskc, and the K-split rank range of each lskc entry is checked).
- **(A) Real weights**, `reference.generate_weights` seeds 5151, 1234, 20261026, all 4 BF16 layers (94,371,840 elements per seed): planes + records decode to
  the original bits for **every element**: 0 mismatches for lzk, and for lskc at geometries (32,4) [the one used], (16,3), (32,2), (16,1). The exception coordinate
  set equals exactly the out-of-window set (no duplicates, no extras), every placeholder equals Wa = 2^(2Q-127) (bits Q<<8), in-window values exact.
  Q = 54 on every layer and seed; exceptions qkv 2599-2641, o 964-1010, pooler 4544-4640, unpooler 3195-3302. Size 12.04 b/w (qkv, pooler), 12.08 (unpooler), 12.31 (o).
- The same decoder run on the **arrays `kernel_fn` actually uses** (`state["lz"]`, `state["lc"]` after the real `prepare()`): 0 mismatches (4 arrays, `replay.py`).
- **(B) All 65,280 finite BF16 bit patterns** (4,096 in-window + 61,184 out-of-window, coverage asserted) in a 16384x512 matrix, 60 exceptions per 16-row block, at windows
  Q = 14, 22, 54, 63 (both ends of the allowed range): lzk and lskc ((32,4), (16,3), (32,1)) decode with 0 mismatches; `_lzk_verify` passes. Includes +-0, subnormals, tiny and huge normals.
- **(D1) The real kernels, one-hot x over EVERY input column** (x = +-2^(3..7), output compared with bf16(W[:,c]*x)): the 8 frozen lzk entries at their bucket m and two nearby m
  (Z2 S1 m1; Z0 S1 m2,5,8; Z5 S1 m9,13,16; Z39 S2 e m17,24,32; Z17 S3 m1 and m2,5,8; Z36 S1 e m9,13,16; Z39 S1 e m17,24,32) and lskc C138 S4 m9,13,16, on the 3 real
  weight sets: 69 sweeps (up to 8192 launches each), **0 mismatches**. The only bit-level differences are the sign of zero for 3 pooler / 1 qkv weights that are exactly +-0
  (accumulator starts at +0; plain MMA does the same; numerically equal, as in the cz7_f3 reviews).
- **(D2) the real kernels on the all-pattern matrices**, every lzk variant used (0, 2, 5, 17, 36, 39) x S 1-4 x evict x m (1, 8, 16, 32 where allowed) = 168 sweeps, and lskc C138
  x S 1-4 x evict x m = 32 sweeps, at Q = 14, 54, 63: **600 sweeps, every column, every pattern, 0 mismatches**.
- **Exceptions are BF16 bits, not FP32 values.** lzk: `rec` is int32 [N/16, 160]; value slots hold `w.view(int16) & 0xFFFF` (cand:3960), `_lzk_verify` rejects any slot with bits above 16
  (cand:4004-4005), the kernel widens with `<< 16` in registers (cand:3452). I checked that the upper 16 bits of all 64 value slots of every 16-row block are 0 on all real and test
  matrices, and that unused slots are all 0. lskc: `ent` = `col << 16 | BF16 bits` (cand:3101), exception source `vals` is bf16, planes are uint8, `neg_wa` is derived metadata.
  No FP32 copy of any BF16 weight is kept anywhere (state holds BF16 weights, uint8 planes, int32 records, the BF16 transposes the base already had, and the router's FP32 + hi/lo as allowed).
- **Window guard** (`-100 <= 2Q-127 <= 0`, i.e. Q 14..63) for both formats: q = 13 and 64 rejected ("window position"), 14 and 63 accepted, 5 and 100 rejected; the same on the
  scaled-weights `prepare()` runs below. Other guards: non-finite (inf, -inf, nan) rejected by both; rate 7.3e-3 rejected; lzk 64 exceptions in one 16-row block accepted (decodes exactly) and 65 rejected;
  lskc 256 per (row tile, K split) group accepted, 257 rejected (geometry unusable -> plain); k % 64 and n % 16 guards.
- **Held-out style weights, full `prepare()` + judge-like replays** (`robust.py`, 9 variants, 2,322 checked replays, all OK): x4 and x1/16 (Q 55 / 52, compressed), zeros 3e-4
  (pooler / qkv rejected at 77 / 81 exceptions in a block, unpooler 48/block compressed), Laplace (compressed, 53/block), dead 16-row block, 1% of weights x 2^30 and 0.5% x 2^-30
  (all plain), x2^-100 (Q=4, 2Q-127=-119 -> plain on lzk and lskc), x2^30 (Q=69, +11 -> plain), inf / nan in qkv / pooler (plain; the other layers keep their compressed entries).
  In every case the layer falls back to its plain incumbent and `kernel_fn` passes `check_implementation` against those weights.

## 2. PDL ordering
- **lzk, lskc, lsk are not PDL-launched.** `launch()` (cand:2876-2891, 3768-3783) sets only `cudaLaunchAttributeClusterDimension` (and only for S > 1); there is no
  `griddepcontrol` and no programmatic-serialization attribute anywhere in cand:2594-4539. I cross-compiled the extracted `_LZK_SRC`, `_LSK_SRC`, `_RK_SRC` for
  `sm_90a` with nvcc 13.4 and dumped SASS (`/tmp/rev_bf16_r10c/sass/*.sass`): **0 ACQBULK, 0 PREEXIT** in all 7 lzk kernels (+ the decode kernel) and in all 40 lsk/lskc instantiations.
  ptxas: lzk kernels 64-128 regs, 0 stack, 0 spill; lskc C138 (the only reachable lskc variant) 76 regs, 0 stack, 0 spill, 0 LDL/STL.
- The only PDL pair in the file is inherited unchanged from the board file: `rk_zero` (CUDA fill, `griddepcontrol.launch_dependents` at its start; SASS has one PREEXIT) followed by the Triton
  `_tmap_kernel` with `launch_pdl=True` and `tl.extra.cuda.gdc_wait()` before the atomics (cand:2290-2341), used for router m 32/64/128/256. I re-compiled the 4 frozen configs for sm_90
  (`tmap_sass.py`): in every one the SASS `ACQBULK` precedes all `REDG` (16/32/64/64 reds) and there is no LDG/STG before it (the pre-wait memory ops are TMA loads of x and W, which no kernel in
  the graph produces). The CUDA GEMM launch with the PDL attribute (cand:2123-2127) is unreachable: `RK_VARIANTS` is empty (cand:2169).

## 3. cp.async and barriers
- Only lzk GM1 uses cp.async (variants 0, 2, 5, 17; GM2 variants 36, 39 and all of lsk/lskc use none; the rk cp.async ring is dead code). In GM1 the `cp.async.wait_group 0` (cand:3698) is
  followed by an unconditional `__syncthreads()` (cand:3699) before `fix()` reads `px/pw/pcol/prp`. SASS confirms: in each of the 4 GM1 kernels `DEPBAR.LE SB0,0x0` is followed by `BAR.SYNC`
  with no LDS in between. lskc/lzk cluster paths: `barrier.cluster.arrive.relaxed` at entry, `wait` before the DSMEM stores, `arrive.release/wait.acquire` before rank 0 reads; the DSMEM
  region, the per-warp `red` region and the patch area are disjoint (cand:3507-3512, 3744).
- **compute-sanitizer** (CUDA 13.4, `san_driver.py`: 256x1024 weights with up to 50 adversarial exceptions per 16-row block incl. +-0, subnormals, 1e-30, 1e30; every functional result also asserted
  against FP64 and probe rows exact): lzk variants {0,2,5,17,36,39} x S {1,2,3,4} x evict {0,1} x m, lskc C138 x S {1,2,3,4} x evict x m.
  memcheck (unfiltered, m = 1,5,8,13,16,21,32): 288 + 56 launches, **0 errors**. racecheck (`--racecheck-report hazard`, filtered to the lzk/lsk kernels, m = 1,8,16,32): 168 + 32 launches,
  **0 hazards**. synccheck: **0 errors**. Positive controls (a mutated copy of the lzk source built under another module name): removing the `cp.async.wait_group` is reported as
  "RAW hazard detected (invalid memcpy_async synchronization)" (99,400 errors), removing the `__syncthreads` after it as RAW hazards (1,004,576 errors), so racecheck does see this bug class here.
  Racecheck is a CTA-local shared-memory tool: the DSMEM ordering above rests on reading plus the 0-mismatch cluster sweeps (D1 at the frozen S = 2 and 3 entries and lskc S = 4; D2 at S = 1-4 for every variant), not on racecheck.

## 4. cuBLASLt module (cand:4220-4539)
- **Exact m only.** `_run` for an `lt` choice falls back to the incumbent (`lt_inc`) unless `x.shape[0] == mm`, x contiguous and `n` equals the weight's N (cand:4413-4416). The incumbents are exactly the
  board's entries (judge log: poo128 cublas_t, poo256 cublas_t, qkv128 addmm). Local test with algorithms valid on sm_120 written into `LT_FROZEN` in memory (`lt_local.py`, rebuilt through the
  candidate's own `lt_algo_build` / AlgoCheck / `_lt_err`): `lt_gemm` was called exactly once at pooler m128, pooler m256, qkv m128 and **zero** times at m 65, 100, 127, 129, 200, 255, 257, at qkv m256 and
  at every unpooler / o shape; 36 shapes x 12 judge-like replays per run (graph captured once, fresh normal/outlier inputs, cold L2, `check_implementation`), 0 bad replays in all three runs:
  `lt_local.log` (the one "PROBLEM" there is pooler m256 bypassed by `prec_alt`, INFO-3), `lt_local2.log` (prec_alt removed in the test, non-split algorithms, all ALL OK) and `lt_local3.log`
  (FP32-reduction split-K, `k2r2`, workspace 2.4-8.4 MB, ALL OK).
- **Prepare gate.** The shipped Hopper algorithms are refused cleanly by AlgoCheck on sm_120 (`lt_algo_build` returns an empty blob, no exception, incumbent kept), and an LT algorithm that reduces in BF16 is
  refused by the precision gate (`[lt] poo128: kept cublas_t (err 3.7e-03 > F.linear 2.0e-04)`), so the gate (`_lt_err`, cand:4436-4458: finite, rel err <= max(5e-4, 1.25 x F.linear), one-hot probe rows exact, run twice)
  works. Split-K algorithms with `reduction = 2` (FP32 compute type, like the three shipped) were adopted locally with err 1.3e-4 / 1.6e-4 / 1.8e-4.
- **Workspace.** One 32 MB buffer (cand:4499), size checked at every call against the algorithm's AlgoCheck requirement (TORCH_CHECK, cand:4355). Safe on one stream (sequential LT calls with different layers
  and a repeated call: results valid and bit-identical). It is not duplicated by `fork_state` (INFO-2).
- **No host sync / allocation in the timed path.** `torch.cuda.set_sync_debug_mode("error")` around an eager `kernel_fn` for all 104 shapes (and around graph capture in the LT test): no error. The timed LT call
  creates only the output (`torch.empty`); descriptors are cached in a `std::map` filled in prepare (`_lt_err`, warm-up); the handle and stream come from ATen. `_graph_time` (in-prepare timing) was called
  **0 times** in `prepare()` (counter wrapped around it).
- `dlopen(..., RTLD_NOLOAD)` + `dlsym` only look up cuBLASLt entry points of the already loaded library; nothing is patched (INFO-3).

## 5. Judge-like replays (`replay.py`)
kernel_fn captured once per shape, then 50 (scored) / 12 (nearby, tests) replays each with fresh `generate_input` (normal and outliers alternating), a 256 MB write before each replay, and the full
`reference.check_implementation` on the replay's output; all 5 layers.
- **Forced co-residency** (every compressed entry adopted through the module's own apply code, which includes its own bit-exact probe check: `adopted 9/9`): scored m 1, 8, 16, 32, 128, 256, nearby
  m 2, 3, 7, 9, 15, 17, 31, 33, 64, 127, 129, 255, 257, and the 9 judge tests (incl. m512 qkv outliers, m1000 unpooler outliers): **104 shapes, 2,388 checked replays, 0 bad**. The compressed kernels ran at
  m 1, 2, 3, 7, 8 (qkv Z17 S3, pooler Z0/Z2), 9, 15, 16 (qkv C138, pooler Z5, unpooler Z36), 17, 31, 32 (pooler Z39 S2, unpooler Z39).
- **Natural adoption** (the 70-SM card rejects the S > 1 clusters, so those entries keep their incumbents): 104 shapes, 1,044 replays, 0 bad.
- **Inputs the kernels do not take** (`fallback_test.py`): a misaligned base pointer (+2 B) and non-contiguous rows make the lzk / lskc paths fall back to the incumbent and stay correct; aligned views
  (+16 B) still use the compressed kernel. 21 cases OK; 11 more could not run only because the base file's Triton fallback config needs more shared memory than this 99 KB card has (the H200 has 227 KB).

## 6. Rules audit
- CUDA-graph capturable (captured and replayed above); no `.item()/.cpu()/print of tensors` in `kernel_fn`; all branches are on `m`, `layer`, `n`, tensor layout and pointer alignment, never on input values.
  Kernel-side data-dependent control flow depends on the weights only (record counts, GM2 ballots on weight-derived keys).
- Fresh inputs: no state derived from `data` (only synthetic x with fixed seeds in prepare, cleared `_LT_REF`).
- Activations/outputs BF16 (router FP32 as before); weights BF16 or smaller losslessly (section 1).
- Static scan of the file: no subprocess/os.system/socket/urllib/ctypes/inspect/sys.modules/eval/exec/pickle/threading, no `reference` import (the word occurs only in comments), no env access, no file reads or
  writes except `os.makedirs` of the `tempfile.gettempdir()` build directories used for `load_inline`. `dlopen`/`dlsym` occur only inside the LT C++ source. No timing patches or harness frames.
- Frozen: final values `LSK_TUNE`, `SK_TUNE`, `FIN_TUNE` (cand:1796), `RK_TUNE`, `LSKC_TUNE` (cand:4203) are False; the lean lzk and lt sections contain no sweep. The tables are the shipped ones; prepare only
  builds, packs, verifies and adopts (checks above), plus the base's `_prec_bad_ms` precision check.
- Native code only through `torch.utils.cpp_extension.load_inline` (lsk+lskc, rk, lzk: `-O3 -gencode sm_90a` on the H200; lt: host C++).

## 7. Prepare time and build failure
- Measured 83.6 s on the H200 (judge log), 102.6 s on a slow node (check B1, same code family); the four builds are 69 s of that. Each build is attempted once (`_LSK_ERR`, `_RK_ERR`, `_LZK_ERR`, `_LT["err"]`
  are cached), so a late nvcc failure costs at most the time of that one build; the worst case stays well under 300 s.
- Injected `load_inline` failures through the real `prepare()` (`fail_paths.py`; correctness of all 5 layers x scored m x 3 inputs = 90/90 in every scenario):
  - **lt** fails: poo128/poo256 `cublas_t`, qkv128 `addmm` = exactly the board path.
  - **rk** fails: `_post_prepare` returns before `RK_TABLE` is applied (no `[rk-table]` line), so the router m >= 32 keeps its Triton `TUNED_V2` entries, the same behaviour as the board file; nothing else changes.
  - **lskc/lsk module** fails: qkv16 C138 and all lsk entries disappear, the Triton incumbents run, lzk is unaffected (separate module).
  - **lzk** fails: see LOW-2.
  - all four fail: every shape runs the r3f1 Triton / cuBLAS tuned entries, all correct.
  No scenario routes to an untuned generic path, and none raises.

## 8. Issues
| # | Severity | file:line | Finding / how confirmed | Fix |
|---|---|---|---|---|
| 1 | LOW (comment only) | dev/r10/cand_r10_c.py:3429 | `constexpr int RECW = 160; // int32 per record: col | row_local << 16 [64], fp32 value bits [64], ...` — the comment says "fp32 value bits" but the slots hold the BF16 bit pattern (code at 3960, 3452; verified: upper 16 bits of every value slot are 0, `_lzk_verify` 4004-4005). A human reviewer grepping for FP32 storage (the r7 rejection reason) will see the contradiction. | Change the comment to "BF16 bit pattern (low 16 bits)". It changes the md5, so only worth doing if a new exact-file check is spent anyway; not needed for correctness. |
| 2 | LOW (performance only, conditional) | dev/r10/cand_r10_c.py:4203-4216 | If the lzk module fails to build, the 8 lzk shapes fall back to the r3f1 entries (lsk / Triton / cuBLAS), not to the board's lskc entries, because `LSKC_TABLE` here holds only qkv16 (the board file has 8, cz7_f3:3394-3404). `fail_paths.py lzk`: poo1/poo8/poo16/poo32/qkv1/qkv8 -> plain lsk or Triton, unp16/unp32 -> `cublas_t`, qkv16 keeps C138; all 90 correctness checks pass. Expected loss vs the board path is roughly the r3f1->cz7 gap (1.289x vs 1.342x board scores). Not a generic path, not a correctness issue; lzk built on the H200 in every judge run of this family (7 of 7 exact-file checks and the labs). | Optional: put the board's 7 other lskc entries into `LSKC_TABLE`; they are adopted before lzk, lzk then overwrites them where it is adopted, and they remain as the `lz_inc` fallback (+ about 100 MB for the extra planes, tiny prepare cost). Needs a new exact-file check, so I do not recommend it for this submission. |
| 3 | INFO | cand:4469-4493 vs 3347 / 4162 | `_lt_apply` does not `pop` `prec_alt` for an adopted LT key (lskc and lzk apply do). If the incumbent cuBLAS path is flagged imprecise at some m of the bucket, `kernel_fn` routes those m to the precise alternative instead of LT. Seen locally: on the 5070 Ti the m = 256 pooler call (flagged range 193..256) bypasses LT. On the H200 the `[prec]` line shows `bad 0` for poo128, poo256, qkv128. Safe (more precise path), performance-only. | none |
| 4 | INFO | cand:4499, 173-180 | The LT workspace is one shared buffer and `fork_state` does not copy it; safe for the judge's single-stream use, would race if two forks ran LT concurrently. | none for this problem |
| 5 | INFO | cand:4243-4262 | `dlopen`/`dlsym` is used to resolve cuBLASLt symbols from the already loaded library. Read-only lookup, no patching; the static checker accepted this exact file in check 1adda863. A strict human reading of "edits loaded modules" does not apply. | none |
| 6 | INFO | cand:3404-3860 | lzk stores each exception as two int32 words (col|row, BF16 bits in an int32 container) while cz7_f3 packs one int32 (col<<16|bits). Same information, 16 bits of value; about 100 KB total. | none (optional: pack) |

## 9. What stays uncovered (local card is an RTX 5070 Ti, sm_120, 70 SMs, 99 KB smem)
- **Nothing was executed on sm_90a.** Hopper evidence is static (cross-compiled SASS, ptxas) plus the judge log of check 1adda863 (9/9, all frozen entries adopted through their own bit-exact probe check,
  LT algorithms rebuilt and adopted). I did not re-run any H200 job.
- **The three shipped LT algorithms (id 66, tiles 21/135/28, 35 stages, clusters 4/5/7) cannot run here** (AlgoCheck refuses them on sm_120). The attribute-rebuild machinery, gate, exact-m dispatch, workspace
  and graph behaviour were exercised with locally valid algorithms (including FP32-reduction split-K); the Hopper algorithms' results and speed rest on the judge log.
- **Cluster co-residency of S = 3/4/2 entries** was forced (the filter is a speed heuristic); the clusters ran in waves locally. There is no inter-cluster dependency, so wave scheduling cannot deadlock.
- racecheck does not cover DSMEM / cluster barriers (above). sm_90a-specific hazards would have to be argued from the code and SASS, which I did for cp.async -> BAR.SYNC and the cluster barrier sequence.
- **No H200 timing, no nearby-shape speed measurement**: whether any nearby m is much slower than the board file on the H200 is not measured here. Structurally each bucket runs one kernel for all its m
  (grid rows scale with ceil(m/MT)), non-tuned m take the same incumbents as the board file, and LT only runs at m = 128 / 256.
- The `flashinfer` tinygemm (unpooler m 1/8) and `hpc` router paths do not exist locally (they are base code, unchanged from the board file); Triton configs that need > 99 KB shared memory (m=32 `tmap`, some
  fallbacks) could not run here; the tmap PDL ordering was checked in SASS only.
- The judge's pre-run static checker was not reproduced.

## 10. Artifacts (`/tmp/rev_bf16_r10c/`)
`common.py`, `decoder.py`, `lossless.py` (+ `lossless.log`), `san_driver.py`, `run_san.sh`, `run_san2.sh` (+ `san_mem.log`, `san_race.log`, `san_sync.log`, `san_ctl_nowait.log`, `san_ctl_nobar.log`),
`replay.py` (+ `replay_force.log`, `replay_natural.log`), `lt_local.py` (+ `lt_local.log`, `lt_local2.log`, `lt_local3.log`), `fail_paths.py` (+ `fail_*.log`), `robust.py` (+ `robust_*.log`),
`fallback_test.py` (+ `fallback.log`), `sass_extract.py`, `tmap_sass.py`, `sass/` (cross-compiled cubins, SASS, ptxas logs). All GPU jobs ran through `dev/gpurun`.

## Addendum (2026-10-26): `cand_r10_d.py` fixes LOW-1 and LOW-2 (Kimi rated LOW-2 MEDIUM)
`python3 dev/r10/mk_r10_d_fix.py` (new; calls `mk_r10.py` with the board's full `LSKC_TABLE` parsed from `cand_cz7_f3.py`, the unchanged r10_c lzk table and `_extra_b.py`, then fixes the `RECW` comment)
writes `cand_r10_d.py`, md5 f74a4c3d1d069750dafb74bcd6de4be0. Three hunks vs r10_c (comment at :3429, tail note comment :4202, 7 added `LSKC_TABLE` lines :4205-4212). With all builds OK
the adopted route of every shape is identical to r10_c (only the `lz_inc` fallback for inputs lzk refuses changes to the board's lskc entries); with an lzk build failure the whole 35-key dispatch table equals
cz7_f3's; each single lzk check failure lands on that shape's board lskc entry. Replays (2,388 normal, 2,388 injected), bit-exact sweeps over the board lskc configs, and sanitizers on them all pass.
Details were returned to the coordinator; logs are in `/tmp/rev_bf16_r10c/d/`.
