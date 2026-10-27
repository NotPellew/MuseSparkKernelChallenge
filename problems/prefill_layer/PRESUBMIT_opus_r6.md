# Pre-submit review: cand_r6_f2.py (check 9f1d82a361104f4a = 1.318x [1.298, 1.338], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 17:37-18:06 UTC.
- **Board file:** cand_r4_f4.py (scored run 15f2918c2d424fad = 1.284x [1.265, 1.303], rank 148).
- **Budget:** I launched no okc check or submit; I only ran read-only `okc status` / `okc leaderboard`.
- **Files:** I did not edit the candidate. Scripts and logs are in /tmp/opus_r6/:
  - sass_audit.py, sass90.txt, sass90a.txt
  - race.py, race_T40.log, race_big.log
  - judge_replay.py / runA.sh / runA.log
  - judge_replay_b.py / runB.sh / runB.log
  - smem.py

## Verdict: CLEAN

Submit `problems/prefill_layer/cand_r6_f2.py` as is. The pin `h200/candidates/prefill_layer/round6/06_cand_r6_f2.py`
is byte-identical, so either file works.
- No BLOCKER and no MAJOR finding.
- One LOW (coverage) and five INFO findings (§9). None of them needs a code change.
- LESSONS 1-5 all hold:
  - weights keep their precision;
  - the sm_90 / sm_90a PDL SASS is clean;
  - racecheck shows 0 hazards on all 9 configs, including bs up to 2048;
  - 1020 NaN-poisoned judge-like replays plus 66 eager calls on 24 nearby shapes, including the compaction and the
    second-stream paths, gave 0 bad results;
  - the rules lens is clean.
- I re-ran the hash after all tests and it still MATCHes.

## 1. Hash proof
- `python3 dev/okc_hash.py 9f1d82a361104f4a problems/prefill_layer/cand_r6_f2.py` -> **MATCH** (status done).
- sha256 of cand_r6_f2.py is ea29e0ba1e4e848fc03797ad020e1060c695af03e10a8b52b65397a0d58aca7f.
  - h200/candidates/prefill_layer/round6/06_cand_r6_f2.py has the same sha256.
  - PINNED.json agrees.
- File mtime 17:21:02 UTC is before the job's created_at (17:25:52 UTC). The job ran 17:26:43-17:31:05 UTC.
- Judge result:
  - checks ok, flagged [] / rejected [], flags [].
  - setup prepare_s 64.2 (limit 300).
  - Log: `[fx] build 52.1s sm_90 variants=18`, `self-test ok, worst rel err 4.74e-03, sf_fast=True`.
  - `[validate]` ok at T16384, T3012 and T753. No FALLBACK or default fallback happened.
  - The `[plan]` line equals the frozen TUNED.
- Alternative: `okc_hash 91172fa75fba410b cand_r6_f1.py` -> **MATCH**; sha256 ac7627de...f462f89 = the 05_cand_r6_f1.py pin.
- Board: `okc_hash 15f2918c2d424fad cand_r4_f4.py` -> **MATCH**, so the diff below is against the real board file.
- The CUDA strings `_FX_CUDA` / `_FX_HOST` / `_FX_PYBIND` are byte-identical (`==` on the parsed literals) to
  `CUDA_SRC` / `HOST_TMPL` / `PYBIND` of problems/moe_w4a16/cand_r14_fm.py (sha256 fcd6ff0d...). That file is the MoE
  track's reviewed (PRESUBMIT_opus_r5.md, CLEAN) and submitted r14_fm. The only new CUDA instantiation is one K2
  template variant, `moe_gemm<8,1,2,4,513,false,1,false,true>`, used only by config "b1024n4", which is not in the
  frozen table.

## 2. What changed vs the board (diff cand_r4_f4.py -> cand_r6_f2.py; f1 -> f2 is 120 diff lines)
- **+1950 lines (block):**
  - The verbatim r14_fm CUDA, host and pybind source.
  - The lossless repack (`_fx_repack_one`: E2M1 nibbles permuted into mma fragment order; E4M3 scale bytes
    permuted; codes of zero-scale groups zeroed, values unchanged).
  - `_fx_build` (load_inline, `-gencode=arch=compute_XY,code=sm_XY`, TORCH_CUDA_ARCH_LIST restored).
  - `_fx_prepare`: repack, smem attributes, self-test of every named config at T=300 and T=1100 against the torch
    reference, and an occupancy table for 18 variants x T=1..4096.
  - `_fx_pick`, `_fx_y` (K1 + K2), `_fx_run` (K1/K2/K3), `_moe_fused`, `_wsum_hf_kernel`, `_moe_hybrid_fx`, and
    `_lab_routing` (used by the self-test).
- **Dispatch:** `_moe_ours` gains "fu" and "hf". `_fmt_choice` prints them.
- **Tables:**
  - 753 = `('hf',128,q1,q2,'b256',512,132)`: all fused for T <= 512; above that, hot (>128 routes) experts go through
    dequant + quack and cold experts through K1/K2 on a second stream.
  - 3012 = `('hf',128,q1,q2,'b1024')`.
  - 16384 = the same hf, with cold-token compaction for T > 4096.
  - FALLBACK: 16384 -> qk (the board's 16K path); 3012 -> hy (the board's 3012 path); 753 -> no entry -> default
    SGLang Marlin (the board's 753 path).
- **Validation:** `_validate_one` adds a T=300 replay for an hf choice whose fu_max_t is >= 300.
  `_validate_frozen` routes fu/hf to the FALLBACK or the default when the extension failed to build.
- **prepare:** builds the fused path only if a TUNED or FALLBACK entry uses fu/hf. Any exception there sets
  `fx_ok=False`, and then validation falls back. LAB=False. `_lab` is not defined, so the `if LAB:` branch is dead
  and wrapped in a try.
- **Unchanged:** attention, router, routing kernel, boundary kernels, the T <= 8 unpooler slice, quack configs, and
  the dequant kernel are all as in the board file.

## 3. Rules / integrity lens
- **LESSON 1 (weights keep their precision):** I went through every new `state` entry.
  - `fx_w13_q` / `fx_w2_q` are int32 words that each pack 8 E2M1 codes (4 bits per weight, a bit permutation of the
    given bytes).
  - `fx_w13_s` / `fx_w2_s` are the uint8 E4M3 scale bytes, permuted.
  - `fx_*_gs` is FP32 `w*_gs * 256`. The given gs is FP32, so this is an exact power-of-two rescale.
  - `fx_zrow` is BF16 zeros. `fx_stream` and `fx_cfg` / `fx_sfgen` / `fx_sf_fast` are host objects.
  - **No BF16 weight gets an FP32 copy.** `post_expert_w` stays BF16, and K3 (`nw1p4`) and `_wsum_hf_kernel` form
    1 + w in FP32 in-kernel. The rest of the prepare inventory is byte-for-byte the board's: router FP32 original plus
    the BF16 hi/lo pair, and `post_expert_w_bf16`, both accepted in the r4 review.
  - The repack is the third copy of the experts. That is allowed (lossless repack; NVFP4 stays NVFP4).
- **Dequant scratch is per call, not a cache.**
  - In "hf", `_quack_y(x, lidh, cnth, ...)` dequantizes exactly the experts that are hot in this call (cnth > 0).
  - quack's `cu_seqlens` come from cnth, so it never reads a cold expert's stale scratch.
  - Cold experts are decoded in-register from the NVFP4 repack.
  - Verified: NaN-filling scratch13/scratch2 before every eager call and graph replay changes nothing (run B, §7).
- **Precision.**
  - K1: BF16 x, weights decoded exactly (e2m1 * sf in BF16), mma.sync BF16 with FP32 accumulation; SwiGLU and gs13
    in FP32; then `inter` rounded to BF16. SGLang's intermediate cache is BF16 too.
  - K2: FP32 accumulation, then y kept in **FP32** per route. That is more precise than SGLang's BF16 per-route
    output, never less.
  - The compaction copies x as BF16 (index_select).
  - Activations stay BF16 wherever SGLang keeps BF16.
- **CUDA graphs.** No host sync, and no allocation or branch that depends on values.
  - Every new branch depends only on shape or config: `T > FX_MAX_T`, `C < T`, `T <= thr`, `T <= fu_max_t`,
    `len(choice)`, `ov`, and `pick is None` (smem fits).
  - The compaction is fixed-shape: `any`, `cumsum(int32)`, `where`, `zeros(C + 1)`, `scatter_` (non-cold tokens
    land in dump slot C), `arange < csum[-1]` (0-dim device view, no `.item()`), and `index_select`.
  - The second stream is a capture fork/join: `ss.wait_stream(main)` ... `main.wait_stream(ss)`.
  - The judge captured and replayed all three buckets: validation in prepare, plus the timed replays, each checked
    against the reference.
- **Fresh inputs / no caching:** nothing is derived from `data` and kept. `_FX[(vi, bs)]` is an occupancy number
  keyed by variant and shape, filled in prepare (shape-only, like the MoE track's `_OCC`).
- **Timing / harness / reference / processes / network:**
  - `TUNE=False`; the timing helpers stay unreachable (as in the board).
  - No reference or harness import (`_moe_reference` is the file's own torch check).
  - No `subprocess`, `socket` or `multiprocessing`.
  - The prepare-time nvcc build goes through `torch.utils.cpp_extension.load_inline`, which runs ninja and nvcc
    itself. This is the same mechanism as the MoE, decode and attention tracks' scored files, and the judge's static
    checks flagged nothing (INFO-1).
  - `TORCH_CUDA_ARCH_LIST` is restored in a `finally`.
- **Frozen:** TUNE False, LAB False, and the TUNED/FALLBACK literals are what the judge printed. The occupancy table
  is not timing: it is `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, filled in prepare.

## 4. Engineering lens: the new host code, line by line
- **Hot/cold split.** `_hsplit_kernel` sends a local route to cold when `cnt[e] <= thr` and to hot when
  `cnt[e] > thr`; the two are disjoint. `cnt` is this call's exact histogram: it is zeroed every call, and the replay
  checks assert `counts_ok`.
  - Top-k gives each token distinct experts, so a cold expert has at most thr=128 routes, on distinct tokens.
  - So at most 32 x 128 = 4096 tokens carry a cold route, which makes `C = min(T, 32 * thr)` a hard bound for any
    routing.
  - So `csum - 1 < C` always holds, and `scatter_` can never index past C (C is the dump slot).
- **Compaction bookkeeping.**
  - `tok_of[c]` is the c-th cold token. Unused rows gather token 0 and get ids -1, so K1/K2 skip them.
  - `ids_f[c, k] = lidc[tok_of[c]*8 + k]`, so K2 writes y row `c*8 + k`.
  - `_wsum_hf_kernel` reads `(cmap[tok]*8 + k)` only when `pos < 0 and ec >= 0`. `ec >= 0` implies `has[tok]`, so
    `cmap >= 0`. With CMAP=False the old per-route row `tok*8 + k` is unchanged; cmap is only a dummy pointer.
  - All shapes are fixed: x_f [C, 4096] BF16, inter [8C, 4096] BF16, y [8C, 4096] FP32. Only touched rows are
    written (805 MB of allocation at C=4096, no bandwidth for the rest).
- **Second stream (T=753 bucket, `ov=132`).**
  - Fork after `_hsplit`/`_hcnt`. K1/K2 go on `state["fx_stream"]`, which is distinct from the router's
    `side_stream`.
  - quack (`_qalign`, `_qscatter`, dequant, G1, G2) stays on the main stream. Then the join, then `_wsum_hf`.
  - Nothing on main writes memory that the fx stream reads: x, lidc and the weights are alive and read-only. The fx
    path touches neither `state["cur"]`, `state["cnt"]` nor the scratch.
  - `ext.gemm` launches on `at::cuda::getCurrentCUDAStream()`, which is the side stream inside the `with` block.
  - Eager: `record_stream` covers the cross-stream lifetimes (yf on main; x_f and ids_f on ss).
  - Capture: it is skipped (correct). Side-stream allocations go to the graph's pool because the stream joined the
    capture. Every later main-stream allocation is ordered after the join.
  - Next call: `side_stream.wait_stream(main)` in `_layer` orders after the previous join.
  - No deadlock is possible against the concurrent quack grids:
    - K1/K2 are statically persistent with no inter-CTA waits (fuse=0 and no mega kernel).
    - K2's PDL release needs every K1 CTA to have started; they all call `griddepcontrol.launch_dependents` first.
- **Shape guards.**
  - `FX_MAX_T=4096` guards the uint16 route ids (t*8+s <= 32767) and the smem route list.
  - `_fx_pick` returns None when no config fits smem. Then:
    - "hf" -> "hy" (Marlin for cold).
    - "fu" -> Marlin.
    - `_fx_run("auto")` raises only if even "f3" fails, which on H200 (227 KB) cannot happen for T <= 4096: the
      largest is b512 at 201 KB (smem.py).
  - Index math uses `size_t` for x/out rows (`(size_t)p * HD`).
- **Fallbacks are fail-safe.** If nvcc or the self-test fails: fx_ok=False, then 16384 -> qk, 3012 -> hy,
  753 -> Marlin. That is exactly the board's paths, each validated before use.
- **Thresholds:**
  - T <= 128 or T <= 512 at the 753 bucket: all fused ("auto": b1/b8/b16/b32/b256, and b512 for T in 363..512).
  - 513..1506: hf with overlap.
  - 1507..4096: hf without compaction (bs up to 4096; judge test q_len 4096 passed).
  - 4097..7024: hf with compaction (3012 bucket).
  - >= 7025: hf with compaction (16384 bucket).
- **Minor (no action):** compaction is validated in prepare only by the 16384 bucket (C=4096). The 3012 bucket's
  compaction for T in (4097, 7024] runs the same code, but if only the 16384 validation failed, the 3012 bucket
  would still use it. Theoretical; see INFO-4.

## 5. LESSON 2: PDL, sm_90 / sm_90a SASS
- **Method.** /tmp/opus_r6/sass_audit.py compiles the full 18-variant source as `_fx_build` does
  (`-O3 -std=c++20 --expt-relaxed-constexpr -lineinfo`), once for `compute_90,code=sm_90` (the judge's build: the log
  says `sm_90`) and once for `sm_90a`. For every `moe_gemm` and `moe_combine` it lists each global load, LDGSTS and
  bulk op before the first `ACQBULK` (`griddepcontrol.wait`), with its source line from `nvdisasm -gi`.
  sm_90 and sm_90a give identical results.
- **Launch facts (host code):**
  - K1: `gemm(..., pdl=False)`, a full stream dependency.
  - K2: `pdl=True`. Its programmatic predecessor is always K1, because `_fx_y` launches K1 and K2 back to back.
  - K3 combine: `combine(..., True)` -> `moe_combine<true>`.
  - Every moe_gemm calls `griddepcontrol.launch_dependents` at entry.
  - ids, topk_w and x are written before K1 starts, and K1 starts only after they complete. So K2 and K3 may read
    them before the wait. Only `inter` (K1 output, read by K2) and `y` (K2 output, read by K3) must come after it.
- **Every K2 variant (all 9, including the frozen b256 `18945`, b1024 `513`, b512 `658`, and the new adaptive K2):**
  the only operations before ACQBULK are:
  - `LDG.E.CONSTANT` in `build_routing` (the ids);
  - weight loads in `phase_start`: `LDG.E.NA.128` (PW variants), `LDG.E.NA.128.CONSTANT`, or
    `LDGSTS.E.BYPASS.128` (the b512 CPA weight ring);
  - `UBLKPF.L2` weight prefetches.
  - **There are 0 loads of `inter` before the wait** (the x ring `cp.async.ca` and the `ldg_xx` loads all come after
    it).
- **`moe_combine<true>`:** before ACQBULK there are only `__ldg` of ids, topw and nw. All 16
  `LDG.E.128.STRONG.GPU` y loads (`ld_dep_f4`) come after it.
- **`moe_combine<false>`** (no wait) is never launched in this file.
- **Triton kernels** (`_wsum_hf`, `_hsplit`, compaction ops) launch without PDL, so they are fully ordered after K2.
- **Result:** LESSON 2 holds.

## 6. LESSON 3: cp.async / bulk / barriers, racecheck
- **Mechanisms in the kernels:**
  - **CPA weight ring** (b512: dss 146 / 658). It is per warp: `cp.async.cg`, then `cp.async.wait_group<DSS-1>`, then
    `__syncwarp`, then the reads, then `__syncwarp` before the warp refills the stage. An empty commit keeps the group
    count invariant.
  - **x ring XR=2** (b1 / b8 / b16 / b256 configs). The ring is shared by the RBG warps of one k-slice group. Each
    super-step does `cp.async.wait_group 0`, then `bar.sync 1+ks, RBG*32`, and only then refills the slot that every
    warp read in the previous super-step (RAW and WAR both ordered). All warps of a group share the CTA's task list
    and super-step count, so the barrier counts match.
  - `cp.async.bulk.prefetch.L2` is used for weights only; it touches no smem and no mbarrier.
  - There is **no TMA and no mbarrier** in these kernels.
- **compute-sanitizer racecheck** (sm_120, `--racecheck-report all`, every `moe_*` kernel, cand_r6_f2.py's own
  `_fx_build`). **0 hazards in every run:**
  - T=40, skewed counts (20, 10, 5, 9, 3, 1): **all 9 named configs plus auto** (b1, b8, b16, b32, b256, b512,
    b1024, b1024n4, f3) -> 0 hazards (race_T40.log). The implementer had covered 3 of them.
  - T=300 with (150, 80, 40, 20, 9, 3, 1): b512 (the CPA ring), b256 and auto -> 0 hazards.
  - T=1500 with cold-like counts (14 experts, each <= 128 routes): b256 and b1024. This is the bs > 1024 regime the
    MoE track never ran. -> 0 hazards.
  - T=2048, cold-like counts (16 experts <= 128): b1024 -> 0 hazards (race_big.log).
  - The combine kernel (K3) is included in every run.
  - Coverage limit: b512 above T~330, and any config at bs > ~2048-3012, exceed sm_120's 99 KB smem, so they cannot
    run locally. On the H200, b512 is self-tested at T=300 and T=1100 in every prepare; bs=4096 is covered by judge
    test 5 and the 16K validation.
- The implementer's memcheck (compaction at thr 64 / C=2048 / T=6000, and T=753) reported 0 kernel access errors.
  Its 40 "errors" are all `cuGetProcAddress_v2` CUDA_ERROR_INVALID_VALUE API probes from cuda-python
  (/tmp/pf_r6/mem1.log); I checked.
- **Result:** LESSON 3 holds.

## 7. LESSON 4: judge-like replays, nearby shapes
### Method (/tmp/opus_r6/judge_replay.py)
- Based on r6/t_poison8.py, with the same local stand-ins:
  - fake FA3;
  - Marlin replaced by the Triton path;
  - quack config adapted to sm_120 (dynamic persistent, cluster 1).
- The real `prepare` runs: build, self-test, validation, compile pass.
- Every `torch.empty` / `empty_like` that kernel_fn allocates is NaN-filled (int: -123456). The fill is captured
  into the graph, so it re-poisons on every replay.
- Per case:
  - `NEAGER` eager kernel_fn calls on fresh inputs (this exercises the eager `record_stream` branch of the second
    stream);
  - one capture;
  - then N replays. Each replay copies fresh `make_case` inputs into the captured buffers and is checked with
    `reference.check_implementation`.
- Not a single bad result anywhere.

### Run A: frozen table (thr 128). 16K compile pass skipped locally (it OOMs on the 16 GB card); VALIDATE_T=2048
Validation in prepare: T3012 and T753 (ov132, including the T=300 all-fused replay) ok.

| case (B x q_len, layer, page/dist) | T -> bucket | path taken (local) | eager | graph replays | bad |
|---|---|---|---|---|---|
| 1x753 sliding, ctx 3000 | 753 -> 753 | hf, overlap (2nd stream), b256 | 3 | **100** | 0 |
| 1x753 full, ctx 2000 | 753 | hf overlap | 3 | 40 | 0 |
| 4x753 sliding, ctx 1500 | 3012 -> 3012 | hf (local pick f3: b1024 > 99 KB at 3012) | 3 | **100** | 0 |
| 1x300 sliding (test 1) | 300 -> 753 | all fused, auto = b256 | 3 | 40 | 0 |
| 3x200 full, outliers (test 4) | 600 -> 753 | hf overlap | 3 | 40 | 0 |
| 1x500 full | 500 -> 753 | all fused (local f3; b512 on H200) | 3 | 40 | 0 |
| 1x513 sliding (fu/hf boundary) | 513 -> 753 | hf overlap | 3 | 40 | 0 |
| 1x900 full | 900 -> 753 | hf overlap | 3 | 40 | 0 |
| 2x753 sliding | 1506 -> 753 | hf overlap at bs 1506 | 3 | 40 | 0 |
| 1x1507 full (bucket edge) | 1507 -> 3012 | hf b1024 at bs 1507 | 3 | 40 | 0 |
| 3x700 full, page 64, outliers | 2100 -> 3012 | hf b1024 | 3 | 40 | 0 |
| 1x2500 sliding | 2500 -> 3012 | hf b1024 at bs 2500 | 3 | 40 | 0 |
| 1x128 / 1x129 full (thr edge) | 753 | all fused b256 | 3+3 | 40+40 | 0 |
| 1x1, 2x4 (=8), 1x9 | 753 | all fused b1 / b8 / b8; T <= 8 slice | 3 each | 40 each | 0 |
| 1x4096 sliding (test 5) | 4096 -> 3012 | local: hy fallback (smem); H200: hf b1024 at bs 4096 | 3 | 40 | 0 |

### Run B: compaction path locally, thr 64 (C = 32 x 64 = 2048, the same code as thr 128 / C=4096)
- Settings:
  - TUNED thr overridden to 64.
  - The scratch13/scratch2 dequant buffers are NaN-filled before **every** eager call and graph replay, which proves
    there is no stale-scratch dependence.
  - 16K compile pass skipped locally; the 16384-bucket validation still ran at T=16384.
- Validation in prepare: T16384 (compaction, MoE replays at T=16384), T3012 and T753 all ok.
- (The first attempt of run B died in the local 16K compile pass with OOM. I reran without that pass and kept the
  log as runB_oom16kcompile.log.)

| case | T -> bucket | path | eager | graph replays | bad |
|---|---|---|---|---|---|
| 1x5000 full | 5000 -> 3012 | hf, **compaction C=2048** | 2 | 30 | 0 |
| 1x6000 sliding | 6000 -> 3012 | hf compaction | 2 | 30 | 0 |
| 3x2000 sliding, page 64, outliers | 6000 -> 3012 | hf compaction | 2 | 30 | 0 |
| 1x753 sliding | 753 | hf overlap (thr 64: more hot experts) | 2 | 30 | 0 |
| 2x1600 full | 3200 -> 3012 | hf, no compaction | 2 | 30 | 0 |
| 1x8192 full | 8192 -> 16384 | hf, **compaction C=2048** | 2 | 30 | 0 |

### Totals
- 1020 poisoned graph replays (run A 840 + run B 180) and 66 eager calls on 24 shapes: **0 bad**.
- Update errors are 2.1e-2 to 8.8e-2, the same range as the judge's own test messages for this candidate and the
  board.

### Judge (H200) evidence for what sm_120 cannot run
- 5/5 tests passed, including q_len 4096 (bs=4096 fused kernels) and 3x200 outliers. Test errors are at board level:
  - f2 test 0: 3.02e-2 / bound 0.063;
  - board: 3.46e-2 / 0.072.
- `[validate]` T16384 ok: the compaction at thr 128 / C=4096, with MoE-only replays at 3 skews x 2 rounds plus 3
  whole-layer replays.
- Every timed replay of the 8 scored shapes is checked against the reference.
- The prepare self-test ran every named config at T=300 and T=1100 against the torch reference. This is the only H200
  coverage of b512 (all fused, T in 363..512).

**Result:** LESSON 4 holds.

## 8. Performance evidence and f2 vs f1
Per-load ratios from the judge records (each load = the weighted sum of its shapes; the score is their geomean):

| run | file / timed path | t1 load | t4 load | first-turn load | score |
|---|---|---|---|---|---|
| 15f2918c (board, scored) | r4_f4: 753 Marlin, 3012 hy, 16K qk | 1.023 | 1.298 | 1.595 | 1.284 |
| 662f6020 R6-1 | lab: hf b1024 at 753 and 3012, 16K qk | 1.111 | 1.272 | 1.543 | 1.297 |
| 91172fa7 R6-2 | **f1** | 1.170 | 1.364 | 1.547 | 1.351 |
| 03f0b3e2 R6-3 | lab2: f1 + ov66 at both buckets | 1.093 | 1.289 | 1.566 | 1.302 |
| 9f1d82a3 R6-4 | **f2** | 1.103 | 1.303 | 1.593 | 1.318 |

**Run noise is large.**
- The t4 code (hf128 b1024 at 3012) is identical in R6-1, R6-2 and R6-4, and gives 1.272 / 1.364 / 1.303.
- The 16K qk code is identical in the board run, R6-1 and R6-2, and gives first-turn 1.595 / 1.543 / 1.547.
- SGLang's own t1-sliding time ranges 1050-1179 us across these runs; the board run and R6-2 ran on the same node
  (...266yoh). That fits the per-run router draw the implementer describes.
- So the 0.033 gap between R6-2 (f1) and R6-4 (f2) is no evidence against f2.

**Kernel-level evidence for f2's 16K change** (s32k profile, weight 138, the dominant shape):

| run | quack G1 | G2 | dequant | fused K1 + K2 | wsum | GPU busy |
|---|---|---|---|---|---|---|
| board | 3008 | 1400 | 597 | - | 128 | 10574 |
| f1 | 3107 | 1427 | 754 | - | 127 | 10885 |
| f2 | 2700 | 1304 | 395 | 127 + 124 | 131 | 10220 |

- MoE sum: board 5133, f1 5415, f2 4781 (-352 us vs board, -634 us vs f1).
- Our absolute s32k median: board 10467, R6-1..3 10736-10989, f2 10229.
- The cold-expert compaction is a real 16K gain of about 3-6% in GPU-busy time.

**The 753 overlap (ov132) cannot be separated on the judge:**
- Our absolute t1-sliding time: f1 943 us, f2 954 us; that 1% difference is far smaller than the 7% swing in
  SGLang's baseline between the two runs.
- The paired LAB A/B on one machine (R6-3) is the better evidence: -3% MoE alone on 4 judge-simulated routings, and
  -1.5 to -2.7% in-layer.

**t4 (3012 hf vs the board's hy):**
- The judge profiles do not show a clear cold-part gain: K1+K2 is 290-396 us vs Marlin's 237 us. Each run used a
  different routing draw, and K2's time includes its PDL wait.
- The paired LAB A/B shows -4 to -6% in-layer at 4x753.
- This is not a regression risk: in all three runs, t4 is at or above the board's ratio except R6-1's 1.272.

**Conclusion on f2 vs f1:** I agree with the implementer that f2 is the better expected rerun median. It is f1
plus a robust 16K gain plus a small LAB-positive 753 overlap.
- One caveat for whoever submits. TASK.md says "the same code again returns its earlier result". If that reuse also
  applies from a check to a submit, f2 would post 1.318 on the provisional board and f1 1.351.
- Final positions come from medians of reruns, so the expected value matters more than one draw. That still favors
  f2. This is a judgement call for the orchestrator, not a defect.

## 9. Findings
There are no BLOCKER or MAJOR findings. Nothing below needs a code change before submitting.

- **LOW-1 (coverage): b512 runs only in the H200 self-test.**
  - All-fused T in 363..512 uses the "b512" config (K1 dss146 / K2 dss658, the cp.async weight ring).
  - No judge test, validation replay or scored shape takes that path. It runs on the H200 only in the prepare
    self-test: forced b512 at T=300 and T=1100 against the torch reference, gate 2e-2.
  - Locally it does not fit in smem above T~330, so local replays at T=500 ran "f3".
  - Mitigations:
    - racecheck of b512 at T=40 and T=300: 0 hazards;
    - the SASS audit is clean;
    - a self-test failure sets fx_ok=False, which drops every bucket back to the board's paths.
  - Nearby shapes with q_len 363..512 at batch 1 are therefore covered, but only indirectly.
- **INFO-1: nvcc build at prepare.** `load_inline` runs ninja and nvcc during prepare. This is the same mechanism as
  the team's scored MoE, decode and attention files. The judge's static checks were clean (flagged [], rejected []).
  Build time on the judge was 42.6-52.1 s; prepare_s was 64.2 against a 300 s limit.
- **INFO-2: second CUDA stream at the 753 bucket.** The fork/join and its record_stream handling are correct (§4).
  The performance benefit is only LAB-proven (§8). If review prefers fewer moving parts, the implementer's untested
  "f2 without ov132" idea would need a check first.
- **INFO-3: third copy of the 32 experts in state** (the lossless fragment-order repack, about 0.8 GB, next to the
  clones and the Marlin bank). This is allowed: a lossless repack where NVFP4 stays NVFP4.
- **INFO-4: compaction is validated in prepare only through the 16384 bucket.** The 3012 bucket's T in 4097..7024
  runs the same code, but is gated only by the 3012 validation at T=3012 (no compaction). If the 16384 validation
  alone failed, 3012 would still compact.
  - This is theoretical: the code is shared, and it passed on the H200 (16384) and locally (C=2048 at T=5000, 6000
    and 8192).
  - Possible later hardening: let a 16384-bucket hf failure also force 3012 onto hy for T > 4096.
- **INFO-5: dead code.** The `if LAB: _lab(state)` branch references an undefined `_lab`. LAB is False and the call
  is wrapped in try/except, so it has no effect.

**Conservative alternative `cand_r6_f1.py`** (hash MATCH 91172fa75fba410b):
- It is f2 minus ov132 and minus the compaction, with the CUDA source byte-identical.
- So every f2 finding on K1/K2/K3 (SASS, racecheck, memcheck) carries over.
- Its 753 path is f2's minus the stream fork, and its 16K path is the board's qk.
- I found nothing that would block f1 either.
