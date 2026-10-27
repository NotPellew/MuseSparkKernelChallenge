# Pre-submit review: cand_r4_f4.py (judge check 1f1d5972f2894d14, 1.278x [1.259, 1.297])

Reviewer: Opus, 2026-10-24 11:05-11:40 UTC. Local box: RTX 5070 Ti (sm_120). No checks launched. All scripts and logs
are in /tmp/opus_r4/. Nothing in problems/ was modified except this file.

**Verdict: CLEAN.** No blocking or major issue. I found three LOW/INFO items (section 8), and none needs a code change
before submitting.

## 1. Hash proof
- `python3 dev/okc_hash.py 1f1d5972f2894d14 problems/prefill_layer/cand_r4_f4.py`
  -> `MATCH job=1f1d5972f2894d14 ... status=done`.
- The candidate's sha256 is 3eb8bc3ded61bb04...41b1. The pinned copy
  h200/candidates/prefill_layer/round4/05_cand_r4_f4.py has the same sha256.
- File mtime 10:31:17 UTC is before the job's created_at (10:39:16 UTC). The job ran 10:59-11:03 UTC (3.7 min in total,
  prepare included).
- Board file: cand_f1_nw.py MATCHes the scored run 499dfae8014a49de. submission.py does NOT match that run, so diff
  against cand_f1_nw.py and not against submission.py.

## 2. What changed vs the board file (diff cand_f1_nw.py -> cand_r4_f4.py, 353 diff lines)
- New MoE choice "qk" (T bucket 16384, so T >= ~7025). The flow is `_qalign` -> `_qscatter` -> dequant (touched
  experts) -> quack varlen GEMM1 (gathered A, custom epilogue `swiglu(acc * gs13[e])`) -> quack varlen GEMM2 ->
  `_wsum(GS=True)`.
- New MoE choice "hy" (T bucket 3012, so 1506 < T < ~7025). `_hsplit` and `_hcnt` split routes on the device: experts
  with more than 128 routes this call are hot, the rest cold. Cold routes go through SGLang Marlin (`_marlin_y`), hot
  routes through `_quack_y`, and `_wsum_h` combines both.
- T <= 8: only the unpooler slice `[:, :1024]` is computed and the rest of f is zero, as the reference does.
- `FALLBACK` table: a failing qk/hy choice drops to the f1 Triton deq choice, then to Marlin. The validation code was
  refactored into `_validate_one`.
- `predeq`/`deqside` plumbing. This is dead code: TUNED has no ("deqside", tb) key, so `predeq` is always False.
- Bucket map (log-nearest): T <= 1506 -> 753 (Marlin, unchanged), 1507..7024 -> hy, >= 7025 -> qk. At T = 1506 the
  two distances tie, `min` picks 753, so it gets Marlin.

## 3. Rules / integrity lens (whole file read; diff read line by line)
- **Frozen, no tuning:** `TUNE = False`. Every timing helper (`_graph_time`, `_tune*`) is reachable only through
  `if TUNE`. `_validate_frozen` is correctness-only (graph replays vs the torch reference and the eager Marlin plan)
  and can only fall back. Judge log: `[validate] qk T16384 ok`, `hy T3012 ok`.
- **LESSON 1 (BF16 weight precision):** no new state entries except `q_b13`/`q_b2`, which are views of the BF16 scratch
  (no new memory). The full prepare inventory is unchanged from the board:
  - BF16 dense weights and norm weights are stored as given.
  - Router: the FP32 original plus the BF16 hi/lo pair (the allowed form).
  - `gs*2^8` is an exact power-of-two rescale of the FP32 global scales.
  - NVFP4 bytes and E4M3 scales are clones.
  - The alpha/beta FP32 coefficients and `post_expert_w_bf16 = BF16(1+w)` are pre-existing and mirror SGLang's
    `precompute_coefficients` and its effective weight. Earlier Opus and Kimi reviews accepted them.
  - No FP32 copy of any BF16 weight.
- **Dequant scratch is not a cache:** NaN-filling scratch13/scratch2 before every graph replay changes nothing in the
  qk/hy outputs (MoE-level, 22 replays over 8 routing patterns, all ok, errors identical to the unpoisoned run;
  `/tmp/opus_r4/moe_edge_poisonscratch.log`). Each call dequantizes exactly the experts its GEMMs read: all touched
  experts for qk, the hot experts for hy (`_dequant(..., cnth)`).
- **Precision:** quack runs a BF16 x BF16 wgmma with FP32 accumulation. The GEMM1 epilogue does `acc*gs13`, then
  `swiglu` in FP32 (quack `swiglu = silu(x)*y`, `silu = x*sigmoid(x)`, not the gpt-oss variant), then one BF16 rounding
  (`post`). GEMM2 outputs BF16(acc), and gs2 is applied in FP32 in `_wsum`: one BF16 rounding, as in Marlin.
  Activations stay BF16 where SGLang keeps BF16. The cold path is SGLang Marlin itself.
- **CUDA graphs:** no host sync and no value-dependent allocation or branching. The new branches are `T <= 8`,
  `T <= thr` and the bucket, all from shapes. The hot/cold split is on the device. quack's launch takes the grid from
  the static `A_idx` length (`total_m = n_routes`), not from `cu_seqlens` values. Its M is a symbolic dim, so one
  compile per config covers every T, and both configs compile in prepare.
- **Processes / network / harness:**
  - quack is called with explicit `GemmConfig` and `tuned=False` (`gemm_epilogue` `use_tuner` is False when a config
    is given; `gemm_tuned.fn` bypasses `@autotune`). The async compile pool exists only under the pytest plugin or the
    autotuner. System ptxas is used only if `CUTE_DSL_PTXAS_PATH` is set. So the compile runs in-process.
  - strace of a cold-cache quack varlen compile + launch shows one execve, `/sbin/ldconfig -p`, from
    `cuda.pathfinder` (`ctypes.util.find_library`). torch+triton import cuda.pathfinder too, and Triton itself spawns
    ptxas/gcc. quack adds no process of its own.
  - No reference import (`_moe_reference` is our own torch path), no frames, no env, no network.
  - quack fingerprints our epilogue with `inspect.getsource` (our own file only).
- **humming:** not used.

## 4. LESSON 2 (PDL)
- Our code has no PDL: no griddepcontrol, no PDL launch attribute, no load_inline.
- quack's SM90 GEMM defaults to `use_pdl=True`. `griddepcontrol.wait` runs only in the A/B load warps
  (gemm_sm90.py:1039, before any TMA or gather load). Consumer and epilogue warps do not wait.
- Data age at each PDL edge:
  - The immediate predecessor of GEMM1 is always `_dequant(w2)` (a Triton kernel, normal launch). It writes only
    scratch2, which GEMM1 never reads.
  - Everything GEMM1's non-load warps read (`cu_seqlens` by the scheduler, `vrow` by the ColVec epilogue) comes from
    kernels at least 2 launches earlier. Those kernels completed before `_dequant(w2)` could start.
  - GEMM2's predecessor is GEMM1 (which triggers `launch_dependents`). GEMM2 reads GEMM1's `post` only through TMA in
    its load warps, after the wait.
  - The kernels after GEMM2 (`_wsum`, `_wsum_h`) are normal launches and fully serialized.
- No hazard in the frozen pipeline. See item 8.1 for the dead path that would change this.

## 5. LESSON 3 (cp.async / smem races)
- The new kernels are plain Triton (no hand-written cp.async), and Triton places its own barriers.
- compute-sanitizer on `_hsplit`, `_hcnt`, `_qalign`, `_qscatter`, `_wsum_h` (plus the incidental torch kernels), with
  T = 20/300/1100 and routing patterns random, none local, one expert, exactly 128/129 routes, and all 32 experts:
  - racecheck: **0 hazards**.
  - memcheck: **0 errors**.
  - Outputs exact vs torch (split, cumsum, unique rows inside each expert's segment, A_idx, v); `_wsum_h` 1.7e-3 vs
    FP32 (`/tmp/opus_r4/san_racecheck.log`, `san_memcheck.log`).
- quack's own smem pipeline is library code, covered by the H200 validation and the judge.

## 6. LESSON 4 (span guards, nearby shapes, judge-like replays)
Local caveats: FA3 is a graph-safe torch stand-in, and Marlin is a stand-in (Triton "tri" for the Marlin bucket, a torch
per-route mock for `_marlin_y`). quack runs an SM120 config here; the H200 SM90 config (cluster_m=2 static persistent)
cannot run on sm_120.

Method: each case is captured once with NaN/-123456-poisoned allocations, then replayed on fresh judge inputs
(`reference.generate_input` + `case_fields` local_start). An L2-evicting buffer is touched before each replay, and
`reference.check_implementation` runs on **every** replay.

| case (batch x q_len, ctx, layer, page, dist, spread) | T | MoE path | eager | replays bad |
|---|---|---|---|---|
| 1x1, 4000, sliding, 1, soft | 1 | marlin | ok | 0/30 |
| 1x8, 3000, full, 64, normal | 8 | marlin | ok | 0/30 |
| 2x4, 2000, sliding, 1, soft | 8 | marlin | ok | 0/30 |
| 3x3, 1000, full, 1, outliers | 9 | marlin | ok | 0/30 |
| 2x753, 2500, sliding, 1, soft (judge test 3) | 1506 | marlin | ok | 0/30 |
| 1x1507, 3000, sliding, 1, soft (hy lower edge) | 1507 | hy | ok | 0/30 |
| 2x754, 2500, full, 64, outliers, lognormal | 1508 | hy | ok | 0/30 |
| 4x1000, 5000, sliding, 1, soft, agentic, kv_scale 0.5 | 4000 | hy | ok | 0/30 |
| 3x2000, 3000, sliding, 1, soft, agentic | 6000 | hy | ok | 0/15 |
| 1x7000, 0, full, 1, soft (hy upper edge) | 7000 | hy | ok | 0/15 |
| 1x7100, 2048, sliding, 1, outliers (qk lower edge) | 7100 | qk | ok | 0/15 |
| 2x4096, 1000, full, 64, soft | 8192 | qk | ok | 0/15 |

- Logs: `/tmp/opus_r4/layer_nearby.log`, `layer_nearby_big.log`. The first run OOMed at T=7000 because of the 3 GB mock
  weights; that case was rerun with a low-memory mock.
- The implementer's 100-replay runs (T=8192 qk, 4096/4x753/2x1506/3x2000 page 64 outliers hy, 753 Marlin; 0 bad) are
  in `/tmp/pf_r4/poison_f4.log`.

**Edge routings on one captured graph** (MoE level; `/tmp/opus_r4/moe_edge*.log`). Every replay is within 2e-2 of the
torch reference and finite, with and without scratch poisoning:
- hy at T=1600: judge-like skew, zero hot experts (empty quack problem: `cu` all 0), all touched experts hot (empty
  Marlin side), one expert, no local routes (output exactly 0), 128/129 threshold, all 32 experts.
- qk at T=7100: judge-like, none, one expert (7100 routes), all 32 experts (56800 routes), uniform cold.

**Source checks for the SM90-only parts** (they cannot run here):
- quack's `VarlenMTileScheduler` partitions each segment into blocks of `tile_m * cluster_m` rows, so a 2-CTA cluster
  never spans two experts. Empty segments produce no work. The grid comes from the static `total_m`.
- Rows past the routes gather token 0 (`idx` is zero-initialized) and are never stored.
- On every run the H200 path is exercised by the prepare validation (6 MoE replays per bucket, skews 0.5/2.5/3.5,
  exact counts, plus 3 whole-layer replays), by judge test 5 (T=4096 -> hy), and by the per-call recheck of the scored
  shapes.

**T <= 8 fix confirmed:** with the same harness, the board file cand_f1_nw.py FAILS q_len 1 (residual rel 0.866) and
q_len 8 (rel 0.78-0.81). T=9 passes, and the candidate passes all three.

**Span / perf:**
- The qk/hy choices are shape-agnostic across their T ranges: per-call cumsum, M is symbolic in quack, buffers are sized
  from T.
- Attention keys are unchanged from the board.
- Nearby shapes cannot go drastically slower than SGLang:
  - T <= 1506 runs exactly the board/SGLang Marlin path.
  - In 1507..7024, the worst case (all experts hot) is a dequant of at most 32 experts (~1.3 ms) plus wgmma GEMMs, vs
    Marlin's 2-5 ms. The best case (none hot) is Marlin alone.
  - At T >= 7025, qk takes about 0.46x Marlin's time per the H200 lab (4291 us vs 9249 us MoE-only at 16K).

## 7. Correctness / robustness details checked
- `_qalign` writes `cu[0..E]` and resets `cur`. `_qscatter` bounds-masks every store and writes `posmap` = -1 for
  routes off this GPU or dropped.
- `_wsum_h` takes the quack row (x gs2) when pos >= 0, else the Marlin row when lid_cold >= 0. Int64 row offsets.
- Marlin cold rows are written for every route with lid_cold >= 0. That is SGLang's EP align path, the same as the base
  path's -1 handling.
- `cnt` is zeroed every call before routing, on the stream that produces it. The main stream joins before the MoE.
  `cur` is reset in-kernel. No state is carried between replays.
- The fallback is robust: if quack is missing or a config fails on another machine, `_validate_one` catches it
  (NameError or a mismatch) and falls back to f1 deq, then Marlin.
- The quack configs need no extra memory headroom beyond `post`/`y` of size [T*8, 4096] BF16 each (1 GB each at
  T=16384; fine on H200).

## 8. Issues (none blocking)
1. **LOW (maintainability), cand_r4_f4.py:1078-1082 + `_moe_ours(predeq)`: dead `deqside`/`predeq` path.**
   - Effect if enabled: `_qscatter` would become the immediate PDL predecessor of quack GEMM1, whose consumer/epilogue
     warps read `vrow`/`cu` without `griddepcontrol.wait`. That is very likely still ordered behind the load warp's
     wait via the mbarriers, but it is no longer airtight.
   - It is dead here (no ("deqside", tb) key), and L1 measured no gain from it.
   - Fix: delete it in the next revision. Not needed for this submit.
2. **INFO, quack import/compile side effects:**
   - Compiled `.o` files are written to `$TMPDIR/<user>/quack_cache` (`QUACK_CACHE_DIR`).
   - CuTe tensor classes are patched by quack on import (library behavior, not our code).
   - No rule hit: not harness I/O, compile only, in prepare. Worth one line in the submission notes for the human
     reviewers.
3. **INFO, unbounded qk span:**
   - Buffers are sized by all routes (T*8), not local routes. At T=32768 that is 2 GB each for `post` and `y` (fine).
   - quack's int32 addressing would reach 2^31 elements only at T=65536 per call, beyond any plausible prefill chunk.
   - No action.

## 9. Not tested here (would need the H200)
- The SM90 quack kernels on zero-hot (empty problem) and all-hot routings, and real Marlin on an empty cold side.
  Source review says both are safe, and both pass locally on the SM120 config and the Marlin mock.
- If the H200 session runs, a 5-minute MoE-level replay of `/tmp/opus_r4/t_moe_edge.py` with the SM90 config (remove
  the `_qcfg` override and the `_marlin_y` mock) would close this.
