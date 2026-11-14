# M0e v2e (the large-call path; host-side only) on SGLang 297e54fd: report

Written 2026-11-14 (`date -u` 11:50 UTC at the start, 13:37 UTC at the end) by the implementation sub-agent (Opus 5.5)
for T3, under Yannic's GO of 2026-11-13 23:42 UTC.
- **Input:** `DECISION_fable.md` (Fable 5.2, md5 `5c73b1e56ef25be3ecb4591283abaca0`, MEASURED by `md5sum` at the start),
  built as its section 3 (3.1-3.9). T3's additions during the round: the harness interface (section 3) and the peak transient memory (section 4b).
- **Base:** v2d, `11cb23e8` (`../m0e_v2d_20261113/`, not edited).
- **Sessions:** dev-job `20261114T115051-m0e-v2e-build-58b9c2bb8b46` (builds, probes), `20261114T121832-m0e-v2e-tests-61553246a686`
  (test probes, local GPU), the final stage 1 run `20261114T130423-m0e-v2e-stage1-final-06fee72d2e47` (`<J4>`; `<J0>` = `20261114T115051-m0e-v2e-build-58b9c2bb8b46`). A rehearsal on the first build ran in `20261114T123120-m0e-v2e-stage1-run-ffd69268a607` (section 7).
- **Limits:** no VM, no okc command, no git write, no `STAGES.log`. Built with umask 022. Local GPU only through
  `dev/gpurun`.
- **Labels:** MEASURED = run or read here, with a file or log named. CLAIMED = inferred, with the basis given. `P:n` =
  line n of this directory's `patch.diff`.

## 0. Summary

| | |
|---|---|
| patch | `patch.diff`, md5 **`eaeb74070b41fcbaa84061d684799290`**, **180,364 B** (44.0 % of 409,600); +3,384 added lines, longest 367 / 400; 17 files (5 modified base files, 12 new package files) |
| CUDA | `csrc/` byte-identical to v2d's (T6); compiled CUDA / C++ input identical to 79ee7d9d's (sha256 `b3a158ce…`, tag `738f2613`, C++ `a768b442…`) |
| stage 1 | **`STAGE1_SUITES PASS (23 of 23)`** from a private copy, 13:04-13:18 UTC; every v2d suite on the v2e tree plus T1-T6 and T8 (section 4) |
| negative controls | **`NEGATIVE_CONTROLS ALL CAUGHT (34 of 34)`**, 11 of them new for v2e (section 4.1) |
| deviations | section 5: one arithmetic correction of 3.3's buffer bound; the rest are additions for the harness or implementation choices |
| peak transient of one call at 16,384 tokens | U 405,456,384 B analytic (bound 405,996,032), all-local 305,284,096 B (bound 305,346,304); MEASURED within 0.13 MB (section 4b). Not above 550 MB |
| first seen on the H200 | the WGS kernel under the regrouped launch pattern; everything about speed (section 6) |

## 1. What v2e changes

Built by `tools/v2e_edits.py` on a v2d tree (23 exact single-occurrence replacements in 8 files, plus the new
`finalize.py` from `tools/finalize_py.txt`; `build.py`, `packing.py`, `environ.py` and `csrc/` checked byte-unchanged),
then `tools/make_patch.sh` (now 5 base files).

| file | change | where |
|---|---|---|
| `runner.py` | constants `JOB_TOKENS = 64`, `REGROUP_JOBS_PER_EXPERT = 4`, `REGROUP_MAX_ROWS = 24576`, `POST_NORM_EPS`, the process flag `REGROUP_FAILED`; `xbuf` / `obuf` (2 x [384, 4096] bf16) in `shared_state`; `FastMoe.forward_regrouped`; `FastMoe._check_call` (forward's checks, moved unchanged); `RoutePlan`, `regroup_min_tokens`, `regroup_rows_cap`, `count_routes`, `plan_routes`, `copy_route_rows`, `run_regrouped`, `_regroup_pass` | P:2458-2813 |
| `finalize.py` (new) | `_route_norm_weighted_sum_kernel` (Triton) and `route_norm_weighted_sum` | P:1986-2080 |
| `selftest.py` | `REGROUP_BOUND = MIXED_BOUND`, `regroup_statistic`, `check_regroup` | P:3025-3048 |
| `admission.py` | fault-policy text; `_REGROUP`; the check once per build and process (`_check_regroup`, P:245); `SUMMARY_FORMAT` and `log_summary` (P:493-525) | P:52-528 |
| `__init__.py` | the module list names finalize | |
| `muse_spark_fp4_moe.py` | the imports (as `ep_moe/layer.py`, plus `get_is_capture_mode` and `regroup_min_tokens`); `_fast_moe_eligible = False`; the dispatch (P:3310); `_marlin_finalized` (stock's tail, moved unchanged, P:3332); `_takes_large_call_node` (P:3347); `_large_call_capture_stub`, `_large_call_impl`, `_large_call_node = eager_on_graph(capture_stub=...)(...)` (P:3361-3388) | P:3252-3392 |
| `muse_spark_nvfp4_moe.py` | `layer._fast_moe_eligible = eligible`, right after v2d's policy call (P:3427) | |
| `models/muse_spark.py` | `MuseSparkTextForCausalLM.log_startup_summary` (inherited by the entry class `MuseSparkForConditionalGeneration`, `muse_spark_omni.py`) | P:3557 |
| `managers/scheduler.py` | three lines after the post-capture KV sizing block (297e54fd `:1172-1181`): call the model's optional `log_startup_summary()` | P:3543-3545 |

## 2. Review focus (DECISION 3.9), with where to check each point

### 2.1 F8: can any rank take a different number of breaks?

No, by construction (MEASURED by T4a / T4b / T5; the argument is source-read):
- **The predicate** (`_takes_large_call_node`, P:3347-3359) is
  `self._fast_moe_eligible and num_tokens >= regroup_min_tokens(self.top_k, self.global_num_experts) and
  (is_in_breakable_cuda_graph() or not (get_is_capture_mode() or is_in_tc_piecewise_cuda_graph()))`.
  - `_fast_moe_eligible` is set by the hook from v2d's `_fast_moe_eligible(layer, group_size)` (switch, group size,
    gating, dtype, geometry, EP size; no device, build, tensor or admission fact), before admission (P:3427). Its
    function is AST-identical to v2d's (T4a). The class default is `False`, so a layer the hook never saw is never a node.
  - `regroup_min_tokens` reads its two arguments and two constants (T4a); the token count is the bucket's shape during
    capture, the same on every rank.
  - The three getters return process flags (T4a reads their source: `_in_breakable_cuda_graph`,
    `_in_tc_piecewise_cuda_graph`, `is_capture_mode or is_in_breakable_cuda_graph()`).
  - T4a's AST audit allows exactly these reads and fails on mutants reading `self.fast_moe`, the device or a tensor
    value; NE4a/NE4b show the audit and the break count catch such a predicate.
- **Breaks counted** (T4b, SGLang's own `eager_on_graph` in the release image): an admitted and a fallen-back layer
  each take 1 break and 1 barrier per call; four layers give 4 and 4 on an all-fast, an all-stock and a mixed rank.
- **A real capture** (T5): `[op, fast layer's node, stock layer's node, op]` gives 3 segments, 2 breaks, 2 barriers.

### 2.2 Row order = ybuf order, for full and last partial launches

- **The plan** (`plan_routes`, P:2720-2751): one sort of unique keys `expert x (8M) + entry` puts the local routes in
  (expert, token, slot) order; `row = start_e + (g - first_e)` places them first in their expert's block; each block is
  padded to a multiple of 64 rows; padding rows are token 0 with the block's expert. Every row has one route, in
  slot 0 (`row_ids[:, 0]`, columns 1-7 = -1). Launches take rows `[a, min(a + 384, rows))` (P:2805-2812); `rows` is a
  multiple of 64, so every launch, the last partial one included, holds whole 64-row slots in expert order.
- **The kernel** (read from csrc, pinned by T6 and byte-identical to v2d's):
  - route() sorts a launch's local entries by expert, stable in entry order: warps take consecutive entry ranges
    (P:920), per-(warp, expert) offsets are laid out in warp order, and a lane's rank among its peers keeps lane order
    (`q = S.wc[warp][e] + __popc(peers & lanemask)`, P:991-992). With one local entry per row (entry = row x 8) and rows
    in expert order, the sorted position of row r's entry is r.
  - Jobs start at sorted positions (`S.jS = off + q x FT_T`, P:979); the epilogue writes a route's FP32 row at
    `ybuf + (jst + tk) x HD` (P:1655-1656), i.e. at its sorted position; `ybuf` is `scratch[1]` from float `EMAX` on
    (P:1240). So launch rows and `ybuf` rows coincide; `copy_route_rows` copies `ybuf[: b - a]` to `Y[a:b]`.
  - Each expert's count in a launch is a multiple of 64 > `SK_T` (8), so it becomes jobs of exactly `FT_T` = 64 tokens
    (P:809-811, 979): no small job, no mixed job.
- **Tests:** T6 parses `FT_T`, `SK_T`, `MMAX`, `EMAX`, `HD`, the ybuf offset and the epilogue / route lines from csrc;
  T1 checks the plan's invariants (12 sizes from 1 to 16,384 tokens, six routing sets, three rank offsets); T2 runs
  `run_regrouped` with a stand-in launch that sorts entries as route() does and writes `ybuf` at the csrc offset, and
  equals the direct per-token formula bit for bit, last partial launches and splits included; T8 / NE1-NE3 fail on a
  shifted `pos`, a skipped copy and swapped slot experts. The stand-in reproduces route()'s order from the source;
  that the compiled kernel does the same is first seen on the H200 (section 6).

### 2.3 No path where a failed regroup check or a stock layer skips the node

- `_forward_marlin` takes the node (P:3310) before it reads `self.fast_moe` (T4a checks the statement order); inside the
  branch the node call is unconditional.
- `_large_call_impl` (P:3367) runs `fast_moe.forward_regrouped` or, for a layer that kept stock, `_marlin_finalized`
  (stock's tail, moved unchanged): T4a, T4b (the replay function runs the regrouped body for the admitted layer and
  the stock body for the fallen-back one), T5 (both in one real capture).
- A failed regroup check sets `runner.REGROUP_FAILED`; only `forward_regrouped` reads it, inside the node, and then runs
  the chunk loop (T2: the chunk loop's exact result and launches). The predicate never reads it (T4a).

### 2.4 The 2^-4 check bound is a plumbing bound

`REGROUP_BOUND = MIXED_BOUND` (2^-4) on `mixed_statistic` of regrouped against the chunk loop, on 1,536 tokens with
0-3 local routes each. It is the mixed check's engineering threshold (selftest.py's comment), not an agreement claim;
it catches a wrong row map, a wrong expert or a lost launch (T8's defects make T2 fail; NE10 shows a failing check
reaches the M4 replay's criterion). With the stand-in kernel the statistic is 0 (T5, M4); on real weights it is
measured by the H200 job (N5).

## 3. The harness interface (T3's addition, for the v26 job)

1. **The summary line** (the one new `[fast-moe]` literal of the patch: v2d has 5, v2e 6, MEASURED by grep), logged once
   per rank after graph capture and KV sizing:
   - format, `admission.SUMMARY_FORMAT` (P:493):
     `"[fast-moe] %d experts layers: %d fast, %d stock Marlin (reasons: %s); calls of %d tokens or more regroup routes by expert: %s"`
   - arguments: prepared layers, fast, stock, the stock reasons as `kind: count` (most common first) or `none`,
     `regroup_min_tokens(top_k, global experts)` of the model's first eligible experts layer, and the state:
     `on`, `off (no fast layer)` or `off (the load-time regroup check failed)`;
   - example (MEASURED, T4b; it is DECISION 3.7's text):
     `[fast-moe] 60 experts layers: 60 fast, 0 stock Marlin (reasons: none); calls of 8192 tokens or more regroup routes by expert: on`
   - nothing is logged when no experts layer was prepared in the process (switch off, not SM90).
   - **Also changed, not new:** the first fast layer of each build appends one token, `regroup:<statistic>` (e.g.
     `regroup:0.0012`), to v2d's existing per-layer line `"%s: fast path, prmt=%d sc6=%d, build %.1fs, repack+verify
     %.2fs, checks %.2fs, %s"`, after its `mixed:` token. On a failed check that token is `regroup:off` and one warning
     line `"%s: large calls keep the chunk loop (regroup check: %s: %s)"` appears, with the layer's `[fast-moe]
     experts@<offset>` prefix: an unexpected line, as it should be.
2. **The regroup check's statistic:** `selftest.regroup_statistic(fast, layer) -> float` returns it (raises
   `AdmissionRejected` on a nonfinite value or a nonzero row without a local route); `selftest.check_regroup(fast,
   layer, check_time=...)` compares it with `selftest.REGROUP_BOUND` (2^-4) and returns `"regroup:<stat>"`. `layer` needs
   only `global_num_experts`. N5's half-bound is `REGROUP_BOUND / 2`.
3. **`plan_routes` and the hooks.** The outputs are exactly DECISION 3.3's, as a `runner.RoutePlan` (NamedTuple: `rows`,
   `row_token`, `row_ids`, `row_tw`, `pos`; see its docstring). `run_regrouped` calls these by module-global name at call
   time, so the harness can wrap them without editing the patch (T8 does exactly this):
   - `runner.plan_routes(le, counts, host_counts, *, lo) -> RoutePlan`: wrap and edit the returned plan (`_replace`) for a
     shifted `pos` or a swapped slot expert (`row_ids[slot rows, 0]`);
   - `runner.copy_route_rows(y, ybuf, a, b)`: called once per launch, in order; wrap and skip one call for a skipped
     `ybuf` copy;
   - `finalize.route_norm_weighted_sum(y, pos, scores, out, *, eps)`: the per-token sum (looked up as a module attribute);
   - `runner.count_routes(ids, lo)` gives `plan_routes`'s inputs; `runner.REGROUP_FAILED` (a list; non-empty = off).
   The names DECISION section 3 gives are kept: `runner.run_regrouped(fast, *, x, ids, tw, out)`, `runner.plan_routes`,
   `MuseSpark1xFp4Experts._takes_large_call_node(num_tokens)`; also `FastMoe.forward_regrouped(..., out)`.

## 4. Stage 1 on `eaeb7407` (all MEASURED)

**Final run:** `tools/run_tests_v2e.sh` from a private copy, 13:04:23-13:17:49 UTC in dev-job
`20261114T130423-m0e-v2e-stage1-final-06fee72d2e47` (`<J4>`); evidence `evidence/stage1/suites/`. Python 3.12.14, torch 2.14.1+cu130, triton 3.8.0 (`.venv-judge`);
the release image by digest `f832b5c3…` for T4b, T5 and the companion; the local GPU (RTX 5070 Ti, sm_120) through
`dev/gpurun` for T3, T5 and M4.
- The copy step verifies this packet's, v2d's and the rebase packet's MD5SUMS in the copy. After the run, every packet
  input is byte-identical to the private copy's (section 4.2).
- Fresh depth-1 fetch of 297e54fd (`git fetch --depth 1`, in `<J0>`).
- Result: **`STAGE1_SUITES PASS (23 of 23)`**, every suite exit 0 with its pass line.

| # | suite | result | evidence (`evidence/stage1/suites/`) |
|---|---|---|---|
| 1 | private copy | COPY_OK | `copy.log` |
| 2 | patch md5, size | `eaeb74070b41fcbaa84061d684799290 180364` | `patch_md5.log` |
| 3 | 79ee7d9d's md5 | `79ee7d9d931d8658f699fa49fed5a5e9` | `ref_patch_md5.log` |
| 4 | `check_patch.py --selftest` | PASS | `check_patch_selftest.log` |
| 5 | `check_patch.py` | **CLEAN**; +3,384 lines, 17 files, longest 367 / 400; 180,364 / 409,600 B | `check_patch.log` |
| 6-9 | make_tree: v2e (17 files), 79ee7d9d, v2d, v2c (14 each) | strict `git apply --whitespace=error-all` on full 297e54fd archives; every file md5 as listed | `make_tree*.log` |
| 10 | `fixtures_cpu.py` (v2d's, full) | **117/117** | `fixtures_cpu.log`, `.json` |
| 11-12 | dry run, schema | DRYRUN OK (10/10 defects, mixed and self-test controls true); 8/8 | `dryrun_probe_cpu.log`, `schema_vs_dryrun.log` |
| 13 | compiled input against 79ee7d9d | IDENTICAL (LUT, PRMT, SC6: load_inline calls, g++ -E token streams); reproduces `evidence/compiled_input_rebase_vs_v2e.json` | `compiled_input.log` |
| 14 | device proof | **IDENTICAL, 19/19** (v2d's 18 + item 13, `runner.py`) | `device_code_proof.json` |
| 15 | lint (17 files) | PASS: ruff check, ruff format, isort; codespell only the three known `ue` in compiled CUDA | `lint/` |
| 16 | `regroup_cpu.py`: T1, T2, T4a, T6, T8 | **40/40** | `regroup_cpu.log`, `.json` |
| 17 | `node_image.py --mode cpu`: T4b | **13/13** (release image) | `node_image_cpu/` |
| 18 | `finalize_gpu.py`: T3 | **7/7** (B bit-identical in every case) | `finalize_gpu.log`, `.json` |
| 19 | `node_image.py --mode gpu`: T5 | **5/5** (release image, local GPU) | `node_image_gpu/` |
| 20 | M4 replay on v2e | PASS: 4/4 fast; reserved - allocated **17.9 MiB** (< 64); allocated delta 68.09 MiB against 67.06 MiB of tensor arithmetic; the regroup check ran once and passed (`regroup:0` with the stand-in) | `m4_replay_v2e.*` |
| 21 | M4 replay on v2c (positive control) | PASS: 796.9 MiB stranded | `m4_replay_v2c.*` |
| 22 | CPU companion on v2e (this packet's port) | **72 passed of 72** | `companion_cpu/` |
| 23 | CPU companion on v2d (v2d's port, unchanged) | **72 passed of 72** | `companion_cpu_v2d/` |

**Notes on the numbers:**
- **T3, report-only form A** (stock's no-weight variant on the FP32 rows, then torch's BF16 rounding): rows that differ
  from v2e's kernel per case, T = 1 / 31 / 32 / 384 / 777 / 1,537: 0 / 0 / 2 / 26 / 54 / 119; elements 0 / 0 / 4 / 29 /
  66 / 142, of which 0 / 0 / 0 / 1 / 3 / 7 at FP32 rounding ties; largest ordinal difference 1, 4, 26,642 and 23 BF16 steps for
  T >= 32 (not investigated further). Form B, stock's kernel as stock Marlin calls it, is bit-identical
  in all 7 cases. So stock's kernel is not bit-stable across its own constexpr variants; B is the comparison that
  matters (deviation 4).
- **M4, 17.9 MiB against v2d's 3.9:** the snapshot's partly used segments are the scratch's 70 MiB segment (68.0 MiB
  used, as in v2d), **a 20 MiB segment holding 6.0 MiB** (the two 3 MiB launch buffers: PyTorch rounds requests of 1-10
  MiB into 20 MiB segments) and a 2 MiB segment (0.1 MiB). So the launch buffers strand 14 MiB per device, counted as
  weight memory (section 7). Hook time per layer 1.97-1.98 s for layers 1-3 against v2c's 1.96-1.98 s in the same run
  (the first layer of v2e, 3.0 s, includes the regroup check and the finalize's Triton compile).
- **Fixture margins** (the mixed check, from `fixtures_cpu.json`): clean 0.00123, weakest planted defect 0.375, bound 0.0625.

### 4.1 Negative controls

`tools/negative_controls_v2e.sh` on the final run's work dir, 13:17-13:36 UTC in `<J4>`:
**`NEGATIVE_CONTROLS ALL CAUGHT (34 of 34 run; 34 in this script)`** (`evidence/stage1/negative/`). Each control must exit
non-zero and print its named failure lines.
- **Kept from v2d, on the v2e tree** (20): N1 (one CUDA byte), N3 (the stale two-build tree), N4 (fixtures on
  79ee7d9d), N7 (v2), N8 (v2b), N9 (v2c: M1a, M2, M3), N10 (the M4 v2d criterion on v2c), N11 (a string in
  `verify_banks`), MB1-MB4, MC1, MU4, MR1, MR2, MD1-MD3, N6 (the runner without its Python).
- **Changed for v2e** (3): N2E (one statement of `run()`: the proof's item 13 reports DIFFERENT with the CUDA pins
  true), N12E (v2d's companion port on v2e: exactly the two dispatch cases fail, on the missing
  `_takes_large_call_node`, 70 of 72 pass), N5E (a misformatted line: ruff format fails).
- **New for v2e** (11): NE1 shifted `pos` (T1 and T2 fail), NE2 the first launch's ybuf copy skipped (T2), NE3 slot
  experts reversed (T1, T2), NE4a / NE4b the predicate reading `self.fast_moe` (T4a's audit; T4b's break counts),
  NE5 `JOB_TOKENS = 32` (T6), NE6 the finalize's slot order reversed (T3, local GPU), NE7 the summary text changed,
  NE8 the scheduler call removed, NE9 the node without its capture stub (T4b each), NE10 a failing load-time regroup
  check (`REGROUP_BOUND = 0`: the M4 replay's v2e criterion fails, local GPU).

### 4.2 Inputs of the run

After the run, every file of this packet that the run read (39: everything except REPORT.md, PR_DESCRIPTION.md,
MD5SUMS and `evidence/stage1/`) is byte-identical to the private copy's, and the copy holds no other file (MEASURED,
`cmp` and a file-list diff: 0 differences). Added to the packet after the run, not stage 1 inputs:
`evidence/stage1/` (the run's logs), `tools/peak_transient_gpu.py` and `evidence/peak_transient_gpu.json` (section 4b),
REPORT.md and PR_DESCRIPTION.md.

**Proposed line for T3** (write it only after the reviews):
```
STAGE 1 PASS md5=eaeb74070b41fcbaa84061d684799290 2026-11-14T13:18Z serving/m0e_v2e_20261114/evidence/stage1/ (v2e = v2d + the large-call path of DECISION_fable.md 3: routes regrouped by expert into 64-row single-expert slots in front of the unchanged WGS kernel, a Triton per-token finalize with stock's operations, an eager node of the breakable prefill graph for calls of 8192 tokens or more with a rank-uniform predicate, the [fast-moe] summary line after graph capture and KV sizing; host-side only, base 297e54fd; tools/run_tests_v2e.sh from a private copy, exit 0, 23 of 23: patch md5 + 180,364 B, check_patch --selftest PASS, CLEAN, make_tree on full 297e54fd archives (v2e 17 files, 79ee7d9d, v2d, v2c), fixtures_cpu 117/117, dryrun_probe_cpu OK 10/10, schema 8/8, compiled input identical to 79ee7d9d, device proof IDENTICAL 19/19 (CUDA b3a158ce, tag 738f2613, C++ a768b442; csrc = v2d's), lint PASS, regroup_cpu 40/40 (T1 T2 T4a T6 T8), node_image cpu 13/13 (T4b, release image), finalize_gpu 7/7 (T3, local GPU), node_image gpu 5/5 (T5, real BreakableCUDAGraphCapture), M4 v2e 17.9 MiB (< 64) with the regroup check passed, M4 v2c positive control 796.9 MiB, CPU companion 72/72 on v2e and 72/72 on v2d; negative controls 34 of 34 caught; the WGS kernel under the regrouped launch pattern not run (sm_90a), first seen on the H200)
```

## 4b. Peak transient GPU memory of one regrouped call (for the H200 rule M1)

**Window:** `FastMoe.forward_regrouped` / `runner.run_regrouped(fast, x, ids, tw, out)` with `x`, `ids`, `tw` and `out`
allocated by the caller, as in the server: `_forward_marlin` allocates `out` before the node (in a graph replay it is
the graph's static buffer, so no new allocation). The persistent buffers are not part of a call: `shared_state`'s
scratch (164,685,344 B, holding `ybuf`) and `xbuf` / `obuf` (2 x 3,145,728 B) are allocated at load. The kernel and the
Triton finalize allocate nothing (scratch, `xbuf`, `obuf` and `out` are passed in); `index_select(..., out=xbuf)` and
`copy_route_rows` (`Y[a:b].copy_(ybuf)`) allocate nothing.

**What a call allocates** (source-read, P:2697-2813; T = tokens of the call, m = tokens of a pass, n = 8m entries):

| item | bytes | lifetime |
|---|---|---|
| `count_routes`: `ids.to(int64)`, `local`, three bool masks, `le` | 64m + 64m + 3 x 8m + 64m (`le` int64 [m, 8] = 64m stays) | `le` for the whole pass, also while the pass's halves run; the rest freed inside the call |
| counts (bincount, 33 int64), prefix sums (32 int64 each) | 512 B each (allocator minimum) | pass |
| sort: keys `le x n + arange` (8n, plus two 8n operands), `torch.sort` outputs (2 x 8n) and its internal buffers | about 64n | inside `plan_routes`, before `Y` exists |
| plan temporaries: `expert`, `row` and its operands, `entry // 8`, `repeat_interleave` | at most about 3 x 8R + 2 x 8 x rows (R = routes of the pass) | inside `plan_routes` |
| **plan outputs** (`RoutePlan`): `row_token` int64 [rows], `row_ids` int32 [rows, 8], `row_tw` FP32 [rows, 8] | **72 x rows** | pass |
| **`pos`** int32 [m, 8] | **32m** | pass |
| **`Y`** FP32 [regroup_rows_cap(m), 4096] | **16,384 x regroup_rows_cap(m)**; 402,653,184 at the cap (every m >= 2,820) | the launch loop and the finalize |
| `tw.to(float32)` | 32T, only if the caller's weights are not FP32 contiguous (0 in the measurement and for FP32 top-k weights) | call |

Everything inside `plan_routes` is freed before `Y` is allocated, so the peak is in the launch loop:

  **peak = 16,384 x regroup_rows_cap(m) + 72 x rows + 32 x m + 64 x (sum of m over this pass and every pass above it)**,
  at the pass that maximises it (plus the 32T conversion if it applies, and small tensors at 512 B each).

**At T = 16,384:**

| routing | passes | the peak pass | Y | 72 x rows | pos | le of the split stack | **analytic peak** | MEASURED growth (local GPU) |
|---|---|---|---|---|---|---|---|---|
| U (top-8 over 256: about 1 local route per token) | 1 | m = 16,384, rows 17,088 (seed 7) | 402,653,184 | 1,230,336 | 524,288 | 1,048,576 (16,384) | **405,456,384** | 405,582,848 (+126,464) |
| U, bound for any U realisation (rows <= 24,576, else it splits) | 1 | rows <= 24,576 | 402,653,184 | <= 1,769,472 | 524,288 | 1,048,576 | **<= 405,996,032** | |
| all-local (8 distinct local experts per token) | 8 (depth 3) | m = 2,048, rows 17,536 | 301,989,888 (18,432 rows) | 1,262,592 | 65,536 | 1,966,080 (16,384 + 8,192 + 4,096 + 2,048) | **305,284,096** | 305,412,096 (+128,000) |
| all-local, bound (rows <= 8 x 2,048 + 32 x 63 = 18,400) | 8 | | 301,989,888 | <= 1,324,800 | 65,536 | 1,966,080 | **<= 305,346,304** | |
| any routing (Y at the cap, rows <= 24,576, `le` stack < 128T, `pos` <= 32T) | | | 402,653,184 | <= 1,769,472 | <= 524,288 | < 2,097,152 | **< 407,044,096** | |

- **MEASURED** with `tools/peak_transient_gpu.py` (`evidence/peak_transient_gpu.json`; RTX 5070 Ti, torch 2.14.1+cu130,
  `dev/gpurun`): the real runner and Triton finalize with the stand-in launch in record-only mode; one warm-up call,
  then `reset_peak_memory_stats` and `max_memory_allocated - memory_allocated` across the call. The measured growth
  exceeds the analytic peak by 126-128 KB: the stand-in's own per-launch temporaries (ids, masks and a sort over at most
  3,072 entries) and 512-byte rounding. The real kernel allocates nothing, so the H200 should read slightly less.
- **Not above 550 MB.** With the rule's x 1.10: U **446,595,635 B** (from the U bound 405,996,032), all-local
  **335,880,934 B** (from 305,346,304), any routing 447,748,506 B. All three are under Fable's 450 MB.
- **If M1's window included `out`** (134,217,728 B at 16,384 tokens, bf16 [T, 4096]), U would read about 540 MB, and
  x 1.10 about 594 MB. `out` is the experts layer's output, not the regrouped path's memory; I recommend measuring with
  `out` allocated before `reset_peak_memory_stats`. For comparison, stock Marlin allocates `cache13` (T x 8 x 8,192
  bf16 = 2 GiB) and `cache2` (1 GiB) at 16,384 tokens.
- Allocator effects beyond `max_memory_allocated` (cached but unallocated blocks, segment rounding) are not in this
  number; the M4 replay covers them for load, not for serving.

## 5. Deviations from DECISION section 3

1. **3.3's buffer bound is corrected** (an arithmetic slip, not a design change). 3.3 gives `rows_cap = min(24576, 384
   x ceil(8M / 384))`, but a pass also holds up to 63 padding rows per expert: M = 100 tokens with 8 local routes each,
   25 per expert, gives 2,048 rows against that formula's 1,152 (MEASURED, T1). In a split pass (for example 2,048 of
   16,384 all-local tokens: up to 18,400 rows against 16,512) the buffer would overflow. `regroup_rows_cap(m) = min(24576,
   384 x ceil((8m + 32 x 63) / 384))` still depends on m only (one size per token count) and equals 24,576 for every
   m >= 2,820, so every call of 8,192 tokens or more allocates exactly the 3.5 size (403 MB). T1 checks `rows <=
   regroup_rows_cap(m)` on every case. I made this correction instead of stopping because it is a bound the spec
   itself states the purpose of; T3 or Fable may veto it.
2. **Additions for the harness** (section 3): `count_routes`, `copy_route_rows`, `RoutePlan`, `regroup_statistic`,
   `REGROUP_BOUND`, `SUMMARY_FORMAT`; the summary line's two `off` states (3.7 gives only `on`).
3. **Implementation choices the spec leaves open:**
   - the predicate writes condition 2 as `num_tokens >= regroup_min_tokens(top_k, global_experts)` (ceiling division),
     equal to 3.2's product form for integers (T1 checks 8,150-8,250);
   - `muse_spark_fp4_moe.py` imports `regroup_min_tokens` from `runner` at module level (runner imports torch and
     `finalize`, which imports triton; the file already imports a Triton module at its top). The hook's import of
     admission stays lazy and guarded, as in v2d;
   - `FastMoe.forward`'s checks move unchanged into `_check_call`, shared with `forward_regrouped` (proof item 13 checks
     the move statement by statement); `run` and the chunk loop are unchanged;
   - `log_summary(min_tokens=...)`: the model passes the threshold of its first eligible experts layer, so the line
     states the predicate's own number; `log_startup_summary` returns without a log line if no layer is eligible or the
     package fails to import (the hook logged that at load);
   - the regroup check runs inside `_prepare`'s `try`, after the mixed check, so v2d's damage check (synchronize, then
     `verify_banks`) still follows its launches. It catches every `Exception` as 3.6 says (warning, process flag); a
     sticky CUDA error then surfaces at that synchronize as `torch.AcceleratorError`, which v2d's policy turns into
     `FastMoeIntegrityError`;
   - `xbuf` / `obuf` are zero-initialized.
4. **Tests:** T3's pass criterion is stock's kernel as stock Marlin calls it (weight-first on BF16 expert outputs), bit
   for bit. A second form, stock's no-weight variant on the FP32 rows, is report only: stock's kernel is not
   bit-stable across its own constexpr variants (MEASURED, section 4). T4's break counts run in the release image
   (T4b) because they need SGLang's `eager_on_graph`; T4a (AST) runs in the judge venv.

## 6. Unverified locally (first seen on the H200 or in stage 4)

- **The WGS kernel under the regrouped launch pattern.** This PC is sm_120; the kernel is sm_90a. Every regrouped test
  here uses a stand-in launch that reproduces route()'s order and the ybuf layout from the source. That the compiled
  kernel orders a launch of 64-row single-expert slots as read, and that about 45 back-to-back launches with a ybuf
  read between them are race-free, is first measured by the H200 job (DECISION 4.4-4.6, K1).
- **The regroup check on real weights** (its statistic, N5) and the numerics against stock (N1-N4).
- **Speed:** nothing here measures it (DECISION 4.3).
- **The node in a real server:** capture of all 74 prefill buckets on 8 ranks with the barrier per break, the graph pool
  pre-carve with `Y` in the warm-ups (3.5), the startup time (R6), the host sync per MoE layer at replay (R5).
- **Triton on sm_90:** the finalize kernel compiled and ran only on sm_120 here (triton 3.8.0); bit identity with stock
  on the H200 is CLAIMED from the same source and compiler, not measured.
- **The live organizer rules** were not re-read (no network or okc command in this round): `check_patch.py`'s
  constants equal the 2026-11-11 21:06 UTC snapshot's `serving_api.json` (prefix, forbidden prefix, suffixes, 409,600
  B, 400 characters), and its forbidden-word list is a strict superset of the API's (9 against 5, all 5 included;
  MEASURED with `tools/rules_vs_api.py`, which reports the list as DIFFERS because it compares equality).

## 7. Decisions, sessions

- **Decision (deviation 1):** 3.3's pass-buffer bound corrected to count padding (section 5.1), instead of stopping:
  reversible, and the spec states the bound's purpose (one size per token count), which the correction keeps.
- **Decision:** `run_regrouped(fast, x, ids, tw, out)` takes its arguments positionally or by keyword, as 3.3 writes it,
  so the v26 harness can call it either way. A full rehearsal of stage 1 ran on the first build, `615c64d8` (the same
  code with those arguments keyword-only): 23 of 23 suites passed (`20261114T123120-m0e-v2e-stage1-run-ffd69268a607`).
  Its controls caught 29 of 34; the 5 misses were defects of my own harness, fixed before the final run:
  - NE1, NE4b: `regroup_cpu.py` / `node_image.py` raised an IndexError on the planted defect instead of printing their
    FAIL lines (each test group now reports an exception as a failed check, and a defect is reported before any index
    it would break);
  - NE7, NE8, NE9: the node test failed exactly the intended check, but the control looked for the line in a log that
    held only the verdict (`node_cpu` now echoes the test's own log).
- **Decision:** T3's criterion is stock's kernel as stock Marlin calls it; stock's no-weight variant is report only
  (section 5.4).
- **Decision:** v2d's controls N2 (a comment in `runner.py`), N5 (lint on 79ee7d9d, which lacks `finalize.py`) and N12
  (ev4's companion on v2d) are replaced by N2E, N5E and N12E (`tools/negative_controls_v2e.sh` header).
- **Decision:** `box/m0e_score.py`'s `EXPECTED_PATCH_MD5` (a CPU-test copy) is v2e's md5, as each earlier version set it.
- **Not changed, MEASURED:** the two 3 MiB launch buffers share one 20 MiB allocator segment (PyTorch rounds requests of
  1-10 MiB into 20 MiB segments), so 14 MiB stay reserved but unallocated per device, counted as weight memory (M4:
  17.9 MiB against v2d's 3.9). The spec's layout is kept; one fix, if wanted, is to place them in the scratch's unused
  bf16 region (coupling to the kernel's scratch layout) or to allocate them in one tensor of at least 10 MiB.
- **Not done:** Opus's v2d notes for the box memory report (fast / stock / SC6 counts per arm, a stand-in allocation
  between MoE layers in the M4 replay) are for the v26 builder.
- **Sessions:** finished at the end; the cancelled first attempt `20261114T123042-m0e-v2e-stage1-5250eb436276` expires on
  its own.
