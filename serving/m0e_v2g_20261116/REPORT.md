# M0e v2g (v2e + row-sharded MoE projections in prefill) on SGLang 297e54fd: report

## r1 (2026-11-16, 19:15-19:56 UTC): md5 `b74ab50871dffaa5ac1d7f9aef3d05f4`, 191,520 B, supersedes `047ddc3b`

T3's brief of ~19:10 UTC: Sol's review (`REVIEW_sol.md`, md5 `8abebea1…`) found one blocking [SCORE] defect F1, also
Opus's note N1 (`REVIEW_final_opus.md`): `_row_shard_gemm` saved and restored only the first field of PyTorch's BF16
policy `(allow_reduced_precision, allow_splitk)`; the bool setter writes `(value, True)`, so a caller's `(False, False)`
came back as `(False, True)`.
- **Fix (patch bytes):** `allowed = (allow_bf16_reduced_precision_reduction, allow_bf16_reduced_precision_reduction_split_k)`;
  the GEMM runs with `(False, allowed[1])` (FP32 reductions, the caller's split-K restriction kept, never loosened); the
  `finally` restores the tuple. Docstring: the two fields, and "keeps the shard's reductions in FP32, as the replicated
  GEMM's are" (was "keeps a row's result independent of the sharding", Opus N1). Nothing else changed: the diff against
  `047ddc3b` is this function only (MEASURED, `diff` of the two patches). The default `(True, True)` gives `(False,
  True)` inside, as before, so every T3 / T3c / T7 number is unchanged in kind.
- **Regression test (T2), fail-first:** for the policies `(False, False)`, `(True, True)` and `(False, True)`, after a
  return and after an exception, the GEMM sees `(False, the caller's split-K)` and the policy is restored exactly. On
  `047ddc3b`: FAIL (`FORWARD_TP_IMAGE 10/11`); on r1: `11/11` (`evidence/r1_failfirst/`, MEASURED).
- **Deviation:** T3's brief listed `(True, False)`; the pinned PyTorch refuses to set it ("allow_splitk=False is not
  supported when reduced precision reductions are enabled", MEASURED), so the test asserts the refusal and covers the
  three policies PyTorch accepts.
- **Other tests:** T3, T3c and T7 now assert both fields at their default after every call; I9 pins the new helper body.
  New controls NG12 (restore only the first field: 047ddc3b's defect) and NG13 (split-K loosened inside); NG9 retargeted.
- **Docs only:** PR_DESCRIPTION gets Opus's N2 (bit-identity holds where the dispatch reaches cuBLAS; the CuTe-DSL route on
  Blackwell; the path runs on every non-CPU device) and N3 (NCCL's algorithm choice for the reduce-scatter).
- **Not rerun:** T6 (the tiny model, stage 2a at TP1): the helper never runs at TP1; the `047ddc3b` arm stands.
- **Stage 1 and controls on r1:** **`STAGE1_SUITES PASS (31 of 31)`** from a private copy, 19:24:32-19:35:53 UTC in dev-job
  `20261116T192424-m0e-v2g-r1-stage1-2f7050a1eec1`, pinned (`evidence/stage1/suites/`; T2 11/11, T3 5/5 with 0 differing
  elements, T3c 7/7, T7 5/5, identity 8/8, everything else as for `047ddc3b`); then **`NEGATIVE_CONTROLS ALL CAUGHT (47 of
  47 run; 47 in this script)`** (`evidence/stage1/negative/`, NG12 and NG13 new). After the run the private copy and the
  packet were byte-identical (0 differences). `047ddc3b`'s stage 1 evidence moved to `evidence/stage1_047ddc3b/`.
- **Proposed line for T3** (after the reviews):
  ```
  STAGE 1 PASS md5=b74ab50871dffaa5ac1d7f9aef3d05f4 2026-11-16T19:36Z serving/m0e_v2g_20261116/evidence/stage1/ (v2g-r1 = 047ddc3b + REVIEW_sol.md F1's fix: _row_shard_gemm saves and restores both fields of PyTorch's BF16 reduction policy and keeps the caller's split-K restriction; tools/run_tests_v2g.sh from a private copy, exit 0, 31 of 31, as 047ddc3b's plus T2's two-field regression (fail-first: 10/11 on 047ddc3b, 11/11 on r1); negative controls 47 of 47 caught; T6 not rerun (TP1, the helper does not run); NCCL on 8 ranks not run locally)
  ```

---

The sections below are the `047ddc3b` report; its numbers stand for r1 except where the r1 section above says otherwise.


Written 2026-11-16 (16:35-18:45 UTC) by the implementation sub-agent (Opus 5.5) for T3, under Yannic's approval of
the final round.
- **Input:** `DECISION_fable.md` (Fable 5.2, md5 `fc14bdd26af3fd6dbcd8d59301903a4b`), built as its section 3; then
  `DECISION_fable_t3.md` (md5 `db178548b0399d2b3d2b5277edecfb7a`, option (a)) after this round's T3 finding.
- **Base:** v2e, `eaeb7407` (`../m0e_v2e_20261114/`, not edited). Upstream main `48e35583bd0ebf251637d5b670a615145ce85564`
  for the backported helpers (its `layers/layernorm_sp.py`, md5 `c43855454a2275357b9ea99381c622e0`, kept as
  `evidence/main_48e35583_layernorm_sp.py`; it equals Fable's artifact).
- **Sessions:** dev-job `20261116T163049-m0e-v2g-build-d89d2ab93e59` (`<J0>`: fetches, trees, probes, the tiny model) and
  `20261116T180651-m0e-v2g-stage1-final-4e2a8c36a202` (`<J1>`: the final stage 1 and the negative controls); the others
  in section 8.
- **Limits:** no VM, no okc command, no git write, no `STAGES.log`. umask 022. Local GPU only through `dev/gpurun`; heavy
  CPU work pinned (`taskset -c 6,7,14,15 nice -n 19 ionice -c 3`, docker `--cpuset-cpus=6,7,14,15 --cpu-shares=2`).
- **Labels:** MEASURED = run or read here, with a file or log named; CLAIMED = inferred, basis given. `P:n` = line n of
  this directory's `patch.diff`.

## 0. Summary

| | |
|---|---|
| patch | `patch.diff`, md5 **`047ddc3bebe3e41e4b6b57b5e1781580`**, **191,232 B** (46.7 % of 409,600); 18 files (6 modified base files, 12 new package files); +3,555 / -3 lines, longest 367 / 400; `check_patch.py` CLEAN |
| against v2e | 3 files change: `layers/layernorm_sp.py` (the helpers), `models/muse_spark.py`, `environ.py`; the other 15 v2e files byte-identical (T5) |
| stage 1 | **`STAGE1_SUITES PASS (31 of 31)`** from a private copy, 18:07-18:19 UTC; v2e's whole suite on the v2g tree plus T1-T5, T3c, T7 and the invariants (section 4) |
| negative controls | **`NEGATIVE_CONTROLS ALL CAUGHT (45 of 45 run; 45 in this script)`**, 11 of them new for v2g (section 4.1) |
| T3 history | the first draft `dc39edfc` (190,371 B) **FAILED T3 as written**: 11 of 50 (GEMM, bucket) cases outside the bound on the local GPU (`evidence/t3_local/`); it never goes to the judge. `047ddc3b` adds `_row_shard_gemm` (Fable's option (a)) and passes T3 with 0 differing elements at all 50 cases, and T3c under capture |
| stage 2a (T6) | tiny model at TP1: every turn 220 tokens at c=1 and c=4 (v2e twice, v2g twice); `[row-shard] ... off (TP1)`; agreement uninformative (v2e matches itself on 0 turns) |
| not local | NCCL with 8 ranks, the collectives' rate, sm_90 cuBLAS: the judge check is the first real 8-rank run (DECISION 4.1) |

## 1. What v2g changes

Built by `tools/v2g_edits.py` on a v2e tree (the v2e tree's 17 files checked against `tree_v2e.md5` first, 297e54fd's
`layernorm_sp.py` by md5), then `tools/make_patch.sh` (now 6 base files).

| file | change | where |
|---|---|---|
| `layers/layernorm_sp.py` | `import torch.distributed as dist`; after `sp_exit_gather`, `_group_size_rank`, `shard_token_rows`, `all_gather_token_rows`, `reduce_scatter_token_rows`: main 48e35583's lines 136-190 byte for byte | P:19-94 |
| `models/muse_spark.py` | `ForwardMode` import; `_ROW_SHARD_MIN_TOKENS = 4096` (P:3647); `_row_shard_gemm` (P:3650, DECISION_fable_t3 4); `MuseSpark1xMoE._row_shard_sizes` (P:3675); the `__init__` flag (P:3685); `_forward_tp`'s gate and keywords (P:3699); `_runs_row_sharded` (P:3714); the unpool branch (P:3735) and the pool branch (P:3756); `_log_row_shard_summary` and its call in `log_startup_summary` (P:3790) | P:3627-3830 |
| `environ.py` | `SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ = EnvBool(True)` with a two-line comment, after v2e's switch | P:15 |

The code is DECISION 3.1's, statement for statement, plus Fable's T3 helper. Implementation choices are in section 6.

## 2. Invariants (DECISION 3.2, DECISION_fable_t3 4), and where each is checked

| # | how it holds | test |
|---|---|---|
| I1 | the gate and the flag read only configuration, forward mode, T, dtype, `sp_active`, compile state | `identity_cpu` (AST allow-list; NG4 caught) |
| I2 | the module minus the additions is AST-identical to v2e's, module-wide | `identity_cpu` I2 |
| I3 / I4 / I5 | unpool = reduce-scatter -> `_row_shard_gemm` (BF16 out) -> gather to T, first statement; pool = shard -> `_row_shard_gemm` -> gather to T; full `[T, 8192]` returned | `identity_cpu`; T2 (shapes, bit-equality) |
| I6 | the experts get T rows (trim), pad rows zero | T1 (NaN-poisoned buffers, every residue mod W), T2 at T = 4,100 (NG6 caught) |
| I7 | `row_shard = ar_workspace is None and self._runs_row_sharded(...)` | `identity_cpu` I7 |
| I8 | no new weights, tensors kept across calls, streams, communicators or eager nodes; the only new state is the class set of ints (log only) | source; T7 (no new segment or break) |
| I9 | the flag only inside `_row_shard_gemm`, set then restored in try / finally; the helper only in the two branches; no direct dispatch there | `identity_cpu` I9 (NG11 caught); T2 (stub: False inside, restored after return and exception); T3 / T3c (default after every call); NG10 caught |

## 3. Numerics

- **C1, C2, C5:** T1 and T2 show bit-identical sharded and replicated pipelines on exact data for W 2 / 4 / 8 and every
  residue of T mod W; all ranks hold identical tensors.
- **C3 (sum order), T4 report:** ring and tree BF16 sums of 8 sparse partials differ in 42.5 % of elements (largest
  differences at sign changes near zero); NCCL already chooses the order for stock's all-reduce.
- **C4 (GEMM rows), T3:**
  - `dc39edfc` (the first draft, direct `bf16_gemm_dispatch` on the shard): **FAIL as written**. On the RTX 5070 Ti
    with PyTorch's default `allow_bf16_reduced_precision_reduction=True`, cuBLAS picks split-K with BF16 partial sums
    at some shard sizes: 11 of 50 (GEMM, bucket) cases outside the bound (9 pooler, 2 unpooler; error ratio 1.22-1.42,
    26.8-35.9 % of elements differ); with FP32 reduction all 50 bit-identical (`evidence/t3_local/`, MEASURED).
  - `047ddc3b` (`_row_shard_gemm`, Fable's option (a)): **0 differing elements at all 25 buckets x 2 GEMMs x 8 shards**,
    ratio 1.000; controls: the plain dispatch fails at 4,096 (ratio 1.417 / 1.425), the helper without its restore fails
    the default-flag assertion.
  - **T3c:** the helper captured in `torch.cuda.graph` and in SGLang's `BreakableCUDAGraphCapture`, 6 replays over 3
    real-valued inputs at 512 / 1,024 (pooler) and 512 (unpooler) rows: bit-identical to the eager replicated rows; the
    captured plain dispatch differs (power shown). Report only, replay time (sm_120, not the H200): 512 rows 0.402 ms
    with the helper against 0.395 ms plain; 1,024 rows 0.804 against 0.762; 2,048 rows 1.522 against 1.528.
  - **T3d** (DERIVED from source at 297e54fd): at the shard sizes `bf16_gemm_dispatch` reaches `F.linear`
    (`layers/quantization/unquant.py:458`) on Hopper: the GEMV route needs `m == 1`
    (`kernels/ops/gemm/hopper_bf16_gemv.py:58-82`), the split-K and CuTe-DSL routes need the CuTe-DSL backend, which
    requires SM100 (`unquant.py:293-295, 331-339`).
- Synthetic weights only: the checkpoint is gated (no token this round). Fable's 6: the claim is equality by kernel
  choice, which does not depend on values.

## 4. Stage 1 on `047ddc3b` (all MEASURED)

**Final run:** `tools/run_tests_v2g.sh` from a private copy, 18:07:02-18:18:53 UTC on 2026-11-16 in `<J1>`, pinned;
evidence `evidence/stage1/suites/`. Python 3.12, torch 2.14.1+cu130, triton 3.8.0 (`.venv-judge`); the release image
by digest `f832b5c3…` for the image suites; the local GPU (RTX 5070 Ti, sm_120) through `dev/gpurun`; the 297e54fd
clone and lint venv of `<J0>`. The copy step verifies this packet's, v2e's, v2d's and the rebase packet's MD5SUMS.
Result: **`STAGE1_SUITES PASS (31 of 31)`**, every suite exit 0 with its pass line.

| # | suite | result |
|---|---|---|
| 1-5 | copy, patch md5 / size, 79ee7d9d md5, `check_patch --selftest`, `check_patch` | COPY_OK; `047ddc3bebe3e41e4b6b57b5e1781580 191232`; `79ee7d9d…`; PASS; **CLEAN** (+3,555 / -3, 18 files, longest 367 / 400) |
| 6-10 | make_tree v2g (18 files), 79ee7d9d (14), v2e (17), v2d (14), v2c (14) | strict `git apply --whitespace=error-all` on full 297e54fd archives; every file md5 as listed |
| 11 | `fixtures_cpu.py` (v2d's) | **117/117** (mixed margins: clean 0.00123, weakest defect 0.375, bound 0.0625) |
| 12-13 | dry run, schema | DRYRUN OK (10/10 defects); 8/8 |
| 14 | compiled input against 79ee7d9d | IDENTICAL (LUT, PRMT, SC6); reproduces `evidence/compiled_input_rebase_vs_v2g.json` |
| 15 | device proof | **IDENTICAL, 19/19** (CUDA `b3a158ce…`, tag `738f2613`) |
| 16 | lint (18 files) | PASS (ruff check, ruff format, isort; codespell only the three known `ue`) |
| 17 | `regroup_cpu.py` (v2e's) | 40/40 |
| 18 | `node_image.py --mode cpu` (v2e's) | 13/13 |
| 19 | `finalize_gpu.py` (v2e's) | 7/7 |
| 20 | `node_image.py --mode gpu` (v2e's) | 5/5 |
| 21 | M4 replay, v2e's criterion, on the v2g tree | PASS: 4/4 fast, reserved - allocated 17.9 MiB (< 64), allocated delta 68.09 MiB against 67.06 MiB |
| 22 | M4 replay on v2c (positive control) | 796.9 MiB stranded |
| 23-24 | CPU companion: v2e's port on v2g; on v2e | 72/72; 72/72 |
| 25 | `identity_cpu.py`: T5 identity, I1, I2, I3-I5, I7, I9 | **8/8** |
| 26 | `rows_cpu.py`: T1 | **9/9** (W 2 / 4 / 8, every residue, the real width; 5 planted defects caught) |
| 27 | `sumorder_cpu.py`: T4 | report (section 3) |
| 28 | `forward_tp_image.py`: T2 | **10/10** |
| 29 | `gemm_shard_image.py`: T3 | **5/5**: 0 differing elements at 25 buckets x 2 GEMMs x 8 shards; both controls fail as they must |
| 30 | `gemm_capture_image.py`: T3c | **7/7**: bit-identical replays under torch and breakable capture; the captured plain dispatch differs |
| 31 | `capture_image.py`: T7 | **5/5**: buckets 4,096 (1 segment) and 8,192 (2 segments, 1 break), 6 replays each = the replicated reference; graph pool 610 against 594 MiB at 16,384 (+16 MiB, limit 64); flag at its default |

### 4.1 Negative controls

`tools/negative_controls_v2g.sh` on the final run's work dir, 18:19-18:38 UTC in `<J1>`, pinned:
**`NEGATIVE_CONTROLS ALL CAUGHT (45 of 45 run; 45 in this script)`** (`evidence/stage1/negative/`). Each control must exit
non-zero and print its named failure lines.
- **Kept from v2e, on the v2g tree** (34): N1, N2E, N3, N4, N7, N8, N9, N10, N11, N12E, MB1-MB4, MC1, MU4, MR1, MR2,
  MD1-MD3, NE1-NE10, N5E, N6 (N6 runs v2g's runner).
- **New for v2g** (11): NG1 an off-by-one shard in the helper (T1 and T5's helper bytes); NG2 the unpool's
  reduce-scatter replaced by a local shard (T2); NG3 the gate at T > 4096 (T2's truth table); NG4 the gate reading the
  rank (I1); NG5 the flag without `tp_size > 1` (T2's flag table); NG6 the pool's gather without the trim (T2 at
  4,100); NG7 a comment in v2e's runner.py (T5's 15-file identity); NG8 the helper's reduce-scatter replaced by a local
  slice (T7, local GPU: the loopback sees no reduce-scatter, so both buckets fail); NG9 `_row_shard_gemm` without the
  flag write (T3); NG10 without the restore (T3's default-flag assertion); NG11 the unpool branch calling
  `bf16_gemm_dispatch` directly (I9).

### 4.2 Inputs of the run

After the run, the private copy (`<J1>`, `work/repo/serving/m0e_v2g_20261116/`) and this packet held the same file list,
every file byte-identical (MEASURED, `cmp` and a file-list diff: 0 differences). Added after the run, not stage 1
inputs: `evidence/stage1/` (the run's and the controls' logs) and this report's final text.

**Proposed line for T3** (write it only after the reviews):
```
STAGE 1 PASS md5=047ddc3bebe3e41e4b6b57b5e1781580 2026-11-16T18:19Z serving/m0e_v2g_20261116/evidence/stage1/ (v2g = v2e + DECISION_fable.md 3 and DECISION_fable_t3.md option (a): in TP EXTEND passes of 4096 tokens or more the MoE pooler and unpooler run on token-row shards with all-gathers, the expert all-reduce becomes a reduce-scatter, the shard GEMMs keep cuBLAS's reductions in FP32 (_row_shard_gemm), the helpers backported from main 48e35583; 3 files beyond v2e, base 297e54fd; tools/run_tests_v2g.sh from a private copy, exit 0, 31 of 31: patch md5 + 191,232 B, check_patch CLEAN, make_tree (v2g 18 files, 79ee7d9d, v2e, v2d, v2c), fixtures_cpu 117/117, dryrun OK, schema 8/8, compiled input identical to 79ee7d9d, device proof IDENTICAL 19/19, lint PASS, regroup_cpu 40/40, node_image cpu 13/13 and gpu 5/5, finalize_gpu 7/7, M4 (v2e criterion) 17.9 MiB, M4 v2c control 796.9 MiB, companion 72/72 on v2g and v2e, identity_cpu 8/8 (T5, I1, I2, I3-I5, I7, I9), rows_cpu 9/9 (T1), sumorder report (T4), forward_tp_image 10/10 (T2), gemm_shard_image 5/5 (T3: 0 differing elements at 25 buckets x 2 GEMMs x 8 shards), gemm_capture_image 7/7 (T3c), capture_image 5/5 (T7); negative controls 45 of 45 caught; T6 (stage 2a, TP1): 220 tokens on every turn, agreement uninformative; the first draft dc39edfc FAILED T3 (11 of 50) and is superseded; NCCL on 8 ranks not run locally)
```

## 5. Stage 2a (T6): the tiny model at TP1 (MEASURED, `evidence/t6_tiny/`)

`tools/tiny_t6.sh` (a copy of the 11-10 rehearsal's `run_arm.sh` with the patch and results dir as arguments;
`inner.sh`, `launch_tiny.sh` and `client.py` unchanged), judge image by digest, local RTX 5070 Ti, the tiny model
regenerated with `make_tiny.py` (config md5 `6d7e60d2…` as on 11-10; `verify_tiny` PASS), the rehearsal's LOCAL-ONLY
args (`--cuda-graph-max-bs-prefill 2048 --mem-fraction-static 0.65`, `SGLANG_FORCE_FUSED_OP_BACKEND=triton`).

| arm | patch | c=1 | c=4 | identical turns vs e_a | startup line |
|---|---|---|---|---|---|
| e_a | v2e `eaeb7407` | 3 / 3 turns, 220 each | 12 / 12, 220 each | | none (no `[row-shard]` in v2e) |
| e_b | v2e | 3 / 3, 220 | 12 / 12, 220 | 0 of 3, 0 of 12 | |
| g_a | v2g draft `dc39edfc` | 3 / 3, 220 | 12 / 12, 220 | 0 of 3, 0 of 12 | `off (TP1)` |
| g_b | **v2g `047ddc3b`** | 3 / 3, 220 | 12 / 12, 220 | 0 of 3, 0 of 12 | `[row-shard] MoE pooler and unpooler on token-row shards for prefill passes of 4096 tokens or more: off (TP1)` |

- **220 tokens on every turn: PASS.** Agreement: v2g matches v2e as well as v2e matches itself (0 turns each), which by
  STAGES.md is no evidence (as on 11-06 and 11-10: the tiny model's sampling is not deterministic here). At TP1 the
  row-shard path is off, so T6 is a regression check only (DECISION 4.1).

## 6. Deviations and choices

1. **T3 failed on the first draft** (`dc39edfc`); reported to T3, decided by Fable (option (a)); the bound is unchanged.
   The patch gained `_row_shard_gemm` exactly as DECISION_fable_t3.md 4 gives it.
2. **Implementation choices the spec leaves open:**
   - the startup line's off reasons, checked in this order: no MoE layer, the switch (`SGLANG_..._ROW_SHARDED_PROJ=0`),
     TP1, CPU, expert TP, no pooler; with the flag on and no size taken yet the line says `on (..., not taken yet)`;
   - the line is logged by `MuseSparkTextForCausalLM._log_row_shard_summary`, called first in v2e's
     `log_startup_summary`; it reads only the modules (no `get_parallel()`), so a bare model stub (v2e's node test)
     still works;
   - comments: the constant's three lines and the switch's two lines are mine, with DECISION 2.3's reason.
3. **Patch size:** +10.9 KB on v2e (DECISION 3.1 estimated about +7 KB), from the summary method and the helper.
4. **Tests:**
   - T1 runs the tree's helpers extracted by AST in the judge venv (no sglang import), with the tree's own
     `ceil_align`; T2, T3, T3c and T7 run in the release image with the tree on PYTHONPATH.
   - T2's experts, router and GEMM are exact stand-ins on CPU threads; T7's peers come from static buffers the test
     fills (a loopback group), so it checks our plumbing under capture, not NCCL (DECISION 3.4).
   - T3 real weights: not run (the checkpoint is gated; no token this round).
   - T6 is run by `tools/tiny_t6.sh` outside the stage 1 runner (it is stage 2a).
   - v2e's `node_image.py` and companion pass unchanged on v2g; `replay_alloc_gpu.py` keeps `--expect v2e` (the MoE
     package is v2e's bytes).

## 7. Not verified locally

- **NCCL:** reduce-scatter and all-gather on 8 ranks, their rate against the all-reduce's (DECISION 2.2: the result
  turns on it), their capture in breakable segments next to v2e's eager node, graph dedup, NCCL's own memory for the
  new collective kinds. Nothing local runs NCCL with 8 ranks.
- **sm_90 cuBLAS:** which shard sizes split on the H200 (the helper makes the numerics independent of it; its speed
  cost there is unmeasured).
- **Real weights:** T3 ran on synthetic weights only.
- **The live organizer rules** were not re-read this round (no network for okc): `check_patch.py` CLEAN against its
  2026-11-11 constants.

## 8. Decisions, sessions

- **Decision (T3 finding):** asked T3 (AskUserQuestion, answered "Yes, to Fable"); no byte changed until Fable's call;
  the finding is `evidence/t3_local/FINDING_for_fable.md` (it first said 9 of 50; 11 of 50 is the count, corrected in
  the note and to T3).
- **Decision:** the superseded `dc39edfc` stage 1 was stopped after 11 passing suites (copy .. fixtures) to save the
  pinned cores; its T3 failure stands as written in `evidence/t3_local/`.
- **Decision:** the negative controls keep v2e's 34 (retargeted) and add NG1-NG11, one or more per new test and invariant.
- **Decision:** after the rehearsal's NG8 miss (a harness defect: the test crashed instead of printing), `capture_image.py`
  reports an exception as both of its bucket's checks failed; the packet was resealed and stage 1 and the controls ran
  again from the start (section 4).
- **Housekeeping:** I removed one empty directory I had created by mistake (`dev/null` under the repo root, created by a
  stray `mkdir -p` in my own command a few seconds earlier; `rmdir`, so only if empty).
- **Sessions:** `<J0>` (build), the stopped `dc39edfc` run (`20261116T170606-m0e-v2g-stage1-2afdb7881764`), the 17:17 rehearsal of
`047ddc3b` (`20261116T171736-m0e-v2g-stage1-047ddc3b-273dc2709171`: stage 1 31 of 31, controls 44 of 45, NG8 not caught
by its required text because T7 crashed on the mutant instead of printing its FAIL lines; T7 now reports an exception
as its failed checks, verified on the clean tree and on the NG8 mutant) and the final `<J1>` =
`20261116T180651-m0e-v2g-stage1-final-4e2a8c36a202` (stage 1 18:07-18:19 UTC, controls 18:19-18:38 UTC): all finished at
the end; the retained logs are in `evidence/`. The PC rebooted between the rehearsal and the final run (T3's server
restart); the final run started after it.
