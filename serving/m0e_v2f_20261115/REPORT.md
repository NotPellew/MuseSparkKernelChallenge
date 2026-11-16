# M0e v2f (decode once for hot experts) on SGLang 297e54fd: report

Written 2026-11-15 to 2026-11-16 by the implementation sub-agent (Opus 5.5) for T3, under Yannic's build GO of
2026-11-15 ~00:48 UTC. The round stopped on the Claude weekly limit and resumed on 2026-11-16 (T3, 09:05 UTC); nothing
was rebuilt on resuming.
- **Input:** `DECISION_fable.md` (Fable 5.2, md5 `ffdc817865a661f1c831e920ac874f07`, MEASURED by `md5sum`), built as its
  section 3 (3.1-3.9). T3's addition on 2026-11-16: the S-set check on the v28 H200 run's route counts (section 4c).
- **Base:** v2e, `eaeb7407` (`../m0e_v2e_20261114/`, not edited).
- **Freeze:** T3 (2026-11-16 09:05 UTC): v2e's probe check passed every stage-4 condition, Fable's freeze condition, so
  v2f may freeze when stage 1 passes. T3's later update: v2e's scored run passed at 1.1705x and stays; Fable's stop-rule
  call (`../m0e_v2e_20261114/DECISION_fable_stoprule.md`, md5 `fb6caef2132abd1df9171cff24b208b3`, MEASURED) keeps v2f's
  bytes and constants unchanged (its section 5), so nothing here changed after it; its erratum 3.3 (v2f's 6 rule 3) and
  the harness repairs H1-H8 belong to the H200 job (v29), not to the patch.
- **Sessions:** dev-job `20261115T005843-m0e-v2f-build-b4b4e23acf4f` (`<J0>`: builds, probes, trees) and
  `20261116T095305-m0e-v2f-stage1-b52e4bb41a49` (`<J1>`: the final stage 1 run and the negative controls).
- **Limits:** no VM, no okc command, no git write, no `STAGES.log`. Built with umask 022. Local GPU only through
  `dev/gpurun`; heavy CPU work pinned (`taskset -c 6,7,14,15 nice -n 19 ionice -c 3`, docker `--cpuset-cpus=6,7,14,15
  --cpu-shares=2`), one heavy job at a time, after checking that no v28 harness runner was going.
- **Labels:** MEASURED = run or read here, with a file or log named. CLAIMED = inferred, with the basis given. DERIVED =
  arithmetic from stated sizes. `P:n` = line n of this directory's `patch.diff`.

## 0. Summary

| | |
|---|---|
| patch | `patch.diff`, md5 **`8c6df265b37694a37d33a1cb352248d0`**, **209,676 B** (51.2 % of 409,600); 19 files (5 modified base files, 14 new package files) |
| CUDA | `csrc/` byte-identical to v2e's (T9); compiled CUDA / C++ input identical to 79ee7d9d's (the proof, section 4) |
| new GPU code | two Triton kernels: the bank decoder (`decode.py`) and the expert GEMM with the WGS epilogue (`gemm.py`, gate/up and down variants) |
| stage 1 | **`STAGE1_SUITES PASS (27 of 27)`** from a private copy, 09:53-10:05 UTC on 2026-11-16; every v2e suite on the v2f tree plus T1, T3-T10 and the S-set (section 4) |
| negative controls | **`NEGATIVE_CONTROLS ALL CAUGHT (45 of 45 run; 45 in this script)`**, 11 of them new for v2f (section 4.1) |
| S-set (T3's request) | the v28 run's route counts: on R (real router) and U no expert reaches 2,048 routes at any size; on S 1 expert at 4,096-8,704 tokens and 3 at 12,288-16,384. The tests pass on them (section 4c) |
| peak transient of one call at 16,384 tokens | MEASURED on the local GPU: S 760.7 MB (3 hot experts), Z 524.5 MB, U 405.6 MB, all-local 307.0 MB; analytic within 1.1 MB. Bound for any routing 810.7 MB (DERIVED), x 1.10 = 891.8 MB: under Fable's M1 (900 MB on S and A, 450 MB on U: U's measured x 1.10 = 446.2 MB) (section 4b) |
| first seen on the H200 | the decoder's and GEMMs' speed and sm_90 code, their agreement with the WGS rows on real weights, everything about speed (section 6) |

## 1. What v2f changes

Built by `tools/v2f_edits.py` on a v2e tree (16 exact single-occurrence replacements in `runner.py`, `selftest.py`,
`admission.py`, `__init__.py`, plus the new `decode.py` and `gemm.py` from `tools/decode_py.txt` and
`tools/gemm_py.txt`; 13 files checked byte-unchanged: `build.py`, `packing.py`, `finalize.py`, the five csrc files,
the five base files), then `tools/make_patch.sh`.

| file | change | where |
|---|---|---|
| `decode.py` (new) | `_decode_block_kernel` (Triton, one program per (unit, stage, warpgroup) block of 64 rows x 256 columns, a loop over the 4 warps' 16-row slices) and `decode_experts(bank, experts, out, *, gated, sc6)` (one launch per expert); per-device tables: the gate/up row map from `packing._gate_up_order` and `packing._CODE_BIT` | P:2030-2209 |
| `gemm.py` (new) | `_first_round` (stock's first rounding, `cvt.rni.f32.f32` by inline asm), `_expert_gemm_kernel` (constexpr `GATED`), `gate_up_silu`, `down_gain`; the H200 tile configurations `GATE_UP_CONFIG`, `DOWN_CONFIG` | P:2305-2543 |
| `runner.py` | constants `DECODE_ONCE_MIN_ROUTES = 32 * JOB_TOKENS`, `DECODE_GROUP = 2`, `GEMM_ROWS = 128`, the process list `DECODE_ONCE_FAILED` (P:2973); `FastMoe(..., prmt=False, sc6=False)` (P:3042); `run_regrouped(..., min_routes=DECODE_ONCE_MIN_ROUTES)` (P:3237); `_regroup_pass`'s hot part (P:3265); `decode_once_experts`, `_hot_mask`, `mask_experts`, `HotPlan`, `plan_hot_rows`, `_decode_once`, `_hot_group` (P:3328-3473) | P:2921-3473 |
| `selftest.py` | `DECODE_ONCE_BOUND = MIXED_BOUND` (P:3529), `check_decode` (P:3717), `decode_once_statistic` (P:3751), `check_decode_once` (P:3764) | |
| `admission.py` | fault-policy text; `_DECODE`; `FastMoe(prmt=prmt, sc6=sc6)` (P:182); the decode-once checks once per build and process (`_check_decode_once`, P:278); `SUMMARY_FORMAT` and its decode-once state (P:528-552) | P:53-572 |
| `__init__.py` | the module list names decode and gemm | |

No base file changes beyond v2e's; no new CUDA, no second build.

## 2. Review focus (DECISION 3.9), with where to check each point

### 2.1 The epilogue against the WGS kernel's, operation by operation; the grid rounding mode

- **GEMM epilogue** (`_expert_gemm_kernel`, P:2366-2484):
  - `_first_round(v)` (P:2349) = `where(|v| < 2^-7, rint(v * 2^14) * 2^-14, bf16(v))`, `rint` as PTX `cvt.rni.f32.f32`
    (round half to even, sign of zero kept), so the grid rounding is the kernel's `rintf`.
  - gate/up: `gate = bf16(sfr(acc) * gs)`, `up = bf16(sfr(acc_up) * gs)` with `gs = w13_global_scale[tile_expert]`
    for both halves, out `bf16(gate / (1 + exp(-gate)) * up)`;
  - down: `y = bf16(sfr(acc) * gs2)`, stored `y * bf16(1 + w')` in FP32, the row the kernel leaves in `ybuf`.
- **Tests (MEASURED):** T3 (`decode_gemm_gpu.py`): down bit for bit against the FP64 oracle x the norm gain on exact
  inputs, BF16 ties both ways and signed, both sides of 2^-7, grid ties both ways and signed, a negative grid value
  rounding to -0; gate/up's up half bit for bit, its gate half bit for bit at large values; the small-gate SiLU
  differs by 0 BF16 steps (bound 1). T10: `cvt.rni.f32.f32` is in the sm_90a PTX of both GEMM variants (128 each).
  NF3 (the grid branch removed) makes T3 fail.
- What differs from the kernel's rows: the FP32 summation order, and `tl.exp` / IEEE division against `__expf` /
  `__fdividef` (DECISION 3.5).

### 2.2 The decoder's index algebra against `_wgs_copy` and `_unpack_expert`, both SC6 states

- The formulas are DECISION 3.4's (MEASURED there by `evidence/check_bank_algebra.py`); `decode.py`'s docstring
  (P:2036-2048) restates them. In the kernel (P:2077-2155): `blk = (ub * 16 + st) * 4 + q`; column `c` splits as
  `t = c >> 6, j = (c >> 4) & 3, grp = (c >> 2) & 3, q' = (c >> 1) & 1, e = c & 1` (column = 256 st + 64 t + 16 j +
  4 grp + 2 q' + e); word `((grp * 4 + warp) * 32 + 4 g + t) * 4 + j`; code bit b at `_CODE_BIT[h + 2 q'][e][b]`
  (the packer's own table, gathered from a 32-entry int32 copy); scale byte `(((warp * 8 + g) * 4 + t) * 4 + j) * 2 + h`,
  with SC6 the six planes of `_unpack_sc6` plus 0x40; e2m1 from its 4 bits; e4m3 as `(8 + m) * 2^(E - 10)` (positive
  normal only, the `prmt` range); bank row `256 ub + 64 q + 16 warp + 8 h + g`, gate/up through `_gate_up_order`.
- **Tests (MEASURED):** T1 bit for bit (BF16 bits, -0 included) against `packing._unpack_expert` + `selftest._dequant`
  in all four (gated, SC6) variants, every prmt scale byte, groups of 1 and 2, experts 0 / 17 / 31; `check_decode` at
  load does the same for experts 0 and 31 (T7: `decode:exact`). NF1 (two column fields swapped) makes T1 fail.

### 2.3 With `hot` empty, can any statement of the pass differ from v2e's?

No (MEASURED by T6 and T9):
- `decode_once_experts` returns `[]` when `min_routes` is None, `DECODE_ONCE_FAILED` is set or the layer is not prmt
  (P:3328). With `hot = []`: `hot_rows = 0`, no `mask_experts`, the split test and `plan_routes` see v2e's arguments,
  `Y`'s size is `max(regroup_rows_cap(m), plan.rows)` = v2e's (`plan.rows <= regroup_rows_cap(m)`), the launch loop
  and the finalize call are v2e's statements (T9: AST-identical), no decode-once buffer is allocated.
- T6's call log: with no hot expert (a FastMoe without prmt at the default threshold, four routings including one
  expert with 3,000 routes), `run_regrouped` makes exactly v2e's calls: `count_routes`, `plan_routes` (rows and the
  `pos` digest), each launch with its input digests, `copy_route_rows`, the finalize, the output digest. NF7 (the prmt
  guard removed) makes it fail.

### 2.4 The size of `Y` with hot experts padded to 128 rows; splits with hot experts

- `hot_rows = sum(128 * ceil(count / 128))` over the hot experts; the pass splits if `cold_rows + hot_rows >
  REGROUP_MAX_ROWS` (24,576), each half deciding its own hot set; `Y` has `max(regroup_rows_cap(m), plan.rows +
  hot_rows)` rows, so at most 24,576.
- T5 (MEASURED): splits with hot experts on hot, two-hot, all-local and skewed routing at 8,192-16,384 tokens: every
  pass's cold + hot rows within the cap and within its `Y`, the passes cover the call once, every launch job 64 rows.
  The S-set calls at 8,192-16,384 tokens need one pass (section 4c). A split can drop an expert below the threshold
  (all-local at 16,384 tokens has no hot expert after its splits: section 4b, A).

### 2.5 Nothing reads `fast_moe`, counts or failure flags outside the node body

- The predicate and the node are v2e's, byte for byte (`muse_spark_fp4_moe.py` is one of T9's five base files). The
  new reads (`fast.prmt`, `DECODE_ONCE_FAILED`, the host counts) are all inside `_regroup_pass`, which only
  `forward_regrouped` reaches, inside the node body. The node tests T4b / T5 (`node_image.py`) and v2e's predicate
  audit (`regroup_cpu.py` T4a) pass on the v2f tree unchanged.

### 2.6 Buffers: allocated per pass, nothing kept, nothing before KV sizing

- `wbuf13`, `wbuf2` and `abuf` are allocated in `_decode_once` (P:3429-3443) and die with the pass; `HotPlan`'s tensors
  and the masked counts with `_regroup_pass`. The only new module state is `decode._TABLES` (per device: an int32
  [8,192] row map and an int32 [32] bit table, 32.9 KB, created at the load-time decode check) and the process list
  `DECODE_ONCE_FAILED`.
- The load-time checks follow v2d's allocator rule: the M4 replay on the v2f tree, with both decode-once checks run
  for real, strands 17.85 MiB (< 64), as v2e (section 4).

## 3. The harness interface (for the v2f H200 job)

1. **The summary line** (still one `[fast-moe]` line per rank after graph capture and KV sizing):
   - format, `admission.SUMMARY_FORMAT` (P:528):
     `"[fast-moe] %d experts layers: %d fast, %d stock Marlin (reasons: %s); calls of %d tokens or more regroup routes by expert: %s; experts with %d routes or more in such a call decode once to bf16: %s"`
   - the new arguments: `runner.DECODE_ONCE_MIN_ROUTES` (2048) and the state `on`, `off (no fast layer)` or `off (the
     load-time check failed)`;
   - example (MEASURED, T4b):
     `[fast-moe] 60 experts layers: 60 fast, 0 stock Marlin (reasons: none); calls of 8192 tokens or more regroup routes by expert: on; experts with 2048 routes or more in such a call decode once to bf16: on`
   - the per-layer line of the first prmt layer of each build gains two tokens after `regroup:<stat>`:
     `decode:exact decode:<statistic>` (e.g. `decode:0.0023`). On a failure the token is `decode:off` and one warning
     line `"%s: hot experts keep the regrouped launches (decode-once check: %s: %s)"` appears.
2. **The decode-once check's statistic:** `selftest.decode_once_statistic(fast, layer) -> float` (run_regrouped with
   `min_routes=1` against the chunk loop on 1,536 mixed-route tokens, `mixed_statistic`); `selftest.check_decode_once`
   compares it with `selftest.DECODE_ONCE_BOUND` (2^-4) and returns `"decode:<stat>"`; `selftest.check_decode(fast,
   layer, check_time=...)` returns `"decode:exact"` or raises.
3. **The threshold:** `runner.run_regrouped(fast, x, ids, tw, out, min_routes=...)`: 1 = every routed expert decoded once,
   1,024, the default 2,048, `None` = never (v2e's pass). `FastMoe.forward_regrouped` uses the default.
4. **The hooks** (looked up by module-global name at call time, so the harness can wrap them without editing the patch;
   `hot_cpu.py` T8 does exactly this):
   - `runner.decode_once_experts(fast, host_counts, min_routes) -> list`;
   - `runner.mask_experts(le, counts, host_counts, hot)` and `runner.plan_hot_rows(le, counts, host_counts, hot, *, base)
     -> HotPlan` (NamedTuple: `experts`, `first_row`, `rows`, `base`, `token`, `tile_slot`, `tile_expert`, `pos`);
   - `runner._hot_group(fast, x, hp, g0, wbuf13, wbuf2, abuf, y)`: one per group of `DECODE_GROUP` hot experts;
   - `decode.decode_experts`, `gemm.gate_up_silu`, `gemm.down_gain` (module attributes);
   - `runner.DECODE_ONCE_FAILED` (a list; non-empty = off for the process); v2e's hooks unchanged.
5. **Tile configurations:** `gemm.GATE_UP_CONFIG` and `gemm.DOWN_CONFIG` are module dicts (the H200 values of DECISION
   3.2); the local tests replace them with `LOCAL_CONFIG` because an sm_120 GPU cannot hold them. The H200 job must not
   (it measures the shipped values).

## 4. Stage 1 on `8c6df265` (all MEASURED)

**Final run:** `tools/run_tests_v2f.sh` from a private copy, 09:53:18-10:05:12 UTC on 2026-11-16 in dev-job `<J1>`,
pinned (`taskset -c 6,7,14,15 nice -n 19 ionice -c 3`); evidence `evidence/stage1/suites/`. Python 3.12.14, torch
2.14.1+cu130, triton 3.8.0 (`.venv-judge`); the release image by digest `f832b5c3…` for T4b, T5 and the companion; the
local GPU (RTX 5070 Ti, sm_120) through `dev/gpurun` for the GPU suites; the 297e54fd clone and the lint venv of `<J0>`.
- The copy step verifies this packet's, v2e's, v2d's and the rebase packet's MD5SUMS in the copy.
- Result: **`STAGE1_SUITES PASS (27 of 27)`**, every suite exit 0 with its pass line.

| # | suite | result | evidence (`evidence/stage1/suites/`) |
|---|---|---|---|
| 1 | private copy | COPY_OK | `copy.log` |
| 2 | patch md5, size | `8c6df265b37694a37d33a1cb352248d0 209676` | `patch_md5.log` |
| 3 | 79ee7d9d's md5 | `79ee7d9d931d8658f699fa49fed5a5e9` | `ref_patch_md5.log` |
| 4 | `check_patch.py --selftest` | PASS | `check_patch_selftest.log` |
| 5 | `check_patch.py` | **CLEAN**; +4,099 lines, 19 files, longest 367 / 400; 209,676 / 409,600 B (51.2 %) | `check_patch.log` |
| 6-10 | make_tree: v2f (19 files), 79ee7d9d (14), v2e (17), v2d (14), v2c (14) | strict `git apply --whitespace=error-all` on full 297e54fd archives; every file md5 as listed (`evidence/tree_v2f.md5`) | `make_tree*.log` |
| 11 | `fixtures_cpu.py` (v2d's, full) | **117/117** (mixed margins: clean 0.00123, weakest defect 0.375, bound 0.0625) | `fixtures_cpu.log`, `.json` |
| 12-13 | dry run, schema | DRYRUN OK (10/10 defects, mixed and self-test controls true); 8/8 | `dryrun_probe_cpu.log`, `schema_vs_dryrun.log` |
| 14 | compiled input against 79ee7d9d | IDENTICAL (LUT, PRMT, SC6: load_inline calls, g++ -E token streams); reproduces `evidence/compiled_input_rebase_vs_v2f.json` | `compiled_input.log` |
| 15 | device proof | **IDENTICAL, 19/19** (item 13 admits v2f's runner names and `FastMoe.__init__`'s `prmt` / `sc6`; CUDA sha256 `b3a158ce…`, tag `738f2613`) | `device_code_proof.json` |
| 16 | lint (19 files) | PASS: ruff check, ruff format, isort; codespell only the three known `ue` in compiled CUDA | `lint/` |
| 17 | `regroup_cpu.py` (v2e's): T1, T2, T4a, T6, T8 | **40/40** on the v2f tree | `regroup_cpu.log`, `.json` |
| 18 | `hot_cpu.py`: T5, T6, T8 (CPU), T9, S-set | **81/81** | `hot_cpu.log`, `.json` |
| 19 | `xcompile_v2f.py`: T10 | **7/7**: gate/up wgmma `m64n128k16`, 204 registers, 196,608 B shared; down `m64n256k16`, 216 registers, 147,456 B; no spills, no mma.sync, 128 `cvt.rni.f32.f32` each; decoder 80 / 118 / 104 / 93 registers (gate/up SC6 / plain, down SC6 / plain), no spills, 16 vector stores and no scalar store each | `xcompile_v2f.log`, `.json` |
| 20 | `node_image.py --mode cpu`: T4b | **13/13** (release image; the summary line with the decode-once clause and its states) | `node_image_cpu/` |
| 21 | `finalize_gpu.py` (v2e's): T3 | **7/7** | `finalize_gpu.log`, `.json` |
| 22 | `decode_gemm_gpu.py`: T1, T3, T4, T7, T7 S-set | **20/20** | `decode_gemm_gpu.log`, `.json` |
| 23 | `node_image.py --mode gpu`: T5 | **5/5** (release image, local GPU) | `node_image_gpu/` |
| 24 | M4 replay on v2f | PASS: 4/4 fast; reserved - allocated **17.85 MiB** (< 64); allocated delta 68.12 MiB against 67.06 MiB of tensor arithmetic; the regroup check and the decode-once checks ran once and passed (`DECODE_ONCE_FAILED` empty); hook time 2.53 s for the first layer (both checks, the Triton compiles), 1.38 s for layers 2-4 | `m4_replay_v2f.*` |
| 25 | M4 replay on v2c (positive control) | PASS: 796.9 MiB stranded | `m4_replay_v2c.*` |
| 26 | CPU companion on v2f (v2e's port, unchanged) | **72 passed of 72** | `companion_cpu/` |
| 27 | CPU companion on v2e (control: the port on its own tree) | **72 passed of 72** | `companion_cpu_v2e/` |

**Notes on the numbers:**
- **T3:** the gate half's 20 small cases differ from the FP64 oracle by 0 BF16 steps (bound 1, deviation 5.1); the 6
  large cases and every down and up-half case are bit-identical.
- **T4** (block statistic against the FP64 oracle): bias 0.0014-0.0024, excess 1.2-2.2e-4 (bounds 0.130, 2.70e-3); the
  three planted defects exceed the bounds by orders of magnitude. **T7:** iso1024 max bias 0.0018, max excess 3.0e-4;
  mixed batch 0.0022; S-set 0.0026 and 0.0032 (bound 0.0625).
- **M4's decode-once statistic against the stand-in** (1.448) is recorded, not judged: the stand-in kernel does not
  compute experts, so the decoded-once rows cannot agree with its rows (deviation 5.3).

### 4.1 Negative controls

`tools/negative_controls_v2f.sh` on the final run's work dir, 10:05-10:30 UTC in `<J1>`, pinned:
**`NEGATIVE_CONTROLS ALL CAUGHT (45 of 45 run; 45 in this script)`** (`evidence/stage1/negative/`). Each control must exit
non-zero and print its named failure lines.
- **Kept from v2e, on the v2f tree** (34): N1 (one CUDA byte), N2E (one statement of `run()`), N3 (the stale two-build
  tree), N4 (fixtures on 79ee7d9d), N7 (v2), N8 (v2b), N9 (v2c), N10 (the M4 v2d criterion on v2c), N11 (a string in
  `verify_banks`), N12E (v2d's companion port on the v2f tree: exactly the two dispatch cases fail), MB1-MB4, MC1, MU4,
  MR1, MR2, MD1-MD3, NE1-NE9, NE10 (a failing regroup check: the M4 replay's v2f criterion fails), N5E (lint), N6 (the
  runner without its Python). NE7 now changes the regroup clause of v2f's summary text.
- **New for v2f** (11): NF1 the decoder's K shuffle broken (T1 fails, local GPU), NF2 the down global scale used for
  gate/up (T7), NF3 the grid branch removed (T3), NF4 `pos_hot` shifted (T5, T6), NF5 the tiles' slot from the reversed
  hot index (T5), NF6 the first group of hot experts skipped (T6), NF7 decode once without the prmt guard (T6's v2e call
  log), NF8 a failing decode-once check (`DECODE_ONCE_BOUND = 0`: the M4 replay's v2f criterion), NF9 the decode-once
  clause changed (T4b), NF10 eight pipeline stages in the gate/up GEMM (T10: shared memory over 227 KB), NF11 the
  threshold doubled (the S-set T6 at 12,288 and 16,384 tokens).

### 4.2 Inputs of the run

After the run, the private copy (`<J1>`, `work/repo/serving/m0e_v2f_20261115/`) and this packet hold the same file
list except REPORT.md (written after the copy), and every file is byte-identical except two, neither read by the runner
(MEASURED, `cmp` and a file-list diff):
- `tools/negative_controls_v2f.sh`: after the copy, N12E's name and comment were changed from "on the v2e tree" to
  "on the v2f tree" (the tree was already v2f's; `run_tests_v2f.sh` does not read the script);
- `MD5SUMS`: resealed for that change before the controls ran (N6 copies the packet and checks it).
Added to the packet after the run, not stage 1 inputs: `evidence/stage1/` (the run's and the controls' logs),
`evidence/peak_transient_gpu.json` (section 4b), REPORT.md; PR_DESCRIPTION.md gained one sentence on the skewed rank's
speed (Fable's stop-rule call, 4.3) after the run (it is not a test input).

**Proposed line for T3** (write it only after the reviews):
```
STAGE 1 PASS md5=8c6df265b37694a37d33a1cb352248d0 2026-11-16T10:05Z serving/m0e_v2f_20261115/evidence/stage1/ (v2f = v2e + decode once of DECISION_fable.md 3: in a regrouped pass, experts with 2,048 routes or more are decoded once from the bank to a BF16 scratch (Triton decoder, exact) and run through a BF16 Triton GEMM with the WGS epilogue, the rest stays v2e; CUDA unchanged, base 297e54fd; tools/run_tests_v2f.sh from a private copy, exit 0, 27 of 27: patch md5 + 209,676 B, check_patch --selftest PASS, CLEAN, make_tree on full 297e54fd archives (v2f 19 files, 79ee7d9d, v2e, v2d, v2c), fixtures_cpu 117/117, dryrun_probe_cpu OK 10/10, schema 8/8, compiled input identical to 79ee7d9d, device proof IDENTICAL 19/19 (CUDA b3a158ce, tag 738f2613), lint PASS, regroup_cpu 40/40, hot_cpu 81/81 (T5 T6 T8 T9 + S-set on the v28 counts), xcompile_v2f 7/7 (T10, sm_90a: wgmma, no spills), node_image cpu 13/13, finalize_gpu 7/7, decode_gemm_gpu 20/20 (T1 T3 T4 T7 + S-set, local GPU), node_image gpu 5/5, M4 v2f 17.85 MiB (< 64) with the regroup and decode-once checks passed, M4 v2c positive control 796.9 MiB, CPU companion 72/72 on v2f and on v2e; negative controls 45 of 45 caught; T2 (real slices) not run; the decoder and GEMMs on sm_90 and real weights not run, first seen on the H200)
```

## 4b. Peak transient GPU memory of one regrouped call (Fable's M1)

**Window and method:** as v2e's 4b: `runner.run_regrouped(fast, x, ids, tw, out)` at the default thresholds with `x`,
`ids`, `tw` and `out` allocated by the caller; one warm-up call, then `reset_peak_memory_stats` and
`max_memory_allocated - memory_allocated` across the call. `tools/peak_transient_gpu.py` (`evidence/peak_transient_gpu.json`;
RTX 5070 Ti, torch 2.14.1+cu130, `dev/gpurun`) on the v2f tree's real runner, decoder, GEMMs and finalize (gemm.py's
tiles set to the local configuration: the tile shape changes no buffer), the WGS launch the record-only stand-in (the
real kernel allocates nothing), banks of random bytes at the real size.

**Analytic peak of a pass, at its decode-once phase** (P:3265-3473; m = tokens of the pass):
  Y = 16,384 x max(regroup_rows_cap(m), cold + hot rows)
  + 72 x cold rows (row_token, row_ids, row_tw) + 32 x m (cold pos) + 64 x (m of this pass and every pass above it: `le`)
  + 64 x (m of every pass on that stack that masked its hot experts: `mask_experts`'s copy of `le`)
  and with hot experts + 8 x hot rows (hot tokens) + 32 x m (`pos_hot`) + 2 x slots x (8,192 + 4,096) x 4,096 (the
  decode scratch, slots = min(2, hot experts)) + 8,192 x hot rows (`abuf`).

**At T = 16,384 (seed 7):**

| routing | passes | the peak pass | hot experts | decode-once buffers | **analytic** | **MEASURED growth** |
|---|---|---|---|---|---|---|
| U (uniform top-8 over 256) | 1 | m 16,384, cold 17,408 rows | 0 | 0 | 405,479,424 | 405,605,888 (+126,464) |
| S (the board-like counts 11,059 / 3,799 / 3,496 / 1,748 / ...; the same counts as the v28 S set at 16,384) | 1 | cold 4,736, hot 18,560 rows | 3 | 354,042,880 | 759,658,496 | 760,710,144 (+1,051,648) |
| Z (uniform plus one expert at exactly 2,048 routes) | 1 | cold 16,832, hot 2,048 rows | 1 | 117,981,184 | 524,467,712 | 524,469,760 (+2,048) |
| A (all-local, 8 local routes per token) | 8 (depth 3) | m 2,048, cold 17,664 rows | 0 (the splits leave none at 2,048) | 0 | 306,866,176 | 306,995,200 (+129,024) |
| any routing (Y at the cap, cold + hot <= 24,576 rows, `le` and masked stacks < 128 T each) | | | | | **< 810,745,856** (DERIVED) | |

- **M1** (DECISION 4.5: at most 900 MB on S and A, 450 MB on U, the measured peak x 1.10): S 836.8 MB, A 337.7 MB,
  U 446.2 MB from the measured values; the bound for any routing x 1.10 = 891.8 MB. All under the rule.
- S's measured growth exceeds the analytic sum by 1.05 MB, which the sum does not itemise (not traced; 0.14 % of the
  peak). For U and A the excess is 0.13 MB, the stand-in's per-launch temporaries, as in v2e's 4b.
- `out` (134 MB at 16,384 tokens) is outside the window, as in v2e's 4b.

## 4c. The S-set check (T3, 2026-11-16)

**Data:** the route counts per local expert of the v28 H200 timing run, `h200/results/m0e_20261116T090449Z/raw_results/50_v2e/time_b*/run/stage_time.json`
(`cells["<item>|<set>|<T>"].counts`: 32 ints in expert order; 8 items `L6.r3, L38.r1, L59.r0-r2, r4-r6`; sets U, R, S;
T = 753, 3,012, 4,096, 6,144, 8,192, 8,704, 12,288, 16,384). `tools/extract_sset_counts.py` copies them into
`tests/sset_counts_v28.json` (md5 `5b29f26b2b4a772db6768e7ca18a24e6`, pinned in `tests/sset.py`; the three source md5s
inside): it checks that the three runs (time_b1..b3) have identical counts, and that S's sorted counts are the same on
every item (each item has its own expert order). `sset.ids_from_counts` builds a routing that reproduces a count
vector exactly (distinct ids per token, random slots).

**What the counts say (MEASURED from the file):**

| T | S: largest counts | S: experts >= 2,048 | R: largest count over the 8 items | U: largest |
|---|---|---|---|---|
| 753 | 508, 175, 161, 80 | 0 | 71 | 38 |
| 3,012 | 2,033, 698, 643, 321 | 0 | 254 | 121 |
| 4,096 | 2,765, 950, 874, 437 | 1 | 370 | 165 |
| 6,144 | 4,147, 1,425, 1,311, 656 | 1 | 524 | 233 |
| 8,192 | 5,530, 1,900, 1,748, 874 | 1 | 715 | 292 |
| 8,704 | 5,875, 2,018, 1,857, 929 | 1 | 771 | 319 |
| 12,288 | 8,294, 2,849, 2,622, 1,311 | 3 | 1,120 | 435 |
| 16,384 | 11,059, 3,799, 3,496, 1,748 | 3 | 1,452 | 574 |

- **On R and U no expert reaches 2,048 routes at any size**, so v2f's hot path runs only on skewed routing like S; on
  R and U a v2f pass is v2e's, statement for statement (2.3).
- Calls below 8,192 tokens do not regroup (`regroup_min_tokens`), so decode once applies at 8,192 and above: 1 expert at
  8,192 and 8,704 tokens (the 1,900- and 1,748-route experts stay on the per-job path), 3 at 12,288 and 16,384.

**Tests (MEASURED, part of stage 1):**
- `hot_cpu.py` T5 S-set (24 checks): T5's invariants (the hot set, the cold plan against `plan_routes` on an
  independently masked routing, hot rows and tiles, the merged `pos`) on every set, item (at its rank's expert offset)
  and size, at the default threshold; every count vector reproduced exactly. Hot experts per item: S 0, 0, 1, 1, 1, 1,
  3, 3; R and U 0 everywhere.
- `hot_cpu.py` T6 S-set (4 checks): S at 8,192 (L59.r0), 8,704 (L59.r2), 12,288 (L6.r3) and 16,384 (L38.r1) tokens
  through `forward_regrouped` at the default thresholds, stand-in launch and stand-ins for decode and GEMM: equal bit for
  bit to the direct per-token formula, one pass, and the experts decoded once exactly the ones with 2,048 routes or
  more (DECISION 3.2's value, pinned in the test). 1.7-3.5 s each on 4 pinned cores (stage 1 run).
- `decode_gemm_gpu.py` T7 S-set (2 checks): the real decoder, GEMMs and finalize (`min_routes=1`, every routed expert
  decoded once) on S's counts at 8,192 and 16,384 tokens against `selftest._reference`: `mixed_statistic` 0.0026 and
  0.0032, bound 0.0625 (the mixed batch: 0.0022). 1.9 and 3.6 s.
- NF11 (the threshold doubled) makes the S-set T6 fail at 12,288 and 16,384 tokens.

**Not covered here:** the speed on S (the H200's), and S at the default threshold on the real kernels (its cold experts
need the WGS kernel, sm_90a). Fable's stop-rule call (5.4) adds the report row `L / H` on S at 8,192 and 16,384 tokens
(chunk loop against v2f): below 1.00 means v2f is still slower than v2d on a hot rank; it expects that at 8,192 (one hot
expert, 49 % of the routes) and not at 16,384 (CLAIMED there). The counts here agree with its table: 3 hot experts with
18,354 of 22,533 routes at 16,384, 1 with 5,530 of 11,268 at 8,192 (MEASURED from the fixture).

## 5. Deviations from DECISION section 3

1. **T3's "gate/up bit for bit" holds for the up half and for large gate values only.** The SiLU's `exp` in FP32
   cannot equal the FP64 oracle's for every small gate value, so T3 compares the small-gate SiLU within one BF16 step
   (measured: 0 steps). Not a numerics change; the test states the limit.
2. **Implementation choices the spec leaves open:**
   - the grid rounding is `cvt.rni.f32.f32` by inline asm (the add-and-subtract form gives +0 where `rintf` gives -0;
     T3 pins the choice);
   - `plan_hot_rows(le, counts, host_counts, hot, *, base)`: the host counts (no device read) and `base = rows_cold`, so
     `pos_hot` holds final rows;
   - the GEMMs take the whole global-scale vector plus `tile_slot` / `tile_expert` / `slot_base` instead of
     `gs13[group]`: no host-to-device copy and no sync per group;
   - the hot mask is built on the device from the counts (`_hot_mask`), checked against the host list;
   - the decoder runs one launch per expert (not one per group), one program per (unit, stage, warpgroup) block, and
     gathers code bits through a 32-entry copy of `packing._CODE_BIT` (DECISION 3.4's kernel shape is a suggestion;
     T1 and T10 pass: 80-118 registers, no spills, vector stores);
   - the decode scratch has `min(DECODE_GROUP, hot experts)` slots;
   - `FastMoe`'s `prmt` / `sc6` are keyword arguments with default `False` (an older caller gets v2e's pass);
     `min_routes=None` means never.
3. **Tests:**
   - T2 (real slices) **not run**: no slices on this PC; re-cutting them needs the gated checkpoint download with
     Yannic's token, which this round is not authorized to use.
   - `tests/standin_wgs.py`'s per-expert factor is now direction-dependent (1 + e / 64 on even columns, 1 - e / 128 on
     odd ones): with one scalar per expert the RMS norm cancelled it, so a swapped tile expert went unseen (found by
     T8). v2e's T2 cases pass with the new factor too.
   - The M4 replay wraps `decode_once_statistic`: it runs for real, but against the stand-in kernel its value (1.448)
     means nothing, so the wrapper returns 0 to the check and records the real value.
   - Local runs set gemm.py's tile configurations to `LOCAL_CONFIG` (sm_120 cannot hold the H200 tiles); the H200
     tiles are checked by T10's cross-compile only.
   - The S-set checks (section 4c) are T3's addition, not in DECISION 3.8.
4. **Spec points that hold as written but deserve a reviewer's look** (not changed: "don't improvise"):
   - the summary line's decode state is independent of the regroup state: if the regroup check failed, the line reads
     `regroup ...: off (...); ... decode once to bf16: on`, though no call then regroups;
   - a fast layer whose scales are not prmt keeps its hot experts regrouped, while the line still says `on` (all 20 real
     items of the third start are prmt, DECISION 3.4);
   - splits decide hot sets per half (DECISION 3.3 step 4), so a split pass can lose an expert below 2,048 (R8 of
     Fable's risks; MEASURED for all-local at 16,384 tokens).

## 6. Unverified locally (first seen on the H200 or in stage 4)

- **Speed:** the decoder's and GEMMs' times on the H200 (CLAIMED 50-70 us per expert decode, DECISION 3.4), and the
  regrouped path with decode once against v2e and the chunk loop on S. Nothing here measures speed.
- **The sm_90 code:** cross-compiled for sm_90a only (T10: wgmma m64n128k16 / m64n256k16, 204 / 216 registers, no
  spills, 196,608 / 147,456 B of shared memory); never run on an H200. The local runs use smaller tiles on sm_120.
- **Real weights:** T2 not run; the decoder and the GEMMs never saw real banks; their agreement with the WGS rows and
  with stock (DECISION 4.4) is the H200's.
- **The server:** the graph-pool pre-carve with the decode-once transients in the warm-ups (DECISION 3.6, F11), the
  startup time with the extra Triton compiles (CLAIMED +10-20 s), the KV pool (`token_capacity`) in stage 4.
- **The live organizer rules** were not re-read this round (no network or okc command): `check_patch.py` CLEAN against
  its 2026-11-11 constants.

## 7. Decisions, sessions

- **Decision:** T2 (real slices) reported as not run instead of re-cutting slices: the download needs Yannic's
  checkpoint token, which this round has no authority to use (section 5.3).
- **Decision (T3's request):** the S-set check uses a copy of the counts inside the packet (`tests/sset_counts_v28.json`,
  23.7 KB, md5 pinned), not the raw results directory, so stage 1 reads only packet files; the copy tool and the source
  md5s are in the packet. R and U are checked too (plan invariants only), because they show where the hot path does not
  run.
- **Decision:** the S-set T6 pins DECISION 3.2's 2,048 instead of reading `runner.DECODE_ONCE_MIN_ROUTES`, so a changed
  threshold fails a test (NF11); the node test's summary line pins it too.
- **Decision:** `hot_cpu.py`'s call log records a call that raises (`["error", ...]`) instead of letting the group
  crash, so a defect on the no-hot path (NF7) prints its own FAIL line; T6's references are computed in 2,048-token
  pieces (`direct_want`, `PiecewiseRefFinalize`: the same per-token arithmetic), so the 16,384-token S case fits the
  10 GB cap. The earlier T6 cases and T8 ran again with them (stage 1).
- **Decision:** the negative controls keep v2e's 34 on the v2f tree (NE7 and NE10 retargeted to v2f's summary line and
  M4 criterion; N12E now runs v2d's companion port on the v2f tree) and add NF1-NF11, one per v2f test group and
  DECISION 3.8's T8 list (`tools/negative_controls_v2f.sh` header).
- **Decision:** `box/m0e_score.py`'s `EXPECTED_PATCH_MD5` (a CPU-test copy) is v2f's md5, as each earlier version set it.
- **Not changed (5.4):** the summary line's decode state on a regroup-off or non-prmt process, as DECISION 3.7 specifies.
- **Sessions:** `<J0>` and `<J1>` finished at the end of the round (`dev-job finish`); this report and the packet hold every
retained log.
