# M0e rebased onto SGLang 297e54fd (v0.5.23): report

Written 2026-11-10 (`date -u` 18:10 UTC; section 1 updated 18:50 UTC after Sol's B1) by the implementation sub-agent (Opus 5.5) for T3, under Yannic's GO of
17:15 UTC. The input is the final patch 8c74d628 (`../m0e_reshape_20261109_v4/patch.diff`, not edited). The output is
`patch.diff` here, taken through stage 1 of `serving/tools/STAGES.md`. No VM, no okc command, no GPU run, and nothing
committed. MEASURED means run or read here, with a file or log named. CLAIMED means inferred, with the basis given.

## 0. Result

| | 8c74d628 (v4, base a55ab7d5) | **this `patch.diff` (base 297e54fd)** |
|---|---|---|
| md5 | `8c74d628c594bf6cc44854312005b360` | **`79ee7d9d931d8658f699fa49fed5a5e9`** |
| sha256 | `c50d52cc…b339b` | `702689da99a74031d12e8ee46035593fd9ffd3856de60a85534a8ecea7aea4cd` |
| size | 156,623 B | **156,598 B** (38.2 % of 409,600) |
| files | 14 (3 modified, 11 new) | 14 (3 modified at their new paths, 11 new) |
| added lines | +2,892 | +2,895, longest 367 / 400 |
| CUDA text sha256 / tag | `b3a158ce…` / `738f2613` | **identical** (`evidence/compiled_input_v4_vs_rebase.log`) |

**What changed.** The diff against v4 is `evidence/patch_v4_vs_rebase.diff`, and the added lines are compared file by file in
`evidence/added_lines_v4_vs_new.txt`. All MEASURED.
- **The base-file hunks are v4's, byte for byte.** Their added lines are identical. Only the paths changed:
  `layers/muse_spark_fp4_moe.py` and `layers/quantization/muse_spark_nvfp4_moe.py` are now under `layers/muse_spark/`. The
  environ hunk sits at 297e54fd's Muse block (`environ.py:2028`, was `:1765`).
- **Four package edits, all forced by the new base:**
  1. `admission.py` `_check_shapes`: dropped the read of `layer.expert_tp`. 297e54fd removed that attribute. Reading it raises
     `AttributeError`, which the fault policy turns into "stock" for every layer. The patch would then have served as stock
     Marlin with no error. The shape check still refuses an expert-TP split, because inter must be the full 4096.
  2. `admission.py` `_check_norm`: the import is now `sglang.srt.layers.muse_spark.muse_spark_layers` (the file moved; its
     content is identical, MEASURED by diff).
  3. `selftest.py` `_check_norm_semantics`: the import is now `sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton`
     (the file moved).
  4. The same docstring now names the Triton kernel. The torch path no longer applies, see section 2, row R3.
- `csrc/`, `build.py`, `packing.py`, `runner.py` and `__init__.py` are byte-identical to v4.
- `tools/port_edits.py` reproduces the tree from the 297e54fd base files plus v4's package. `tools/make_patch.sh` writes
  the diff.

## 1. Stage 1 on `79ee7d9d` (all MEASURED; rerun 2, 2026-11-10 18:33-18:45 UTC, after Sol's B1)

**B1 (Sol, `REVIEW_sol.md`), fixed: the packet's own `tests/prove_device_code.py` was stale.** It was v4's copy (md5
`77bf4edf0f9aa041ab51eb6009d0be1c`), which still checks frozen M0d's two-build contract and exits 1 (DIFFERENT) on this tree.
Stage 1 counts it as failed, so the first stage 1 below did not pass as claimed. The fix touches only this directory; the
patch bytes are unchanged (md5 `79ee7d9d`).
- **The test is replaced** by v16's one-build proof (`serving/m0e_20261109_v16/tests/prove_device_code.py`, md5 `801956ab`),
  ported. New md5 **`d47cc05f8dee85d43ee0e84088a31390`**.
  - Every v16 check and expected value is kept: CUDA sha256 `b3a158ce`, tag `738f2613`, three define tuples, extension
    names, the load_inline kwargs, the child source, and the v2/v3 SASS and v3/v4 compiled-input records.
  - Added (marked REBASE-297): the scorer and probe checks run on this packet's box copies and also on v16's harness copies,
    each md5-checked against `MD5SUMS_m0e`.
  - Added: `evidence/compiled_input_v4_vs_rebase.json` must be listed in this `MD5SUMS` and say equal, with the CUDA and
    C++ sha256 equal to the pins and to the tree.
  - Diffs: `evidence/prove_device_code_v16_vs_rebase.diff` (106 lines) and `evidence/prove_device_code_old_vs_new.diff`.
    The old file is kept as `evidence/prove_device_code_old_77bf4edf.py.txt`.
- **One command now runs all of stage 1:** `tools/run_tests_rebase.sh <empty dir> <empty log dir>` (with `SGL_REPO`). It
  runs patch md5, check_patch selftest, check_patch, make_tree plus tree md5s, fixtures, dry run, schema and the device
  proof.
  - A suite passes only with exit 0 and its pass line in its log.
  - The runner exits 0 only if all 8 pass, so a suite that does not run fails.
- **Negative controls** (`tools/negative_controls_proof.sh`, all CAUGHT):
  - N1, one changed CUDA byte: DIFFERENT, exit 1;
  - N2, the stale two-build tree (b40bb0c6 on a55ab7d5): DIFFERENT, exit 1;
  - N3, the old test on the good tree: DIFFERENT, exit 1 (Sol's result reproduced);
  - N4, the runner with no usable Python: 4 suites FAIL, runner exit 1.

**Rerun 2 ran in a fresh dev-job session** (`20261110T183316-m0e-rebase-stage1-r2-fb829d39f5cf`, finished). It made its own
depth-1 fetch of 297e54fd. Evidence: `evidence/stage1_r2/`. The first run's logs are kept unchanged in `evidence/`.

| item | result | evidence |
|---|---|---|
| live rules re-read | 18:45 UTC: `/api/v1/serving` and `llms.txt` md5 `9b53be73` / `b7f52064`, the same as T3's 16:46 snapshot; every `check_patch.py` constant equals the API | `stage1_r2/live_rules/` |
| **runner** | **exit 0, `STAGE1_SUITES PASS (8 of 8)`** | `stage1_r2/suites/SUMMARY.txt`, `runner_rc.txt` |
| patch md5 | `79ee7d9d…` (156,598 B) | `stage1_r2/suites/patch_md5.log` |
| `check_patch.py --selftest` | PASS (29 cases, with `/kc-root`) | `stage1_r2/suites/check_patch_selftest.log` |
| `check_patch.py` | CLEAN | `stage1_r2/suites/check_patch.log` |
| `tests/make_tree.sh` | applies on a full 297e54fd archive; exact 14-file list; 14/14 tree md5s | `stage1_r2/suites/make_tree.log` |
| `fixtures_cpu.py` | 93/93 | `stage1_r2/suites/fixtures_cpu.log` |
| `dryrun_probe_cpu.py` | DRYRUN OK: 10/10 defects caught; mixed and selftest controls true | `stage1_r2/suites/dryrun_probe_cpu.log` |
| `schema_vs_dryrun.py` | 8/8 | `stage1_r2/suites/schema_vs_dryrun.log` |
| `prove_device_code.py` (new) | IDENTICAL, all 11 checks true | `stage1_r2/suites/prove_device_code.log`, `device_code_proof.json` |
| negative controls | N1-N4 all caught | `stage1_r2/negative/NEGATIVE_SUMMARY.txt` |
| still valid from run 1 | the image's own source equals git 297e54fd for the touched files; the forbidden-word scan; make_tree's fail-closed controls; the unported-package negative control; the image toolchain identity (section 4) | `evidence/` (run 1) |

Tests ran with `.venv-judge` (torch 2.14.1+cu130 git 5c488690, triton 3.8.0: the versions in the new image), CUDA hidden.
The first session `20261110T171947-m0e-rebase-297e54fd-37399008a216` stays pinned; its scratch holds a full blobless clone.

**Proposed line for T3** (write it only after review):
```
STAGE 1 PASS md5=79ee7d9d931d8658f699fa49fed5a5e9 2026-11-10T18:45Z serving/m0e_rebase_297e54fd_20261110/evidence/stage1_r2/ (base 297e54fd; rerun after Sol's B1 with the one-build device proof tests/prove_device_code.py d47cc05f: live rules re-read 18:45 UTC = snapshot 20261110T1646Z; tools/run_tests_rebase.sh exit 0, 8 of 8: patch md5, check_patch --selftest PASS (with /kc-root), CLEAN, make_tree applies on a full git archive 297e54fd with the exact 14-file list, fixtures_cpu 93/93, dryrun_probe_cpu OK 10/10, schema 8/8, device proof IDENTICAL; negative controls N1-N4 caught; image nvcc 13.0.88, CUDA and torch headers identical to the stage 3 image)
```

**What E1 shows on CPU now (not hidden by the pass).** 297e54fd's stock finalize takes its Triton kernel at every width when
it gets slot ids. Stock Marlin always passes them (`muse_spark_post_expert_finalize_triton.py:87`). So E1 runs that kernel
in triton's CPU interpreter, and E0 proves it: one launch, grid (6,).
- **The interpreter does not round like the GPU.** It casts fp32 to bf16 with no rounding (`triton/runtime/interpreter.py:531-534`,
  triton 3.8.0); the GPU rounds to nearest even.
- **Effect:** 6,086 of 24,576 elements end one BF16 step from the FP64 reference (`norm:6086d`). On v4's torch path the
  count was 0, and so was the H200 stage 3 of 8c74d628 (21 × `norm:0d`).
- E1's bound of at most one step absorbs this. The GPU result is first seen in stage 3 (CLAIMED: `norm:0d` or a few elements).

## 2. Base diff: 297e54fd against a55ab7d5 (MEASURED from a blobless clone in the dev-job scratch)

**How the two commits relate.** a55ab7d5 ("Support Muse Spark Open", 2026-10-15) is one commit on top of b0e06359 (2026-10-08).
297e54fd (v0.5.23 release, 2026-10-28) is not a descendant of a55ab7d5: it is 1,394 commits past the same merge base. Muse Spark
was re-landed on main through PR #44666 and its follow-ups, not cherry-picked.

The Muse changes since then:
- #45112 regrouped the files into `layers/muse_spark/` and `kernels/ops/{moe,layernorm,gemm,communication}`;
- #44993 / #44994 refactored the MoE contracts;
- #45462 changed Marlin and stock's finalize;
- #44554 added a static-scale pre-norm FP4 quant, on the TRT-LLM path only;
- #45508 added a CuTe one-token router GEMV, for SM100 only.

**Assumptions the patch depends on.** Line numbers are a55ab7d5 → 297e54fd.

| # | assumption | status | where |
|---|---|---|---|
| A1 | experts layer attributes and registered parameter names, shapes and dtypes (`gate_up_proj` [32,8192,2048] u8, its block scales, `*_scale_2`, `_expert_map`, `global_num_experts`, …) | **holds**. The AST audit finds all 21 attributes the package reads; the create_weights table is unchanged | `quantization/muse_spark_nvfp4_moe.py:101` → `muse_spark/muse_spark_nvfp4_moe.py:100`; `evidence/layer_attr_audit.txt` |
| A2 | `layer.expert_tp` exists | **broken**, fixed by edit 1. The unported package misses exactly this one attribute | `muse_spark_fp4_moe.py:100` → removed; `models/muse_spark.py:479` refuses moe-TP ≠ 1 for NVFP4 |
| A3 | the hook point: `_forward_marlin` applies `pre_expert_norm`, then experts, then the fused norm and top-k sum | **holds** | `:576/596` → `:520/540` |
| A4 | the quant hook `_process_weights_for_marlin` and `_MARLIN_PARAM_ALIASES`; the native parameters are freed after admission | **holds** (identical apart from the expert-TP lines) | `:119/128` → `:118/127` |
| A5 | load order: `load_weights`, then `post_load_weights` (`precompute_effective_weight`), then `process_weights_after_loading` | **holds** | `model_loader/loader.py:1062,1085` → `:1063,1089`; `muse_spark.py:1698` → `:1619` |
| A6 | `post_expert_norm` is a submodule of the experts layer, `MuseSpark1xRMSNormWithInputScale` (weight-first, eps 1e-8, gain centre one) | **holds** (`muse_spark_layers.py` is byte-identical; only moved) | `muse_spark.py:645` → `:610` |
| A7 | runtime_context `get_parallel` / `get_exec().overlap` / `get_disagg().enable_pdmux` | **holds** (same code; fields at `exec_.py:1039-1052`, `disagg.py:173`) | `evidence/import_audit.txt` |
| A8 | online-update guard `_derived_weight_cache_error` and `restore_weights_before_loading` | **holds**. 297e54fd adds a second restore call (`weight_updater.py:218`), and our override covers it | `weight_updater.py:70` → `:73` |
| A9 | router FP32 at T ≤ 8 | **holds**. Untouched by the patch; the split-BF16 router is only for large T on SM90, and the CuTe GEMV is SM100-only (`router_gemv_cutedsl.py:60`) | `muse_spark.py:543,823` → `:506,788` |
| A10 | BF16 boundaries: the kernel rounds where stock rounds | **holds** for Marlin (unchanged), and the CUDA is unchanged. **Changed in stock at T < 32:** stock's finalize was the torch FP32 path and is now the Triton kernel (FP32 accumulation, one final BF16 rounding) | `fused_post_expert_norm_weighted_sum_triton.py:77` → `muse_spark_post_expert_finalize_triton.py:87` |
| A11 | the selftest's norm known answer calls stock's finalize | **changed** (path; Triton at every width), fixed by edits 3 and 4 | as above |
| A12 | env switch in `Envs` | **holds** (moved hunk) | `environ.py:1765` → `:2028` |
| A13 | Marlin chosen by `--moe-runner-backend marlin`; `use_marlin` on the layer | **holds** (`_resolve_moe_runner_backend` now runs before `MoeRunnerConfig`) | `fp4_moe.py:132,133` → `:112,133` |
| A14 | CUDA graphs: the runner does host-side checks only and uses one scratch per device | **holds**. The Muse graph env defaults are identical; the verify width is still `num_draft_tokens` | `muse_spark_hook.py` `MUSE_SPARK_ENV_DEFAULTS`; `spec_info.py:290` → `:291` |
| A15 | SP prefill (`forward_dispatched`, TRT-LLM) never reaches a Marlin layer | **holds**. `--enable-layernorm-sp` is opt-in and not in the judge args | `layernorm_sp.py:59-85` |

**Risks, ranked.**
1. **HIGH, fixed: the silent all-stock regression (A2).** The unported package would have loaded, logged one
   `stock Marlin (AttributeError …)` line per layer and served stock, so no gain. No CPU test of v4 could see it: the fixtures
   stub `check_layer`. J12 and `tools/layer_attr_audit.py` now guard it. A real server load on the H200 (stage 2b with a
   working tiny model, or stage 3's hook check) is the first live proof that admission still reaches the self-test.
2. **MEDIUM, unmeasured: the stock baseline moved.**
   - #45462 changed Marlin: sorted expert ids and an inactive-prefix skip, though the skip is off under EP because `expert_map` is set.
   - Stock's T < 32 finalize is now one Triton kernel instead of a torch op chain.
   - The speed gain of 8c74d628 against stock is therefore not known on 297e54fd (CLAIMED: smaller at decode widths).
     Stage 4 is the first measurement.
3. **LOW-MEDIUM: agreement at c=1/4.** Stock's own T < 32 finalize changed its reduction order, as A10 describes. Our
   kernel's rounding points are unchanged. Agreement is self-calibrated, so this is CLAIMED low.
4. **LOW: the in-server build environment is unmeasured on both images.** The build child inherits the scheduler's
   environment, so `CUDA_HOME` decides the nvcc. Several facts point to the old nvcc:
   - the image sets `CUDA_HOME=/usr/local/cuda` (13.0.88);
   - SGLang 297e54fd only reads `CUDA_HOME`;
   - flashinfer 0.7.2 and 0.7.0.post1 never write it (MEASURED, wheel source scan).

   The new image also ships a pip `nvidia-cuda-nvcc 13.4.92`. If another library set `CUDA_HOME` to it, the WGS build would
   use nvcc 13.4 (CLAIMED unlikely). No measured run has built the extension inside a real server yet (stage 3 builds in a
   probe process; the stage 2b tiny model is all-stock).
5. **LOW: mergeability.** The package stays at `layers/moe/muse_spark_wgs/`, while upstream moved every Muse file to
   `layers/muse_spark/`. Moving it would keep the CUDA but change paths and docs (not done: smallest change).

## 3. New launch args (MEASURED from source unless marked)

- **`--speculative-draft-attention-backend fa4`:** the drafter is `DFlash2DraftModel` (`models/dflash.py:1264`), a dense
  model. It uses `DFlashMLP`, two linear layers (`:469-532`), and constructs no `MuseSpark1xFp4Experts`. So our hook and
  `num_marlin_layers` never see it. Verify tokens per request are still `speculative_num_draft_tokens`, 8
  (`spec_info.py:291-301`, `decode_cuda_graph_runner.py:359`). With TP8 attention and EP8, each rank's MoE gets T = 8 × bs:
  up to 256 in graphs (bs ≤ 32), and up to 16,384 in prefill chunks. The kernel chunks at 384, as before.
- **`--hicache-size 160`:** the host KV pool in GB (`fields/memory.py:113`, host memory, overrides `--hicache-ratio`). It does
  not change the GPU budget the banks and the shared scratch (about 160 MB per GPU, allocated at load before KV sizing) rely
  on (CLAIMED from source).
- **`--mm-feature-transport cpu`:** multimodal features go through CPU memory. Only the `cuda_ipc` / `cuda_vmm` transports
  reserve GPU memory (`fields/mm.py:144-156`). No effect on our path.

## 4. New image (MEASURED from registry metadata and streamed layers; nothing pulled, no disk used beyond a few KB)

`lmsysorg/sglang@sha256:f832b5c3…` = `lmsysorg/sglang:v0.5.23`, built from 297e54fd (labels). Details are in
`evidence/image_metadata/` (index, manifests, configs, `versions.txt`).

| item | old judge image 8cfc5a72 (v0.5.21 + organizer layers) | **new f832b5c3** |
|---|---|---|
| CUDA toolkit | 13.0.3 env, `cuda-nvcc-13-0 13.0.88-1` | **same** package; layer L11 is the same layer (diff_id shared) |
| torch | 2.14.1+cu130, git 5c488690 (PyPI wheel, layer O72) | 2.14.1+cu130, git 5c488690 (cu130 index, L30) |
| torch headers / libs / cpp_extension.py | | **byte-identical**: 9,529 / 17 / 3 files with equal RECORD sha256 |
| triton | 3.8.0 (torch's pin) | 3.8.0 |
| Python | 3.12 (system `python3`; patch level not read) | CPython **3.12.16** (uv-managed), venv `/opt/sglang` |
| host gcc / binutils / glibc | 13.3.0-6ubuntu2~24.04.1 / 2.42-4ubuntu2.10 / 2.39-0ubuntu8.9 | **same**; only linux-libc-dev differs (6.8.0-146 vs -147) |
| flashinfer | 0.7.0.post1 | 0.7.2 |
| also present | | pip `nvidia-cuda-nvcc 13.4.92` (not on torch's path: `CUDA_HOME=/usr/local/cuda`) |

**How load_inline compiles in the new image.**
- **nvcc:** `CUDA_HOME` from the image env, so `/usr/local/cuda/bin/nvcc` (`cpp_extension.py:163`).
- **Includes:** torch's own plus `$CUDA_HOME/include`, no pip CUDA headers (`:1731-1766`).
- **`/usr/local/cuda` is unchanged:** of 314,334 entries in the unshared layers, none lies under `usr/local/cuda` or
  `etc/alternatives/cuda` (`evidence/image_cuda_path_scan.txt`). So the nvcc, CUDA headers and torch inputs equal those of the
  image stage 3 of 8c74d628 ran in.
- **Not redone:** the nvcc is 13.0.88 in both images, so the brief's condition to redo SASS does not apply. No compile was run.

## 5. `serving/tools/check_patch.py` (edited in place)

The file was md5 `6bc5ee5ede982cc898b69c5a3aede7ed` (kept as `evidence/check_patch_old_6bc5ee5e.py.txt`) and is now
**`a7bedb863b2aa23530427743fb9486bf`**. The diff is `evidence/check_patch_py.diff`:
- `"/kc" + "-root"` is added to `_FORBIDDEN` in the API's order, after `/kc-job`, so the file still never contains the word;
- the selftest checks the list has 9 entries including that word. Each word is caught on an added line, also upper-case and
  inside a longer path; a shorter prefix (`/kc-ro`) passes;
- every other constant was re-checked against `organizer_snapshot_20261110T1646Z/serving_api.json` and the live API (prefix,
  forbidden prefix, 9 suffixes, 409,600 B, 400 chars): all equal (`evidence/rules_vs_api.log`). The old file differed only in
  the word list.

## 6. Changes STAGES.md and AGENTS.md need (T3 applies them after Yannic's OK; not edited here)

- **`STAGES.md:7`:** the rules source becomes `serving/organizer_snapshot_20261110T1646Z/` (not `…20261105/`).
- **`STAGES.md:44`:** `make_tree.sh` is "git apply --whitespace=error-all on a full archive of 297e54fd". It now needs
  `SGL_REPO` (a repo with 297e54fd; `serving/sglang` is a shallow a55ab7d5 clone).
- **`STAGES.md:214-224`** (known gap about `serving/sglang`): `serving/sglang` is now not even the base commit. A 297e54fd tree
  (clone, or the image's `/sgl-workspace/sglang`) replaces it in every box job.
- **`STAGES.md` stage 2b:** the judge image is `lmsysorg/sglang@sha256:f832b5c3…`, the tiny model needs rework (section 7),
  and `launch_tiny.sh` gets the new args.
- **`AGENTS.md:103`:** "the patch applies to `a55ab7d5`" becomes `297e54fd`.
- **`AGENTS.md:82`:** the serving track runs Nov 12-19 (opens 9 am PT, moved by the organizers on Nov 9).
- **Memory and KB:** the base is 297e54fd (v0.5.23) and the image digest is f832b5c3. `check_patch.py` enforces `/kc-root`.

## 7. What pins the old base, image or args for stages 2b and 3 (not built, not run)

**`serving/m0e_20261109_v16/` (box job):**
1. `box/run_m0e.sh:23` uses `IMAGE=lmsysorg/sglang:dev-muse-spark-open`, a tag of the old image on the VM;
   `remote_preflight.sh:23,58,61` inspects the same tag, and `run_m0e.sh:87,224,335` refuses an absent image (`--pull=never`).
   - The new digest has to be pulled on the VM. It is 16.1 GB compressed in 70 layers; about 11.8 GB is new if the old image
     is still there.
   - That costs VM time and disk (CLAIMED minutes) and needs Yannic's GO like any start.
2. `run_m0e.sh:72-74` checks `serving/sglang/python` against `$RPB/manifest/sglang_base_tree.md5` (a55ab7d5).
   `run_m0e.sh:121-141` builds the tree from `serving/sglang` plus `manifest/base_a55ab7d5/`, `base_a55ab7d5.md5`,
   `a55ab7d5_files.txt` and `a55ab7d5_symlinks.tsv` (old paths). All of these need a 297e54fd equivalent.
3. `manifest/tree_m0e.md5`: the new 14-file list is `evidence/tree_m0e.md5` here.
4. Patch md5 pins: `m0e_score.py:30` `EXPECTED_PATCH_MD5`, `stage2b_score.py:56` `PATCH_MD5`, `tools/seal_v16.py:54`
   (plus its v4 paths at :9,246-248) become `79ee7d9d…`. `CUDA_SHA256` / `CUDA_SHA1_TAG` (`run_m0e.sh:343`,
   `m0e_score.py:31-32`) are unchanged.
5. `stage2b_score.py:76-78` `BASE_MODIFIED` becomes the 297e54fd paths and md5s in `evidence/base_297e54fd_modified_files.md5`
   (environ `6a95b046…`, `muse_spark/muse_spark_fp4_moe.py` `3800ab7c…`, `muse_spark/muse_spark_nvfp4_moe.py` `6d1485fb…`).
6. `make_overlay_m0e.py:92` imports `sglang.srt.layers.quantization.muse_spark_nvfp4_moe`; it becomes
   `sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe`. Its TreeCore `.so` precondition still holds: the new package ships
   `srt/mem_cache/rust_tree_core/mem_cache.cpython-312-x86_64-linux-gnu.so` (L64). The image package is now the editable
   `/sgl-workspace/sglang/python/sglang`.
7. **Stage 3 crashes as pinned.** `m0e_probe.py:37` pins `realprobe.py` (md5 `29f0846e`), and its `real_post_norm` and `real_layer`
   import `sglang.srt.layers.muse_spark_layers` (`realprobe.py:256`) and `sglang.srt.layers.muse_spark_fp4_moe` (`:273`).
   Both are gone on 297e54fd, so the first item would raise. It needs a re-pinned copy with the new import paths.
   `publish_judge` (`:137-159`) must also be re-checked: `runtime_context.publish` changed internals.
8. `offline/qualify_offline.py:66` (report-only) has the same old `muse_spark_layers` import.
9. `stage2b_score.py:73-74` expects the line "`2 experts layers prepared … precondition: 2`". It depends on the tiny model
   (item 11).
10. `PINS_m0e.md5`, `MD5SUMS_m0e`, `PREREG_m0e.md` (56 old-base and image references) and the seal must be regenerated and
    re-reviewed. The v12/v16 H200 startup timings (cold 280 s capture, warm 81-87 s) are old-image values (CLAIMED similar).

**`serving/tools/tiny_muse/`:**

11. **Blocker for stage 2b.** `make_tiny.py:93-94` writes `architectures=["MuseSpark1xForCausalLM"]` /
    `model_type="muse_spark_text"`. 297e54fd no longer registers it:
    - the a55ab7d5 line `muse_spark.py:1726` `EntryClass` was removed;
    - the registry only loads `EntryClass` (`registry.py:134`);
    - `muse_spark_hook.py:14` lists only `MuseSparkForConditionalGeneration`.

    So the tiny server would refuse the model (CLAIMED from source). A working tiny model needs one of two things, and should
    be rehearsed on the 5070 Ti first:
    - a `muse_spark` omni config, i.e. `text_config` plus tiny `vision_config` and `audio_config` and their weights
      (`muse_spark_omni.py:140-220` builds NaViT and the audio encoder);
    - or `--language-only` (`fields/disagg.py:136`), if it is valid outside EPD.

    The comment at `make_tiny.py:101-102` (`get_hybrid_layer_ids`) depends on the architecture.
12. `launch_tiny.sh`: add `--mm-feature-transport cpu`. Size `--hicache-size` to the VM's host RAM: the judge's 160 GB is per
    process, so keep the default or a small value on one GPU. `--speculative-draft-attention-backend fa4` only matters with
    `DFLASH=1`, and stage 2b runs without a drafter. `PY` defaults to `python`; use `PY=python3` (the venv).
13. `PROVENANCE.md` section 4 and `verify_tiny.py:9` cite `serving/sglang @ a55ab7d5` paths and lines (for example
    `quantization/muse_spark_nvfp4_moe.py:100-109`, `muse_spark.py:1444-1458`). They need re-deriving on 297e54fd.
    `local_probe.py:13,73,92-114` names `muse_spark_v12` and old paths (local rehearsal tool).
14. **New check for the job:** log, inside a real server process, `CUDA_HOME` and the nvcc torch resolves when the WGS build
    child starts (risk 4).

## 8. Unverified

- No GPU execution, no compile (identity proof only), no server load in either image. Stages 2b, 3 and 4 are open.
- The tiny-model rework (section 7, item 11) is not designed or tested.
- The stock speed change on 297e54fd is unmeasured.
- The in-server build environment is unmeasured (risk 4).
- Pre-commit / black were not run on the patch (as in v4).

## 9. Reproduce

```bash
git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang <repo>   # has 297e54fd and a55ab7d5
# every stage 1 suite in one command (builds the tree itself; exit 0 only if all 8 pass)
SGL_REPO=<repo> bash serving/m0e_rebase_297e54fd_20261110/tools/run_tests_rebase.sh <empty dir> <empty log dir>
# the negative controls (each must fail; exit 0 only if all are caught)
SGL_REPO=<repo> bash serving/m0e_rebase_297e54fd_20261110/tools/negative_controls_proof.sh <tree from make_tree.sh> <empty dir> <log dir>
# rebuild the patch: base files of 297e54fd + v4's package, then tools/port_edits.py, then
SGL_REPO=<repo> bash serving/m0e_rebase_297e54fd_20261110/tools/make_patch.sh <tree> <out>
```

The dev-job session `20261110T171947-m0e-rebase-297e54fd-37399008a216` is **pinned**. Its scratch has the clone (`sgl/`), the
v4 tree, the new tree and the 297e54fd tree. T3: unpin and finish it after the reviews.

Tools written here:
- `tools/port_edits.py`, `make_patch.sh`, `compare_added.py`, `layer_attr_audit.py`, `import_audit.py`, `rules_vs_api.py`,
  `adapt_tests.py`, `run_tests_rebase.sh` (the stage 1 runner), `negative_controls_proof.sh`;
- `tests/make_tree.sh`.

`tools/prove_compiled_input.py` is v4's, unchanged.
