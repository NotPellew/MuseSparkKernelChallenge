# M0e v2 (host-side changes only) on SGLang 297e54fd: report

Written 2026-11-11 (`date -u` 20:04 UTC at the start, 20:43 UTC while writing, 20:57 UTC at the end) by the implementation sub-agent (Opus 5.5)
for T3, under Yannic's approval of 20:02 UTC. Input: 79ee7d9d (`../m0e_rebase_297e54fd_20261110/patch.diff`, stages 1-3
PASS; not edited). Output: `patch.diff` here, taken through stage 1 of `serving/tools/STAGES.md`. No GPU, no VM, no okc
command, no git write. CPU work in dev-job session `20261111T200643-m0e-v2-host-only-033b0837f135` (`<J>` below:
`/home/yannic/.local/state/dev-job/jobs/<that id>/`). MEASURED = run or read here, with a file or log named. CLAIMED =
inferred, with the basis given. `P:n` = line n of this directory's `patch.diff`.

## 0. Result

| | 79ee7d9d (rebase) | **v2 (this `patch.diff`)** |
|---|---|---|
| md5 | `79ee7d9d931d8658f699fa49fed5a5e9` | **`b581a51eba0d54779092aaa1a779c1cf`** |
| sha256 | `702689da…a7cd` | `e2c5600a8ba4c6eadc60bec004f01ab4e1c0f2f2dfda95e0cb511223009a991d` |
| size | 156,598 B | **154,411 B** (37.7 % of 409,600) |
| files | 14 (3 modified, 11 new) | the same 14 |
| added lines | +2,895, longest 367 | +2,865, longest 367 |
| files whose bytes changed | | 5: `environ.py`, the hook `muse_spark_nvfp4_moe.py`, `__init__.py`, `admission.py`, `selftest.py` |
| byte-identical | | 9: `build.py`, `packing.py`, `runner.py`, the five `csrc/` files, `muse_spark_fp4_moe.py` |
| CUDA sha256 / tag / C++ sha256 | `b3a158ce…` / `738f2613` / `a768b442…` | **identical** (section 3) |

All MEASURED (`md5sum`, `sha256sum`, `wc -c`, `check_patch.py`, `evidence/tree_v2.md5`). The edits are made by
`tools/v2_edits.py` (10 exact single-occurrence replacements plus the attribution block; it verifies the 9 untouched
files byte-unchanged) on a tree of 79ee7d9d, and `tools/make_patch.sh` writes the diff.

## 1. The changes

### C1 Online weight updates (`P:2941-2944`, `P:2960-2965`, `P:2976-2982`, `P:73-75`, `P:161-169`, `P:264-267`, `P:332-337`, `P:10-11`)

**The problem (Sol's audit C, Opus M6).** 79ee7d9d marks every Muse Marlin experts layer with
`_derived_weight_cache_error` whenever the switch is on and the GPU is CUDA SM90, before admission, and its
`restore_weights_before_loading` raises under the same condition. So updates are refused even where no layer can ever
take the fast path (another EP layout, an overlap mode, other shapes).

**What v2 does.**
- The hook still marks the layer before admission (`P:2941-2944`), on the same rank-uniform facts.
- Admission lifts the mark (`layer._derived_weight_cache_error = None`) when `check_layer` refuses the layer
  (`P:161-169`). This check now runs before the build-failure latch, so a latched rank decides like the others; the
  rejection reason it reports is unchanged (the latch still wins).
- `check_layer` keeps only facts that are the same on every rank: the device type, shapes and dtypes, the EP layout, the
  replicated post-expert norm and the server mode (`P:264-267`). The one check on EP-local expert weights (finite,
  positive global scales) moves to `_check_global_scales` (`P:332-337`) and runs right after, still as a precondition
  rejection. Admission outcomes are unchanged; only the reason string of a layer that fails two checks can differ.
- `restore_weights_before_loading` (`P:2960-2965`) refuses with the layer's own message only on a layer that still
  carries the mark, and runs stock's restore on any other.
- The message (`P:2976-2982`) keeps the prefix the stage-3 scorer checks, says that all ranks refuse alike, also where a
  layer fell back, and how to allow updates. `environ.py` documents it (`P:10-11`), as does the admission docstring
  (`P:73-75`).

**Why this design (my choice; the brief left it to me).**
- *Refuse only on fast layers, per rank* (the brief's first option, read literally) breaks SGLang's contract: refusals
  "must be startup-determined and rank-uniform so all workers reject together" (`weight_updater.py:53` at 297e54fd;
  the scheduler relies on it, `scheduler_components/weight_updater.py:98`). Admission is per rank: a self-test, build or
  deadline failure on one rank would leave that rank allowing an update the others refuse. The client gets one
  answer for all ranks (CLAIMED, not traced), so the model could silently serve mixed old and new weights. Not safe.
- *Re-admit or fall back after an update* gives fast layers a lifecycle stock Marlin does not have. MEASURED
  (`tools/stock_reentry_probe.py` on stock 297e54fd's own hook, `evidence/stock_probe/stock_reentry.json`): stock's
  `_process_weights_for_marlin` frees the checkpoint names after its repack, and a second call raises
  `AttributeError: ... no attribute 'gate_up_proj'`. SGLang re-runs it on every post-update `postprocess_weights`
  (`end_weight_update`, `update_weights_from_disk`). So on a mixed rank the stock layers would fail anyway, and
  restoring native layouts from the banks is new code with its own failure modes. Not the simplest to justify.
- *A collective at load* (all-reduce "any fast layer") would be exact, but it adds a distributed protocol to a
  quantization hook, with hang risks on ranks that hold no experts layer (PP stages). Stages 2b and 3 run world size 1,
  so it would first run at stage 4.
- **Chosen:** the refusal follows eligibility, which every rank decides alike. This meets "updates keep working" for
  every layer stock serves because the fast path cannot take it, on every GPU, model and config. For layers the fast
  path could take, it refuses with a clear message.
- **What it does not give.** On the judge's config, a layer that fell back on a rank-local failure still refuses
  updates (rank uniformity). The restore refusal runs inside `begin_weight_update`, which SGLang calls without the
  update guard (`scheduler_components/weight_updater.py:309-321`, no exception handling). It surfaces as a scheduler
  exception, as in 79ee7d9d, but now only on eligible models. It is the only gate for update sessions whose weights
  arrive without a load call (P2P / RDMA, `run_post_load`).
- **Known residual** (fixture U4b): a rank whose hang guard cannot start (thread creation fails) keeps the mark before
  `check_layer` runs. On an ineligible model it would then refuse while the other ranks allow.
- **Assumption:** the package imports alike on every rank. An import failure keeps the mark (conservative).
- MEASURED by fixtures U1-U6 and K3 (section 2); CLAIMED for a live server: no update was exercised on a GPU.

### C2 ROCm guard (`P:2986-2990`, `P:268-269`)

- `_fast_moe_may_run()` adds `torch.version.hip is None` (`P:2990`), so on ROCm (gfx90a also reports 9.0) the hook never
  marks or imports anything: stock behaviour, updates included.
- `check_layer` refuses ROCm itself (`P:268-269`) for direct callers of admission.
- MEASURED by fixtures R1, R2 and K2 (ROCm case).

### C3 Shorter attribution block (`P:22-38`; `__init__.py` 83 → 29 lines, the block 70 → 17 lines)

- **Kept:**
  - the upstream file and commit, and the license with a pointer to the repository's LICENSE (4(a));
  - a statement of the changes (4(b));
  - verbatim, the upstream NOTICE's attribution notices that pertain to this code (4(c), 4(d)): the project and
    copyright lines, the vjeux sentence and the alygg77 sentence. These two sentences are also the upstream MoE source's
    own header lines 17-18.
- **Dropped:**
  - the NOTICE items for chenwainuo, ZhimaoL, Madhavan113 and the MIT routertail kernels. MEASURED: none of them occurs
    in the upstream MoE source (`problems/moe_w4a16/pubbase_20261102/keell/cand_keell_orig.py`, md5 `5eb2d6d7`, the
    file this code derives from), whose header names only vjeux, alygg77 and Matsvei;
  - Matsvei's portion (the ctypes per-thread context-bind helper and cuBLASLt plan pins). MEASURED: it is in that
    source (`_bind_context`, `cuCtxSetCurrent`), and no package file has ctypes, `cuCtx`, `_bind_context` or cuBLAS;
  - the 29-line change list, replaced by a 7-line statement.
  Apache-2.0 4(d) lets a derivative exclude "those notices that do not pertain to any part of the Derivative Works"
  (CLAIMED legal reading, not legal advice).
- The csrc headers and the derived files' notices are untouched; they still point at `__init__.py`.
- `build.py` strips everything above `// clang-format off` before compiling, and `__init__.py` is never compiled. The
  compiled input is unchanged (section 3).
- MEASURED by fixtures J4, J4b, J4d and J10.

### C4 Pre-commit (`P:2500-2501`)

- **ruff-format:** the `_MIXED_TOKENS` comment moves to its own line (`P:2500-2501`).
- **SGLang's pinned linters on the 14 files** (ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7, the revs
  in 297e54fd's `.pre-commit-config.yaml`; `tools/lint_v2.sh`):
  - `ruff check` (the hook's `--select`), `ruff format --check` and `isort --check-only` pass on v2. On 79ee7d9d,
    `ruff format` fails (control N5).
- **codespell `ue` (3 hits, `csrc/wgs_pipeline.cuh:205-206`): left as is.** It is a variable in the compiled CUDA body:
  - renaming it, or an inline `codespell:ignore` comment, changes the CUDA text, so its sha256 and extension tag change
    too;
  - SGLang's own mechanism, the `ignore-words-list` in the repository-root `.codespellrc`, is outside `python/sglang/`,
    which the patch may not touch.
  The PR description says the upstream PR would add `ue` there. The lint suite requires exactly these three hits and
  nothing else.
- clang-format's 40 warnings are the csrc header comments above the build delimiter (Opus M4, out of scope); recorded
  only.

### C5 PR description (`PR_DESCRIPTION.md`, not part of the patch)

- Rewritten from v16's draft for v2: new md5 and paths, 104 fixtures, the update rule and the ROCm guard.
- The numerics are described as the audits found them: the same precision and rounding points as stock, a different
  FP32 summation order, the same fast-math SiLU as stock.
- Memory: source arithmetic, labelled as such.
- Stages:
  - stage 1 of v2 is proposed here;
  - stages 2-3 have not run on these bytes. The identical compiled kernel passed them as 79ee7d9d, stated as the closest
    evidence, not as a run of v2.
- No speed claim.

## 2. Stage 1 on `b581a51e` (all MEASURED)

**Final run:** `tools/run_tests_v2.sh`. It works from a private copy of every repo path the tests read; the packet's
MD5SUMS at run time (`cf33b2eb`) verifies inside the copy. The 20 test inputs (tests, tools, box copies, patch, tree md5s, the compiled-input record) are byte-identical between that copy and the final packet (MEASURED, `md5sum -c` after sealing); the final MD5SUMS adds the evidence, REPORT.md and PR_DESCRIPTION.md. It uses its own depth-1 fetch of 297e54fd (`<J>scratch/sgl`). Python is
`.venv-judge` (3.12.14, torch 2.14.1+cu130 git 5c488690, triton 3.8.0) with CUDA hidden. Logs:
`evidence/stage1/suites/`, copied from `<J>artifacts/stage1/suites/`.

Run 20:43:30-20:50:18 UTC. Runner exit 0: `STAGE1_SUITES PASS (13 of 13)` (`evidence/stage1/suites/SUMMARY.txt`).

| item | result | evidence (`evidence/stage1/suites/`) |
|---|---|---|
| private copy | COPY_OK; MD5SUMS of the v2 and rebase packets and the keell files verify in the copy; the runner's md5 equals the repo's | `copy.log` |
| patch md5, size | `b581a51eba0d54779092aaa1a779c1cf 154411` | `patch_md5.log` |
| reference | 79ee7d9d | `ref_patch_md5.log` |
| `check_patch.py --selftest` | PASS, 29 cases, 0 FAIL | `check_patch_selftest.log` |
| `check_patch.py` | CLEAN; +2,865 lines, 14 files, longest 367 / 400 | `check_patch.log` |
| `tests/make_tree.sh` | strict apply on a full 297e54fd archive, the exact 14-file list, 14/14 tree md5s | `make_tree.log` |
| 79ee7d9d tree | the same, 14/14 against the rebase packet's `tree_m0e.md5` | `make_tree_ref.log` |
| `fixtures_cpu.py` | **104/104** (the 93 kept; the new and replaced fixtures in `tests/README.md`) | `fixtures_cpu.log`, `.json` |
| `dryrun_probe_cpu.py` | DRYRUN OK: path problems [], defects 10/10 caught, mixed and selftest controls true | `dryrun_probe_cpu.log`, `.json` |
| `schema_vs_dryrun.py` | 8/8 | `schema_vs_dryrun.log` |
| compiled input, 79ee7d9d vs v2 | COMPILED INPUT IDENTICAL; it reproduces the packet's record | `compiled_input.log`, `compiled_input_rebase_vs_v2.json` |
| `prove_device_code.py` | **IDENTICAL**, 17 of 17 checks true | `prove_device_code.log`, `device_code_proof.json` |
| lint | LINT PASS: ruff check, ruff format, isort rc 0; codespell only the three known `ue`; clang-format recorded | `lint/` |

**Live rules re-read** (`evidence/live_rules/`, public unauthenticated reads at 20:34:54 UTC, treated as data):
- `llms.txt` is byte-identical to the 19:40Z snapshot (`f6da0742`).
- `/api/v1/serving` changed after the snapshot (`1f730705` vs `ffccf30d`; `api_live_vs_snapshot.diff`). Changes:
  - new summary lines: "no renames, mode changes, symlinks, binary patches or empty new files", "lossless: no lower
    precision, approximations or skipped work" (it replaces the BF16-activation line), "readable source: no
    compressed, encoded or obfuscated code";
  - `min_cli` "0.8.0";
  - more denied launch flags;
  - priority tiers.
- **`check_patch.py` (`a7bedb86`, unchanged, not loosened) against the snapshot and the live API**
  (`rules_vs_api.log`):
  - prefix, forbidden prefix, 9 suffixes, 409,600 B and 400 chars are all equal;
  - forbidden words differ only in count. The API lists 5, ours 9; all 5 API words are in ours, so ours is stricter
    (`new_rule_lines_scan.txt`).
- **Checker gap, MEASURED:** `check_patch.py` reports CLEAN on a synthetic patch with one empty new file
  (`check_patch_on_empty_new_file.log`), which the live rules now forbid. It does catch symlinks (mode 120000).
- **v2 itself** (`new_rule_lines_scan.txt`): no empty new file, no symlink, no non-ASCII byte, no tab, and no long
  base64-like run on an added line.
- I did not edit the shared checker (Decisions, below).

**Negative controls** (`tools/negative_controls_v2.sh`; logs in `evidence/stage1/negative/`): each must fail, and
all 12 did (`NEGATIVE_CONTROLS ALL CAUGHT (12 of 12)`, final pass 20:50-20:55 UTC; fixture controls use `--quick`, which skips only the 7 full-bank fixtures):
- Device proof:
  - N1, one CUDA byte;
  - N2, one byte of `runner.py`, which is not compiled: the CUDA pins still hold, and only the new byte-identity check
    sees it;
  - N3, the stale two-build tree b40bb0c6.
- Fixtures:
  - N4, the 79ee7d9d tree with its own patch: U1, U2, U4, U5, R1, R2, K2-ROCm, K3, J4, J4b and J4d fail;
  - MU1, no lift: U1 and U4 fail;
  - MU2, the value check inside `check_layer`: U2, U4 and U5 fail;
  - MU3, marking only after a fast admission: K1, K3, U2, U4, U4b and U5 fail;
  - MU4, 79ee7d9d's unconditional restore refusal: U1, U4 and K3 fail;
  - MR1, no ROCm guard in the hook: R1 and K2-ROCm fail;
  - MR2, no ROCm guard in `check_layer`: R2 fails.
- N5, lint on 79ee7d9d.
- N6, the runner without Python.
- The dev pass found one real defect in my new proof code: N3 crashed with FileNotFoundError before printing a verdict.
  The byte-identity read now fails closed as DIFFERENT, and the final pass catches N3.

**Proposed line for T3** (write it only after review):
```
STAGE 1 PASS md5=b581a51eba0d54779092aaa1a779c1cf 2026-11-11T20:50Z serving/m0e_v2_20261111/evidence/stage1/ (v2, host-side only, base 297e54fd; live rules re-read 20:34:54 UTC: llms.txt = snapshot 20261111T1940Z, serving API changed after it (new summary lines incl. no empty new files, min_cli 0.8.0), check_patch constants equal apart from its stricter 9-word list; tools/run_tests_v2.sh from a private copy, exit 0, 13 of 13: patch md5 + 154,411 B, check_patch --selftest PASS, CLEAN, make_tree applies on a full git archive 297e54fd with the exact 14-file list (also 79ee7d9d), fixtures_cpu 104/104 (new U1-U6/U4b updates, R1-R2 ROCm, J4/J4b/J4d attribution, K2-ROCm, K3), dryrun_probe_cpu OK 10/10, schema 8/8, compiled input identical to 79ee7d9d, device proof IDENTICAL 17/17 (CUDA b3a158ce, tag 738f2613, C++ a768b442; build/launch files byte-identical), SGLang pre-commit linters pass except codespell's 3 known `ue` in compiled CUDA; negative controls 12 of 12 caught)
```

## 3. Device proof: IDENTICAL against 79ee7d9d (MEASURED, no compiler run)

- **Source:** `tests/prove_device_code.py` (all v16/rebase checks kept, plus V2 items 9-11) and
  `tools/prove_compiled_input.py` (v4's, unchanged), run on a v2 tree and a 79ee7d9d tree. The 79ee7d9d tree's 14
  files are checked against the rebase packet's md5-listed `evidence/tree_m0e.md5`.
- **Byte-identical between the trees:** `build.py`, `packing.py`, `runner.py` and the five csrc files.
- **Equal between the trees:**
  - for each family (LUT, PRMT, SC6), the exact `load_inline` keyword dict: name, CUDA and C++ text, functions, flags
    `-O3 -gencode=arch=compute_90a,code=sm_90a -lineinfo` plus the defines;
  - the g++ `-E -P` token streams: CUDA 7,584 / 7,568 / 7,625 tokens and C++ 19 tokens per family.
- **The values:**
  - CUDA sha256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`;
  - C++ sha256 `a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740`;
  - extension names `sgl_muse_wgs_moe_738f2613_{main, wgs_prmt_scales1, wgs_prmt_scales1_wgs_sc6_scales1}_sm90a`.
- **Retained records verified by md5:**
  - the v4 → 79ee7d9d record;
  - v3 / v2 SASS identity, measured earlier with nvcc 13.0.88;
  - v22's and v16's harness pins.
- **Files:** `evidence/compiled_input_rebase_vs_v2.json` / `.log` and `evidence/stage1/suites/device_code_proof.json`.
  17 checks are true.
- **What this does not show:** no SASS was recompiled. Device identity rests on identical compiler input plus the
  earlier SASS records, as for 79ee7d9d.

## 4. What a v23 box job (stages 2b + 3 for v2) must change against the CLEAN v22 job (`serving/m0e_20261110_v22/`)

Not built (brief). From a read of the v22 packet (MEASURED file:line; the effect on a run is CLAIMED).

1. **Patch bytes and md5 pins** (`79ee7d9d` → `b581a51eba0d54779092aaa1a779c1cf`):
   - `patch.diff` (the copy in the packet);
   - `box/m0e_score.py:30` `EXPECTED_PATCH_MD5`;
   - `box/stage2b_score.py:59` `PATCH_MD5`;
   - `tools/seal_v22.py:47` `PATCH_MD5`, and its checks at `:44` and `:295-298`: the packet patch must equal the
     *v2* packet's patch, and the v2 packet's `STAGES.log` must have STAGE 1 PASS for b581a51e;
   - `tools/run_tests_v22.sh:15` `PATCH_MD5`;
   - `tests/fixtures_scorer.py:378` (X17a literal) and the control at `run_tests_v22.sh:85` that greps for it;
   - `tests/fixtures_stage2b.py:134` and `tests/image_dryrun.py:167` (literals);
   - `PINS_m0e.md5:2`, `MD5SUMS_m0e:36`;
   - PREREG title and section 0, `box/run_m0e.sh:5` (comment), `box/operator/SESSION_DIFF.md`, `REPORT.md`.
2. **`manifest/tree_m0e.md5`** (v22 `c51cf960`, checked by `box/run_m0e.sh:356`, `stage2b_arm.py:135` and
   `stage2b_score.py:101-103,427-436`) → this packet's `evidence/tree_v2.md5` (`51d34752`). Five lines change:
   environ, the hook, `__init__`, admission, selftest.
3. **CPU tests in the packet:** v22's `tests/fixtures_cpu.py` asserts 79ee7d9d's old rules and fails on the v2 tree
   (J4 / J4b full NOTICE, K3 unconditional restore refusal; MEASURED, control N4 in reverse). Its `tests/prove_device_code.py`
   proves against the rebase packet only. Replace both with this packet's versions:
   - `run_tests_v22.sh:60` pin `M0E_FIXTURES 93/93` → at least 104/104;
   - `:64` proof call → add `--ref-tree <79ee7d9d tree>`.
   Also port `tests/make_tree.sh` (the default patch path).
4. **Unchanged, and why** (re-checked here):
   - **`BASE_MODIFIED`** (`stage2b_score.py:82-84`): the image's stock md5s of the same three base files. v2 modifies
     the same three, and stock is untouched; 297e54fd's hook md5 `6d1485fb` matches my own fetch
     (`evidence/stock_probe/`).
   - **Stock-side pins:** `manifest/base_297e54fd.md5`, `297e54fd_files.txt`, `297e54fd_symlinks.tsv`, the image digest
     `f832b5c3`.
   - **Kernel pins:** `CUDA_SHA256` / `CUDA_SHA1_TAG` (`m0e_score.py:31-32`) and the extension names.
   - **The tiny-model log contract:** `LAYER_LINE` / `SUMMARY_LINE` (`stage2b_score.py:73-74`). Tiny is refused by
     the EP check, which precedes the moved value check, so the reason text is unchanged.
   - **The stage-3 update check:** `m0e_score.py:342-344` needs "Online weight updates are not supported" on the hooked
     fast layer. v2 keeps that prefix, and the layer is eligible, so it keeps the mark.
   - **The overlay import check:** `make_overlay_m0e.py:94` uses `_fast_moe_may_run`, which is kept.
   - **Unchanged by v2:** the items, the fetch plan, the bounds, the scorer and the tiny tools.
5. **Optional (my suggestion, not required):** stage 2b could also record the tiny server's lifted mark. The tiny model
   is ineligible, so v2 allows updates there, and this would be the first live view of C1. There is no live update test
   in either stage.
6. **GO:** a new md5, so the standing carry-over rule (same patch md5) does not apply. A v23 start needs Yannic's own GO,
   two clean reviews of the v23 packet, and a re-seal (new PREREG / PINS / MD5SUMS).

## 5. Unverified, decisions, open questions

**Unverified:**
- **No GPU run of these bytes:** no live server, no online update exercised on a GPU, and no ROCm machine. C1 and C2
  rest on CPU fixtures with the real hook, the real admission and SGLang's real update guard, and on source reading.
- **The checker gap** (empty new files) is open in `serving/tools/check_patch.py`.
- **`min_cli` 0.8.0** in the live API: stage 4 may need `okc update` first. Not run (no okc commands).
- **Not addressed in v2:** the memory-cap evidence (Sol B2) and the GPU companion (Sol B1). Neither is in scope;
  neither changed.

**Decisions I made** (reversible):
- C1 design: refusal by rank-uniform eligibility, not per-rank outcome, re-admission or a collective (section 1).
- `check_layer` no longer contains the global-scale value check (now `_check_global_scales`, same rejection, same kind).
- codespell `ue` left in the compiled CUDA (C4).
- I did not edit `serving/tools/check_patch.py`. The empty-new-file rule is a tightening of shared infrastructure,
  better done as its own reviewed change; v2 has no empty new file.
- I fetched the live public rules with curl (no okc, no credentials) to meet stage 1's re-read condition.
- The dev-job session stays open (48-h retention) for the reviews. T3 can `dev-job finish 20261111T200643-m0e-v2-host-only-033b0837f135`
  afterwards.

**Open question for Yannic:** see the reply.
