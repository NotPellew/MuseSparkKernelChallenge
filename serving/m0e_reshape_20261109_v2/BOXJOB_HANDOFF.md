# Box-job handoff for the one-build patch (v2)

Written 2026-11-09 by the implementation sub-agent (Opus 5.5) for the box-job builder. It lists what a re-pinned
stage 2b + stage 3 job must change relative to the v12 packet (`serving/m0e_20261105_v12/`, run
`h200/results/m0e_20261108T210612Z/`), which was built for patch 6afbe2f6 and its finalizer. Line refs `v12/box/X:n`
are to that packet. MEASURED = computed here from the v2 tree (CPU only); CLAIMED = expected, not run.

**Not done here:**
- no box file was adapted for a box run;
- this packet's `box/m0e_probe.py` and `box/m0e_score.py` are CPU-test copies, adapted only where the dry run and
  schema test reach (marked `RESHAPE-V2`).

## 1. Identities (MEASURED)

| item | v12 (stage 3 of 2026-11-08) | v2 one-build patch |
|---|---|---|
| patch | `serving/m0e_20261105_v12/patch.diff`, md5 `6afbe2f6bdd6579f4c71f4873abf3877` (pre-run; finalized to b40bb0c6) | `serving/m0e_reshape_20261109_v2/patch.diff`, md5 **`1f44859940ceed1bb555e70858339aac`**, 155,107 B. These are the scored bytes: there is no pre-run / finalized pair any more (§4) |
| assembled CUDA sha256 (`build.cuda_source()`) | `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527` | **`2a541f3405c19f8a09da6bca6407dd7f4b99b2bd67ec5c11d5c0c62350d344d7`** |
| sha1 tag in extension names | `43628f2d` | **`2f21aa7a`** |
| builds per scale family | 2 (main, small) | **1** |
| SC6 define tuple(s) | `-DOKC_NW=16 -DOKC_FAST1=0 -DOKC_EPI4=0 -DOKC_WGS=1 -DOKC_PRMTSC=1 -DOKC_SC6W=1 -DOKC_MRND=2 -DOKC_DET=1` (+ `-DOKC_WGSDAI=0` for small; `_ext` added `-DOKC_DQ7=1`) | **`("-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1")`** |
| PRMT | … `-DOKC_PRMTSC=1` … | **`("-DWGS_PRMT_SCALES=1",)`** |
| LUT | … (no scale flag) … | **`()`** (empty tuple) |
| extension names | `sgl_msfm_m0d_43628f2d_okc_nw16_okc_fast10_okc_epi40_okc_wgs1_okc_prmtsc1_okc_sc6w1_okc_mrnd2_okc_det1_okc_dq71_sm90a` and `…_okc_wgsdai0_…_sm90a` | SC6 **`sgl_muse_wgs_moe_2f21aa7a_wgs_prmt_scales1_wgs_sc6_scales1_sm90a`**; PRMT `sgl_muse_wgs_moe_2f21aa7a_wgs_prmt_scales1_sm90a`; LUT `sgl_muse_wgs_moe_2f21aa7a_main_sm90a` |
| extension entry point | `okc_run` | `wgs_moe_forward` |
| build child | marker `MSFM_BUILT`, module `msfm_build_child` | `WGS_BUILT`, `wgs_build_child` |
| `FastMoe` | `.exts = (main, small)`, `.weights` 14 slots | **`.ext`** (one module), `.weights` 5 slots `[w13 bank, w13 global scale, w2 bank, w2 global scale, norm w']`, accessors `w13_global_scale` / `w2_global_scale` / `norm_weight` |
| `build.kernel_defines(prmt, sc6)` | returns `(main, small)` | returns **one** define tuple; `module_defines` is gone |
| `selftest` | `MAIN_BLOCK_BOUNDS`, `SMALL_BLOCK_BOUNDS` (Part A + finalizer), `MIXED_BOUND` | `MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)` and `MIXED_BOUND = 2**-4`, unchanged; **`SMALL_BLOCK_BOUNDS` does not exist** |
| `runner` | `SMALL_T = (4, 32)` | gone: every chunk runs the one build |

### `manifest/tree_m0e.md5` for v2

The 14 patched files, from the v2 tree (`make_tree.sh` of the v2 patch). Same counts as v12: 3 modified base files and
11 new. Two csrc files have new names (`wgs_common.cuh`, `wgs_pipeline.cuh`).
```
7c0748ba1670eb1bac49d96e9e6021fc  python/sglang/srt/environ.py
8634c7342b8b3d27cf7d8a6c78e7b0b0  python/sglang/srt/layers/moe/muse_spark_wgs/__init__.py
7b0757bd8bc8ec1df30eec140fcf188a  python/sglang/srt/layers/moe/muse_spark_wgs/admission.py
e72270485d871cae4fd9553b52a39668  python/sglang/srt/layers/moe/muse_spark_wgs/build.py
e7dc0dd4f5b06e42c90759f255aab8eb  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_api.h
dfd08945b30a2a9941ad990104e472a9  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_common.cuh
c8ac755385d5bf3dadb8431a18459796  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh
8bba14c507e281301b7789f1449ced36  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_launch.cu
988ba613632eb0e2c7734a65391ba8cd  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_pipeline.cuh
7a965d934124fb9677dd26879f203efa  python/sglang/srt/layers/moe/muse_spark_wgs/packing.py
2118a816e1c272477e9a3ee8ed98bc4b  python/sglang/srt/layers/moe/muse_spark_wgs/runner.py
d031b0c311d91e30e8e5d70b779aaf01  python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py
fa7307bc8b1736f8d85c0fa2f2f862b6  python/sglang/srt/layers/muse_spark_fp4_moe.py
77916a47ff9c756764c498934d3eb1c8  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py
```
The three modified files keep their v12 md5s, unchanged. `stage2b_score.py`'s `BASE_MODIFIED` (a55ab7d5 bytes in the
image) is unchanged.

## 2. Where these identities are pinned (must change)

| file:line (v12) | pin | v2 value |
|---|---|---|
| `box/run_m0e.sh:343-344` | container CUDA sha256 `2db4a3d2…` ("not M0d's") | `2a541f34…` |
| `box/run_m0e.sh:345-351` | fresh-container build-cache glob `sgl_msfm_m0d_*` | `sgl_muse_wgs_moe_*`. The comment "must build both libraries itself (v2 scorer: 2 builds)" becomes 1 build |
| `box/run_m0e.sh:403` | `pkill -9 -f msfm_build_child` | `wgs_build_child` |
| `box/run_m0e.sh:203` | `patch_md5.txt` from `$M0E/patch.diff` | the v2 patch, whose md5 the scorer expects |
| `box/m0e_score.py:26-28` | `EXPECTED_PATCH_MD5` (pre-run `6afbe2f6`), `CUDA_SHA256`, `CUDA_SHA1_TAG` | `1f448599…` (the patch itself), `2a541f34…`, `2f21aa7a` |
| `box/m0e_score.py:37-39, 269-281` | `SEQUENCE`, `MAIN_DEFINES`, `FAMILIES` (old `-DOKC_*` strings), `expected_builds` (main + small), `expected_name` (adds `-DOKC_DQ7=1`, prefix `sgl_msfm_m0d`) | `SEQUENCE = [["main", 384], ["main", 384], ["main", 256]]`; `MAIN_DEFINES = []`; `FAMILIES = {"LUT": [], "PRMT": ["-DWGS_PRMT_SCALES=1"], "SC6": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]}`; `expected_builds` returns one list; `expected_name` with no DQ7 and prefix `sgl_muse_wgs_moe` (the CPU-test copy here has exactly these edits) |
| `box/stage2b_score.py:56` | `PATCH_MD5 = "6afbe2f6…"` | `1f448599…` |
| `manifest/tree_m0e.md5` | 14 v12 files | the list in §1 |
| `box/m0e_probe.py:35-36` (`PINS`) | `realprobe.py`, `gate_lib.py` | unchanged. But `realprobe.build_of` (`serving/m0_20261104_realprobe/box/realprobe.py:287-293`) matches `-DOKC_PRMTSC=1` / `-DOKC_SC6W=1` and would label every v2 build "LUT": use a local mapping on `-DWGS_PRMT_SCALES=1` / `-DWGS_SC6_SCALES=1` (`v12/box/m0e_probe.py:466, 479`) |
| `PINS_m0e.md5`, `MD5SUMS_m0e`, the prereg seal | every changed box file | regenerate and re-review |

## 3. Expected admission log lines (from the v2 source, `admission.py` / `selftest.py`)

**Fast path.** One line per admitted layer, format unchanged:
```
[fast-moe] experts@{offset}: fast path, prmt={0|1} sc6={0|1}, build {s}s, repack+verify {s}s, checks {s}s, {summary}
```
- `summary`, v12: `norm:{n}d empty:0 main:b{bias}/e{excess} small:b{bias}/e{excess}[ mixed:{stat}]`.
- `summary`, **v2: `norm:{n}d empty:0 main:b{bias}/e{excess}[ mixed:{stat}]`**. The `small:` token is gone, and so is its
  second set of 32 iso calls.
- `mixed:` appears on the first passing layer of each (device, build), as before. In v12 that was once per (device,
  build pair); with one build per family the count is the same.
- Example from the v12 warm stage (`01_warm/run/stage_warm.json`):
  `… norm:0d empty:0 main:b0.0014/e0.0002 small:b0.00064/e0.00012 mixed:0.0017`. In v2 the same layer would log
  `… norm:0d empty:0 main:b…/e… mixed:…`. CLAIMED: the main and mixed numbers are the same code on the same inputs.

**Per-rank summary.** Unchanged:
`[fast-moe] EP rank {r} of {n}: {N} experts layers prepared: {F} fast, {S} stock Marlin (reasons: {kind: count, …|none})`.

**Stock lines.** `[fast-moe] experts@{offset}: stock Marlin ({Exception}: {message})`:
- gone: `AdmissionRejected: small-build block bounds are not calibrated yet`, and every
  `AdmissionRejected: small build, local expert …`;
- changed: `AdmissionRejected: the mixed-route check failed earlier for this build pair` → **`… for this build`**
  (kind `mixed check failed earlier`, unchanged);
- unchanged: `AdmissionRejected: main build, local expert {e}: |bias| … (bound 0.13), excess … (bound 0.0027)`, and
  every precondition text (`_check_ep`, `_check_norm`, `_check_shapes`, `_check_serving_mode`).

**Self-test widths.**
- The empty-route check runs T40 only; T8 was its small-build launch.
- The block gate runs iso1024 as one runner call (384 + 384 + 256). The 32 separate 32-row calls were the small-build
  gate.
- The mixed check is unchanged: T784 = 384 + 384 + 16, all on the one build now.

## 4. Removed steps

- **Part A (calibration)** is removed with `SMALL_BLOCK_BOUNDS`:
  - the stage `10_part_a` (`v12/box/run_m0e.sh:368-379`, cap 240 s);
  - `m0e_probe.py part_a` (`stage_part_a`, `part_a_item`);
  - `m0e_score.py part-a` (`part_a()`), and its artifact `10_part_a/small_bounds.json` / `.sha256`;
  - the NOT SEPARABLE verdict, exit code 5: `m0e_score.py` `CODES` / `ORDER` and `final()`'s branch, `verdicts.py:10, 20`,
    and the `run_m0e.sh:16` comment.
- **Part B takes no bounds.**
  - Drop `--bounds` / `--bounds-sha256` (`run_m0e.sh:381`) and the "part A scorer exit" gate (`run_m0e.sh:380-384`).
  - `stage_part_b` sets no bound.
  - `20_part_b/run/stage_part_b.json` loses `small_bounds` and `bounds_sha256`.
  - The scorer drops their checks (`score_part_b` lines 538-543) and `final()`'s frozen-artifact checks.
- **Part A items.** `manifest/items.json` has 4 Part A items (L1.r0, L31.r3, L59.r2, L59.r6). Their layers 1, 31 and 59
  are used by no Part B item: 31 fetch entries, 3,623,921,664 B of the plan's 21,743,400,960 B (MEASURED from
  `v12/manifest/fetch_plan.json`). Two options:
  - drop them from `items.json` and `fetch_plan.json` (recommended; this also shortens the fetch);
  - reclassify them as held-out Part B items. That changes the planned item list, the PREREG's 20-item statement and
    its 13.9 % bound.
- **Finalizer.** Removed: `tools/finalize_bounds.py`, its PREREG section and the FINAL step. The scored bytes are the
  run's patch itself, with no post-run byte change. STAGES.md's "reviewed finalizer" exception no longer applies to
  this patch.
- **The warm-up gate-opening of the small build.** `stage_warm` opens and restores three gates (`v12/box/m0e_probe.py:398-424`);
  it now handles two, `MAIN_BLOCK_BOUNDS` and `MIXED_BOUND`. `bounds_before` / `bounds_after` / sealed lose the `small`
  key (`m0e_score.py:181, 422-426`), and `bounds_used` loses "small".

## 5. Records and fields that change (stage 3)

| record | field | v12 | v2 |
|---|---|---|---|
| `01_warm/run/stage_warm.json` | `built` | 2 cumulative times (67.7, 131.9 s, MEASURED) | **1** time. Schema `n=2` → `n=1` (`m0e_score.py:188`) |
| same | `bounds_before`, `bounds_after` | `{small: null, main, mixed}` | `{main, mixed}` |
| same | `throwaway.path`, `throwaway.clean` | as in Part B below | as in Part B below |
| `20_part_b/run/items/*.json` | `path.defines` | 2 lists | **1 list** (it may be empty for a LUT layer; SC6 layers give the two-flag list above). Schema `n=1` |
| same | `path.names` | 2 names | **1 name** |
| same | `path.sequence` | 32 × `["small", 32]` then `["main", 384], ["main", 384], ["main", 256]` | **`["main", 384], ["main", 384], ["main", 256]`**; choices `{"main"}` |
| same | `path.cuda_sha256` | `2db4a3d2…` | `2a541f34…` |
| same | `clean` | `{small: {bias[32], excess[32]}, main: {…}}` | **`{main: {…}}`**: `clean_schema` / `clean_problems` with `main` only; `score_part_b` bounds `{"main": MAIN_BOUNDS}` |
| same | `defects` | 10 records: 5 required defects × {main, small} | **5 records, build `main`**: `defects_schema(("main",))`, `defect_problems(…, ("main",))`, `item_schema` builds `("main",)` |
| same | `admission.log` | the summary token with `small:` | without it (§3) |
| same | `build` | via `realprobe.build_of` | via the local mapping (§2); values unchanged (`SC6` / `PRMT` / `LUT`) |
| same | `mixed`, `hook`, `memory`, `phases`, envelope | | unchanged in shape. `mixed` runs T784 on one build; `phases` minimum counts unchanged (admission still calls `verify_banks` and `_reference`) |
| `20_part_b/run/stage_part_b.json` | `small_bounds`, `bounds_sha256` | present | **absent** |
| `10_part_a/**` | everything | present | **absent** |
| `summary.json` / `SUMMARY.md` | `part_a`; the "Small-build bounds (Part A)" line | present | **absent** |

**Unchanged:** the required defects (`REQUIRED`), `MAIN_BOUNDS`, `MIXED_BOUND`, `MUTANTS`, `NATIVES`, `BUFFERS`,
`HOOK_WIDTHS` and the per-item PASS rules on the main build.

## 6. Stage 2b (tiny model, judge image)

- **Log lines: unchanged.** The v2 source still produces exactly (MEASURED by reading `_check_ep` and `_record`):
  - `[fast-moe] experts@0: stock Marlin (AdmissionRejected: 32 global experts: the self-test needs experts outside the rank)`
    (`LAYER_LINE`, `v12/box/stage2b_score.py:73`);
  - `[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)`
    (`SUMMARY_LINE`, :74).

  The refusal happens in `check_layer`, before any build, so tiny triggers no JIT in v12 or v2. Stock arms still print
  no `[fast-moe]` line.
- **Patched-file inventory.**
  - `stage2b_arm.py` and `stage2b_score.py` read `manifest/tree_m0e.md5`: replace it with §1's list.
  - The overlay must hold those 14 files with those bytes. In the image, the 3 modified files keep a55ab7d5's bytes and
    the 11 new ones stay absent: the same counts as v12, now with `csrc/wgs_common.cuh` and `csrc/wgs_pipeline.cuh` in
    place of `csrc/wgs_prologue.cuh` and `csrc/wgs_pipelines.cuh`.
  - `PATCH_MD5` in `stage2b_score.py` is the v2 patch md5.
  - `make_overlay_m0e.py` needs no code change; it copies the tree.

## 7. Before queueing (CLAIMED checklist)

1. Regenerate the box packet from v12 with every change above. Rerun its own CPU suites: `fixtures_scorer.py`,
   `mutation_scorers.py`, `test_stage2b_arm.py` and the dry run. Seal it and review it.
2. `serving/tools/STAGES.md`: v2 is new bytes, so stages 1-4 run again (stage 1 here: `check_patch.py` CLEAN, applies to
   a55ab7d5, CPU tests: see `REPORT.md`).
3. Expected stage-3 runtime:
   - about 64 s less build time per cold process (the second build, MEASURED in v12);
   - no Part A stage (up to 240 s cap) and, if the Part A items are dropped, 3.6 GB less fetch;
   - per item, the 32 small-build iso calls fewer.
