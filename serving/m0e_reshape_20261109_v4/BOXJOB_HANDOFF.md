# Box-job handoff for patch v4

Written 2026-11-09 by the implementation sub-agent (Opus 5.5) for the box-job builder. It replaces
`../m0e_reshape_20261109_v3/BOXJOB_HANDOFF.md` (and v2's) for the bytes in `./patch.diff`. It lists what a re-pinned stage 2b +
stage 3 job must change relative to the v12 packet (`serving/m0e_20261105_v12/`, run `h200/results/m0e_20261108T210612Z/`).
Line refs `v12/box/X:n` are to that packet. MEASURED = computed here from the v3 tree (CPU only, plus local nvcc for
SASS); CLAIMED = expected, not run.

**What v4 changes against v3 (cc8c9b82):** only a derivation notice in `csrc/wgs_api.h`, above the line the build strips
at. Nothing compiled changes: the CUDA text, the C++ text, the extension names and the whole `load_inline` call are
identical to v3's (`REPORT.md`). Every identity below except the patch and `wgs_api.h`'s md5 is v3's.

**What v3 changed against v2 (1f448599), and v4 keeps:**
- the self-test's T8 empty-route launch and its 32 iso1024 calls of 32 rows are back, on the one build, judged by
  `MAIN_BLOCK_BOUNDS`;
- `runner.py` carries the derivation notice;
- three comment lines and one change-list line.

The kernel SASS is unchanged (`REPORT.md`).

**Not done here:**
- no box file was adapted for a box run;
- `box/m0e_probe.py` and `box/m0e_score.py` in this packet are CPU-test copies, adapted only where the dry run and the
  schema test reach them (marked `RESHAPE-V2` / `RESHAPE-V3`).

## 1. Identities (MEASURED)

| item | v12 (stage 3 of 2026-11-08) | v2 (1f448599) | **v4** (v3 identical except the patch) |
|---|---|---|---|
| patch | md5 `6afbe2f6…` (pre-run; finalized to b40bb0c6) | md5 `1f44859940ceed1bb555e70858339aac`, 155,107 B | **`serving/m0e_reshape_20261109_v4/patch.diff`, md5 `8c74d628c594bf6cc44854312005b360`, 156,623 B**, sha256 `c50d52cc14a45f87e28ca948c088f8136808250d13f01252ad8983bdc52b339b`. These are the scored bytes, with no finalizer. (v3: `cc8c9b82…`, 156,344 B) |
| assembled CUDA sha256 (`build.cuda_source()`) | `2db4a3d2…` | `2a541f34…` | **`b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`** (as v3: v2 plus two comment lines) |
| sha1 tag in extension names | `43628f2d` | `2f21aa7a` | **`738f2613`** |
| builds per scale family | 2 (main, small) | 1 | 1 |
| define tuples | `-DOKC_*` lists | SC6 `("-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1")`, PRMT `("-DWGS_PRMT_SCALES=1",)`, LUT `()` | unchanged from v2 |
| extension names | `sgl_msfm_m0d_43628f2d_…` | `sgl_muse_wgs_moe_2f21aa7a_…` | **SC6 `sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_wgs_sc6_scales1_sm90a`; PRMT `sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_sm90a`; LUT `sgl_muse_wgs_moe_738f2613_main_sm90a`** |
| entry point, build child, `FastMoe`, `kernel_defines` | v12 names | `wgs_moe_forward`, `WGS_BUILT` / `wgs_build_child`, `.ext` and 5 weight slots, one define tuple | unchanged from v2 |
| `selftest` | `MAIN_BLOCK_BOUNDS`; `SMALL_BLOCK_BOUNDS` (Part A + finalizer) for the 32-row calls; `_EMPTY_TOKENS = (8, 40)` | `MAIN_BLOCK_BOUNDS` for one iso1024 call only; `_EMPTY_TOKENS = (40,)` | **`MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)` for both iso1024 runs (32 calls of 32 rows, and one call); `_EMPTY_TOKENS = (8, 40)`; no `SMALL_BLOCK_BOUNDS`**. `MIXED_BOUND = 2**-4` unchanged |

### `manifest/tree_m0e.md5` for v4

The 14 patched files from the v4 tree (`evidence/tree_m0e.md5`). Against v3, one md5 changes: `csrc/wgs_api.h`
(the notice). Against v2, five: also `__init__.py`, `runner.py`, `selftest.py` and `csrc/wgs_pipeline.cuh`.
```
7c0748ba1670eb1bac49d96e9e6021fc  python/sglang/srt/environ.py
7b0757bd8bc8ec1df30eec140fcf188a  python/sglang/srt/layers/moe/muse_spark_wgs/admission.py
e72270485d871cae4fd9553b52a39668  python/sglang/srt/layers/moe/muse_spark_wgs/build.py
691f40c170eaedd7cc0b4ad221c18e0a  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_api.h
dfd08945b30a2a9941ad990104e472a9  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_common.cuh
c8ac755385d5bf3dadb8431a18459796  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_kernel.cuh
8bba14c507e281301b7789f1449ced36  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_launch.cu
93fb58ddaebc216ed98c0371bfafe4ec  python/sglang/srt/layers/moe/muse_spark_wgs/csrc/wgs_pipeline.cuh
79eaaff6ef8228a44409a633b6a272d1  python/sglang/srt/layers/moe/muse_spark_wgs/__init__.py
7a965d934124fb9677dd26879f203efa  python/sglang/srt/layers/moe/muse_spark_wgs/packing.py
a3afe1fd627a7f91c81ba2ac79f03378  python/sglang/srt/layers/moe/muse_spark_wgs/runner.py
0fc70ac40c2775c4d763999bb9be5600  python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py
fa7307bc8b1736f8d85c0fa2f2f862b6  python/sglang/srt/layers/muse_spark_fp4_moe.py
77916a47ff9c756764c498934d3eb1c8  python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py
```
The three modified base files keep their v12 md5s. `stage2b_score.py`'s `BASE_MODIFIED` (the a55ab7d5 bytes in the
image) is unchanged.

## 2. Where these identities are pinned (must change)

| file:line (v12) | pin | v3 value |
|---|---|---|
| `box/run_m0e.sh:343-344` | container CUDA sha256 | `b3a158ce…` |
| `box/run_m0e.sh:345-351` | fresh-container build-cache glob `sgl_msfm_m0d_*` | `sgl_muse_wgs_moe_*`. The comment "must build both libraries itself" becomes 1 build |
| `box/run_m0e.sh:403` | `pkill -9 -f msfm_build_child` | `wgs_build_child` |
| `box/run_m0e.sh:203` | `patch_md5.txt` from `$M0E/patch.diff` | the v4 patch |
| `box/m0e_score.py:26-28` | `EXPECTED_PATCH_MD5`, `CUDA_SHA256`, `CUDA_SHA1_TAG` | `8c74d628…`, `b3a158ce…`, `738f2613` |
| `box/m0e_score.py:37` | `SEQUENCE` | **`[["main", 32]] * 32 + [["main", 384], ["main", 384], ["main", 256]]`**. This is v12's order again, with the 32-row calls on the one build. The CPU-test copy here labels every launch `main`, the label of the one extension |
| `box/m0e_score.py:38-39, 269-281` | `MAIN_DEFINES`, `FAMILIES`, `expected_builds`, `expected_name` | as in v2: `MAIN_DEFINES = []`; `FAMILIES = {"LUT": [], "PRMT": ["-DWGS_PRMT_SCALES=1"], "SC6": ["-DWGS_PRMT_SCALES=1", "-DWGS_SC6_SCALES=1"]}`; one define list; prefix `sgl_muse_wgs_moe`, no DQ7. `expected_name` keeps the LUT tag `main`, which `build.extension_name` still produces (§3) |
| `box/stage2b_score.py:56` | `PATCH_MD5` | `8c74d628…` |
| `manifest/tree_m0e.md5` | 14 files | the list in §1 |
| `box/m0e_probe.py:35-36` (`PINS`) | `realprobe.py`, `gate_lib.py` | unchanged. Use v2's local mapping for `build_of` (`-DWGS_PRMT_SCALES=1` / `-DWGS_SC6_SCALES=1`); `realprobe.build_of` knows only the old defines |
| `PINS_m0e.md5`, `MD5SUMS_m0e`, the prereg seal | every changed box file | regenerate and re-review |

## 3. Expected admission log lines (from the v4 source; unchanged from v3)

**Fast path.** One line per admitted layer, format unchanged:
```
[fast-moe] experts@{offset}: fast path, prmt={0|1} sc6={0|1}, build {s}s, repack+verify {s}s, checks {s}s, {summary}
```
- v12: `norm:{n}d empty:0 main:b{bias}/e{excess} small:b{bias}/e{excess}[ mixed:{stat}]`
- v2: `norm:{n}d empty:0 main:b{bias}/e{excess}[ mixed:{stat}]`
- **v3: `norm:{n}d empty:0 t1024:b{bias}/e{excess} t32:b{bias}/e{excess}[ mixed:{stat}]`**
  - `t1024` is iso1024 in one runner call; it was `main` in v12 and v2.
  - `t32` is iso1024 in 32 runner calls of 32 rows; it was `small` in v12.
  - The tokens were renamed because nothing reads them (MEASURED, by grep): the v12 and v2 scorers keep only
    `admission.outcome` and up to 4 raw log lines (`m0e_score.py:151-153`), and stage 2b matches only the stock lines
    below.
- `mixed:` appears on the first passing layer of each (device, build), as in v2.

**Per-rank summary.** Unchanged:
`[fast-moe] EP rank {r} of {n}: {N} experts layers prepared: {F} fast, {S} stock Marlin (reasons: {kind: count, …|none})`.

**Stock lines.** `[fast-moe] experts@{offset}: stock Marlin ({Exception}: {message})`:
- **v3 block-gate texts:**
  - `AdmissionRejected: iso1024 in one call, local expert {e}: |bias| … (bound 0.13), excess … (bound 0.0027)`;
  - `AdmissionRejected: iso1024 in 32-row calls, local expert {e}: |bias| … (bound 0.13), excess … (bound 0.0027)`.
  - These replace v2's `main build, local expert …`, and v12's `main build …` / `small build …`. The kind stays `check`.
- **back from v12:** `AdmissionRejected: T8 without local routes did not return exact zeros`, next to the T40 one.
- **unchanged from v2:** `… the mixed-route check failed earlier for this build`, and every precondition text.

**Self-test widths (v3).**
- Empty-route check: T8, then T40.
- Block gate: iso1024 as 32 runner calls of 32 rows (each one launch of 32 tokens), then as one runner call (384 + 384 +
  256). This is b40bb0c6's order; both runs are judged by `MAIN_BLOCK_BOUNDS`.
- Mixed check: unchanged, T784 = 384 + 384 + 16.

**Names kept (MEASURED readers):**
- `selftest.MAIN_BLOCK_BOUNDS`: `box/m0e_probe.py` reads it and sets it in the warm stage (`v12/box/m0e_probe.py:388, 411`).
- The LUT extension tag `main` from `build.extension_name`: `m0e_score.expected_name` recomputes it (`v12/box/m0e_score.py:278`).

## 4. Removed steps (unchanged from v2, CLAIMED)

- **Part A (calibration)** is still removed. The restored 32-row calls are judged by `MAIN_BLOCK_BOUNDS` (Yannic's
  decision), not by a Part A bound. So there is no `10_part_a` stage and no `small_bounds.json`. The NOT SEPARABLE
  verdict (exit code 5) is gone, and Part B takes no `--bounds` (v2 handoff §4).
- **Part A items:** drop them, or reclassify them (v2 handoff §4, unchanged).
- **Finalizer:** removed. The scored bytes are this patch.
- **Warm stage:** it opens and restores two gates, `MAIN_BLOCK_BOUNDS` and `MIXED_BOUND`. With the main bounds opened,
  both iso1024 runs are open, so no third gate is needed.

## 5. Records and fields that change (stage 3)

Opus's note N2 applies: **two block records per item, both judged by `MAIN_BOUNDS`.**

| record | field | v12 | v3 |
|---|---|---|---|
| `01_warm/run/stage_warm.json` | `built` | 2 cumulative times | 1 (schema `n=1`) |
| same | `bounds_before`, `bounds_after` | `{small: null, main, mixed}` | `{main, mixed}` |
| `20_part_b/run/items/*.json` | `path.defines` / `path.names` | 2 lists / 2 names | 1 / 1 |
| same | `path.sequence` | 32 × `["small", 32]`, then main 384 / 384 / 256 | **32 × `["main", 32]`, then `["main", 384], ["main", 384], ["main", 256]`**; choices `{"main"}` |
| same | `path.cuda_sha256` | `2db4a3d2…` | `b3a158ce…` |
| same | `clean` | `{small, main}`, `small` judged by the Part A bounds | **two records, both judged by `MAIN_BOUNDS`**. The CPU-test copy names the 32-row record `t32` (`{t32, main}`). Keeping v12's key `small` also works, if the scorer judges it by `MAIN_BOUNDS` (`score_part_b`'s `clean_problems(…, {"main": MAIN_BOUNDS, "small": MAIN_BOUNDS})`, `m0e_score.py:556`) |
| same | `defects` | 10 records, 5 × {main, small}; `small` judged by the Part A bounds (`m0e_score.py:580-584`) | **10 records, 5 × {main, t32}** (or `small`), both judged by `MAIN_BOUNDS`. `defects_schema` / `defect_problems` / `item_schema` take the two keys |
| same | `admission.log` | `main:` and `small:` tokens | `t1024:` and `t32:` (§3) |
| `20_part_b/run/stage_part_b.json` | `small_bounds`, `bounds_sha256` | present | absent |
| `10_part_a/**`; `summary.json` / `SUMMARY.md` Part A lines | present | absent |

**Expected margins (CLAIMED: the same arithmetic, from v12's real-weight Part B, as measured by Opus in
`REVIEW_final_opus.md`):**
- On the 20 items, the 32-row calls gave a clean max |bias| of 0.0351 (0.27 of 0.130) and a clean max excess of
  2.39e-4 (0.09 of 2.70e-3).
- All 100 planted defects fell outside, the weakest at 3.58x.
- Those numbers come from v12's small build. The one build has the same arithmetic (Opus §1, M0d's numerics).
  **Stage 3 on v3 is the first real-weight run of these calls on the one build.**

**Unchanged:** `REQUIRED`, `MAIN_BOUNDS`, `MIXED_BOUND`, `MUTANTS`, `NATIVES`, `BUFFERS`, `HOOK_WIDTHS`, and the
per-item PASS rules.

## 6. Stage 2b (tiny model, judge image)

- **Log lines: unchanged.** The tiny layers are refused in `check_layer` (`32 global experts: the self-test needs
  experts outside the rank`) before any self-test launch. So the restored launches do not reach stage 2b.
  - `LAYER_LINE` (`v12/box/stage2b_score.py:73`) and `SUMMARY_LINE` (`:74`) hold as in v2.
- **Patched-file inventory:**
  - `manifest/tree_m0e.md5` takes §1's list;
  - `PATCH_MD5` is `8c74d628…`;
  - the overlay holds those 14 files;
  - `make_overlay_m0e.py` is unchanged.

## 7. Before queueing (CLAIMED checklist)

1. Regenerate the box packet from v12 with every change above. Rerun its own CPU suites (`fixtures_scorer.py`,
   `mutation_scorers.py`, `test_stage2b_arm.py`, the dry run), then seal and review it.
2. `serving/tools/STAGES.md`: v4 is new bytes, so stages 1-4 run again. Stage 1 here: `check_patch.py` CLEAN, applies
   to a55ab7d5, CPU tests (`REPORT.md`).
3. Expected stage-3 runtime against v2:
   - per item, the 32 iso calls of 32 rows and one T8 launch more (as in v12);
   - no Part A and no second build per process, as in v2.
