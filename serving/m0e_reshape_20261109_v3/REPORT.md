# Patch v3: report

Written 2026-11-09 (`date -u` 09:10 UTC) by the implementation sub-agent (Opus 5.5) for T3. It applies:
- Opus's FIX FIRST review of 1f448599 (`../m0e_reshape_20261109_v2/REVIEW_final_opus.md`):
  - item 1, by Yannic's decision (2026-11-09, about 01:5x UTC);
  - item 2, by T3;
- its two text notes, M4 (naming) and N4 (width heuristics).

Base: `../m0e_reshape_20261109_v2/patch.diff` (1f448599), not edited; v2's MD5SUMS still verify. MEASURED = run here;
CLAIMED = inference.

## Result

| | v2 (1f448599) | **v3 `patch.diff`** |
|---|---|---|
| md5 | `1f44859940ceed1bb555e70858339aac` | **`cc8c9b820aedbd78ac27927826dec95f`** |
| sha256 | `367d4c34…ace2` | `7216d5154047819a9faaf09be08c4a917d2a2f1937bb0cb78ff8a4507c083196` |
| size | 155,107 B | **156,344 B** (38.2 % of 409,600) |
| added lines | +2,869 | +2,889 |
| `check_patch.py` | CLEAN | **CLEAN** (`evidence/check_patch.log`, `.json`): self-test PASS; 14 files; longest line 367 / 400 |
| applies to a55ab7d5 | yes | **yes**: `git apply --whitespace=error-all` on a full `git archive a55ab7d5`. All 16 tree files equal the edited tree, the 14 patched files and the 2 unpatched base files |
| assembled CUDA | sha256 `2a541f34…`, tag `2f21aa7a` | sha256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`: v2 plus two comment lines |
| files changed against v2 | | 4: `selftest.py`, `runner.py`, `__init__.py`, `csrc/wgs_pipeline.cuh` (comments only) |

## What changed, and why

### Item 1: the self-test's decode-width launches are restored (`selftest.py`)

| v3 (patch line P:n, tree `selftest.py:n`) | restored from b40bb0c6 (`serving/m0e_final_20261108/patch.diff` P:n, tree `selftest.py:n`) | difference |
|---|---|---|
| `_EMPTY_TOKENS = (8, 40)` (P:2535, `:38`) | P:4419, `:40` | the comment only: "a decode-width launch and a wider one" (was "one small-build and one main-build launch") |
| `_check_empty_routes` docstring "(one launch per width)" (P:2622, `:125`) | P:4508, `:129` "(one launch per build)" | wording |
| `_check_blocks` (P:2635-2667, `:138-170`) | P:4521-4550, `:142-171` | see below |

**Unchanged from b40bb0c6 in `_check_blocks`:**
- the same `_isolation` inputs and FP64 reference;
- `rows = _ISO_TOKENS // runner.LOCAL_EXPERTS`;
- the same 32 `runner.run` calls of `x[i : i + rows]`, concatenated;
- then the one `runner.run` over all 1,024 rows;
- the same `block_stats(…, blocks=32)`, worst-expert choice, admit rule and order of judgment (the one call first,
  then the 32-row calls).

**What differs:**
- **Bounds:** both runs are judged by `MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)`. This is Yannic's decision; b40bb0c6
  judged the 32-row calls by `SMALL_BLOCK_BOUNDS = (0.0641, 0.00269)`. No new constant, bound or calibration.
- **Build:** both runs go through the one build. In b40bb0c6 the 32-row calls went to the small build.
- **Names:**
  - the summary tokens `main:` / `small:` become `t1024:` / `t32:`;
  - the rejection prefix `{main|small} build, local expert` becomes `iso1024 in {one call|32-row calls}, local expert`;
  - the local variables `main` / `small` become `t1024` / `t32`.
- **Comments:**
  - the docstring now states that the 32-row calls split stream-K units into three or more shares, as decode widths do
    (Opus's split model, CLAIMED);
  - the bounds comment says the same bounds apply to both runs.

The exact diff against b40bb0c6's function is in this report's evidence (`evidence/check_blocks_vs_b40bb0c6.diff`).

**No new bound or calibration was needed, so nothing stopped for a question.**

Expected margins, CLAIMED from Opus's measurement of v12's real-weight Part B (same arithmetic, other build):
- clean max |bias| 0.0351 (0.27 of the bound);
- clean max excess 2.39e-4 (0.09);
- all 100 planted defects at least 3.58x outside.

Stage 3 on these bytes will be the first real-weight run of these calls on the one build.

### Item 2: `runner.py` carries the Apache-2.0 §4(b) derivation notice

```
# Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0), kernels/muse_moe_w4a16.py: the
# scratch setup and the chunk loop. See __init__.py for the retained NOTICE and the list of changes.
```
These are `packing.py`'s two lines, adapted to `runner.py`'s source: upstream's `_make_scratch` and `kernel_fn`
(Opus §2).

**Consequential fix in `__init__.py`.** The change list's last bullet said the self-test gate for 4..32-token chunks was
removed. After item 1 that is false, so the bullet now reads "One build for every token count (no per-batch-size
builds)", Opus's suggested wording.

**Open, for T3:** `csrc/wgs_api.h` is the one-statement declaration of `wgs_launch.cu`'s entry point. Its parameter
list matches upstream's `okc_run` prototype. It carries no notice, Opus's audit did not flag it, and this brief scoped
item 2 to `runner.py`, so I did not change it. Under the conservative-reading rule, T3 may want the same two lines
there. The fixture J10 lists the seven files that do carry the notice.

### Item 3: the text notes

- **M4, naming:**
  - **Renamed** (only names): the admission summary token `main:`, which became `t1024:`, and the "main build" rejection
    prefix.
    - The token is purely cosmetic. Nothing reads it (MEASURED, by grep over every `.py` and `.sh` outside
      `serving/sglang`): the v12 and v2 scorers keep only `admission.outcome` and up to four raw log lines
      (`m0e_score.py:151-153`), and stage 2b matches only the stock precondition lines.
    - The only hits are results JSON files that recorded old logs.
  - **Kept**, because something reads them:
    - `MAIN_BLOCK_BOUNDS`: `box/m0e_probe.py` reads and sets it in the warm stage (`v12/box/m0e_probe.py:388, 411`);
    - the LUT extension tag `main` in `build.extension_name`: `m0e_score.expected_name` recomputes it
      (`v12/box/m0e_score.py:278`).
  - Nothing else in the package said "main" or "small" (MEASURED, by grep).
- **N4, the width heuristics: one comment line each in `csrc/wgs_pipeline.cuh`.**
  - Above the cost tables: "Basis: upstream's fitted values (kernels/muse_moe_w4a16.py @ 34352903), copied unchanged;
    not refitted for serving."
    - Checked against the local upstream copy: `cand_keell_orig.py:1927-1930` has the same 16 values, "fit on per-CTA
      phase times at bs 96..256, t_fit2.py".
  - Above the `p.M <= 64` pacing: "Basis: upstream's weight-ring pacing (…, its experiments E371 / E372), unchanged."
    - Checked against upstream `:5, 2062-2063`.

**One more byte change, made after the first test run.** Fixture J3 forbids the word "judge" (challenge jargon). My
first wording said "judge" / "judged" twice, so I reworded it to "apply to" / "checked against". The test is unchanged.
md5 `4c35553c…` was never final; all results below are on `cc8c9b82`.

## SASS identity (MEASURED)

- **Toolchain:** the same pipeline as v2 (`tools/sass_build.py`, `tools/sass_compare.py`):
  - nvcc 13.0.88, sm_90a, `-cubin`;
  - torch 2.14.1's flag list and load_inline's CUDA file;
  - cuobjdump 13.4.
- **Runs:** 3 nvcc runs, rc 0, one at a time; MemAvailable ≥ 16.0 GiB before each (`evidence/sass/receipts.jsonl`).
- **Comparison:** against v2's retained SASS (dev-job `20261109T001829-…/artifacts/sass_v2/`), with **no normalisation
  at all** (no name map).

| build | instructions | REG / STACK / SHARED / CONSTANT[0] | vs v2 | SASS sha256 (16 hex) |
|---|---|---|---|---|
| LUT | 31,928 | 96 / 8 / 1024 / 808 | **IDENTICAL** | `3e1520150242f8a4` |
| PRMT | 29,872 | 96 / 0 / 1024 / 808 | **IDENTICAL** | `77364cdbd372168a` |
| SC6 | 30,208 | 96 / 0 / 1024 / 808 | **IDENTICAL** | `40113cf94aa91e04` |

- **The same hashes as v2.** v2 recorded these as identical to v1 and, after mapping the two old kernel names, to the
  original b40bb0c6 `moe_fused<false>` / `<true>` (v2 `REPORT.md`).
- **Inputs.** The compiled `.cu` inputs differ from v2's by exactly the two added comment lines.
  - `g++ -E -P` token streams under each format's defines are identical for v2 and v3: LUT 7,584 tokens, PRMT 7,568,
    SC6 7,625.
  - The C++ declaration source (`cpp_source()`) is byte-identical.
- **Timing of the build.** The SASS was built from the edited tree before the "judge" rewording, which touched only
  `selftest.py`. The csrc bytes are unchanged since (MEASURED: `cmp`; the csrc md5s match `evidence/tree_m0e.md5`).
- Records: `evidence/sass/cmp_v3_vs_v2.json`, `*.res`, `manifest.json`. Raw SASS: dev-job artifacts `sass_v3/`.
- **Caveat (as in v2):** device-only `-cubin` with a header shim, not the judge image's full build.

## CPU tests (MEASURED, dev-job session `20261109T084537-m0e-v3-selftest-restore-ef816b1edcb5`, `-I -B`, CUDA hidden)

On a tree made from `patch.diff` by `tests/make_tree.sh` (`tools/run_tests_v3.sh`, logs in `evidence/tests/`):

| suite | v2 | v3 |
|---|---|---|
| `tests/fixtures_cpu.py` | 89/89 | **91/91** (2 new: J10, J11). The mixed-route margins are unchanged to the last digit |
| `tests/dryrun_probe_cpu.py` | DRYRUN OK: defects 5/5, mixed True | **DRYRUN OK: path problems none, defects 10/10 caught, mixed True, selftest True** (296 s). Its main-run records (clean statistics, the 5 main defect records, the mixed record, the 384 / 384 / 256 launches) equal v2's value for value |
| `tests/schema_vs_dryrun.py` | 8/8 | **8/8** |
| companion CPU tests | 43/43 under a stand-in runner | **72 passed, 141 GPU cases skipped, under real pytest** (`../m0e_reshape_20261109_v3_companion/`) |

**Changed expectations** (each with its reason in `tests/README.md`):
1. the path sequence is 32 × `["main", 32]`, then main 384 / 384 / 256 (v2: only the latter): the restored 32-row
   calls, in b40bb0c6's order;
2. the clean records are `{t32, main}` (v2: `{main}`), and there are **10 defect records** instead of 5: the 5 required
   defects on both iso1024 runs, all judged by `MAIN_BLOCK_BOUNDS`;
3. `defects_schema(("main", "t32"))` in the schema test;
4. **new dry-run section**: the real `run_selftest` on the stand-in kernel.
   - It makes exactly 37 launches: T8, T40, 32 × 32, 384, 384, 256.
   - Its summary is `norm:0d empty:0 t1024:b0.00064/e9.7e-05 t32:b0.00064/e9.7e-05`.
   - A defect in one expert's 32-row call only is rejected: "iso1024 in 32-row calls, local expert 5: |bias| 2.84 (bound
     0.13), excess 0.00999 (bound 0.0027)".
   - A nonzero T8 empty-route output is rejected: "T8 without local routes did not return exact zeros".
5. **new fixtures:** J10, the derivation notices including `runner.py`, and J11, the restored launches in the source;
6. identity pins: the patch path, `EXPECTED_PATCH_MD5`, `CUDA_SHA256`, `CUDA_SHA1_TAG`.

**Gap closed by the dry run.** In v2 the dry run reached the self-test's order only through the probe's own copy of it.
The new section runs the patch's `run_selftest` itself, so the restored code is exercised directly.

## For the box job

`BOXJOB_HANDOFF.md` covers:
- the v3 identities and `manifest/tree_m0e.md5`;
- the pins to change;
- the expected admission log lines (`t1024:` / `t32:`, the restored T8 line);
- the stage-3 records, which go back to two block records per item, both judged by `MAIN_BOUNDS`.

Stage 2b's log lines are unchanged.

## Unverified

- **Not run:** GPU execution, stages 2-4, the soak. The restored 32-row calls on the one build have no real-weight run
  yet; stage 3 on these bytes is that run.
- **Toolchain:** the same local-compile caveat as v2. pre-commit was not run on the patch.
- **`wgs_api.h` notice:** an open question for T3 (above).
