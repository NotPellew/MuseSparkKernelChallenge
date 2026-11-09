# Re-check of patch v4 against the FIX FIRST findings on 1f448599 (Opus 5.5)

- Written 2026-11-09, `date -u` 09:35 UTC. I am the reviewer who wrote `../m0e_reshape_20261109_v2/REVIEW_final_opus.md`;
  this is a narrow re-check of its findings. I did not read `REVIEW_recheck_sol.md`.
- Target: `serving/m0e_reshape_20261109_v4/patch.diff`, md5 `8c74d628c594bf6cc44854312005b360`, 156,623 B. I checked
  both at the start and again before writing (MEASURED, `md5sum`, `wc -c`).
- Method:
  - CPU only, in dev-job session `20261109T092854-opus-reshape-v4-recheck-13fc51760a7c`.
  - I built four applied trees from `git archive a55ab7d5`: b40bb0c6, v2 (1f448599), v3 (cc8c9b82) and v4. Then I
    diffed them, ran my own scripts, and read the builder's retained records.
  - Scripts and outputs are in that session's `artifacts/` (`scripts/split_sim_v4.py`, `split_sim_v4.txt`,
    `scripts/compiled_input.py`, `compiled_input.txt`, `ci/compiled_input.json`, `v2_v4.diff`, `check_patch_v4.json`).
- `P:n` = line n of the v4 `patch.diff`. MEASURED = I ran, counted or read it here. CLAIMED = reasoning, or a figure from
  a record that I did not re-derive.

## Verdict

SUBMIT-READY

- From my side, these exact bytes need no further change. Both blocking items of my 1f448599 review are closed.
- The v2 → v4 diff changes behaviour only where item 1 asked for it. Everything else is comments, a changelog bullet,
  log-token and message renames, and the two derivation notices.
- The device code is unchanged:
  - the compiled CUDA text of v4 equals v3's byte for byte;
  - v3's text differs from v2's only by two comment lines;
  - v2 and v3 have byte-identical SASS dumps.
- The mechanical rules are clean, and the patch applies to a55ab7d5.
- This verdict does not replace stages 2b, 3 and 4 on these bytes, the soak rule, the second-vendor review, or Yannic's
  separate OK. Stage 3 will be the first real-weight run of the restored 32-row calls on the one build.

## 1. Item 1 (restored decode-width self-test launches): closed

**The restored code (MEASURED, `diff -u` of b40bb0c6's and v4's `selftest.py`):**
- `_EMPTY_TOKENS = (8, 40)` (P:2538). This is b40bb0c6's tuple; only the comment changed.
- `_check_blocks` (P:2638-2670) is b40bb0c6's function apart from names and bounds:
  - the same `_isolation(_ISO_TOKENS, …, _ISO_SEED)` inputs and the one FP64 `_reference`;
  - the same `rows = _ISO_TOKENS // runner.LOCAL_EXPERTS` and the 32 `runner.run` calls of `x[i : i + rows]`,
    concatenated (P:2644-2652);
  - then the one `runner.run` over all 1,024 rows (P:2653);
  - the same `block_stats(…, blocks=32)`, worst-expert choice, admit rule and order of judgment (one call first, then
    the 32-row calls).
- **Bounds:**
  - Both runs are judged by `bounds = MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)` (P:2527, P:2654).
  - b40bb0c6 judged the 32-row calls by `SMALL_BLOCK_BOUNDS = (0.0641, 0.00269)`. So the t32 bias bound is now 2.0x
    looser and the excess bound is the same. This was Yannic's decision; no new constant was added.
- **Names:** `main` / `small` became `t1024` / `t32`. The rejection prefix `{name} build` became `iso1024 in {one call |
  32-row calls}` (P:2666).
- **Order:** the call order is b40bb0c6's: T8 empty, T40 empty, 32 × 32 rows, then 384 / 384 / 256 (MEASURED by reading,
  P:2624-2670).
- **Nothing else changed in `selftest.py`** between v2 and v4: the v2 → v4 diff is exactly the tuple, two docstrings, the
  bounds comment and `_check_blocks` (MEASURED, `v2_v4.diff`). The other b40bb0c6 → v4 differences are the v1 / v2 steps
  I reviewed before (`SMALL_BLOCK_BOUNDS` and its `None` guard removed, `fast.weights[2/5/7]` renamed to named fields).

**The split simulation, re-run (MEASURED on my CPU port; CLAIMED that the port matches the device arithmetic):**
- The device code the port mirrors is unchanged in v4:
  - `route` jobs: `wgs_common.cuh` (P:723 onward);
  - `wgs_cost`, `wgs_prefix`, `wgs_stage_at`, `wgs_range`, unit costs 80 / 70: `wgs_pipeline.cuh`;
  - grid = SM count (`runner.py`, 132 on H200).
- I re-read those functions in the v4 tree. `wgs_split`'s reordering of a CTA's range does not change which shares a
  unit has.

| launch (v4 self-test order) | units with ≥ 3 shares, phase A / phase B (max middle shares) |
|---|---|
| empty T8, empty T40 | no jobs |
| **t32: each of the 32 calls (one expert, 32 tokens; all 32 identical)** | **32 / 16 (3 / 7)** |
| t1024: 384, 384, 256 | 0 / 0 |
| mixed 784: 384, 384, 16 | 0 / 0 |
| serving EP8, uniform top-8, T = 1 / 2 / 3 / 4 | in 62-76 % / 69-97 % of launches; max 3 / 7 |
| serving T = 8 (c = 1 decode) | in 4 % / 58 % of launches; max 1 / 3 |
| serving T ≥ 32 | 0 / 0 |

- So the restored calls run the ≥ 3-share merge on every expert, in both phases, up to the largest middle-share count
  that decode reaches (3 in phase A, 7 in phase B).
- **The merge is a single code path for every width** (MEASURED by reading `wgs_flush`, the `>= 3 shares` branch):
  - the ≥ 3-share branch loops over `ntt` at run time, and is not a template on the n-tile count;
  - so the 32-row calls (4 n-tiles) and decode (1 n-tile) run the same marked-slot `det_add` sum and the same
    re-zeroing;
  - the per-segment code `wgs_seg<PB, NTT>` is a template, and only its 4-n-tile instance is exercised at load. This is
    exactly b40bb0c6's coverage (note N2).
- The 32-row calls run before the one call, on the same scratch. A slot left un-zeroed by the ≥ 3-share path would
  therefore also corrupt the t1024 run, which is judged right after (CLAIMED).

**The real-weight margins the restored gate inherits (MEASURED, my re-derivation from v12 stage 3 Part B,
`h200/results/m0e_20261108T210612Z/raw_results/20_part_b/run/items/*.json`, 20 items, the old small-build 32-row calls,
judged by `MAIN_BLOCK_BOUNDS`):**
- clean max |bias| 0.0351 (0.270 of the bound), clean max excess 2.39e-4 (0.088);
- all 100 / 100 planted defects lie outside the bounds, the weakest at 3.58x (Q-expert, L17.r0).
- These carry over only because the arithmetic is identical (CLAIMED, from M0d's records, see my v2 review §1). Stage 3
  on v4 measures it directly.

**CPU evidence for the restored control flow (CLAIMED: the builder's logs, read by me):**
- `evidence/tests/`: `fixtures_cpu` 91/91, `DRYRUN OK … defects 10/10 caught, mixed True, selftest True`, schema 8/8,
  all rc 0.
- The dry run's new section calls the tree's own `run_selftest` through a counting stand-in kernel:
  - 37 launches in the order above;
  - summary `norm:0d empty:0 t1024:b0.00064/e9.7e-05 t32:b0.00064/e9.7e-05`;
  - a defect only in expert 5's 32-row call is rejected as "iso1024 in 32-row calls, local expert 5";
  - a nonzero T8 empty-route output is rejected.
- I read that section (`tests/dryrun_probe_cpu.py:74-130`); it tests what it claims. The stand-in kernel has no stream-K,
  so this proves the control flow and the judgment, not the merge arithmetic.
- **I did not re-run the CPU suites.** The machine had 4.6-6.6 GiB available with swap full (7 GiB used, ≤ 50 MB free),
  and the suites run under 10-12 GiB caps. Given the 10-28 freeze, I did not risk it.

## 2. Item 2 (derivation notices): closed

**All eight upstream-derived files carry exactly one notice (MEASURED, `grep -c 'Derived from'` per file):**

| file | notice | patch line |
|---|---|---|
| `build.py` | "Derived from … (Apache-2.0); see __init__.py …" | P:514 |
| `csrc/wgs_api.h` | **new**: names upstream's `okc_run` prototype in `kernels/muse_moe_w4a16.py` @ 34352903, "renamed wgs_moe_forward" | P:715-717 |
| `csrc/wgs_common.cuh` | as before | P:730 |
| `csrc/wgs_kernel.cuh` | as before | P:1005 |
| `csrc/wgs_launch.cu` | as before | P:1180 |
| `csrc/wgs_pipeline.cuh` | as before | P:1262 |
| `packing.py` | as before | P:1971 |
| `runner.py` | **new**: "…, kernels/muse_moe_w4a16.py: the scratch setup and the chunk loop. See __init__.py …" | P:2334-2335 |

- **Accuracy (MEASURED):**
  - upstream's `okc_run` (`cand_keell_orig.py:3008-3009`) has exactly `wgs_moe_forward`'s nine parameters;
  - `runner.py`'s notice names what my review identified (`_make_scratch`, the chunk loop of `kernel_fn`).
- **The notices never reach the compiler (MEASURED):**
  - `build._strip_header` keeps only the text after the one `// clang-format off` line;
  - in v4, `cpp_source()` hashes to `a768b442…`, the same as v2 and v3, and contains no notice text.
- **The other files are original (MEASURED):** I counted the lines of 30 or more characters that appear verbatim in
  upstream.
  - `admission.py` 0 of 189; `selftest.py` 2 of 204, both generic torch idioms (`torch.Generator(…).manual_seed(seed)`
    and the `randn` input line).
  - By comparison: `wgs_pipeline.cuh` 283 of 464; `runner.py` 1 of 60 (adapted structure, now noticed).
- **The NOTICE is retained:** the 33-line upstream NOTICE (`pubbase_20261102/keell/NOTICE`, md5 `96e8655d…`) appears
  verbatim and contiguously in `__init__.py` from tree line 32 (P:52-84) (MEASURED). The upstream file's own attribution
  lines follow it, unchanged.
- **The change list:** its last bullet is now "One build for every token count (no per-batch-size builds)" (P:50). After
  item 1 that is true, and it no longer claims a removed self-test gate.

## 3. The v2 → v4 diff as a whole (MEASURED, `diff -ru` of the applied trees, 134 lines)

Six files differ. Everything else, including `admission.py`, `environ.py` and both hook files, is byte-identical to v2.
`environ.py` and the hook files are also byte-identical to b40bb0c6.

| file | change | behaviour |
|---|---|---|
| `selftest.py` | `_EMPTY_TOKENS` (8, 40); `_check_blocks` restored; two docstrings; the bounds comment | **item 1 only** |
| `runner.py` | two comment lines before the module docstring | none (the docstring stays the docstring) |
| `__init__.py` | one changelog bullet | none |
| `csrc/wgs_api.h` | three notice lines above `// clang-format off` | none (stripped before compile) |
| `csrc/wgs_pipeline.cuh` | two `// Basis:` comment lines (P:1321, P:1485) | none in device code. The CUDA text hash changes, so the extension tag changes `2f21aa7a` → `738f2613`: a different JIT cache name, nothing else |

**Admission log tokens `t1024:` / `t32:` (MEASURED by grep and reading):**
- Format: `f"{name}:b{…:.2g}/e{…:.2g}"`, joined by spaces (P:2669-2670), the same as b40bb0c6's `main:` / `small:`.
- Admission puts the summary only into its `logger.info` line.
- No gate reads it:
  - the box scorer keeps only `admission.outcome` and up to four raw log lines (`box/m0e_score.py:156-157`, used at
    435 and 554);
  - stage 2b matches the stock precondition lines (CLAIMED from the builder);
  - the only other parsers are the dry run and the companion test `test_selftest_launches.py:82`, both updated to the
    new tokens.
- The `MAIN_BLOCK_BOUNDS` name and the LUT extension tag `main` are kept, because `box/m0e_probe.py` and
  `m0e_score.expected_name` read them. That is the right call.

## 4. Compiled input and SASS identity: credible

**v4 = v3, compiled input (MEASURED, my `compiled_input.py`):**
- It loads each tree's own `build.py` (torch stubbed) and hashes `cuda_source()`, `cpp_source()`, the extension names
  and `_cuda_cflags` for LUT / PRMT / SC6.
- v3 and v4: CUDA text sha256 `b3a158cece92cfef…` and tag `738f2613` in both. The C++ text, all three extension names
  and the cflags are identical. The `g++ -E -P` token streams are identical for all three builds and for the C++ text.
- v2 → v3: the CUDA text differs; the token streams under all three define sets are identical. So the difference is
  comments only, as claimed.
- v4's `cuda_source()` sits verbatim in each of v3's nvcc input files (`sass_v3/*_main.cu`, plus the 69-byte
  `load_inline` prefix).

**v3 SASS = v2 SASS (MEASURED on the builder's retained dumps):**
- `cmp` of `sass_v2/*_main.sass` (session `20261109T001829-…`) against `sass_v3/*_main.sass` (session
  `20261109T084537-…`): **byte-identical** for LUT, PRMT and SC6, at 31,928 / 29,872 / 30,208 instruction lines.
- The cubins differ, as expected with `-lineinfo` and the shifted line numbers.
- `cmp_v3_vs_v2.json` reports SASS_IDENTICAL with an empty name map. The three nvcc receipts have rc 0 and
  MemAvailable ≥ 16.0 GiB beforehand.

**Back to b40bb0c6 (CLAIMED, unchanged from my v2 review):**
- The v2 = v1 main build = b40bb0c6 main build chain rests on:
  - the builder's 49 nvcc runs;
  - a two-name map;
  - my preprocessor identity check for v1 → v2.
- **Caveats (unchanged):**
  - device-only `-cubin` with a header shim, local nvcc 13.0.88, not the image's full `load_inline` build;
  - host-side `TORCH_CHECK` line-number strings shift with the added comments, which is harmless and outside the SASS.

## 5. Rules on these bytes (MEASURED)

- **`check_patch.py`:** its `--selftest` passes. `--json` on v4 reports:
  - ok, no violations, no warnings;
  - 156,623 / 409,600 B; 14 files, all under `python/sglang/`, none under `srt/model_loader/`;
  - +2,892 / −0 lines; longest added line 367 characters.
  - The forbidden-word list equals the organizers' `serving_api.json` snapshot of 2026-11-05. I could not re-read the
    live rules (no network); the local snapshot is the newest copy.
- **The new text adds no load-level or workload wording.** "okc_run" (P:715) is upstream's function name, not one of the
  forbidden tokens, and sits next to the upstream URLs the NOTICE already carries.
- **It applies to a55ab7d5:** `git apply --check --whitespace=error-all`, then the apply, on a full `git archive a55ab7d5`.
  The resulting `python/sglang/srt` equals my tree (`diff -rq` clean).
- **Precision, model preservation, routing, BF16 boundaries and portability** are unchanged from v2, because the device
  code and `admission.py` are unchanged. The restored launches add load-time work only (32 extra launches per layer and
  rank; b40bb0c6's stage 3 recorded 0.5-4.1 s of admission per item with the same launches, MEASURED over its 20 Part B items).
- **Packet integrity:** `md5sum -c MD5SUMS` gives all OK. `box/m0e_score.py:29-31` pins `8c74d628…`, `b3a158ce…` and
  `738f2613`, which match my measurements.

## Notes (non-blocking, ranked)

- **N1: agreement at c = 1 / 4 is still the largest open risk (unchanged).** Stage 4 covers c = 16 only. The restored
  gate checks the decode-width merge against the FP64 reference at load, not against stock's outputs.
- **N2: load-time coverage of ≥ 3 shares is at 4 n-tiles only.**
  - The merge code is shared across widths (§1). The templated per-segment code, `wgs_seg<PB, 1>`, is not exercised
    with middle shares at load, although T = 1..8 decode uses it.
  - b40bb0c6 had the same gap, and the add-on widths check covered T = 1-3 on synthetic weights.
  - If Yannic wants it closed later, the stage-3 job could add a report-only T = 1 / T = 8 row per item against the FP64
    reference. That needs no patch change.
- **N3: the t32 bias bound is 2.0x looser than b40bb0c6's.** On the 20 real-weight items it still catches every planted
  defect, at 3.58x or more, with the clean maximum at 0.27 of the bound. Stage 3 should report the t32 clean and defect
  margins separately from t1024, so that this decision rests on one-build data.
- **N4: provenance of the cost tables for the PR text.** Upstream's own comment says the values were fitted on bs
  96..256 and then chosen by a tuner on its batch sizes ("tuner combo_m798 … bs32 / bs128 / bs256",
  `cand_keell_orig.py:1927-1929`). The patch comment (P:1321) is accurate ("upstream's fitted values … not refitted").
  The PR description should state the tuner step too, because a maintainer will ask whether the values were tuned to
  any load level.
- **N5: test-side stale text, not in the patch.** Fixture J10 still lists seven files, and its comment says `wgs_api.h`
  has no notice. Fix it on the next allowed test edit.
- **N6: style, not rules.** The `_check_blocks` docstring line P:2640 is 124 characters, and 117 added lines exceed
  120 characters. pre-commit has not been run (my earlier M9).
- **N7: small accuracy nits kept from my v2 review.**
  - P:21 names the upstream repo but not the file.
  - The verbatim NOTICE line "Each kernel file keeps the original attribution lines" (P:55) is upstream's statement; in
    this package those lines live in `__init__.py`.

## What I did not verify

- No GPU, VM, okc or network runs; no CUDA compile of my own. SASS identity rests on the builder's dumps, which I
  compared byte for byte, and on my token-stream checks.
- I did not re-run the CPU suites, because of memory pressure (§1). Their results are CLAIMED from the builder's logs.
- The split simulation is a CPU port; it has not been checked against a GPU trace. The serving rows assume uniform
  routing on one rank.
- Stages 2b, 3 and 4 and the soak have not run on these bytes.
