# Adapted copies of the v12 CPU tests (for the reshaped patch)

These are copies of `serving/m0e_20261105_v12/tests/` and of the files they load from `box/`, `tools/` and
`manifest/`. v12 itself is unchanged. Every edit is marked `RESHAPE` in the source and listed here. No expected result
was changed. Where a mechanism was removed, the check now asserts its replacement, as listed.

| file | copied from v12 | adaptation |
|---|---|---|
| `tests/fixtures_cpu.py` | `tests/fixtures_cpu.py` | J1-J9 read `serving/m0e_reshape_20261109/patch.diff`. G1: the down bank is weight slot 2 (5-slot launcher ABI; was 3). J4: the four modification-notice lines reworded for jargon are expected in their new form (explicit old → new map, all four required); every other retained M0d license, NOTICE and attribution line is still required verbatim, and J4b (contiguous upstream NOTICE) is unchanged |
| `tests/dryrun_probe_cpu.py` | `tests/dryrun_probe_cpu.py` | the stand-in extension exports `wgs_moe_forward` and reads slots 1 / 3 / 4 (was `okc_run`, 2 / 5 / 7); its name has no `-DOKC_DQ7=1`; the reference uses `fast.w13_global_scale` / `w2_global_scale` / `norm_weight` |
| `tests/schema_vs_dryrun.py` | same | docstring path only |
| `tests/test_finalizer.py` | same | its input is the reshaped patch with `SMALL_BLOCK_BOUNDS` set back to `None` (`prerun_patch`, built with the finalizer's own `blob_id` / `new_file_text`). T6 asserts that the finalizer leaves the assembled CUDA unchanged and bound to the reshaped CUDA sha256, instead of re-running the M0d text proof, which cannot apply to a reshaped source; the SASS proof replaces it (`../REPORT.md` §4) |
| `tests/fixtures_scorer.py` | same | the fabricated path record uses the reshaped CUDA sha256, define tuples and extension names |
| `tests/prove_device_code.py` | same, unchanged | kept only because `fixtures_cpu.py` imports its M0d helpers (`m0d_module_text`, `load_by_path`). Its own `main()` compares against M0d's CUDA text and is **not** a proof for the reshaped patch: the SASS comparison is |
| `tests/make_tree.sh` | same | default patch path |
| `box/m0e_score.py` | `box/m0e_score.py` | `CUDA_SHA256`, `CUDA_SHA1_TAG`, `EXPECTED_PATCH_MD5` (the reshaped pre-run patch, `eb99f6f7…`); `MAIN_DEFINES` / `FAMILIES` / `expected_builds` / `expected_name` use the new define strings and prefix, with no `-DOKC_DQ7=1` and no constant tail |
| `box/m0e_probe.py` | `box/m0e_probe.py` | `CountingExt.wgs_moe_forward`; `reference()` uses the named accessors; a local `_build_of` for the new defines (the pinned `realprobe.build_of` knows only the old ones; that path runs on the box only and is **not** exercised by these CPU tests) |
| `box/strict_schema.py`, `manifest/items.json`, `manifest/fetch_plan.json` | same | verbatim (the scorer loads them) |
| `tools/finalize_bounds.py` | `tools/finalize_bounds.py` | `CUDA_SHA256` = the reshaped source |

**Not adapted:** the rest of the v12 box packet (stage 2b arm, launcher, operator, idle guard). A box run of the
reshaped patch needs those adapted and reviewed first: extension names, define tuples, the CUDA sha256 and the
pre-run patch md5 all changed.

Run: `tools/run_adapted_tests.sh <tree>` (from the repo root; `tools/run_baseline_tests.sh` for the unmodified v12 run
on the pre-reshape tree). Results: `../evidence/tests/`.
