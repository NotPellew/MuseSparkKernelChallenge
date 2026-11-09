# CPU tests for patch v4

v4 note: these are the v3 test copies with identity pins only. The patch path is `m0e_reshape_20261109_v4`, and
`EXPECTED_PATCH_MD5` is `8c74d628…` (`../REPORT.md`, "Edits to the test copies"). The runner is
`../tools/run_tests_v4.sh`, and the companion is `../../m0e_reshape_20261109_v4_companion/`. The table below
describes the v2 → v3 expectation changes, which v4 keeps unchanged.

## From v3

These are copies of `../../m0e_reshape_20261109_v2/tests/` and of its CPU-test copies of `box/m0e_probe.py` and
`box/m0e_score.py`, adapted to v3. Every v3 edit is marked `RESHAPE-V3`. Run them with
`../tools/run_tests_v3.sh <tree> <log dir>`, where `<tree>` comes from `make_tree.sh` of `../patch.diff`. Results are in
`../evidence/tests/`.

The companion tests (SGLang `test/registered/` files) moved to `../../m0e_reshape_20261109_v3_companion/`. They now run
under real pytest there, in place of v2's stand-in runner.

## Changed expectations (v2 → v3)

| test | v2 | v3 | reason |
|---|---|---|---|
| `dryrun_probe_cpu.py`, through `box/m0e_score.py` `SEQUENCE` | `["main", 384], ["main", 384], ["main", 256]` | 32 × `["main", 32]`, then `["main", 384], ["main", 384], ["main", 256]` | the restored 32-row iso1024 calls run first, as in b40bb0c6's `_check_blocks`. They now run on the one build, whose probe label is `main` |
| `dryrun_probe_cpu.py`, `box/m0e_probe.py` `run_build` / `path_record` | one run, key `main` | two runs in production order: `t32` (32 calls of 32 rows), then `main` (one call) | as above; the restored run's key is `t32`, like its admission log token |
| `dryrun_probe_cpu.py` defects | 5 records, `("main",)` | **10 records**: the 5 required defects × `("main", "t32")` | both iso1024 runs are planted and must be caught |
| `dryrun_probe_cpu.py` bounds | `{"main": MAIN_BLOCK_BOUNDS}` | `{"main": MAIN_BLOCK_BOUNDS, "t32": MAIN_BLOCK_BOUNDS}` | Yannic's decision: the restored calls are judged by the existing main bounds, with no new calibration |
| `dryrun_probe_cpu.py` **new section `selftest`** | (none) | the real `selftest.run_selftest` on the stand-in kernel. It must make exactly 37 launches in this order: T8 and T40 empty routes, 32 × 32, then 384 / 384 / 256. Its summary must carry `t1024:` and `t32:`. A defect only in one expert's 32-row call must be rejected as "iso1024 in 32-row calls, local expert 5". A nonzero T8 empty-route output must be rejected | it checks the restored code itself, not only the probe's copy of its order |
| `schema_vs_dryrun.py` | `defects_schema(("main",))` | `defects_schema(("main", "t32"))` | ten records. The D2 mutations (record 0's dose, record 4's row) are unchanged |
| `fixtures_cpu.py` **J10** (new) | (none) | each upstream-derived file carries the derivation notice: `build.py`, `packing.py`, `runner.py` and the four kernel csrc files | Opus item 2. `csrc/wgs_api.h` is excluded; see `../REPORT.md` |
| `fixtures_cpu.py` **J11** (new) | (none) | `_EMPTY_TOKENS = (8, 40)` and the 32-row iso1024 calls are in `selftest.py` | the restored self-test launches |
| `box/m0e_score.py` `clean_schema` | keys `small`, `main` (left over from v12) | keys `t32`, `main` | the two clean iso1024 records. The dry run does not reach this code |

**Unchanged:**
- The other 89 fixtures. J3's forbidden-word scan made the patch avoid the word "judged"; nothing in the test changed.
- The mixed-route record and its four mutants.
- The 5 required defects and their statistics.
- `MAIN_BLOCK_BOUNDS` and `MIXED_BOUND`.

**Identity edits** (not expectations):
- the patch path (`m0e_reshape_20261109_v3`);
- `EXPECTED_PATCH_MD5` `cc8c9b82…`, `CUDA_SHA256` `b3a158ce…`, `CUDA_SHA1_TAG` `738f2613`;
- `prove_device_code.py` is copied unchanged apart from its usage line. The fixtures import it as a helper.
