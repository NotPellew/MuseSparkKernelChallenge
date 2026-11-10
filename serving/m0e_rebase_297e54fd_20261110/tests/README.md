# CPU tests for the patch rebased onto SGLang 297e54fd

Copies of `../../m0e_reshape_20261109_v4/tests/` (and of its CPU-test copies `box/m0e_probe.py`, `box/m0e_score.py`,
`box/strict_schema.py`), adapted by `../tools/adapt_tests.py`. Every edit is marked `REBASE-297`.

Run: build the tree, then the three suites (logs in `../evidence/tests/`):
```bash
SGL_REPO=<git repo with commit 297e54fd> bash serving/m0e_rebase_297e54fd_20261110/tests/make_tree.sh <empty dir>
bash serving/m0e_rebase_297e54fd_20261110/tools/run_tests_rebase.sh <that dir> <log dir>
```
`make_tree.sh` archives the whole 297e54fd commit and applies the patch with `git apply --whitespace=error-all` after
`--check`. It refuses a patch that touches any file other than the 3 base files and the 11 package files.

The runner uses `.venv-judge` by default: torch 2.14.1+cu130 (git 5c488690) and triton 3.8.0, the same versions as the new
judge image (`../REPORT.md`, section 3). v4 used `.venv` (torch 2.11, triton 3.6).

## What changed against v4's tests

| file | edit | why |
|---|---|---|
| `fixtures_cpu.py` | stub packages `sglang.kernels.ops.moe` and `sglang.srt.layers.muse_spark`; the norm stub is now `sglang.srt.layers.muse_spark.muse_spark_layers` | 297e54fd moved stock's finalize and `muse_spark_layers.py` |
| `fixtures_cpu.py` | `TRITON_INTERPRET=1` at the top | stock's finalize on 297e54fd takes its Triton kernel at every width when it gets slot ids (stock Marlin always passes them). The norm known answer therefore runs that kernel, in triton's CPU interpreter |
| `fixtures_cpu.py` E0 (**new**) | counts the finalize kernel's launches during E1: exactly one, grid (6,) | proves E1 ran stock's Triton kernel and no torch path |
| `fixtures_cpu.py` E1 | label only: "(Triton kernel, as stock Marlin runs it)", was "(FP32 torch path)" | same check, same expectation |
| `fixtures_cpu.py` K | the hook is read from `layers/muse_spark/muse_spark_nvfp4_moe.py` | moved base file |
| `fixtures_cpu.py` J9, J-static | the patch path is this dir's `patch.diff` | identity |
| `fixtures_cpu.py` J10 | `wgs_api.h` added to the derivation-notice list | the one-line follow-up v4's `REPORT.md` names; it carries the notice since v4 |
| `fixtures_cpu.py` J12 (**new**) | the package names no attribute or module 297e54fd removed or moved (`expert_tp`, `muse_spark_v12`, the old module paths) | the regression that would otherwise keep every layer on stock (`../REPORT.md`, section 2) |
| `dryrun_probe_cpu.py`, `schema_vs_dryrun.py`, `prove_device_code.py` | usage line only | identity |
| `box/m0e_score.py` | `EXPECTED_PATCH_MD5` = the rebased patch | identity (`CUDA_SHA256`, `CUDA_SHA1_TAG` unchanged: the CUDA text is unchanged) |

No v4 expectation changed. All 91 v4 fixtures run and pass; with E0 and J12 there are 93
(`../evidence/tests/fixtures_v4_vs_rebase.txt`).

**Negative control** (`../evidence/tests/negative_unported_package_fixtures.log`): v4's unported `admission.py` and
`selftest.py` on the 297e54fd tree fail. J12 names `expert_tp`, `muse_spark_v12` and `layers.muse_spark_layers`, and the
norm known answer raises `ModuleNotFoundError` (exit 1).
