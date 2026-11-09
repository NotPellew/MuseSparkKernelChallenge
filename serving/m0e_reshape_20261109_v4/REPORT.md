# Patch v4: report

Written 2026-11-09 (`date -u` 09:25 UTC) by the implementation sub-agent (Opus 5.5) for T3. v4 is v3
(`../m0e_reshape_20261109_v3/`, md5 `cc8c9b82…`, not edited) plus one header change.

**Why:** T3 decided (the team's public-code rule, conservative reading) that `csrc/wgs_api.h` gets the
Apache-2.0 §4(b) derivation notice like the other csrc files. MEASURED = run here; CLAIMED = inference.

## Result

| | v3 | **v4 `patch.diff`** |
|---|---|---|
| md5 | `cc8c9b820aedbd78ac27927826dec95f` | **`8c74d628c594bf6cc44854312005b360`** |
| sha256 | `7216d515…3196` | `c50d52cc14a45f87e28ca948c088f8136808250d13f01252ad8983bdc52b339b` |
| size | 156,344 B | **156,623 B** (38.2 % of 409,600) |
| added lines | +2,889 | +2,892 (the three notice lines) |
| `check_patch.py` | CLEAN | **CLEAN** (`evidence/check_patch.log`, `.json`): 14 files; longest line 367 / 400 |
| applies to a55ab7d5 | yes | **yes**: `git apply --whitespace=error-all` (`--check`, then the apply) on a full `git archive a55ab7d5`. All 16 tree files equal the edited tree |
| difference from v3 | | only these three lines in `csrc/wgs_api.h`, above its `// clang-format off` line (MEASURED: the two patches differ in nothing else apart from `index` / `@@` lines) |

```
// Declaration of the WGS extension's entry point (wgs_launch.cu) for torch's load_inline.
// Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0): the okc_run prototype in
// kernels/muse_moe_w4a16.py @ 34352903, renamed wgs_moe_forward; see srt/layers/moe/muse_spark_wgs/__init__.py
// for the retained NOTICE and the list of changes.
// clang-format off
```

- **The wording** follows the other csrc files ("Derived from … (Apache-2.0); see srt/layers/moe/muse_spark_wgs/__init__.py
  for the retained NOTICE and the list of changes").
- **It names the prototype it mirrors:** upstream's `okc_run` in `kernels/muse_moe_w4a16.py` @ 34352903. The
  parameter lists are identical (local copy `problems/moe_w4a16/pubbase_20261102/keell/cand_keell_orig.py:3008-3009`).
- **`okc_run` is not a forbidden token** for `check_patch.py`. The patch already names upstream `okc` repositories in
  its attribution lines.

## The compiled input is unchanged (MEASURED)

**Why the notice cannot reach the compiler:**
- `build.py:51-57` (`_strip_header`) keeps only the text after the single `// clang-format off` line of each part.
- `wgs_api.h` is the C++ part (`_CPP_PART`, `cpp_source()`, `build.py:31, 68-69`). It is not one of `_CUDA_PARTS`.

**What I compared** (`tools/prove_compiled_input.py`, `evidence/compiled_input_v3_vs_v4.json` / `.log`): each tree's own
`build.py`, run on the v3 tree and on the v4 tree as applied to a55ab7d5.

| item | v3 | v4 |
|---|---|---|
| CUDA text sha256 (`cuda_source()`, what the extension name hashes) | `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9` | **identical** |
| extension-name tag | `738f2613` | **identical** |
| C++ text sha256 (`cpp_source()`, the stripped `wgs_api.h`) | `a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740` | **identical** |
| extension names: LUT `sgl_muse_wgs_moe_738f2613_main_sm90a`, PRMT `…_wgs_prmt_scales1_sm90a`, SC6 `…_wgs_prmt_scales1_wgs_sc6_scales1_sm90a` | | **identical** |
| the whole `load_inline` call per format (name, cpp_sources, cuda_sources, functions, extra_cuda_cflags), hashed | | **identical** for LUT, PRMT and SC6 |
| `g++ -E -P` token streams, CUDA text (LUT 7,584, PRMT 7,568, SC6 7,625 tokens) and C++ text (19 tokens) | | **identical**, g++ rc 0 |

- The raw v4 `wgs_api.h` contains the notice. The stripped `cpp_source()` does not.

**Why the SASS proof carries over.** v3's SASS comparison (`../m0e_reshape_20261109_v3/REPORT.md`) compiled exactly
this CUDA text, sha256 `b3a158ce…`, with these define tuples and flags. It found LUT / PRMT / SC6 IDENTICAL to v2,
with no normalisation (31,928 / 29,872 / 30,208 instructions).
- nvcc receives byte-identical input in v4. The C++ text, which carries no device code, is byte-identical too.
- So no SASS re-run was needed, and none was made.
- The same local-compile caveat as v3 applies: device-only `-cubin`, with a header shim.

## CPU tests (MEASURED, dev-job session `20261109T091221-m0e-v4-api-notice-2ee1988b8a2a`, `-I -B`, CUDA hidden)

On a tree made from `patch.diff` by `tests/make_tree.sh` (`tools/run_tests_v4.sh`, logs in `evidence/tests/`):

| suite | v3 | v4 |
|---|---|---|
| `tests/fixtures_cpu.py` | 91/91 | **91/91** (see below) |
| `tests/dryrun_probe_cpu.py` | DRYRUN OK, 10/10 defects, mixed True, selftest True | **the same**. Every record equals v3's (path, clean, defects, mixed, selftest apart from its seconds) |
| `tests/schema_vs_dryrun.py` | 8/8 | **8/8** |

Fixture details on v4:
- J3: the forbidden-word scan;
- J5: one header-end line in every csrc file, `wgs_api.h` included;
- J9: `check_patch` on the 156,623-byte patch;
- J10: the derivation notices.

Derivation notices (MEASURED, `evidence/derivation_notices.txt`): all eight upstream-derived files carry the notice
once. These are `build.py`, `packing.py`, `runner.py` and the five csrc files, now including `wgs_api.h`.
- J10's file list still names only the seven files from v3 (and its comment says `wgs_api.h` has no notice), because
  this task allowed md5 pins only. J10 passes as is. Adding `wgs_api.h` to its list is a one-line follow-up when a test
  edit is allowed.

**Edits to the test copies: identity pins only.**

| file | pin | v3 → v4 |
|---|---|---|
| `box/m0e_score.py:29` | `EXPECTED_PATCH_MD5` | `cc8c9b82…` → `8c74d628c594bf6cc44854312005b360` (`CUDA_SHA256` and `CUDA_SHA1_TAG` unchanged: the CUDA text is unchanged) |
| `tests/fixtures_cpu.py:680` | the patch the J checks read | `serving/m0e_reshape_20261109_v3/patch.diff` → `…_v4/patch.diff` |
| `tests/make_tree.sh:6` | the default patch | v3 → v4 path |
| `tools/run_tests_v4.sh` (was `run_tests_v3.sh`) | the packet path `P` | v3 → v4 |
| usage lines in `fixtures_cpu.py`, `make_tree.sh`, `dryrun_probe_cpu.py`, `schema_vs_dryrun.py`, `prove_device_code.py` | path text only | v3 → v4 |

No expectation changed.

## Box job

`BOXJOB_HANDOFF.md`: the v4 patch md5 / size / sha256, `wgs_api.h`'s md5 in `manifest/tree_m0e.md5`, and
`EXPECTED_PATCH_MD5` / `PATCH_MD5` `8c74d628…`. All other identities, pins, log lines and records are v3's.

## Companion

The test files pin no patch bytes. But the companion's `tools/assemble_tree.sh` pins the patch md5 and path. So, per
T3's rule, `../m0e_reshape_20261109_v4_companion/` replaces v3's. Its eight test files are byte-identical to v3's;
only the tool pins and the docs naming them changed (its `README.md` lists the results).

## Unverified

As in v3: no GPU execution, stages 2-4 or soak; the local-compile caveat; pre-commit not run on the patch.
