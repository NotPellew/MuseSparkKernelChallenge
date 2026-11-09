# Companion test PR for the Muse Spark WGS patch v4 (8c74d628)

Written 2026-11-09 (`date -u` 09:25 UTC) by the implementation sub-agent (Opus 5.5) for T3. It replaces
`../m0e_reshape_20261109_v3_companion/` (not edited) for patch v4 (`../m0e_reshape_20261109_v4/patch.diff`, md5
`8c74d628c594bf6cc44854312005b360`).

**Why a v4 companion:**
- the eight test files (the PR content) pin no patch bytes and are byte-identical to v3's (MEASURED, `cmp`);
- but `tools/assemble_tree.sh` pins the patch md5 and path. Per T3's rule, that makes a v4 companion.

**Changed against v3, identity only:**
- `tools/assemble_tree.sh`: the v4 patch path and md5;
- the patch name in `tools/run_pytest_local.py`'s docstring and in `GPU_RUN.md`;
- this README.

What the PR contains, the coverage, the mapping to Sol's item 1 and the behaviour the tests pin are as described in
`../m0e_reshape_20261109_v3_companion/README.md`. SGLang's conventions are in `CONVENTIONS.md`, and the GPU command in
`GPU_RUN.md`.

## Evidence on v4 (MEASURED, CPU only, `CUDA_VISIBLE_DEVICES` empty, dev-job session `20261109T091443-m0e-v4-companion-fae76faf173b`)

**The tree** (`tools/assemble_tree.sh`): a55ab7d5 with patch v4 applied, a55ab7d5's CI code and configs, the 2,332
upstream registered files, plus the 8 companion files.

**Pinned CI collection** (`evidence/ci_collect.json`, verdict PASS):
- `collect_tests(sanity_check=True)` over 2,340 files: no error, 2,857 registrations;
- `run_suite.py` puts all seven CPU files in `base-a-test-cpu` (824 files) and the GPU file in kernel-unit partition 0;
- all three registry hooks return rc 0;
- the five old v2 drafts are still rejected.

**Real pytest** (9.2.0, Python 3.14.4, torch 2.15.0):
- 213 cases collected;
- **72 passed, 141 skipped** (GPU), rc 0;
- run as CI's fork worker runs a file, each of the 8 files exits rc 0 (`evidence/as_ci.log`).

**Planted-defect control** (`evidence/planted_defects.json`): **12 / 12 defects caught**, including the two
restored-self-test defects.

**Lint:** ruff 0.16.8 `format --check` and the pinned rule selection are clean, and so is the isort approximation
(`evidence/ruff.log`).

## Unverified

As for v3:
- the GPU test has never run;
- the CPU runs used local stand-ins for the 16 sglang modules outside the tree;
- ruff 0.16.8 instead of 0.15.1, and isort, codespell and a full pre-commit run were not run;
- `est_time` and the GPU runtime are CLAIMED.
