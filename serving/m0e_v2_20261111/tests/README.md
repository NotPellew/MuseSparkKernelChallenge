# CPU tests for the v2 patch (host-side changes only, base SGLang 297e54fd)

Copies of `../../m0e_rebase_297e54fd_20261110/tests/` (and of its CPU-test box copies `box/m0e_probe.py`,
`box/m0e_score.py`, `box/strict_schema.py`). Every v2 edit is marked `V2`.

Run every offline test of stage 1 in one command, from a private copy of the repo paths the tests read
(never in place):
```bash
SGL_REPO=<git repo with commit 297e54fd> LINT_BIN=<bin dir of ruff 0.15.1, isort 7.0.0, codespell 2.4.1, clang-format 20.1.7> \
  bash serving/m0e_v2_20261111/tools/run_tests_v2.sh <empty work dir> <empty log dir>
```
Its 13 suites are listed at the top of `../tools/run_tests_v2.sh`. A suite passes only with exit 0 and its pass line in
its log; the runner exits 0 only if all 13 pass. The negative controls are `../tools/negative_controls_v2.sh` (each must
fail). Both trees are built from full git archives of 297e54fd: the v2 tree from `../patch.diff`, the reference tree from
79ee7d9d (`../../m0e_rebase_297e54fd_20261110/patch.diff`).

## What changed against the rebase packet's tests

| file | edit | why |
|---|---|---|
| `fixtures_cpu.py` | `--patch` (default `../patch.diff`) for the J static checks | the negative control runs the fixtures on the 79ee7d9d tree with its own patch |
| `fixtures_cpu.py` J4, J4b (**superseded**), J4d (**new**) | J4 now checks that the NOTICE items that pertain to this code are kept verbatim (project and copyright lines, the vjeux and alygg77 sentences, which are also the upstream MoE source's header lines 17-18; both upstream files md5-pinned). J4b checks that no notice of code the package lacks is left, and that the code those notices cover is absent (no `ctypes`, `cuCtx`, `_bind_context`, cuBLAS in any package file; the dropped items name no part of the upstream MoE source). J4d checks the license reference and the statement of changes, in at most 20 lines | change C3 (Yannic 2026-11-11, Opus C3): the attribution block is shortened to what Apache-2.0 section 4 requires. The old J4 (every M0d NOTICE line retained) and J4b (the full upstream NOTICE contiguous) asserted the opposite on purpose |
| `fixtures_cpu.py` K2 | a fourth case: ROCm (`torch.version.hip` set) with capability (9, 0): updates and restore stay allowed; a refusing restore is now a FAIL line, not a crash | change C2 |
| `fixtures_cpu.py` K3 (**superseded**) | was: restore refuses whenever the fast path may run, on any layer (also a fresh one). Now: restore refuses with the patch's message on layers that carry the update refusal (fast and fallen back), and runs stock's restore on a layer without one or with a lifted one | change C1 (Sol's audit C, Opus M6): stock-only layers keep stock's update behaviour |
| `fixtures_cpu.py` U1-U6, U4b (**new**) | online weight updates through the tree's real hook, its real admission (`check_layer` runs for real with faked SM90 device facts; its sub-checks return the simulated model's structural verdict; build, self-test and watchdog stubs fail per layer) and SGLang's real update guard (`weight_updater.py`) | change C1: stock-only (U1), mixed (U2) and all-fast (U3) layer sets; rank uniformity over 7 eligible and 5 ineligible rank kinds (U4); the known residual (U4b); the EP-local global-scale check does not lift (U5); the message (U6) |
| `fixtures_cpu.py` R1, R2 (**new**) | ROCm with capability (9, 0): the hook never calls admission; `admission.check_layer` refuses ROCm by itself | change C2 |
| `prove_device_code.py` | `--ref-tree` (a 79ee7d9d tree, checked against the rebase packet's tree md5s): build.py, packing.py, runner.py and the five csrc files are byte-identical; each family's load_inline keyword dict is equal; this packet's `evidence/compiled_input_rebase_vs_v2.json` is md5-listed and equal; item 5 also runs on v22's harness (md5-checked against its `MD5SUMS_m0e`); the rebase record (item 8) is read from the rebase packet | the device proof against 79ee7d9d (the brief) |
| `make_tree.sh`, `dryrun_probe_cpu.py`, `schema_vs_dryrun.py` | default patch path / usage lines only | identity |
| `box/m0e_score.py` | `EXPECTED_PATCH_MD5` = the v2 patch | identity (CUDA pins unchanged) |

Every other fixture and expectation is unchanged; the F fixtures still stub `check_layer`, which `_prepare` still calls.
The superseded rows above are requirement changes approved for v2, not loosened checks: each replacement is at least as
strict, and the negative controls show that the 79ee7d9d tree fails every new or replaced check that encodes a change.
