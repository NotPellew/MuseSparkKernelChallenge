# PRE-REGISTRATION: M0e v23 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the v2c patch {{NEW8}} (79ee7d9d with host-side changes only) on SGLang 297e54fd (made by tools/repin_v23.py from this template for the v2c patch {{NEW8}}: v22's CLEAN job re-pinned to it; NOT RUN)

## 0. v23: what changes against v22 (this section governs; v22's pre-registration below governs everything else)

**Why v23.** v22's job ran CLEAN on the H200 on 2026-11-11, 11:11-11:30 UTC (18.57 GPU-min): STAGE 2 PASS and STAGE 3
PASS for 79ee7d9d (`h200/results/m0e_20261111T104616Z/`; `serving/m0e_rebase_297e54fd_20261110/STAGES.log`).

**The patch.** The v2c patch (`serving/m0e_v2c_20261111/patch.diff`, md5 **{{NEW}}**, {{SIZE}} B) is 79ee7d9d with
host-side changes only, made for the organizers' 2026-11-11 PR-quality rule (`serving/m0e_v2c_20261111/REPORT.md`):
- **C1:** the online-update policy is decided once, in the hook, before any optional preparation, from the switch and the
  model configuration only (`_fast_moe_eligible`: quantization group, gating, dtype, geometry, EP size). It reads no
  device, build, tensor, runtime-context or admission fact, so every rank of a server decides alike on any GPU. This
  fixes the two issues Sol found:
  - the rank divergence in v2, `b581a51e`;
  - the mixed-architecture case in v2b, `5714677b`.

  Both patches are superseded. On an all-H200 VM it behaves exactly as v2b: the device facts it dropped were true there.
- **C2:** a ROCm guard.
- **C3:** a shorter attribution block.
- **C4:** one formatting move.

Admission is 79ee7d9d's again apart from the ROCm guard and a docstring line. Its compiled input is identical to
79ee7d9d's (CUDA b3a158ce, tag 738f2613, C++ a768b442; the build and launch files are byte-identical): MEASURED by the
v2c builder, and re-checked here by `tests/prove_device_code.py --ref-tree` and by the v2c packet's own stage-1 runner.
v22's sealed files are unchanged (PREREG 966f8b8c, PINS dd4cdd9a, MD5SUMS 1d77fc90); v22 is not started again.

**The GO (Yannic, 2026-11-11 ~22:42 UTC, AskUserQuestion; a new patch md5, so nothing carries over; it replaces the
b581a51e and 5714677b GOs).** GO for ONE H200 start of v23 for md5 {{NEW}} (stages 2b + 3). It may start only after all
of these hold:
- Sol's stage 1 re-check of v2c is CLEAN, and the v2c packet's STAGES.log has STAGE 1 PASS for {{NEW8}}. Neither exists at
  sealing; `tools/seal_v23.py` reports the state;
- Sol's review of the sealed v23 packet is CLEAN;
- the operator prep passes;
- the eu-north1 spot price is under $3/GPU-h.

Cap 90 GPU-min. Also: the numerics-only exemption (section 9, the four rules as for v16) and v16's 20 stage 3 items.
Unchanged design parameter: the stage 2b health cap of 900 s.

**What changes.** All of it is made by `tools/repin_v23.py`, from v22's files and the v2c packet's md5-listed files. The
seal checks each against that script byte for byte, so a v2c byte change is re-pinned by rerunning it.
- `patch.diff`: the v2c patch.
- `manifest/tree_m0e.md5`: the v2c packet's `evidence/tree_v2c.md5`. Five of the 14 lines change against v22's
  (environ, the hook, `__init__`, admission, selftest).
- `box/m0e_score.py:30` (`EXPECTED_PATCH_MD5`) and `box/stage2b_score.py:59` (`PATCH_MD5`): {{NEW8}}.
- `box/run_m0e.sh:5`: a comment.
- `tests/fixtures_scorer.py`: X17a is the v2c literal; X17c (new): 79ee7d9d as the run identity is INVALID.
- `tests/fixtures_stage2b.py`: P0's literal; L4b (new): an overlay built from 79ee7d9d fails.
- `tests/image_dryrun.py:167`: the literal.
- `tests/fixtures_cpu.py`: v2c's file ({{NFIX}} cases); only its usage path changes.
- `tests/prove_device_code.py`: v2c's file (`--ref-tree`). Item 10 reads its record and that record's manifest from the
  v2c packet, which holds them (`MD5SUMS`, `evidence/compiled_input_rebase_vs_v2c.json`).
- `manifest/proof_dependencies.md5` (new): the md5s of every file outside this packet that the offline proofs read (the
  v2c and rebase packets' patches, tree md5s, records, runner and MD5SUMS; the SASS and v4 records; the fixtures'
  inputs). The runner's `proof_dependencies` suite checks it. It is not in PINS_m0e.md5, because the VM has none of
  these files.
- `tools/run_tests_v23.sh`: 43 suites (below).

**Unchanged** (re-checked for v2c from its source, which changes who gets the update refusal):
- **The tiny model's log lines** (`stage2b_score.py:79-80`).
  - The tiny model has 32 global experts at EP1, so `_fast_moe_eligible` is false (it needs at least 64): the layer is
    not marked (v2c's policy reads no device fact, and on the H200 those facts were true anyway).
  - Admission still runs on it and refuses it in `_check_ep` with the same text and kind ("32 global experts: the
    self-test needs experts outside the rank", precondition).
  - v2c changes no `[fast-moe]` log string; admission and selftest are v2b's bytes.
- **The stage-3 update check** (`m0e_score.py:342-344`).
  - The probe builds the REAL `MuseSpark1xFp4Experts` (`realprobe_297e54fd.py:282-283`): 256 global and 32 local
    experts, 4096 / 4096, top-8, BF16; that class sets these attributes and `moe_runner_config.is_gated=True` from its
    arguments. NVFP4 group 16.
  - So the layer is eligible and marked, its fast admission raises nothing, and the mark carries the required prefix
    "Online weight updates are not supported".
- **Unchanged pins and inputs:** `BASE_MODIFIED`, the CUDA and extension pins, the base and image manifests, the items,
  the fetch plan, the bounds and the tiny tools.
- **Every other file is v22's bytes:** process control, the create gate, the sync list, the stop plan and the deadlines.

**Time and budget: unchanged.** No deadline moves (`stop_plan.py` is v17's bytes). Rows a-e are 78.25 to 84.67 GPU-min,
and the session's last local command by S+5,170 = **86.17 GPU-min**, as for v17 (v16). Expected use is 21.4 to 32.4
GPU-min (CLAIMED, v17's estimate; v22's CLEAN run took 18.57, MEASURED by T3).

**Offline proof (`tools/run_tests_v23.sh`, 43 suites, run from a private copy of the repo paths).** v22's 36, with
these changes:
- `proof_dependencies`: `manifest/proof_dependencies.md5` verifies;
- `make_tree_ref`: a 79ee7d9d tree, checked against the rebase packet's tree md5s, for `--ref-tree`;
- `fixtures_cpu` at {{NFIX}}/{{NFIX}}, the scorer fixtures at 127 and the stage 2b fixtures at 116;
- the device proof and its one-CUDA-byte control, with `--ref-tree`;
- `v2_stage1`: the v2c packet's own `tools/run_tests_v2c.sh`, from its own private copy, must report
  `STAGE1_SUITES PASS (13 of 13)`;
- four fail-first controls: v22's scorers refuse the v2c identity (X17a, P0), v22's tree md5s refuse the v2c tree, and
  v23's tree md5s refuse the 79ee7d9d tree. The same runs show X17c / L4b failing on v22: v22 accepts 79ee7d9d, v23
  refuses it.

---

## v22's pre-registration (kept as written; section 0 above supersedes it where they differ)

