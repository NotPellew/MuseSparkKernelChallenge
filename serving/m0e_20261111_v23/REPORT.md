# M0e v23: v22's CLEAN job re-pinned to the v2c patch 75f5bab8

Written 2026-11-11 (`date -u` 23:19 UTC) by the implementation sub-agent (Opus 5.5) for T3.

- **What it is:** v22's job, which ran CLEAN on the H200 today (STAGE 2 PASS and STAGE 3 PASS for 79ee7d9d), with its
  patch replaced by v2c (`serving/m0e_v2c_20261111/patch.diff`, md5 `75f5bab8c5508f7b3e2645d2ce5fa42a`, 155,628 B).
- **The patch:** v2c is 79ee7d9d with host-side changes only. It supersedes v2 `b581a51e` and v2b `5714677b`, both of
  which Sol's stage 1 reviews found FIX FIRST.
- **Not changed:** v22's sealed files.
- **Not run:** no VM, vmctl, okc, git write, operator prep, image pull or GPU.
- **Where it ran:** CPU work in dev-job `20261111T210822-m0e-v23-build-a8542b843226`. The full runner ran from a private
  copy of the repo paths, so this packet's files were not touched.

MEASURED = run or read here (file named); CLAIMED = inferred (basis given).

## 0. Result

- **Sealed at 23:17:56 UTC:**
  - PREREG `a78453c2029a22dac8e66cf5ca4fd47e`
  - PINS `83b14be3f92d681f420ec32bc596680d` (43 lines; `rp_lib.sh` still 229f9acb)
  - MD5SUMS `c0b63083371c6d8e776e398088729117` (60 files)

  v22's seals still verify. The v2c packet's MD5SUMS is `26d8a958`, and its STAGES.log has STAGE 1 PASS for 75f5bab8
  (22:29Z), which the seal read.
- **Runner** `tools/run_tests_v23.sh`: **exit 0, 43 of 43**, run from a private copy (22:45:19-23:17:24 UTC). The tested
  bytes equal this packet's, and only the run logs were copied into `tests/out/run_final/`. The mutation test has 0
  mutants passing outside the whitelist and 0 crashes (unchanged counts). v2c's own `run_tests_v2c.sh` reports
  STAGE1_SUITES PASS (13 of 13).
- **Seal negative control** (`tests/out/seal_negative_control/`): **19/19**. The clean mirror reproduces the three md5s.
  All 10 mutants are refused, again with the diff regenerated:
  - either scorer's pin back to 79ee7d9d;
  - the hook's tree md5 back to 79ee7d9d's;
  - a dropped fixture section;
  - the proof's item 10 read from this packet;
  - a create-gate weakening;
  - the fixtures count;
  - an unsynced test file;
  - an undeclared file;
  - an edited diff.
- **GO:** Yannic, 2026-11-11 ~22:42 UTC, for 75f5bab8 (PREREG section 0, `DECISIONS.log.t3`). It may start after Sol's
  re-check of v2c and Sol's review of the sealed v23 are CLEAN, the prep passes and spot < $3/GPU-h; cap 90 GPU-min.
- **GPU-min ceiling: unchanged** at 86.17; no deadline moves.

## 1. Every file changed against v22, and why

All of these are written by `tools/repin_v23.py`. Its one knob is `V2_TAG` (now `"v2c"`).
- **Inputs:** it reads only v22's files and the v2c packet's files, each checked against v2c's `MD5SUMS` (md5
  `26d8a958`).
- **Values read, not typed:** the patch md5 (75f5bab8), and the fixtures count (112, from v2c's stage-1
  `fixtures_cpu.log`).
- **Seal check:** `tools/seal_v23.py` refuses unless every file below equals the script's output byte for byte.
- **Next v2 change:** set `V2_TAG`, run `repin_v23.py --write`, then the runner and the seal.

| file | change | reason |
|---|---|---|
| `patch.diff` | v2c's bytes | the patch under test |
| `manifest/tree_m0e.md5` | v2c's `evidence/tree_v2c.md5`; 5 of 14 lines change against v22's | the launcher's patched-tree check |
| `box/m0e_score.py:30` | `EXPECTED_PATCH_MD5` = 75f5bab8 | stage 3 run identity |
| `box/stage2b_score.py:59` | `PATCH_MD5` = 75f5bab8 | stage 2b overlay identity |
| `box/run_m0e.sh:5` | comment | names the patch |
| `tests/fixtures_scorer.py` | X17a is the v2c literal; X17c (new): 79ee7d9d is INVALID | identity pins, both ways |
| `tests/fixtures_stage2b.py` | P0's literal; L4b (new): an overlay built from 79ee7d9d fails | identity pins, both ways |
| `tests/image_dryrun.py:167` | the overlay's patch literal | identity pin |
| `tests/fixtures_cpu.py` | v2c's file (112 fixtures); only its usage path changes | v22's file asserts 79ee7d9d's old rules |
| `tests/prove_device_code.py` | v2c's file (`--ref-tree`). Item 10 reads `MD5SUMS` and `evidence/compiled_input_rebase_vs_v2c.json` from the v2c packet, which holds and lists them | Sol's N1: the proof's manifest and record |
| `manifest/proof_dependencies.md5` (new) | md5s of the 25 files outside this packet that the proofs and v2c's runner read | Sol's N1: those dependencies are pinned |
| `tools/run_tests_v23.sh` (new) | v22's runner, re-pinned (43 suites, section 3) | the offline proof |
| `tools/repin_v23.py`, `tools/prereg_v23_section0.md`, `tools/seal_v23.py` (new) | the re-pin, its PREREG template, the seal | a mechanical re-pin |
| `PREREG_m0e.md`, `box/operator/SESSION_DIFF.md` | section 0 / section 23 (from the template) | the docs |

Everything else is v22's bytes, with the packet path read as v23's:
- process control and the create gate;
- the sync list (it still expands to exactly the sealed files plus MD5SUMS and REPORT, with no `tests/out`);
- the stop plan and the deadlines.

## 2. Scorer expectations on v2c (MEASURED from source)

No expectation changes.

**v2c against v2b:** only the hook and environ differ.
- The update policy (`_fast_moe_eligible`) now reads the switch and the model config only: group, gating, dtype,
  geometry, EP size. It is computed outside the `_fast_moe_may_run()` (CUDA, SM90) gate.
- The refusal message is reworded but keeps its prefix.
- Admission, selftest and every `[fast-moe]` string are v2b's bytes; admission is 79ee7d9d's apart from a ROCm guard and
  a docstring.
- On the all-H200 VM, `_fast_moe_may_run()` was true for v2b anyway, so the policy's results are v2b's.

**Stage 2b** (`stage2b_score.py:79-80`):
- The tiny model has 32 global experts at EP1, so the policy is false (it needs at least 64) and the layer is unmarked.
- Admission still refuses it in `_check_ep`, with the same text and kind.

**Stage 3** (`m0e_score.py:342-344`):
- The probe's layer is the real `MuseSpark1xFp4Experts` (`realprobe_297e54fd.py:282-283`): 256/32 experts, 4096/4096,
  top-8, BF16, `is_gated=True`. These are set from its arguments (`muse_spark_fp4_moe.py:107-129`); NVFP4 group 16.
- So the layer is eligible and marked, the "admission took a layer the update policy calls ineligible" raise cannot
  fire, and the mark starts with "Online weight updates are not supported".

**Also unchanged:** `BASE_MODIFIED`, the CUDA and extension pins, the probe's `prepare_layer` path, and the base and
image manifests.

## 3. Suites (MEASURED, `tests/out/run_final/`, run from the private copy)

| suite | result |
|---|---|
| patch / check_patch / make_tree / **make_tree_ref** (79ee7d9d) / **proof_dependencies** (25) / base manifests | pass |
| **fixtures_cpu** (v2c's) / dryrun_probe / schema / **device proof** (`--ref-tree`) | **112/112** / pass / pass / **IDENTICAL** |
| fixtures_scorer / fixtures_stage2b / mutation_scorers | **127/127** / **116/116** / **0 outside the whitelist, 0 crashes** |
| test_stage2b_arm / dryrun_flow / test_stop_plan / test_idle_guard / test_operator_paths / test_image_section | pass (as v22) |
| test_helper_cleanup (real docker) / image_dryrun (real image, CPU) | 26/26 / 6/6 |
| **v2_stage1** (`serving/m0e_v2c_20261111/tools/run_tests_v2c.sh`) | **STAGE1_SUITES PASS (13 of 13)** |
| **ff_v22_scorer_refuses_v2** / **ff_v22_stage2b_scorer_refuses_v2** | refused: X17a / P0 fail on v22's scorers; the same logs show X17c / L4b failing there, i.e. v22 accepts 79ee7d9d |
| **ff_v22_tree_md5_refuses_v2_tree** / **ff_v23_tree_md5_refuses_79ee7d9d_tree** | refused (FAILED on 5 lines each) |
| all of v22's fail-first controls, one-CUDA-byte (`--ref-tree`), syntax, ruff, qualify_offline | pass / refused as required |

## 4. Deadlines, cap, GPU-min: unchanged

- `stop_plan.py` is v17's bytes.
- Rows a-e: 78.25 to 84.67 GPU-min.
- The last local command by S+5,170: **86.17 GPU-min**.
- Expected use: 21.4 to 32.4 GPU-min (CLAIMED). v22's CLEAN run took 18.57 (MEASURED by T3).

## 5. Remaining

- **The GO for 75f5bab8:** Yannic, 2026-11-11 ~22:42 UTC (PREREG section 0, `DECISIONS.log.t3`). It replaces the b581a51e
  and 5714677b GOs.
- **STAGE 1 PASS for 75f5bab8** is in the v2c packet's STAGES.log (22:29Z; the seal read it). PREREG's text, written from
  the template before that, says neither existed at sealing; that is no longer true, and the seal's printout is the
  record. Sol's review of the sealed v23 is still a start condition. If anything forces a v2c byte change, v23 is
  re-pinned again (section 1).
- **`PR_DESCRIPTION.md`** in this packet is v22's (the 79ee7d9d-era text), kept as v22's bytes. The v2c packet holds the
  current one, and the box job reads neither.
- **No live online update was exercised.** v2c's policy rests on its CPU fixtures and the source reading above.
