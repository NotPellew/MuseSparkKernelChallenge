# M0e v2c (v2b with Sol's re-check fixed; host-side only) on SGLang 297e54fd: report

Written 2026-11-11 (`date -u` 22:16 UTC at the start, 22:36 UTC at the end) by the implementation sub-agent (Opus 5.5) for T3. The input is
Sol's FIX FIRST of v2b, `../m0e_v2b_20261111/REVIEW_stage1_sol.md`. v2, v2b and 79ee7d9d are not edited.
- **Builds:** CPU only, in dev-job session `20261111T200643-m0e-v2-host-only-033b0837f135`.
- **Final stage 1 run:** session `20261111T222256-m0e-v2c-stage1-c629560f86cb` (`<J>`).
- No GPU, VM, okc command or git write.
- MEASURED = run or read here, with a file or log named. CLAIMED = inferred, with the basis given.
- `P:n` = line n of this directory's `patch.diff`.
- Everything not named here is as in `../m0e_v2b_20261111/REPORT.md` and `../m0e_v2_20261111/REPORT.md`.

## 0. Result

| | v2b | **v2c (this `patch.diff`)** |
|---|---|---|
| md5 | `5714677bf872f1dbeb86b27713df7aa3` | **`75f5bab8c5508f7b3e2645d2ce5fa42a`** |
| sha256 | `0301dc94…` | `80aed9bc6405861e52c239e4ea340cb0d899c8b0c1b896ae477dffc31409f8c8` |
| size | 155,469 B | **155,628 B** (38.0 % of 409,600) |
| added lines / longest | 2,889 / 367 | 2,889 / 367 |
| files changed against v2b | | 2: the hook `muse_spark_nvfp4_moe.py` and the comment in `environ.py` |
| files changed against 79ee7d9d | 5 | the same 5 (environ, hook, `__init__`, admission, selftest) |
| CUDA sha256 / tag / C++ sha256 | identical to 79ee7d9d | **identical** (`b3a158ce…` / `738f2613` / `a768b442…`) |

MEASURED (`md5sum`, `sha256sum`, `wc -c`, `check_patch.py`, `evidence/tree_v2c.md5` against v2b's). Built by
`tools/v2c_edits.py` on a tree of 79ee7d9d, then `tools/make_patch.sh`.

## 1. The fix: option (a), no device or build fact in the update policy

**Sol's residual (MEASURED by the new fail-first fixture X1, section 2).** v2b's policy started with
`_fast_moe_may_run()`, which queries the rank's own GPU (capability, CUDA availability, HIP build). With the same EP8
configuration and switch:
- a rank on SM90 refused updates;
- ranks on SM80, SM100, ROCm or without CUDA allowed them.

**Option (b) does not exist cleanly (MEASURED by reading 297e54fd), so (a) is used.**
- I found no cross-rank agreement on, or check of, the device architecture before model load.
  - `runtime_context.py:1849` `PlatformContext` is documented as "The machine's own facts". It only wraps local probes
    (`get_device_capability`, `is_sm90_supported`, …, `:1825-1846`).
  - Sol found the same for the bootstrap path (`distributed/bootstrap.py:131-142,441-455`: local GPU selection and a
    memory-balance check, no architecture check).
- A grep of `distributed/`, `model_executor/`, `managers/`, `entrypoints/` and `runtime_context.py` for capability
  agreement found only local `get_device_capability()` calls.

**v2c:**
- **The policy, `_fast_moe_eligible` (P:2999-3018).** It is true iff all of these hold:
  - the switch (`envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()`, P:3008) is on;
  - the quantization group is 16;
  - gated experts, BF16, and the geometry `(32, 4096, 4096, 8)`;
  - `global_num_experts` is a multiple of 32 and at least 64.

  It no longer calls `_fast_moe_may_run()`. It reads no device, no torch build, no tensor, no runtime context and no
  admission result. J13 checks its AST, including bans on `cuda`, `get_device_capability`, `version`, `hip` and
  `_fast_moe_may_run`.
- **The hook (P:2929-2945).**
  - It computes `eligible` and marks an eligible layer for every Marlin experts layer, on every GPU, before anything
    else (P:2929-2934).
  - Only after that does `_fast_moe_may_run()` gate admission (P:2935). Its docstring (P:2987-2997) now says it gates
    admission only.
  - The guard against a fast state on an unmarked layer, and the restore refusal, are as in v2b.
- **The message (P:2971-2976)** now says the refusal applies on any GPU. Its stage-3 prefix is kept. The environ
  comment (P:10-11) says the same.
- **Admission, `__init__.py` and selftest are byte-identical to v2b** (admission: 79ee7d9d's plus the ROCm guard).

**Why the policy is uniform by construction.** Its inputs are:
- the server's launch environment (one variable);
- the quantization config;
- the attributes `MuseSpark1xFp4Experts.__init__` sets from the model config (`muse_spark_fp4_moe.py:104-127`).

All three are identical on every rank of one server launched from one model, one set of arguments and one environment.
The policy reads no per-device or per-installation fact. It needs no new collective. Like stock's own refusals
(`weight_updater.py:61-66`, HC prenorm), its message names an env switch as the way to allow updates. Some of stock's
refusals also read the device (`fp8.py:860-905` checks `is_sm90`), so v2c is stricter than that precedent, not
modelled on it.

**The cost (by design, as T3's brief states it).** With the switch on, Muse Spark NVFP4 at EP8 refuses online updates on
non-SM90 CUDA GPUs and on ROCm, although nothing runs fast there: admission is never attempted, and every layer is
stock. It also refuses, as in v2b, under two-batch overlap, single-batch overlap and PD-mux. `SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0`
allows updates. EP1, other model sizes, ungated or non-BF16 experts and other groups keep stock's behaviour (U1, K2
with the switch off).

## 2. Stage 1 on `75f5bab8` (all MEASURED)

**Final run:** `tools/run_tests_v2c.sh`, 22:22:56-22:29:22 UTC in `<J>`.
- It ran from a private copy. The packet's MD5SUMS at run time verifies there, and its 20 inputs are byte-identical to
  the sealed packet's (MEASURED, `md5sum -c` after sealing).
- It used its own depth-1 fetch of 297e54fd and `.venv-judge`, with CUDA hidden.
- Result: `STAGE1_SUITES PASS (13 of 13)` (`evidence/stage1/suites/`).

| item | result | evidence (`evidence/stage1/suites/`) |
|---|---|---|
| private copy | COPY_OK | `copy.log` |
| patch md5, size | `75f5bab8c5508f7b3e2645d2ce5fa42a 155628` | `patch_md5.log` |
| `check_patch.py --selftest` | PASS, 32 checks ok | `check_patch_selftest.log` |
| `check_patch.py` | CLEAN; +2,889 lines, 14 files, longest 367 / 400 | `check_patch.log` |
| make_tree, v2c and 79ee7d9d | strict apply on full 297e54fd archives, 14/14 md5s each | `make_tree*.log` |
| `fixtures_cpu.py` | **112/112** (X1, K2, R1, J13 for V2C; S1-S4 kept) | `fixtures_cpu.log`, `.json` |
| dry run, schema | DRYRUN OK (10/10 defects, mixed and selftest controls true); 8/8 | `dryrun_probe_cpu.log`, `schema_vs_dryrun.log` |
| compiled input against 79ee7d9d | IDENTICAL; it reproduces `evidence/compiled_input_rebase_vs_v2c.json` | `compiled_input.log` |
| device proof | **IDENTICAL, 17/17** | `device_code_proof.json` |
| lint | PASS (codespell: only the three known `ue` in compiled CUDA) | `lint/` |

**Negative controls:** `NEGATIVE_CONTROLS ALL CAUGHT (16 of 16 run; 16 in this script)` (`evidence/stage1/negative/`,
22:29-22:35 UTC).
- Device proof: N1, N2, N3.
- N4, the 79ee7d9d tree.
- N7, the v2 tree: S1-S4, U4, U4b, U8 and J13 fail.
- **N8, the v2b tree:** X1, the three non-SM90 K2 cases, R1 and J13 fail.
- MB1-MB4 (as v2b).
- **MC1:** v2c with `_fast_moe_may_run()` back in the policy, i.e. v2b's rule. X1, J13 and the K2 cases fail.
- MU4, MR1, MR2, N5 (lint) and N6 (runner without Python).

**The fail-first case X1 (Sol's mixed-architecture reproduction).**
- **Setup:** one Muse EP8 model, the same switch and configuration, ranks on SM90, SM80, SM100, ROCm and without CUDA.
  The real hook and the real admission run; only the device facts differ.
- **Required:** every rank gets the same refusal and restore refuses on every rank; only the SM90 rank runs fast.
- **Result:** it fails on v2b's tree (N8) and passes on v2c's.
- **Earlier cases:** all kept: S1-S4 (Sol's four sites), U1-U8, U4b, J13, R1-R2, K1-K3.

**Superseded expectations** (the cost of option (a); `tests/README.md`):
- K2's non-SM90, no-CUDA and ROCm cases and R1 expected "updates allowed". They now expect no admission attempt, every
  layer stock, and the same refusal as on SM90.
- K2 with the switch off still expects updates allowed.

**Negative-control count.** v2b's `negative_controls_v2b.sh:142` printed a hard-coded "15 of 15" for its **14**
controls, and my v2b report repeated that error (Sol's N1). v2c's script counts the controls that ran and caught, and
compares them with the `expect_fail` calls in the script.

**Proposed line for T3** (write it only after review):
```
STAGE 1 PASS md5=75f5bab8c5508f7b3e2645d2ce5fa42a 2026-11-11T22:29Z serving/m0e_v2c_20261111/evidence/stage1/ (v2c = v2b with Sol's re-check fixed, option (a): the update policy reads only the switch and the model configuration, no device or build fact; host-side only, base 297e54fd; live rules re-read 22:22 UTC = the 21:38 read; tools/run_tests_v2c.sh from a private copy, exit 0, 13 of 13: patch md5 + 155,628 B, check_patch --selftest PASS, CLEAN, make_tree on full 297e54fd archives (v2c and 79ee7d9d, 14/14 each), fixtures_cpu 112/112 (incl. fail-first X1 for Sol's mixed-architecture case and S1-S4), dryrun_probe_cpu OK 10/10, schema 8/8, compiled input identical to 79ee7d9d, device proof IDENTICAL 17/17 (CUDA b3a158ce, tag 738f2613, C++ a768b442), lint PASS (codespell: the 3 known `ue` in compiled CUDA); negative controls 16 of 16 caught (derived count), incl. X1 failing on v2b's tree and S1-S4 on v2's)
```

## 3. Device proof

MEASURED (`evidence/stage1/suites/device_code_proof.json`, `compiled_input.log`): IDENTICAL, 17/17.
- `build.py`, `packing.py`, `runner.py` and the csrc files are byte-identical to 79ee7d9d.
- The `load_inline` dicts and the g++ `-E` token streams are equal.
- CUDA sha256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`; C++
  `a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740`.
- No SASS was recompiled.

## 4. v23 delta (against `../m0e_v2b_20261111/REPORT.md` §4)

- **Pins that change:**
  - every patch-md5 literal moves to `75f5bab8c5508f7b3e2645d2ce5fa42a`;
  - `manifest/tree_m0e.md5` becomes this packet's `evidence/tree_v2c.md5`. Against v2b's, only the environ and hook
    lines differ;
  - the CPU-fixtures pin becomes `M0E_FIXTURES 112/112`;
  - the proof's record becomes `evidence/compiled_input_rebase_vs_v2c.json`;
  - if v23 calls this packet's runner (recommended), it calls `tools/run_tests_v2c.sh` and requires 13 of 13.
- **Unchanged:** `BASE_MODIFIED`, the CUDA pins, the tiny-model lines (tiny is EP1, so ineligible and unmarked; admission
  is unchanged) and the stage-3 prefix check (the H200 real layer is eligible and marked).
- **Sol's N1 list** (the proof-manifest and evidence dependencies) applies as written for v2b, with the v2c file names.
- **New behaviour the job could observe:** none on the all-H200 VM. The new refusal scope only shows on non-SM90
  devices.

## 5. Unverified, decisions

- **Unverified:** no GPU, live server, mixed-architecture server or multi-rank update was run. X1 is a CPU simulation of
  the policy and the admission path.
- **Decision:** option (a), as above, including the torch build (HIP): it is a per-installation fact, so it stays out of
  the policy as well.
- **Decision:** I re-read the live public rules at 22:22:44 UTC (`evidence/live_rules/`): both files are byte-identical
  to the 21:38 read.
- **Session:** the build session and `<J>` stay open for the reviews; T3 can `dev-job finish` them afterwards.
