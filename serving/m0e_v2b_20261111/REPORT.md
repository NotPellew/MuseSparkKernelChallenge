# M0e v2b (v2 with Sol's stage 1 B1 fixed; host-side only) on SGLang 297e54fd: report

Written 2026-11-11 (`date -u` 21:20 UTC at the start, 21:51 UTC at the end) by the implementation sub-agent (Opus 5.5)
for T3, after Sol's FIX FIRST of v2 (`../m0e_v2_20261111/REVIEW_stage1_sol.md`). v2 and 79ee7d9d are not edited. CPU
only, in dev-job sessions `20261111T200643-m0e-v2-host-only-033b0837f135` (builds, `<J0>`) and
`20261111T213823-m0e-v2b-stage1-7ada77ad299a` (the final stage 1 run, `<J>`); no GPU, VM, okc command or git write.
MEASURED = run or read here, with a file or log named; CLAIMED = inferred, with the basis given. `P:n` = line n of this
directory's `patch.diff`. Everything in `../m0e_v2_20261111/REPORT.md` not named here carries over unchanged (C2-C5).

## 0. Result

| | 79ee7d9d | v2 | **v2b (this `patch.diff`)** |
|---|---|---|---|
| md5 | `79ee7d9d…` | `b581a51e…` | **`5714677bf872f1dbeb86b27713df7aa3`** |
| sha256 | `702689da…` | `e2c5600a…` | `0301dc94b6fd773a8fc8a792bf58b417ec73924924050eda0b187f6ee52d0258` |
| size | 156,598 B | 154,411 B | **155,469 B** (38.0 % of 409,600) |
| added lines / longest | 2,895 / 367 | 2,865 / 367 | 2,889 / 367 |
| files changed against 79ee7d9d | | 5 | 5: environ, the hook, `__init__`, admission, selftest |
| files changed against v2 | | | 2: the hook `muse_spark_nvfp4_moe.py`, `admission.py` |
| CUDA sha256 / tag / C++ sha256 | `b3a158ce…` / `738f2613` / `a768b442…` | identical | **identical** (section 3) |

MEASURED (`md5sum`, `sha256sum`, `wc -c`, `check_patch.py`, `evidence/tree_v2b.md5` against v2's and the rebase's tree
md5s). Made by `tools/v2b_edits.py` on a tree of 79ee7d9d (8 exact replacements plus the attribution block; it checks
the 9 untouched files byte-unchanged), then `tools/make_patch.sh`.

## 1. The fix (Sol's B1)

**Sol's finding, reproduced by the new fail-first fixtures (MEASURED, N7 in section 2).** v2's update policy could
differ between ranks of one model. The four sites, all in v2's `patch.diff`:
- `:121-128`: a hang guard that cannot start returned stock before the lift, so the mark stayed;
- `:161-169`: any `check_layer` refusal lifted the mark;
- `:343-348`: `_check_ep` turns a rank-local EP-context read failure into such a refusal;
- `:2996-3008`: an import failure of the optional package kept the mark.

**v2b: the policy is decided once, in the hook, before any optional preparation, from facts every rank shares, and
nothing later changes it.**
- **`_fast_moe_eligible` (P:2999-3018)** is true iff all of these hold:
  - `_fast_moe_may_run()`: the switch, CUDA and not HIP, SM90 (P:2987-2997, as v2);
  - the quantization group is 16;
  - the layer is gated, `params_dtype` is BF16, and `(num_local_experts, hidden_size, intermediate_size_per_partition,
    top_k)` is `(32, 4096, 4096, 8)`;
  - `global_num_experts` is a multiple of 32 and at least 64 (EP over two or more ranks).

  These are the plain attributes `MuseSpark1xFp4Experts.__init__` sets from the model config (stock
  `muse_spark_fp4_moe.py:104-127`, MEASURED by reading). The function reads no tensor, no runtime context (no
  `get_parallel`, `get_exec`, `get_disagg`), imports nothing and calls no admission code (fixture J13 checks its AST).
  The constants are `_FAST_MOE_GEOMETRY` / `_FAST_MOE_GROUP_SIZE` (P:2976-2984); J13 checks them against the kernel's.
- **The hook (P:2930-2945).** If `_fast_moe_may_run()`, the hook computes `eligible` and, if true, sets the mark. Only
  then does it call `_prepare_fast_moe`. Admission still runs on every layer it did before, so its log lines, its
  ledger and its fallback are unchanged.
  - If admission returns a fast state for a layer the policy calls ineligible, loading fails instead of serving it fast
    and unmarked (P:2939-2942).
  - Admission's preconditions imply eligibility (`check_layer` requires the same group, gating, dtype and geometry, and
    `n_local * ep_size == n_global` with `n_global >= 2 * n_local`), so this guard is defence in depth (fixture U8).
- **Restore (P:2955-2960)** is as in v2: it refuses iff the layer carries the mark. It also guards update sessions;
  `begin_weight_update` restores without asking the update guard.
- **Admission is 79ee7d9d's again** apart from C2's ROCm guard (P:261-262) and one docstring bullet (P:73-74). v2's lift
  in `_prepare` and its `check_layer` / `_check_global_scales` split are reverted, so the admission code that passed
  stage 3 on real weights is back byte for byte otherwise.
- **Unchanged from v2:** the message, the environ comment, C2 in the hook, C3, C4.

**What the policy is now, per configuration** (MEASURED by U1, U4, U7 and R1 on CPU; CLAIMED for live servers):
- **Muse Spark at EP8 on CUDA SM90 with the switch on:** every layer is marked on every rank, whether it ends up fast or
  falls back (self-test, build, deadline, hang guard, import, EP-context read, local tensor metadata, EP-local scale
  value). Online updates are refused alike on all ranks, with the message.
- **EP1, other model sizes, not gated, other groups or dtypes, non-SM90, ROCm, switch off:** no mark on any rank.
  Stock's update behaviour is unchanged.
- **Conservative by design (U7):** Muse at EP8 with two-batch overlap, single-batch overlap or PD multiplexing refuses
  updates although admission keeps every layer stock. Server modes live in the runtime context, and Sol's rule excludes
  reads that can fail locally. The same holds for a model whose EP map is not the contiguous block, or whose norm does
  not match. Every rank refuses there, so the policy is still uniform.
- **Assumptions (CLAIMED):** every rank sees the same environment variable, the same torch build, the same GPU type and
  the same model config. SGLang launches the ranks of one server from one set of arguments and environment.
  `get_device_capability` is the same query 79ee7d9d and v2 already relied on.

**Why not the alternatives** (unchanged from v2, section 1, plus Sol's point):
- per-rank outcome marking diverges (MB2, section 2);
- re-admission needs a lifecycle stock Marlin does not have;
- a load-time collective would be exact, but it adds a distributed protocol to a quantization hook.
v2b needs none of these.

## 2. Stage 1 on `5714677b` (all MEASURED)

**Final run:** `tools/run_tests_v2b.sh` from a private copy (the packet's MD5SUMS at run time verifies there, and its
20 inputs are byte-identical to the sealed packet's: MEASURED, `md5sum -c` after sealing). 21:38:40-21:45:22 UTC in
`<J>`, with its own depth-1 fetch of 297e54fd and `.venv-judge` (3.12.14, torch 2.14.1+cu130, triton 3.8.0), CUDA
hidden. Result: `STAGE1_SUITES PASS (13 of 13)`. Logs in `evidence/stage1/suites/`.

| item | result | evidence (`evidence/stage1/suites/`) |
|---|---|---|
| private copy | COPY_OK | `copy.log` |
| patch md5, size | `5714677bf872f1dbeb86b27713df7aa3 155469` | `patch_md5.log` |
| reference | 79ee7d9d | `ref_patch_md5.log` |
| `check_patch.py --selftest` | PASS, 32 checks ok | `check_patch_selftest.log` |
| `check_patch.py` | CLEAN; +2,889 lines, 14 files, longest 367 / 400 | `check_patch.log` |
| make_tree, v2b and 79ee7d9d | strict apply on full 297e54fd archives, the exact 14 files, 14/14 md5s each | `make_tree*.log` |
| `fixtures_cpu.py` | **111/111** | `fixtures_cpu.log`, `.json` |
| dry run, schema | DRYRUN OK (10/10 defects, mixed and selftest controls true); 8/8 | `dryrun_probe_cpu.log`, `schema_vs_dryrun.log` |
| compiled input against 79ee7d9d | IDENTICAL; it reproduces `evidence/compiled_input_rebase_vs_v2b.json` | `compiled_input.log` |
| device proof | **IDENTICAL, 17/17** | `device_code_proof.json` |
| lint | PASS: ruff check, ruff format and isort rc 0; codespell only the three known `ue` in compiled CUDA | `lint/` |

**Negative controls:** `NEGATIVE_CONTROLS ALL CAUGHT (15 of 15)` (`evidence/stage1/negative/`, 21:45-21:50 UTC).
- Device proof: N1 (one CUDA byte), N2 (one `runner.py` byte), N3 (the stale two-build tree).
- Fixtures:
  - N4, the 79ee7d9d tree;
  - **N7, the v2 tree:** S1, S2, S3, S4, U4, U4b, U8 and J13 fail;
  - MB1, v2's lift restored: S2 and S3 fail;
  - MB2, marking by outcome: U2, U4, S2 and S3 fail;
  - MB3, the policy without the EP-size condition: U1, U4, S1, S4 and U8 fail;
  - MB4, without the ineligible guard: U8 fails;
  - MU4, 79ee7d9d's unconditional restore refusal: U1 and K3 fail;
  - MR1 and MR2, the ROCm guards removed: R1 plus K2-ROCm, and R2 fail.
- N5, lint on 79ee7d9d.
- N6, the runner without Python.

**Live rules re-read at 21:38:03 UTC** (`evidence/live_rules/`):
- `/api/v1/serving` is byte-identical to the 20:34 read (`1f730705`); `check_patch.py`'s constants are equal apart
  from its stricter 9-word list (`rules_vs_api.log`).
- `llms.txt` changed (`1637e469`; `llms_v2read_vs_now.diff`): the CLI help (`okc serve init` now also fetches RULES.md
  and flags), the priority tiers, and "kernel problems (closed Nov 4)". The Serving restrictions are unchanged.

**Proposed line for T3** (write it only after review):
```
STAGE 1 PASS md5=5714677bf872f1dbeb86b27713df7aa3 2026-11-11T21:45Z serving/m0e_v2b_20261111/evidence/stage1/ (v2b = v2 with Sol's stage 1 B1 fixed: the update policy is decided in the hook from shared startup facts before any optional preparation; host-side only, base 297e54fd; live rules re-read 21:38 UTC (API = 20:34 read; llms.txt CLI/tier wording only); tools/run_tests_v2b.sh from a private copy, exit 0, 13 of 13: patch md5 + 155,469 B, check_patch --selftest PASS, CLEAN, make_tree on full 297e54fd archives (v2b and 79ee7d9d, 14/14 each), fixtures_cpu 111/111 (incl. fail-first S1-S4 for Sol's four sites, U4/U4b uniformity, U7, U8, J13), dryrun_probe_cpu OK 10/10, schema 8/8, compiled input identical to 79ee7d9d, device proof IDENTICAL 17/17 (CUDA b3a158ce, tag 738f2613, C++ a768b442), lint PASS (codespell: the 3 known `ue` in compiled CUDA); negative controls 15 of 15 caught, incl. S1-S4 failing on v2's tree)
```

**The fail-first cases** (fixtures S1-S4, one per site of Sol's B1). Each pairs a healthy rank with one rank that has
that single local failure, on the same model, and requires the same verdict:
- S1: hang guard cannot start, ineligible EP1 model; both must allow;
- S2: `check_layer` refuses on this rank's tensor metadata (a non-contiguous `gate_up_proj`), eligible model; both must
  refuse;
- S3: the real `_check_ep` cannot read this rank's EP group, eligible model; both must refuse;
- S4: the optional import fails, ineligible model; both must allow.

On v2's tree all four FAIL, and on v2b's all four pass (N7 below). The fixture that accepted the defect, U4b (v2's
"KNOWN RESIDUAL"), now asserts uniformity and fails on v2. U4 now covers 9 eligible and 5 ineligible rank kinds with no
exclusions.

**The rig, too (Sol's coverage point).** `check_layer` and all four of its sub-checks now run for real:
- `_check_shapes` on meta-device natives at their real shapes, plus real global scales (`CudaParam` reports
  `is_cuda`);
- `_check_ep` with a real EP view;
- `_check_norm`;
- `_check_serving_mode` on the runtime context's overlap flag.

The dev pass caught a harness bug in my first v2b rig: it had stubbed `_check_shapes`, which in v2b again holds the
global-scale value check. A bad-scale layer then went fast, so U2 and U5 failed. Running the sub-checks for real fixed
that. It was not a patch defect.

## 3. Device proof: IDENTICAL against 79ee7d9d

MEASURED (`evidence/stage1/suites/device_code_proof.json`, `compiled_input.log`; `evidence/compiled_input_rebase_vs_v2b.json`).
- **Byte-identical to 79ee7d9d:** `build.py`, `packing.py`, `runner.py` and the five csrc files.
- **Equal to 79ee7d9d:** each family's `load_inline` keyword dict and the g++ `-E` token streams.
- **The values:** CUDA sha256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`; C++
  `a768b442d615d349c891cd42c19c26868a39a95d332d75b26eb742dd5ab5a740`; the same three extension names.
- **Retained records verified by md5:** v4 → rebase, the v3 / v2 SASS records, and the v16 / v22 harness pins.
- **Limit:** no SASS was recompiled, as before.

## 4. v23 (stages 2b + 3 for v2b) against the CLEAN v22 job: delta to v2's list (`../m0e_v2_20261111/REPORT.md` §4)

**Pins that change.**
- Every patch-md5 literal moves to `5714677bf872f1dbeb86b27713df7aa3` (not v2's `b581a51e`). The sites are the same as
  in v2's list, item 1.
- `seal_v22.py:295-298` must point at this packet's `patch.diff` and `STAGES.log`.
- `manifest/tree_m0e.md5` becomes this packet's `evidence/tree_v2b.md5`. Five lines differ from v22's (environ, the hook,
  `__init__`, admission, selftest); against v2's tree md5s only the hook and admission lines differ.
- The CPU-fixtures pin becomes `M0E_FIXTURES 111/111` (v2: 104).

**Unchanged** (re-checked for v2b):
- `BASE_MODIFIED`, the stock manifests, the image and the CUDA pins;
- the stage 2b tiny-model lines (`stage2b_score.py:73-74`). Tiny is EP1, so it is ineligible and unmarked. Admission
  still runs on it and refuses it with the same `_check_ep` reason, because admission is 79ee7d9d's again (CLAIMED from
  source; to be confirmed by stage 2b);
- the stage 3 refusal check (`m0e_score.py:342-344`). `realprobe_297e54fd.py:282-283` builds the real layer with 256
  global and 32 local experts, 4096 / 4096, top-8 and BF16, so it is eligible, marked, and gets the message with the
  required prefix.

**Sol's N1, the proof-manifest and evidence dependencies the v2 recipe omitted** (MEASURED by reading
`tests/prove_device_code.py` and `tests/fixtures_cpu.py`). A v23 packet that copies the v2b tests must also provide:
1. **Its own manifest under the name the proof reads.** Item 10 reads `M0E / "MD5SUMS"` (`prove_device_code.py`, the
   `sums_v2 = md5sums(M0E / "MD5SUMS")` line), and v22 has `MD5SUMS_m0e`. Either port that lookup or also write a
   `MD5SUMS`.
2. **`evidence/compiled_input_rebase_vs_v2b.json`**, listed with its md5 in that manifest (item 10).
3. **A verified 79ee7d9d reference tree for `--ref-tree`:**
   - the rebase packet's `tests/make_tree.sh` on its `patch.diff`, with `SGL_REPO` at 297e54fd;
   - checked against `serving/m0e_rebase_297e54fd_20261110/evidence/tree_m0e.md5`, listed in that packet's
     `MD5SUMS` (item 9);
   - and the proof call must pass `--ref-tree`.
4. **The records the proof reads by md5 from other packets**, which must stay in the synced repo:
   - `serving/m0e_rebase_297e54fd_20261110/{MD5SUMS, evidence/compiled_input_v4_vs_rebase.json, evidence/tree_m0e.md5}`
     (items 8 and 9);
   - `serving/m0e_reshape_20261109_v4/{MD5SUMS, evidence/compiled_input_v3_vs_v4.json}`;
   - `serving/m0e_reshape_20261109_v3/{MD5SUMS, evidence/sass/cmp_v3_vs_v2.json}`;
   - `serving/m0e_reshape_20261109_v2/{MD5SUMS, evidence/sass/cmp_v2_vs_original.json}`;
   - `serving/m0e_20261109_v16/{MD5SUMS_m0e, box/m0e_score.py, box/m0e_probe.py, box/strict_schema.py}`;
   - `serving/m0e_20261110_v22/{MD5SUMS_m0e, box/…}`. Item 11 reads these; in v23, point it at v23's own box files or
     keep v22 intact.
5. **The fixtures' inputs:**
   - `problems/moe_w4a16/pubbase_20261102/keell/{NOTICE, cand_keell_orig.py}`, md5-pinned in J4;
   - `serving/release_m0d_20261104/patch.diff`;
   - `serving/m0_20261104_gate/box/gate_lib.py`;
   - `h200/results/gate_20261104T190317Z/raw_results/03_measure/run/items/L59.r2.json`;
   - the packet's own `box/m0e_score.py` and `box/m0e_probe.py`.
6. **Regenerate the new packet's seal, diff and sync inventories** (`seal_*.py`, `PINS_m0e.md5`, `MD5SUMS_m0e`,
   `box/operator/SYNC_FILES.txt`) to include items 1-3. Sync no `tests/out`.
7. **Simpler and recommended:** v23's runner calls this packet's own `tools/run_tests_v2b.sh` (it makes its private
   copy and both trees itself) and requires `STAGE1_SUITES PASS (13 of 13)`. That replaces copying the two test files.
   v23 then pins this packet's MD5SUMS md5 instead.
8. **A new GO from Yannic** (new md5), two clean reviews and a re-seal, as for v2.

## 5. Unverified, decisions

- **Unverified:** no GPU, no live server, and no multi-rank update was exercised. Rank uniformity rests on the policy's
  inputs (J13) and on CPU simulations of single local failures (U4, S1-S4). ROCm is untested on real hardware.
- **Decision (reversible):** the policy does not read server modes (TBO, SBO, PD-mux) or any other runtime context, so
  updates on Muse EP8 with those modes are refused although nothing runs fast (U7). Reading them without a local
  failure mode would need SGLang to expose them as layer config.
- **Decision:** a fast state on an ineligible layer fails loading (U8), rather than being dropped. Dropping it would
  leave its banks registered on the layer.
- **Decision:** I re-read the live public rules at 21:38 UTC (`evidence/live_rules/`, no okc, no credentials; section 2).
- **Session:** `<J0>` and `<J>` stay open for the reviews; T3 can `dev-job finish` both afterwards.
