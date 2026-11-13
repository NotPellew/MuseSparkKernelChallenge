# M0e v24 box job: v23 re-pinned to the v2d patch 11cb23e8, the 60-GPU-min budget, and a report-only memory part (NOT RUN)

## 0. Result

- **Sealed at 03:45:36 UTC (2026-11-13):**
  - PREREG `e51fe9626050898eef50b441461e70f6`
  - PINS `8f56bd5beaca22f2bb4091f6343dbcc9` (48 lines: v23's 43 plus the memory part's five box inputs; `rp_lib.sh` still 229f9acb)
  - MD5SUMS `9220fa05a484344dc94b7908946aea13` (70 files)

  v23's seals still verify (a78453c2 / 83b14be3 / c0b63083), and v1-v22's too. The v2d packet's MD5SUMS is `c67076fb`
  (279 entries; committed b74fde44). Its STAGES.log has STAGE 1 PASS for 11cb23e8 (02:18Z), which the seal read.
- **Erratum (outside the seal, as T3 decided for v23):** the sealed PREREG section 0 says neither start condition existed
  at sealing. In fact v2d's STAGE 1 PASS line existed (02:18Z, recorded before the seal at 03:45Z). Only Sol's review of
  this sealed job is still open. A reseal would mean a new PREREG and a 30-min rerun for a status sentence that gates
  nothing.
- **Runner** `tools/run_tests_v24.sh`: **exit 0, 53 of 53**, run from a private copy of the repo paths
  (03:15:22-03:45:12 UTC; the copy's packet files verify against this MD5SUMS_m0e). Only the run logs and the mirror
  script were copied into `tests/out/run_final/`. v2d's own `run_tests_v2d.sh` reports STAGE1_SUITES PASS (18 of 18)
  inside it. **Environment requirement:** TMPDIR on `/var/tmp`'s filesystem (here a private dir under `/var/tmp`). The
  first full run (02:33-03:13Z), with dev-job's TMPDIR, gave 52 of 53: v23's fail-first control `ff_b2_symlink_on_v18`
  was not refused. Its layout needs the Docker link on `/var/tmp`'s filesystem, and since 2026-11-12 dev-job's TMPDIR is
  on a separate one, where v18's bug cannot show. With TMPDIR under `/var/tmp`, v18 fails the case (rc 1, 34/35) and
  v24 passes it (35/35); no test or expected result was changed.
- **Seal negative control** (`tests/out/seal_negative_control/`): **26/26**. The clean mirror reproduces the three
  md5s, a 0600 file is made a+r with the same md5s, and all 16 mutants are refused; the 8 on re-pinned or unchanged
  files also with the recorded diff regenerated (the seal's semantic checks alone).
- **GO:** Yannic, 2026-11-13 ~00:30 UTC (ledger 00:27:14Z), for 11cb23e8 (PREREG section 0, `DECISIONS.log.t3`). It
  may start after stage 1 of 11cb23e8 is recorded and Sol's review of this sealed job is clean by the new rule, with
  spot < $3/GPU-h; cap 60 GPU-min.
- **GPU-min:** expected about 17 to 20 (CLAIMED: v23's 12.53 MEASURED, plus about 4-7 min for the memory part); the
  arithmetic ceiling is 59.0 (S+3,540), below the 60 cap. Rows a-e: 51.08 / 53.23 / 53.98 / 56.50 / 57.50.

## 1. What changed against v23

**Re-pinned by `tools/repin_v24.py`** (14 files; every value read from the v2d and v2c packets' md5-listed files,
never typed; the seal checks each byte for byte):
- `patch.diff` = v2d's; `manifest/tree_m0e.md5` = v2d's `evidence/tree_v2d.md5` (the hook, admission, packing change);
- `box/m0e_score.py` `EXPECTED_PATCH_MD5`, `box/stage2b_score.py` `PATCH_MD5` = 11cb23e8;
- `tests/fixtures_scorer.py` (X17a the v2d literal; X17d new: 75f5bab8 INVALID), `tests/fixtures_stage2b.py` (P0;
  L4c new: a 75f5bab8 overlay fails), `tests/image_dryrun.py` (the literal);
- `tests/fixtures_cpu.py` (117 cases) and `tests/prove_device_code.py`: v2d's files, usage path only (and item 10's
  record read from the v2d packet);
- `manifest/v2c_patch.diff`, `manifest/tree_v2c.md5` (new): the memory part's v2c arm;
- `manifest/proof_dependencies.md5`: v23's list plus v2d's MD5SUMS (c67076fb), runner, companion script, ev4's
  MD5SUMS_ev1 and v2c's files;
- `tools/run_tests_v24.sh`: 53 suites and controls; v2d's stage 1 count (18) read from its runner;
- `PREREG_m0e.md`: section 0 (from `tools/prereg_v24_section0.md`) ahead of v23's text, kept as written.

**Changed by hand** (recorded in `tools/v23_to_v24.diff`, 800 lines, which the seal checks):
- `box/run_m0e.sh`: LAUNCH_WINDOW 1890 (was 3520), IMG_PULL 600 (was 900), the `MEM_*` caps, the memory section
  ("4m."), `mem_part || true` on the line after `S3_RAN=1` in `s3_run`, the report after `verdicts.py` in
  `final_verdicts` (its code recorded, never used), header comments;
- `box/operator/stop_plan.py`: LAUNCH_WINDOW 1890 and the deadline comments;
- `box/operator/SESSION_DIFF.md`: title and section 24 (no session code change);
- `box/operator/SYNC_FILES.txt`: the four new test files;
- `tests/test_stop_plan.py`: C1 / C2b / E1 / E2 / W1 at v24's numbers (29 checks, as before);
- `tests/dryrun_flow.py`: S1 excludes the memory section; S1m (new) checks it (30 checks).

**Added:** `box/mem_probe.py`, `box/mem_report.py`, `manifest/fetch_plan_mem.json` (`tools/make_plan_mem.py`; 108
ranges, 10,871,808,000 B, EP8 rank 0, layers 1-12), the four memory tests, the re-pin and seal tools, the PREREG
template.

**Everything else is v23's bytes** (packet path aside): the create gate, process control, cleanup, the watchdog,
`session.py`, the scorers' logic, stage 2b and stage 3's rules, the items, the fetch plan, the bounds.

## 2. The memory part (PREREG section 0.M; report only)

- **Placement:** inside `s3_run`, after Part B and `S3_RAN=1`, as `mem_part || true`; it ends by MEM_END = stage 3's
  STAGE_END - 180 s; every step is clipped to MEM_END; nothing in it exits. It cannot change a stage verdict or the exit
  code (`tests/test_mem_section.py` T1-T7, V1-V3; `tests/dryrun_flow.py` S1m).
- **Arms:** stock (the patched tree with the patch reversed, checked against 297e54fd's file list and md5s), v2c
  (stock + v2c's patch, checked against `tree_v2c.md5`), v2d (section 2a's tree); one fresh process each in the stage 3
  container, in that order; caps 150 / 180 / 180 s; its own fetch (cap 120 s), state dir and scratch.
- **Measures (raw):** at P0 / P1 / P2 / P2e: allocated, reserved, `inactive_split_bytes`, the peaks, `mem_get_info`
  free and total, NVML used; per layer: hook seconds, fast or not, the kernel defines; `torch.__version__`,
  `PYTORCH_CUDA_ALLOC_CONF`, cuBLAS pre-created, the 14 touched files' md5s as imported.
- **Derived in `box/mem_report.py` only:** stranded = P2e.reserved - P2e.allocated; SGLang's number = P0.free - P2e.free;
  hook = the median per-layer seconds; and, report only (Opus's v2d review, N2), the fast / stock / SC6 layer counts per
  arm, also for an arm that is not usable.
- **Pass rules (pre-registered):** (1) v2c stranded within 10 % of (N-1) x 232 + 99 MiB, else INCOMPLETE; (2) v2d's
  SGLang number <= stock's + 0.25 GiB AND v2d stranded <= stock's + 0.25 GiB; (3) v2d's median hook <= 1.15 x v2c's.
  INCOMPLETE if any arm is unusable or line 1 fails; PASS if 2 and 3 hold; else FAIL. Unusable includes any v2c / v2d
  layer that fell back to stock Marlin (it would make v2d look like stock and pass line 2 for the wrong reason).
- **Known risk (CLAIMED):** no earlier job ran `realprobe_297e54fd.py`'s real layer through the stock hook on the
  297e54fd tree on the H200 (the ev1-ev3 memory parts never ran). If the stock arm fails, the memory part is INCOMPLETE,
  by design; stages 2b and 3 are unaffected.

## 3. Suites (MEASURED, `tests/out/run_final/`)

| suite / control | pass line (MEASURED, `tests/out/run_final/<name>.log`) |
|---|---|
| fixtures_cpu | `M0E_FIXTURES 117/117 OK` |
| fixtures_scorer / fixtures_stage2b | `128/128`, `117/117` (X17d, L4c new) |
| mutation_scorers | s3: 74,327 mutations, 0 PASS not whitelisted, 0 crashes; s2: 7,112, the same |
| dryrun_flow / test_stop_plan | `30/30` (S1m new), `29/29` (v24's numbers) |
| test_helper_cleanup / image_dryrun / test_image_section / test_operator_paths | `26/26`, `6/6`, `17/17`, `35/35` |
| v2_stage1 | `STAGE1_SUITES PASS (18 of 18)` (the v2d packet's own runner, from its own private copy) |
| make_tree_v2c, proof_dependencies | v2c tree = `tree_v2c.md5` (14); 35 dependencies verify |
| mem_plan_regenerates | `fetch_plan_mem.json matches the generator` |
| fixtures_mem_report | `57/57` (both sides of every bound; unusable records; counts; CLI) |
| mutation_mem_report | 3,230 mutants, 0 false PASS, 0 crashes |
| test_mem_section | `15/15` (every failure path returns; MEM_END holds; the exit code is verdicts.py's) |
| mem_dryrun_local | 3 arms exit 0 on the 3 real trees, all records usable, P1-P0 exact 3/3, counts stock 0/12/0, v2c 12/0/12, v2d 12/0/11 (one non-SC6 stand-in layer), budget stop recorded and refused (plumbing on sm_120; no claim about the patch) |
| fail-first controls | 21 of 21 refused as required (v16-v23 pins against v24, v24 against v2c, one CUDA byte) |
| syntax, ruff | all `.sh` and `.py` parse; `All checks passed!` |

## 4. Found and fixed while building (MEASURED)

- The mutation test found that a layer id `true` passed for 1 (Python `True == 1`): the report now requires integer
  layer ids (fixture M9b).
- The seal refused its own second run: PINS legitimately pins `manifest/v2c_patch.diff` at 75f5bab8. PINS is now
  checked line by line after it is written (75f5bab8 only on that line; `patch.diff` at 11cb23e8). Found by the seal
  negative control.
- `test_mem_section.py`'s stand-in for `docker exec` first ran the launcher's `pkill -9 -f wgs_build_child` on the host,
  which killed the harness's own bash. On the box that command runs inside the container; the stand-in now logs it.
