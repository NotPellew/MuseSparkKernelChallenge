# ev1: a report-only evidence job for v2c 75f5bab8 (Sol's B1 and B2), on v23's CLEAN harness

Written 2026-11-12 (`date -u` 09:40 UTC) by the implementation sub-agent (Opus 5.5) for T3.

- **Not run:** no VM, vmctl, okc, git write, operator prep or image pull.
- **CPU and local-GPU work:** in dev-jobs `20261112T084005-m0e-ev1-build-2b8afd58ff71` and
  `20261112T091730-m0e-ev1-fixtures-0109f8993509`.
- **The full runner** ran from a private copy (`tools/make_mirror.sh`), so this packet's files were not written by it.

MEASURED = run or read here (file named); CLAIMED = inferred (basis given). PREREG_ev1.md is the full pre-registration.

## 0. Result

- **Sealed at 09:37:23 UTC:**
  - PREREG `537e4afbaaea6ceae082c69263d3d7f4`
  - PINS `19017acce8672c0b37720cf6394dcefc` (49 lines)
  - MD5SUMS `227b912ad0e76d327c10c0b4d9e59933` (71 files)

  `tools/seal_ev1.py --check` reproduces all three (09:52:50Z). v23's seals still verify, and v23 is unchanged.
- **Runner** `tools/run_tests_ev1.sh`: **EV1_SUITES PASS (30 of 30)**, run from a private copy (09:38:16-09:52:28 UTC).
  Logs are in `tests/out/run_final/`.
- **GO:** Yannic, 2026-11-12 ~08:08 UTC (PREREG section 0, `DECISIONS.log.t3`): one start, after Sol's CLEAN review of
  the sealed job and the operator prep, spot < $3/GPU-h, cap 45 GPU-min, report only.
- **Not run:** nothing has run on an H200. Every Part 1 and Part 2 number from the box is still to come.

## 1. What each part measures and its verdict rules (PREREG_ev1.md sections 3-4)

### Part 1: the companion tests

One container runs three pytest runs with strict JUnit records:
- **cpu:** 72 cases;
- **gpu:** 141 cases (LUT, PRMT and SC6, 47 each) on the H200, with cold builds;
- **nc:** the negative control, the 47 SC6 cases on a tree whose E2M1 decode flips the sign of 2 of every 8 codes. It
  builds for sm_90a (MEASURED) and must FAIL; expected 33 failed, 14 passed (CLAIMED).

Verdict rules:
- **Part 1 is PASS** iff cpu PASS, gpu PASS and nc CAUGHT; FAIL if all three runs are complete; otherwise INCOMPLETE.
- A skip, any JUnit inconsistency, or a record or identity mismatch makes a run INCOMPLETE.
- Sol's four parser blockers are fixed: root totals refused, text-only leaves, a UTF-8-only document parsed by expat
  with every DTD, entity, PI and comment refused, and the container evidence reconciled.

### Part 2: matched memory

Two fresh processes, stock tree and then patched tree, each build the real 60 NVFP4 experts layers of EP8 rank 0 from
the 54.36 GB of fetched real slices.

Recorded per phase (torch allocated / reserved, their peaks, and NVML used and its peak):
- P1: after the load;
- P2: the hooks' peak and the state after (stock: the Marlin repack; patched: admission);
- P2e: after `empty_cache`;
- P3: the CUDA-graph capture of the MoE chain at the 74 prefill sizes this image captured (MEASURED) and the 20 decode
  / verify sizes (CLAIMED from source);
- P4: replays and one eager chain at 16384 tokens.

The score is patched minus stock per phase, WITHIN below 2,000,000,000 B and OVER at or above. Also derived:
persistent, transient and graph-pool bytes. COMPLETE requires both arms complete under the pre-registered sizes; there
is no gate.

Bounds and the judge's likely measure (CLAIMED) are in PREREG_ev1.md section 3. KV is sized after capture to 85 %, so
the steady state shows about 0 delta, and the P2 peak is reached while tens of GB are free.

## 2. Files against v23

Every claim below is proven by `tools/seal_ev1.py` (P1-P10). `tools/ev1_vs_v23.diff` is the regenerated diff of every
derived file, and the seal checks it.

| kind | files |
|---|---|
| **v23's bytes** (P3, 14) | `box/idle_guard.py`, `box/realprobe_297e54fd.py` (7fc77198), `box/stage2b_handoff.py`, `box/operator/host_memory.sh`, `box/operator/paths.template.json`, the 3 base manifests, `manifest/tree_m0e.md5`, `manifest/image/*` (3), `patch.diff` (= v2c's, P1), `tests/make_tree.sh` |
| **v23's, changed only as stated** (P4) | `box/operator/session.py`: 2 paths. `box/detached.sh`: its launcher. `box/operator/stop_plan.py`: `LAUNCH_WINDOW` 3520 → 990 only (AST). `remote_preflight.sh`: the image-config path and the absent-image marker. `check_pins.template.sh`: the packet and seal names. |
| **v23's, rewritten** | `box/run_ev1.sh`: from `run_m0e.sh`; preflight, gate, helpers, cleanup, traps and 2a are kept, with the labels companion / memory, no pull, and three trees. `box/flow.sh`: report-only order. `box/operator/SYNC_FILES.txt`: ev1's list. 4 tests re-pointed: `test_helper_cleanup` (anchors), `test_stop_plan` (ev1's numbers), `test_idle_guard`, `test_operator_paths`. |
| **new: box** | `ev1_mem.py` (the probe), `ev1_companion.py` (the strict parser), `ev1_mem_score.py`, `ev1_summary.py`, `companion_args.sh` |
| **new: companion** | the 8 files + `pytest.ini` (P5: 7 byte-identical; the quantization file ported, see section 5) |
| **new: manifest** | `fetch_plan_ev1.json` (P7), `nc_mutation.diff` + `nc_tree.md5` (P6), `companion_tests.md5`, `companion_{gpu,cpu,nc}_cases.txt` (141 / 72 / 47, collected in the image) |
| **new: tools and tests** | `make_plan_ev1.py`, `collect_inventory.sh`, `compile_check.sh`, `make_mirror.sh`, `run_tests_ev1.sh`, `seal_ev1.py`, `ev1_vs_v23.diff`; `fixtures_companion.py`, `mutation_companion.py`, `fixtures_mem_score.py`, `dryrun_flow_ev1.py`, `mem_dryrun_local.py`, `launcher_parts_local.py`, `seal_nc_ev1.py`, and `fixtures/` (6 real recordings from the judge image) |

Not carried over from v23: stage 2b and stage 3 (the probe, the scorers, the overlay, the tiny tools) and their tests.

## 3. Runner

`tests/out/run_final/SUMMARY.txt`, all MEASURED. Each suite needs exit 0 and its pass line; each control (ff_) needs a
nonzero exit and its refusal line.

| suite | result |
|---|---|
| seal_check / plan_regenerates / syntax / ruff (F, E9) | pass |
| make_tree (14) / base_tree (6056) / nc_tree (14) | pass; ff: nc_tree.md5 refuses the clean tree and tree_m0e.md5 refuses the NC tree |
| inventory (collected in the image) | 141 / 72 / 47 = the manifests |
| cpu_companion_v2c (judge image, CPU) | **72/72** |
| ff: import port only / unported | 6 failed (exit 1) / import error (exit 2) |
| compile_clean / compile_nc (nvcc 13.0, sm_90a, SC6) | both build: b3a158ce 2,603,328 B / c7966bbe 2,639,168 B |
| fixtures_companion | **27/27**, incl. FF1-FF3: companion v3's parser reads Sol's three cases (outer totals, a failure nested in system-out, the UTF-16 DTD) as "gpu: PASS, 141 passed"; ev1's reads them INCOMPLETE |
| mutation_companion | **358 mutants, 344 change status, 0 read PASS/CAUGHT outside the whitelist, 14 neutral intact, 0 crashes** |
| fixtures_mem_score | 22/22; ff: without the integer rule, M16/M17 read COMPLETE |
| dryrun_flow_ev1 | 6/6; ff: without `|| true`, D3 fails |
| test_stop_plan | 29/29; ff: v23's stop plan breaks E2 (86.17 > 45) |
| test_operator_paths / test_idle_guard / test_helper_cleanup (real docker) | 35/35 / 105/105 / **26/26** (H1-H9, S1-S4, G0-G8, R5, R6, N1, N2 on run_ev1.sh) |
| mem_dryrun_local (this PC's GPU, sm_120, 2 synthetic layers) | both arms complete; the scorer reads the real records |
| launcher_parts_local (the launcher's own text, real docker, this PC's GPU) | **8/8**: identity records; cpu PASS 72; gpu and nc INCOMPLETE (skips, as off-H200); both memory arms from the right trees; cleanup VERIFIED; the create records exact |
| seal_nc | **15/15**: 13 mutants each refused, naming its claim |
| seal_check_after | pass |

**Bugs found and fixed while building (MEASURED, each with its control):**
- **The flow:** under `set -e`, a failing pytest run would end the launcher before Part 2 (dryrun D3).
- **The memory scorer:** a missing or non-integer measure did not make Part 2 INCOMPLETE (M16/M17).
- **The seal:** a sync line naming `tests/out/` was not refused by P9 when that directory is absent (seal_nc N3;
  `tests/out/ff_seal_p9_prefix.log`). The seal as a whole still refused it through S1/S2.
- **The compile check:** its first version could exit 0 without compiling (no `-i` on `docker run`).
- **The runner:** the companion tree layout was wrong. r1 (`tests/out/run_r1_superseded/`) failed on it and on the P9
  item, so r2 is the record.

## 4. Expected and cap GPU-min

- **The cap is 45 GPU-min.** The stop plan's rows a-e are 36.08 / 38.23 / 38.98 / 41.50 / 42.50 GPU-min, and the last
  local command is by S+2640 = 44.0 GPU-min (`tests/test_stop_plan.py` C2b / E1 / E2; MEASURED arithmetic).
- **Box windows:** the box's hard end is S+2040, its stage end 120 s earlier, and the companion part ends by launch + 960.
- **Expected about 18-30 GPU-min (CLAIMED).** v23's clean session took 12.53 GPU-min with a 7-min box run (MEASURED, T3);
  ev1's box run is about 15-20 min:
  - section 2a: 1 min;
  - Part 1: 6-9 min (three cold builds at about 65 s each, MEASURED in v23; the NC is one more);
  - Part 2: 6-9 min (patched admission about 2.7 s per layer, MEASURED in v23; the fetch, about 3 min, overlaps Part 1).

## 5. Decisions I made

- **The quantization companion needed a fixture port beyond Sol's import port.** With only the import port, 6 of 72
  cases fail on v2c (MEASURED, `tests/fixtures/real_cpu_fail6_importonly.*`). v2c's C1 update policy reads the layer's
  model configuration, and the file's fake 4-expert layer has none. I added the configuration `MuseSpark1xFp4Experts`
  sets at EP8 (6 lines) and changed no assertion. Result: 72/72 (MEASURED). Both reviewers should look at this.
- **The negative control is a sign flip of 2 of every 8 E2M1 codes**, not a scaled global scale: the post-expert RMS norm
  cancels any uniform per-expert scale exactly. I chose SC6 (the format real weights use) and 47 cases, to fit the cap.
- **EP8 rank 0, all 60 layers.**
- **The prefill sizes are the 74 this image captured (MEASURED); the decode sizes come from source (CLAIMED).**
- **One graph pool**, as 297e54fd's global pool. Captures run largest first.
- **No pull:** an absent image is exit 2.
- **The disk floors are v17's** (100 GiB on /var/tmp).
- **Part 2 runs whatever Part 1 found** (decision F). `comp_run ... || true`: a FAIL is a result, never a stop (the flow
  dry run's D3 found that `set -e` would otherwise end the launcher).

## 6. Risks

- **The GPU companion has never run on an H200;** a FAIL is a finding, not a job error.
- **The P2 (admission) peak delta will most likely be OVER +2 GB** (v23: 4.82 GB peak per item, against stock's repack;
  CLAIMED). The steady state should be about 0 because KV is sized after capture (CLAIMED from 297e54fd's source). The
  judge's interval is unknown.
- **The decode sizes come from source.** DFlash's draft model is not checked for NVFP4 experts layers.
- **A build child that opens a CUDA context** would show on NVML; on 8 ranks it could pile up on GPU 0 (CLAIMED risk,
  recorded).
- **The fetch is 54.36 GB, 3x v23's;** throttling would make Part 2 INCOMPLETE, never wrong.
- **The NC's 33 / 14 split is CLAIMED;** CAUGHT needs only at least one `<failure>` in a consistent FAIL.
