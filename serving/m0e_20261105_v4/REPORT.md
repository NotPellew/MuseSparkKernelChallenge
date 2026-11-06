# M0e v4: harness fixes for Sol's FIX FIRST review of v3 (written 2026-11-06, `date -u` 09:17 UTC; NOT RUN on the box; SEALED 09:16 UTC)

**State.** **Sealed at 09:16 UTC** (section 8), after every suite passed on the final bytes (section 6).
- Every blocker (B1-B5) and every listed suggestion is fixed. Each fix has a fixture that failed on v3's code first
  (section 2). Nothing is left unfixed (section 1).
- **Patch unchanged:** md5 `6afbe2f6bdd6579f4c71f4873abf3877`, byte-identical to v2's and v3's (`tools/seal_v4.py`
  refuses otherwise). Device-code identity: `prove_device_code.py` IDENTICAL on the final tree.
- **The stage 3 scorer changed for the first time since v2.** Its record validation is tightened (B1 and two
  suggestions); its bounds, gates, items, order and verdict table are v2's. `seal_v4.py` checks every production
  constant against v2's by AST.
- **Nothing starts on the box.** A start needs:
  - Yannic's GO;
  - his ruling on the requested numerics-only exemption (PREREG section 9);
  - his budget decision (PREREG section 7);
  - reviews of these exact bytes.

**Scope:** local only, CPU only. Not used: the box, `okc`, git writes, the VM, the GPU. One short CPU-only container ran
in the judge image, as T3 allowed (section 4). Not modified: `serving/m0e_20261105/` (v1), `_v2`, `_v3` and
`serving/tools/`; `seal_v4.py` verifies all three seals. Two forks of this session (fork A: B1, B2 and the finalizer;
fork B: B3-B5 and the operator suggestions) built in parallel. I reviewed their diffs and receipts, added the
shutdown release (B3e/f), and did the integration: path rename, PREREG, seal tool, ruff, the final suite run and the
seal.

## 1. Sol's findings and what was done

| # | Sol's finding (`../m0e_20261105_v3/REVIEW_harness_sol.md`) | v4 change | proof (MEASURED; before = v3's code) | status |
|---|---|---|---|---|
| B1 | stage 3 scorer certifies a defect the gate rejects: \|excess\| in D and detection, no non-negative domain; an extra `items_done` tag passes | excess and mixed are norms, so a negative value anywhere (clean, either defect statistic, mixed clean or mutant) is INVALID; excess detection is one-sided (>= bound), only bias uses \|x\|; the completed inventory must equal the planned one (an unplanned tag is INCOMPLETE, v2's table) | `fixtures_scorer.py` V1-V8d, 22 new: v3 59/75, then 75/75. Sol's two mutations (L17.r0 main K-scale16 excess -0.024; all excess defects negated): v3 PASS, v4 INVALID. L999.r0 in `items_done`: v3 PASS, v4 INCOMPLETE. Positive-excess controls at the bound: PASS; just below it: FAIL | fixed |
| B2 | stage 2b package proof skips renamed workers, accepts unreadable maps, trusts the aggregate, never checks stock `.so` hashes | rule (a)-(f) with T3's additions (PREREG section 2): readable evidence; python PYTHONPATH; stock carries none on any process; renamed workers None = not readable, a wrong value fails; exactly one scheduler mapping its arm's `.so`; aggregate = raw maps; `.so` md5 = image's in both arms | `fixtures_stage2b.py` K1-K9, 13 new: v3 48/60, then 60/60. Sol's three mutations: v3 STAGE 2 PASS, v4 package findings. The happy path now carries real-shaped processes. `test_stage2b_arm.py` D1-D3: 12/14, then 14/14 | fixed (limits in section 3) |
| B3 | an early launcher exit or a killed launcher leaves the idle flag; the live idle script was never read | the guard starts its own identity-bound expiry releaser at acquisition (HARD_END + 900 s, own session); it also releases on SIGTERM (guest shutdown, my addition); the early EXIT trap starts the 900-s delayed release; the session saves the VM's `/usr/local/sbin/okc-idle-check` and STOPS before the launch unless it is one of the two known versions | `test_idle_guard.py`: fork B's B3a-d, S4, S5, Q1 25/31 on v3, then 31/31; my B3e/f 26/33 on v3 and 31/33 on fork B's bytes, then 33/33. Both real check scripts. `test_operator_paths.py` B3r0-3 | fixed; residual: a hard power-off without SIGTERM (PREREG section 1) |
| B4 | the release call can push stop attempt 1 to S+4680; a late entry issues an unshortened stop and watches past S+5080 | retries end RELEASE_TIMEOUT early; the release is clipped to end by S+4660 and skipped after it; no session stop at or after S+4835 and no status read past S+5080, also on entry; SESSION_DIFF.md updated | `test_stop_plan.py` C10-C13 (the enclosing `cleanup()` with a fake clock), F10-F12, R2, R3: v3 19/27, then 27/27. Sol's case: attempt 1 at S+4680.2 on v3, S+4660.0 on v4 | fixed |
| B5 | a stage 2b negative (`m0e2b_` receipt) becomes operator error 90 | the inspection takes the launcher's recorded containers (`batch_env.txt` `container_2b`, `container`) by their exact name schemes and asks the daemon about each; the launcher's exit stays the session's | `test_operator_paths.py` B5a-f: B5a 90 on v3, then 20; a name outside the scheme and an unrecorded container still give 90 | fixed |
| S | NaN in an unselected defect statistic passes | both statistics must be present and finite: INVALID otherwise | V-set: v3 PASS, then INVALID | fixed |
| S | an arbitrary AdmissionRejected witness passes | witness exactly "AdmissionRejected: mixed routes: " + one of `mixed_statistic`'s three messages, value null; else INVALID | V-set: v3 PASS, then INVALID | fixed |
| S | the finalizer accepts negative / infinite bounds and needs no PASS | refuses unless both bounds are finite and > 0 and the run is a verified stage 3 PASS (`--results`: the artifact is that run's frozen bytes, its summary says PASS, and the sealed scorer rerun on a private copy returns PASS); `finalize`, `new_file_text` and `blob_id` stay AST-identical to v2's | `test_finalizer.py` F1 ×4, F2 ×4: on v3 the real CLI finalized a negative, an infinite and a zero bound and a FAIL run's artifact (exit 0); v4 21/21 | fixed |
| S | a separately mounted Docker data root is not checked | `remote_preflight.sh`: if it is on a filesystem not already checked, at least 5 GiB free (a chosen floor, not a measured need) | `test_operator_paths.py` P1a/b, stubbed | fixed |
| S | an existing symlink with a wrong target is not corrected | `run_m0e.sh:131`: replaced unless `readlink` equals the manifest's target | L2 | fixed |
| (mine) | the stray `read` stderr line, rehearsal 3 | `{ read ...; } 2>/dev/null` in `run_m0e.sh` `stop_fetcher` and in `idle_guard.sh stop` | L1, Q1 | fixed |
| Sol | the exemption wording sounds unconditional; v2's "no second arm" applies only to stage 3 | PREREG section 9: requested, pending Yannic; stage 2b has stock controls for output comparison only; no stage makes a performance claim; seconds are diagnostics; the launcher comment reworded | text | done |
| Sol | SESSION_DIFF.md's inherited list is stale | rewritten for v4's deadlines and calls; its diff count corrected (v3's copy understated it) | text | done |
| T3 | PREREG budget: rehearsal facts only where they apply | section 7 uses H200 receipts only; rehearsal 3's warm start only "supports" the cache assumption | text | done |

**Not changed, as noted by Sol, not requested:** `fixtures_scorer.py` still builds Part A's artifact with the scorer
itself (as the launcher does). The suite is therefore no independent oracle of the calibration formula. Sol's
arithmetic check matched it.

## 2. Proof that the new fixtures failed on v3's code first (MEASURED, `tests/out/fail_first/`)

Every "before" log shows the md5 of each code file under test, equal to v3's MD5SUMS entry. The "after" log runs the
same fixtures on the fixed code.

| receipt | code under test before | before | after |
|---|---|---|---|
| `A_B1_*` | `box/m0e_score.py` 9e4df9d4 (= v3) | 59/75, exit 1 (16 FAIL) | 75/75, exit 0 |
| `A_B2_*` | `box/stage2b_score.py` 15b4882f (= v3) | 48/60, exit 1 (12 FAIL) | 60/60, exit 0 |
| `A_ARM_*` | `stage2b_score.py` 15b4882f, `stage2b_arm.py` 323aad94 (= v3) | 12/14, exit 1 | 14/14, exit 0 |
| `A_FIN_*` | `tools/finalize_bounds.py` f774510a (= v3) | every new case fails, exit 1; v3's real CLI finalized bad bounds and a FAIL artifact | 21/21, exit 0 |
| `B_B3_*` | `idle_guard.sh` 85500b4e, `run_m0e.sh` b2ec9890, `stop_plan.py` 6a7e57b4 (= v3) | 25/31, exit 1 | 31/31, exit 0 |
| `B_B4_*` | `stop_plan.py` 6a7e57b4, `session.py` 49f4d73d (= v3) | 19/27, exit 1 | 27/27, exit 0 |
| `B_B5_B3r_P1_L_*` | `session.py`, `stop_plan.py`, `remote_preflight.sh` 2e736cb7, `run_m0e.sh` (= v3) | 10 FAIL, exit 1 | 22/22, exit 0 |
| `P_B3shutdown_*` | `idle_guard.sh` 85500b4e (= v3, swapped in temporarily), then fork B's 3521719c | 26/33 and 31/33, exit 1; B3e and B3f fail on both | 33/33, exit 0 |

## 3. B2 on real evidence: rehearsal 3's receipts rescored (MEASURED, no GPU; `tests/out/rescore_rehearsal3/`)

- **How:** v3's and v4's stage 2b scorers each ran on their own `/tmp` copy of rehearsal 3's real results, comparing
  every arm gate and the final score with the original records.
- **Package findings:** none in any arm, in the original, under v3's scorer and under v4's scorer.
- **v4 vs v3:** v4's findings equal v3's on the same copy, once paths are normalised.
- **The 6 original findings are all still present and unchanged:**
  - the launcher wrapper ×3;
  - the patched arm's summary line and its 0 of 2 `_check_ep` refusals;
  - MemAvailable below 180,000 MiB.
- **The verdict stays** "STAGE 2 FAIL (output match: not informative; not agreement evidence)".
- **A copy artifact, not a v4 change:** both scorers add client-command findings on the copies, because the expected
  `--save-ids` path embeds the results dir, which moved.
- **Rule (a)-(f) on the real records:**
  - (a) all 4 processes per arm readable;
  - (d) exactly one scheduler per arm (pids 309, 745, 932), each mapping its own arm's TreeCore `.so`;
  - (e) the aggregate equals the raw maps;
  - (f) md5 f9ad0301 equals the image's.

**What the package proof shows and what it doesn't:**
- On the H200, the scheduler's own maps (d), together with condition 3's `_check_ep` refusal and summary lines from the
  scheduler, prove that the patched Python ran there. On this PC's receipts, those log findings stay as predicted,
  because the card is not SM90.
- The renamed workers' environment cannot be read after setproctitle (section 4), so it proves nothing either way.
- The detokenizer maps no package file in either arm, so nothing shows its package.

## 4. setproctitle in the judge image (MEASURED, `tests/out/setproctitle_image_probe/`)

- **The run:** one container, CPU only (`--network none --memory 2g`, no `--gpus`), 2026-11-06 08:30:50-08:30:53 UTC,
  image `lmsysorg/sglang:dev-muse-spark-open` (id `sha256:8cfc5a72cb29...`). It was removed (`--rm`), and none was left.
  Before it ran: no GPU process and no container (MEASURED).
- **Setup:** the image's own setproctitle is 1.3.7 (`/opt/sglang/lib/python3.12/site-packages`). A spawned child was
  started with PYTHONPATH set.
- **Result:**
  - before `setproctitle('sglang::scheduler')`, its `/proc/<pid>/environ` held `PYTHONPATH=/tmp/fake_overlay/python`;
  - after it, `/proc/<pid>/environ` held no PYTHONPATH, while the child's own `os.environ` still had it.
- **The same on the host:** setproctitle 1.3.7 behaves identically.

So the cause of rehearsal 3's None values is MEASURED, not CLAIMED.

## 5. Other integration work

- **Path rename:** `m0e_20261105_v3` became `_v4` in 18 files: launcher, detached launcher, session, sync list, pin
  check, tests and tools. The job labels in `flow.sh`, `idle_guard.sh`, `run_m0e.sh` and `verdicts.py` changed the same
  way. `test_stop_plan.py`'s launcher-path check now also refuses `m0e_20261105_v3` (stricter).
- **The idle guard's state file keeps its name `NO_IDLE_SHUTDOWN.m0e3`,** on purpose: a v3-era leftover is then
  recognised and restored.
- **Seal tool:** `tools/seal_v4.py` replaces `seal_v3.py`. It refuses unless:
  - the patch, probe, manifests, qualifier and docs equal v2's;
  - the scorer's production constants and the finalizer's core functions are AST-identical to v2's;
  - v1-v3 match their seals.
- **Ruff 0.15.1:** the wheel was downloaded into the work dir and run from there, sha256 `4ab064052c31ddda...` as in v2.
  - `ruff check --select=F401,F821,F823,UP037` passes on all 28 Python files, after I removed 4 unused imports that v3
    already had.
  - `ruff format --check` would reformat 25 of 28. The packet's own Python was never ruff-formatted (v3: 24 of 27), so
    it was not applied; the patch's Python is v2's format-clean bytes.

## 6. Tests on the final bytes (MEASURED, `tests/out/`, CPU only, one at a time, 2026-11-06 09:09:52-09:15:36 UTC)

| suite | result | exit | v3 |
|---|---|---|---|
| stage 1: `check_patch.py --selftest`; `check_patch.py patch.diff`; `tests/make_tree.sh` | PASS; CLEAN, 245,128 / 409,600 B; applies | 0, 0, 0 | same |
| `fixtures_cpu.py` (full) | 89/89 in 75 s | 0 | 89/89 |
| `prove_device_code.py` | IDENTICAL | 0 | IDENTICAL |
| `dryrun_probe_cpu.py` | OK: path problems [], defects 10/10, mixed True | 0 | OK |
| `test_finalizer.py` | 21/21 | 0 | 13/13 |
| `fixtures_scorer.py` (stage 3) | 75/75 | 0 | 53/53 |
| `fixtures_stage2b.py` | 60/60 | 0 | 47/47 |
| `test_stage2b_arm.py` | 14/14 | 0 | 10/10 |
| `dryrun_flow.py` | 28/28 | 0 | 28/28 |
| `test_stop_plan.py` | 27/27 | 0 | 18/18 |
| `test_idle_guard.py` | 33/33 | 0 | 24/24 |
| `test_operator_paths.py` (new) | 22/22 | 0 | - |
| `bash -n` (8 files), `ast.parse` (28 files) | no error | 0 | |
| ruff 0.15.1 `check --select=F401,F821,F823,UP037` | All checks passed | 0 | 4 unused imports |

Details and logs: `tests/out/RUN_STATUS.md`.

## 7. Budget (PREREG section 7; GPU-min = arithmetic of CLAIMED durations)

| row | GPU-min | vs 33.28 left | vs Yannic's 9-12 |
|---|---|---|---|
| expected (stock_a cold, the others warm) | 21.60 to 24.27 | below, by 11.68 to 9.01 | about twice |
| patched cold too | 26.65 to 29.32 | below, by 6.63 to 3.96 | above |
| every arm cold | 31.70 to 34.37 | below by 1.58 to above by 1.09 | about three times |
| bounded a: attempt 1 succeeds | 78.25 | above, by 44.97 | above |
| b: attempt 2 succeeds | 80.40 | above, by 47.12 | above |
| c: the fuse's stop succeeds | 81.15 | above, by 47.87 | above |
| d: the fuse's stop to its timeout | 83.67 | above, by 50.39 | above |
| e: watching ends | 84.67 | above, by 51.39 | above |

- **Against v3:** the expected rows are +0.07 min, from the two new SSH calls (CLAIMED about 4 s). The bounded rows
  have the same values. a and e are now enforced on our own commands (B4).
- **No rehearsal time enters the table.** The 5070 Ti's 141 s cold and 21-23 s warm are that card's numbers.

## 8. Seals (MEASURED, `tools/seal_v4.py`, 09:16 UTC; both verify with `md5sum -c`)

- PREREG `6206b30d615ffbf7b6cd5c9b2c746e7d`
- PINS `8635dda45e3a21becd39d77377eec186` (39 lines)
- MD5SUMS `40bde761b2e191f634032ac118cf868b` (50 files)
- Patch `6afbe2f6bdd6579f4c71f4873abf3877`, byte-identical to v2's and v3's.
- `md5sum -c` of PINS and of MD5SUMS: OK. v1, v2 and v3 match their own seals: OK.
- `tools/seal_v3.py` is not in v4; it would seal with v3's rules.

## 9. Housekeeping

- The work dir `/tmp/m0e4_EoYc4N` holds the forks' and my temp files, the ruff wheel, the tree and the receipt copies.
  It is deleted at the end; nothing else was deleted.
- No `__pycache__` in the packet; the seal tool checks this.
- No container, GPU process or guard test process is left (MEASURED).
- **A routing error of mine, reported to T3:** two messages, the rehearsal 3 "GPU is free" note and the first B2 report,
  went to the Thalvi coordinator session. From now on I report only in my replies.

## 10. Remaining unverified

- **The H200 run itself:**
  - the patched arm on SM90, with condition 3's refusal and summary lines from the scheduler;
  - every H200 duration;
  - the cache carry-over on the H200;
  - the real stage 3 chain under this driver.
- **The live VM:**
  - which idle-check version is live (the session's receipt reads it first, and stops on neither);
  - real SSH timing;
  - the cloud's stop latency;
  - that a guest shutdown delivers SIGTERM to the releaser before `/home` unmounts (CLAIMED; a hard power-off would
    not).
- **Whether the box's image matches the probed image id** (the preflight records it).
- **Yannic's decisions:** the numerics-only exemption, the budget, and the GO.
