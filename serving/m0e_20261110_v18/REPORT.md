# M0e v18: v17 plus Sol's two QA fixes (B1 helper containers, B2 disk floors)

Written 2026-11-10 (`date -u` 21:22 UTC) by the implementation sub-agent (Opus 5.5) for T3. Sol's QA of v17
(`serving/m0e_20261110_v17/REVIEW_v17_sol.md`) was FIX FIRST on two items; v18 = v17 + those two fixes only. v17's sealed
files are unchanged. No VM, no vmctl, no okc, no git write, no operator prep. CPU work in dev-job
`20261110T204735-m0e-v18-build-ef801dd94f24`; the real-docker tests ran the pinned image without a GPU and `--network none`.
MEASURED = run or read here (file named); CLAIMED = inferred (basis given).

## 0. Result

- **Sealed 21:20:34 UTC:** PREREG `c39d2b4aafd41ba6ea0c4d52ddf9e0d4`, PINS `90f7158a0613e8b6c1e2c94405135187` (43 lines),
  MD5SUMS `022a6325e558fa7593bd78b1da1813d1` (57 files). v17's seals unchanged (b1ee1dcd / 11df2856 / e40a8eb3).
- **Runner** `tools/run_tests_v18.sh`: **exit 0, 32 of 32** (`tests/out/run_final/SUMMARY.txt`, 21:06-21:20 UTC).
- **Seal negative control** (`tests/out/seal_negative_control/`): **13/13**: the clean mirror reproduces the three md5s;
  7 mutants (cleanup without the helper test, the tree copy unnamed again, the session inspection without helpers, the
  Docker floor at 5 GiB, the stage 3 window, an undeclared file, the diff) are refused, 5 of them again with the diff
  regenerated (the semantic checks alone).
- **GO:** carried over under the standing rule (same md5 79ee7d9d, same conditions; PREREG section 0, DECISIONS.log.t3);
  the start waits for Sol's QA of the sealed v18 packet and the operator prep.
- **GPU-min ceiling: unchanged** (86.17; deadlines are v17's / v16's).

## 1. Changed lines (the full diff: `tools/v17_to_v18.diff`, 466 lines; the seal refuses any other change)

**B1, `box/run_m0e.sh`:**
- `:149-151`: `C2AW="m0e2aw_$$_<epoch>"`, `C2AT="m0e2at_$$_<epoch>"` (the C2B scheme), written to
  `00_image/helper_containers.txt` before either starts.
- `:152-162` `helper_gone NAME`: `docker rm -f` by name, then `docker ps -a -q --filter name=^NAME$` must be empty (gone, not
  stopped), up to 5 tries 1 s apart, each step clipped to the hard end.
- `:163-178` `run_helper NAME CAP LOG ARGS -- CMD`: `docker run --rm --name NAME`, KILL timeout on the client (the cap,
  clipped) AND inside the container (cap - 5 s), then `helper_gone` whatever the exit; not gone = 97 (section 2a refuses).
- `:218-224` `cleanup()`: `helper_gone` for both names on every exit and signal path, `00_image/helpers_final.txt`; cleanup
  is verified only when both are gone, else exit 6 (CLEANUP NOT VERIFIED).
- `:271-278`: the write test and the tree copy run through `run_helper` (were unnamed `bounded ... docker run --rm`).
- `:295-296`: `batch_env.txt` gets `container_2a_write` / `container_2a_tree`.
- `:11-14`: header comment.

**B1, `box/operator/session.py:269-271`:** the post-run inspection reads both helper names from `batch_env.txt`, requires
the exact scheme and the stage 2b container's launcher pid, and asks the daemon for all of {receipt container, stage 2b,
both helpers}; one still listed, or a record without them, is `CLEANUP_NOT_VERIFIED` (exception path: operator_error,
exit 90, then HOLD_START restored and the VM stopped, as for any exception).

**B2, `box/operator/remote_preflight.sh:67-89`:** one block `# >>> disk floors`: /var/tmp 100 GiB, repo 5, /tmp 5, Docker's
data root 45; every filesystem must hold the SUM of the floors of the paths on it (no floor skipped or counted twice).
The VM's one filesystem needs 155 GiB (285 GB = 265 GiB free on 2026-11-09, MEASURED by v16's preflight).

**Docs:** PREREG section 0 (v18, incl. the carried-over GO), `SESSION_DIFF.md` section 18, `DECISIONS.log.t3` (outside
the seal). **Tests:** `test_helper_cleanup.py` (new), `test_operator_paths.py` (B5g-B5j, P1 per-filesystem cases incl.
Sol's), `test_image_section.py` (stub takes `--name` / the inner timeout / `rm` / `ps`; I14), `test_stop_plan.py` (C3b
counts the helper checks), `image_dryrun.py` (the helper definitions; `df` stubbed, see section 4). **Tools:**
`run_tests_v18.sh`, `seal_v18.py`, `v17_to_v18.diff`.

## 2. Fail-first: Sol's two cases (MEASURED)

| case | on v17 | on v18 |
|---|---|---|
| B1, real docker: the write-test helper outlives its 8-s client timeout (it sleeps 40 s) | FAIL: exit 2, cleanup `verified: true`, 1 container still running (Sol's case) | OK: exit 2, verified, 0 left |
| B1: the same for the tree copy | FAIL: same | OK |
| B1: as above with `docker rm` a no-op (unremovable helper) | FAIL: exit 2, verified, 1 left | OK: exit 6, `PRESENT_OR_UNKNOWN`, cleanup NOT verified |
| B1 control: no slow helper | OK | OK: exit 0, verified, 0 left |
| B1, session inspection (`test_operator_paths.py` B5g-B5j): a helper still listed / no helper names / another pid | FAIL x4 (v17's session keeps the launcher's code or 0) | OK x4 (90, CLEANUP_NOT_VERIFIED / refused) |
| B2 (`test_operator_paths.py` P1b): Sol's mixed-device case, /var/tmp alone 200 GiB, Docker + repo + /tmp 6 GiB | FAIL: accepted | OK: refused |
| B2: one filesystem with 154 GiB; Docker on /var/tmp's filesystem with 144 GiB | FAIL x2: accepted | OK x2: refused (needs 155 / 145) |

Every labelled test container was force-removed afterwards and its absence checked (0 left on the daemon).

## 3. Suites (MEASURED, `tests/out/run_final/`)

| suite | result |
|---|---|
| patch md5 / check_patch selftest / CLEAN / make_tree + 14 md5s / base manifests | pass / pass / pass / 14 / 6,062 + 6 + 6,056 |
| fixtures_cpu / dryrun_probe_cpu / schema / device proof | 93/93 / OK 10/10 / 8/8 / IDENTICAL |
| fixtures_scorer / fixtures_stage2b | 126/126 / 115/115 |
| mutation_scorers | s3 74,327, 364 whitelisted PASS, **0 outside, 0 crashes**; s2 7,112, 214, **0, 0** (v16's / v17's counts) |
| test_stage2b_arm / dryrun_flow / test_stop_plan / test_idle_guard | 14/14 / 29/29 / 29/29 / 105/105 |
| test_operator_paths | **34/34** (v17: 24; + B5g-B5j, P1 per-filesystem cases) |
| test_image_section | **17/17** (+ I14) |
| **test_helper_cleanup** (new, real docker) | **4/4** |
| image_dryrun (real image, CPU) | 6/6 |
| qualify_offline --help / syntax (8 sh, 31 py) / ruff | pass |
| fail-first: v16's scorers, patch, tree md5, base list; one CUDA byte | all refused (as in v17) |
| **fail-first on v17: ff_b1_helpers / ff_b1_session / ff_b2_disk** | **refused: 3 / 4 / 3 cases fail on v17** (section 2) |

MemAvailable 14-16 GiB before every heavy suite. The machine's load average was about 20 (other jobs): fixtures_cpu took
241 s (80 s in v17).

## 4. Deadlines, cap, GPU-min

- **No deadline changes:** `stop_plan.py` is v17's bytes (rows a-e 78.25 to 84.67 GPU-min, the last local command by
  S+5,170 = **86.17 GPU-min**, unchanged); expected 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate; the helper checks add
  about 1 s in the normal case).
- **Where the fixes' time comes from:** section 2a's worst case grows from 1,470 s to 1,780 s (2 x `helper_gone`, at most
  5 x (20 + 10 + 1) s), inside `LAUNCH_WINDOW`, out of stage 2b's slack (a launch at S+300 still ends section 2a by S+2,080,
  before S+3,610; stage 3's 960 s untouched; `test_stop_plan.py` C3b). `cleanup()`'s two checks lie in the existing 120-s
  reserve before the hard end, clipped like every cleanup step; a step left without time fails closed (exit 6).
- **B2's new cheaper failure path:** the VM's one filesystem with less than 155 GiB free is refused by the preflight,
  before the launch (about 2 to 3 GPU-min).
- **This PC's disk:** while building, the shared filesystem dropped to 1.7-37 GB free (other people's dev-jobs; not mine,
  not touched). `test_helper_cleanup.py` and `image_dryrun.py` D1 therefore stub `df --output=avail` to 250 GiB and record
  the real value; the floors themselves are tested by `test_image_section.py` I4 / I9 and `test_operator_paths.py` P1.

## 5. Remaining (unchanged from v17's REPORT section 5, plus)

- The helpers' inner `timeout` (cap - 5 s) is a backstop for a launcher killed outright; the tests exercise the name-based
  removal and verification, not the inner timeout (CLAIMED from coreutils behaviour inside the image).
- If the launcher stops before `batch_env.txt` is written (a refusal in section 2a), the session's inspection cannot read it
  and takes the exception path (90) as in v16 / v17: fail closed, labelled as an operator exception.
