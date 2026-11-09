# M0e companion job v3: the companion SM90 GPU test on ONE H200, rebuilt on the v16 harness (pre-registration; NOT RUN)

Patch **8c74d628c594bf6cc44854312005b360** (the one-build reshape; `patch.diff`, v16's bytes). The container's assembled CUDA
must be **b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9** (v16's pin). Written 2026-11-09 (`date -u` at
decision G: 18:41:58 UTC).

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate or a design intent.

## 0. Decisions

### Decision G (Yannic, 2026-11-09, AskUserQuestion; relayed by T3)

The time, as `date -u` printed it when the decision was recorded: `Mon Nov  9 06:41:58 PM UTC 2026`.

Verbatim:

> (G1) Stop fixing the report-only packet. Sol's re-check of v3 says FIX FIRST again (serving/m0e_reportonly_20261109_v3/REVIEW_sol.md: post-sweep host children survive COMPLETE, contradictory evidence still COMPLETE, operator/fuse timeouts without hard kill). Rebuild the job ON TOP OF the v16 main-job harness, which Sol rated CLEAN.
> (G2) Drop the decode rows. Only the companion GPU test runs.

**The GO, recorded as DECIDED under G** (T3's brief, verbatim): "Yannic's report-only GO (cap 30 GPU-min, spot < $3/GPU-h,
numerics-only exemption, its own start once sealed and Sol's re-check finds nothing to fix) applies to this rebuilt job.
Record it as decided under G."
- One H200 start for this job, once it is sealed and Sol's re-check finds nothing to fix.
- Spot strictly under $3/GPU-h (the session's price gate, v16's code).
- A cap of 30 GPU-min (section 5: every bounded row is below it).
- The numerics-only exemption (section 9).

**Superseded:** the report-only packets `serving/m0e_reportonly_20261109{,_v2,_v3}` are not fixed further and never start.
Their decode rows are dropped (G2). They are not edited.

### Companion v2: Sol's re-check of companion v1 says FIX FIRST (T3's brief, 2026-11-09; `date -u` at its start: `Mon Nov  9 07:42:48 PM UTC 2026`)

Sol's review: `serving/m0e_companion_20261109/REVIEW_sol.md`. The three blocking issues, as T3 relayed them:
1. `tools/desk_companion.py:152`: contradictory FAILED / ERROR summaries and off-inventory lines still give exit 0 and
   "141 passed".
2. `box/operator/session.py:26`: a command timeout leaves descendant processes running on the PC.
3. `box/operator/session.py:221`: the fuse's TERM-only timeout can hang indefinitely, so its status step never runs.

Recorded verbatim, as DECIDED:

> Issues 2-3 are inherited from v16. Fix them HERE only; never edit v16 (it already ran). Note in REPORT that any future main job must take the same fix.

> The GO carries over (standing rule).

**What v2 changes against companion v1** (`tools/seal_companion.py` proves it; everything else is companion v1's bytes):
- `session.py`: v16 plus exactly four hunks in two regions (section 1, Kind 3; `box/operator/SESSION_DIFF.md` section 18);
- the desk parser, its statuses and checks (section 4);
- the tests that cover them, and the seal tool.

### Companion v3: Sol's re-check of companion v2 says FIX FIRST; T3 decides STRUCTURAL fixes (2026-11-09; `date -u` at the start of the round: `Mon Nov  9 08:32:32 PM UTC 2026`)

Sol's review: `serving/m0e_companion_20261109_v2/REVIEW_sol.md`. The three issues, as T3 relayed them:
1. `tools/desk_companion.py:210`: concatenated off-inventory failures and truncated contradictory summaries are accepted
   as PASS.
2. `session.py:83`: successful commands can leave environment-cleared children alive without logging survivors.
3. `session.py:78`: an interruption during the timeout cleanup can leave children alive and bypass the session's stop
   sequence.

T3's decision (two rounds of edge cases in the same two places: change the design instead of patching), recorded verbatim
as DECIDED:

> **(A) Verdict from JUnit only.** The desk verdict comes ONLY from the JUnit XML, parsed strictly:
> - well-formed XML with a pytest root envelope;
> - exactly the planned 141-case inventory, each case once;
> - declared totals consistent with the cases;
> - each case's outcome element well formed.
>
> Combine it with the recorded exit code (exit 0 iff all passed) and the identity records. The text log must EXIST and be non-empty; it is attached as human evidence but NOT parsed into the verdict, so remove the log-consistency logic. PASS needs a consistent JUnit, exit 0 and all 141 passed. Any failed or errored case consistently recorded gives FAIL. Anything else gives INCOMPLETE. Keep the earlier JUnit fixtures and mutants; drop the log-parsing ones and say which.

> **(B) cgroup containment on the PC.**
> - Run each operator command in its own systemd transient unit or scope (`systemd-run --user --scope`, or a `--unit` per command with an exact name), so every descendant, including env-cleared or session-escaped ones, is inside that cgroup.
> - On timeout, interruption, or normal completion: stop or kill the unit, then VERIFY its cgroup is empty, or the unit is gone. A non-empty cgroup is a survivor finding.
> - Give the unit a hard runtime limit (RuntimeMaxSec or equivalent) inside the command's absolute deadline, so even an interrupted cleanup can't leave it running past its deadline.
> - The session's stop sequence must run regardless: catch and record interruptions, and use try/finally with the stop sequence in the finally.
> - Remove the environment-marker sweep and the session/pgid heuristics if the cgroup replaces them; P5 should then be closed. Check that it all works with this PC's user systemd. dev-job already uses `systemd-run --user`; see /home/yannic/.local/bin/dev-job for a pattern.
> - The fuse keeps its own independent timer unit, and its stop and status calls use the same contained runner with fixed bounds.

> The GO carries over.

**What v3 changes against companion v2** (`tools/seal_companion.py` proves it; everything else is companion v2's bytes):
- `session.py`: changes only inside three regions, the runner, the cleanup and the fuse (section 1, Kind 3;
  `box/operator/SESSION_DIFF.md` section 19);
- the desk parser, now JUnit-only (section 4);
- the tests that cover them, and the seal tool.

### Standing rules

- No timing claim.
- A failure is reported as written. No bound is widened and no run is repeated to turn a failure into a pass.
- The job's result is a report for Yannic and the reviewers. It is never a verdict on the patch (v16's stage 2b and
  stage 3 verdicts stand).

## 1. What the job is: v16 with only its stage step replaced

The job is v16's box job (`serving/m0e_20261109_v16/`, Sol: CLEAN, `REVIEW_v16_sol.md`). Every file is one of four kinds
(`tools/seal_companion.py` proves it and refuses otherwise).

**Kind 1: v16's bytes.** Files whose text is v16's, read with the packet path `m0e_20261109_v16` as
`m0e_companion_20261109_v3`:
- the operator templates (`check_pins.template.sh`, `paths.template.json`, `remote_preflight.sh`, `host_memory.sh`);
- `box/detached.sh`, `box/idle_guard.py`;
- `SYNC_FILES.txt`, so the sync and fetch machinery is v16's;
- the manifest of the tree build, `patch.diff`;
- `tests/make_tree.sh`, `tests/test_operator_paths.py`.

**Kind 2: the companion's bytes.** The companion PR's 8 test files (`serving/m0e_reshape_20261109_v4_companion/`, its
MD5SUMS) and a55ab7d5's `test/pytest.ini` (`git show a55ab7d5:test/pytest.ini`), under `companion/`, pinned by
`manifest/companion_tests.md5`.

**Kind 3: changed files** (the diffs against v16 are in `tests/out/diffs/`):

| file | what changed |
|---|---|
| `box/run_m0e.sh` | the stage step only. The header, the step caps, the HARD_END formula, one `batch_env` key, the copy of the companion files into the tree, section 4 (`comp_run`, `comp_stage` in place of v16's sections 3 and 4), the first lines of `final_verdicts`, and the unused `TINYT` line deleted. The seal tool proves everything else is v16's text: option parsing, watchdog, sections 0-2 (pins, GPU, preflight, results, the exact-a55ab7d5 tree build, `git apply`, `tree_m0e.md5`), container names, `stop_fetcher`, `cleanup`, the traps, the GPU lock, `final_cleanup`, the exit tail |
| `box/flow.sh` | `flow_main` = `comp_run; final_cleanup; final_verdicts` |
| `box/operator/session.py` (v3) | v16's text with changes ONLY inside three regions, and nothing else (the seal tool locates every difference: 7 difflib hunks). **The runner:** new `cg_root`, `cg_state`, `cg_procs`, `end_scope`, `run_scoped`; `cmd()` runs every command through `run_scoped()` (one systemd scope = one cgroup each; section 5), with the same signature, outputs and events, plus `interrupted`, `OPERATOR_COMMAND_SURVIVORS` and `OPERATOR_COMMAND_NOT_CONTAINED` events. **The cleanup:** v16's `cleanup()` split, statement for statement (AST-checked), into `cleanup_recover`, `cleanup_hold` and `cleanup_stop`, under a new `cleanup()` that records interrupts (`deferred`) and runs the stop in `finally`. **The fuse:** v16's prefix lines plus `fuse_call`, each call in its own scope, stop 180 s, status 60 s |
| `box/operator/stop_plan.py` | AST-identical apart from two assignments: `STAGE2B_CAP = 3520` / `BOX_HARD_END = 1050 + STAGE2B_CAP` become `COMP_CAP = 1050` / `BOX_HARD_END = 90 + COMP_CAP`. Its docstring and the numeric comments also changed |
| `box/operator/SESSION_DIFF.md` | inserted sections 17 (the companion job) and 18 (v2: the process lifetimes) |
| `tests/test_stop_plan.py` | its stage 2b checks (C2, C3, E1, E2, W3) replaced by the companion's (C2, C3, C4, E1, E2, W3); C1's and W1's numbers |
| `tests/test_idle_guard.py` | its one stage marker string; v3: the source its S3 check reads (v16's cleanup steps, now in `cleanup_recover` / `_hold` / `_stop`), with S3's assertions unchanged |
| `tests/dryrun_flow.py` | rewritten for the one-step flow |
| `PREREG_m0e.md` | this file |

**Kind 4: new files.**
- `tools/desk_companion.py`: the PC desk parser (section 4);
- `manifest/companion_*`: the test-file md5s and the 141- and 72-case inventories;
- `tests/test_desk_companion.py`, `tests/dryrun_launcher.py`, `tests/record_real_pytest.sh`, `tests/check_prep_permissions.py`,
  `tests/run_suites.sh`, and `tests/fixtures/real_pytest/` (real pytest recordings);
- `tools/seal_companion.py`.

**Removed** (listed in `tests/out/removed_from_v16.txt`). No kept box file names any of them:
- the stage 2b and stage 3 producers, scorers and probe (`stage2b_*.py`, `m0e_probe.py`, `m0e_score.py`, `verdicts.py`,
  `strict_schema.py`, `make_overlay_m0e.py`);
- the offline qualifier;
- `fetch_plan.json` and `items.json`;
- their tests and tools;
- v16's records.

**No new on-box logic** beyond the step:
- no on-box summary or scorer;
- no weight fetch, no NVML sampler;
- no stage 2b container: v16's reserved name `m0e2b_<pid>_<t>` is still recorded and verified absent at cleanup, by v16's
  cleanup bytes. That keeps the unchanged `session.py`'s cleanup inspection valid. MEASURED in `tests/dryrun_launcher.py` E1.

## 2. The companion step (`box/run_m0e.sh` section 4)

`comp_run` is v16's stage 3 function with its work replaced. It keeps:
- the same window logic: `H3 = T3S + COMP_CAP`, HARD_END lowered to it, `STAGE_END = HARD_END - 120`;
- the same container start: `docker run -d --pull=never --name m0e_<pid>_<t> --gpus all --ipc=host`, the same four
  mounts and environment, `sleep infinity`. Only the working directory changed: `-w "$TREE"`, the checkout root, as
  GPU_RUN.md says;
- the same write probe;
- the same CUDA pin (b3a158ce, else exit 2);
- the same build-directory check (no `sgl_muse_wgs_moe_*` in torch's build root: the builds are cold, as in a fresh CI
  runner; else `40_companion/not_run`, exit 21).

Then, each by `comp_stage`, which is v16's `m0e_stage` pattern:
- `cap = cap_for(nominal)`. When less than 60 s remain, the run gets `<run>/skipped` instead;
- `timeout --signal=KILL (cap + 25) docker exec ... timeout --signal=TERM --kill-after=15s <cap>s CMD`;
- on exit 124 or 137, `pkill -9 -f wgs_build_child` in the container.

The two commands are GPU_RUN.md's, from the tree root:

| run | nominal cap | command | records in `40_companion/<run>/` |
|---|---|---|---|
| `gpu` (first) | 780 s | `env CUDA_VISIBLE_DEVICES=0 python3 -m pytest -v -p no:cacheprovider --junitxml=<results>/40_companion/gpu/gpu_companion.xml test/registered/kernels/ops/moe/test_muse_spark_wgs.py` | `cap`, `exitcode`, `gpu.log`, `gpu_companion.xml` |
| `cpu` (in what is left) | 120 s | `env CUDA_VISIBLE_DEVICES= python3 -m pytest -v -p no:cacheprovider --junitxml=<results>/40_companion/cpu/cpu_companion.xml test/registered/unit/layers/moe/muse_spark_wgs test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py` | the same, for `cpu` |

**The cap bases** (the durations are CLAIMED):
- GPU_RUN.md estimates 5-7 min cold for the GPU file: three cold extension builds at about 65 s each (MEASURED on an H200
  for the source's predecessor), the synthetic layers, the FP64 references and the graph replays. 780 s is 1.86x that
  estimate's top.
- The CPU check "takes seconds". MEASURED: 4.71 s for 72 passed under local stand-ins
  (`tests/fixtures/real_pytest/cpu/cpu.log`).

**The tree.** The tree is v16's section 2, unchanged: the exact a55ab7d5 file list and symlinks, the originals' md5s,
`git apply` of 8c74d628, then `tree_m0e.md5`. The new lines then copy the 9 files of `manifest/companion_tests.md5`
from `companion/` into the tree at their SGLang paths. None may exist there already. Their md5s are checked before the
container mounts the tree read-only; otherwise exit 2. MEASURED in the dry run E9.

**Nothing is installed.** A missing pytest is a finding: the run's exit code and log show it.

**Exit codes:**

| code | meaning |
|---|---|
| 0 | the GPU run reached an exit code (`40_companion/gpu/exitcode`); its value is the desk parser's to judge |
| 21 | the GPU run did not happen (`not_run`, or `gpu/skipped`) |
| 2 | refused (pins, preflight, tree, CUDA pin) |
| 143 | signal |
| 6 | cleanup NOT verified |
| other | a failing command under `set -e`, as in v16 (for example docker run's 125) |

The session treats every exit code alike: it ends the poll, fetches, inspects and stops. That is v16's code.

## 3. Pins and identities

- `PINS_m0e.md5`: every input the launcher reads (`tools/seal_companion.py` `pin_list()`). These are this packet's
  PREREG, patch, launcher, flow, `detached.sh`, idle guard, `session.py`, `stop_plan.py`, the tree-build manifest,
  `manifest/companion_tests.md5`, the 9 companion files, the pinned `rp_lib.sh` (229f9acb) and `sglang_base_tree.md5`.
  The launcher checks them all with `md5sum -c` first (v16's line).
- `check_pins.template.sh` (v16's, with this path) checks the three seal md5s, the PINS, `MD5SUMS_m0e` and the base tree.
- The 8 companion files and `test/pytest.ini`:

  | file | md5 |
  |---|---|
  | `test/pytest.ini` | 1bbb1cdb2872e5c27083f565e2a8743e |
  | `test/registered/kernels/ops/moe/test_muse_spark_wgs.py` | 9098a403de90c76a7f89ff23cb441a39 |
  | `test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py` | e7f32bb750a29e67fbee4af23e8fa328 |
  | `test/registered/unit/layers/moe/muse_spark_wgs/test_lifecycle.py` | 44c7ea59d2cb77637698ade7e9fa9f16 |
  | `test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py` | 9924462ba5becad999f9ffaf49768e80 |
  | `test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py` | 2744960d7391c6a9c39fe8ab799487fc |
  | `test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_launches.py` | 2fe327a1520c078727c2b360358a006f |
  | `test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py` | 0ed5047aac5cc5f710fcf4c7672eaee8 |
  | `test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py` | 26bdf8553c5b5c9eb8cf1f745679c585 |

  These are the same bytes v15 pinned.
- **The planned inventories.**
  - `manifest/companion_gpu_cases.txt` has 141 node ids, from the companion's local collection
    (`evidence/pytest_collect.log`): per scale format (`lut`, `prmt`, `sc6`), 18 reference widths, 15 decode cases,
    7 replay widths, 6 new-input replay widths and 1 negative control.
  - `manifest/companion_cpu_cases.txt` has 72, from its local run (`evidence/pytest_run.log`).
  - MEASURED: the real pytest 9.2.0 recordings here have exactly these cases (`tests/test_desk_companion.py` C3, C4).

## 4. The desk parser (`tools/desk_companion.py`; PC only, never part of the box flow)

After the session's final fetch, T3 runs it on the fetched results:

```
python3 -I -B serving/m0e_companion_20261109_v3/tools/desk_companion.py --results h200/results/m0e_<UTC>/raw_results --out <new dir>
```

It writes `desk_companion.json` and `DESK_COMPANION.md` in `--out`, never in the results. Each run is judged apart.

**Each run gets one status** (v3, decision A):
- **PASS:** a consistent JUnit, exit 0, and every planned case passed. It is the ONLY status whose output says "<n> passed".
- **FAIL:** a consistent JUnit with at least one failed or errored case, and exit 1.
- **INCOMPLETE:** anything else, with its reasons. This includes skips with no failure (on an H200 a skip means the
  kernel did not run).

**The verdict uses only the JUnit XML, the exit code and the identity records.** The log must exist and be non-empty; it
is attached for a human (its bytes and md5 are recorded, `checked: false`) and is NOT parsed. So no log line can make or
block a verdict.
- The consequence, stated: a log that contradicts a consistent JUnit is not detected. Sol's companion-v1 / v2 log cases
  now get the JUnit's verdict (`tests/test_desk_companion.py` property A).
- Dropped as verdict fixtures, because they only mutate the log (decision A): L2-L10, SOL1-SOL3, S4-S10, F1-F6, M1-M3,
  K1-K3, with their mutants M6-M8, M17-M20, M24-M31 and M34.
- They and Sol's three companion-v2 log cases (SOLV2a-c) remain as property A: each gives exactly the verdict of the same
  record with a plain one-line log.

**The checks:**

| check | what must hold |
|---|---|
| E | the step ran: no `not_run`, no `skipped`, and a `cap` of one integer in [60, the run's nominal] |
| X | the exit code is recorded as one decimal line, and it is 0 or 1 |
| J | well-formed XML: no DTD or entity, at most 16 MB. pytest's envelope: `<testsuites>` holding exactly one `<testsuite name="pytest">`, whose children are `<testcase>` elements only, each with a classname, a name, a numeric time and at most one outcome element |
| D | each case once: no duplicate (classname, name) |
| T | the declared tests, failures, errors and skipped are decimal integers equal to the counted cases |
| I | exactly the planned inventory: none missing, none extra |
| R | exit 0 iff no failure and no error; exit 1 iff at least one |
| K | skipped cases with no failure: INCOMPLETE |
| L | the log exists and is non-empty (attached, not checked) |

**Identity.** `patch_md5.txt` must be 8c74d628, `cuda_sha256.txt` b3a158ce, and `companion_tests.md5` the manifest's.
Otherwise both runs are INCOMPLETE.

**The cleanup receipt** is reported apart, as a finding.

**Output.**
- No FAIL or INCOMPLETE output contains "<n> passed" (MEASURED property P).
- Exit: 0 when both runs PASS; 1 when both are PASS or FAIL and not both PASS; 3 when either is INCOMPLETE.

**The formats it pins** were MEASURED with real pytest 9.2.0 (`tests/fixtures/real_pytest/`):
- the log's case ids are relative to the tree root (`test/registered/...::case`);
- the JUnit classnames are relative to rootdir `test/`, which `test/pytest.ini` makes the rootdir
  (`registered.kernels.ops.moe.test_muse_spark_wgs`);
- the envelope is `<testsuites name="pytest tests"><testsuite name="pytest" ...>`.

Another pytest version that prints other formats makes the record INCOMPLETE (fail closed; fixture L10). The image's
pytest version is not known here.

## 5. Deadlines and budget against the 30 GPU-min cap

**Structure: v16's.**
- v16: `BOX_HARD_END = 1050 + STAGE2B_CAP` (= launch about S+90, + STAGE2B_CAP + stage 3's 960), and the launcher's
  `HARD_END = START + STAGE2B_CAP + 960`.
- Here, `COMP_CAP` replaces `STAGE2B_CAP + 960`: `BOX_HARD_END = 90 + COMP_CAP = 1140`, `HARD_END = START + COMP_CAP`.
  The step's own window `H3 = T3S + COMP_CAP` replaces stage 3's `T3S + 960`.
- Every offset after the box hard end is v16's: poll +30, recovery +90, attempt 2 +220, session stop end +265, fuse +270,
  watching end +510.

**MEASURED bases** (v16's run, `h200/results/m0e_ops_20261109T130658Z` and `m0e_20261109T130658Z`):

| step | time |
|---|---|
| the start request returned | S+58 (57.2 s) |
| SSH ready | S+91 |
| the launch | S+104 |
| the patched tree | S+105 |
| a container start, the CUDA pin and the build check | 9 s (S+792 to S+801) |
| the launcher's end to `run.finished` | under 1 s, then 8 s to `stop.requested` |
| stop attempt 1 | 24.2 s, STOPPED on the first read |

**The step's fit** (arithmetic, `tests/test_stop_plan.py` C4):
- At the measured launch S+104, the window is 1036 s. The GPU file gets its full 780 s, and the CPU check gets at least
  60 s even after the GPU step's outer KILL bound.
- At the S+300 cutoff, the GPU file still gets 678 s.

| row | formula (s from S) | GPU-min | $ at $3/GPU-h |
|---|---|---|---|
| **expected** (CLAIMED durations) | 104 + 10 + [300, 420] GPU + [10, 30] CPU + [1, 5] cleanup + [0, 10] poll + 8 fetch + [24.2, 29] stop + [0, 5] | **7.62 to 10.35** | 0.38 to 0.52 |
| every launcher step at its cap (the launcher to its hard end, normal session) | 1140 + 10 + 8 + 29 + 5 | 19.87 | 0.99 |
| a: recovery to its deadline, attempt 1 at the measured latency | 1230 + 1 + 29 + 5 | 21.08 | 1.05 |
| b: attempt 1 to its timeout, attempt 2 at the measured latency | 1360 + 29 + 5 | 23.23 | 1.16 |
| c: both session attempts fail, the fuse at the measured latency | 1410 + 29 | 23.98 | 1.20 |
| d: the fuse's stop command to its 180-s timeout | 1410 + 180 | 26.50 | 1.33 |
| e: the last fuse status read (the session stops watching) | 1650 | **27.50** | 1.38 |
| the session's last local command (arithmetic ceiling) | 1650 + 90 | **29.00** | 1.45 |

Every row is below 30. No optional step was shrunk to fit.

**v3: the rows are enforced by systemd for every process the session starts** (MEASURED, `tests/test_operator_procs.py`, real
user systemd 259 on this PC).
- **Each command is its own scope**, whose `RuntimeMaxSec` (timeout minus half the kill reserve) and `TimeoutStopSec` end
  it inside its timeout, even if the session dies.
  - With TERM ignored by the whole tree, the session returns by its timeout: 0.875 / 2.536 / 5.031 s for 1 / 3 / 6-s
    timeouts.
  - With the session KILLed 1 s into a 3-s command, systemd ended the scope at 3.01 s.
  - Nothing is left in any scope.
- **The fuse's two calls** are scopes bounded at 180 s and 60 s. With scaled bounds (10 / 8 s): 8.48 s with a
  TERM-ignoring stop, 12.93 s with both TERM-ignoring.
- **So** CONFIRM_END = FUSE_AT + 240 and the ceiling S+1740 = 29.00 GPU-min hold.
- **Cost:** 2.5 ms per command for the scope (MEASURED).

## 6. Unchanged from v16 (the reason it is reused)

The operator session, with every behaviour of v16's `SESSION_DIFF.md` "Unchanged" list. v2 changes only how long its
processes can live (section 1, Kind 3; SESSION_DIFF section 18):
- the three local locks and HOLD_START restored;
- the keeper and watchdog timers inactive and disabled;
- at least 3600 s since the last start attempt;
- the fresh price quote, used within 20 s;
- the systemd-user fuse, armed before the start (here S+1410), by the same `systemd-run` call (v2: its calls are bounded
  by `fuse_call`);
- one start and one detached launch within S+300;
- the elevated rsync of `SYNC_FILES.txt` and the remote SHA256 verify;
- the presence-only token audit;
- polls with incremental pulls;
- the final exact-inventory fetch and the cleanup inspection;
- fetch before stop on every path; the fuse disarmed only after STOPPED.

The deadlines move with `BOX_HARD_END` alone (section 5).

Also unchanged:
- the launcher's preflight (pins, base tree, H200, docker, the image never pulled, 30 GB free, the results dir);
- the idle guard (v12's minimal guard, decisions A, D, E);
- the watchdog and `rp_verify_cleanup` (pinned `rp_lib.sh`);
- `detached.sh`;
- the container mechanism and v16's cleanup (scratch, both names removed, chown, the receipt).

## 7. Operator preparation (T3; `box/operator/SESSION_DIFF.md` "Preparation" and section 17)

v16's preparation, for this packet's paths:
- a fresh `h200/results/m0e_ops_<UTC>/` with `session.py`, `stop_plan.py`, `remote_preflight.sh`, `host_memory.sh`,
  `check_pins.sh` (from the template, with section 1 of REPORT.md's seal md5s), `paths.json` (with `earliest_utc` set
  after the GO's conditions hold), `sync_files.txt` and `local_sync_sha256.txt`.

**v13's two required steps stay required**, each with its receipt:
1. Every synced file is o+r, and every parent directory up to the repo root is o+rx. `tests/check_prep_permissions.py`
   runs this check on the PC, for the expansion of `SYNC_FILES.txt`. It is a rehearsal, not T3's receipt.
2. The local results dir and every local write path exist or can be created by the session's user, with enough free
   space.

## 8. What is verified here, and what is not

**MEASURED on the PC (CPU only):**
- the suites (`tests/out/RUN_STATUS.md`);
- the end-to-end dry run of the real launcher with stub docker, nvidia-smi and sudo (`tests/dryrun_launcher.py`);
- the desk parser on real pytest recordings and their derived fixtures (`tests/test_desk_companion.py`);
- v3: the scoped command runner, the cleanup and the fuse with real processes and this PC's user systemd, including
  every reproduction of Sol's re-checks of companion v1 and v2 on their code (`tests/test_operator_procs.py`).

**NOT verified, and not verifiable here:**
- the real docker, the image's pytest and its output formats, nvcc and the cold builds;
- the 141 GPU cases on an H200;
- the CPU check against the real SGLang modules;
- the real durations;
- the box.

The GPU file's cases that have never run on real hardware are listed in GPU_RUN.md "If it fails".

## 9. Exemption: numerics only (carried over by the GO)

No A/A, no balanced order, no P4 clock gate, no nsys pass: this job makes no timing claim. GRANTED by Yannic for v13-v16
and carried over to this job by the GO under G.

## 10. Report rule

The job reports; it decides nothing.
- **A FAIL run:** its counts and the failing cases go to Yannic as written, with the attached log.
- **An INCOMPLETE run:** its reasons, and the raw files, go to Yannic.

Neither changes v16's verdicts. Neither leads to a re-run without Yannic's decision.
