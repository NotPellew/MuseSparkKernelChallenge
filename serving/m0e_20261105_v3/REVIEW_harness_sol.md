**FIX FIRST**

Focused harness review of the sealed packet, not a patch review. First command: `date -u`, **MEASURED: 2026-11-06 07:58:47 UTC**. No VM, Docker, GPU, OKC or Git mutation was used. CPU processes had `CUDA_VISIBLE_DEVICES=''`; temporary output stayed in one private `/tmp` directory, below the requested size limit, and was removed after review. Only this report was written in the repository.

**Identity (MEASURED, `md5sum` and both seal checks, all passed):** patch `6afbe2f6bdd6579f4c71f4873abf3877`; PREREG `454716ed90c0d987a4d4e290f39772ef`; PINS `dc2c27b23cb0edc8ee637e4efe488022`; MD5SUMS `7ea24060c49890ebd3e0c15c9e39ec5b`. Direct byte comparisons confirm the stage-3 probe, scorer, items, fetch plan and finalizer equal v2. Builder statements in REPORT.md were treated as claims.

The following are required harness changes, in priority order. None requires another patch review or a change to patch bytes.

**B1 — P1: the stage-3 scorer can certify a defect that the actual gate does not reject.** `box/m0e_score.py:154`, `:265`, `:323`.

The block excess gate is one-sided (`excess < bound`). The scorer instead takes the absolute value of every assigned defect statistic, including excess, both when deriving D and when checking held-out detection. It validates finiteness but not the nonnegative domain of excess.

**MEASURED, executed counterexample:** start with the complete passing fixture inventory; change only L17.r0's main-build K-scale16 excess to `-0.024`, leaving its dose and all other records intact. The production comparison `-0.024 >= 0.00270` is false. Nevertheless `final()` returns **0**, writes **PASS**, and has **no findings**. Negating all excess-designated defects in both parts also returns PASS. These are impossible/invalid statistic records, not evidence that a GPU emitted negative norms; the defect is that a producer sign/indexing bug would become a positive verdict.

**Required:** validate nonnegative excess (clean and defect inventories), nonnegative mixed-error statistics, and use the stated one-sided detection comparison for excess; retain absolute value for signed bias. Reject impossible records as INVALID. The cheapest proof is the single-record mutation above, plus a valid positive-excess control. Do not alter the production gate or its accepted bound.

A second, smaller inventory hole belongs in the same scorer correction: `load_items` (`:217`) accepts an extra tag in `items_done` when no corresponding extra item file exists. **MEASURED:** appending `L999.r0` to the Part-B stage record still returns PASS with no findings. Require the completed inventory to equal the planned inventory, not merely contain it. PREREG's inherited verdict table explicitly rejects unplanned items.

**B2 — P2: stage-2b package proof does not validate all the recorded server processes.** `box/stage2b_score.py:223-258`; `box/stage2b_arm.py:98-139`; `tests/fixtures_stage2b.py:76-104`.

The producer records every session process, including renamed `sglang::scheduler` processes. The scorer checks PYTHONPATH only when the command line contains `python`, and never rejects `maps: "unreadable"`. Its mapped-package checks trust a separate aggregated list without comparing it with those raw process maps. For stock, the recorded mapped-file md5 is not checked against the image's recorded `.so` hashes either.

**MEASURED, executed independent mutations of the complete stage-2b fixture:**

- Patched scheduler PYTHONPATH changed to `/wrong/python`: STAGE 2 PASS, no findings.
- Patched scheduler marked `maps: "unreadable"`: STAGE 2 PASS, no findings.
- Stock mapped TreeCore md5 replaced by an incorrect digest: STAGE 2 PASS, no findings.

A disappearing/unreadable worker, a worker environment discrepancy, or a changed library must not be certified as the promised package proof. These results do not establish that stock code actually ran in the patched arm; they establish acceptance of missing or contradictory evidence.

**Required:** check the environment of the named SGLang workers as well as Python processes; fail closed on unreadable process evidence; reconcile the aggregate with readable raw maps and check mapped library hashes for both arms. Cheapest proof: the mutations above must fail with package findings while the genuine stock-arm rehearsal receipt still passes its package checks.

**Fixture limitation:** the stage-2b fabricated happy-path record already gives every process `mapped: []`, while separately claiming a mapped TreeCore file. Thus its package tests exercise acceptance/rejection of the aggregate, not reconstruction from the claimed raw evidence. The CPU arm test really mmaps a fake package file and exercises `/proc`, but its fake server is a Python process; it does not cover a renamed SGLang worker. Expected verdict literals are independent of the scorer; this is a coverage gap, not an accusation that they were generated from its answers.

**B3 — P2: an early launcher exit can leave the idle-disable flag indefinitely.** `box/run_m0e.sh:112-132`, `:180-181`; `box/idle_guard.sh:30-35`, `:44-60`; `box/operator/session.py:131-137`.

After starting the guard, the early EXIT trap only stops the refresher. The delayed release is installed by the later full `cleanup()` path. A tree-copy/base/patch failure before that path is installed therefore has no remote delayed release. If the operator's single release SSH call also fails, the flag remains. Independently, the guard loop reaching its expiry does not release the flag if the launcher was killed without cleanup.

**MEASURED, CPU:** start the real guard against a private flag, execute the early trap's `stop`, and wait beyond its short test expiry: both flag and state still exist. The actual creation-time idle-check script extracted by `test_idle_guard.py` honours a flag of any age. It can therefore suppress idle shutdown on a later boot indefinitely. With the live YAML version, the leftover flag suppresses it until its freshness limit expires. The local stop fuse is a separate safeguard; this finding does not claim it ordinarily fails too.

**Required:** establish an expiry/release fallback as part of guard acquisition, covering early EXIT and killed-launcher paths, while preserving the fetch grace period and pre-existing flag state. It must not depend solely on the operator reaching SSH. Cheapest proof: early preflight failure plus failed operator release, and launcher death followed by guard expiry, against both real idle-check script variants. Existing tests intentionally prove that `stop` leaves a fresh flag, but only source-check that normal cleanup schedules release; they miss these exit paths.

**B4 — P2: the operator's stated stop envelope omits the new idle-release call.** `box/operator/session.py:130-148`; `box/operator/stop_plan.py:48-84`, `:95-104`.

The operator allows recovery to reach S+4660, then makes an independent release call with a full timeout of 20 seconds before requesting a stop. Consequently stop attempt one is not guaranteed to start by S+4661, as PREREG, comments and the envelope require.

**MEASURED, fake-clock execution:** recovery ends at S+4660; release consumes its cap; `stop_sequence` starts attempt one at **S+4680**. A successful stop taking the model's 29 seconds is then observed at **S+4709**, already beyond the stated 78.25-minute row's S+4695 bound, even without an extra status delay. This is an operator accounting error, not an H200 measurement.

Also, late entry at S+4836 causes `stop_sequence` to issue an unshortened 120-second stop, overlapping the S+4840 fuse. Its final `max(CONFIRM_END, clock()+STATUS_TIMEOUT)` can extend watching beyond the advertised absolute bound. This late-entry case needs an operator delay beyond the ordinary path; the routine new release-call overrun above does not need that assumption.

**Required:** reserve/clip idle release inside the recovery deadline, and enforce the absolute stop/watch deadlines on entry as well as during ordinary execution. Cheapest proof: test cleanup including a timed-out release, and entry after STOP_SESSION_END / CONFIRM_END. Tests currently drive the stop helper in isolation, so their green envelope arithmetic does not validate the enclosing cleanup sequence. Update stale legacy deadline descriptions in SESSION_DIFF.md at the same time.

**B5 — P2: a normal stage-2b failure becomes an operator error during cleanup inspection.** `box/run_m0e.sh:135-136`; `box/operator/session.py:250-257`.

When stage 3 never starts, the cleanup receipt names `m0e2b_<...>`. The session's inspection requires `n.startswith('m0e_')`, which rejects that legitimate name before querying Docker. **MEASURED:** executing the exact AST-extracted inspection expression with a fake receipt/daemon rejects `m0e2b_123_456` with AssertionError and accepts `m0e_123_456`. The retained first rehearsal receipt also actually names `m0e2b_reh_...`.

The launcher still fails closed and stage 3 remains off, but the session overwrites the expected job result with operator exit 90. This obscures the distinction between a genuine stage-2b negative and a harness failure.

**Required:** inspect the correct recorded container identities for both branches, including the stage-2b container, without widening the allowed name/path boundary arbitrarily. Cheapest proof: execute the session inspection on a real-shaped stage-2b-only cleanup receipt with a stub daemon, preserving the original launcher verdict.

**What is sound, and what remains first-run risk**

- **Order (MEASURED source + real `flow.sh` under stubs):** any setup, arm, per-arm gate or final stage-2b scorer failure keeps `s3_run` unreachable. A separate completed-arm count prevents a mistakenly successful final scorer alone from advancing. Thus no *real-weight* fetch or stage-3 container starts after these failures. Operator retrieval of logs still happens, appropriately. Tiny construction before a failure is local generation, not a real-weight fetch.
- **Handoff (MEASURED source):** stage-2b container removal, absence of SGLang processes, GPU allocation and compute-app checks, MemAvailable and scratch checks precede stage 3. The check is repeated with `--require-clean`; stage 3 uses a new container and checks for absent M0e build directories before fetching. The host KV pool is covered by process/container destruction and the memory-availability floor; new `/dev/shm` entries are explicitly report-only. This supports isolation within the stated checks; it is not a measured H200 teardown result.
- **Part A before B (MEASURED source and CPU tests):** failed warm gate skips A; failed/nonseparable A skips B. The A artifact binds patch/CUDA identities, is SHA256-bound into B, and final scoring recomputes it from A records. No calibration retry or bound widening occurs. The independent arithmetic check on the fixture's known inputs matched `sqrt(0.01*0.46)` and `sqrt(0.0001*0.016)`; the fixture writer itself uses the scorer to create the artifact and B's consumed bounds, so the fixture suite alone is not an independent calibration-formula oracle.
- **Accepted owner decisions match the code:** output match is not informative exactly when stock self-matches are zero; stage 2 may pass its other conditions with that label. From one match upward, patched below the first stock arm fails, including the chance-failure case. No rerun branch exists. The mixed threshold, disclosed block blind spots and default-on policy were not reopened.
- **Scope of verdicts:** stage-2b summaries and combined verdicts explicitly disclaim agreement evidence. Stage-3 summaries label PASS a smoke result with the conditional independent-item assumption for the fallback bound, not a serving qualification. A FAIL on a preparation fallback is a negative for this smoke run; it does not by itself identify a kernel numerical defect. Crashes/missing item records are INCOMPLETE. The remaining false-PASS defects above prevent trusting every invalid inventory.
- **First real executions:** the production H200 launcher recipe, the patched live server's PYTHONPATH propagation through SGLang workers, its exact refusal/summary lines on SM90, and the real stage-3 warm/admission/hook/measurement chain have not run under this driver. Overlay construction/import did run in the local rehearsal, and stock_a served and stopped. The later rehearsal stopped in stock_b on a disk abort. A normal overlay/import/log/health/permission failure is fail-closed and consumes the start; it must not be reported as real-weight numerical evidence. No additional GPU rehearsal is requested by this review.
- **Overlay and roots (MEASURED source):** installed package copy retains bundled Rust libraries; other repository entries are symlinked; tree comparison is bytewise; the import check uses a fresh interpreter with explicit PYTHONPATH. Server cwd and writable outputs are outside the read-only repo mount. The host scorer writes gates beside root-created arm directories. Teardown deletes root-owned scratch inside the container, then uses bounded host/sudo fallbacks. The aborted local rehearsal demonstrates that removal can fail when the container is already gone; cleanup records that rather than certifying success. Stage-3 build-cache/probe failure before fetch also stops safely.

**Idle and operator controls**

**MEASURED source/CPU:** neither idle-check variant consults `run.lock`; both consult the keep-up flag, job state/activity, GPU processes and tty logins. The YAML values are idle/grace/freshness **20/15/90 minutes**; NOTES.md:699 records applying them live. The API-record variant is **45/60 minutes** with no flag age limit. The actual current VM script was not read. The guard covers both variants while its flag is fresh. Without that flag, a GPU-free instant after grace and sufficient jobs-directory quiet can cause shutdown; grace and idle thresholds are not two delays that must simply be added together.

**MEASURED source:** the session checks the hourly start marker, and `vmctl.sh` updates it before the sole cloud start request. It holds exclusive local locks, requires disabled/inactive keeper/watchdog services, checks STOPPED, price currency/unit/region/platform and a finite price strictly below **$3/GPU-hour**, then arms/readbacks its independent stop fuse before removing HOLD_START. No failed start or detached launch is reissued. HOLD_START is copied back byte-for-byte before stopping; the fuse also restores it. Fuse disarm requires observing STOPPED. On STOP_NOT_CONFIRMED the operator records/prints the instruction to stop from the Nebius console, leaves the fuse in place, and explicitly says billing continues. It does not claim a cloud-enforced billing deadline. B4 concerns the implementation's own command deadlines.

Direct comparison with the retained gate-start-2 session and its realprobe2 lineage supports the inherited sync/recovery pattern. The new stage-2b container name, release call and longer stop-plan deadlines are precisely where the uncovered integration cases occur. SESSION_DIFF.md's final inherited-behaviour list still describes the old fuse/poll durations; it is not an accurate standalone operational summary.

**Budget assessment**

All future M0e session durations are **CLAIMED**, even when derived from historical MEASURED phases. Arithmetic/source values below are **MEASURED CPU calculations**, not measured future GPU occupancy:

- Expected row: `(63 + 30 + 10 + 743 + [400,560] + 46)/60` = **21.53–24.20 GPU-min**. Two additional cold-arm penalties of `390-87` seconds give **31.63–34.30**. These reproduce the stated expected/all-cold rows.
- The launcher's nominal stage-2b cap sum is **3520 seconds**; with its hard-end reserve the operator constants reproduce **78.25**, **83.67**, **84.67 minutes** for the stated normal-stop, fuse-timeout and watching rows. B4 means the first is not currently an enforced envelope; the latter is also not absolute under arbitrary late helper entry. No cloud stop time is guaranteed.
- **Historical MEASURED:** cold prefill/decode capture **280.41/6.95 seconds**, `h200/results/dev_20261027/session3/jobs/0118-srv-serve3/log:15` and `:17`; warm **7.83/0.88 seconds**, job 0119 log `:15` and `:17`. Job 0118 also logs host-pool allocations of **74.07 + 59.25 GB**, not a measurement of this packet's completed startup.
- **Historical MEASURED stop latency:** **28.809 / 28.896 / 28.978 seconds**, `events.jsonl` in `gate_ops_20261104T185112Z`, `gate_ops_20261104T190317Z`, `realprobe2_ops_20261104T141417Z`. Using about **29 seconds** in a projection is CLAIMED future behaviour.
- Cold health estimates, warm-to-patched cache reuse, setup/overlay estimates, sync and stage-3 duration are **CLAIMED**. This packet's **21.5–24.2-minute** expectation exceeds the earlier **9–12-minute** allowance; the larger worst case exceeds the stated remaining allocation. PREREG openly asks for a new owner decision. No spending authorization is inferred here.

The numerics-only exemption remains expressly pending in v3 PREREG. The inherited v2 exemption paragraph and launcher comment sound unconditional, and v2's “no second arm” rationale applies only to stage 3 now. Clarify that wording when resealing: stage 2 has stock controls for output comparison; neither stage makes a comparative performance claim. Admission/phase/startup seconds are diagnostics, not a speed verdict. Granting the exemption remains the owner's decision.

**Base, pins, storage and data**

**MEASURED independent inventory:** `git ls-tree` yields exactly the manifest's **5530** a55ab7d5 paths; all restored originals equal `git show` bytes. The source-base manifest plus restored originals cover the executable source tree, and the launcher removes extra files before applying the patch. The skills symlink is listed, but an already-existing symlink's target is not corrected by the `[[ -L ]]` branch; this is outside runtime code and is a suggestion, not a blocker.

**MEASURED independent range validation:** **141 ranges**, **21,743,400,960 bytes**, no dtype-size, rank-slice, tensor/file-bound or pinned-file mismatches. The **25,000,000,000-byte** transfer cap exceeds that plan. The reused fetcher validates content-address headers/ranges, counts response-body bytes and writes raw slices only under scratch. Probe output contains statistics/positions/change counts, not tensor values or low-entropy scale digests. Result retrieval is scoped to the results/operator directories, excludes safetensors, size-checks files and verifies the exact final SHA256 inventory. Scratch is not a result directory. No planned weight or secret return path was found; no live transfer was performed.

The actual operator preflight is stricter than PREREG's launcher minimum: **50,000,000,000 bytes** free on box `/var/tmp`, and **5 GiB** on box repository and `/tmp`; launcher minima are **30/25 GB** before/after tiny. This accommodates the planned slices separately from the deleted tiny scratch. Container cache/log space is not measured for this packet, and a separately mounted Docker data root is not explicitly checked. Check that filesystem during operator preparation if separate. The PC's low root-disk space says nothing about the box's capacity.

**Finalizer**

For a genuine, verified artifact from a successful stage-3 run, the finalizer is deterministic and hash-bound. **MEASURED:** `test_finalizer.py` passes; before/after trees differ in exactly one source assignment, while the patch also updates that file's index line. It checks patch/artifact identities, emits both identities and output seals, and the final tree keeps identical device text/build settings. Thus the “one source line” claim is true; “one patch line” would be false. Stages 1 and 2 must still run on finalized bytes under STAGES.md.

**Suggestion:** validate finite, strictly positive bounds and require a verified stage-3 PASS as an explicit finalization workflow precondition. **MEASURED:** correctly hashed, identity-bound fabricated artifacts containing a negative bound or infinity are accepted by the CLI; infinity emits a bare `inf` source identifier. This is not a demonstrated path from a genuine successful run: the scorer and workflow still have to establish that provenance. Hash equality alone is not such evidence. The existing finalizer tests use finite fabricated bounds and do not cover this domain.

**Verification performed**

**MEASURED, rerun locally with outputs outside the repo:** scorer fixtures **53/53**, stage-2b fixtures **47/47**, flow dry run **28/28**, stop-plan tests **18/18**, idle-guard tests **24/24**, CPU HTTP arm-driver tests **10/10**, finalizer tests **13/13**; all exited successfully. Seal checks and scratch-tree patch application passed. The finalizer suite also exercised the rules checker and device-byte comparison on its fabricated finalized tree. These are CPU/harness results. Patch fixture suites and GPU/compiler/real-weight/server qualification were not rerun as part of this focused review.

Additional fabricated cases actually executed beyond those suites returned PASS for: a negative required excess, an extra completed tag, a NaN in an unselected recorded defect statistic, an arbitrary AdmissionRejected witness, a wrong renamed-worker environment, unreadable worker maps, contradictory raw/aggregate maps, and a wrong stock mapped-library digest. B1/B2 describe the required fixes; unselected-stat and witness schema tightening are suggestions, not separate claims about an observed real run.

Minimal reproduction of the principal false-PASS cases (existing fixture builders supply the otherwise complete inventory; the adverse mutations and expected failures are independently chosen):

```python
# Run with CUDA_VISIBLE_DEVICES='' and TMPDIR pointing at one private /tmp directory.
# python3 -I -B /path/to/this_reproduction.py from the repo root
import importlib.util, json, tempfile
from pathlib import Path
p = Path.cwd() / 'serving/m0e_20261105_v3'
def load(name, file):
    s = importlib.util.spec_from_file_location(name, file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m
f = load('s3_fixtures', p / 'tests/fixtures_scorer.py')
with tempfile.TemporaryDirectory() as td:
    d = Path(td)
    b = f.part_b_items()
    row = next(x for x in b['L17.r0']['defects']
               if x['defect'] == 'K-scale16' and x['build'] == 'main')
    row['excess'] = -0.024
    f.write(d, f.warm_record(), f.part_a_items(), b)
    print('excess caught by stated gate:', row['excess'] >= 0.00270)
    print('scorer exit:', f.S.final(d))
    print(json.loads((d / 'summary.json').read_text())['findings'])
g = load('s2_fixtures', p / 'tests/fixtures_stage2b.py')
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    d, w = g.build(root)
    w['arms']['patched']['rec']['proof']['processes'][1]['pythonpath'] = '/wrong/python'
    g.write(d, w)
    print('stage-2 scorer exit:', g.S.final(root))
    print(json.loads((d / 'score.json').read_text())['findings'])
```

**MEASURED output:** first case prints `False`, `M0E VERDICT PASS`, scorer exit `0`, findings `[]`; second prints `STAGE 2 PASS (...)`, scorer exit `0`, findings `[]`.

Confidence is high in the reproduced scorer and operator defects. Current VM idle-script contents, production patched-arm integration, clean H200 handoff and all future durations remain unverified. After the required harness corrections and resealing, the owner must still grant the stage GOs, budget and numerics-only exemption. This review supplies no patch verdict or stage pass.
