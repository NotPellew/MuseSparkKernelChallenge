# Independent NEW Sol re-review: exact J2v4 / alygg77 v4

**Technical verdict: NEEDS FIX. The exact v4 whole-file diagnostic release is NOT executable: technical findings remain, and its release constants were superseded during this review. No candidate or hardware qualification is granted.**

Recorded after `date -u`, **2026-10-31 12:57:27 UTC / 13:57:27 CET**. This is a new independent review, using the old F1–F7 and author claims as leads. Read TASK.md, AGENTS.md, h200/spec/RUN_TEMPLATE.md, relevant dev/kb/infra.md, the old review, and both author handoffs identified below. Sole repository write: this report. Scratch: `/tmp/review_j2v4_sol_cpu/`. No fixes, git, GPU, build, SSH, VM, H200, queue, okc, installs, downloads, external messages, browser work or subagents. CPU processes used `CUDA_VISIBLE_DEVICES=""`; bytecode was suppressed or isolated. Other files were preserved.

**Authority correction read during review:** `dev/research/mailbox/to_t3/20261031-1355_j2v4_budget_decision.md`, its `_correction.md`, and `20261031-1357_monday_goal_serving_go_nogo.md`. The correction withdraws the Monday 03:00 CET / 02:00 UTC cutoff and old latest-start constraints. Reviewed H200 batches are authorized throughout the weekend at needed times, with the existing price cap, VM off between batches, and no keepalive. The target is a Monday evening CET serving go/no-go basis. The proposed new budget is **27,420 s**, queue timeout **28,320 s** (budget + existing 900 s slack). KernelLab must issue a NEW sealed release; **no unknown future hashes are reviewed or approved here**. The exact v4 manifest's 14,400 s / old GO-end / latest-start constants are superseded, not instructions to execute. No fresh GO is requested.

All executed outcomes below are **MEASURED CPU**, not measured GPU performance. Synthetic durations are test data. Budget calculations are **CLAIMED arithmetic from inspected source caps**, not measured runtimes. Source findings identify the actual interfaces and limits.

## Exact closure

`j2v4/` below means `dev/research/portable_jobs_2026-10-31/j2v4/`; `package/` means `dev/research/alygg77_ab_2026-10-31/v4/`.

| Object | Verified MD5 |
|---|---|
| `j2v4/MD5SUMS_v4` | `f9fa68a3621b15cddbfa35bc5e75f1ea`; all 64 listed files match |
| `j2v4/PREREG_J2v2_ADDENDUM3.md` | `802b0607e088ddc5344f03a8ea40ff3a` |
| `package/manifest_alygg77_v4.json` | `2bdd49441cfddd217f630cc142c613d3`; all 30 explicit / 35 distinct combined pins match |
| `package/MD5SUMS` | `f2664a62bf2e69ac9ad8cc5b2490d734`; all 4 listed files match |
| `package/box_job_v4.sh` | `8a4fe44a3c68b17edbbf294ac612234e` |
| A stack10 / B alygg77 | `1c7a451ee56156b7d8ca58f37b3cdf97` / `b0efa5047bf805ee423581472309ba7c` |
| AA `j2v2/arms/stack10_aa_keep2.py` | `5febaab3df91a884a819969066130d1b` |
| A/AA expect / B expect | `1942daade7ba953863ffc81380851cea` / `51ae80ec50b54ec125bf7b9d7fa6acac` |
| Preserved `j2v2/MD5SUMS_v3` | `bb8064896cd3baae24575cd79ee9cead`; all 54 listed files match |
| Preserved alygg v3 manifest / MD5SUMS | `9338d72e4fb41dadc8a17e57059bb12d` / `266901b4392cfae2144c87532503b4ed`; all 4 package files match |
| Author J2v4 handoff | `48d6a0103e7803ee2522f5b1f2eb0920` |
| Old F1–F7 report | `e62de7d313cb1199242597092f9e9548` |

The new paths are explicit: `package/box_job_v4.sh:13-16` enters the repo and calls `j2v4/run_job.sh`, whose commands select v4 drivers/helpers. `abjob_common.py:10-11` resolves the correct repository root. The clean parent's independent route import explicitly loads **v4** routes (`abjob_common.py:269-272`); `nsys_diff.py:10-12` loads its sibling v4 ledger. The executed profile-clock helper `_p4()` and floor-helper membership are covered by manifest pins. Historical j2v2 preregs and AA source are reused with explicit pins; no executed old shared Python helper was discovered on this path. Test-only old-code imports are not release dependencies. The separate historical v2 MD5SUMS is not misrepresented as the v3/v4 closure.

Before/after manifests in scratch cover 147 distinct source/data/seal paths; hashes stayed unchanged. The preserved v3 package seal was additionally checked. The final closure check is documented in the evidence section.

## Severity-ranked findings

### N1 — HIGH / F2 blocker: a 32-byte memset can stand in for the entire cold-L2 flush

**Locations:** `j2v4/nsys_ledger.py:199-207,216,240-255`; producer `j2v4/nsys_drv.py:119-121`.

The new group association requires a nonempty group, but calls **any** nongraph activity launched in the preceding API interval a flush. Stable identity is compared only with other replays from the same file. It never requires the actual read-only reduction that touches the large buffer. In the real export, removing every nongraph KERNEL row leaves the 32-byte sink memsets, which form identical nonempty groups and pass. A memset of the reduction's tiny destination is not a cold-L2 read of the flush buffer.

**Cheapest proof, MEASURED:** `independent.py` deletes `CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId IS NULL` from a copy of the real 2026.3.2 sqlite fixture; `load_sqlite(...,2,4)` still accepts all 32 graph operations (`independent.log:1-3`). This uses the **real MEMSET table**, not a KERNEL row renamed memset. `additional.py` repeats the mutation through the **full public `accept`** with the 12-shape selftest fixture, unchanged candidate/expect/receipt and valid CSVs: good control ACCEPT, reductions-deleted ACCEPT (`additional.log:1-2`). The latter is synthetic schema evidence, not an nsys run.

**Fix direction:** require a source-grounded flush operation/group identity and coverage, including the real read-only reduction, before every replay. Derive the expected policy from the producer, not the first potentially incomplete replay. Mutate away each actual constituent independently; reject missing reductions even when sink initialization survives. Reseal affected code/prereg/manifest. The ordinary producer ordering is not an independent evidence gate.

### N2 — HIGH / F2 blocker: complete node sets do not establish range containment or replay completion/separation

**Locations:** `j2v4/nsys_ledger.py:184-198,219-260`.

API launch starts select a shape, but associated GPU operations are never required to finish inside its NVTX interval, start after the appropriate launch, or complete before the next replay's flush begins. The gate checks `flush.end <= current_replay.first_start`; it omits `previous_replay.last_end <= current_flush.first_start`. Consequently a long prior replay can overlap the supposedly separated next flush. This corrupts the promised isolated cold-replay interpretation and lane span even though typed node coverage and names remain unchanged.

**Cheapest proof, MEASURED:** with the real fixture's identities preserved, extending a graph kernel beyond its NVTX end passes, and extending a prior replay's final kernel into the next flush also passes (`independent.log:4-5`). Both mutations additionally pass the full 12-shape public `accept` (`additional.log:3-4`). Missing a real graph memset and changing schema major are correctly rejected, so these are surviving boundary holes, not a universally permissive parser.

Related identity boundary: unresolved short/demangled StringIds become `"?"`; replacing graph names consistently with unresolved IDs passes the real parser (`independent.log:6`). A single changed resolved name/stream between replays is rejected, but consistency of unknown names is not function identity. Full acceptance also needs CSV name presence; the direct real-fixture proof concerns the sqlite boundary, not an assertion that unchanged CSVs accept `"?"`.

**Fix direction:** validate API/range durations and containment, GPU op/range containment, appropriate launch-to-operation chronology, and prior completion → flush → replay separation for every replay/shape. Reject unresolved function identities rather than inventing `"?"` evidence. Keep the real typed MEMSET/MEMCPY coverage and schema checks. No hardware outcome is inferred from these mutations.

### N3 — HIGH / F7 fail-stop blocker: cleanup waits for the leader, not its surviving descendants

**Locations:** `j2v4/abjob.py:71-89,110-123,467-470`; wrapper `j2v4/run_job.sh:21-26`; actual queue implementation `h200/remote_dev.sh:468-488,492-499,529-534`.

`killgroup()` returns immediately after `p.wait()` sees the direct child exit after TERM. A descendant that ignores TERM remains in that process group and is never sent KILL. `run()` then removes the direct child from CHILDREN. PDEATHSIG is set on the direct child, not recursively on grandchildren, so it does not repair this. The lane can become available while a compiler/profile descendant still consumes resources. The queue's ordinary timeout path does not perform the tagged-process sweep found in its separate forced-cancel path (`remote_dev.sh:1650-1658`); do not assume cancellation cleanup automatically runs after timeout.

**Cheapest proof, MEASURED:** `independent.py` creates one isolated CPU process group: leader uses default TERM handling, child ignores TERM. The actual unmodified `abjob.killgroup()` returns with leader rc -15 while the descendant remains in `/proc` state **S**, alive (`independent.log:28`). The proof explicitly SIGKILLs **its own** group afterward. No external process was targeted.

**Fix direction:** cleanup must verify/terminate the remaining group or a job-scoped cgroup/process tree independently of leader status, including leader-already-exited and wrapper/SOL cancellation paths. Bound TERM/KILL and cleanup time; do not release the lane until descendants are gone or the environment is safely stopped. Test resistant descendants and normal completion controls. No retry, skipped profile, or “late success” workaround is acceptable.

### N4 — MEDIUM / F6 timing-evidence blocker: readback failure passes, and prepare samples can certify an unobserved timing window

**Locations:** `j2v4/abjob.py:202-212,315-316,387-390,425-432`; `j2v4/nsys_ledger.py:479-489,531-536`; pinned `dev/research/timing_table/tools/p4_validity.py:42-89`; claimed behavior `j2v4/PREREG_J2v2_ADDENDUM3.md:87-92`.

The supported-clock queries record return codes but never reject nonzero return codes, missing fields, or unsupported/effective-lock mismatch. Thus the addendum's “failure = INVALID” claim is false. There is no effective supported-step lock gate in the supplied concrete queue/entrypoint; `clocks.txt` is explicitly descriptive. Constant P4 clocks alone do not prove that a requested supported lock took effect.

The nsys sampler includes all four prepares plus exports/stats. P4 can collect its required busy samples entirely from prepare, ignore the later idle samples, and report VALID even when there are no observed busy samples covering captured replay timing. Whole-window inclusion is **not exclusively fail-closed**: prepare instability can cause false rejection, while prepare activity can also mask insufficient observation of the short profile window. The clean sampler similarly spans fresh prepares in its blocks. No timestamped per-profile coverage receipt binds these samples to the actual ranged intervals.

**Cheapest proofs, MEASURED:** the actual `preflight()` with CPU subprocess doubles returns `/fake/nsys` even when both clock readback commands return rc 7 and `QUERY FAILED` (`independent.log:26`). Independently, 12 stable busy samples followed by 20 idle samples at different clocks are accepted as VALID with `n_busy=12` (`additional.log:5`); the fixture intentionally places all busy observations in a simulated prepare interval. Pure idle, changed busy memory clocks, and busy throttle samples correctly reject (`independent.log:22-25`). This shows the missing scope contract, not an observed H200 clock transition.

**Fix direction:** fail on failed/malformed supported-clock readback and gate effective requested supported settings in the concrete ROOT release. Record timing/capture window boundaries and sample coverage per required pass/arm; insufficient capture-window observation must remain INSUFFICIENT/INVALID, not be supplied by prepare or export activity. Keep whole-window diagnostics separately. No polling until favorable clocks or rerolling a failed run.

### N5 — MEDIUM / F7 historical arithmetic; current release SUPERSEDED, not executable

**Locations:** `j2v4/abjob_common.py:64-90`; `j2v4/abjob.py:239-260`; `j2v4/QUEUE_LINES_v4.md:7-13,24-25`; `package/box_job_v4.sh:8`; `package/manifest_alygg77_v4.json` budget/GO-end fields; queue timeout `h200/remote_dev.sh:488`.

For the inspected **old** constants, `outer_need=14400+600+30+240=15270`, but the actual queue cap is **15300**. Starting at its advertised 21:30:30 UTC would leave **870 s**, not the stated 900 s stop margin, if the full outer cap were consumed. The queue's additional `-k 10` can reduce that further to **860 s**, before other release/shutdown overhead. The idealized latest start for a bare 15,300+900 bound was 21:30:00 UTC; including that 10 s termination grace would make it earlier still (`independent.log:27`). This is source arithmetic, not a measured overrun.

**Current authority:** all of those dates/cutoffs, and the 14,400 s release budget, are superseded. **Do not flag an authorized weekend batch merely for crossing the withdrawn Monday 03:00 CET cutoff. Do not execute this v4 seal or reinterpret it as the proposed 27,420/28,320 release.** The arithmetic defect remains useful for any future target-based guard: use the actual outer timeout plus termination/cleanup/shutdown envelope, not a smaller internal estimate. ROOT may enforce an earlier conservative actual-start guard within existing authority; enqueue time is not actual start. No fresh GO is needed for that.

The v4 post-block reserve is correctly **9,000 s** and the sequential declared stage-cap sum is correctly **27,420 s** (1,020 preflight + 3,000 warm-up + 14,400 blocks + 9,000 post-block). Under the earlier authority the **14,400 s** setting was an acceptable deliberate fail-stop attempt ceiling, allowed to end INVALID if healthy stages were slow. It was never proof that every full-cap stage fits or a performance win when truncated. The new 27,420 s decision changes the required seal; stage-cap sums still do not independently prove termination or arbitrary file-I/O overhead bounds. Preserve complete mandatory coverage and one-attempt/no-reroll behavior. No new review of future constants is implied.

### N6 — MEDIUM / B2 runtime hardware-binding condition: H200 floors are selected, but exact hardware/configuration is not independently bound

**Locations:** `j2v4/abjob.py:179-183`; `h200/sol_check.py:129,337-343`; `dev/tools/sol_gate.py:48-52`; `h200/replica_core.py:59,765-778`.

The actual SOL call passes **`g.HW_H200`**, whose values come from pinned **JUDGE_HW = 4.8e12 B/s / 989e12 BF16 FLOP/s**. The RTX 5070 Ti floor-selection defect described in the separate integrity handoff is **not present in this J2 SOL call**. `NO_FLOOR` contributes a flag and prevents PASS (`sol_check.py:354-358`); it is not treated as a successful catch/qualification.

However, SOL is a CPU postprocessor configured for H200, not a device selector. It does not validate input hardware/configuration metadata. The actual preflight checks only substring `'H200' in get_device_name()`, without validating SKU/configuration or binding a hardware receipt to clean/profiled samples and SOL. The repository itself distinguishes H200 NVL from the intended H200 SXM. This check also accepts the name `NVIDIA GH200 480GB`. These observations do **not** assert that either configuration necessarily has a wrong numeric bandwidth floor; they show that the requested exact configuration / unknown-mismatch gate is absent. Ordinary RTX/A100 names are rejected before production GPU work.

**Cheapest proofs, MEASURED:** execute the exact extracted preflight check with CPU torch doubles: H200 rc 0; RTX 5070 Ti and A100 rc 4; H200 NVL and GH200 rc 0 (`additional.log:6-10`). Actual SOL on the copied pinned closure reports JUDGE_HW (`additional.log:11`). With harmless large synthetic timings, actual SOL passes raw receipts labelled H200, RTX, and unknown while still reporting H200 constants (`hardware_receipt.log:1-3`). That last proof tests postprocessor binding; it does not bypass the ordinary RTX-rejecting live preflight or establish wrong hardware was actually used.

**Fix direction:** the new release must attest and validate the intended H200 device/configuration, reject unrecognized/mismatched configurations, and bind that receipt to the same timing/profile run and CPU SOL configuration. Keep SOL CPU-only. ROOT must check the real device/configuration before execution; pinning the formula alone is insufficient. No integrity/canary package tests were run or reviewed.

## Per-F1–F7 closure

| Old finding | Current exact-v4 verdict | Actual interface and independent evidence |
|---|---|---|
| F1 actual compose list / tuner rule | **RESOLVED for reviewed source contract** | `routes.py:101-168` reads the actual list, validates six records/modes/positive finite timings/choice and final maps. Independent AST execution of actual compose `prepare@12315` + `_policy_variant`, with only tensor/parent/timing recorders, passes 20 mode/tie controls including 0.399999/0.4/0.400001 us and the actual later T1/T8 pin (`independent.log:17`). Supplied real block/nsys entry controls pass with 24/12 fake captures. Independently forged T128 choices through those real entrypoints reject rc 3 with **zero captures** (`additional.log:16-17`). The borrowed probe labels this deliberate rejection BUG because its original success criterion expected a good control; rc/capture results are the evidence. |
| F2 real typed graph/memory coverage, flush and separation | **PARTIAL; N1/N2 remain blockers** | Real schema-3.28.0 / nsys-2026.3.2 fixture consumes all 8 graph memsets; missing/zero durations, major-version change, stream drift and missing nodes reject. Actual MEMSET table used. Nonempty flush is too weak; range/completion boundaries remain unchecked. No claim of real H200 export acceptance. |
| F3 profile receipt as strict as parent | **RESOLVED for exercised contract** | `nsys_ledger.py:265-325` independently checks candidate path/hash, expect hash, exact iteration count, finite positive bounded prepare time, prepared/post receipts, nonempty trace, full route gate, static after-state, recomputed fingerprint, correctness/late-load arrays and stage. Good control accepts; NaN/zero/wrong iterations/missing trace/post-state false/PASS-only object reject (`independent.log:10-16`); supplied candidate mismatch also rejects. Fresh source/SOL closure preserved below. |
| F4 semantic identity / exact maps / per-shape policy / estimand | **RESOLVED with diagnostic-only limits** | Diagnostic `us` excluded from fingerprints; unrelated status keys, missing policy, and mixed graft/VJ shape reject (`additional.log:12-15`). `gate_partial` enforces the shape's policy before that shape's timing in both drivers (`ab_block_r.py:179-194`, `nsys_drv.py:91-100`); independent bad/empty partial trace rejects. `abjob.py:433-437` INVALIDs profile fingerprints unseen in clean blocks (selftest fp_unseen). Adaptive whole-file program estimand is declared in ADDENDUM3:68-72. No per-route causal/KPERM3/portable-serving claim follows. |
| F5 XML lane diagrams | **RESOLVED** | `_x()` escapes text/attributes. Independent XML parsing of both real-fixture diagrams succeeds with actual template names, each including a real memory-op row (`independent.log:8-9`). Supplied suite parses 48/48. XML parsing only, no browser work. |
| F6 ledger operations/waits/floors/profile clocks | **PARTIAL; N4/N6 conditions remain** | Kernels and graph memory ops now appear; same-stream gaps are observational, cross-stream arrows explicitly inferred, API launch facts shown, per-node queue residence explicitly unavailable. Full shared role floor is labelled `LOGICAL_SHARED_ROLE_FLOOR`, with sharing count/role sum and PLACEHOLDER bandwidth/nominal FLOP/no-routing-receipt provenance (`nsys_ledger.py:492-496,537-584`). Per-op ratios are explicitly not hardware efficiency. P4 gates busy SM/memory/throttle data, but scoped coverage and effective supported readback remain incomplete. |
| F7 actual-start guard / budget / SOL cap / cleanup / release | **PARTIAL technically; exact release constants SUPERSEDED** | Fixed SOL 600+30 rejects ambient SOL_TIMEOUT_S; start guard uses sealed manifest and only honors fake clock in TEST-ONLY; manifest is rehashed pre/post SOL, preventing an ambient/mutated-manifest extension from silently passing. Fresh OUT refusal, warm-up, balanced AB/BA + A/A and mandatory both-arm profile stages remain. N3 cleanup and N5 outer-envelope arithmetic remain useful carry-forward findings. New decision requires a new seal/recheck; no cutoff-based objection or redundant GO question. |

For F4, a profiler fingerprint seen in one clean block is not a sample from every observed policy or a frequency-matched attribution of the whole clean mixture. Report profile operation deltas as descriptive of their recorded policies. The clean whole-file adaptive-program comparison can be diagnostic after repairs; neither `kernel_diff` nor two profiles can exactly attribute a disjoint mixture or isolate KPERM3. No current portable base is promoted by a harness PASS.

## B2 SOL closure, executed helpers, caches and AA identity

**MEASURED, `sol_loader.py` / `sol_loader.log:1-9`:** copied the current manifest's complete combined closure into an isolated mirror, ran the **actual pinned h200/sol_check.py** with installed CPU torch, and audited repository opens. Baseline: rc 1 / FLAG / 24 synthetic timing rows; **zero unpinned repository reads**. Dynamic chain is sol_check → sol_gate_v211 → sol_gate → replica_core → pinned decode TASK/reference/checks/nvfp4; candidate source reads for registry/declaration matching are pinned. No unpinned old shared helper appears.

Weakening actual pinned replica_core/reference floor dependencies in that mirror changes direct SOL to PASS. The **exact extracted v4 wrapper `pins_ok()`** returns 1 on those mutations and 0 after restoration. A forged matching-header default reference `.pyc` with a wrong floor is ignored by the fresh `PYTHONPYCACHEPREFIX`; baseline FLAG is preserved. Wrapper fresh fields-cache behavior and immediate pre/post pin checks remain (`run_job.sh:32-46`). The full selftest's actual SOL good-OUT audit additionally reports 12 repo reads and zero missing new pins. This proves the selected source boundary, not correctness of arbitrary future adapters or environment packages.

The old exact decode path's proven-unreachable `problems/decode_layer/submission.py` was not reopened or made a new pin requirement. No new route/registry/TASK dependency leading there was found. The new integration issue is hardware attestation (N6), not an invented submission dependency.

AA regenerated from actual A with the pinned keep2 policy gives exact bytes/hash **5febaab3df91a884a819969066130d1b**, seven renamed calls and exact manifest rule. Full ASTs of kept `tt_lt__lt_build` and `_gld_lt_prepare` match A/AA, including call arguments, source transformations, flags and cache/default lifecycle code; inverse byte normalization is checked by the harness. No native extension was loaded. Future prepare_fast relocation or changed source/build/cache identity requires a new seal and review; no name-only exemption or blanket concession is granted.

## ROOT preflight and release disposition

**Fixes needed / new sealed revision requirements:** N1 flush identity/coverage; N2 chronology/ranges/function identity; N3 descendant-safe bounded cleanup; N4 supported/effective readback and capture-window P4 coverage; N6 exact hardware/configuration attestation bound to SOL. Carry forward N5's actual-outer-envelope arithmetic when setting any new target-based start guard. Replace superseded budget/GO-end/latest-start release fields through a **new version/seal** following the authority correction, not in-place edits. A changed manifest/source/addendum requires exact hash checks and a new review/recheck; this report approves no prospective revision.

**Environment checks ROOT must perform after technical qualification:** fresh price strictly under $2/GPU-h at the actual release, reviewed batch only, one VM start attempt per hour, fresh result directory, exact synchronized source/prereg/arm/expect/runtime identities, intended H200 configuration, compatible torch/tvm_ffi/sgl_kernel/nsys/schema, supported clock locks with effective readback, exclusive GPU lane, restart warm-up, both-arm prepare gates, full mandatory clean/A/A/profile outputs, and no leftover tagged descendants. Confirm real export coverage; inactive/conditional H200 nodes may fail closed and must not be weakened after seeing data. Enqueue/claim/start can be separated in time: check actual-start conditions at execution, not only before enqueueing. Do not race other release syncs or mutate sealed files while running. Stop the VM between batches and disable keepalive under current authority; do not silently rely on the older AGENTS weekend keepalive terms.

No release_batch `--check`, stub GPU run, clock operation, price fetch, queue inspection/action, VM shutdown or actual environment qualification was performed by this reviewer. Those are ROOT tasks within existing authority, not requests for another GO. A failed/slow mandatory stage means INVALID for that attempt; it does not authorize skipping coverage, polling to pass, rerolls or okc actions.

| Claim/package | Verdict |
|---|---|
| Exact J2v4 shared harness | **NEEDS FIX**, N1–N4/N6 and release transition described above |
| Exact alygg77 v4 concrete whole-file diagnostic release | **NOT EXECUTABLE / NOT RELEASE-READY**; technical blockers and superseded constants |
| Proposed new 27,420/28,320 release | **UNREVIEWED**; new sealed bytes and independent review/recheck required |
| J2 / J2' TBD manifests | **NOT RELEASED**, no concrete qualified candidate seal supplied |
| Current portable base / corrected rnx3 / rnx4 | **NO PROMOTION**; rnx3 NEEDS FIX remains separate, rnx4 under construction outside scope |
| Causal KPERM3 / serving portability | **NOT ESTABLISHED** by a whole-file comparator or harness PASS |
| H200 correctness/performance / real nsys acceptance | **NOT PERFORMED / NOT QUALIFIED** |
| Serving go/no-go | **PENDING** portable-candidate H200 evidence; this diagnostic comparison alone cannot supply it |

## CPU evidence and limits

Scratch scripts and logs are under `/tmp/review_j2v4_sol_cpu/`; invoke with `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1`. `sol_loader.py` and `hardware_receipt.py` use `.venv/bin/python` solely for existing CPU torch. Proof scripts create exclusive scratch files; use fresh scratch names for reproduction. They are not production helpers.

- `selftest.log`: supplied suite **rc 0 / SELFTEST OK**, 89 `ok` lines; nested **23/23** old-v2 regressions and **27/27** v4 cases. Actual suite artifacts: `/tmp/j2v4_selftest.sIdz/`; v4 probe scratch `/tmp/j2v4_regress_l066kxij/`. Green cases include good controls, static checks and synthetic fixtures. They are not 27 independent full GPU old-bug/new-fixed executions.
- `independent.py` / `independent.log`: independently written real-sqlite mutations, actual tuner AST with tie controls, profile receipts, partial shape gates, XML, clocks, preflight subprocess doubles, historical cap arithmetic, and real CPU process-group cleanup proof.
- `additional.py` / `additional.log`: full public accept mutations, prepare-only P4 observation hole, exact preflight hardware-code extraction, policy/status negatives, and independently forged prepare-state rejection before captures through real drivers. Its driver scaffold borrows the supplied fixture machinery; the mutation and asserted boundary are independent.
- `sol_loader.py` / `sol_loader.log`, `sol/*_open.txt`: real current SOL/source/data/cache mutation audit, wrapper pin function, full keep2 regeneration and kept-loader AST identity.
- `hardware_receipt.py` / `hardware_receipt.log`: actual CPU SOL configuration-binding test on synthetic large timings, no canary/integrity tests.
- `closure_before.json` / `closure_after.json`: 147-path exact pin snapshots, unchanged. Preserved v3 harness/package seals also verify. No frozen production/review source was modified; this report is the only repository artifact written.

The real 5070 Ti sqlite fixture provides bounded schema evidence for the parser, including real MEMSET rows and real template names. Twelve-shape fake exports provide public acceptance/control-flow evidence. Neither establishes real H200 nsys export acceptance, GPU launch correctness, clocks, serving portability, speedup, or future release readiness. No timing win is claimed.
