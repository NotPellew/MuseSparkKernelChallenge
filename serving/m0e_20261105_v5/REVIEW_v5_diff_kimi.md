FIX FIRST

# M0e v5 narrow v4-to-v5 re-check

**MEASURED:** review time `2026-11-08 10:59:05 UTC` (`date -u`). CPU only; no GPU, VM, `vmctl`, OKC, network or Git mutation. Every executed packet script was on a copy in dev-job session `20261108T103150-m0e-v5-diff-kimi-6c942f0ef783`. This is a harness diff review, not a patch-quality verdict.

Retained evidence and reproduction scripts:

`/home/yannic/.local/state/dev-job/jobs/20261108T103150-m0e-v5-diff-kimi-6c942f0ef783/artifacts`

## Blocking findings

### 1. A successful acquisition can still strand the flag when OWNER accepts a write but cannot read the id back

`box/idle_guard.sh:44-46` writes the owner id and starts the expiry releaser, but never checks that `owner_id` returns that id. `releaser_up` at `:67-70` checks only for a matching process. Later, `owner_release` at `:106-107` refuses to release unless the recorded owner equals the id.

**MEASURED reproduction (`repro_scripts/extra_idle_devnull.py`, `extra_idle_devnull.json`):** I made `$FLAG.m0e3.guard` a symlink to `/dev/null`, used a one-second expiry/grace, and made no operator release call. The write to OWNER succeeded but read back empty. `start` returned **0** and printed `IDLE_GUARD started`; after the would-be expiry, both flag and state still existed and no releaser remained. This is the same billing exposure as the original `/dev/full` hole, but here acquisition reports success.

**Smallest fix:** immediately after the OWNER write, require `[[ "$(owner_id)" == "$id" ]]` before starting the releaser; otherwise abort and refuse the launch. Add this `/dev/null` case as a fail-first fixture.

### 2. A rollback error removes the owner and then kills the only remaining fallback

`release` combines `rm -f "$STATE" "$OWNER"` at `box/idle_guard.sh:100` and does not stop on a removal error. If STATE removal fails but OWNER removal succeeds, `abort` at `:82-83` sees that the owner no longer matches and kills the expiry releaser—the opposite of its comment that the releaser stays when rollback could not remove STATE.

**MEASURED reproduction (`repro_scripts/extra_idle_rollback.py`, `extra_idle_rollback.json`):** a directory at `idle_guard.pid` forced the post-flag acquisition failure. An injected `rm` preserved STATE and FLAG but removed OWNER, modelling a partial rollback failure. No operator release was made. `start` returned **1**; after the would-be expiry, FLAG and STATE remained, OWNER was gone, and there was no releaser. PREREG `:105-110` explicitly promises that the releaser remains as the fallback when rollback cannot remove STATE.

**Smallest fix:** make STATE removal a checked step before removing OWNER, and never kill the expiry releaser while this guard's STATE survives; if necessary, preserve or restore a valid OWNER id so that releaser can retry. Add the partial-removal failure as a fail-first fixture.

### 3. A falsy malformed `pythonpath_given` passes on the patched arm

At `box/stage2b_score.py:336-340`, the new presence check rejects an absent key, but the value comparison uses `(given and os.path.realpath(...))`. On the patched arm, `False` and `""` are neither `None` nor truthy, so both comparisons are skipped. The record is accepted although it does not record the overlay path required by PREREG condition 4(g) at `:207-209` and the patched-PYTHONPATH rule at `:192-193`.

**MEASURED reproduction (`repro_scripts/extra_scorers.py`, `extra_scorers.json`):** starting from the complete passing fixture, I changed only the patched arm's `pythonpath_given` to (i) `False` and (ii) `""`. Each full score returned **STAGE 2 PASS, exit 0, with no package findings**. The producer writes either the actual string or `None` (`box/stage2b_arm.py:188-195`), so either value is malformed evidence and must fail closed just like an absent key.

**Smallest fix:** branch explicitly on the arm: stock requires `given is None`; patched requires a string whose realpath equals the expected overlay path. Do not use truthiness as evidence. Add both malformed values beside K14/K15.

## Non-blocking note: the 84.67-minute wording omits post-watch commands

`REPORT.md:24-29` and PREREG `:464-469` say all of our commands end by S+5,080 s = 84.67 GPU-min. However, after `stop_sequence`, `session.py:167` can issue a 30-second fuse-disarm and `:172-173` always issues two timer checks, each with the default 30-second command timeout from `:23`.

**MEASURED on the actual AST-extracted cleanup with a fake clock and hanging local commands (`post_watch_audit.json`):** entering at S+5,079 with STOPPED observed produced fuse-disarm and timer commands ending at **S+5,169.2 s = 86.153 GPU-min**. Thus 84.67 is not an all-commands bound. It is still below Yannic's **90 GPU-min** cap, so this does not independently block the start. Correct the documentation or add the post-watch envelope to it. A cloud that never honours stop remains explicitly unbounded (PREREG `:470-471`).

## Requested checks

### 1. The original three holes

**MEASURED:** all my original adversarial scripts pass on v5 with only the packet path changed: **15/15 scorer cases, 2/2 idle cases, and the `/dev/full` case; zero contract failures** (`adversarial_scorers.json`, `adversarial_idle.json`, `adversarial_idle_devfull.json`). In particular:

- absent process `pythonpath` is rejected at `box/stage2b_score.py:264-266`;
- the scheduler must map a TreeCore `.so` at `:295-299`;
- a mutant beside a witness requires a present, explicit null at `box/m0e_score.py:330-339`;
- the original OWNER-directory and `/dev/full` acquisition cases clean up correctly.

Findings 1-3 above are new cases not covered by those scripts or B3g-k/K10-K15.

### 2. Absent-versus-null sweep

**MEASURED source audit:** AST counting confirms **99 `.get()` calls in each scorer**, 198 total (`get_counts.json`). The six changed decisions are present: `items_failed` (`m0e_score.py:233-235`), the mutant value (`:330-339`), process `pythonpath` (`stage2b_score.py:255-266`), TreeCore (`:295-299`), tree `image` (`:307-317`), and `pythonpath_given` presence (`:335-340`). I found no other absent-key-as-PASS/null decision in the requested sweep. Finding 3 is a falsy-value false PASS at one of those touched decision sites, not another absent-key case.

### 3. Non-fix changes

**MEASURED from the raw diffs:** no unexplained behavioural change was found.

- `session.py:149` and `:244` change only the two v5 packet paths.
- `run_m0e.sh:20` changes the packet path; `:13-14` records the granted exemption in a comment.
- `test_stop_plan.py:337` follows the path and additionally rejects the old v4 path, a stricter test.
- `test_stage2b_arm.py:8` and `test_finalizer.py:8` are docstring command-path changes only.
- `SESSION_DIFF.md:79-84` adds documentation only.

The GNU-`diff` normalization independently reproduced the brief's file list and counts, including PREREG **194** and REPORT **323** changed lines (`normalized_diff.json`, `gnu_PREREG_m0e.md.diff`, `gnu_REPORT.md.diff`). Byte-identical files were excluded before normalization. `patch.diff`, `stop_plan.py`, `remote_preflight.sh`, and every other sealed file not listed in the brief are byte-identical.

### 4. Fixture provenance and fail-first reproduction

The expected outcomes are stated from PREREG's rules, STAGES.md, and the producer's record schema—not inferred from scorer output: mutant null/witness and `items_failed` (PREREG `:341-359`; `m0e_probe.py:303-309` and `:429-438`), package completeness/TreeCore (PREREG `:188-209`), and transactional acquisition (`:102-121`). V9b, K12b and K15 are explicit passing controls.

**MEASURED independently on copies, with v5 fixtures and exact v4 production scorer/guard bytes:**

| suite | v4 code | v5 code |
|---|---:|---:|
| `fixtures_scorer.py` | **76/79, exit 1** | **79/79, exit 0** |
| `fixtures_stage2b.py` | **62/67, exit 1** | **67/67, exit 0** |
| `test_idle_guard.py` | **34/39, exit 1** | **39/39, exit 0** |

The individual outcomes reproduce the builder's table for **V9a/V9b/V10a/V10b, K10-K15, and B3g-B3k**: V9a/V10a/V10b, K10/K11/K12/K13/K14, and B3g/B3h/B3j/B3j2/B3k fail on v4 as claimed; B3i and all controls behave as claimed; every named case passes on v5. See `repro_v4_*.log` and `repro_v5_*.log`.

### 5. Yannic's decisions and enforcement

**MEASURED documentation:** all three decisions are recorded as supplied in PREREG `:31-43`, `:455-475`, and `:548-558`, and in REPORT `:14-29`: one H200 start for patch `6afbe2f6`, conditional on seal/re-check/stage 1, 90 GPU-min and strictly under $3/GPU-h; the four-item numerics-only exemption; and a separate report-only add-on outside v5 that does not delay it. Stage 1 is now recorded at `STAGES.log:1`.

- **Price, MEASURED by executing the AST-extracted actual expressions:** 12/12 synthetic cases behaved correctly (`price_gate_audit.json`). `session.py:207-213` requires exactly one eu-north1 H200 quote, finite, USD per GPU hour, with `0 <= price < 3`; exactly $3, negative/nonfinite values, wrong currency/unit, and absent/ambiguous quotes refuse. `:225` requires use within 20 seconds. No live quote was fetched.
- **Budget, MEASURED:** `stop_plan.py:22-38` retains the reviewed deadlines and fuse; the independent fuse is armed before the start at `session.py:214-228`. `test_stop_plan.py` passed **27/27**, and envelope rows remain **78.25, 80.40, 81.15, 83.67, 84.67 GPU-min**. The post-watch qualification is the non-blocking note above.

### 6. Seals

**MEASURED with correctly rooted `md5sum -c`:**

- v5 PREREG `2523f47fb038840b88afc6ec0b94910c`, PINS `f40488886bd4234300964d12718b6739`, MD5SUMS `3ed19b0c6a14586763b1bae647e0851c`; **39/39 PINS and 50/50 MD5SUMS rows pass**.
- v2 (**21 PINS, 32 MD5SUMS**), v3 (**39, 49**), and v4 (**39, 50**) also pass all their seal rows.
- `patch.diff` is **245,128 B**, md5 `6afbe2f6bdd6579f4c71f4873abf3877`, unchanged.

Additional v5 regression runs on copies passed: stage-2b arm **14/14**, flow **28/28**, operator paths **22/22**, and finalizer **21/21** (`repro_v5_*.log`).

## Not verified

No real H200 or live VM behaviour was exercised: SM90 refusal/summary emission, real SSH/cloud timing and stop completion, the live idle script, and box `pgrep` behaviour remain unverified. No fresh spot quote was obtained. I did not repeat the full stage-1 patch suite or review the patch itself; this verdict concerns the v4-to-v5 harness diff.
