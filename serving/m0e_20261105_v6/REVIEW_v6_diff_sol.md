FIX FIRST

# M0e v6: narrow v5-to-v6 harness re-check

**MEASURED:** `date -u` before this review: `2026-11-08 11:36:45 UTC`; subsequent clock read: `2026-11-08 11:46:46 UTC`.
This is a source/CPU harness review, not H200, patch-numerics or serving qualification. No GPU, VM, vmctl, OKC,
external network, Git mutation or message to another thread was used. The local-loopback test exception is disclosed
under limitations. The only repository file written by this review is this file. Executed packet code was copied into
dev-job `20261108T113650-m0e-v6-diff-sol-989aa6b06b14`.

Retained evidence, scripts, result directories and logs (**MEASURED**, hereafter **ART**):

`/home/yannic/.local/state/dev-job/jobs/20261108T113650-m0e-v6-diff-sol-989aa6b06b14/artifacts/`

Unless otherwise qualified, source references below are relative to `serving/m0e_20261105_v6/`.
`ART/adversarial.py` executes the exact copied guard/scorers with controlled subprocess interleavings and fault stubs;
`ART/adversarial.json` and `ART/adversarial.log` hold the observations. Its input copies are expected at
`$DEV_JOB_SCRATCH/repo/serving/m0e_20261105_v{5,6}`. Faults are CPU fault injection, not measured H200 filesystem failures.
All findings below have executed reproductions. Only finding 1 is asserted to be a demonstrated v6 regression;
findings 2–6 are residual failures in the lifecycle paths and malformed-evidence sweep explicitly requested here.

## Blocking findings

### 1. The changed abort path can release another guard's live flag

**Evidence:** `box/idle_guard.sh:59`, `:87-100`. `owned=1` records that this invocation got past its read-back, but
`abort` no longer checks whether OWNER still equals its id before calling the unqualified `release`. It can also
rewrite another owner's id at `:93`. The v5 implementation checked the current owner before rollback.

**MEASURED reproduction:** `ART/adversarial.py`, cases `abort_race_v5` and `abort_race_v6`:

1. Guard A writes/read-backs its owner, starts its releaser, then pauses in an injected `pgrep` verification failure.
2. Guard B starts normally against the same FLAG and succeeds, with its own OWNER, STATE and FLAG.
3. Let A's verification fail and its abort run. No operator release is issued.

On both versions A exits 1 and B exits 0. On v5 B's FLAG, STATE and OWNER survive A's abort. On v6 **all three are
removed**, although B's job is still active. The B releaser cannot restore its removed protection. This is the
requested two-guard race, with identical interleaving on both versions. No guard source bytes were changed.

**Impact:** a losing acquisition can remove the winning job's protection against idle shutdown. The launcher-level
`run.lock` does not make the helper itself transactional; the requested guard race fails.

**Smallest fix:** serialize acquire/abort/release with one shared filesystem lock and re-check the recorded guard id
under that lock before rollback. A guard that has lost ownership must neither release nor overwrite its successor's
record. Restore the ownership check as part of this fix, rather than treating `owned=1` as lasting authority.

### 2. A failed or partial STATE read is reported as a successful release, destroying the only recovery record

**Evidence:** `box/idle_guard.sh:112-126`. `read -r what mt < "$STATE"` at `:116` is unchecked. Anything other than
`created` or `existed` falls through to removing STATE and OWNER and returning success. The new checked-step release
therefore checks the removals but not the input that determines which flag operation is required.

**MEASURED reproductions:**

- `release_read_eio`: acquire successfully and stop the refresher; inject one failing shell `read` for STATE through
  `BASH_ENV` without changing STATE's valid bytes. The real release returns **0**, prints `IDLE_GUARD released ()`,
  deletes STATE and OWNER, and leaves FLAG. After expiry there is **no releaser** and FLAG remains.
- `truncated_state`: acquire successfully, stop the refresher, replace the state bytes with the partial record `crea`,
  then release. It returns **0**, prints `released (crea)`, deletes both records, and again leaves FLAG with no releaser
  after expiry. This separately tests partial/corrupt persisted evidence, not a successful full write.

Both result directories and the untouched valid STATE in the first fault model are represented in the retained
script/results. No operator release occurs after the injected call.

**Impact:** a transient read error becomes permanent loss of cleanup authority. The creation-time idle check can then
honour this job's flag indefinitely. The tightened check can honour it until its age limit; that is not successful
hand-back and does not satisfy the stated no-orphan condition.

**Smallest fix:** require a successful complete read and an exact valid state grammar (`created`, or `existed` plus
one valid saved timestamp) before any deletion. Unknown/partial/unreadable state must return failure and preserve
STATE, OWNER and the expiry worker. Do not erase the only saved prior timestamp on parse failure.

### 3. The retry worker still exits on unknown ownership or a failed signal-time release

**Evidence:** `box/idle_guard.sh:40`, `:129-139`. `owner_release` converts a failed/empty OWNER read into “not the owner”
and success. The new `until owner_release` loop consequently never retries that failure. The TERM handler explicitly
exits 0 after one release attempt regardless of its result.

**MEASURED reproductions:**

- `expiry_owner_read_eio`: acquire/read-back normally; stop the refresher; make `head` fail only after acquisition and
  across the expiry. At expiry FLAG, STATE and OWNER remain but **no releaser remains**. Clear the transient fault:
  all three still remain, with no process to retry. The OWNER bytes themselves were not changed.
- `term_while_release_fault`: acquire and stop the refresher; inject a transient FLAG-removal error; send TERM to the
  expiry worker. It exits with FLAG/STATE/OWNER still present. Clear the fault: no releaser returns to finish.
- `kill_releaser_early`: kill only the acquired expiry worker with SIGKILL, not the launcher or refresher. Past the
  expiry, FLAG/STATE/OWNER remain and no releaser exists. There is no ongoing liveness supervision after `releaser_up`.

The first two are ordinary error paths in the claimed retry/release guarantee; the third is the specifically
requested early-killed-releaser attack. It is not an assertion that shell traps can handle SIGKILL.

**Smallest fix:** distinguish an unreadable owner from a successfully read different owner; only the latter proves
ownership transfer. Return failure on an unknown owner so retries continue. Preserve/retry a failed TERM-time
release while the guest remains up. Cover early worker death with a supervised, identity-bound release worker
(for example a service with restart/recovery), rather than a one-time `pgrep` check. A remaining crash/power-loss
limitation must be stated explicitly; the present universal live-releaser promise is false.

### 4. The regular-file check has a check/use race and still permits touching a symlink target

**Evidence:** `box/idle_guard.sh:41`, `:52-64`, `:69`, `:108`, `:122`. `plain` checks each pathname once, before OWNER
read-back and worker startup. Subsequent `touch` operations follow symlinks without checking the same inode or using
no-follow operations. The new check establishes only the type at the check instant.

**MEASURED reproduction:** `flag_symlink_after_plain`: begin with FLAG absent and a separate regular target containing
`sentinel`, with mtime two hours old. A `head` wrapper introduces `FLAG -> target` at OWNER read-back, after `plain` has
finished. `start` returns **0** and changes the target mtime to now. `stop` and `release` do not recover the target's
original timestamp: release uses the symlink's saved timestamp. Target contents remain `sentinel`; its metadata was
touched despite the promised refusal/target-preservation rule.

**Smallest fix:** protect cooperating guards with the shared lock from finding 1 and use no-follow, inode-bound
operations for FLAG/STATE/OWNER. Repeating `[[ ! -L ... ]]` alone leaves the same check/use race. At minimum, every
mutation must fail without following a replaced link; retain the original flag identity and timestamp safely.

### 5. Stage 2b still passes missing/null library hashes and malformed decision values

**Evidence:** `box/stage2b_score.py:127-137`, `:159`, `:240-244`, `:349`, `:377`. The changed setup check requires a
nonempty dict, but not actual `{relative_path: md5_string}` entries. The mapped-library check compares two `.get()`
results, allowing absent expected and actual hashes to compare equal. Other numeric decisions use Python's bool/int
equality or accept impossible negative memory.

**MEASURED complete-score reproductions, all `STAGE 2 PASS`, exit 0, findings `[]`:**

- `ART/unlisted_so.json`, directory `attacks/unlisted_so_missing_md5`: append an unlisted
  `.../sglang/srt/rust_extensions/unlisted.so` to the patched scheduler's raw maps and aggregate package list, omitting
  the aggregate `md5` key. Preserve the genuine TreeCore entry and every other passing record. At `:243`, absent
  expected hash **None equals absent actual hash None**. The library is accepted without any hash proof.
- `so_digest_missing`: replace the TreeCore digest with null in both setup dictionaries and the mapped records.
  The new dict check passes, and so does the final score, with no usable library digest left.
- `client_rc_boolean`: set patched c1 client `rc=False`; `rc != 0` accepts it as a successful process exit.
- `overlay_count_boolean`: set overlay `compare_error_count=False`; it stands in for numeric zero.
- `negative_gpu_memory`: set patched post-stop `gpu_used_mib=-1`; it passes the free-memory gate.

The hash cases directly contradict PREREG condition 4(f), `PREREG_m0e.md:248`: every mapped bundled .so must have the
image's md5. The client rule is `serving/tools/STAGES.md:86-87` (each client exits 0). These are residual holes in the
requested malformed-evidence sweep, not new claims about real H200 records.

**Smallest fix:** validate both setup inventories as nonempty mappings of valid relative paths to 32-hex MD5 strings;
require each mapped .so to be listed and to carry its own valid MD5 before comparing. Require exact integer types
for exit/error counts, excluding bool, and finite nonnegative memory values before threshold comparisons. Add the
missing-expected/missing-actual hash case as a full-score negative fixture.

### 6. Stage 3 still accepts malformed inventories, warm-build records and hook widths

**Evidence:** `box/m0e_score.py:124-125`, `:133-135`, `:205-206`, `:230-244`. The new warm check validates only outer list
type/length; several other decisions still accept a different record type or impossible values.

**MEASURED complete-score reproductions, each `PASS`, exit 0, findings `[]` (`ART/adversarial.json`):**

| case | only changed evidence | why it passes |
|---|---|---|
| `hook_T_boolean` | first hook forward `T=True` | `[True, 8, 33, 400] == [1, 8, 33, 400]` |
| `warm_built_invalid_list` | warm `built=[null, {}]` | the changed check validates only list length |
| `items_done_mapping` | Part B `items_done={planned_tag: false, ...}` | len/set/membership treat dict keys as the completed list |
| `memory_boolean` | item memory values `true`, `true`, `false` | `isinstance(bool, int)` is true |
| `phase_times_empty_negative` | `inverse_s=[]`, `reference_s=[-1]` | empty-list `all()` and finite negative durations pass |

These mutations start from the complete passing fixture and run the final scorer, including artifact recomputation;
they are not isolated helper-return observations. Producer types are explicit at `box/m0e_probe.py:175-176`,
`:332-342`, `:385`, `:429-438`. In particular the requested real hook widths and completed-item inventory are decisions,
not merely report formatting.

**Smallest fix:** validate required inventories as lists of the expected element type before set/membership checks;
require exact integer hook widths and memory counts (excluding bool); require the two warm-build entries to be finite
nonnegative elapsed times. Validate phase-time element domains, and use the producer's planned nonempty inventories
where their presence is required. Keep verdict computation independent of the producer's conclusions.

## Requested checks and separate notes

### Kimi's exact three findings

**MEASURED:** all eight retained Kimi scripts were independently copied, path-adjusted and executed on v5 and v6
(`ART/rerun_kimi.py`, `ART/kimi_runs.json`, `ART/kimi_v{5,6}/`). Their exit status alone is not their contract verdict;
I read their JSON observations.

- OWNER symlinked to `/dev/null`: v5 returns 0 and strands FLAG/STATE; v6 refuses with exit 1, leaves neither, and has
  no releaser. **Exact finding closed**, `box/idle_guard.sh:52-57`.
- Partial rollback with permanent removal fault: on v5 OWNER and the releaser disappear while FLAG/STATE remain;
  on v6 OWNER and the live releaser survive past expiry. Kimi's original `contract_ok` remains false under a permanent
  fault because it demands removal; that is expected, not a new failed v6 contract. The transient B3l fixture proves
  eventual release after fault clearance. **Exact finding closed**, `:119-124`, `:90-96`, `:139`; broader errors above
  remain.
- Patched `pythonpath_given=False` or `""`: v5 passes both; v6 returns `STAGE 2 FAIL`, exit 1, naming PYTHONPATH.
  **Exact finding closed**, `box/stage2b_score.py:339-347`.

### Refusal, retry and idle shutdown

**MEASURED:** additional refusal matrix, all three paths crossed with symlink/FIFO/directory: every acquisition
refuses, leaves the target's bytes and mtime untouched, and starts no child (`adversarial.json`, `refusal_matrix`).
This fast refusal improves v5's potentially blocking/symlink-following acquisition. It does not clean up an already
existing keep-up flag: preserving someone else's flag is intentional. A special/malformed existing flag can therefore
still inhibit the real idle check, and the real VM file types were not inspected here.

**MEASURED:** `retry_default60` uses the production default, not the test's shortened retry. After an expiry removal
fails and the fault clears, FLAG/STATE/OWNER and the releaser are still present after another second; FLAG mtime is
unchanged. **Source-derived:** `:139` waits 60 seconds before retrying, adding up to that delay after recovery; a
permanent fault can retain the flag for the guest's lifetime. Unlike v5's failed one-shot, it can recover later.
The retry loop itself never refreshes FLAG. The refresher at `:67-69` and `stop` at `:108` do. Findings 2–3 establish
that the claimed universal fallback is still absent, including after the job ends. The creation-time check has no
flag-age expiry; the tightened check has the documented age limit. Neither is proof that the job handed its flag back.

### Diff scope and non-fix changes

**MEASURED:** GNU `diff` with exactly the three supplied textual normalizations reproduces all listed counts:
REPORT 224; PREREG 133; MD5SUMS 56; PINS 18; idle test 137; guard 79; stage2b fixtures 34; stage2b scorer 23;
SESSION_DIFF 22; stage3 scorer and fixtures 12 each; run_m0e 4; stop-plan test 2.

**Correction to “everything else is rename-only”:** there is one additional source diff:
`tools/seal_v5.py -> tools/seal_v6.py`, **47 changed lines** under the stated normalization
(`ART/all_source_diff.json`, `ART/diff_tools_seal_v6.py`). The brief's file set omitted the differently named pair.
I inspected it: current-packet Python identifiers move from V5 to V6 (`:23-30`, `:93-139`), and the old-v5 seal table
is added (`:46-47`) and verified by the existing loop (`:103-110`). This strengthens preservation checks and changes
no runtime launcher/scorer behavior. It is explained here and is a scope note, not another blocker. No added/removed
source file remains after matching the sealing-tool rename. Evidence outputs, reviews, DECISIONS and STAGES are
separate unsealed records, not covered by “rename-only.”

- `box/run_m0e.sh:13-14`: comment-only authorization wording; no shell behavior change.
- `tests/test_stop_plan.py:337`: adds rejection of an old-v5 launcher path; stricter source test only.
- `box/operator/SESSION_DIFF.md:18`, `:73-99`: historical-path documentation, new v6 guard description and the corrected
  post-watch command envelope. Documentation only. The overbroad lifecycle claims are covered by findings 1–4.
- `stop_plan.py` and `remote_preflight.sh` remain byte-identical; `session.py` is rename-only. No other unexplained
  runtime change was found outside the specified fixes.

### Fixture provenance and fail-first reproduction

**MEASURED source comparison:** the new expected literals follow the independently stated rules: transactional
acquire/release and target preservation (`PREREG_m0e.md:143-163`), explicit package/type requirements (`:229-253`), and
hook/warm record requirements (`:406-410`). The fixture comments cite these rules and the actual producer schema
(`tests/test_idle_guard.py:239-248`, `tests/fixtures_stage2b.py:288-293`, `tests/fixtures_scorer.py:209-218`). They do not
ask the scorer what verdict to expect.

**MEASURED, with v6 fixtures and exact v5 production guard/scorer bytes on independent copies:**

| suite | v5 production code | v6 production code |
|---|---|---|
| idle guard | 40/45, exit 1 | 45/45, exit 0 |
| stage 2b scorer | 68/74, exit 1 | 74/74, exit 0 |
| stage 3 scorer | 79/82, exit 1 | 82/82, exit 0 |

Individual v5 fixture failures reproduced: B3l, B3m, B3m2, B3o, B3p; K16, K17, K18, K20, K21, K22; V11a, V11b, V11c.
**B3n and K19 are passing controls on v5**, as REPORT says; “each fails on v5” must exclude those controls.
**K18/K20/K22 already crash v5's scorer**, so their fail-first fixture failures show improved diagnostic handling,
not v5 false PASS. The v6 fixtures catch the exceptions without accepting them as a valid expected FAIL verdict.
No test or expected outcome was weakened. See `ART/v5code_*.log`, `ART/v6_*.log`.

Additional successful copied-code regressions: stop plan **27/27**, flow **28/28**, operator paths **22/22**, finalizer
**21/21**. Initial finalizer execution lacked copied dependencies and failed; after supplying the unchanged canonical
tools, frozen M0d patch, read-only Git archive source and repository Python environment, it passed
(`v6_test_finalizer_with_dependencies.log`). This does not upgrade the six adversarial failures into a pass.

### Decisions, deadlines, price and budget

**MEASURED:** `DECISIONS.log:4` matches `dev/research/T3_TASKS.md:1512`: ONE H200 start carries to v6, with unchanged
stage-1/review/price/budget conditions and exemption. The sealed PREREG/REPORT's PENDING wording is the supplied,
explained historical note and **is not a finding**. The current review does not satisfy “nothing to fix.”

**MEASURED on fake clocks/actual extracted code:** stop-plan tests pass **27/27**; Kimi's price audit passes **12/12**
on v6. `session.py:208-213` still requires exactly one matching quote, finite USD per GPU hour, `0 <= price < 3`;
exactly $3 is refused. `:225` retains the freshness assertion. No live price or control-plane endpoint was queried.

**MEASURED source/arithmetic:** `stop_plan.py:22-38` retains BOX_HARD_END S+4570, RECOVERY_END S+4660, STOP2_AT S+4790,
STOP_SESSION_END S+4835, FUSE_AT S+4840 and CONFIRM_END S+5080. The independent fuse is armed before start
(`session.py:214-228`). No v6 deadline changed. Kimi's post-watch reproduction returns S+5169.2 = **86.1533 min** on
v6; the documented 30-second-command envelope is S+5170 = **86.1667 min**, below 90. This validates commanded-work
bounds, not physical billing cessation. As already disclosed in PREREG, an unresponsive cloud is not bounded from
here. Idle-guard retries do not extend the PC-side stop deadlines; their failure modes above undermine the independent
guest idle fallback. Actual H200 stop time, future duration and cost remain **CLAIMED/unmeasured**.

### Seals

**MEASURED twice, using root-relative PINS from the repository root and directory-relative MD5SUMS from each packet:**

| packet | PINS rows passing | MD5SUMS rows passing |
|---|---|---|
| v2 | 21/21 | 32/32 |
| v3 | 39/39 | 49/49 |
| v4 | 39/39 | 50/50 |
| v5 | 39/39 | 50/50 |
| v6 | 39/39 | 50/50 |

v6 identities match the request exactly:

- PREREG `612a2c2b5203ea2e42c9440878888f27`;
- PINS `d3514ac5234be0bcef6298d8368d71be`;
- MD5SUMS `cce5b6cf79188588539cf79154e3db87`;
- patch `6afbe2f6bdd6579f4c71f4873abf3877`, **245,128 B**, byte-identical across v2–v6.

Receipts: `ART/seals_v{2,3,4,5,6}.json`, `ART/final_seals.json`. This review is deliberately outside the existing seal;
no sealing tool was run against an original packet.

## Limitations and execution exception

No real H200, VM filesystem/process behavior, guest shutdown delivery, provider stop, live price, stage 2b/3 run,
real-model agreement or patch performance was verified. The unchanged heavyweight CPU patch fixtures were not rerun
as part of this diff review. Existing rehearsal receipts were not independently rescored in this turn.

One unchanged broader suite, `test_stage2b_arm.py`, was inadvertently attempted on the scratch copy. It uses a
**local-loopback fake HTTP server**, so this exceeded the literal no-network instruction. It failed because the copy
initially omitted the pinned tiny client, then could not read the missing ids file. I did not repeat it. No external
network request was made, and no arm-driver pass is claimed. The relevant narrowed scorer/guard/stop fixtures and
adversarial runs above do not require network.
