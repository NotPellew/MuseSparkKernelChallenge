FIX FIRST

# M0e v8 sealed-packet re-check

**MEASURED:** the retained earlier attempt read `date -u` at `2026-11-08 14:00:58 UTC`, `14:15:33 UTC` and `14:17:48 UTC`. This continuation read it at `2026-11-08 14:24:21 UTC` and, before updating this review, `2026-11-08 14:29:21 UTC`.

This is a source/CPU harness review. It grants no H200 qualification. Three blocking findings follow: two damage other entries under the requested filesystem interleavings, and one produces a full-scorer false PASS. The v6 scorer findings 5 and 6 are fixed in their exact reproductions. The prescribed minimal-guard method and its leftover-flag policy are not reopened.

Only this review file was written in the repository. Packet code executed on copies in dev-job `20261108T140101-m0e-v8-sol-review-9a27200fe522`. Git was read-only. No GPU execution, compiler, VM, vmctl, OKC or external network was used. `test_stage2b_arm.py` used its authorized **local-loopback fake HTTP server**, fake GPU command and fake package mappings. No secrets were printed or copied; the idle-check API fixture was reduced to its cloud-init script property before copying.

Retained evidence (**ART**):

`/home/yannic/.local/state/dev-job/jobs/20261108T140101-m0e-v8-sol-review-9a27200fe522/artifacts/`

**MEASURED:** the dev-job session is finished (`session_open: false`). Its final `failed` status is the intentional v6 fail-first test's exit 1, not an unfinished run; existing scratch remains retained (`scratch_removed: false`). No existing scratch was deleted.

Source references below are relative to this packet unless stated otherwise. `ART/review_attacks.py`, `review_attacks.json`, `review_attacks.log`, `extra_attacks.py` and `extra_attacks.json` retain the independent reproductions. Their filesystem wrappers perform real competing rename/create/unlink operations at a specified syscall boundary on the exact copied functions, under the real directory flock; they neither alter packet source nor manufacture a successful syscall result. These are controlled CPU interleavings, not observations of an H200 filesystem race.

**MEASURED continuation:** `ART/continuation_checks.py` freshly verifies every original v2-v8 seal and compares every file listed by each packet's MD5SUMS with its retained tested copy: **zero mismatches** (`ART/continuation/copy_mismatches.json`). It reruns the scorer, guard, stop, flow, operator-path and schema-versus-dryrun suites, v6 scorer/v7 guard fail-first checks, all three new quarantine/put-back races, the full-scorer health contradiction with passing clipped-window controls, the device-source proof and fake-clock price/stop audits. `ART/continuation/*.log`, `guard_races.json`, `health_cases.json` and `seals.json` retain the fresh results. Other complete results from the earlier attempt are reused only after reading their terminal summaries and retained JSON; these are this review's earlier receipts, not the builder's report.

## Blocking findings

### 1. Decision D's quarantine can overwrite or delete an unrelated entry

**Severity: blocks for damage to something not ours. Confidence: high, reproduced.**

**Evidence:** `box/idle_guard.py:123-135`, `:212-228`. Release checks FLAG's inode and then unlinks its pathname. D's supposedly private quarantine name is an ordinary name in the shared flag directory. `lexists(q)` followed by `rename(FLAG, q)` does not reserve it, and POSIX rename replaces a regular destination. Later, the checked `lstat(q)` and `unlink(q)` are separate operations. Neither inode check binds its unlink to that inode. `REPORT.md:29-35` and `PREREG_m0e.md:130-136`, `:160-162` overstate the protection.

**MEASURED reproductions, exact copied `stale_flag` while holding `lock()`:**

1. `quarantine_created_after_existence_check`: return the real absent result from `lexists(q)`, then create another owner's regular file at q before the subsequent rename. The guard overwrites it, finishes successfully (`None`, meaning acquisition may continue), and logs a stale-file deletion. A held fd proves the other file's link count became **0**.
2. `quarantine_swapped_after_checked_lstat`: let the moved stale inode pass the real quarantine lstat, then replace q with another owner's regular file before the unlink. The guard deletes that replacement and reports successful stale cleanup. The victim inode was **37496101**, while the deletion log claims inode **37496096**; the victim's held fd reports link count **0**.
3. `accepted_R6_release_control` (the script's historical case label): let release's real lstat observe its own inode, then replace FLAG with another owner's file before the unlink. `remove_if_ours` returns **True, "removed"**; the victim's held fd reports link count **0**. This confirms the disclosed R6, rather than claiming a newly discovered regression.

None relies on a symlink being followed. Repeating the check is insufficient. Cooperating guards cannot interleave here because of the directory lock; these cases require a writer that does not honor it. R6 expressly discloses the release race and claims no other writer exists. I treat that as the accepted minimal guard's single-writer assumption, not a separate new blocker. The blocking cases are D's newly added quarantine operations: the purported private destination is neither reserved nor isolated, and R10's claim that swaps delete nothing is false. Decision D requires the identity re-check and no-replacement restoration; the brief expressly asks for swaps inside this sequence. No claim is made that an ordinary single-writer run triggers these races. The continuation freshly reproduced both D cases, each with the victim's held fd reporting link count **0** (`ART/continuation/guard_races.json`).

**Smallest fix direction:** use a genuinely reserved quarantine namespace for D, e.g. an exclusively created private directory with a pinned directory fd and an initially absent child slot, rather than a predictable unreserved filename in the shared directory. Move without replacing a destination, verify the moved entry before deletion, and check/delete only within that controlled namespace. Restore mismatches without replacement, or retain/report them if restoration is impossible. Document its writer/permission assumptions; do not promise protection from a hostile same-UID process able to mutate that private namespace. The same approach can harden release if its disclosed R6 limitation is to be removed. Add the two D interleavings as negative fixtures; a second `lstat` alone is not a fix.

### 2. The directory put-back can replace another owner's directory while claiming nothing was deleted

**Severity: blocks for damage to something not ours. Confidence: high, reproduced.**

**Evidence:** `box/idle_guard.py:224-226`, `:243-253`. For a moved-aside directory, `put_back` first checks `lexists(FLAG)` and then uses ordinary `rename(q, FLAG)`. A directory appearing in between can be replaced if empty. This is precisely the no-replacement promise in decision D's implementation notes, not merely inability to restore when the destination is occupied.

**MEASURED reproduction:** `putback_overwrites_new_empty_directory` in `ART/review_attacks.py`:

1. After the initial stale-file check, replace FLAG with a directory. The guard moves that directory to q and correctly detects the inode/type mismatch.
2. In put-back, let the real destination check observe absence, then create an unrelated empty directory at FLAG before rename.
3. The exact guard replaces that directory. Its held fd reports link count **0**; FLAG now has the moved directory's inode **37495610**, replacing victim inode **37495593**.
4. The result says **“nothing deleted; the entry was put back at the flag path; refusing”**.

The existing R10 fixture only covers a destination already present at the check. It misses this check/use interleaving. As in finding 1, a writer ignoring the directory lock is required; no claim is made that two cooperating guards trigger it.

**Smallest fix:** use an atomic no-replace directory rename (Linux `renameat2(..., RENAME_NOREPLACE)`), or refuse and retain/report the quarantined directory when no such operation is available. Never fall back to a check followed by ordinary replacing rename. Preserve the newcomer and report the quarantined entry accurately. Cover the non-directory rollback's private-name unlink with finding 1's controlled quarantine too.

### 3. Stage 2b trusts a recorded health cap to widen the sealed 600-second success window

**Severity: blocks for a false `STAGE 2 PASS`. Confidence: high, reproduced through the full scorer. This is not a demonstrated extension of the launcher's physical VM budget.**

**Evidence:** `box/stage2b_score.py:142`, `:456-460`. Any positive float is accepted as `caps.health_s`, and readiness is compared only with that record's own cap. The sealed rule says a server not healthy within **600 s fails the arm** (`PREREG_m0e.md:279-280`). The launcher allows at most that health window; it may clip it down to **60 s**, preserving fixed client/proof/stop allowances (`box/run_m0e.sh:243-254`).

**MEASURED reproduction:** `ART/extra_attacks.py`, complete passing stage-2b fixture with only the patched arm's two floats changed:

- Control: `health_s=601.0`, `caps.health_s=600.0` -> `STAGE 2 FAIL`, exit **1**, finding `patched: never healthy within 600.0 s`.
- Attack: keep `health_s=601.0`, change `caps.health_s=602.0` -> **`STAGE 2 PASS`, exit 0, findings []**.

Both fields are individually schema-valid. This is the requested record/plan contradiction that the single-field canned mutation values miss. Health is a verdict input, notwithstanding the overbroad “health ... seconds ... never a verdict input” statement at `PREREG_m0e.md:780-781`.

**MEASURED continuation:** all five fresh full-score cases have the expected control relationship: ordinary **87/600 s PASS**; **601/600 s FAIL**; **601/602 s PASS** (the bug); valid clipped **59/60 s PASS**; over-clipped **61/60 s FAIL** (`ART/continuation/health_cases.json`). No score expectation was altered.

**Smallest fix:** constrain the recorded caps to the launcher's possible values: health in **[60.0, 600.0]** (retain smaller clipped windows), client **60.0**, stop **90.0**; continue checking measured health against its recorded cap and the sealed maximum. If exact clipped-window provenance is required, bind it to an independently recorded launcher allowance. Add the two-field case above and a valid clipped-window control. Do not require exactly 600.0, which would reject genuine clipped runs.

## Guard checks and separate notes

**MEASURED:** the unchanged copied v8 suite passes **79/79**, including the two extracted real idle-check scripts, existing regular/symlink/directory/FIFO refusals, symlink target preservation, eight simultaneous guards, failed writes, every named kill hook, job death, expiry, corrupted pid/start records, bounded directory-lock waits, stale btime cases and D's before-rename swaps. `ART/test_idle_guard.log` is the independent run. The suite kills at its named hooks; it does not enumerate every machine instruction or syscall interleaving. Findings 1-2 exercise boundaries those hooks omit.

**MEASURED additional checks:**

- `ART/extra_attacks.json`: the exact copied CLI with FLAG=`/dev/null` refuses with exit **1**, creates no results record, and leaves the character device's inode/mode/mtime unchanged. It only lstats the device; it does not open or touch it.
- A symlink as the flag's immediate parent/lock directory refuses with exit **1** through `O_DIRECTORY|O_NOFOLLOW`; the target directory remains empty. There is no separate lock file to redirect (`box/idle_guard.py:90-109`). Locking a pathname's directory does not promise safety against replacing its ancestors or writers ignoring that lock.
- The refresher uses its held fd for `utime`, so a replacement symlink's target is not touched (`:158-178`); copied C3/C4 and job-death/kill-hook cases pass. Its path-identity check happens on refresh ticks, so path-swap detection may take up to the **120 s** refresh period; job-death checks use the **5 s** check period. With an unreadable pidfile, stop deliberately signals nothing; job identity/deadline still bounds the child. No live refresher after the tested job/session lifetimes was observed. No universal guarantee under corrupted records, an unkillable process or clock faults is asserted.
- R6's unowned deletion is reproduced in finding 1. The directory lock closes the two-cooperating-guard race from v6; it does not close that separately requested interleaving.
- **Yes, D can delete a flag owned by a live process of this boot.** `R8_live_owner_old_wall_mtime` holds the flag open in the still-live reviewer process and supplies an mtime earlier than btime. D deletes it and logs success; the open fd's link count becomes **0**. This models the timestamps left by the documented forward clock correction; it does not change this PC's clock. It confirms that the prescribed mtime predicate is not proof that no live process owns a flag. I treat R8 as an inherent limitation of the explicitly prescribed decision D, not a new implementation finding or evidence that the box is synchronized. Guest clock/NTP state remains **CLAIMED**.
- Missing, absent, malformed and duplicate ordinary `btime` rows refuse with the flag intact (D6); equality with btime also refuses (D2). `boot_time()` expects the kernel's exact `btime ` spelling, not arbitrary whitespace grammars. Real guest `/proc/stat` was not read.
- I also attempted sequential cooperating guards with the old acquisition record, looking for inode reuse: **150** new acquisitions did not reuse its recorded inode. No inode-reuse finding is claimed (`two_cooperating_guards_old_release_after_inode_reuse`).

**Keeping the flag through fetch is sound on the normal path for both allowed idle checks.** `run_m0e.sh:119-121`, `:185-187` stops refreshing without deleting; `session.py:137-153` fetches before the one bounded release. Both real idle scripts honor the fresh flag; after release, both can shut an otherwise idle guest down. The creation-time script honors a leftover indefinitely; the yaml script ignores it once old enough. The normal run and recovery finish well inside the yaml flag's age window. Accepted R1-R5 leftovers therefore rely on the PC stop sequence/fuse, exactly as decision A says. Neither idle script proves provider-side stop, and neither directory flock nor run.lock itself prevents idle shutdown. Copy tests and `stop_plan.py:43-44` confirm the two normalized allowed script identities; the actual VM version remains unverified.

**Interruption states, MEASURED at the named hooks** (`tests/test_idle_guard.py:396-434`, `:635-650`; fresh `ART/continuation/test_idle_guard.log`): killed at `locked` leaves no new flag; at `created` leaves a flag without a record, so release refuses; at `recorded` leaves a releasable flag; at `forked` leaves a releasable flag and a child without a pidfile, which ends when the path disappears or its job dies; at `pidfile` leaves a complete releasable acquisition. Killed at `release_locked` leaves the acquisition, at `release_stopped` leaves the flag with its refresher stopped, and at `release_done` leaves no flag. A later release recovers the cases with readable ownership. Killed at `stale_renamed` leaves the moved-aside entry, which neither idle check reads. These are hook-boundary crash tests, not proof of crash atomicity at every instruction or filesystem durability after power loss. A leftover is allowed by A and has the stated PC-side fallback.

**Unexpected lock entry:** there is no guard lock file to parse or follow. The object locked is the immediate parent directory itself (`box/idle_guard.py:90-109`); an unrelated file named like an old lock is not used. An occupied directory flock times out and refuses, and a symlink as that immediate directory refuses. Replacing an ancestor/directory or bypassing the advisory flock is outside the two-cooperating-invocations serialization proof. `stop` itself takes no directory lock, but only signals its recorded refresher; it does not mutate FLAG.

## Scorers, malformed evidence and producer compatibility

**MEASURED:** all exact v6 finding-5 and finding-6 cases were rerun independently in `ART/review_attacks.py`, against complete v8 evidence:

- Unlisted mapped .so without md5, null setup/mapped library digests, boolean client rc, boolean overlay error count and negative GPU memory -> **STAGE 2 FAIL**.
- Boolean hook T -> **FAIL**. Invalid two-element warm build list, dict `items_done`, boolean memory counts, empty inverse phase list plus negative reference duration -> **INCOMPLETE**.

No original v6 false PASS survived. `ART/review_attacks.json` retains every finding, not just an exit code.

**MEASURED new attacks:** wrong fetch-group completion, a reversed sealed item plan, another item's record copied under a planned filename, an extra duplicate item file, duplicate defects, a finite mixed mutant with a rejection witness, package roots contradicting setup, a duplicate process pid and a stock arm record copied to the patched arm all reject. The two-field health attack in finding 3 survives.

Three other cross-field mutations still PASS: impossible relative memory counters, a `build=LUT` display label beside valid SC6 path evidence, and a different positive `mixed.bound` display value. They do not change the independently checked numeric acceptance: memory counters are diagnostics; the path check derives the actual program family from defines/names/sequence/hash; mixed verdicts use sealed `MIXED_BOUND`, not the displayed bound. These are notes about unchecked diagnostic consistency, not demonstrated false numerical PASSes. The scorer cannot authenticate arbitrary wholly fabricated measurements; the tests establish the stated consistency checks, not provenance of real CUDA execution.

**MEASURED independent full mutation runs:**

- v8 stage 3: **87,298** mutations; **428** whitelisted PASS; **0** unwhitelisted PASS; **0** crashes.
- v8 stage 2b: **7,112** mutations; **214** whitelisted PASS; **0** unwhitelisted PASS; **0** crashes.
- v6 production scorers with the same v8 fixture/mutator: **16,321** unwhitelisted stage-3 PASS and **1,256** stage-2b PASS, reproducing the claim. The old scorers additionally crash on **6,060** / **386** mutations; those are not PASSes.

Evidence: `ART/mutation_scorers.{json,log}` and `ART/mutation_v6.{json,log}`. The provider interruption marked the latter managed invocation cancelled, but both complete scorer summaries, the complete result JSON and terminal `MUTATION_TEST FAIL` line were present on disk and re-read after resumption. Its result is confirmed from those files, not inferred from cancellation status.

**Coverage note:** this is not literally every scalar position. `tests/mutation_scorers.py:207-218` samples first/middle/last entries in scalar lists longer than three; every container and every element of lists of objects/lists is visited. The report's mutation counts are reproduced, but neither those counts nor the whitelist prove all cross-field relations. Finding 3 demonstrates one missing relation. This sampling limitation is a separate note, not an additional demonstrated blocker.

**Whitelist audit:** the 23 grouped rules in v7's report correspond to the v8 code's more finely split entries (`tests/mutation_scorers.py:60-135`). The whitelist is used only to judge mutation-test outcomes; it does not bypass any runtime schema or scorer check. Not all exceptions are diagnostic-only, and they need not be:

- Groups **1-4**: overlap flags, server publication/backend text, appended admission-log text and warm free-text bounds note are diagnostics. No acceptance threshold reads them.
- **5**: hook refusal text is read; appending `_x` preserves the required refusal substring. This is an in-domain passing change, not a diagnostic exemption.
- **6-8**: memory counters and phase times/counts are diagnostics after their required types/domains/minimum inventories pass. Deleting below the minimum does reject.
- **9**: planted channel/group positions are data-dependent; zero is legal. Dose and recorded statistics still face their independent gates.
- **10-12**: fetch request/byte counters, failed/retried-id history and extra NVML report lines are diagnostics. Completion still requires all sealed group items/bytes; NVML still needs a usable sample.
- **13**: GPU memory is a verdict input; zero is a valid idle value under the sealed 1,024 MiB cap.
- **14-16**: dropping a nonleader/nonscheduler process from these passing fixtures, appending command text without changing the parsed role, and modifying nonpackage mappings preserve the specified package-evidence conditions. The raw/aggregate equality check and required leader/scheduler remain enforced. This does not prove an arbitrary missing process could be detected without an independent process inventory.
- **17**: KILL-needed and server reaping status are diagnostics once no session member remains, the port is closed and the GPU is free.
- **18**: unrelated client-output lines are allowed; all turn lines and the unique summary are still checked.
- **19**: token ids are verdict inputs; token zero is valid, and agreement is recomputed. A changed token may legitimately change the agreement counts while leaving their inequality satisfied.
- **20**: free server-log lines and an empty stock log satisfy the log rule; patched fast-MoE lines remain mandatory and checked.
- **21**: handoff conclusions are not trusted; facts are recomputed. `/dev/shm` names are report-only, with host memory separately gated.
- **22-23**: overlay patch pathname is diagnostic beside the checked patch md5; extra verification-log lines preserve the required PASS line.

I found no exception that disables a necessary verdict check for the tested mutation. The health-cap hole is outside these exceptions and outside the mutator's sampled numeric values.

**Producer compatibility:** source-audited each schema against `m0e_probe.py`, `stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_handoff.py`, the pinned client/fetcher/cleanup writer and launcher arguments. The canonical launcher passes float-parsed cap arguments explicitly. No new genuine-record rejection was found. `ART/producer_envelopes.py` additionally executes the actual probe `main`, `stage_warm`, `run_items`, `stage_part_b` and `item_meter` wrappers with numerical/CUDA work stubbed: the warm envelope, **4** Part-A item envelopes and **20** Part-B item envelopes have **0** schema violations (`producer_envelopes.json`). This is synthetic control-flow/serialization coverage; real CUDA hooks/admission/meter values and genuine H200 envelopes remain unverified.

## Other changes, fixtures, seals and limits

**MEASURED normalized diff:** session **9**, stop plan **7**, launcher **22**, verdicts **2**, flow test **12** changed lines, matching the brief (`ART/diff_*`, `diff_counts.json`). Session behavior changes only the new helper/release arguments and skip-without-results condition. The stop-plan executable AST and constants are unchanged; its differences are comments/docstrings. Verdicts changes only a Markdown version label. Flow tests add `-B`. Launcher removes the delayed bash releasers and uses the prescribed Python start/stop calls. No unrelated deadline/price/start change was found.

**MEASURED copied regressions:** scorer **108/108**, stage-2b scorer **96/96**, flow/verdicts **28/28**, stop plan **27/27**, operator paths **22/22**, arm driver **14/14**, finalizer **21/21**. No test or expectation was weakened. Initial idle/operator attempts lacked the copied idle-check fixture; the first reduced API wrapper also omitted the delimiter the extractor expects. Those setup attempts failed. After supplying only the two script bodies in a compatible redacted wrapper, the exact copied suites passed. They are not packet failures.

**MEASURED fail-first:** v8 scorer fixtures with v6 production code give **90/108** and **76/96**, exiting **1** as expected; the relevant new malformed cases fail their expectations on old code (some old cases crash rather than falsely pass). v8 guard fixtures with v7 production guard give **67/69**, exit **1**, specifically D1/D1b; D7-D9 are reported N/A there. C1 now uses a file **2 h old in a fake one-day boot**, which must refuse; the former three-day file is D1, which must be removed and logged under D. This expectation change follows D, not the guard's return value. Expected literals in the scorer fixtures follow the producer types and rule categories; passing controls remain passing controls.

**MEASURED additional fail-first:** the v8 guard suite against the exact v6 bash guard, using its supplied interface adapter, finishes **29/48**, exit **1** (`ART/continuation/guard_v6.log`). Its first 36 checks reproduce v7 REPORT's **25/36**, i.e. **11 failures among the 23 contract checks** after excluding the 13 idle-script checks; D adds the further failures. Record/hook/lock-only cases are explicitly N/A, not successes on v6. For C1's new expectation, see `tests/test_idle_guard.py:168-197`; for D1, `:528-545`; the authoritative changed rule is `PREREG_m0e.md:17-19`.

**MEASURED fake-clock/AST audits:** `post_watch_audit.json` reproduces last commanded work at **S+5,169.2 s = 86.153333 min**, below the **90 min** ceiling. `price_gate_audit.json` passes **12/12**, including refusal at exactly **$3/GPU-h**. Source still has one start call, one detached launch request with no transport retry, prearmed independent fuse, prelaunch price freshness, and unchanged offsets: BOX_HARD_END **4570**, RECOVERY_END **4660**, STOP2_AT **4790**, STOP_SESSION_END **4835**, FUSE_AT **4840**, CONFIRM_END **5080** seconds (`stop_plan.py:22-38`, `session.py:209-250`). These measure command envelopes and decision code; confirmed cloud stop/billing cessation is not bounded by this CPU proof. A nonresponsive provider still needs `STOP_NOT_CONFIRMED` and the owner contingency. Finding 3 does not bypass these outer timeouts.

**Precision of that deadline claim:** **86.153333 min** is the reproduced fake-clock case, not a universal exact end instant. The documented three final 30-second local-command allowances give **S+5,170 s = 86.166667 min** (`PREREG_m0e.md:671-677`), still below 90. No newly changed deadline was found. Neither value establishes physical GPU billing cessation.

**MEASURED seals**, from the original root for PINS and inside each original directory for MD5SUMS, without running a sealing tool:

- v2: **21/21 PINS**, **32/32 MD5SUMS**.
- v3: **39/39**, **49/49**.
- v4, v5, v6: each **39/39**, **50/50**.
- v7 and v8: each **40/40**, **53/53**.

`ART/seals.json` and `seals_v*_*.log` retain all results. v8 matches the supplied identities exactly: PREREG **44ce641d60bc5fb0f7c146cbf857604b**; PINS **29c050f7a194291ebcb4452d2246e194**; MD5SUMS **2981b75914682c11c2eed5acad067de3**. Every v2-v8 patch has md5 **6afbe2f6bdd6579f4c71f4873abf3877**, size **245,128 B**.

**MEASURED:** independently rerun `prove_device_code.py` on a newly built copied base+patch tree returns **IDENTICAL** (`ART/device_code_proof.json`, `prove_device_code.log`). CUDA, C++, build-child source, all three families' main/small defines, captured `load_inline` arguments/names and PDL settings match frozen M0d. CUDA SHA256 is **2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527**. No compiler or GPU ran; source identity does not prove race freedom, performance or serving correctness.

The continuation freshly reran that proof against the same validated copied tree: **IDENTICAL**, `ART/continuation/device_proof.json`. The earlier independent CPU probe dry run also finished completely (`ART/dryrun_probe_cpu.log`: `DRYRUN OK: path problems [], defects 10/10 caught, mixed True`); its saved records freshly pass **8/8** schema checks (`ART/continuation/schema_vs_dryrun.log`). This covers the actual CPU path/plant/mixed producers, while CUDA-only admission, hook and meter values remain source/synthetic coverage.

**Unverified:** actual H200 file types/mtime/boot/NTP, the live guest idle script, real CUDA probe envelopes, real-weight self-test/admission and hook behavior, real tiny-model agreement, physical stop delivery, future durations/cost and serving performance. No stage-2b/3 H200 run, stage-4 run or live price query was made. The unchanged full offline patch fixture suite was not independently rerun in this review; the finalizer and device-source proof were. This packet does not meet the “review finds nothing to fix” condition.
