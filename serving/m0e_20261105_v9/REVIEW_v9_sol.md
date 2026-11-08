FIX FIRST

# M0e v9: narrow correctness re-check

**MEASURED:** `date -u` immediately before preparing this report returned `2026-11-08 15:34:14 UTC`.

Two blocking filesystem findings remain. The original v8 file-overwrite and directory-put-back reproductions are fixed, and the readiness-cap false PASS is fixed. However, the new private-directory lifecycle has two other windows that delete another process's directory. Neither requires another writer inside the guard's private directory.

This is source/CPU evidence, not H200 qualification or permission to start. Only this review file was written in the repository. Tests executed on copies in dev-job `20261108T151355-m0e-v9-sol-review-acbf112c13b1`; no GPU, compiler, VM, live vmctl, OKC, external network or Git mutation was used. The stage-2b driver suite used its localhost fake server. Read-only `git archive` supplied pinned base source; patch application occurred only in scratch. The idle-check fixtures contain the extracted check-script blocks, not the VM API response's other fields.

Retained evidence (**ART**):

`/home/yannic/.local/state/dev-job/jobs/20261108T151355-m0e-v9-sol-review-acbf112c13b1/artifacts/`

**MEASURED:** the dev-job session is finished (`session_open: false`). Its `failed` status and exit 1 preserve the independent contract-test failures; scratch is retained (`scratch_removed: false`). No existing scratch was deleted. `ART/final_attestation.json` also confirms every tested MD5SUMS-listed file remains byte-identical to its original packet.

All packet-relative source references below refer to v9 unless another version is named.

## Blocking issues

### 1. A directory exchanged between mkdir and open is adopted as ours and deleted

**MEASURED; confidence high. Blocks because it deletes an entry the job did not create.**

**Source:** `box/idle_guard.py:268-280`, followed by `:285`, `:299` or `:310` and `remove_private_dir` at `:224-233`.

Exclusive `mkdir` protects creation, but does not bind the subsequent `open` to the directory it created. The check at line 279 establishes only directory type, this Unix uid and emptiness. Another job of the same uid can own an empty directory too. The later inode comparison checks against that adopted fd, not against the directory created by the guard.

**Reproduction:** `ART/v9_independent.py:52-64`, cases `NEW_mkdir_open_swap` and `NEW_mkdir_open_swap_ENOSYS`; results in `ART/independent_v9/new_attacks.json` and `ART/independent_v9.log`.

1. Create an eligible stale regular flag, a fake btime and a separately created empty victim directory; hold the victim open.
2. Call the exact copied `stale_flag(res, pfd)` while holding the real `lock()`.
3. Wrap only the guard module's `os.open`. Immediately before its real open of the just-created quarantine directory, rename that directory to a saved name and rename the pre-existing victim directory into its place. Then execute the real open with the original arguments.
4. The uid/empty check accepts the victim. The guard moves and deletes the stale flag inside it, then removes the victim directory and returns `None` (acquisition may continue).

**Observed:** created directory inode **37632664**, adopted victim inode **37632663**, victim fd's link count **0**. This is a real removal, not a fabricated syscall result.

The same exchange with the helper's documented ENOSYS test injection also deletes the victim: created inode **37632669**, victim **37632668**, victim link count **0**. The flag remains and the helper refuses, but its error-path directory cleanup has already destroyed the other entry. Thus the rename primitive's refusal does not make the whole cleanup sequence harmless.

**Assumption boundary:** the competing actions rename entries in the shared flag directory only. They never write inside the freshly created directory or replace its `stale` slot. This satisfies the stated writer assumption (`PREREG_m0e.md:166-168`; `tests/test_d_interleave.py:18-19`). It is distinct from accepted R12. Cooperating guards are serialized by the flock; this is the non-cooperating shared-directory writer already exercised by X1-X5.

**Smallest sound fix direction:** create/open the quarantine inside an already controlled, held, job-private parent whose entries are covered by the no-other-writer assumption, rather than acquiring its fd through a mutable shared name. A suitable existing per-job private directory on the same filesystem can avoid new ownership machinery; refuse if that prerequisite is unavailable. Keep subsequent namespace operations under the held protected parent. A second lstat in the shared parent does not bind mkdir to open. Add this exact after-mkdir/before-open exchange, including the error-path control, with the expected outcome written as preservation of the victim.

### 2. The identity check before rmdir does not bind rmdir to the checked directory

**MEASURED; confidence high. Blocks because it deletes an entry the job did not create even when acquisition was correct.**

**Source:** `box/idle_guard.py:228-230`; reached on normal cleanup at `:310`, rollback at `:299` and move failure at `:285`. The stronger promise appears at `PREREG_m0e.md:161-163`.

`stat(qname, dir_fd=pfd, follow_symlinks=False)` can correctly match the held qfd. A different empty directory can then replace that shared name before `rmdir(qname, dir_fd=pfd)`. fd-relative lookup pins the parent, not its child. The rmdir is not conditional on the checked inode.

**Reproduction:** `ART/v9_independent.py:66-75`, case `NEW_checked_directory_swapped_before_rmdir`.

1. Let the guard create and open its real directory, move and verify the stale file, and unlink the stale slot normally.
2. Let `remove_private_dir` perform its real successful identity check.
3. Wrap only the ensuing `os.rmdir`: before executing the real syscall, rename the checked directory aside and rename a pre-existing empty victim directory to qname.
4. The real rmdir removes the victim. `remove_private_dir` returns `None`, the deletion log records no leftover and `stale_flag` returns `None`.

**Observed:** checked directory inode **37632674**, removed victim inode **37632673**, held victim fd's link count **0**. Again only shared-parent entries were renamed; no outside writer touched the held private directory's contents.

**Smallest fix:** omit automatic rmdir through the shared directory and report the empty directory as retained litter (R9 already permits litter), or perform removal only under the protected parent established for finding 1. Another stat immediately before rmdir is insufficient. Add an empty-directory exchange AFTER the successful stat. Existing X4 swaps before `remove_private_dir` starts (`tests/test_d_interleave.py:234-240`), so its inode check catches that earlier exchange; X6 plants a non-empty child (`:273-293`), so rmdir refuses. Neither covers this boundary.

## Notes: answers to the requested checks

### Original v8 issues and independent reruns

**MEASURED:** the original retained `review_attacks.py` and `extra_attacks.py` were copied byte-identically and freshly executed against a v8 copy (`ART/original_v8_*.py`, corresponding logs, `review_attacks.json`, `extra_attacks.json`). They again delete the file/directory victims in the original three filesystem cases and produce `STAGE 2 PASS` for health 601 s / recorded cap 602 s. The 601/600 control fails.

For v9, `ART/v9_independent.py` adapts the three original shared-namespace interleavings to its private-directory/fd interface and reruns the original script's entire scorer-attack section (`ART/independent_v9/adapted_v8_scorers.py`, `prior_scorer_attacks.json`). `ART/adapted_v9_extra_attacks.py` reruns the full extra script with the packet path changed. No expected result was relaxed.

| Original case, MEASURED | v9 result |
|---|---|
| Destination occupied before reservation | refuses; victim file link count 1; stale flag preserved |
| Shared quarantine name exchanged after verification | victim file link count 1; original stale inode link count 0; held directory fd selects the original slot |
| Third owner's empty directory at put-back | refuses; victim directory remains at FLAG, link count 2; moved directory retained, link count 2; message says LEFT |
| Health 601 / cap 602 | `STAGE 2 FAIL`, exit 1, schema finding `caps.health_s` |
| Health 601/600 and 61/60 | `STAGE 2 FAIL`, exit 1 |
| Health 87/600 and 59/60 | `STAGE 2 PASS`, exit 0 |

The original put-back replacement is closed; the original file races are closed at those boundaries. The overall ownership claim is still blocked by findings 1-2 above. The v8 readiness issue is closed (`box/stage2b_score.py:72`, `:147-149`, `:466-470`; launcher provenance at `box/run_m0e.sh:246-255`).

The prior boolean/null/type/inventory scorer attacks also remain non-PASS where the written rules require rejection. Diagnostic-only memory relationships, the display build label and the recorded mixed bound still do not change verdicts; their PASS controls were retained.

### renameat2 itself, fd use and failures

**MEASURED source and local CPU checks:** `box/idle_guard.py:194-221` uses the correct five-argument glibc signature: int fd, char pointer, int fd, char pointer, unsigned flags; result int. `os.fsencode` supplies bytes; `CDLL(None, use_errno=True)` and `ctypes.get_errno()` preserve errno. The variadic syscall branch supplies explicitly typed arguments and a c_long return. Local headers independently give **316** in `/usr/include/x86_64-linux-gnu/asm/unistd_64.h:320` and **276** in `/usr/include/asm-generic/unistd.h:669`.

`ART/v9_independent.py:77-99` exercised both the actual glibc wrapper and the actual raw x86_64 syscall (only the glibc symbol was hidden to select the fallback). For regular files, directories and symlinks, occupied destinations returned **EEXIST**, both original inodes survived, and absent destinations received the source inode. Missing sources returned **ENOENT** through both bindings. No successful syscall result was mocked.

Injected ENOSYS, EINVAL, EOPNOTSUPP, EIO, EPERM and EINTR on forward moves and mismatch put-backs all refuse without a replacing fallback; rollback failures retain the moved entry. These injected-error checks are not evidence of the VM kernel's behavior. Finding 1 separately demonstrates that error-path rmdir can still delete the wrong directory.

The moves at `:283` and `:298`, slot open at `:290`, fstat at `:294` and unlink at `:305` use the held parent/quarantine fds. With a genuinely acquired private directory and the stated no-inside-writer assumption, that slot sequence is sound. An unexpected/non-empty private directory can remain; non-empty rmdir refuses and its leftover is logged. The unsafe steps are acquisition and shared-name directory removal, not RENAME_NOREPLACE's destination semantics.

Accepted residuals R6, R8 and R12 are not reopened: release's check/unlink remains unchanged, an old wall mtime is not proof of a dead owner, and another same-user writer inside the verified private slot can still defeat its name-based unlink. The suite demonstrates R12 separately and does not count it as a pass.

### Limit sweep and image-reference judgement

**MEASURED source audit:** no additional record-supplied acceptance limit was found. Stage 2b's tokens, turns, vocabulary, port, GPU/host-memory limits, patch/tool/source hashes and inventories are sealed (`box/stage2b_score.py:56-78`, `:95-99`, `:223-270`, `:275-310`, `:421-435`, `:545-562`). Health is checked against both its constrained recorded window and the sealed maximum; client/stop caps are exact constants. Client/stop elapsed times and `never_healthy_within_s` do not set acceptance limits.

Stage 3 uses sealed main/mixed bounds, dose rules, expected paths and inventories (`box/m0e_score.py:27-41`, `:271-309`, `:386-394`). Small bounds are data-derived, not accepted from a producer's conclusion: Part A recomputes N and D (`:476-520`), the final scorer recomputes the frozen artifact and hash (`:631-638`), and Part B's recorded bounds/hash must agree (`:536-544`). Its recorded `mixed.bound` is display-only; comparisons use `MIXED_BOUND` (`:564`, `:578`). No newly discovered false PASS arose from these sites.

**The image judgement is sound for its stated relative comparison, with a provenance limit.** The producer locates the actual imported image package and hashes its .so files (`box/make_overlay_m0e.py:41-58`, `:145-146`). The scorer requires non-empty digest inventories (`box/stage2b_score.py:108-114`), distinct roots and equal image/overlay inventories (`:255-265`), an explicitly listed matching digest for every mapped package .so (`:358-365`), aggregate/raw-map equality (`:404-408`) and a scheduler mapping an inventoried TreeCore .so (`:409-418`). The modified Python files are independently anchored to sealed source hashes (`:421-435`).

**MEASURED full-scorer controls:** empty inventories, equal roots, a changed image-only digest, a changed mapped digest, and a changed modified-source digest all fail (`ART/independent_v9/new_attacks.json`). Changing the image, overlay and all mapped digests consistently to a different valid digest passes. That is the specified same-run equality, not proof of a particular official image binary. It cannot be promoted to an externally sealed image identity; no such binary inventory is provided. I found no empty/missing-reference escape making the required comparisons vacuous.

### Diff, deadlines, price and single start

**MEASURED:** `ART/diff_and_seal_checks.json` enumerates every changed non-output file; `normalized_diffs.txt` retains the normalized code diffs. The 16 reported path-only files are path-only. `run_m0e.sh` changes only comments and the packet path. `test_stop_plan.py` also excludes the old v8 path. The guard's test hook now accepts comma-separated steps and suffixed marker names. Apart from decision D, its fd argument and those test hooks, no additional guard production behavior changed. The stage-2b AST changes are exactly the constants assignment, `arm_schema` and `arm_problems`. The stage-3 scorer, strict schemas, producers, flow, stop plan, patch, finalizer and operator preflight are v8's bytes; session.py is path-normalized identical. No other runtime change was found.

**MEASURED fake-clock/source evidence:** stop-plan **27/27**, flow **28/28**, operator paths **22/22**; `ART/post_watch_audit.json` reproduces the final PC command ending at **S+5169.2 s = 86.153333 min**. The source arithmetic ceiling is **S+5170 s = 86.166667 min**, not an exact 86.153-minute universal limit (`PREREG_m0e.md:733-748`). Both are below 90 in this model. They bound command scheduling under its clock/timeout assumptions, not physical cloud stop or billing if stop requests fail; that existing limitation is explicitly disclosed at line 747.

Price extraction tests are **12/12** (`ART/price_gate_audit.json`): exactly $3, negative/nonfinite prices, wrong currency/unit and ambiguous/missing matching quotes refuse. The exact expression is `box/operator/session.py:211-216`. There remains one VM start call (`:230-231`), outside retry(), and one detached launch request (`:247-251`); no new start/retry path was introduced. These are source/fake-command checks, not provider execution measurements.

### New tests, regressions and seals

**MEASURED:** new H1-H12 expectations are explicitly sourced to the sealed launcher/rule (`tests/fixtures_stage2b.py:404-440`); L1-L4 assert constants, and L5-L7 in `fixtures_scorer.py` assert the sealed mixed bound rather than the display field. X0-X7 and E1-E10 state preservation/refusal expectations independently of return values. Existing tests are useful but miss the two syscall boundaries in this review. In particular, their green totals do not prove directory ownership.

Fresh runs on copied bytes:

| Suite, MEASURED | Result |
|---|---|
| Stage-3 fixtures | 111/111 |
| Stage-2b fixtures | 112/112 |
| Idle guard | 92/92; R12 printed separately |
| D interleavings | 8/8 |
| Stage-2b arm, localhost fake server | 14/14 |
| Flow / stop plan / operator paths | 28/28 / 27/27 / 22/22 |
| CPU probe plumbing / schema versus that fresh record | 10/10 defects, mixed True / 8/8 |
| Finalizer | 21/21 |
| Device-code proof | IDENTICAL, including all six intercepted build calls |
| Mutation sweep | stage 3: 87,298 mutations, 428 whitelisted PASS; stage 2b: 7,112, 214 whitelisted PASS; zero unwhitelisted PASS and zero crashes |
| v9 interleavings on v8 | 3/7, exit 1: X1, X3, X4, X5 fail; X6 N/A |
| v9 stage-2b fixtures on v8 | 104/112, exit 1: H1 and H6-H12 fail |
| v9 guard / stage-3 fixtures on v8 | 74/74 with new hooks N/A / 111/111 |
| Independent directory-ownership tests | three destructive executions, two blocking issues; exit 1 |

Logs and summaries: `ART/suite_summary.json`, `suite_more.json`, `suite_independent.json` and individual suite logs. The first idle/operator attempts failed because my minimized API fixture lacked the parser's expected trailing comma; this fixture formatting was repaired without changing either test or the check script, then both passed. The initial schema-versus-dryrun attempt lacked its prerequisite generated record; after the real CPU dryrun generated it, all eight checks passed. These were review setup failures, not packet findings or altered expectations.

**MEASURED seals:** original v2-v9 PINS were checked with `md5sum -c` from the repo root, and each original MD5SUMS from inside its packet: no mismatch (`ART/v*_pins_final.log`, `v*_sums_final.log`, `final_attestation.json`). v9 is **40/40 pins** and **54/54 packet files**. All v1-v8 named historical seal hashes also match the seal tool's frozen values. Running `seal_v9.py` only on the scratch copy reproduces the exact named seals:

- PREREG `3917f61994166e8e04de39a28fab56ef`;
- PINS `7519e98ddf3cfcb37adc1bd135d6a972`;
- MD5SUMS `e2fe7610f8ed2bab05e365220b2ff2f8`;
- patch `6afbe2f6bdd6579f4c71f4873abf3877`, identical across v2-v9.

The fresh device proof returns **IDENTICAL**, assembled CUDA SHA256 `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527` (`ART/device_code_proof.json`). This is source/build-argument identity without compilation or execution.

## Not verified

**CLAIMED/unverified live facts:** H200 kernel/filesystem renameat2 support, VM boot/flag/clock/NTP state, installed idle-script variant, actual image/library/process evidence, real stage-3 record envelopes and runtime overlap flags, GPU numerical results, serving behavior, SSH/cloud stop latency and billed duration. The raw aarch64 branch was checked against its syscall-number source but not executed. The full 89-case CPU patch fixture suite and historical rehearsal rescore were not rerun in this narrow review; no builder-only total is counted as my verification.

The new reproductions measure controlled filesystem interleavings on this host, not their occurrence frequency on the VM. They are sufficient to falsify the advertised shared-namespace ownership guarantee within the written no-inside-writer assumption.
