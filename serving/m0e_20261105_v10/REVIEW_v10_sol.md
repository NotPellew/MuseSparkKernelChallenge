FIX FIRST

**M0e v10: narrow correctness review under decision E.**

**MEASURED:** `date -u` before writing this report returned `Sun Nov 8 18:44:20 UTC 2026`. One blocking parser finding remains. The plain unlink itself is sound under E when the boot-time input is uniquely valid; the excluded second-writer races are not findings here.

This is source/CPU evidence. No GPU, compiler, VM, live vmctl, OKC, external network or Git mutation was used. Tests ran on copies in dev-job `20261108T182359-m0e-v10-sol-review-6c20335ff90a`. Read-only `git archive` supplied the pinned base; patch application happened only in scratch. The arm-driver suite used its localhost fake server. Only this review file was added to the repository.

Retained evidence, called **ART** below:

`/home/yannic/.local/state/dev-job/jobs/20261108T182359-m0e-v10-sol-review-6c20335ff90a/artifacts/`

**MEASURED:** the session is finished (`session_open: false`). Its final exit 1 / `failed` status deliberately records the independent contract assertion failures; `scratch_removed: false`. Existing scratch was not deleted. `ART/final_attestation.json` confirms no reviewed source drift.

All source references below are relative to `serving/m0e_20261105_v10/`, unless another version is named.

**Blocking issue**

1. **The btime filter hides malformed/whitespace-separated duplicate records, allowing deletion instead of refusal.**

**MEASURED; confidence high for the requested malformed-input contract.** Source: `box/idle_guard.py:180-190`, particularly `:185-187`; deletion follows at `:206-213`, and `start` accepts it at `:243-246`. The stated refusal requirement is also recorded at `PREREG_m0e.md:235-239`.

`boot_time()` counts only lines beginning with the literal bytes `btime `, then checks that this filtered list has one element. A second btime record written with a tab, a missing value, or leading whitespace is silently excluded. Thus a canonical valid row plus a conflicting or malformed btime row is accepted as uniquely valid. This parser is inherited from v8/v9; it is not a new v10 delta.

**Reproduction:** `ART/independent_d.py:48-50` exercises the three forms against the exact copied production helper under its real lock. All three delete the pre-existing regular flag and return `None`, contrary to the expected refusal. The independent matrix is **18/21**, with just these three failures (`ART/independent_d.json`). No successful filesystem syscall is mocked in these cases.

`ART/independent_d.py:54-72` additionally runs the full production `start()` and `release()`:

- Before starting, create a regular flag stamped with the current time, hold it open, and stage the fake proc-stat file. Nothing else writes in the flag directory while the guard runs.
- The exact measured proc-stat bytes were `b"btime 1794166548\nbtime\t1793964981\n"`. The second row contains the host's actual boot time. The flag's mtime was **1794162948**, after that boot and before the conflicting first value.
- Point only `FLAG` and `PROC_STAT` at these private test paths, use a live job pid, and call `start()` with a future deadline.
- **Observed:** `start()` returned **0**, selected **1794166548**, logged the deletion, and created its new flag/ownership record. The held original inode's link count became **0**. `release()` then returned **0** for the new flag. Full receipt: `ART/duplicate_btime_e2e.json`.

This needs no second writer, rename, substitution, or timing interleaving, so E does not exclude it. It authorizes removal of a pre-existing, current-boot flag without a uniquely valid boot time. This is a CPU fault-injection finding about the explicitly requested refusal behavior, **not a claim that the VM's real Linux `/proc/stat` currently emits these rows**, and not a numerical-scorer false PASS.

**Smallest fix:** collect all candidate records whose first whitespace-delimited token is `btime`, including candidates with no value; require exactly one candidate and validate its complete field/value shape before returning a boot time. A malformed candidate must not disappear from the count. Keep the strict nanosecond comparison unchanged. Extend D6 with the mixed-separator duplicate and the valid-row-plus-bare-`btime` case, asserting refusal, unchanged original inode/mtime/bytes, and no start record. Reseal the changed packet. No directory or rename machinery is needed.

**Notes and answers to the remaining checks**

**D's type, comparison, deletion, logs and kills — otherwise correct within E.** MEASURED source and CPU evidence:

- `box/idle_guard.py:198-210` uses `lstat`, accepts only `S_ISREG`, and compares `st_mtime_ns < btime * 1_000_000_000`. Independent cases at **one ns before**, **exactly equal**, and **one ns after** boot confirm the strict boundary. Old symlinks, dangling links, directories and FIFOs remain untouched; unrelated sentinel contents/mtime remain unchanged (`ART/independent_d.json`).
- Missing/unreadable proc-stat, no btime, canonical duplicate rows, malformed/negative/zero/fractional values and extra fields refuse beside an existing regular flag. The mixed-format duplicate gap is issue 1. With no flag, btime is unnecessary, as D10 requires.
- The only stale-path deletion is `os.unlink(FLAG)` at `:213`. An injected EACCES preserves the flag and returns a refusal. Nonmatching types/ages and lstat errors fall through to `start`'s refusal at `:247-256`; absence may proceed. Under E there is no competing namespace change between those checks.
- `:217-225` records the original path/dev/inode/mtime, boot time, UTC forms and deletion time, prints the plain deletion line, and refuses if writing the structured log fails. The launcher redirects that line to `idle_guard.log` (`box/run_m0e.sh:120-121`). D1 and D9 passed.
- D8 really SIGKILLs immediately before and after the unlink (`tests/test_idle_guard.py:612-635`, hooks at `box/idle_guard.py:211,216`). Before: the old flag survives untouched. After: the path is absent and no stale log exists. Both subsequent test starts succeed as specified. The after-unlink log gap is the accepted residual R9 (`PREREG_m0e.md:217`), not a new blocker.

**The rest of the guard and its callers have no identified removal regression.** MEASURED: common guard functions are AST-identical to v7 after removing docstrings; only `boot_time`, `stale_flag`, and `start` differ (`ART/followup_summary.json`). Source and freshly passing C1-C10 establish:

- Existing entries refuse; creation is `O_CREAT|O_EXCL|O_NOFOLLOW` (`box/idle_guard.py:247-260`). Eight concurrent starts have one winner.
- The refresher holds the created inode's fd, checks launcher pid/start time and deadline, checks path identity, and uses fd-based `os.utime` (`:157-177`). C2/C3/C9 exercise refresh, launcher death, deadline and replacement behavior.
- `stop` only stops refreshing and keeps the flag for fetch (`:338-347`; `box/run_m0e.sh:122,186`). The operator's one release follows final fetch and precedes the stop sequence (`box/operator/session.py:137-164`).
- Release strictly validates its record and deletes only the matching regular-file dev/inode (`box/idle_guard.py:122-143,350-395`). C4/C6/C7 cover foreign entries, malformed records and failures. The check/unlink timing window covered by E is not reopened.
- Start and release hold the directory flock; acquisition is bounded (`:90-110,237-242,370-376`). C10 proves refusal while it is held and success after it is released.

S6 passed on v10. I also executed **S6's exact AST block** independently of S5's older-interface assumptions: v8 **false**, v9 **false**, v10 **true** (`ART/final_attestation.json`). Production inspection confirms D has no directory/rename code. The remaining `os.makedirs` in `lock()` (`:95`) and `os.replace` in `write_atomic()` (`:154`) are the stated v7 exceptions, not concealed D mutations.

**v9 -> v10 inventory and equality claim.** MEASURED: `ART/initial_audit.json` and `ART/normalized.diff` independently enumerate the entire non-output inventory. Exactly the declared guard/test/docs changes remain after path normalization; the launcher changes only comments and its packet path. There are **19 path-only files**. The only additions/removals are `seal_v10.py` replacing `seal_v9.py`, and removal of `test_d_interleave.py`.

The seal tool's equality checks (`tools/seal_v10.py:178-224`) passed on the copy and regenerated the exact supplied seals. A separate control appended a behavior-changing `exit 0` to the copied `box/flow.sh`: the tool refused before sealing; the copy was restored (`ART/seal_negative_control.log`). Both scorers, schemas, producers, probe, flow, finalizer and stop plan are v9's bytes; `session.py` differs only in packet paths. No additional runtime behavior change was found outside D and removal of its test-only pause/rename-error hooks.

**Rules-derived tests and removed coverage.** MEASURED source audit: A/B are recorded at `PREREG_m0e.md:83-98`, C at `:99-101`, D at `:54-56`, E at `:12-15`. The retained tests assert refusal/preservation, exclusive ownership, lifecycle and sealed scorer rules; they do not redefine those requirements from observed outcomes. D6 misses issue 1.

The removed writer interleavings are correctly excluded by E. Three qualifications to the docs' broad “all out of scope” wording are nonblocking: v9 X0 was a no-writer control, but v10 D1/D1b retains its deletion/logging/idle-check coverage; E7's unavailable-rename test concerns a primitive that no longer exists; E9's kills need no writer, but its removed private-directory steps no longer exist and D8 covers the new unlink boundaries. I found no removed applicable behavior test that lacks its required replacement. The already retained v7 replacement tests are additional defensive coverage, not a reason to reopen E.

**Limits, budget, price and one start.** MEASURED source/fake-clock evidence: all remain unchanged. Stop-plan **27/27**, flow **28/28**, operator paths **22/22**, and extracted price-expression checks **12/12** passed. The price predicate rejects **$3/GPU-h and above**, nonfinite/negative quotes, wrong units/currency and ambiguous/missing matching quotes (`box/operator/session.py:211-216`). There is one VM-start request (`:230-231`), outside retry, and one detached-launch request (`:247-250`); no VM request was executed by this review.

The post-watch fake-clock audit freshly reproduces **S+5169.2 s = 86.153333 min** (`ART/post_watch_audit.json`). **86.153 is a measured scenario, not the exact universal bound**: the stated arithmetic ceiling is **S+5170 s = 86.166667 min** (`PREREG_m0e.md:725-738`; `box/operator/session.py:170-177`). Both fit below 90 under the existing clock/timeout model. Neither establishes physical cloud shutdown/billing when stop requests fail; `STOP_NOT_CONFIRMED` and the manual-stop contingency remain explicit. No budget guarantee was widened by v10.

**Fresh verification and seals.** All results below are MEASURED on copied code, not builder totals:

- Guard **78/78**; stage-2b arm/localhost driver **14/14**; flow **28/28**; stop plan **27/27**; operator paths **22/22**.
- Stage-3 scorer fixtures **111/111**; stage-2b fixtures **112/112**; CPU patch fixtures **89/89**; finalizer **21/21**.
- CPU probe plumbing: **10/10** defects caught, mixed checks true; schemas against that freshly produced record **8/8**. These use CPU stand-ins, not a GPU kernel.
- Full mutation sweep: stage 3 **87,298** mutations, **428** justified whitelisted PASS; stage 2b **7,112**, **214** whitelisted PASS; **zero unwhitelisted PASS and zero crashes** (`ART/mutation_scorers.json`).
- Independent D matrix **18/21**, with the three manifestations of issue 1; complete start reproduction also wrongly succeeds. The final assertion exits **1** for these failures.
- Original v2-v10 `PINS_m0e.md5` checked from the repo root and `MD5SUMS_m0e` checked from each packet directory with `md5sum -c`: **18 manifest checks / 781 listed entries, all match** (`ART/md5sum_verification.json` and individual logs). Historical seal-file hashes also match the hardcoded v1-v9 seals; v1's entries were additionally checked by the initial audit.

The v10 hashes exactly match the requested values:

- PREREG: `69f8c6a5dfcee78b3e8de5cfa826dcc9`.
- PINS: `95e3ee48852675bcab4e3a3dbe5f4018`.
- MD5SUMS: `901e59b266ed50fd04c97144c6a09b8a`.
- Patch: `6afbe2f6bdd6579f4c71f4873abf3877`, identical across v2-v10.

The fresh `prove_device_code` result is **IDENTICAL**, including all six intercepted build calls; assembled CUDA SHA256 is `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527` (`ART/device_code_proof.json`). This proves source/build-argument identity without compilation or execution.

The first proof/finalizer attempts exposed incomplete review-copy setup (missing output directory and archive source). After supplying those prerequisites, the unchanged tests passed. One initial suite command was cancelled; all affected checks subsequently completed. Original and retry logs are retained. The minimal idle-script fixtures contain only the extracted check-script bodies, not credentials or the rest of the VM API response.

**Not verified.** CLAIMED/unverified live facts: actual VM `/proc/stat`, boot/clock/flag state, installed idle-script variant, image/process/library evidence, H200 numerical results, real-weight qualification, serving behavior, cloud stop latency and billed duration. The historical rehearsal rescore was not rerun. Decision E is the owner's accepted premise, not a live fact established by these CPU tests. No claim is made that the malformed-input reproduction occurs naturally on the VM.
