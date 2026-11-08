CLEAN

**Narrow M0e v12 correctness re-check under decision E.** No blocking issue found. The v11 `str.splitlines()` issue is closed. D12c's changed expectation is sound under the specified byte grammar.

**MEASURED:** `date -u` before writing this report returned `Sun Nov 8 19:38:02 UTC 2026`. Evidence is source/CPU only. No GPU execution, compilation, VM operation, live vmctl, OKC, external network or Git mutation was used. Tests ran on private copies in dev-job `20261108T193242-m0e-v12-sol-review-c4ada7e55daf`. The session finished successfully, `session_open: false`; its newly created scratch was removed by `dev-job finish`, and artifacts remain. Existing scratch was not deleted. Only this review file was added to the repository by this review.

Retained evidence (**ART** below):

`/home/yannic/.local/state/dev-job/jobs/20261108T193242-m0e-v12-sol-review-c4ada7e55daf/artifacts/`

All source references below are relative to `serving/m0e_20261105_v12/` unless otherwise stated.

**Blocking issues**

None within decision E and the requested scope. Confidence is high for the parser correction and the unchanged source controls; this is not a live H200 qualification result.

**Notes and answers**

**1. The v11 issue is closed. MEASURED.** `box/idle_guard.py:192-198` now reads bytes, splits only on LF, counts candidate records before validation, fullmatches the entire candidate, and converts only its digits. The regex is at `:181`. No third field can be dropped by interpreting VT, FF, file/group/record separators or Unicode separators as line boundaries.

`ART/independent_v12.py` repeats the original v11 review's exact eight byte constructions, with a current-boot flag whose original inode is held open, and calls the copied production `boot_time()` and full `start()` without mocking filesystem syscalls. **All eight reproduce on v11:** start succeeds and the original inode's link count becomes zero. **All eight refuse on v12:** `boot_time()` is None, start returns 1, the original inode remains linked with identical dev/inode/mtime/size/bytes, and neither ownership record nor stale log is created (`ART/line_boundary_repro.json`). The supplied D6c tests also pass all fifteen refusal/preservation cases (`tests/test_idle_guard.py:650-677`, `ART/test_idle_guard.log`).

**2. Record selection and exceptions. MEASURED source reasoning plus independent CPU cases.** At `box/idle_guard.py:194`, a kernel-format `btime N` record is necessarily a candidate. If it is the single candidate, `:195-198` returns exactly its positive decimal value. Any additional candidate, even a malformed one, forces refusal. If there is no candidate, or the sole candidate has a bad shape or zero value, it refuses. Thus, while the single canonical kernel record is present, no other record can supply a different accepted boot time.

Ignoring `b"btime\x1c999"` is correct under this contract: its first `bytes.split()` token is the entire string, not `b"btime"`. With a canonical record present, that unrelated line cannot replace or change its value; alone, it produces no candidate and refuses. The same reasoning applies to non-ASCII whitespace lookalikes. Tab/CR/VT/FF/space-delimited `btime` lookalikes *are* candidates and cannot hide an extra record. Stricter rejection of a lone tab-separated or CRLF record is intentional: neither matches the specified kernel-format record. It does not reject the real-format positive controls.

`ART/grammar_matrix.json` records **1,620/1,620** cases matching an independent oracle that uses explicit ASCII-byte tokenization and digit checks, without the production regex, Unicode decoding or `str.splitlines()`. This includes all 256 byte values at six positions, duplicate records, candidate counts, digit-length/value boundaries, the eight separators, and this PC's actual proc-stat content. **Nine/nine** error cases return None: open, context entry, read, close, regex evaluation, integer conversion, positivity comparison, missing file and directory-as-file. All input-dependent parser operations are inside `try` at `:191-200`; no route to an escaped ordinary exception was found. `except Exception` does not suppress interpreter termination exceptions or process-killing signals.

This is a parser proof, not an authenticity check for arbitrary fabricated files: replacing the sole valid record with another valid integer makes the parser return that supplied integer. Production uses `/proc/stat` (`box/idle_guard.py:62`); the question's kernel-record premise is necessary. Values admitted by the twenty-digit grammar but unrepresentable by `utc()` still refuse before unlink, because the log's timestamps are prepared at `:224-226`, before `:229`, inside `stale_flag()`'s exception handler at `:242-244`.

**3. D12c is sound. MEASURED.** It deliberately expands acceptance relative to v11 by removing whole-file UTF-8 decoding. The unrelated record's encoding has no bearing on the unique ASCII btime record; its bytes cannot create a different LF record or alter the matched value. This does not weaken btime validation. Invalid bytes *inside* that record still refuse (D6b at `tests/test_idle_guard.py:634-644`); the unrelated-byte positive control is explicit at `:678-698`.

The independent full-start control (`ART/d12c_e2e.json`) additionally verifies that the same non-UTF-8 unrelated line permits the correct behavior in both cases: a current-boot flag is preserved with refusal and no result files, while a genuinely pre-boot flag is deleted, its correct boot/mtime values are logged, the guard starts, and release removes its newly created flag. Both cases pass. No expected result was changed by this review. The test diff changes the disclosed old D6b byte location, adds D6c/D12, and enables the new version in the existing interface branches; the remaining assertions are unchanged.

**4. Change scope. MEASURED.** `ART/inventory.json` compares the complete non-output inventories independently. Beyond normalized packet paths, the changes are exactly the guard, its tests, PREREG, SESSION_DIFF, REPORT, regenerated manifests, and `seal_v12.py` replacing `seal_v11.py`. Twenty other files differ only in packet paths. The v11 review and STAGES.log are not copied into v12; these are review/receipt exclusions, not runtime changes. Scorers, schemas, producers, probe, flow, finalizer, stop plan and serving patch have no additional behavior change.

An independent AST comparison removes docstrings, `boot_time()` and the new `BTIME_LINE` assignment: all remaining guard code is identical to v11. The compiled regex is the parser's only new module-level code. `tools/seal_v12.py:197-207` enforces the other files' equality, including launcher comments. Running it on the copy regenerates the exact requested seals (`ART/seal_v12.log`). Appending `exit 0` to copied `box/flow.sh` makes it refuse before sealing (`ART/seal_negative_control.log`); that control was restored.

**Deadlines, budget, price and one start. MEASURED source/stub evidence; unchanged live assumptions.** Fresh copied suites pass: idle guard **105/105**, stop plan **27/27**, operator paths **22/22**, flow **28/28** (`ART/suites.json` and corresponding logs). `box/operator/stop_plan.py:22-38` retains stage-2b cap 3,520 s, hard end S+4,570, recovery/release end S+4,660, session stop end S+4,835, fuse S+4,840, and confirmation end S+5,080. `box/run_m0e.sh:57-59` only lowers the launcher hard end. Release clipping and absolute stop/watch boundaries remain at `stop_plan.py:58-65` and `:82-130`.

The extracted price expressions pass **12/12** fresh controls (`ART/price_gate_audit.json`): `box/operator/session.py:211-216` requires exactly one matching quote, finite and nonnegative, strictly below $3/GPU-h, in USD with the correct unit. Exactly $3 refuses; quote freshness remains at `:228`. There is exactly one non-retried VM-start call at `:230-231` (`ART/start_call.json`), and one detached-launch request at `:247-250`. None was executed in this review.

The fresh fake-clock post-watch scenario ends at **S+5,169.2 s = 86.153333 min** (`ART/post_watch_audit.json`); the arithmetic ceiling remains **S+5,170 s = 86.166667 min**, below ninety, from confirmation end plus three thirty-second local commands (`PREREG_m0e.md:781-798`, `session.py:170-176`). These establish bounded commands, not an unconditional physical shutdown/billing cap: if the cloud never honors stop, billing continues and the existing `STOP_NOT_CONFIRMED`/manual-stop contingency applies (`session.py:171-174`). V12 widens no limit and changes none of that accepted qualification.

**Seals and device-code identity. MEASURED.** Original v2-v12 PINS were checked from the repository root, and every MD5SUMS from its own packet directory with `md5sum -c`: **22 manifest checks / 967 listed entries, all match** (`ART/md5sum_verification.json` and individual logs). The copied seal tool also verifies its hardcoded historical v1-v11 seal hashes. V12's seals are exactly:

- PREREG: `6593a4c930902270be498d62f5db587e`.
- PINS: `8d9fafc0fcd9dc6523965f0c2f2b548e`.
- MD5SUMS: `b16fcc981e4df958404c17f068a15ab8`.
- Patch: `6afbe2f6bdd6579f4c71f4873abf3877`, identical across v2-v12.

Fresh `prove_device_code` returns **IDENTICAL**, including all six intercepted build calls, CUDA/C++ source, build-child source, defines, load-inline arguments and PDL settings. CUDA SHA256 is `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527` (`ART/device_code_proof.json`, `ART/prove_device_code.log`). A read-only archive supplied the pinned base, and patch application happened only in private scratch. No compiler or GPU ran. Final attestation finds no changed or missing file among the original **1,517** snapshotted packet files and no additional file before this review was written (`ART/final_attestation.json`).

**Could not verify / CLAIMED live facts.** Decision E's actual VM premise; VM boot/proc-stat/clock/flag state; installed idle-check variant; live image/process/library state; H200 numerical correctness, real weights, serving behavior and duration; current spot price; physical stop latency and billed duration. The wider scorer mutation sweeps, numerical CPU patch fixtures and historical rehearsal rescore were not rerun in this narrow re-check; their relevant production code was freshly verified unchanged. Builder totals are not adopted as fresh measurements. No live qualification result follows from this review.
