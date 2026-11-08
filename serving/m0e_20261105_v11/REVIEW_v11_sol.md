FIX FIRST

**M0e v11: narrow correctness re-check under decision E.**

**MEASURED:** `date -u` before writing this report returned `Sun Nov 8 19:12:10 UTC 2026`. The three manifestations of the v10 blocker are closed. One new parser regression remains: Python's `str.splitlines()` can turn a malformed, three-field proc-stat record into an apparently valid two-field record, allowing deletion of a current-boot flag.

This is source/CPU evidence only. No GPU, compiler, VM, live vmctl, OKC, external network or Git mutation was used. Tests ran on copies in dev-job `20261108T190511-m0e-v11-sol-recheck-336a5c58e922`. Read-only `git archive` supplied the pinned base; patch application and the proposed-fix experiment happened only in private scratch/artifacts. Only this review file was added to the repository by this review.

Retained evidence, **ART** below:

`/home/yannic/.local/state/dev-job/jobs/20261108T190511-m0e-v11-sol-recheck-336a5c58e922/artifacts/`

**MEASURED:** the session is finished (`session_open: false`). Its final exit 1 / `failed` status deliberately records the blocking contract failure; `scratch_removed: false`. Existing scratch was not deleted. `ART/final_attestation.json` records no reviewed-source drift.

All source references below are relative to `serving/m0e_20261105_v11/` unless another version is named.

**Blocking issue**

1. **`splitlines()` discards extra whitespace-separated fields within one LF-terminated proc-stat record.**

**MEASURED; confidence high for the requested malformed-input contract.** Source: `box/idle_guard.py:190-195`, particularly `:191`. The resulting boot time authorizes deletion at `:216-226`; `start()` accepts that deletion at `:258-261` and creates its new flag at `:273`.

`str.splitlines()` recognizes vertical tab (`0x0b`), form feed (`0x0c`), `0x1c`–`0x1e`, and several Unicode separators as line boundaries. These are also whitespace to `split()`. Consequently this single LF-terminated record has **three fields**, but v11 splits it before checking the field count:

```python
b"btime 1794168626\x0b1793964981\n"
# Physical record's fields: ["btime", "1794168626", "1793964981"]
# v11 sees ["btime", "1794168626"] and a separate non-btime row.
```

It returns `1794168626` instead of refusing the malformed candidate. This violates the exactly-two-fields requirement at `PREREG_m0e.md:198-201`; the separator is inside the kernel record, before its terminating LF. This is not a hidden second `btime` record and does not need another writer.

**Reproduction:** `ART/line_boundary_repro.py`, receipts `ART/line_boundary_repro.json`:

- Create a regular flag containing `preexisting current-boot flag`; hold its inode open. Its measured mtime is **1794165026000000000 ns**, after the host's actual boot **1793964981 s**.
- Before calling the guard, stage the exact bytes above in the private fake proc-stat file. Point only `FLAG` and `PROC_STAT` at the private paths. Call the unmodified copied production `boot_time()` and full `start()` with a live job pid and future deadline.
- **v11 observed:** `boot_time()` returns **1794168626**; `start()` returns **0**; the held original inode's link count becomes **0**. The stale log records the selected future btime, and a new ownership record/flag is created. `release()` returns **0** for that newly created flag.
- **v10 control on the same bytes:** boot time **None**, `start()` **1**, original inode link count **1**, no ownership record and no stale log.
- All **8** tested separators cause the same unauthorized deletion on v11; all **8** refuse/preserve on v10. No successful filesystem syscall is mocked. Nothing else writes in the flag directory while the guard runs.

The independent LF-record matrix also observes **6** false refusals of otherwise two-field records when these separators occur between the key and its value (`ART/independent_lf_contract.json`: **125/131**). They are another consequence of this same line-boundary bug, not another blocking issue.

**Smallest fix:** split decoded proc-stat records on their actual LF delimiter, e.g. replace `text.splitlines()` with `text.split("\n")`, retaining the per-record `ln.split()` and all uniqueness/value checks. Trailing CR in a CRLF record remains whitespace. Add refusal/preservation tests for a third field separated by vertical tab/form feed, plus positive controls for two-field whitespace-separated records. Reseal the changed packet.

**MEASURED fix-direction check only:** an isolated module under ART with just that expression changed refuses all **8/8** destructive cases and passes the unchanged LF-contract matrix **131/131** (`ART/line_boundary_proposed_fix.json`, `ART/independent_lf_proposed_fix.json`). Neither the repository packet nor its test expectations were changed. This scratch experiment is not a reviewed or sealed replacement packet.

This finding uses the same malformed-input fault model as the v10 review. It is **not a claim that the real VM's Linux `/proc/stat` naturally emits these bytes**, and not a numerical-scorer false PASS. Decision E excludes no part of this reproduction.

**Notes and answers to the remaining questions**

**The original v10 issue is closed. MEASURED.** The copied original `ART/independent_d.py` was rerun against both versions without changing its expected results (`ART/independent_d_v10_literal.py`, `ART/independent_d_v11_literal.py`). The tab-separated duplicate, leading-whitespace duplicate and bare-`btime` duplicate all refuse on v11 with the original inode left linked. The full original conflicting-record `start()` reproduction now returns **1**, leaves the original inode's link count **1**, and creates neither ownership record nor stale log (`ART/duplicate_btime_e2e_v11_literal.json`).

The literal old matrix is **18/21** on v10 and **20/21** on v11. Its one remaining mismatch on v11 is the old “tab only” row, which expected refusal of a *single valid* tab-separated record. The v11 specification explicitly accepts that record; the new independent positive control confirms acceptance. That obsolete expectation was retained in the literal run, not weakened to obtain a green total. The separately adapted duplicate/boundary matrix is **20/20**.

**Parser and encoding, apart from issue 1. MEASURED.** `box/idle_guard.py:188-197` uses explicit binary read and strict UTF-8 decode, independent of locale. Invalid UTF-8 anywhere refuses; no replacement decoding occurs. The candidate count includes bare, leading-whitespace and tab-separated `btime` rows. The full-match ASCII regex excludes Arabic-Indic/fullwidth digits, superscript digits, signs, decimals, exponent/hex/underscore forms, NUL suffixes and extra fields retained in a record. Zero refuses. Read, context-manager close, conversion and ordinary unexpected exceptions return None. A grammar-valid huge positive integer that cannot be formatted by `utc()` refuses before deletion. The LF-contract receipts include these cases. No input-content route to an escaped ordinary exception was found; issue 1 is the route to accepting the wrong record shape. `except Exception` does not purport to suppress SIGKILL or Python's termination exceptions.

**Refusal preservation is phase-specific, not unconditional. MEASURED.** `box/idle_guard.py:209-229` preserves the flag on parser refusal, pre-unlink formatting/check errors and failed unlink. Independently injected formatting, boot helper, lstat and unlink errors preserve its dev/inode/mtime/size/bytes and held link count; an unrelated sentinel is unchanged. Ordinary unexpected exceptions become refusal strings at `:239-241`. The strict nanosecond before/equal/after boundary remains intact.

A refusal **after successful unlink does not restore the flag**: `:231-237` can fail while recording the deletion. This is explicitly permitted by `PREREG_m0e.md:202-204`, was already present for failed log writes in v10, and is exercised by D9 at `tests/test_idle_guard.py:697-707`. Independent post-unlink timestamp/stdout/JSON/log-write injections confirm refusal with the deletion disclosed. The accepted kill-after-unlink log gap remains R9 (`PREREG_m0e.md:243`); D8 passes. These are notes, not additional blockers under the recorded contract.

For a successful deletion, an independent read-back verifies the exact record key set, original path/dev/inode/mtime, both corresponding UTC values, boot time, deletion UTC within the call, rule text and matching plain output; the temporary log file is absent afterward (`ART/independent_lf_contract.json`, successful stale case). The launcher redirects the plain output into `idle_guard.log` at `box/run_m0e.sh:120`.

**Change scope and seal-tool equality. MEASURED.** `ART/inventory.json`, `ART/idle_guard.diff`, `ART/tests.diff` and `ART/final_audit.json` independently inspect the full non-output inventory. After path normalization, changes are exactly the guard, guard tests, PREREG/SESSION_DIFF/REPORT, regenerated manifests and `seal_v11.py` replacing `seal_v10.py`; **20** other files are path-only. Both scorers, schemas, producers, probe, flow, finalizer, stop plan and serving patch have no additional behavior change. The whole guard AST, after excluding docstrings, `boot_time`, `stale_flag` and the new `import re`, is identical to v10. The two function changes address the requested parser/error/logging scope, with issue 1 inside the parser change. Existing production test assertions were not weakened.

`tools/seal_v11.py:187-198` enforces the declared v10 equality, including launcher comments; its older checks remain. Running the tool on the copy regenerated the **exact requested seals**. Appending a behavior-changing `exit 0` to copied `box/flow.sh` made it refuse before sealing (`ART/seal_negative_control.log`); that control was restored.

**Counting note:** I do not reproduce the claimed 91 changed lines with Git's numstat: all four tested diff algorithms report **52 additions + 37 deletions = 89** on the two guard files. Python's unified diff pairs the hunks differently (**54 + 39 = 93**). These are counting/alignment differences; the complete hunks and AST, not the claimed total, establish the scope above.

**Deadlines, 90 GPU-min, price and one start. MEASURED source/fake-clock evidence; unchanged assumptions.** Stop-plan **27/27**, operator paths **22/22**, flow **28/28**, and independent extracted price-expression tests **12/12** pass freshly. `box/operator/stop_plan.py:22-38` retains stage-2b cap **3520 s**, box hard end **S+4570**, recovery/release end **S+4660**, session stop end **S+4835**, fuse **S+4840**, and confirmation end **S+5080**. `box/run_m0e.sh:57-59` only lowers its hard end; the tests exercise the absolute clipping and stop/fuse paths with stubs.

`box/operator/session.py:211-216` refuses an ambiguous/missing matching quote, nonfinite/negative price, wrong currency/unit and **$3/GPU-h or above**. The quote-age gate remains at `:228`. There is one VM-start request, outside retry, at `:230-231`, and one detached-launch request at `:247-250`. No VM request was executed by this review.

The fresh post-watch fake-clock scenario ends at **S+5169.2 s = 86.153333 min** (`ART/post_watch_audit.json`). The documented arithmetic ceiling is **S+5170 s = 86.166667 min**, below 90, from confirmation end plus three 30-s local commands (`PREREG_m0e.md:753-766`, `box/operator/session.py:170-176`). Neither is an unconditional physical shutdown/billing guarantee: a cloud that never honors stop remains outside our control, with `STOP_NOT_CONFIRMED` and manual stop explicit at `session.py:171-174` and `PREREG_m0e.md:769-770`. No limit was widened by v11.

**Fresh seals and device-code proof. MEASURED.** Original v2-v11 PINS were checked from the repository root, and each MD5SUMS from its own directory using `md5sum -c`: **20 manifest checks / 874 listed entries, all match** (`ART/md5sum_verification.json` and individual logs). The seal tool additionally verified the hardcoded historical v1-v10 seal hashes. The v11 seals are exactly:

- PREREG: `1d85552177c7a79211ac85bd63c52689`.
- PINS: `f9c11c5eb90a850e20bcd5c768f09c4f`.
- MD5SUMS: `3cc914742e1a3ccb1c53719468cf976c`.
- Patch: `6afbe2f6bdd6579f4c71f4873abf3877`, byte-identical across v2-v11.

Fresh `prove_device_code` is **IDENTICAL**, including all **six** intercepted build calls; assembled CUDA SHA256 is `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527` (`ART/device_code_proof.json`). This is source/build-argument identity without compilation or GPU execution. The complete supplied guard suite also passes **87/87** despite issue 1 (`ART/test_idle_guard.log`).

**Not verified / CLAIMED live facts.** Actual VM proc-stat/boot/clock/flag state, decision E's premise, installed idle-script variant, image/process/library evidence, H200 numerical results and durations, real weights, serving behavior, current spot price, cloud stop latency and billed duration remain unverified. The wider scorer mutation sweeps, numerical CPU patch fixtures and historical rehearsal rescore were not rerun in this narrow review; the relevant scorers/probe/patch were instead freshly verified identical to v10. Builder totals in REPORT are not adopted as fresh measurements. No live-run qualification or permission to start follows from this CPU review.

**Concurrent output note. MEASURED.** Final read-back found additional `STAGES.log` and `tests/out/t3_stage1_20261108/` receipts added by another process during the review. They were not created, changed or assessed by this review. Every file in the initial packet snapshot still has its original SHA256; the additional stage-1 receipts are not evidence for this verdict.
