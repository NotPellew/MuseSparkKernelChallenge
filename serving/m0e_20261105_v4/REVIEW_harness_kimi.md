# M0e v4 focused harness review: **FIX FIRST**

First command: `date -u`, **MEASURED: 2026-11-06 09:21:14 UTC**. This is a v3-to-v4 harness review, not a patch review and not a patch-quality verdict. No VM, box, Docker, GPU, OKC or Git mutation was used. Fabricated and suite runs were CPU-only with `CUDA_VISIBLE_DEVICES=''`, in managed job `20261106T092210-m0e-v4-kimi-2488f673801a`.

Evidence and the exact adversarial scripts are retained under:

`/home/yannic/.local/state/dev-job/jobs/20261106T092210-m0e-v4-kimi-2488f673801a/artifacts`

**Identity, MEASURED:** patch `6afbe2f6bdd6579f4c71f4873abf3877`; PREREG `6206b30d615ffbf7b6cd5c9b2c746e7d`; PINS `8635dda45e3a21becd39d77377eec186`; MD5SUMS `40bde761b2e191f634032ac118cf868b`. Correctly rooted `md5sum -c` runs passed all **39 PINS and 50 MD5SUMS rows** (`pins_check.log`, `md5sums_check.log`).

## Ranked blockers

### 1. B3: guard acquisition can still strand the idle flag before any fallback exists

`box/idle_guard.sh:37-43` creates the state and flag, then writes `OWNER`, and only afterwards launches the expiry releaser. `box/run_m0e.sh:116-118` installs the early EXIT delayed-release trap only after `idle_guard.sh start` returns successfully. Thus an acquisition error at the owner write has neither fallback. This is the same early-failure plus failed-operator-release contingency B3 was intended to close.

**MEASURED reproduction, actual sealed script:** I made `$FLAG.m0e3.guard` a symlink to `/dev/full`, used a one-second test expiry/grace, and made no operator release call. `start` exited **1** with `echo: write error: No space left on device`; four seconds later, beyond the would-be expiry, both flag and state still existed. A subsequent manual `idle_guard.sh release` exited 0 and removed them, confirming the failure is specifically the missing fallback when the operator release is absent. See `adversarial_idle_devfull.log` and `adversarial_idle_devfull.json`. A second variant with `OWNER` a directory also left both files (`adversarial_idle.log`). The normal acquisition/expiry control released them correctly.

**Failure scenario:** a write failure during guard acquisition refuses the launcher, the operator's one release then fails, and no releaser exists. The creation-time idle variant honours the leftover flag without an age limit, including on a later boot; the YAML variant suppresses shutdown until its freshness limit. This can prolong billing after the failed start.

**Required fix:** make acquisition transactional on every error, including errors before the expiry process starts. Install a delayed-release fallback before failure-prone owner/metadata writes, or guarantee failure cleanup independently of the later launcher trap; verify the expiry releaser actually started. Add this injected pre-releaser failure with an absent operator release as a fail-first test.

### 2. B2: package proof still false-PASSes incomplete evidence, and does not require TreeCore

There are two independently reproduced holes in `box/stage2b_score.py`.

**(a) An absent PYTHONPATH field is treated as a recorded `None`.** At `:254-278`, `q.get('pythonpath')` returns `None` both for an explicit JSON null and for a missing key. Stock accepts that value on every process; patched renamed workers accept it as the setproctitle case. But the accepted rule requires readable evidence and says renamed workers **record** PYTHONPATH `None`. A missing field is not that evidence. The unchanged producer always emits the key (`stage2b_arm.py:99-110`), so its absence indicates a broken/incomplete record and must fail closed.

**MEASURED reproductions:** starting from the complete real-shaped fixture, I deleted only `pythonpath` from (i) the stock_b scheduler and (ii) the patched scheduler. Each full stage-2b score returned **STAGE 2 PASS, exit 0, no package findings**. See cases `stock scheduler pythonpath field absent...` and `patched scheduler pythonpath field absent...` in `adversarial_scorers.log` / `.json`.

**(b) Any bundled `.so` satisfies the scheduler check, not specifically TreeCore.** At `:291-294`, membership in `so_image` is the only requirement. I replaced the patched scheduler's TreeCore map and aggregate with `srt/rust_extensions/_server.cpython-312-x86_64-linux-gnu.so`, added that library with its matching recorded image md5, and left every other arm record intact. The full scorer returned **STAGE 2 PASS, exit 0, no package findings**, although the scheduler had no TreeCore map. See `scheduler maps another bundled .so but no TreeCore .so` in the same evidence.

**Failure scenario:** a malformed producer record omits environment evidence, or the scheduler maps a different bundled library, yet stage 2b certifies the accepted package proof and can advance to real weights.

**Required fix:** require the `pythonpath` key on every process, with explicit `None` allowed only where the accepted rule allows it; require the scheduler's own map to include the arm's TreeCore `.so`, not an arbitrary `so_image` member. Add both missing-key cases and the other-`.so` case as fail-first fixtures.

### 3. B1: an absent mutant value with a valid witness is accepted as JSON null

`box/m0e_score.py:328-334` uses `v = mixed.get(m)`. When a witness exists, `v is None` plus an allowed witness is accepted. This does not distinguish an explicitly recorded null from an absent value field. PREREG section 5 requires the value to be **null**; a missing field is a malformed record, not a verified rejection.

**MEASURED reproduction:** from the complete passing stage-3 fixture, I removed only `expert_swap` from one held-out item's `mixed` record and retained its exact valid `expert_swap_witness`. The scorer returned **PASS, exit 0, findings `[]`**. The paired control with an explicit `expert_swap: None` and the same witness also passed, as intended. See `absent expert_swap value, valid witness remains` in `adversarial_scorers.log` / `.json`.

**Failure scenario:** a producer/schema regression drops the mutant value but leaves the witness, and stage 3 certifies a rejected mutant without the required record.

**Required fix:** in the witness branch require `m in mixed` as well as `mixed[m] is None` and the exact witness. Add the absent-key case beside the explicit-null control.

## B1-B5 status and test reach

- **B1 — not fully fixed.** The one-sided excess comparison, negative-domain checks, finite checks on both defect statistics, inventory equality and witness allow-list are present and reached by the **75/75** sealed fixtures. My fresh boolean/infinite statistic, empty defect list, duplicate defect and absent `items_done` cases returned INVALID or INCOMPLETE as appropriate; a nonnegative `-0.0` mixed-clean control passed. The absent mutant value above remains a false PASS.
- **B2 — not fully fixed.** The renamed-worker logic, unreadable-maps rejection, raw/aggregate reconciliation and both-arm library-md5 checks are exercised by **60/60** stage-2b fixtures and **14/14** real CPU arm-driver tests. The two holes above remain. Real rehearsal receipts do not false-fail under the new checks; see below.
- **B3 — not fully fixed.** The **33/33** idle tests execute both real idle-check variants, early/killed-launcher expiry, pre-existing flag restoration and SIGTERM shutdown paths. The strict live-script receipt test accepts both known scripts and rejects a changed/empty script before launch. Those paths pass; the pre-releaser acquisition path above is uncovered.
- **B4 — fixed on the reviewed command model.** The **27/27** stop tests include the enclosing cleanup, a hanging release and late entry. My additional exact-boundary runs at S+4834, S+4835 and S+5080 enforced the stop/watch cutoffs, and release-timeout boundaries were 20/1/0 seconds as specified (`deadlines_audit.json`). Real SSH/cloud timing remains unverified.
- **B5 — fixed.** The **22/22** operator-path tests execute the session's AST-extracted inspection with a stub daemon. A production-shaped `m0e2b_...` stage-2b negative retains launcher exit **20**; a present container or unrecorded/invalid name becomes operator error **90**. Stage-3 inspection checks both recorded containers. No rerun branch exists in `flow.sh`.

## Could the patched arm pass while genuinely running stock Python?

**The map/hash portion alone cannot distinguish the identical `.so` bytes. The complete gate still fails genuine stock Python through condition 3.** I ran the otherwise valid overlay-TreeCore proof with a genuine stock-shaped patched log (no `[fast-moe]` lines): the full scorer returned **STAGE 2 FAIL**, with exactly the two expected findings: no per-rank summary and **0 of 2 `_check_ep` refusals**. The same stock log with only the other bundled `.so` also failed (`adversarial_scorers.log`).

Thus, on the H200, the remaining backstop is exactly two `_check_ep` refusal lines, exactly one patched summary line, and no other `[fast-moe]` line. For an accidental stock-Python launch with authentic logs, that is enough to prevent a full PASS: stock does not emit those patched-code-specific lines. It does not prove the detokenizer's package and is not a defence against forged logs. It also does not make the missing-key or no-TreeCore acceptance above conform to the accepted package rule. The actual SM90 refusal/summary emission remains a first-run H200 verification, not something this CPU review establishes.

## Real rehearsal 3: independent rescore on copies

**MEASURED (`rescore_real.json`, `rescore_real.log`):** I copied v3's real `local_rehearsal_3/results` twice inside the managed scratch, ran the v3 and v4 scorer CLIs independently, and compared them with the original receipts.

- For every arm and the final score, v4's findings equal v3's after copy-path normalization.
- Removing the six known `--save-ids` relocation findings, v4's findings equal the originals **exactly**. The original final has **6** findings; the relocated copy has **12**, precisely those six additions.
- There are **no package findings**. Each arm has four processes, every one has an explicit `pythonpath` field, and exactly one scheduler maps its own arm's TreeCore `.so`.
- Verdict label and output-match record are unchanged: stage 2 FAIL, output match `not informative`, as expected for the local non-SM90 rehearsal. There is no new false FAIL on this genuine evidence.
- The source receipt inventory was byte-identical before and after; all copies were temporary.

## Other new-failure-mode checks

- **Strict idle-script mismatch:** intentionally stops before sync/launch and costs the start; it is not a hang or a silent bypass. Both known scripts and the mismatch/empty cases were executed in the **22/22** operator suite. The actual live VM script cannot be verified here.
- **SIGTERM, recovery release and absolute deadlines:** exercised by the idle and stop suites above. No new false-fail or watch-overrun was found beyond blocker 1.
- **Docker data root:** separate-low-space refusal, separate-sufficient-space acceptance and same-filesystem acceptance all execute successfully in the operator suite.
- **Tree restoration and `m0e2b_` inspection:** wrong/missing/file/correct symlink cases and both cleanup-container branches pass.
- **`vmctl.sh stop`:** the branch itself simply requests one Nebius stop; the session and independent fuse supply the reviewed command timeouts. No change there was found.

No additional blocker was found in these paths.

## Budget rows versus the code

**MEASURED source/CPU arithmetic; future GPU occupancy and durations remain CLAIMED:** the launcher caps recompute to `STAGE2B_CAP = 3520 s`; `BOX_HARD_END = 4570`, recovery `4660`, session-stop cutoff `4835`, fuse `4840`, and watch end `5080` follow `run_m0e.sh` and `stop_plan.py`. PREREG section 7's rows follow those constants:

- expected **21.60-24.27 GPU-min**;
- patched cold too **26.65-29.32**;
- every arm cold **31.70-34.37**;
- bounded rows a-e **78.25, 80.40, 81.15, 83.67, 84.67 GPU-min**.

The 20-second release reserve and clipping are consistent with recovery ending at S+4660. The bounded rows are command/watch envelopes, not a guarantee that the cloud stops. The budget's expected seconds are CLAIMED estimates, not measurements of this packet on an H200.

## Scope and owner decisions

**MEASURED (`scope_audit.json`):** patch, probe, all manifests, offline qualifier and listed docs are byte-identical to v2/v3. Stage-3 scorer production constants are AST-identical to v2, as are the finalizer's `finalize`, `new_file_text` and `blob_id`. No stage-3 bound, item, gate or verdict-table change was found. The other production changes are the reviewed harness fixes and v3-to-v4 path renames.

Owner decisions hold in code: zero stock self-matches is exactly `not informative`; from one match, patched below stock_a is FAIL; there is no rerun; all three arms plus a clean final score are required before stage 3. The numerics-only exemption is explicitly **PENDING**, not granted, and the packet says it does not run without that decision.

## Verification totals and housekeeping

**MEASURED on the sealed bytes:** scorer fixtures **75/75**, stage-2b fixtures **60/60**, arm driver **14/14**, stop plan **27/27**, idle guard **33/33**, operator paths **22/22**, flow dry run **28/28**, finalizer **21/21**, all exit 0. The finalizer's documented `.venv/bin/python` was required for its torch-dependent device-text proof; an initial system-Python invocation failed only at `import torch`, then the documented interpreter passed all 21 checks. My independent adversarial scorer script ran **15** cases and found the four false-PASS instances grouped into blockers 2 and 3.

Only this report was added in the packet. Sealed-file checks and the post-review modification/status check are recorded in the managed artifacts. No verdict here authorizes a start, grants the exemption, decides budget, or says the patch is good.
