# Sol pre-run review: alygg77 versus stack10

Reviewed at 2026-10-31T09:10:55Z (UTC). **Do not release this draft.** This is a CPU/source review, not H200 qualification. The job was not run or edited; no GPU, H200, okc, git, pip install, or network operation was performed.

## Reviewed identity

MEASURED locally with `md5sum`:

| File | Full MD5 |
| --- | --- |
| `dev/research/alygg77_ab_2026-10-31/box_job.sh` | `db15bdc2f57a61efa13c3cfd31f312a6` |
| `problems/decode_layer/stack/stack10/cand_stack10.py` (A) | `1c7a451ee56156b7d8ca58f37b3cdf97` |
| `problems/decode_layer/ext/alygg77/cand_alygg77_decode.py` (B) | `b0efa5047bf805ee423581472309ba7c` |
| `problems/decode_layer/rebase/lab/ab_block.py` | `f2ffd3e3ea674d1b7de0082f354a4a29` |
| `problems/decode_layer/rebase/lab/merge_ab.py` | `a3977ba0eac312c0599c8b8c70db4188` |
| `dev/tools/abstat.py` | `ed4338f0880e1431a5e573e2e4c1d678` |
| `problems/decode_layer/local_check.py` | `a550142cb72965365387119ec406c46a` |

Candidate hashes match the requested prefixes. Upstream commit `6cae49a` is supplied provenance, not independently verified here (git/network forbidden).

## BLOCKER findings

### B1. The merger ignores every block this job writes

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:16-20`; `problems/decode_layer/rebase/lab/merge_ab.py:13-24`.

**Failure scenario:** The job writes `ab/b1.json` through `ab/b6.json` and equivalent A/A names. The merger only globs `block_*.json` and derives block indices from `block_<number>.json`. On a fresh directory, the complete GPU run therefore merges zero blocks. `abstat.py` prints NaN ratios and `INSUFFICIENT`, but exits successfully (`dev/tools/abstat.py:509-513`). On a reused directory, it can instead score unrelated old `block_*.json` files.

**MEASURED CPU proof:** Fabricating six A/B and six A/A files with the draft's names produced `ab_blocks=0`, `aa_blocks=0`, merger exit 0, scorer exit 0, and `VERDICT: INSUFFICIENT (need >= 3 independent blocks)`. Renaming only those temporary files to `block_1.json` etc. produced six blocks per arm and the intended order metadata.

**Fix:** Write the names accepted by the pinned merger. Before scoring, require exactly the pre-registered six blocks per arm, the expected indices and three AB/three BA orders, all expected shapes, and the expected side identities. Empty or partial input must be INVALID, not a successful statistical result.

### B2. Failed commands can still end in exit 0 and a completion marker

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:5`, `:13-28`.

**Failure scenario:** `set -uo pipefail` does not enable errexit or inspect return codes. A correctness failure, child timeout, failed block, failed merge, failed scorer, missing nsys executable, or failed profile/export can be followed by the remaining expensive stages. `pipefail` makes the correctness pipeline nonzero but nothing acts on it. The final `echo ALYGG77_AB_DONE` succeeds, making the whole script exit 0. The scorer's earlier `VERDICT:` is neither the final job verdict nor evidence that later stages succeeded. This can also defeat queue fail-stop chaining, which relies on the predecessor's actual exit code.

**Fix:** Explicitly propagate each stage's status, with fail-stop control flow and cleanup. Add an EXIT/signal path that writes exactly one final `ALYGG77_AB VERDICT INVALID reason=...` and exits 3 on failure. Emit a valid final verdict and exit 0 only after all required artifacts and gates pass. Preserve full per-stage logs; `tail -3` should be a display convenience after checking the saved command status, not the only correctness receipt. Do not turn a caught timeout into permission to continue or retry.

### B3. Numerically invalid block results are accepted as timing evidence

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:16-20`; `problems/decode_layer/rebase/lab/ab_block.py:81-103`; `problems/decode_layer/rebase/lab/merge_ab.py:20-24`.

**Failure scenario:** `ab_block.py` records each shape's combined reference result as `ok`, prints `BAD` if it fails, still times the shape, writes JSON, and exits normally. The merger discards `ok`, retaining only A/B timings. Consequently even enabling `set -e` in the shell would not reject these failures. Missing shapes, unequal/short repetition arrays and changed paths also have no job-level validation; `abstat._block_ratios` truncates unequal arrays to their shorter length (`dev/tools/abstat.py:56-65`).

**MEASURED CPU proof:** With corrected temporary filenames, six fabricated A/B blocks having every `ok=false`, B/A 0.97, and six A/A controls were merged with no `ok` field and scored `REAL WIN`, exit 0. These are synthetic values, not kernel measurements.

**Fix:** Validate the raw block files before merging, and make that validation mandatory. Reject any false/missing correctness result, wrong/missing shape, wrong block identity/order/path, non-finite or non-positive net timing, or anything other than the pre-registered repetition count. Preserve correctness/path receipts for the analysis gate. Do not silently drop failed blocks or let the scorer infer completeness.

### B4. The results directory is reusable and outputs can be overwritten

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:6-10`, `:19-26`.

**Failure scenario:** `mkdir -p` accepts the same fixed directory after a partial run. The A/A copy, JSON and text outputs are overwritten, and nsys is explicitly passed `-f true`. Old accepted merger filenames or old profile reports can survive a failed new command and be read as current evidence. Even fixing B1 leaves stale block mixing possible. This violates `h200/spec/RUN_TEMPLATE.md:10`.

**Fix:** Allocate a unique run directory and atomically refuse an already-existing/non-empty run location before copying/loading anything. Record the run identity in all metadata and require an exact artifact manifest. Never remove or overwrite an earlier results directory; preserve invalid runs for diagnosis.

### B5. No sealed pre-registration or executable source pins

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:7-11`, `:19-20`; `h200/spec/RUN_TEMPLATE.md:8-9`.

**Failure scenario:** Hashes are comments and an unchecked print only. `cut -c1-8` also removes filenames, so the log loses the useful association between each digest and its file. The merger is not even included in that print. There is no referenced/sealed preregistration fixing completeness, validity gates, statistical rule, decode noise floor, or verdict names. A different file/scorer can run unnoticed. The default scorer tests against its observed A/A band, not a mandatory decode 1% minimum (`dev/tools/abstat.py:265-275`, `:340-357`).

**MEASURED CPU proof:** A fabricated, variance-free 0.5% B win with perfect A/A was called `REAL WIN` by the unmodified scorer. This demonstrates the missing job-level floor; it is not a measured speedup.

**Fix:** Seal a preregistration and assert its full hash plus the candidates and all executed harness/scoring files, including the merger and checker, before any load. Assert the A/A copy equals the pinned A and print full filename/hash pairs. Reassert identities at the end. Pre-register how the decode 1% floor and A/A uncertainty govern the final decision; do not interpret every default `REAL WIN` as clearing the team's threshold. A changed rule requires a new preregistration/run.

### B6. Neither arm has a hard, side-specific prepare/runtime path gate

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:13-20`, `:23-26`; `problems/decode_layer/rebase/lab/ab_block.py:48-55`, `:76`.

**Failure scenario:** A or its A/A copy can skip RR/O1 after a deadline, or disable another backend, while all numerical checks pass. Nothing aborts before timing or marks the comparison INVALID later. The early correctness log tails discard the path evidence. Block metadata records only filenames, order, preparation duration and replay cost, not selected paths. Alygg77 has no `[path]` print at all in the reviewed source; its layered prepares and compose tuning are not summarized by this job.

For stack10, the required `[path]` line is emitted at `problems/decode_layer/stack/stack10/cand_stack10.py:14754-14757`, but attention self-tests and optional v18/Lt preparation run **after** that line (`:14765-14769`). The self-test can subsequently set `att_ok=False` (`:14918-14932`), making a grep for an earlier O1 ON/RR ON line insufficient to certify the actual timed route.

**Fix:** Use a harness-side wrapper around the unchanged pinned candidates. Immediately after each side's complete prepare, log and assert the intended path/state, including O1 and RR for both stack10 loads and the applicable T buckets. Check the actual captured route as well as the early diagnostic. Record an explicit alygg77 backend/compose/Lt/router path summary and pre-register its accepted state. Associate each receipt with side and block; require the same gates in analysis and in profiling. Missing/wrong paths are INVALID, even when reference checks pass. This directly addresses KB `dev/kb/infra.md:325-337` and template `:13-14`.

### B7. Timing has no P4 clock receipt or validity gate

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:14-27`; `h200/spec/RUN_TEMPLATE.md:15`.

**Failure scenario:** Neither clean timing nor profiling has a 100 ms nvidia-smi log. Clock drift, throttling or a failed clock request cannot be distinguished from an implementation effect. Balanced order and A/A do not replace this mandatory validity evidence. The host's startup clock gate is not a per-job loaded clock log (KB `dev/kb/infra.md:397`, `:435-447`).

**Fix:** Start and supervise P4 sampling before timing, keep clean/profile phases identifiable, and stop/join the sampler on every exit. Save clocks, utilization and slowdown reasons with units compatible with the pinned `dev/research/timing_table/tools/p4_validity.py`; require VALID, including sufficient busy samples. If a lock is used, validate its supported read-back value, not the historical 1980 MHz request. No P4 data or INSUFFICIENT data must prevent a valid timing verdict.

### B8. No reviewable queue timeout; inner limits do not bound the full job

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:13`, `:16-17`, `:24-26`; `h200/remote_dev.sh:123`, `:487-494`; `h200/spec/RUN_TEMPLATE.md:25`.

**Failure scenario:** The draft supplies no `remote_dev.sh queue --timeout` invocation or sealed total runtime budget. The worker applies that timeout to the **whole** script, not separately to each child. CLAIMED budget arithmetic, not measured runtime: the listed child caps sum to `6*900 + 12*1500 + 4*1800 = 30600 s` (8 h 30 min), excluding setup, analysis and nsys stats. The import, merge, scorer and stats have no individual timeout; inner `timeout` calls have no kill-after bound. A timeout sized only for one block, or the unqualified 65–80 minute mailbox estimate, is not a demonstrated envelope.

**Fix:** Provide and review the actual exclusive-lane queue command, with a total timeout covering the preregistered warm-up/setup, correctness, all blocks, profiles, exports, validation and finalization. Bound stages, include termination grace/kill-after and cleanup, and make budget exhaustion INVALID. Prefer an explicit bounded plan over accepting an eight-hour failure path. Queue fit cannot be certified from the supplied draft; no queue/H200 command was run during this review.

## SHOULD-FIX findings

### S1. Three seeds currently exercise only two eager correctness cases

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:13`; `problems/decode_layer/local_check.py:26-53`, `:199-210`, `:224-238`.

**Failure scenario:** `local_check.py` defaults to `--cases small`, namely the first and fifth test cases. No `--graph` is supplied. Thus the advertised seed gate misses most judge tests, large/nearby cases and fresh-input graph safety. `ab_block.py` checks the scored cases on one fixed seed per shape, which does not fill those gaps. A correctness defect outside those two small eager cases can remain unknown.

**Fix:** State the intended coverage in the preregistration and explicitly run at least `--cases tests --graph` for each requested seed, plus scored/nearby coverage as required by the comparison. Retain per-seed receipts and fail the gate on any failure. Account for that work in the queue budget.

### S2. The nsys command cannot produce the promised scored-shape kernel attribution

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:22-26`; `problems/decode_layer/local_check.py:89-111`, `:114-138`, `:202`, `:209-210`; `dev/research/mailbox/done/20261031-0931_alygg77_ab_box_job.md:21-23`.

**Failure scenario:** Profiling also defaults to the two `small` cases, neither of which is a scored workload; it omits the scored decode16/32 and verify16/32 paths central to the analysis. `--time` starts an inner CUDA `torch.profiler` under nsys, adding a second collection layer whose compatibility is unverified. Its `flush.neg_()` is a read/write flush, unlike the clean harness's read flush (KB `dev/kb/infra.md:339-341`). Nsys captures the entire process: preparation/autotuning, eager correctness, reference work, capture and replay. The resulting whole-process `cuda_gpu_kern_sum` is not per-replay kernel time, and there are no shape/range markers allowing a reliable scored-shape table. A trace CSV alone does not normalize this away.

The executable is discovered only after all clean blocks, and an empty/non-executable result is not rejected. These failures are also hidden by B2. A CUPTI conflict is a **CLAIMED risk**, not a locally reproduced failure.

**Fix:** Preflight nsys before consuming the slot. Use a dedicated graph replay driver without an inner torch profiler, with explicit scored shapes/seeds, read-only cold-L2 flushes and named/cudaProfilerApi-delimited replay ranges excluding setup/reference work. Keep A B A B in fresh processes, export and validate non-empty reports/CSVs, and build per-shape, per-replay kernel tables. Existing range-driver patterns are in `h200/profile_one.py:101-120` and `h200/spec/ft1/ft1_drv.py:13-17`; any adapted driver still needs this job's source/path gates. Keep these profiled observations separate from clean event timing.

### S3. The promised job-only dependency installation is not implemented

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:11`; `dev/research/mailbox/done/20261031-0931_alygg77_ab_box_job.md:9`.

**Failure scenario:** The script only imports `tvm_ffi` using ambient `python3`, otherwise prints advice and exits 3. There is no venv, pip invocation, version pin or switch of the later Python commands to a job interpreter. If the package is absent, the comparison never starts. **As written this does not mutate/break the shared container**; there is no install to audit, and the VM's installed packages were not inspected. Importing the top-level package alone also does not preflight the actual `tvm_ffi.cpp.load_inline` API used by B.

**Fix:** Either supply verified environment evidence that the pinned dependency/API is already present, or implement the promised isolated setup in the fresh run directory. A venv may inherit image packages to use the image's torch, but pip must target the venv interpreter, never shared/system site-packages; use that explicit interpreter for every child. Pin/log the dependency and bound the install. Allow network only for that install, disable incidental pip update checks, and retain the existing prohibition on okc. Review the actual installation command before release; do not manually repair shared packages mid-run.

## NIT findings

### N1. Label ratio direction and distinguish abstat's aggregate from the board formula

**Location:** `dev/research/alygg77_ab_2026-10-31/box_job.sh:19-20`; `dev/tools/abstat.py:65-71`; `problems/decode_layer/rebase/lab/merge_ab.py:30-31`; `problems/decode_layer/TASK.md:52`.

**Failure scenario:** This job reports B runtime divided by A runtime, so below 1 favors alygg77; the analysis context often reports the inverse speedup ratio. Also, abstat's aggregate is the 46/16-weighted geometric mean of individual shape ratios. The decode board formula first takes weighted **time sums** for sliding/full within each load, then a geometric mean across loads. The aggregate printed here should not be called the overall decode-board improvement. These distinctions do not invalidate the per-shape ratios.

**Fix:** Label raw versus A/A-corrected B/A and which direction wins. If reporting a board-equivalent effect, compute the six paired load time-sum ratios separately from the same raw data; keep the default abstat aggregate explicitly labeled as its own statistic.

## Checks that do pass, and scope boundaries

- **Warm-up is present in substance:** the line-13 correctness commands are separate processes that load A and B before the first measured block. Successful executions can serve as the required throwaway loads. It would be inaccurate to report that the script has no pre-measurement same-file process. However, B2 means their success is not a prerequisite, and the first cold invocation must be treated as disposable warm-up rather than representative selected-path evidence. Name/save an explicit warm-up phase and gate subsequent loads as in B6. Kernel-internal warm-ups alone would not meet the separate-process requirement.
- **Clean timing structure is appropriate:** each `ab_block.py` invocation is a fresh process; A/B and A/A each have balanced AB/BA prepare, clone and capture order over the proposed blocks. The even repetition count balances replay order within blocks (`ab_block.py:81-94`). With accepted filenames, the merger preserves numeric index/order metadata and default abstat v2.1 can use three blocks in each of its four order/arm cells. No additional pairing flag is needed for that design.
- **No warm-L2 defect found in the clean block path:** `ab_block.py:56-75` reads a 256 MiB float32 buffer before each candidate/empty-graph replay, outside the event interval. Inputs are independently cloned per side; capture is replayed/synchronized before checking (`:26-38`, `:81-86`). The profiler's different flush and collection method is S2, not evidence that the clean A/B is eager or warm-cache timing.
- **A/A is a byte-copy load as requested:** its separate module/state load follows the same block pattern. Runtime equivalence/noise is still something the resulting A/A data must establish, not a consequence of matching source bytes alone.
- **No okc or network operation is invoked by the draft shell script.** It currently has no pip call either. A's diagnostic strings containing `okc` are not CLI invocations. This is not a sandbox/network audit of opaque installed compiler dependencies or a kernel-legality review of either pinned candidate.
- **MEASURED CPU validation:** `bash -n box_job.sh` passed. `py_compile` passed for both candidates, local_check, ab_block, merge_ab and abstat, writing bytecode only to an automatically removed temporary directory. `abstat.py --selftest` exited 0 and printed `selftest PASS`. Temporary fabricated-data runs reproduced B1, B3 and the missing decision floor in B5. No job dry-run option exists, so the job itself was never executed. All temporary probe files were removed; this review is the sole intended repository edit.
- Syntax and scorer selftests do not qualify this job for release. Source review cannot certify actual box clocks, installed tvm_ffi/nsys compatibility, chosen H200 paths, peak memory, compile time or total runtime.

VERDICT: NEEDS FIX
