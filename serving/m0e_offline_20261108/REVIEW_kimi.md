FIX FIRST

# Independent Kimi review: M0e offline H200 packet

**Review time:** MEASURED `2026-11-08 11:04:57 UTC` (`date -u` immediately before writing).
**Scope:** sealed report-only packet, not a serving-stage or patch-quality verdict. No GPU, VM, vmctl, OKC, Docker, network, weight fetch, external messaging or Git mutation was used. Scripts ran on copies in managed CPU jobs; only this review was added to the packet.

Primary managed job: `20261108T104304-m0e-offline-kimi-review-45942cc85ce7`. Reproduction scripts and logs are retained in:

`/home/yannic/.local/state/dev-job/jobs/20261108T104304-m0e-offline-kimi-review-45942cc85ce7/artifacts`

The separate disposable boundary job was `20261108T110447-m0e-offline-kimi-stop-boundary-b5bc0e9030f4`; its output was also retained in the primary artifacts directory.

## Blocking findings

### 1. Width and handoff evidence can be entirely all-empty and still produce overall PASS

`summary.py:39-46` checks exact width inventory and that `all_empty` agrees with the recorded route count, but it never requires nonempty arithmetic coverage. Any `rows_with_local_route=0`, `all_empty=True`, `mixed=0.0`, `zero_nonzero=0` row is accepted. This contradicts `PREREG.md:30-31`: all-empty T1 is only an exact-zero test, not nonempty arithmetic coverage; the other widths exercise the real mixed statistic.

**MEASURED reproduction:** starting from the passing fixture records, I changed every width and handoff row to the all-empty values above, retaining valid launches, libraries, warm and cleanup records. The actual `summary.py` CLI exited **0** with:

- `checks.widths.verdict = PASS`;
- `checks.handoffs.verdict = PASS`;
- `overall verdict = PASS`.

See `adversarial.py` and `adversarial.json` (`widths_all_empty`, `handoffs_all_empty`, `all_empty_full_cli`). Thus the exact-zero path can stand in for the entire mixed-width campaign without detection.

**Smallest fix:** derive the route count independently from the fixed `mixed_batch` construction and require, for every row, `n == T - ((T + 3) // 4)` and `all_empty == (T == 1)`. Correct the synthetic valid fixture to use those real counts. Add a full-CLI fail-first case in which every row is all-empty; it must be INCOMPLETE, never PASS.

### 2. A mixed mutant with contradictory numeric and witness evidence is accepted as caught

`summary.py:67-71` allows a rejection whenever `rejected` is allow-listed, even if `mixed` is also a finite number below the bound. The producer schema in `qualify_offline.py:210-215` is mutually exclusive: either `mixed=None` with a nonfinite/exact-zero witness, or a numeric statistic with `rejected=None`. Both together are malformed evidence, not a valid rejection under `PREREG.md:34,40-44`.

**MEASURED reproduction:** in the otherwise passing mutant record, set `drop_second_route.mixed = 0.0` and `drop_second_route.rejected = "exact-zero violation"`. `judge("mutants", record)` returned **PASS**. See `adversarial.json` (`mixed_numeric_and_witness`). An escaped numeric mutant can therefore be certified by attaching a contradictory witness.

**Smallest fix:** after validating the witness allow-list and numeric domain, require exactly one representation: `(mixed is None) != (rejected is None)`. Reject both-present and both-absent as INCOMPLETE. Add fail-first cases for both-present, explicit-null-plus-valid-witness, numeric-below-bound-without-witness, and numeric-at/above-bound-without-witness.

### 3. Impossible count values pass the decode and global-scale domain checks

The scorer checks only positivity for two decision-bearing counts:

- `summary.py:51-52` accepts any `nonzero_elements > 0`, including more elements than the `T x 4096` output contains;
- `summary.py:56` accepts any `distinct_scale_experts > 0`, including more than the 32 local experts.

This violates the exact numeric/type-domain requirement in `PREREG.md:40-43`.

**MEASURED reproductions:**

- `nonzero_elements = 32*4096 + 1` in a T32 decode row returned **PASS**;
- `distinct_scale_experts = 33` in a global-scale row returned **PASS**.

See `adversarial.json` (`decode_impossible_nonzero_count`, `global_impossible_scale_count`).

**Smallest fix:** require `0 < nonzero_elements <= T*4096` for each decode row and `0 < distinct_scale_experts <= 32` for each real-weight item. Values outside those domains must be INCOMPLETE. Add both impossible values as fail-first fixtures.

### 4. The known-answer construction does not satisfy its sealed nonzero-code rule

`PREREG.md:32` and `qualify_offline.py:98` say that each selected weight row has one nonzero FP4 code. The assignments at `qualify_offline.py:112-115` instead use `rows % 16` and `(j*7) % 16`, which are zero for every sixteenth selected row. With the one-hot inputs at `qualify_offline.py:118-122`, some complete token cases consequently have a zero GEMM1 on both the gate and up sides.

**MEASURED source/index reproduction:** for token `i`, the input column is `k = (61*i) % 4096`. The only gate/up rows with an assigned code at that column are `k` and `4096+k`; their code is `k % 16`. Whenever `k % 16 == 0`, every GEMM1 product is zero. This occurs for tokens **0 and 16 of T32**, and **0, 16, 32 and 48 of T64**. The aggregate `nonzero_elements > 0` check cannot detect these zero-versus-zero token cases. This is weaker than the sealed construction, not an H200 measurement.

**Smallest fix:** map the selected codes into 1..15 (for example `1 + rows % 15` and `1 + (j*7) % 15`) and add a CPU construction fixture proving that every sampled one-hot column has nonzero gate and up codes. Retain the existing aggregate nonzero-output gate and strict independent-reference comparisons; do not relax any bound or verdict.

### 5. Two final commands can run past the 30 GPU-minute observation boundary

The stop watch ends at S+1800 in `stop_plan.py:15,106-109`, but `session.py:172-173` then unconditionally invokes `final_timers` and `final_timers_enabled`. Each uses `cmd()`'s 30-second default timeout (`session.py:23-31`), so on a late STOP_NOT_CONFIRMED path they can extend command execution to about S+1860. This does not enforce the requested “all commands end inside 30 GPU-min” boundary or the observation-end statement in `PREREG.md:74-80`.

**MEASURED reproduction:** using the same AST-extracted cleanup method as the sealed operator fixtures, I made `stop_sequence` return UNKNOWN at fake S+1800. The recorded call order was `stop_sequence_returned`, then `final_timers`, then `final_timers_enabled`, both at the boundary with the source's 30-second default. See `stop_boundary.py` and `stop_boundary.json`.

**Smallest fix:** perform these local timer reads before the final stop watch, or skip them when less than one second remains and cap each to the remaining absolute S+1800 budget. Add a late-entry cleanup fixture asserting that no command starts at or after S+1800. Preserve STOP_NOT_CONFIRMED, HOLD_START restoration and the armed-fuse behavior.

## Checks that held

- **Seals, MEASURED:** the four supplied root hashes match exactly. All **36 PINS.md5** entries verified from the repository root and all **46 MD5SUMS** entries verified from inside the packet. A final recheck after the copied tests also passed (`seals.log`, `final_seals.log`). Patch md5 remains `6afbe2f6bdd6579f4c71f4873abf3877`.
- **Fixtures, MEASURED:** the sealed **46/46** final CPU fixtures passed on copies (`sealed_fixtures.log`). The deliberately broken baseline summary exited 1 and the copied v4 idle guard failed its transactional-acquisition fixture as expected (`fail_first_summary_rerun.log`, `fail_first_idle_rerun.log`). The new adversarial cases above are coverage those suites lacked.
- **Absent fields, MEASURED:** removing each leaf field present in the valid fixture records never retained PASS (`schema_scan.log`). Explicit null remained accepted only where the schema permits it. Finding 2 concerns the combination of two present fields, not an absent-versus-null confusion.
- **Device identity, MEASURED CPU proof:** I rebuilt a private tree from this packet's patch and reran `prove_device_code.py`. It returned **IDENTICAL** for CUDA and C++ text, all six main/small define states, extension names and load-inline arguments, build-child source and PDL; CUDA SHA256 is `2db4a3d21f1749b30023520bc98abe5d71ad13d96af195c54c8279e9a94ec527` (`device_code_proof_rerun.json`). Runtime processes also assert the loaded CUDA hash at `qualify_offline.py:262-263`, while launch/define/name evidence is independently checked. This is source/build-input identity, not SASS or physical execution proof.
- **Mutant design:** clean inverse verification must succeed before mutant execution (`qualify_offline.py:60-74,200-203`), clean block and mixed controls are independently scored, and an escaped norm-channel mutant yields FAIL through `summary.py:58,72`. Expected fault dispositions match the design and sealed rule text; finding 2 is a schema hole, not a dose relaxation.
- **Real weights, MEASURED source/plan audit:** items L1.r0 and L59.r2 and offsets 0/64 are fixed in `plan.py:5` and `PREREG.md:33`. The 14 ranges total **1,811,961,856 B**, exactly match the v4 subset, have correct shape/dtype byte lengths and lie inside official files with 64-hex LFS OIDs (`plan_audit.json`). `hfrange.py:189-299` checks the official LFS OID/size and content-addressed range responses; its request headers carry no token or Authorization value. Scratch is fresh `/var/tmp/m0e_offline_*`, results transfer is metadata-only, and cleanup precedes fetch. No weight bytes were fetched in this review.
- **Operator controls, source plus CPU fixtures:** HOLD_START is copied/restored (`session.py:181-183,151-154`); the independent fuse is armed/read back before the sole start (`session.py:215-229`); idle acquisition rolls back early failures (`idle_guard.sh:34-61`); evidence fetch precedes stop on normal and exceptional cleanup (`session.py:137-161`); hourly spacing and one start are enforced (`session.py:198,229`, `vmctl.sh:64-68`); price must be finite, USD/GPU-hour and strictly below 3 (`session.py:208-214`); STOP_NOT_CONFIRMED is explicit and does not disarm the fuse (`session.py:168-171`). The remote preflight repairs only the exact results directory/lock ownership and tests container writability (`remote_preflight.sh:44-61`), addressing the earlier root-owned-tree start loss without copying the dirty SGLang working tree.
- **Scope:** executable paths refer to this packet, v4 and older pinned sources only. Nothing edits or depends on `serving/m0e_20261105_v5/` running first.

## Notes (not additional blockers)

- A numerically valid FAIL whose own `.rc` file is missing is changed to INCOMPLETE at `summary.py:84-87`; my reproduction returned overall INCOMPLETE rather than preserving FAIL (`valid_fail_plus_missing_own_rc`). This is conservative, not a false PASS, but it does not literally preserve a real failure beside unfinished work as `PREREG.md:43-45` states. Consider retaining FAIL while separately recording the missing exit evidence.
- Some inherited comments are stale: `idle_guard.sh:9` describes stage 2b and about 76 minutes, and `session.py:220` says a 22-minute fuse although the code uses 28 minutes. `session.py:267-268` also describes stage-2b/stage-3 container inspection although this packet inspects its one offline container. The executable constants and inspected identity are the reviewed offline ones.
- The fuse's `NextElapseUSecRealtime` is read and retained (`session.py:225`) but not compared with the requested deadline in code. Live systemd scheduling remains part of the unverified box behavior.

## Budget and what remains unverified

The **20 GPU-min total is CLAIMED and plausible, not measured**. Its main basis is 168.2 seconds for the older two-library build, scaled to six builds as 8.41 minutes; the FP64 references and first-time checks have no H200 timing receipt. The 30-minute hard request is backed by the absolute work cutoff at S+1380, per-probe clipping (`run_offline.sh:53,69-84`), detached container watchdog, recovery reserve, stop plan and independent fuse. Finding 5 is the remaining literal boundary leak.

Actual H200 outputs and margins, all mutant sensitivities, cold-build/runtime/memory peaks, image availability and native package state, public-range reachability/throughput, live SSH recovery, systemd behavior and physical cloud STOPPED latency remain unverified. A cloud-control failure cannot be converted into a physical-shutdown guarantee by this packet. This review supplies no start GO, numerics-only waiver, serving-stage result or speed/admission claim.
