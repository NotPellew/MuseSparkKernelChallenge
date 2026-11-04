# R-S (Sol), Round 9 box-batch delta review

**Single-H200 qualification batch: BLOCKED.**

Written after `date -u`: 2026-11-03, UTC. The original stock-capture and pre-timing pooled-gate defects are corrected on the normal box path. Three qualification blockers remain: local mode is permitted on H200; nsys validation does not cover the complete candidate/range inventory; and the summary does not validate all recorded small-T admission bounds.

Scope: box batch only, against frozen `reviewed_r8/`. The M0/M0b/M0c modules and generator match r8 byte-for-byte and were excluded from renewed implementation review. I read the requested Round 9 README sections and my r8 review, and did not read Kimi's review output. No Git commands, OKC, box/VM operations, installs, compilation, GPU execution or child agents. Repository writes are limited to this report. Scratch probes and synthetic result trees are under `/tmp`.

All fresh executable results below are **MEASURED CPU fixture outcomes**, with CUDA hidden and isolated Python; they establish validator behavior, not H200 correctness or performance. Quoted bounds are **MEASURED source constants**, not new hardware measurements. Paths below are relative to `serving/m0_20261103/` unless absolute.

## Blockers

### B-R9-1 — P1: the local relaxation can be enabled on the H200

**Locations:** `box/run_m0_qual.sh:29`, `:36`, `:64`, `:144`, `:170`; `box/m0_box.py:74`, `:233-236`, `:305-306`, `:331-333`, `:2009`, `:2127-2128`, `:2802-2803`.

“Local” is an operator-controlled flag, not a hardware determination. The launcher takes `M0_BOX_LOCAL=1` or `--local`, skips its H200 requirement when set, passes it into every container, and selects reduced inventories. Python reads that environment variable at import. `env_check()` refuses an SM90 local run **only when FORCE_FAIL is nonempty**; with no failure injection, `LOCAL=True` on an H200 passes. Consequently the local path installs the stub implementation, opens candidate bounds through `tol()`, drops the clean-round/serving-inventory requirements, and accepts any non-Marlin kernel as the local candidate in nsys. The summary independently trusts `batch_env.txt`'s `local=1` without rejecting H200 metadata.

**Concrete trigger:** an inherited `M0_BOX_LOCAL=1`, or an accidental `--local`, on the actual H200 host, without `--inject-fail`. The new all-round-only exception is then available on the box, together with the older stub and reduced-coverage exceptions. Claim 5 cannot be confirmed.

**MEASURED cheapest proof:** `/tmp/rs_r9_extra_cpu.py`, receipt `/tmp/rs_r9_extra_cpu.log:2-4,7`.

- The real `env_check()` accepts inert hardware metadata `NVIDIA H200`, capability `[9,0]`, `LOCAL=True`, with the actual pinned module hashes and no FORCE_FAIL.
- The real timing/main path, with inert CUDA and candidate errors of `0.1`, is INVALID/exit 3 with local off but REPORT/exit 0 with local on. Its recorded small-T pool is `0.1` over 28 rows.
- The real summary accepts a synthetic H200/local result tree with INVALID clocks, no clean medians/ratios, and candidate error `0.1`: QUALIFICATION PASS/exit 0. This is a separate evidence-validator test, not a claim that a physical H200 run occurred.

**Concrete fix:** refuse local mode on H200/SM90 unconditionally, before creating results or doing compilation: both in the launcher's hardware preflight and in Python's `env_check()`, independently of FORCE_FAIL. Keep the local opt-in, but bind it to verified non-box hardware. Make the summary reject local/H200 or contradictory mode metadata, and preserve a distinct local-plumbing identity. Add CPU fixtures for H200 plus each local entry point with FORCE_FAIL empty; the non-SM90 local positive control must remain usable.

### B-R9-2 — P2: nsys can approve unchecked M0c configuration ranges and an incomplete serving inventory

**Locations:** `box/m0_box.py:1590-1595`, `:2171-2179`, `:2216-2219`, `:2229-2257`; consumers `box/run_m0_qual.sh:210-212`, `box/m0_box.py:2610-2618`, `:2782-2788`.

The profiling stage emits ranges for the candidate's default, on, swapped, off and A/A arms, but `nsys_problems()` examines only the literal arm names `m0c` and `stock`. A recorded `m0c_on` range containing Marlin and no WGS kernel is ignored. That falls short of claim 3's “every M0c range.” The same function derives its T inventory entirely from the surviving JSON `ranges`: it never requires each box `SERVING_T` exactly once. Removing an entire T's JSON entries and kernel-range rows therefore also passes, even though the approved box profile covers that T.

**MEASURED cheapest proof:** `/tmp/rs_r9_extra_cpu.py`; `/tmp/rs_r9_extra_cpu.log:8-14`.

- A complete synthetic box tree whose recorded `m0c_on` NVTX ranges contain stock Marlin passes the real `nsyscheck` main: exit 0, `ok=true`, no problems. The real summary then returns QUALIFICATION PASS/exit 0.
- A tree missing T256 from both the nsys JSON ranges/gates and `nvtx_kern_sum` also passes `nsyscheck` and summary. The check records only the remaining mandatory ranges.

These are mutations of isolated fixture trees, not observations of the shipped kernel falling back. The default `m0c`/stock checks work; the defect is incomplete qualification evidence coverage.

**Concrete fix:** authenticate the expected profiling T inventory independently of the records being validated (box: `SERVING_T`, exactly once; local: an explicit reduced inventory). For every active candidate arm at every expected T, require its matching range, expected replay count, WGS kernel and absence of Marlin; require stock's Marlin and absence of WGS. Require all candidate configurations/A-A expected by this batch, and allow only explicitly unavailable M0/M0b controls to disappear. Add must-FAIL fixtures for an omitted whole serving T, an omitted candidate configuration range, and Marlin in each non-default candidate range. Keep launcher and summary consuming the same strengthened check.

### B-R9-3 — P2: the summary accepts recorded small-T admission failures

**Locations:** `box/m0_box.py:1735-1748`, `:1758-1759` (evidence production); `:1978-1994` (validator); consumers `:2220`, `:2624`.

`small_t_evidence_problems()` checks only the default candidate's row count and pooled value. It never checks that candidate's recorded `row_max`, and never validates another active candidate arm's pooled/row values. Thus the summary's independent check does not reproduce the stated per-row-then-pooled policy. Stock's pooled record also carries no worst-row evidence, preventing a summary recheck of its small-T row bounds.

**MEASURED cheapest proof:** `/tmp/rs_r9_extra_cpu.py`; `/tmp/rs_r9_extra_cpu.log:5-6,14`.

- Set the default candidate's small-T `row_max` to `0.02` in timing and nsys, keeping its pool below the bound: the real summary returns QUALIFICATION PASS/exit 0. The real nsyscheck also returns exit 0/`ok=true`. The row bound is `5.2e-3`.
- Add active `m0c_on` evidence with pooled error and worst row both `0.02`: summary still returns QUALIFICATION PASS/exit 0, despite the pooled bound `1.0e-3`.

The stage-side gate correctly rejects these errors before timing with local off; this finding concerns acceptance of contradictory/incomplete recorded evidence, which the requested independent summary check is meant to prevent.

**Concrete fix:** require finite, in-bound `row_max` and pooled error for every active candidate arm, with the exact small-T membership and row count. Persist and validate stock's small-T worst-row comparisons against both candidate and oracle, or retain the per-T gate records. Reconcile active arms with the pool and timed/profiled inventories; retain failed control records only when that control is explicitly unavailable and absent from measurement. Add summary/nsyscheck must-FAIL tests for an excessive/missing/nonfinite row maximum and a failing/missing non-default candidate pool.

## Corrected behavior and verification

**MEASURED fresh:** the unmodified CPU suite completed **208/208 assertions**, exit 0:

```sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 \
  .venv/bin/python -I -B serving/m0_20261103/tests/box_fixtures_cpu.py \
  > /tmp/rs_r9_fixtures.log 2>&1
```

The suite uses inert CUDA for the timing/nsys stage tests. Its unchanged no-pull tests make only refused Docker-image preflight attempts: both exit before results allocation, Git or GPU work; all assertions passed. No container was started by those tests. The independent extra probe used the same CPU isolation and fresh scratch trees.

- **Stock capture (claim 1, normal box mode): corrected.** `box/m0_box.py:1623-1724` checks structure, matching shape/dtype and finiteness before comparisons. Candidate-oracle checks and stock comparisons reject failures through `[path] gate`/INVALID; stock cannot enter the control UNAVAILABLE branch. Both stock-vs-candidate and stock-vs-oracle use source bounds `1.5e-3` batch, `0.90` bit share from 8 rows, and `7.5e-3` every row; smaller aggregates are pooled. The bit comparison itself also requires BF16. The admission and each measured/profiled input are gated before timer/profiler replays.
- **Durations and serving timing evidence (claim 2): corrected for the requested default mandatory arms.** `:1924-1948` withholds an arm's statistics/pairs on invalid durations. `:1997-2025` checks every required serving T, both clean and all-round mandatory medians/ratios, and gate values; `:2620-2639` repeats the checks in summary. No zero/negative/NaN/None duration is silently median-filtered into a valid mandatory result.
- **Pooled admission (claim 4, stage side): corrected.** `:1728-1788`, `:2051`, `:2156` capture T1 through T7, clone retained outputs, apply every row's gate, then compare the concatenated 28-row output/reference pool. Every candidate configuration and A/A arm is fatal on failure; failed controls are removed before measurement. Module bounds are compared with the box mirror by `:288-300`, before local stubbing. The summary omissions are B-R9-3.
- **Worst row from 8 upward (claim 6): corrected.** `:1691-1696` requires both the existing batch bound and worst-row bound for each arm. The supplied T8 fixture rejects, but its label is misleading: its measured batch error is `2.06e-3`, already above `1.2e-3`, so that fixture alone does not isolate the row check. An independent T8 probe lowers the offending reference row's norm and keeps all other rows exact: batch error stays below `1.2e-3`, a row at `5.1e-3` passes both drivers, and a row at `6e-3` passes r8 but fails r9. Receipt: `/tmp/rs_r9_row_bound.log`. Correct the supplied fixture to isolate the row condition as well.
- **Nsys consumer wiring: sound, subject to B-R9-2/B-R9-3.** `box/run_m0_qual.sh:255-267` requests `nvtx_kern_sum`, invokes nsyscheck, and judges its JSON. The summary reruns the content check and requires the launcher's success record. Missing/empty reports/stats and a wrong/missing default mandatory kernel fail in the supplied tests. Performance failure still latches failure without skipping controls/startup; shell syntax checks pass for both changed shell files.

**MEASURED frozen-r8 counterfactuals:** `/tmp/rs_r9_fixtures.log:191,195,197,201,203` proves the same injected inputs return REPORT/exit 0 on the authenticated r8 driver and INVALID/exit 3 on r9: NaN stock in timing and nsys, all-zero stock durations, zero stock durations at T128 only, and every small-T candidate row at `1.1e-3`. Clean positive controls REPORT; the failing M0b pool remains UNAVAILABLE while mandatory-arm timing proceeds. These are fixture outputs, not performance ratios.

**MEASURED retained receipts, not rerun here:** `box/local_preflight_r9.log:24-26` and `tests/out/build_matrix_r9/build_matrix.json` record successful distinct full builds for the complete 18-entry matrix. The preflight log records run A's local plumbing PASS at `:353-385`, run B's expected failure/skip at `:436-444`, and run D's expected timing/content-check failures with controls/startup retained at `:615-632`. No new compiler or hardware qualification result is inferred from reading those receipts.

## Pinned identity

**MEASURED fresh:** every listed entry matched its digest: `MD5SUMS_ALL` **299/299**, `box/PINS.md5` **17/17**, frozen `reviewed_r8/MD5SUMS_R8` **264/264**. No seal was rewritten.

```text
MD5SUMS_ALL               9d914694663b50da342ead57e11ca5c4
reviewed_r8/MD5SUMS_R8    7a41fd1d946c6388c36c37d6a7f03646
box/PINS.md5              14dd93596d0aee3d512647a444c27219
M0c module                52478b9e2cb8161ff7a35a3ddf0698f2  identical to r8
M0b module                bd7e7e948ad5f02ce33ad3707b19d6b6  identical to r8
M0 module                 76df71b3c0562e147f51eee0a17da80d  identical to r8
make_port_m0.py           7f6ef41dec3981875c97583c4436565a  identical to r8
port_tail_m0.py           28f4d634b1e2a0b2a5819f7d2990c54c  identical to r8
box/m0_box.py             8ac6a3a2741933a1ddffc8bbae88eea1
box/run_m0_qual.sh        e513789e212878ccda03175f41e87b21
box/local_preflight.sh    60d4147b49a30ffc2bd400c83e505bbf
tests/box_fixtures_cpu.py fa74d6a3fe889fe45d8a430e2a000039
box/README.md             f1ec51e5ffed82912dd6c0769092fcb5
README.md                 a0491844f990ed9010502107c44ebe14
```

## Residual risks

1. No fresh H200 runtime, race qualification, valid timing or speedup is established here. Local stubs, compiler receipts and CPU fixtures establish their respective plumbing/source properties only.
2. The accepted pooled small-T policy still admits some localized errors; the r8 targeted-T1 sensitivity trade-off remains. This delta does not change the policy or establish real-layer failure probabilities.
3. The new stock thresholds are fixed source policy backed by the builder's retained measurements, not fresh measurements in this review. Actual H200 stock/candidate capture margins remain to be observed; a failure must stay visible.
4. Real weights, TP8/EP8 collectives, full-depth agreement, serving throughput and TTFT remain UNKNOWN. Operator price/GO/start limits, budget, HOLD_START and teardown remain outside this script review.

The box batch remains **BLOCKED** until the mode isolation and evidence validators are corrected, re-pinned and checked. The unchanged candidate implementation has not been reopened by this review.
