# Independent delta review R-K (Kimi), round 9: single-H200 M0c qualification batch

Review time: **2026-11-03T12:40:16Z**, after `date -u`. Paths are relative to `serving/m0_20261103/` unless stated otherwise. Scope was the box batch only. I did not read the parallel Sol review.

Evidence labels: **MEASURED(source/CPU)** means independently inspected source or an independently executed CPU-only check by this reviewer. **MEASURED(retained)** means a supplied receipt, not a native H200 execution by this reviewer. Native behavior not covered by those receipts remains **UNKNOWN**.

No OKC, Git command, box/VM action, install, network request, child agent, GPU execution, CUDA compilation, or repository write other than this report was used. Python checks used `-I -B`, bytecode writing disabled and CUDA hidden.

## Verdict — blockers first

**Box batch: OK TO RUN.**

**Box blockers: NONE found.** Both r8 blockers are closed in the real stage and summary paths, and independently reconstructed versions of my r8 counterexamples now fail as required. I found no remaining route by which the ordinary box run can emit timing REPORT or QUALIFICATION PASS without finite positive stock and M0c medians and an M0c/stock ratio at every serving T.

This is approval to spend the single-H200 qualification session, not serving admission. A synthetic single-GPU PASS still would not establish real-weight/full-depth output agreement, TP8/EP8 behavior, exact served text, TTFT, or end-to-end serving speed.

## Artifact identity and scope

**MEASURED(CPU):** current `MD5SUMS_ALL` is `9d914694663b50da342ead57e11ca5c4`; frozen `reviewed_r8/MD5SUMS_R8` is `7a41fd1d946c6388c36c37d6a7f03646`. All 17 `box/PINS.md5` entries, all 299 current `MD5SUMS_ALL` entries, and all 264 frozen-r8 manifest entries authenticated with `md5sum --quiet -c`.

The requested r9 identities match: driver `8ac6a3a2741933a1ddffc8bbae88eea1`, launcher `e513789e212878ccda03175f41e87b21`, local preflight `60d4147b49a30ffc2bd400c83e505bbf`, pins `14dd93596d0aee3d512647a444c27219`, and fixtures `fa74d6a3fe889fe45d8a430e2a000039`.

Byte comparison against `reviewed_r8/` confirmed the generator and all three modules unchanged: generator `7f6ef41dec3981875c97583c4436565a`, M0c `52478b9e2cb8161ff7a35a3ddf0698f2`, M0b `bd7e7e948ad5f02ce33ad3707b19d6b6`, M0 `76df71b3c0562e147f51eee0a17da80d`. Per instruction, their internals were not re-reviewed.

## B-R8-1 — CLOSED: stock failures and missing timing evidence now fail closed

### Source evidence

**MEASURED(source):**

- Stock is checked before its comparison statistics are used: `out_problem()` requires a nonempty 2-D T-row tensor and finite elements (`box/m0_box.py:1623-1633`); `gate_captured()` applies it to stock first, requires candidate shape/dtype equality with stock, and raises a `[path] gate` error on mandatory-arm failure (`:1670-1724`). Candidate and control outputs are finite-checked as well.
- Stock is compared with both M0c and M0c's oracle (`:1636-1639`). The fixed floors are batch <= 1.5e-3 and bit share >= 0.90 from eight rows, every row <= 7.5e-3, with the small-T aggregates pooled (`:1642-1660`, `:1714-1724`, `:1754-1762`). These comparisons fail closed on NaN/Inf.
- Any non-finite or non-positive duration removes that arm's statistics and all its pairs and is recorded in `bad_durations` (`:1919-1948`). `timing_evidence_problems()` then independently requires, at every required serving T, exactly one record, no bad stock/M0c durations, finite positive stock/M0c medians, and finite positive median/p10/p90 M0c/stock ratios in both clean and all rounds (`:1997-2025`). Gate evidence is also rechecked (`:1951-1975`).
- The timing stage runs that check before selecting REPORT (`:2120-2134`). The summary repeats it from the stage JSON rather than trusting the recorded verdict (`:2620-2640`). Missing serving shapes and invalid clock inventories remain fatal (`:1901-1916`, `:2629-2640`).
- Stock and the candidate cannot silently become UNAVAILABLE (`:2138-2142`); candidate failures raise while only genuine controls may be removed (`:1708-1713`, `:1748-1753`).
- Nsys now requires nonempty report/statistics, the expected per-range kernel content, replay counts, gate evidence, and the pooled record (`:2198-2258`). The launcher generates `nvtx_kern_sum`, runs `nsyscheck`, and requires its success (`box/run_m0_qual.sh:188-198`, `:204-213`, `:247-268`); the summary independently repeats the content check and also requires the launcher's check (`box/m0_box.py:2610-2619`).

### Independent CPU counterexamples

**MEASURED(CPU, this review), using separately constructed inert inputs and the real `main()` / stage / summary functions:**

| Case | r9 result |
|---|---|
| Clean positive control, all four serving T | rc 0, REPORT; all four shapes present |
| One NaN in stock at T32, candidate exactly equal to its oracle | rc 3, INVALID; `[path] gate: stock T32` |
| Every stock duration zero | rc 3, INVALID; no M0c/stock ratio on any shape; 24 recorded evidence problems |
| Four clock-valid serving shapes with no medians or ratios | summary-side `stage_status` = NOT OK, with timing-evidence errors |

The shipped real-stage fixtures additionally confirm +Inf/all-zero/misshaped stock, negative/NaN/None durations, a failure at only T128, and nsys content failures all reject. Frozen-r8 controls in the same fixture run still REPORT the original NaN-stock, zero-duration, and missing-one-T-ratio defects, so the negative tests distinguish r9 from r8.

## B-R8-2 — CLOSED: the pooled small-T rule runs before timing and nsys

**MEASURED(source):** `admit_small_t()` captures T=1..7 on the specified serving inputs and calls the per-row gate at each T (`box/m0_box.py:1766-1780`). `gate_pooled()` then requires the complete 28-row sequence and applies the 1.0e-3 pooled oracle bound to every arm; candidate failure is INVALID and control failure is UNAVAILABLE (`:1728-1763`). Stock's pooled candidate/oracle comparisons are checked at the same point (`:1754-1762`).

The call ordering is correct: timing admits the pool before constructing the timer or entering any timed round (`:2051-2057`), and nsys admits it before profiler start or any profiled replay (`:2154-2171`). The loaded modules' bounds must match the box mirror (`:168-170`, `:288-300`). Summary-side evidence requires the complete pool and rechecks its bounds (`:1978-1994`, `:2220`, `:2624`).

**MEASURED(CPU, this review):** an exact FP64 perturbation of every candidate small-T row to 1.1e-3 from its oracle produced rc 3 / INVALID with `rel L2 1.10e-03 over 28 rows`, and **zero timer calls**. Thus the original broad-error counterexample no longer reaches timing. Two earlier BF16 scale-only constructions rounded back to the input and were inert, not code failures; the exact FP64 construction is the valid counterexample.

The independently rerun fixture suite also confirms the same failure for M0c A/A and nsys, UNAVAILABLE for an M0b control, and the intended positive boundary case: 1.24e-3 on row 0 of every small-T batch gives a measured pooled value of 7.762e-4 and REPORTs.

## Local/box separation and remaining PASS/REPORT paths

**MEASURED(source/CPU):** the local exemption is explicit, not a fallback after missing or invalid box evidence. Box timing always uses `SERVING_T` and requires clean-plus-all-round evidence (`box/m0_box.py:2009`, `:2120-2132`); only local mode derives required T from the reduced local run and checks all rounds alone. The summary takes its mode from `batch_env.txt` and passes it explicitly into the evidence checks (`:2801-2814`). It does not infer local mode from missing clocks or unavailable NVML.

As a direct check, I set the driver's process-global `LOCAL=True` while asking the summary to judge a `local=False` box tree: the no-median/no-ratio tree remained NOT OK. The normal H200 launcher command has `local=0`; reduced sizes and stub exemptions occur only under explicit local mode (`box/run_m0_qual.sh:29-46`, `:169-175`). The box's non-local SM90 and pin checks remain in `box/m0_box.py:224-247`.

I found no ordinary execution path that median-filters away a bad mandatory duration, drops a missing serving T, trusts a stale stage verdict over malformed evidence, or lets a stock/candidate gate failure become a control exemption.

## Test and retained receipt status

- **MEASURED(CPU, independently rerun):** `tests/box_fixtures_cpu.py` completed **208/208 OK** on the exact r9 files.
- **MEASURED(retained local stub):** `box/local_preflight_r9.log:632` ends `LOCAL_PREFLIGHT OK`. Run A reports QUALIFICATION PASS with all-round M0c/stock ratios at its two local T and 28-row pools (`:353-382`); run D's injected timing and nsyscheck failures produce QUALIFICATION FAIL (`:614-632`). This is plumbing evidence, not native WGS numerics or timing.
- **MEASURED(source):** the r9 build-matrix receipts are present and authenticated by `MD5SUMS_ALL`; I did not compile or execute them in this review.

## Residual risks (not blockers)

1. **Native r9 H200 behavior is UNKNOWN here.** My execution was CPU-only; the retained native evidence predates r9. In particular, exact nsys kernel names, NVTX attribution and CSV schema must still succeed on the box. The new launcher and summary both fail closed if they do not.
2. **The small-T rule still has its reviewed false-pass window.** Pooling is not proof against every localized defect; the documented one-row 4e-3 example can pass. That is a residual admission risk, not a regression in this host-side delta.
3. **Summary evidence is JSON evidence, not an independent recomputation from `timing_raw.csv`.** The real stage now generates the required fields fail-closed and the summary validates them, but this review does not claim protection against deliberately forged result artifacts.
4. **Qualification is not serving admission.** Real weights, 60-layer exact output, TP8/EP8, served text, TTFT and production-step timing remain for the full-depth/serving checks.

**Bottom line:** B-R8-1 and B-R8-2 are closed with source and executable negative controls. **OK TO RUN the r9 single-H200 batch.**
