# ev3: ev2 with Sol's remaining B1 fix (cross-record reconciliation), report-only evidence job for v2c 75f5bab8

Written 2026-11-12 (`date -u` 11:31 UTC) by the implementation sub-agent (Opus 5.5) for T3.
- **Not run:** no VM, vmctl, okc, git write, operator prep or image pull.
- **Where it ran:** dev-job `20261112T111638-m0e-ev3-build-f90e7b5a6941`. The runner ran from a private copy.

MEASURED = run or read here; CLAIMED = inferred.

## 0. Result

- **Sealed at 11:16:25 UTC:**
  - PREREG `13e8c94228d8135c691f162f8b3540af`
  - PINS `efa3c2eb0fec22f90b97aabbab01e7f2` (50 lines)
  - MD5SUMS `e36e8b3e9a23c27b0acdbdba44caf498` (74 files)

  `--check` reproduces them. ev2, ev1 and v23 still verify; none is edited.
- **Runner:** **EV1_SUITES PASS (33 of 33)**, 11:16:48-11:30:22 UTC (`tests/out/run_final/`).
- **GO:** carried over under the standing rule (same patch md5 75f5bab8, same conditions), in PREREG section 0 and
  `DECISIONS.log.t3`. T3 noted the start window: before 16:00 or after 18:00 UTC.
- **GPU-min: unchanged.** 44.0 bound, 45 cap.

## 1. Changes against ev2

Seal P11 now checks against ev2: 9 files changed, none added.
- **`box/ev1_mem_score.py`:** `reconcile()` runs on records that pass the single-record checks, with the same rules for
  both arms. It relates:
  - P1 to its natives;
  - P2 to the per-layer maxima, the last layer's allocation, each layer's start, and the live bytes + scratch;
  - P2e to P2's allocation and reservation, and its peaks to its readings;
  - P3 to every capture, to P2e, and to its last capture;
  - P4 to P3.

  Each relation follows from `box/ev1_mem.py`'s order of operations; the docstring lists them. Judging happens only on
  reconciled, COMPLETE records; otherwise every row and derived value reads "not judged (records INCOMPLETE)". The CLI
  has no override.
- **`tests/fixtures_mem_score.py`:** the positive record is now cross-consistent, built the way the producer builds
  one. The boundary cases move through the per-layer records. New cases M35-M39: Sol's flip, capture and zero-P2
  controls; an unreconciled record judged nowhere; overrides refused.
- **`tests/mutation_mem_score.py`:** 28 cross-record mutants (P1, P2, P2e, P3, P4, in both arms, with Sol's three) and
  `--ff-ev2`.
- **Also changed:** the PREREG (section 0, the section 4 rules, section 7); the seal tool (P11 base, P10 terms); the
  seal control's carry-over text; the runner (new control, counts); the mirror (adds ev2); and `mem_dryrun_local.py`
  (one filter word, `not reconciled`).
- **Not changed:** Sol's non-blocking note that `mem_dryrun_local.py` prints the legacy `nvml_max` label. T3 said fix
  only B1, so it stays ev2's.

## 2. New controls (MEASURED, `tests/out/run_final/`)

| control | result |
|---|---|
| ff: the 28 cross-record mutants through ev2's scorer | **28 of 28 leak (COMPLETE)**; Sol's flip turns patched P2 max_allocated from OVER to WITHIN there |
| the same 28 through ev3 (`mutation_mem_score.py`) | all INCOMPLETE: **1422 mutants, 1361 INCOMPLETE, 0 COMPLETE outside the whitelist**, 0 neutral broken, 0 crashes |
| `fixtures_mem_score.py` | **41/41** |
| seal_nc / ff ev1 (Sol's ev1 cases) | 18/18 / 7 of 7 leak on ev1 |

Every other suite (companion, process control, end-to-end, stop plan, dry runs) still passes.
