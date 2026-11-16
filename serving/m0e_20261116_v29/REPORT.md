# M0e v29 box job: v28 re-pinned to the v2f patch 8c6df265, with the stop-rule harness repairs and v2f's H200 rules (NOT RUN)

## 0. Result

- **Sealed at 13:39:22 UTC (2026-11-16):** PREREG `8b207d72a31f65cb6ce72000ba87edf4`, PINS `7f8fe58a825667fe78505519ebdd8667` (53 lines), MD5SUMS `138c89d6577e3ca18288448309f3a92a` (81 files).
  - v28's seals still verify (f15b42ac / b81c8bd6 / f2d98b1b), and so do v1-v27's.
- **Seal negative control:** the clean mirror reproduces the three md5s, and all 20 mutants are refused, the 5 on re-pinned
  or unchanged files also with the diff regenerated. They include:
  - H4's NO EFFECT removed;
  - the no-op plant control removed;
  - the Triton cache removed;
  - a timing order other than the scorer's;
  - the cap, the cap-50 replacement or EXT_JIT_FAST changed in the PREREG;
  - eaeb7407 planted;
  - M1's bound raised;
  - the v2f packet's patch, or a v28 run record, changed.
- **The patch is v2f** `8c6df265b37694a37d33a1cb352248d0` (209,676 B, 19 files: 5 base files modified, 14 new).
  - The v2f packet's MD5SUMS md5 is 424c919e.
  - STAGE 1 PASS is recorded in that packet's `STAGES.log`; the seal reads it and refuses any other result.
  - The log also records Yannic's stage-3 waiver as a probe, for v2f's judge check run in parallel with this H200 job.
- **Runner** `tools/run_tests_v29.sh`: **exit 0, `V29_SUITES PASS (70 of 70)`** (run `final2`, 12:42:14-13:37:47 UTC).
  - It ran from a private mirror, pinned to CPUs 6,7,14,15 (`taskset`, `nice -n 19`, `ionice -c 3`).
  - Every container went through `tests/out/run_final/pinbin/docker` (`--cpuset-cpus=6,7,14,15 --cpu-shares=2`).
- **Seal negative control: 27/27** (`tests/out/seal_negative_control/`).
- **GO:** none in the packet. T3 reports that the start runs under Yannic's existing GO for v2f, after Sol's QA of this
  seal.
- **Budget:** cap 60 GPU-min and worst case 59.0, as Yannic answered; the stop plan and deadlines are v28's bytes. Fable's
  cap 50 is replaced, with the reason in PREREG 0.B. Expected about 25-30 GPU-min (CLAIMED).

## 1. What v29 changes (PREREG section 0 has the rules; `tools/v28_to_v29.diff` the bytes)

**Re-pinned from v28's sealed files and the v2f packet** (`tools/repin_v29.py`, values read, never typed):
- the patch and the tree md5s (19 files);
- both scorers' run identity, plus fixtures that refuse v2e's eaeb7407 (X17f, L4e);
- the base files' md5s;
- v2f's `fixtures_cpu.py` and `prove_device_code.py`;
- the proof dependencies: v2f's records, its cross-compile helper and v28's run records;
- the runner, which gains:
  - fail-first controls showing that v28's pins refuse v2f and v29's refuse v2e;
  - **`ff_v28_noop_plant`**.

**The harness repairs of Fable's stop-rule call (section 6), by hand:**
- **H1-H3:** `ybuf_skip` becomes `ybuf_zero`. Every plant records `changed` and `calls` where it acts. Every defect output is
  compared bit for bit with the clean output of the same arm and case.
- **H4:** CAUGHT / NOT CAUGHT (FAIL) / **NO EFFECT (INVALID)**, with a minimum of 64 for every plant.
- **H5 (fail-first):**
  - v28's 16 real `ybuf_skip` cases (`tests/v28_ybuf_cases.json`, copied by script) read NO EFFECT on v29's scorer.
  - On v28's sealed scorer, v28's own records read FAIL with exactly those 16 findings (`ff_v28_noop_plant`:
    `V28_NOOP_PLANT 16/16 NOT CAUGHT`).
- **H6:** v2e's three plants run on G (U, S) and v2f's four on H (S, Z), at 8,192 and 16,384.
- **H7:** K1 alternates two inputs, each with its own synced reference.
- **H8:** a call on a rotated input precedes every compared clean call.
- **Section 6.3:** the clock states FLAT / COMMON THROTTLE / INVALID, with the A/A and block-consistency tests and the
  deficit rule for STOP. There is no clock lock.

**v2f's rules (its DECISION_fable.md 4.3-4.5):**
- five arms L, G, H, G2, D in three positions each;
- sets U, S, Z, R, plus A for K2 and M1;
- Q-S0-Q-S3 and Q-STOP; Q-N0-Q-N6; B1, B2, K1, K2, M1 (900 / 900 / 450 MB);
- report rows: **`L / H` on S** (the key speed number), D / G on U, the crossover and the nsys ranges;
- the new report-only stage `jit_fast` (`EXT_JIT_FAST=300`) and one shared Triton cache.

## 2. What the local dry run on the v2f tree found, and what it now shows (MEASURED)

The dry run is plumbing only: the judge image on this PC's GPU, with the stand-in WGS kernel. It ran first on the tree
built from 8c6df265 before the freeze, then on the frozen bytes inside the runner. The first runs found four errors of
mine, all fixed:

| finding | cause | fix |
|---|---|---|
| K2 INVALID: H took no decode-once path on A | my rule, not Fable's: his K2 is "completes through the split within Q-N2" | the hot path on A is report only (R8); K2 keeps the split (FAIL) and Q-N2 |
| Q-N5 `check_decode`: AttributeError `gate_up_proj` | the loaded layer no longer holds the checkpoint tensors (admission frees them) | `check_decode` gets the item's own tensors (as Q-N0) |
| `gs2_gate_up` NO EFFECT | the synthetic slices gave gate/up and down one global scale | distinct scales, as on real weights (the H4 rule worked: INVALID, not PASS) |
| K2 H "malformed" | a pass that splits drops its hot choice; the halves recount | "idle" = no decode-once kernel call (Q-S1's wording) |

**The exact path rules were checked against the real v2f planning code** in the dry run's records (MEASURED):
- 66 numerics-case checks and 384 timing-cell checks of hot experts, cold plan, launches and kernels matched;
- the one deviation was the kernel call count per slot group, which is not judged.

**On the frozen bytes the runner's dry run reads `V2E_DRYRUN_LOCAL OK`: stages 9/9 exit 0 and 0 unexpected INVALID or
INCOMPLETE findings.**
- Stage times: jit 111.1 s, jit_forced 14.4 s, jit_fast 18.0 s, stock 18.5 s, num 27.8
  s, timing 27.2-28.0 s, nsys 17.6 s.
- EXTENSION FAIL and SPEED INVALID are expected: the stand-in kernel against real Marlin, and this PC's unlocked clock.

## 3. Fail-first and suites (MEASURED, `tests/out/run_final/`)

| suite / control | pass line |
|---|---|
| fixtures_v2e_score | `M0E_V2E_SCORE_FIXTURES 119/119 OK` (rewritten: H5, every Q-rule from both sides, the clock states, Sol's earlier cases as V1-V12) |
| mutation_v2e_score | 20,362 mutants, 0 false PASS, 0 false GO, 0 crashes |
| ff_v28_noop_plant (new) | `V28_NOOP_PLANT 16/16 NOT CAUGHT` (refused, as required) |
| ff_v28_* / ff_v29_* (new) | v28's pins refuse v2f, and v29's refuse v2e |
| test_ext_section | `15/15` (T8 new: a hanging jit_fast stage is TERMed, and everything after it still runs) |
| dryrun_flow | `38/38` (S1x: jit_fast before stock, the five-arm orders) |
| fixtures_scorer / fixtures_stage2b | `130/130` / `119/119` (X17f, L4e new) |
| v2_stage1 | `STAGE1_SUITES PASS (27 of 27)` (v2f's own stage 1) |
| all others | v28's suites, unchanged (`SUMMARY.txt`) |

- **The first full run (`final1`) passed 69 of 70.** `v2_stage1` failed because my mirror lacked v2f's cross-compile
  helper `problems/prefill_layer/tests/xcompile.py`. The mirror now copies it, and the proof dependencies pin it (md5
  12f11258, as v2f's own test checks).
- **The clean run is `final2`:** `V29_SUITES PASS (70 of 70)`, and its mirror held every packet file byte for byte.
- **The first seal attempt was refused:** the operator's sync list did not name the new `tests/v28_ybuf_cases.json`.
  - The sync list gained that one line, declared as a hand change, with a line in SESSION_DIFF section 29.
  - So four sealed files differ from `final2`'s bytes: `SYNC_FILES.txt`, `SESSION_DIFF.md`, `tools/seal_v29.py` and
    `tools/v28_to_v29.diff`.
  - No runner suite reads these files except `syntax` and `ruff`, which lint `seal_v29.py`. Those two ran again on the
    final bytes and pass (`tests/out/run_final/addendum_final2/`).
  - The seal negative control then ran on the sealed bytes: 27/27.

## 4. Decisions I made (also in `DECISIONS.log.t3`)

- **The dry run before the freeze** used the v2f tree from 8c6df265, not v2e, which lacks H and D. v2f froze at that md5.
- **No S3** (v2f has none). Speed reads no per-item num record, so v28's SOLD4-SOLD7 rows leave SPEED GO (V9-V12) while the
  extension reads FAIL or INCOMPLETE.
  - Two runner controls on v26's and v27's extension scorers are dropped: their fixtures belong to v28's layout.
- **v2f's 4.1 harness items are not built:**
  - v28 measured the stock stage at 64 s of its 240 s cap;
  - a missing stock case gives INCOMPLETE, never a false verdict.
- **Gating choices:** Q-S0 gates (v2e's own speed has no verdict), Q-N6 is report only, v2e's three plants on G gate (H6).
- **Exact path rules** (hot experts, cold plan, launches, kernels) replace the looser checks the mutation test found
  wanting:
  - a plant's arm, integer graph counts, L's empty plan;
  - each rule verified on the real planning code first.
- **Cap 60** as Yannic answered, and the PREREG says why Fable's 50 is replaced.

## 5. Not verified

- The real WGS kernel, v2f's Triton kernels on sm_90, H200 timing and clocks, and M1 with the real kernels. On this PC the
  stand-in kernel inflates M1 (U 561 MB at 8,192), as in v28's dry run; v28's H200 run measured U at 405.5 MB through the
  same window.
- The extension's total time on the H200: about 943 s expected against a window of about 1,064 s (CLAIMED from v28's
  stage times). An overrun makes SPEED or the extension INCOMPLETE, never a verdict.
- `jit_fast`'s Triton build time on the H200: locally 18-19 s; the box run records it.
