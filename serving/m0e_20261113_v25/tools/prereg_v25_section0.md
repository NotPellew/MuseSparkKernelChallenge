# PRE-REGISTRATION: M0e v25 box job = v24 with the memory report's raw-snapshot consistency fix (Sol's v24 QA, B1), on the v2d patch {{NEW8}} on SGLang 297e54fd (made by tools/repin_v25.py from this template; NOT RUN)

## 0. v25: what changes against v24 (this section governs; v24's pre-registration below governs everything else)

**Why v25.** Sol's QA of the sealed v24 (`serving/m0e_20261113_v24/REVIEW_v24_sol.md`, 2026-11-13 04:25 UTC) is FIX FIRST
with one BLOCKING finding under the new review rule, a wrong evidence verdict. v24's memory report
(`box/mem_report.py:82`) required only non-negative integer allocated / reserved / free, so inconsistent raw counters
were accepted:
- zeroing v2d's P2e `reserved` turned a FAIL into a PASS (stranded read -11 GB);
- a P2e `free` above the device total read PASS;
- P1 `allocated = reserved = 0` in every arm read PASS, although twelve real layers were loaded.

All MEASURED by Sol. v24's sealed files are unchanged (PREREG e51fe962, PINS 8f56bd5b, MD5SUMS 9220fa05); v24 is not
started.

**The patch: unchanged.** md5 **{{NEW}}** (the v2d patch), as in v24.

**The GO carries over (standing rule: a FIX FIRST-fixed version keeps its GO).** Yannic's GO of 2026-11-13 ~00:30 UTC
(AskUserQuestion; ledger `dev/research/T3_TASKS.md` 2026-11-13T00:27:14Z) covers this version: the same patch md5
{{NEW}} and the same conditions:
- ONE H200 start of this job (stages 2b + 3 and the report-only memory part);
- stage 1 of the v2d md5 recorded as passed, and Sol's review of this sealed v25 job clean by the new rule;
- the eu-north1 spot price under $3/GPU-h;
- Cap 60 GPU-min; the numerics-only exemption (section 9, as for v16); v16's 20 stage 3 items.

As for every start, T3 also runs the operator prep; it is not a GO term. Under the round cap (Yannic 2026-11-13), if
Sol's review of v25 is FIX FIRST again (the second round on this job), the question goes to Fable 5.2.

**Status at sealing (corrects v24's section 0, Sol's NOTE N1).** v24's section 0 says that neither start condition
existed at sealing. That was already wrong for v24: v2d's STAGE 1 PASS line exists
(`serving/m0e_v2d_20261113/STAGES.log`, 2026-11-13T02:18Z, md5 {{NEW}}), and `tools/seal_v24.py` read it. For v25 the
same holds: stage 1 is recorded as passed; the only open start condition is Sol's review of this sealed job.

**What changes (the fix only).** The memory report must not certify a result from readings that do not fit together.
Before any value is derived, every raw snapshot of every arm must be consistent; otherwise the arm is unusable, so the
memory result is **INCOMPLETE, never PASS or FAIL**. Only raw readings are checked; no derived summary is read or
re-checked, and no invalid value is clamped into a bound.

Each snapshot in itself (every reading a non-negative integer; `nvml_used` an integer or null):
- 0 <= allocated <= reserved;
- 0 <= free <= total, and total > 0;
- reserved <= total - free (the process's reserved bytes are part of what the device reports as used);
- the peaks are >= the current values: max_allocated >= allocated, max_reserved >= reserved, and max_allocated <=
  max_reserved;
- 0 <= inactive_split_bytes <= reserved - allocated;
- nvml_used null (pynvml missing), or >= reserved.

The arm's snapshots against each other, where the probe's phases fix the order (`box/mem_probe.py`: no peak reset, only
`empty_cache` between P2 and P2e):
- total is the same in every snapshot, and in every arm;
- the peaks never decrease P0 -> P1 -> P2 -> P2e;
- P0 allocated > 0: cuBLAS's workspace, created before P0, is live (MEASURED: 32 MiB on torch 2.14.1+cu130);
- **residency:** P1 allocated - P0 allocated >= the bytes of the arm's own rank slices of its layers in the sealed plan
  (`manifest/fetch_plan_mem.json`; `real_layer` creates the parameters on the GPU and copies the slices in), and the
  plan has slices for every layer;
- memory outside the allocator (total - free - reserved) never shrinks P0 -> P1 -> P2 -> P2e by more than 32 MiB;
- P2e allocated = P2 allocated, P2e reserved <= P2 reserved, P2e free >= P2 free.

The three pre-registered lines, their bounds and the fast / stock / SC6 counts are v24's, unchanged.

**MEASURED on this PC's GPU (sm_120, the local dry run on the three real trees):** real CUDA readings pass every check
(all three records usable). Memory outside the allocator stayed exactly constant through the four phases. The NVML
check is untested on real data (no pynvml in the local venv).

**Files.**
- By hand (recorded in `tools/v24_to_v25.diff`):
  - `box/mem_report.py`: the checks above;
  - `tests/fixtures_mem_report.py`: consistent fabricated snapshots; bound setters that rebuild them; K1-K25 (each rule
    broken once: INCOMPLETE); K0a-K0c (the edges that must still PASS); Sol's three cases M23-M25 (PASS on v24's
    report, INCOMPLETE on v25's);
  - `tests/mutation_mem_report.py`: part 2, the counter mutants. Every counter of every snapshot of every arm is zeroed,
    negated, swapped with each other counter of its snapshot, and swapped with the same counter of each other phase, on
    four non-PASS baselines (none may read PASS) and on the PASS records (no crash);
  - `tests/mem_dryrun_local.py`: it hands its synthetic plan to the report, so the checks run on real CUDA readings.
- By `tools/repin_v25.py`: this PREREG; `tools/run_tests_v25.sh`. Everything else is v24's bytes (packet path read
  as v25's).

**Time and budget: unchanged** (v24's): bound 59.0 GPU-min (S+3,540), cap 60; expected about 17-20 GPU-min (CLAIMED).

**Offline proof (`tools/run_tests_v25.sh`, 55 suites and controls, from a private copy of the repo paths, with TMPDIR
under /var/tmp for v23's `ff_b2_symlink_on_v18`).** v24's 53, with the memory fixtures and mutation test at v25's
content, plus two fail-first controls run on v24's report:
- `ff_v24_mem_report_sol_b1`: Sol's three cases read PASS there (each fixture fails);
- `ff_v24_mem_report_counter_mutants`: the counter mutants find false PASSes there.
