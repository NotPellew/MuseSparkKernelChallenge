# PRE-REGISTRATION: M0e v27 box job, v26 plus the fixes of Sol's v26 QA (B1-B4), on the v2e patch {{NEW8}} on SGLang 297e54fd (made by tools/repin_v27.py from this template; NOT RUN)

## 0. v27: what changes against v26 (this section governs; v26's pre-registration below governs everything else)

**Why v27.** Sol's QA of the sealed v26 job is FIX FIRST with four BLOCKING findings, each with a reproducer and a minimal
fix: `serving/m0e_20261114_v26/REVIEW_v26_sol.md` (md5 8ed18d3a). B1-B3 are in the extension's scorer; B4 is the memory
report's E1 / E2, which Fable 5.2 required for "a later box job (for example for a v2e patch)"
(`dev/research/memory_gap_v2c_20261113/DECISION_v25_fable.md` section 7, md5 9a127e60). v26 (PREREG fa6d7eb6, PINS
917dba17, MD5SUMS e4dbc3c3) is not used and stays sealed; its operator prep `h200/results/m0e_ops_20261114T153245Z` is not
used either. T3's ruling (2026-11-14): this is round 1 for the extension's code, so it came back to the builder; a further
BLOCKING finding after Sol's re-check goes to Fable 5.2 (AGENTS.md "Review gates").

**Unchanged from v26:** the patch (v2e **{{NEW}}**, frozen by T3 2026-11-14 13:40 UTC; its STAGE 1 PASS is recorded in
`serving/m0e_v2e_20261114/STAGES.log`), M1's bounds (446,595,635 and 335,880,934 B, the window as v26 states it), B2's
2^-10, **Cap: 60 GPU-min** with the same budget (worst case **59.0 GPU-min**), the items, the stages, the order, every
speed rule and every other rule of v26's sections 0 and 0.X. Expected use: about 22 to 28 GPU-min (CLAIMED, as v26).

**The GO: none yet.** The H200 start needs Yannic's separate GO, which T3 asks for once this job is sealed and Sol's QA
has passed it (the impact rule, AGENTS.md "Review gates"). Until then this job does not start.

### 0.B1 Shared references (Sol's B1)

Before N1-N4, N3's defects, K2 and B2 are applied, the statistics of one reference tensor must agree **exactly**; else
the case or record is **INCOMPLETE** (no rule is applied to it). Each pair's `den` (the FP64 sum of squares of its
reference), `rows`, `b_zero_rows` and `nonfinite_b` depend on the reference alone:
- **M:** `GM` and `LM` (every numerics case and K2);
- **L:** `GL`, the new `LL` (`pair_stats(L, L)`: a second reading of L's statistics, so K2, which has no defect pairs,
  has one; it must be a self-comparison: num 0, bits equal) and every defect's `DL`;
- **each B record's eager forward:** `ref_den[i]` and the `den` of its eager A/A pair on input i (B1 and B2; B2's bound
  divides by `ref_den`).

**Why exact, not a tolerance:** every one of these is computed by the same code on the same tensor (`pair_stats`; v27's
probe sums `ref_den` as `pair_stats` does, row sums then their sum), and torch's CUDA sum reduction is deterministic for
one tensor, shape and dtype. MEASURED in v26's dry run: GM / LM and GL / DL equal in every case. v26's `ref_den` was
summed in one reduction and differed from the eager A/A den by 0 to 3.5e-16 relative, which is why v27's probe sums it
the other way. Sol's controls (an N1 failure with only `GM.den` set to 4e6; an N3 failure with only the shifted defect's
`DL.den` divided by 100) read PASS on v26's scorer and INCOMPLETE on v27's.

### 0.B2 Provenance coverage (Sol's B2)

Each stage's mandatory read set is derived from the sealed configuration (`box/v2e_score.py` `reads_num`, `reads_time`,
mirroring `box/v2e_probe.py`):
- **num:** x at the numerics, dispatch, B and K1 shapes; per item that took the fast path, its dispatch routes (U), its
  numerics cases' routes and stock M outputs, K2's routes and M output (A), M1's routes (U, A); for the K / B item also
  B1's and K1's routes (U) and B2's M outputs;
- **each timing block:** x at every shape; per item whose two loads took the fast path, its routes of every set at every
  shape.
A missing or malformed `loaded` map, a missing or malformed digest (not 32 lower-case hex digits), a missing written
digest, or a read outside the derived set is **INCOMPLETE, never PASS or GO**; a digest that differs from the written one
is **INVALID**. Sol's controls (the loaded maps removed from num and the three timing blocks; only
`num.loaded.m_L59.r0_16384_U` removed; a stock input changed with the proofs erased) read PASS / GO on v26's scorer and
INCOMPLETE on v27's.

### 0.B3 Speed provenance (Sol's B3)

Speed and S3 read the stock and num records, so before they are evaluated both pass the checks the extension applies to
them (`stage_checks`): identity (the tree map as imported, the stock stage's WGS package absent and its layers stock),
configuration (every sealed key present and equal), completion (DONE, not stopped, the identity fields present: absent
is not the sealed None) and num's input provenance (0.B2). **A wrong tree or configuration is INVALID; a missing or
incomplete record is INCOMPLETE.** Speed stays independent of N1-N5 and of the other extension rules: an N1 or N5 failure
gives EXTENSION FAIL and leaves SPEED as the timing says. Sol's controls `dispatch_from_stock_tree` and
`stock_stage_has_patch_tree` gave SPEED GO on v26's scorer and give SPEED INVALID on v27's.

### 0.B4 The memory report: E1 and E2 (Sol's B4; Fable's v25 design call, section 7)

`box/mem_report.py` adds, before any value is derived:
- **E1:** in every arm, P2e's `max_allocated` and `max_reserved` equal P2's (only `empty_cache` runs between the two
  snapshots, and it allocates nothing);
- **E2:** in every arm and every snapshot, `max_allocated <= max_reserved <= total`.
Either failing makes the arm unusable, so the memory result is INCOMPLETE. Sol's four controls (v2d P2e `max_reserved`
and `nvml_used` swapped; P2e `max_allocated` + 1; P2e `max_reserved` + 1; P2e `max_reserved` = 10^15) read PASS on v26's
report and INCOMPLETE on v27's.

**Scope:** the consistency rules protect the inputs of the three lines (allocated, reserved, free, total, the hook
seconds); the peaks, the inactive split bytes and NVML are printed as diagnostics and are not certified. No further
invariant on a diagnostic is added. The probe also records NVML's own total (`nvml_total`, printed with the other
diagnostics in MEMORY.md, never checked).

**N1's isolation assumption** (Sol's v25 NOTE N1): the rule "memory outside the allocator (total - free - reserved) never
shrinks by more than 32 MiB between phases" assumes the probe's process is alone on its GPU. `mem_get_info()` reports
device-wide free memory, so another context that releases memory during the part would make the result INCOMPLETE (a
possible false INCOMPLETE, never a false PASS). The memory part runs alone on the H200: its three arms one after another,
after stage 3's stages have ended, in the stage 3 container (v24's design). No bound is widened for it.

The memory part stays report only: it gates neither stage.

### 0.N Notes from Sol's v26 QA (non-blocking, done)

- **N1, the image:** v26's "a missing image means exit 2 before any GPU work" is stronger than the code. Precisely: a
  missing image triggers one bounded pull of at most **120 s**; **only if that pull fails or times out** does the launcher
  exit 2, before any GPU work (**a lost start, not a verdict**). A pull that succeeds within 120 s continues after the
  image's identity is verified. The operator prep checks that the image is present before the start.
- **N2, the timing deliverable:** the per-operation table (each kernel, copy and host sync with its time, the waits before
  and after with their reasons, the floor comparisons) and the lane diagram are produced after the run by a read-only
  post-run reader from the retained nsys trace. Retained for it: `50_v2e/nsys/run/v2e.nsys-rep` and the `v2e.sqlite`
  that `nsys stats` writes beside it (`-t cuda,nvtx`: kernels, memcpys and the CUDA API calls, so the host syncs and
  their waits; MEASURED locally 0.43 MB and 1.35 MB, under the results pull's 200,000,000-B per-file cap), with NVTX
  ranges for every call (`L|G T set rep`) and every regrouping step (`plan`, `launch <rows>`, `copy`, `finalize`). No
  verdict reads them.

### 0.F What changed in the files (`tools/v26_to_v27.diff`)

- `box/v2e_score.py`: 0.B1-0.B3. `box/v2e_probe.py`: the `LL` pair and `ref_den` summed as `pair_stats` sums (0.B1).
- `box/mem_report.py`: E1, E2, the diagnostics table. `box/mem_probe.py`: NVML's total (0.B4).
- `tests/fixtures_v2e_score.py`: the fixture world reads exactly the probe's read sets; Sol's seven controls (SOL1-SOL7)
  and the edges of every new rule (R1-R15, P1-P9, Q1-Q10).
- `tests/mutation_v2e_score.py`: new roots (the loaded maps, the stock inputs, the stock / num / timing records'
  identity fields), positive inconsistent denominators (x 4, / 100, one ulp up; a `ref_den` entry likewise) and other
  well-formed md5s.
- `tests/fixtures_mem_report.py`: Sol's four controls (SOLM1-SOLM4), E2's edge, the diagnostics' scope (D1, D2) and
  MEMORY.md's diagnostics table (C3). `tests/mutation_mem_report.py`: on the PASS records the counter mutants that change
  an input of the three lines are judged; one that keeps every derived value within the report's own 32-MiB tolerance
  and the hook medians unchanged is listed as equivalent (it cannot be told from a real record), the rest may not PASS.
- `tests/standin_v2e.py` and `tests/v2e_dryrun_local.py` are unchanged; the dry run exercises the new records.
- The runner (`tools/run_tests_v27.sh`): v26's suites plus two fail-first controls on v26's sealed scorer and report
  (`ff_v26_v2e_score_sol_controls`, `ff_v26_mem_report_sol_controls`).
- `box/operator/SESSION_DIFF.md`: its title and section 27 (no session code change).
