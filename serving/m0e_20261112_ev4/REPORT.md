# ev4: ev3 with the memory part removed (report-only companion-test job for v2c 75f5bab8)

Written 2026-11-12 (`date -u` 12:33 UTC) by the implementation sub-agent (Opus 5.5) for T3.
- **Not run:** no VM, vmctl, okc, git write, operator prep or image pull.
- **Where it ran:** dev-job `20261112T121146-m0e-ev4-build-095dce03a9e1`. The runner ran from a private copy.

MEASURED = run or read here; CLAIMED = inferred.

**The memory question is out of scope for ev4** and paused until today's stage 4 result shows whether the judge reports
or enforces GPU memory (Yannic, ~12:05 UTC: split the job). ev4 states no memory result of any kind.

## 0. Result

- **Sealed at 12:25:13 UTC:**
  - PREREG `0cb323b57da5f3372975a913731d7d64`
  - PINS `4db523314250745ac9cd1f6d81c971a3` (41 lines)
  - MD5SUMS `d8286bceb37907d1f186a170159f2051` (63 files)

  `--check` reproduces them; ev3 and v23 still verify.
- **Runner:** **EV1_SUITES PASS (26 of 26)**, 12:25:35-12:32:27 UTC (`tests/out/run_final/`). r1, on the packet
  before two test-text fixes, is in `tests/out/run_r1_superseded/`; it failed only on those two.
- **GO:** carried over under the standing rule (same md5 75f5bab8, same conditions), in PREREG section 0 and
  `DECISIONS.log.t3`. The start is after 18:00 UTC.
- **GPU-min:** expected about 12-18 (CLAIMED: v23's 12.53 with a 7-min box run; ev4's box run is about 8-10 min). The
  cap is 45, and the bound is unchanged at 44.0.

## 1. Files against ev3 (seal P11: everything else equal after the packet name's rename)

**Removed (memory part), 11 files** (P11 requires each to be absent; P13 finds no memory name in the packet, the sync
set, the pins or the launcher, flow and summary code):
- `box/ev1_mem.py`, `box/ev1_mem_score.py`, and `box/realprobe_297e54fd.py` (only the probe imported it);
- `manifest/fetch_plan_ev1.json` and `tools/make_plan_ev1.py`;
- `tests/fixtures_mem_score.py`, `mutation_mem_score.py`, `test_meter.py`, `mem_dryrun_local.py`, and the two
  `tests/fixtures/real_mem_*` files.

**Changed because of the removal:**

| file | change | reason |
|---|---|---|
| `box/run_ev1.sh` | header; the fetch, the Part 2 functions, its caps and the memory scorer call removed; /var/tmp floor 80 → 30 GB | no fetch: v23's floor; the trees, build caches and results are about 1.5 GB at most |
| `box/flow.sh` | the handoff and memory steps removed | no Part 2 |
| `box/ev1_summary.py` | Part 1 only; states the memory part out of scope | no memory score |
| `box/operator/SYNC_FILES.txt` | without `hfrange.py`, the realprobe manifest and the memory tests | nothing on the box reads them |
| `box/operator/SESSION_DIFF.md` | an ev4 note in section 24 | the session differences |
| `PREREG_ev1.md` | section 0 for ev4 and the GO; memory sections replaced by the out-of-scope statement; sections 1, 4, 5, 7, 8 | the split |
| `tests/dryrun_flow_ev1.py`, `launcher_parts_local.py`, `test_helper_cleanup.py` (S3/S4, the memory start, gone; N1/N2 expect 3 starts), `test_stop_plan.py` (C3 without the MEM caps) | expectations | they tested the memory part's steps |
| `tests/seal_nc_ev1.py` | the fetch-plan mutant → a memory file put back (P13); the 0600 mutant on the parser; the carry-over text | the removed files |
| `tools/seal_ev1.py` | P7 and P8's memory constants gone; P11 against ev3 with the removed list; P13 new; P10 terms | the removal |
| `tools/run_tests_ev1.sh`, `make_mirror.sh`, `ev1_vs_v23.diff` | the memory suites gone; the mirror holds ev3; the diff regenerated | the removal |

**Kept, and justified:**
- **`stop_plan.py` deadlines:** byte-identical. They are upper bounds, and the session ends when the launcher does, so
  nothing forces a change; this keeps every reviewed deadline.
- **`remote_preflight.sh` 155-GiB floors:** byte-identical; conservative, and nothing in ev4 needs more.
- **The companion part, the parser and its fixtures and mutation test, the create gate, cleanup and session:**
  byte-identical (normalised).

## 2. Runner (MEASURED)

All 26 suites passed, among them:
- CPU companion 72/72 in the judge image, with both port fail-firsts;
- the inventories 141 / 72 / 47;
- the clean and NC CUDA sources compile for sm_90a;
- the parser: fixtures 27/27 and **358 mutants, 0 read PASS/CAUGHT outside the whitelist, 0 crashes**;
- process control with real docker 24/24;
- the stop plan 29/29, operator paths, idle guard;
- the launcher's own text end to end 7/7;
- seal_nc 18/18, including the memory-file-returns mutant (P13).
