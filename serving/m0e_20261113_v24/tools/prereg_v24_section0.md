# PRE-REGISTRATION: M0e v24 box job, stage 2b (tiny model) then stage 3 (real weights), then a REPORT-ONLY memory part, on the v2d patch {{NEW8}} (v2c 75f5bab8 plus a host-only allocator-fragmentation fix) on SGLang 297e54fd (made by tools/repin_v24.py from this template; NOT RUN)

## 0. v24: what changes against v23 (this section governs; v23's pre-registration below governs everything else)

**Why v24.** v23's job ran CLEAN on the H200 on 2026-11-11/12, 23:54-00:07 UTC (12.53 GPU-min, MEASURED by T3):
STAGE 2 PASS and STAGE 3 PASS for v2c 75f5bab8 (`h200/results/m0e_20261111T232344Z/`). v2c's first scored serving run
then passed at 1.0988x. But the judge measured 82.16 GB/GPU of weight memory against stock's 69.85, and the KV cache
came out 36 % smaller (CLAIMED here: the judge's record as T3 reported it, `dev/research/memory_gap_v2c_20261113/`).
`DECISION_fable.md` traces the gap to the caching allocator: v2c's hook allocates each layer's banks and scratch while
the layer's checkpoint tensors are still alive. After they are freed, the blocks stay reserved and split, so they are
stranded: (N - 1) x 232 MiB + 99 MiB over N layers (MEASURED by the v2d builder's replay on the PC, M4: 700-850 MiB for
4 layers on v2c, under 64 MiB on v2d).

**The patch.** v2d (`serving/m0e_v2d_20261113/patch.diff`, md5 **{{NEW}}**, {{SIZE}} B) is v2c with a host-only fix in
three files: `packing.py`, `admission.py` and the hook. The banks and scratch are allocated first, on an emptied cache,
and `empty_cache` runs after the checkpoint tensors are freed. The compiled input is unchanged (CUDA b3a158ce, tag
738f2613): MEASURED by the v2d builder, and re-checked here by `tests/prove_device_code.py --ref-tree` and by the v2d
packet's own stage 1. v23's sealed files are unchanged (PREREG a78453c2, PINS 83b14be3, MD5SUMS c0b63083); v23 is not
started again.

**The GO (Yannic, 2026-11-13 ~00:30 UTC, AskUserQuestion; ledger `dev/research/T3_TASKS.md` 2026-11-13T00:27:14Z; a
new patch md5, so nothing carries over).**
GO for ONE H200 start for md5 {{NEW}} (stages 2b + 3, and this memory part). It may start only after all of these hold:
- stage 1 of the v2d md5 is recorded as passed, and Sol's review of the sealed v24 job is clean by the new rule (below).
  Neither exists at sealing; `tools/seal_v24.py` reports the stage 1 state;
- the eu-north1 spot price is under $3/GPU-h.

Cap 60 GPU-min. Also: the numerics-only exemption (section 9, as for v16) and v16's 20 stage 3 items.
As for every start, T3 also runs the operator prep (`box/operator/SESSION_DIFF.md`, Preparation); it is not a GO term.
Unchanged design parameter: the stage 2b health cap of 900 s.

**The new review rule (Yannic 2026-11-13, AGENTS.md "Review gates").** A finding on this harness blocks the start only if
it could give a false stage verdict or a wrong evidence verdict, exceed the cost cap, leave a VM running, or touch a
secret. Every other finding is a non-blocking note for the next version. After 2 FIX FIRST rounds on this job, Fable 5.2
decides.

**What changes (1): the re-pin.** All of it is made by `tools/repin_v24.py`, from v23's sealed files and the v2d and v2c
packets' md5-listed files; the seal checks each against that script byte for byte, so a v2d byte change is re-pinned by
rerunning it.
- `patch.diff`: the v2d patch.
- `manifest/tree_m0e.md5`: the v2d packet's `evidence/tree_v2d.md5` (the same 14 files in the same order; three lines
  change against v23's: the hook, admission, packing).
- `box/m0e_score.py` (`EXPECTED_PATCH_MD5`) and `box/stage2b_score.py` (`PATCH_MD5`): {{NEW8}}.
- `tests/fixtures_scorer.py`: X17a is the v2d literal; X17d (new): 75f5bab8 as the run identity is INVALID.
- `tests/fixtures_stage2b.py`: P0's literal; L4c (new): an overlay built from 75f5bab8 fails.
- `tests/image_dryrun.py`: the literal.
- `tests/fixtures_cpu.py`: v2d's file ({{NFIX}} cases); only its usage path changes.
- `tests/prove_device_code.py`: v2d's file (`--ref-tree`); item 10 reads its record from the v2d packet.
- `manifest/proof_dependencies.md5`: v23's list plus what v2d's proof, fixtures and stage 1 read (the v2d packet's
  records and inputs, v2c's patch and tree md5s, the gate library, the L59 record).
- `manifest/v2c_patch.diff` and `manifest/tree_v2c.md5` (new): v2c's patch and tree md5s, for the memory part's
  positive-control arm.
- `tools/run_tests_v24.sh`: the runner (below).

**What changes (2): the budget, for the 60-GPU-min cap.** `stop_plan.py` LAUNCH_WINDOW 3520 -> **1890** and the
launcher's `IMG_PULL` 900 -> **600** s. Every offset after the box hard end is v2's, as before:
- box hard end S+2940; recovery by S+3030; stop attempt 2 by S+3160; the fuse at S+3210; watching ends at S+3450;
- rows a-e: 51.08 / 53.23 / 53.98 / 56.50 / **57.50** GPU-min;
- the session's last local command by S+3,540 = **59.0 GPU-min**, below the 60 cap by 1.0 (the arithmetic ceiling of
  v23's section 7: CONFIRM_END + 90 s).

Why 1890 s is enough (MEASURED: v23's run went from the launch to stage 3's start in 506 s with the image present):
- worst case of section 2a, every step at its cap: 1,480 s with the 600-s pull, so even a launch at S+300 leaves stage
  3's 960 s untouched (`tests/test_stop_plan.py` C3b; with the old 900-s pull it would not hold);
- if section 2a and stage 2b together run past the window, stage 2b's late steps are clipped and fail closed:
  STAGE 2 FAIL, with "not run" findings naming the cause. That is a run that did not complete, not evidence against the
  patch; the rule is v23's, only the window is shorter.

Expected use: about 17 to 20 GPU-min (CLAIMED: v23's 12.53 MEASURED, plus the memory part's fetch of 10.9 GB and three
arms, about 4 to 7 min, inside stage 3's own window).

**What changes (3): the memory part (section 0.M).** Written by hand: `box/mem_probe.py`, `box/mem_report.py`,
`manifest/fetch_plan_mem.json` (made by `tools/make_plan_mem.py`), the launcher's memory section, and these tests:
`tests/fixtures_mem_report.py`, `tests/mutation_mem_report.py`, `tests/test_mem_section.py`, `tests/mem_dryrun_local.py`.
The hand changes to v23's files (`box/run_m0e.sh`, `box/operator/stop_plan.py`, `box/operator/SESSION_DIFF.md`,
`box/operator/SYNC_FILES.txt`, `tests/test_stop_plan.py`, `tests/dryrun_flow.py`) are recorded in
`tools/v23_to_v24.diff`, which the seal checks.

### 0.M The memory part: REPORT ONLY

**It never gates stage 2b or 3.** It runs only inside `s3_run`, after Part B and after `S3_RAN=1`, as
`mem_part || true`, so stage 3's records are complete before it starts. Its result is `60_memory/MEMORY.md` and
`60_memory/memory_report.json`. It never changes the job's exit code: `box/mem_report.py` runs after `verdicts.py`
and only its exit code is recorded (`60_memory/report_exitcode`). Stage 3 cannot show the fix itself, because it
prepares one layer per item and empties the cache between items.

**Time.** It ends by its own `MEM_END` = stage 3's STAGE_END - 180 s, so cleanup and the verdicts keep their reserve.
Every step is clipped to `MEM_END`:
- the fetch: cap 120 s; 10.9 GB needs at least 91 MB/s, against 301.55 MB/s MEASURED in v23's stage 3 fetch;
- the two extra trees: copies capped at 60 s;
- the arms: stock 150 s, v2c 180 s, v2d 180 s, with a TERM inside the container and a KILL outside, 25 s later.

A step left with less than 60 s does not run. v23's stage 3 used 130 s of its 960 (MEASURED: start 00:03:58, Part B end
00:06:08), which leaves about 530 s for this part. A part cut short is INCOMPLETE.

**What runs.**
- **Three arms, each a fresh process** (`box/mem_probe.py`) in the stage 3 container (the judge image), in the order
  stock, v2c, v2d. Each arm's tree is its PYTHONPATH:
  - stock: this job's patched tree with the patch reversed, checked against 297e54fd's file list and every md5, as
    section 2a checks the base;
  - v2c (the positive control): stock + `manifest/v2c_patch.diff`, checked against `manifest/tree_v2c.md5`;
  - v2d: section 2a's tree itself.
  If a tree does not verify, the memory part does not run (`60_memory/not_run`).
- **The same real layers in every arm:** EP8 rank 0 (32 local experts of 256), layers 1-12 in layer order, the twelve
  consecutive NVFP4 experts layers from the first (the tensor map lists 60, layers 1-60: MEASURED). Each is built as the REAL `MuseSpark1xFp4Experts` from the fetched
  checkpoint slices (as stage 3 builds its items). Then every layer's `quant_method.process_weights_after_loading` runs,
  in order, as the server does after `load_model`. The fetch (`manifest/fetch_plan_mem.json`: 108 ranges, 10,871,808,000 B)
  goes to its own scratch and state dir, separate from stage 3's. Twelve is DECISION_fable.md's minimum; all 60 layers
  (54 GB; CLAIMED: several minutes per arm) do not fit stage 3's window inside the 60-GPU-min cap.
- **cuBLAS's workspace is created first in every arm**, with one FP64 matmul before P0, so no arm strands it.
- **Snapshots, RAW readings only.** There is no graph phase.

  | snapshot | when |
  |---|---|
  | P0 | after `empty_cache` |
  | P1 | every layer's checkpoint tensors resident |
  | P2 | after every layer's hook |
  | P2e | after `empty_cache` |

  Each snapshot records `memory_allocated`, `memory_reserved`, `memory_stats()["inactive_split_bytes.all.current"]`,
  the peak counters, `mem_get_info` free and total, and NVML used. The record also holds:
  - each layer's hook seconds (synchronized on both sides) and whether the fast path took it;
  - `torch.__version__` and `PYTORCH_CUDA_ALLOC_CONF`;
  - the md5 of each of the 14 patch-touched files as the process imported them.

**The values** (`box/mem_report.py`; every value derived from the raw snapshots, no derived summary read or re-checked):
- stranded = P2e.reserved - P2e.allocated;
- SGLang's number = P0.free - P2e.free (both after `empty_cache`);
- hook = the median of the per-layer hook seconds.

**Also shown, report only** (Opus's v2d review, N2): each arm's fast / stock / SC6 layer counts, from the raw per-layer
records (SC6 = a fast layer whose kernel defines, `layer.fast_moe.defines`, hold `-DWGS_SC6_SCALES=1`), also for an
arm that is not usable. A non-SC6 fast layer changes both predictions (224 instead of 232 MiB stranded, 0 instead of
-24 MiB); the counts decide nothing beyond the fast-path rule below.

**Usable** (otherwise INCOMPLETE): every arm's record is readable and complete, with no error and no budget stop, and
cuBLAS created first. All three arms prepared the same N consecutive planned and loaded layers, N >= 12. Each arm
imported its own tree's 14 files. The switch is on in v2c and v2d. Every v2c and v2d layer took the fast path, and no
stock layer did: a layer that fell back to stock Marlin would make v2d look like stock and pass line 2 for the wrong
reason.

**The three lines, written down before the run** (DECISION_fable.md section 7):
1. **v2c, the positive control:** stranded within 10 % of (N - 1) x 232 MiB + 99 MiB (2,651 MiB for N = 12). If not, the
   measurement is INCOMPLETE, not a pass.
2. **v2d:** SGLang's number <= stock's + 0.25 GiB, AND stranded <= stock's + 0.25 GiB. Expected: SGLang's number about
   stock's - N x 24 MiB + 157 MiB (about stock's - 131 MiB for N = 12), from the patch's tensor arithmetic.
3. **Load time:** v2d's median hook seconds per layer <= 1.15 x v2c's.

Memory: **INCOMPLETE** if any arm is unusable or line 1 fails; else **PASS** if lines 2 and 3 hold; else **FAIL**.

**What it cannot show.** It measures one EP rank and twelve layers in a probe process, not the server. A PASS supports
the fix's mechanism (with the positive control showing the stranding it removes) and predicts the scored run's
weight-memory figure. It does not replace that figure, which only a scored serving run measures.

**Offline proof (`tools/run_tests_v24.sh`, 53 suites and controls, run from a private copy of the repo paths).** v23's
43, with these changes:
- `fixtures_cpu` at {{NFIX}}/{{NFIX}}; the scorer fixtures at 128 (X17d); the stage 2b fixtures at 117 (L4c); the flow
  dry run at 30 (S1m: `mem_part` called once, in `s3_run`, after `S3_RAN=1`, as `mem_part || true`; its section has no
  stage 3 command but its own fetch, and no exit);
- `v2_stage1`: the v2d packet's own `tools/run_tests_v2d.sh`, from its own private copy, must report
  `STAGE1_SUITES PASS ({{V2N}} of {{V2N}})` (its own count, read from it by the re-pin). Two of its suites run on
  this PC's GPU (M4 on v2d and on v2c), two in the judge image (the CPU companion, 72 cases, on v2d and on v2c:
  Sol's v2d FIX FIRST of 2026-11-13);
- `make_tree_v2c`: the v2c tree from `manifest/v2c_patch.diff`, checked against `manifest/tree_v2c.md5`;
- four fail-first controls: v23's scorers refuse the v2d identity (X17a, P0), v23's tree md5s refuse the v2d tree, and
  v24's refuse the v2c tree. The same runs show X17d / L4c failing on v23: v23 accepts 75f5bab8, v24 refuses it;
- the memory part's suites:
  - `mem_plan_regenerates`: the fetch plan equals its generator's output;
  - `fixtures_mem_report`: the three lines at both sides of each bound, every unusable record, the CLI;
  - `mutation_mem_report`: field-by-field mutations of clean records; 0 false PASS, 0 crashes;
  - `test_mem_section`: the launcher's memory section under stubs, including its final_verdicts lines. Every failure
    path returns and the caller goes on; MEM_END holds; the job's exit code is verdicts.py's whatever the report does;
  - `mem_dryrun_local`: `box/mem_probe.py`'s real code on this PC's GPU, one fresh process per arm, on the three real
    trees, with a stand-in layer (sm_120: plumbing, not the fast path); the report runs on its records.
