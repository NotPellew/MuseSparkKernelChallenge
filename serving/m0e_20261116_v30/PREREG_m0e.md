# PRE-REGISTRATION: M0e v30 box job, v29 plus the fix of Sol's v29 B1 (Q-S1 on the rule shapes only), on the v2f patch 8c6df265 on SGLang 297e54fd (made by tools/repin_v30.py from this template; NOT RUN)

## 0. v30: what changes against v29 (this section governs; v29's pre-registration below governs everything else)

**Why v30.**
- Sol's light QA of v29 (PREREG 8b207d72, PINS 7f8fe58a, MD5SUMS 138c89d6; `serving/m0e_20261116_v29/REVIEW_v29_sol.md`) is
  FIX FIRST with one BLOCKING finding, B1, a false SPEED STOP.
- Q-S1's launch check pooled every timing shape, report-only ones included.
- **MEASURED** through v29's sealed scorer CLI: if one U cell's H launches a decode-once kernel at the report-only shape
  4,096 or 12,288, the result is EXTENSION PASS / SPEED STOP. Q-STOP holds only "Q-S1 launches", with no INVALID or
  INCOMPLETE finding. A report-only anomaly could therefore trigger v2f's STOP.
- v30 is v29 plus that fix. v29 stays sealed and unused.

### 0.F The fix (`box/v2e_score.py`, speed)

- **Q-S1 (the launch part and the ratio) reads the rule shapes only, 8,192 and 16,384, as v29's section 0.Q states.** A U
  cell at a rule shape whose H launches a decode-once kernel is Q-S1's STOP, as before.
- **At a report-only shape the path rule applies instead.** A U cell whose H does not take its one-pass path (it decodes,
  or its launches or hot list are wrong) makes SPEED **INVALID**, not STOP.
- Every other rule is v29's.
- **Fixtures, fail-first** (`tests/fixtures_v2e_score.py`, Sol's reproducer):
  - RS1 (4,096) and RS2 (12,288) read SPEED INVALID on v30 and SPEED STOP on v29; the runner's control
    `ff_v29_report_shape_stop` checks the latter.
  - RS3 keeps the rule-shape STOP at 8,192, alongside QS1c at 16,384.
- **Sol's note N1, a one-liner:** the report (`V2E.md`) lists the per-block A/A medians (G / G2). The gate still reads the
  pooled median, as v29 pre-registers; the per-block values are for reading the run.
- Notes N2 and N3 need no change.

**Unchanged from v29:**
- the patch (v2f **8c6df265b37694a37d33a1cb352248d0**; STAGE 1 PASS recorded in `serving/m0e_v2f_20261115/STAGES.log`);
- the harness repairs H1-H8, the clock rule, every Q-rule and its bounds;
- the items, the stages and their caps (`EXT_JIT=480`, `EXT_JIT_FORCED=480`, `EXT_JIT_FAST=300`);
- the memory part, the stop plan and every operator file;
- **Cap: 60 GPU-min** and the worst case of **59.0 GPU-min**.

**The GO: none in this packet.** T3 reports that the start runs under Yannic's existing GO for v2f, after Sol's re-check of
this seal. A further BLOCKING finding in that re-check goes to Fable 5.2 (AGENTS.md "Review gates", T3's ruling).

**Local tests on this PC follow Yannic's CPU rule** (2026-11-14):
- everything pinned to CPUs 6,7,14,15 with `taskset`, `nice -n 19` and `ionice -c 3`;
- every container with `--cpuset-cpus=6,7,14,15 --cpu-shares=2`;
- one heavy job at a time.

---

## v29's pre-registration (kept as written; section 0 above supersedes it where they differ)

# PRE-REGISTRATION: M0e v29 box job, v28 re-pinned to the v2f patch 8c6df265 on SGLang 297e54fd, with the stop-rule harness repairs and v2f's H200 rules (made by tools/repin_v29.py from this template; NOT RUN)

## 0. v29: what changes against v28 (this section governs; v28's pre-registration below governs everything else)

**Why v29.**
- v28 (PREREG f15b42ac, PINS b81c8bd6, MD5SUMS f2d98b1b) ran on the H200 on 2026-11-16 (25.3 GPU-min;
  `h200/results/m0e_20261116T090449Z/raw_results`).
  - Its verdicts: STAGE 2 PASS, Part B PASS, the extension FAIL only on N3 `ybuf_skip` at 16,384 tokens (16 of 16
    cases), and SPEED INVALID (the 700 W software power cap).
  - The cause is class (a), the harness (`serving/m0e_20261116_v28/ANALYSIS_n3_ybuf_skip.md`): the plant skipped a copy,
    and the rows it skipped already held the previous call's identical values.
- Fable's stop-rule call (`serving/m0e_v2e_20261114/DECISION_fable_stoprule.md`, md5 fb6caef2132abd1df9171cff24b208b3)
  names the harness repairs H1-H8, the clock rule of its section 6.3 and the `L / H` report row of its section 5.
- v29 carries them, on the frozen v2f patch, with the H200 rules of v2f's design call
  (`serving/m0e_v2f_20261115/DECISION_fable.md`, md5 ffdc817865a661f1c831e920ac874f07, sections 4.2-4.5).
- v28 stays sealed and unused, and v28 is not re-scored.

### 0.P The patch

- **v2f 8c6df265b37694a37d33a1cb352248d0**, 209,676 B, 19 files (5 base files modified, 14 new). The packet is
  `serving/m0e_v2f_20261115`, its MD5SUMS md5 424c919ea15d20de19a9872a512b1f30.
- Its stage 1: 27 of 27 suites and the fixtures 117 of 117 (`evidence/stage1/`), re-run here as the suite
  `v2_stage1`.
- T3 records STAGE 1 in that packet's `STAGES.log` after its two reviews. If a review changes a byte, v29 is re-pinned as a
  new version.
- **What `tools/repin_v29.py` computes from v28's sealed files and the v2f packet's md5-listed ones:**
  - `patch.diff` and `manifest/tree_m0e.md5`;
  - the run identity in both scorers, plus a fixture each refusing v2e's eaeb7407 (X17f, L4e);
  - the base files' 297e54fd md5s;
  - `fixtures_cpu.py` and `prove_device_code.py`, both from the v2f packet;
  - the proof dependencies;
  - the runner `tools/run_tests_v29.sh`.
- Everything else is written by hand and recorded in `tools/v28_to_v29.diff`.

### 0.H The harness repairs (Fable's stop-rule call, section 6)

- **H1. A plant writes wrong content.** v2e's `ybuf_skip` becomes **`ybuf_zero`**: on the second launch of the pass it
  writes zeros into `y[a:b]` instead of the copy. v2f's four Q-N3 plants already write content:
  - `wscratch`: another expert decoded into the scratch slot;
  - `pos_hot`: the hot positions shifted by one;
  - `gs2_gate_up`: gate/up's GEMM given the down projection's global scales;
  - `kshuffle`: one 64 x 256 block of the decoded gate/up weights left in bank order instead of the GEMM's K order.
- **H2. A plant records its effect where it acts.** Each plant records `changed` (the rows, `pos` entries or slot rows whose
  value after the plant differs from the clean value) and `calls` (how often it acted).
  - For `ybuf_zero`: the rows of the launch's `ybuf` that are not all zero.
  - For `gs2_gate_up`: the rows of the tiles whose two scales differ.
- **H3.** The probe compares every defect output with the clean output of the same arm and case, bit for bit:
  - v2e's plants against clean G (`vsG`), with d taken against L (`vsL`);
  - v2f's plants against clean H (`vsH`), with d taken against G (`vsG`).
- **H4. Three outcomes per plant and case**, with the minimum **64** for every plant:
  - CAUGHT: d at or above the bound. v2e's plants on G need `d(G_def, L) >= 25 x d(L, M)`; v2f's on H need
    `d(H_def, G) >= 25 x d(G, M)`.
  - NOT CAUGHT (FAIL): `changed >= 64`, the outputs differ, and d is below the bound.
  - **NO EFFECT (INVALID):** `changed < 64`, `calls` 0, the defect output bit-identical to the clean one, or a field
    missing. It names the harness, not the patch, and it is never a pass.
  - The margin of every plant and case is reported.
- **H5. Fixtures, fail-first.**
  - v28's 16 real `ybuf_skip` cases (`tests/v28_ybuf_cases.json`, copied by script from v28's `stage_num.json`) read NO
    EFFECT on v29's scorer.
  - On v28's sealed scorer, v28's own records read EXTENSION FAIL with exactly those 16 findings (the runner's control
    `ff_v28_noop_plant`).
  - A record without its effect fields reads INVALID.
  - The mutation test mutates `changed`, `calls` and the bit compare.
- **H6. Scope.**
  - v2e's three plants run on arm G at 8,192 and 16,384 on U and S. This is the first valid `ybuf` test at 16,384 for the
    regrouped pass.
  - v2f's four run on arm H on S and Z, where the hot path runs.
- **H7.** K1 alternates two inputs per arm and shape, each compared with its own synced reference. Two inputs that give
  identical references read INVALID: the alternation would test nothing.
- **H8.** Every clean call that a rule compares (L, G, H, D in Q-N1, Q-N2, Q-N3, Q-N6) follows one call on another input
  of the same shape (x, ids and tw rotated by one row). Reused scratch then holds another input's data: `y`, and v2f's
  `wbuf13`, `wbuf2` and `abuf`.

### 0.C Speed under the power cap (Fable's stop-rule call, section 6.3)

- **No clock lock in the gating path.** Each timing block gets one clock state from its own P4 log
  (`dev/research/timing_table/tools/p4_validity.py` parses it):
  - **FLAT**: p4_validity's gate passes. Ratios and times are valid.
  - **COMMON THROTTLE**: three conditions hold. The only slowdown bit is `sw_power_cap` (0x4); the memory clock is
    constant; and the mean busy SM clock is at least 90 % of the maximum busy SM clock. Then ratios are valid, if for every
    rule cell the A/A median G / G2 lies in 0.98-1.02 and the three blocks' ratios lie within 2 % of their median. Times
    are report only, labelled with the mean busy clock.
  - **Anything else is INVALID.**
- **The statistic** is the median of the per-rep paired ratios over the three blocks: arms next to each other in one rep,
  7 reps per block.
- **Blocks:** the five arms L, G, H, G2, D, each in three positions: `L,G,H,G2,D`, `H,G2,D,L,G` and `D,L,G,H,G2`.
- **The clock deficit** is `1 - mean busy SM clock / maximum busy SM clock`, the largest over the throttled blocks.
  - Under COMMON THROTTLE a GO stands.
  - A STOP condition that misses its threshold by less than the deficit counts as BETWEEN, not STOP.
  - If stage 3 passed, BETWEEN goes to T3, who queues the check without waiting for Yannic (Fable 6.3; it replaces the
    last row of v2f's 4.3 table).
  - The optional 1,410 MHz block is not built: it is new code in a job with one start.

### 0.Q v2f's rules as this scorer applies them (`box/v2e_score.py`; DECISION_fable.md of v2f, 4.3-4.5)

**Items and inputs.**
- Items: L59.r0 (the K / B item, also nsys), L59.r2, L6.r3, L38.r1 (`manifest/items_ext.json`).
- Shapes 8,192 and 16,384 for every rule; 4,096 and 12,288 are report only.
- Routing sets:
  - U: uniform;
  - S: the board's skewed counts;
  - Z: uniform plus one local expert at exactly 2,048 routes;
  - A: all-local (K2 and M1);
  - R: the real router (report only).
- Arms:
  - L: v2d's chunk loop;
  - G: regrouping alone, `min_routes` never;
  - H: the patch's default;
  - D: `min_routes` = 1;
  - G2: G again, the A/A arm;
  - M: stock Marlin.

**Speed rules (SPEED never changes an exit code):**

| rule | condition |
|---|---|
| Q-S0 | `L / G >= 1.60` on U and `>= 1.25` on S at 16,384. **It gates:** v2e's own speed has no verdict (v28: INVALID) |
| Q-S1 | on U at 8,192 and 16,384, H launches no decode or GEMM kernel, and `abs(H / G - 1) <= 0.03` |
| Q-S2 | on S, `G / H >= 1.15` at 16,384 and `>= 1.05` at 8,192 |
| Q-S3 | on Z at 16,384, `H <= 1.03 x G` |
| Q-STOP | `G / H < 1.05` on S at 16,384, or Q-S1 fails, or Q-S3 fails (under COMMON THROTTLE a miss below the deficit is BETWEEN) |
| GO | Q-S0, Q-S1, Q-S2 and Q-S3 all hold; BETWEEN otherwise |

- Precedence: INCOMPLETE > INVALID > STOP > GO > BETWEEN.
- **Paths (INVALID if wrong), in every timing cell and numerics case:**
  - L is v2d's chunk loop: its launches, and no regroup plan.
  - G, G2, H and D each take their one-pass path:
    - the decode-once kernels run for exactly the local experts with at least `min_routes` routes (G and G2: none; H:
      2,048, v2f's `DECODE_ONCE_MIN_ROUTES`; D: 1);
    - the cold plan regroups every other route in one pass, launched in 384-row steps.
  - These rules were checked against the real v2f planning code in the local dry run's records: every case and cell
    matched.
  - On U, H launching a decode-once kernel is Q-S1's STOP, not a path error.
  - K2 (set A splits): G regroups alone in one consistent split plan, and so does H's cold plan. Whether H decodes in a
    split pass is report only.
  - Every breakable graph is 2 segments around 1 break (integer counts).

**Report rows (no verdict):**
- **`L / H` on S at 8,192 and 16,384**: v2f against v2d's loop on a hot rank. Below 1.00, v2f is slower than v2d at that
  size, and the report and the PR text say so.
- `D / G` on U.
- M at every shape.
- The crossover: eager G against `min_routes = n` on Z with one expert at exactly n routes, for n = 512, 1,024, 2,048
  and 4,096.
- The nsys pass: L, G, H and D, with NVTX ranges for plan, copy, finalize, decode, gate_up and down. It gives the decode
  time per expert, the GEMM rate and the per-operation table.

**Numerics rules (part of stage 3; on S and Z at both rule shapes, and on U where named):**

| rule | condition |
|---|---|
| Q-N0 | `decode_experts` of all 32 local experts of every item equals the checkpoint dequant bit for bit, gate/up and down |
| Q-N1 | `d(H, M) <= 1.25 x d(G, M)` and `rowmax(H, M) <= 1.5 x rowmax(G, M)` |
| Q-N2 | `d(H, G) <= 2.5 x d(G, M)`; the same for D on U |
| Q-N3 | v2f's four plants, `d(H_def, G) >= 25 x d(G, M)`, under H4 |
| Q-N4 | no nonfinite value; tokens without a local route exactly +0 (every arm but L) |
| Q-N5 | `check_decode` returns `decode:exact`; `decode_once_statistic` and the regroup statistic at most half their bounds; both failure lists empty |
| Q-N6 | v2e's N1 and N2 for G on U at 16,384: **report only** (v2e's own N1 / N2 have a verdict: PASS in v28) |
| v2e's N3 | its three plants on G, under H4: **gating** (H6) |

- `check_decode` runs on the item's checkpoint tensors from the fetch: the loaded layer no longer holds them, because
  admission repacks and frees them.

**Graph, soak and memory:**
- **B1 and B2** as in v28, with H on S at 8,192 and 16,384.
- **K1:** 2,000 queued calls at 8,192 and 300 at 16,384, for H on S and for G on U, each under H7.
- **K2:** set A at 16,384 completes through the split (at least two plan passes) within Q-N2. Whether H decodes on A is
  report only: the split can halve an expert's counts below 2,048 (v2f's R8).
- **M1:** the `max_memory_allocated` growth of one call at 16,384 is at most **900 MB on S and A** and **450 MB on U**.
  - The window is v28's: `out` is allocated before the peak reset.
  - v2f's REPORT measured S 760.7, U 405.6 and A 307.0 MB, against an analytic bound of 810.7 MB (891.8 MB with 10 %).
  - v28's real kernel measured U 405.5 MB through the same window.
- **No false fallback:** every item's real layer is admitted on the fast path.
- A failed numerics, graph or memory rule is a stage 3 FAIL for this md5 and goes to Yannic as written.

### 0.B Budget and cap

- **Cap: 60 GPU-min**, with v28's stop plan, deadlines and stage windows unchanged. The worst case stays **59.0 GPU-min**.
- **Fable's cap 50 (v2f's DECISION_fable.md 4) is replaced by 60** (Yannic, 2026-11-16, via T3: "Keep cap 60").
  - Why: v28's stop plan, its windows and the 59.0 GPU-min worst case were sealed and reviewed at 60.
  - A cap of 50 would mean new operator code (a new stop plan, deadlines and windows) in a job that has one start.
  - Expected use is about 25-30 GPU-min (CLAIMED: v28's 25.3 MEASURED, plus jit_fast and the larger num and timing
    stages).
- **The extension's window is v28's:** EXT_END = stage 3's STAGE_END - 180, 1,064 s in v28's run. v28 used 624 s
  (MEASURED, from its records' timestamps):

  | stage | v28 (s) |
  |---|---|
  | fetch and stock tree | about 19 |
  | jit | 271 |
  | jit_forced | 13 |
  | stock | 64 |
  | num | 53 |
  | timing, per block | 60 |
  | nsys | 22 |

- **Expected for v29 (CLAIMED):** about 19 + 271 + 13 + 60 (jit_fast) + 70 + 150 (num: 4 items, 6 cases each, the plants,
  K1 and K2) + 3 x 100 + 60, about 943 s.
  - Should a stage run long, the later stages are clipped or skipped. That makes SPEED or the extension INCOMPLETE, never
    a verdict.
- **The new stage `jit_fast`** (the patched tree, `--kind fast`, report only) runs after `jit_forced` under its own cap
  **`EXT_JIT_FAST=300`**.
  - It builds the fast layer, which compiles v2f's Triton decoder and GEMMs at admission, then forwards H on S at both rule
    shapes and D on U at 8,192.
  - Every extension stage shares `TRITON_CACHE_DIR=/tmp/v2e_triton`, as v28's `SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit`.
  - Locally the stage took 18.1 s, its hook 5.4 s.
  - Every other cap is v28's: `EXT_JIT=480`, `EXT_JIT_FORCED=480`, stock 240, num 300, each timing block 200, nsys 180.

### 0.D Decisions made while building

1. **The dry run before the freeze** ran on the v2f tree built from 8c6df265, the stand-in for frozen v2f: v2e lacks the H
   and D arms. v2f froze at the same md5, and the runner's `v2e_dryrun_local` runs on the frozen bytes.
2. **No S3.** v28's dispatch rule is not one of v2f's rules, so in v29 speed reads no per-item num record.
   - v28's SOLD4-SOLD7 rows (an item's num layer record and its digests) leave SPEED GO here (fixtures V9-V12), while the
     extension still reads FAIL or INCOMPLETE.
   - E-D's invariant holds: `reads_num` and the extension's rules are num's only per-item readers, and both use the layer's
     fast flag.
3. **Two controls dropped.** v27's and v28's runner controls on v26's and v27's extension scorers (SOL1-SOL7, SOLD4 /
   SOLD5) are not carried.
   - Their fixtures belong to the v28 record layout, and their cases are V1-V12 of v29's fixtures.
   - Their fail-first evidence is v27's and v28's sealed runs.
4. **v2f's 4.1 harness items are not built:** "the stock stage records each finished case, with a rate-based budget"
   and "later stages fail per case".
   - v28's warm-up repair measured the stock stage at 64 s of its 240 s on the H200.
   - A missing stock case gives INCOMPLETE, never a false verdict, so under the 2026-11-13 review-gate rule they do not
     block a start.

**Unchanged from v28:**
- stage 2b, Part B and its 20 held-out items, the memory part (E1 / E2), the stop plan and every operator file;
- B2's 2^-10 bound, v28's jit warm-up;
- the docker image and its pins.

**The GO: none in this packet.** T3 reports that the start runs under Yannic's existing GO for v2f, after Sol's QA of
this seal. Under the 2026-11-13 review gates, only a finding that could give a false verdict, exceed the cap, leave a VM
running or touch a secret blocks the start.

**Local tests on this PC follow Yannic's CPU rule** (2026-11-14):
- everything pinned to CPUs 6,7,14,15 with `taskset`, `nice -n 19` and `ionice -c 3`;
- every container with `--cpuset-cpus=6,7,14,15 --cpu-shares=2`;
- one heavy job at a time.

---

## v28's pre-registration (kept as written; section 0 above supersedes it where they differ)

# PRE-REGISTRATION: M0e v28 box job, v27 plus the stock-path JIT warm-up and the E-D fix, on the v2e patch eaeb7407 on SGLang 297e54fd (made by tools/repin_v28.py from this template; NOT RUN)

## 0. v28: what changes against v27 (this section governs; v27's pre-registration below governs everything else)

**Why v28.** v27 (PREREG e0b2cd08, PINS 7647a186, MD5SUMS 65db7d58) ran on the H200 on 2026-11-14, 23:00:36-23:20:50 UTC
(the third start; 20.2 GPU-min; `h200/results/m0e_20261114T203045Z/raw_results`, operator report
`h200/results/m0e_ops_20261114T203045Z/ATTEMPT3_REPORT.md`): STAGE 2 PASS, Part B PASS, the memory part PASS, and the
extension INCOMPLETE. Its stock stage hit its 240-s cap (exit 124), so every later extension process failed on the stock
stage's missing outputs; SPEED INCOMPLETE; job exit 3. v28 repairs exactly that; v27 stays sealed and unused.

**The cause (MEASURED).**
- The stock record holds only the inputs written in its first 2.35 s: not one of the eight items finished. The stage
  wrote T = 753's U routes (the timing blocks found them) and stalled in the first stock forward.
- NVML (`raw_results/nvml_memory.csv`): from about 23:13:30 to the kill at 23:17:16 the GPU held a flat 3,007 MiB at 0 %
  utilisation, for about 226 s: CPU work, not GPU work.
- The stock path builds `sglang.kernels.jit`'s Marlin MoE GEMM (`moe_wna16_marlin`, nvcc, `load_jit`) on its first call.
  On this PC (pinned to CPUs 6,7,14,15) v28's jit stage recorded exactly one build, `moe_wna16_marlin(bf16, is_ep=true,
  no bias, ...)`, 87.4 s for sm_120, and the stock stage then took 25.7 s for both dry-run items (v27's dry run: 125-147 s).
  The stock hook is not the cost: 0.014 s per layer on the H200 (v27's memory part, stock arm).
- The cache works across processes in one container: stage 2b's first stock server spent 255.9 s in its first CUDA-graph
  shape (the JIT builds), and the next server in the same container 0.9 s.

**How long the build takes on the H200 (MEASURED inputs, derived estimate).** The patch's WGS module is the same kind of
single-unit nvcc build, and both sides have timed it: the H200's warm-up built
`sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_wgs_sc6_scales1_sm90a` in 55.7 s (60.0 and 62.7 s in earlier runs), and this
PC, pinned, built the same module for sm_90a in 25.8 and 25.2 s. So the H200 VM compiles 2.18-2.46 times slower. This PC
built `moe_wna16_marlin` for sm_90a (`override_jit_cuda_arch(9, 0)`, empty cache) in 108.5 and 104.3 s
(`dev/research/v28_stock_jit_20261116/measure_compile.py`). **Estimate for the H200: 227-267 s**, consistent with the
run's own lower bound (still building after 226 s).

### 0.R The repair (`box/run_m0e.sh` section 4x, `box/v2e_probe.py` stage `jit`)

- **Two report-only stages run before the stock stage**, each a fresh probe process in the stage 3 container under its own
  cap:
  - `jit` (the stock tree, `--kind stock`): the K / B item's real layer (L59.r0, from the extension's fetch), forwarded
    with U routes at the smallest shape and with the real router's routes at the smallest and largest shapes (the stock
    stage's paths);
  - `jit_forced` (the patched tree, `--kind forced`): the same item forced to stock (num's B2 path), forwarded at B2's
    first shape.
- Every `load_jit` call is recorded with its arguments and seconds. No verdict reads these records. If they fail, the
  stock stage builds under its own cap as in v27, so no verdict can pass that would otherwise fail.
- **One JIT cache for every extension stage**: the launcher sets `SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit` for each `docker exec`
  of the extension. `/tmp` persists across them (MEASURED in v27's run: the timing blocks read the stock stage's files
  there). The build key is the sources' content and the environment, not the tree's path. MEASURED locally:
  `jit_forced` loaded the stock tree's build in 0.0 s, and num, whose B2 built again in v27's dry run, took 30.1 s, not
  130 s.
- **Caps:** `EXT_JIT=480` (1.8 x the estimate's upper end, 2.1 x the run's lower bound) and `EXT_JIT_FORCED=480` (a cache
  hit takes about 15 s; the cap covers a full build should the cache ever miss, so that num would not build in its own
  300 s). Every other cap is v27's: the stock stage keeps 240 s for its own work (25.7 s locally after the warm-up).
- **The budget is v27's.** The stop plan, the deadlines, the stage windows, **Cap: 60 GPU-min** and the worst case of
  **59.0 GPU-min** are unchanged: every extension step is still clipped to EXT_END (stage 3's STAGE_END - 180), and a
  step left with less than 60 s is skipped.
  - In v27's run, the extension's window was 1,064 s (Part B and the warm-up took 136 s) and the fetch with the stock
    tree took 19 s.
  - Expected use on the H200 (CLAIMED): about 19 + 300 (jit) + 20 (jit_forced) + 50 (stock) + 150 (num) + 3 x 100 (timing)
    + 50 (nsys), about 890 s, within the window. Should the jit stage run near its cap, the timing blocks or nsys are cut,
    which makes SPEED INCOMPLETE, never a verdict. Stage 3's extension rules need only the stages up to num.
- Expected use of the whole job: about 25 to 30 GPU-min (CLAIMED: v27's 20.2 MEASURED, plus the extension's stages, which
  now run).

### 0.E The E-D fix (Fable's v27 design call, `serving/m0e_20261114_v27/DECISION_fable_v27.md` section 8)

- **One precondition per item, shared by every reader of its records:** S3 (`dispatch_rule`) accepts an item's dispatch
  records only if num's layer record for it says fast. That is the condition under which `reads_num` requires the item's
  digests, so the read set and S3 cannot disagree about an item. The erratum E-D of v27 (`DECISIONS.log.t3`) is
  therefore a rule of the sealed scorer here.
- Sol's five rows (`REVIEW_v27_sol.md` B1) are fixtures SOLD1-SOLD5; SOLD6 is the same for the K / B item, SOLD7 for a
  missing item record. Rows 4 and 5 read SPEED GO on v27's scorer and SPEED INCOMPLETE on v28's (the runner's fail-first
  control `ff_v27_v2e_score_sold_controls`).
- The mutation catalogue gains pair mutants for this coupling: every item's layer flag set false, its layer record
  removed, or its whole num record removed, each together with all its digests (24 in all). None keeps EXTENSION PASS or
  SPEED GO; on v27's scorer 16 of them read SPEED GO.
- No further invariant is added.

**Unchanged from v27:** the patch (v2e **eaeb74070b41fcbaa84061d684799290**; its STAGE 1 PASS is recorded in `serving/m0e_v2e_20261114/STAGES.log`),
M1's bounds (446,595,635 and 335,880,934 B), B2's 2^-10, the items, the stages' rules, the memory part (E1 / E2) and
every operator file.

**The GO: none in this packet.** T3 reports Yannic's conditional GO for one start once v28 is sealed and Sol's light QA is
clean; T3 records it and asks him again if the QA is not clean. Per T3's ruling, a further
BLOCKING finding after Sol's re-check goes to Fable 5.2 (AGENTS.md "Review gates").

**Local tests on this PC follow Yannic's CPU rule** (2026-11-14): pinned to CPUs 6,7,14,15 (`taskset`, `nice -n 19`,
`ionice -c 3`; every container with `--cpuset-cpus=6,7,14,15 --cpu-shares=2`), one heavy job at a time.

---

## v27's pre-registration (kept as written; section 0 above supersedes it where they differ)

# PRE-REGISTRATION: M0e v27 box job, v26 plus the fixes of Sol's v26 QA (B1-B4), on the v2e patch eaeb7407 on SGLang 297e54fd (made by tools/repin_v27.py from this template; NOT RUN)

## 0. v27: what changes against v26 (this section governs; v26's pre-registration below governs everything else)

**Why v27.** Sol's QA of the sealed v26 job is FIX FIRST with four BLOCKING findings, each with a reproducer and a minimal
fix: `serving/m0e_20261114_v26/REVIEW_v26_sol.md` (md5 8ed18d3a). B1-B3 are in the extension's scorer; B4 is the memory
report's E1 / E2, which Fable 5.2 required for "a later box job (for example for a v2e patch)"
(`dev/research/memory_gap_v2c_20261113/DECISION_v25_fable.md` section 7, md5 9a127e60). v26 (PREREG fa6d7eb6, PINS
917dba17, MD5SUMS e4dbc3c3) is not used and stays sealed; its operator prep `h200/results/m0e_ops_20261114T153245Z` is not
used either. T3's ruling (2026-11-14): this is round 1 for the extension's code, so it came back to the builder; a further
BLOCKING finding after Sol's re-check goes to Fable 5.2 (AGENTS.md "Review gates").

**Unchanged from v26:** the patch (v2e **eaeb74070b41fcbaa84061d684799290**, frozen by T3 2026-11-14 13:40 UTC; its STAGE 1 PASS is recorded in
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

---

## v26's pre-registration (kept as written; section 0 above supersedes it where they differ)

# PRE-REGISTRATION: M0e v26 box job, stage 2b (tiny model), stage 3 (real weights) with its v2e extension, then the report-only memory part, on the v2e patch eaeb7407 on SGLang 297e54fd (made by tools/repin_v26.py from this template; NOT RUN)

## 0. v26: what changes against v25 (this section governs; v25's pre-registration below governs everything else)

**Why v26.** v25's job ran CLEAN on the H200 on 2026-11-13, 06:08:51-06:23:00 UTC (14.667 GPU-min, MEASURED by the
operator): STAGE 2 PASS, STAGE 3 PASS and the memory part PASS for v2d 11cb23e8 (`h200/results/m0e_20261113T051840Z/`).
v2e is v2d plus the large-call path of `serving/m0e_v2e_20261114/DECISION_fable.md` (Fable 5.2, md5 5c73b1e5): for calls
of at least 8,192 tokens, the routes are regrouped by expert in front of the unchanged WGS kernel, as an eager node of
SGLang's breakable prefill graph. This job is DECISION section 4: the one H200 start for v2e. v25's sealed files are
unchanged (PREREG 251a51ec, PINS b7c3c603, MD5SUMS 4fddb513).

**The patch.** `serving/m0e_v2e_20261114/patch.diff`, md5 **eaeb74070b41fcbaa84061d684799290**, 180,364 B, 17 files (5 modified base
files, 12 new), from the v2e packet (its MD5SUMS md5 begins 4d083708; the full md5 is in
`manifest/proof_dependencies.md5`). The compiled CUDA is v2d's (sha256 b3a158ce, tag 738f2613): MEASURED by the v2e
builder, re-checked here by `tests/prove_device_code.py --ref-tree` and by the v2e packet's own stage 1.
**Frozen** by T3 on 2026-11-14 13:40 UTC (packet MD5SUMS 4d083708). Its stage-1 evidence is `evidence/stage1/` (23 of 23
suites, 34 of 34 negative controls caught; MEASURED by the v2e builder). T3 records STAGE 1 after the two byte reviews
(Sol and Opus), which run in parallel with this seal; if either forces a byte change, v26 is re-pinned as a new version
and this job does not run.

**The GO: none yet.** Yannic gave the GO for the v2e round on 2026-11-13 23:42 UTC (ledger `dev/research/T3_TASKS.md`):
"v2d + large-M prefill MoE path + fast-layer summary log line; ... H200 start for stages 2b+3 is a separate later GO".
T3 asks Yannic for that GO once this job is sealed and Sol's QA has passed it. Until then this job does not start.
The QA rule (Yannic 2026-11-13, AGENTS.md "Review gates"): a harness finding blocks the start only if it could give a
false stage or evidence verdict, exceed the cost cap, leave a VM running, or touch a secret. After 2 FIX FIRST rounds
on this job, Fable 5.2 decides.

**Cap: 60 GPU-min** (T3, 2026-11-14 ~12:00 UTC: Fable's 45 does not fit the extension's window; the cap must be at most
60). `stop_plan.py`: stage 3's own window S3_WINDOW 960 -> **1,500 s**, LAUNCH_WINDOW 1,890 -> **1,350 s**, so
BOX_HARD_END = 90 + 1,350 + 1,500 = 2,940 s is v24's. Every deadline and every bound is v24's:
- recovery by S+3,030; the fuse at S+3,210; watching ends at S+3,450;
- rows a-e: 51.08 / 53.23 / 53.98 / 56.50 / 57.50 GPU-min;
- the session's last local command by S+3,540 = **59.0 GPU-min**, below the cap.

The launcher's image pull cap drops from 600 to **120 s**: the judge image must already be on the VM (it was in v23's
and v25's runs: `00_image/pull.txt` "present", MEASURED). **If it is missing,** the bounded pull fails and the launcher
exits 2 in section 2a, before any GPU work. That is **a lost start, not a verdict**: no stage verdict is written, and the
start does not count as evidence for or against the patch. With the 120-s pull, section 2a's worst case (every step at
its cap) still leaves stage 3's window untouched for a launch at S+300 (`tests/test_stop_plan.py` C3b).
Expected use: about 22 to 28 GPU-min (CLAIMED: v25's 14.67 MEASURED, plus the extension, estimated at 7 to 12 min).

**What changes (1): the re-pin**, made by `tools/repin_v26.py` from v25's files and the v2e packet's md5-listed files (the
seal checks each byte for byte):
- `patch.diff`; `manifest/tree_m0e.md5` (the v2e packet's `evidence/tree_v2e.md5`: 17 paths, v25's 14 among them);
- `box/m0e_score.py` (`EXPECTED_PATCH_MD5`) and `box/stage2b_score.py` (`PATCH_MD5`): eaeb7407;
- `box/stage2b_score.py` `BASE_MODIFIED`: the 297e54fd md5s of all 5 modified base files, read from
  `manifest/base_297e54fd.md5` (v25 listed v2d's 3; v2e also modifies `srt/models/muse_spark.py` and
  `srt/managers/scheduler.py`; without them the package proof would call those two "new files in the image");
- `tests/fixtures_scorer.py` (X17a the v2e literal; X17e new: 11cb23e8 as the run identity is INVALID),
  `tests/fixtures_stage2b.py` (P0; L4d new: an overlay built from 11cb23e8 fails), `tests/image_dryrun.py`;
- `tests/fixtures_cpu.py` (117 cases) and `tests/prove_device_code.py`: the v2e packet's files, usage path only
  (item 10's record read from that packet);
- `manifest/proof_dependencies.md5`; `tools/run_tests_v26.sh`; this section.

**Stage 2b: v25's rules, unchanged.** The tiny server's `[fast-moe]` lines stay exactly v25's two forms (the two
per-layer refusals by `_check_ep` and the per-rank ledger line). v2e's one new line, the startup summary
(`admission.SUMMARY_FORMAT`), is **not logged on the tiny model**: the model's `log_startup_summary` returns before
logging when no experts layer is eligible (`patch.diff`, `MuseSparkTextForCausalLM.log_startup_summary`), and
`_fast_moe_eligible` is false on the tiny model (32 global experts at EP1; it needs at least 64), as stage 2b's "STAGES 3"
rule already states. So the scorer's rule "any other `[fast-moe]` line fails" stays, and that line would fail it too
(DECISIONS.log.t3: stricter than the agreed default of accepting it, because it cannot legitimately appear). The
package proof checks 17 paths (re-pin above). The tiny model does not exercise the node (DECISION F10).
For the record (the frozen packet's REPORT.md section 3): the summary line's literal is `"[fast-moe] %d experts layers:
%d fast, %d stock Marlin (reasons: %s); calls of %d tokens or more regroup routes by expert: %s"`, and the first fast
layer's per-layer line gains a `regroup:<stat>` token. No scorer of this job pins a fast layer's line: stage 2b pins
only the stock refusal line (`LAYER_LINE`) and the per-rank ledger line (`SUMMARY_RE`), both unchanged in v2e, and the
tiny model has no fast layer; stage 3 and the extension match no `[fast-moe]` text. So no allowance is added for it.

**Stage 3: v25's Part B on the 20 held-out items, unchanged**, then the extension (0.X) inside stage 3's window. **Stage
3 PASS needs both**: `box/verdicts.py` takes the extension's verdict when Part B passes (below).

**The memory part: v25's, report only, unchanged** apart from one consequence of the larger file set: its v2c arm's
expected file md5s now cover all 17 recorded paths (a path v2c does not touch has 297e54fd's bytes or is absent,
`box/mem_report.py` `expected_tree`). Its arm named "v2d" (v24's name) runs **this job's patch**, v2e, which contains
v2d's allocator fix. It runs after the extension and only if time is left.

### 0.X The stage 3 extension (DECISION_fable.md section 4; part of stage 3)

**4.1 Order.** Inside `s3_run`, after Part B and `S3_RAN=1`, as `ext_part "$wrc" || true` (`box/run_m0e.sh` 4x), only
after a clean warm-up; it ends by EXT_END = stage 3's STAGE_END - 180 s, every step clipped to it; a step with less than
60 s left does not run. Then the memory part. Steps, each probe stage a fresh process in the stage 3 container
(`box/v2e_probe.py`):
1. the stock tree under `$TREE/ext/stock` (the patched tree with this job's patch reversed, checked against 297e54fd's
   file list and every md5);
2. the extension's own fetch (`manifest/fetch_plan_ext.json`, from `tools/make_plan_ext.py`: layer 59's five small
   tensors and its six ranks' slices, and the routers of layers 6, 38 and 59; 35 ranges, 5,461,001,216 B; cap 90 s; its
   own state dir `50_v2e/fetch` and scratch `$SCRATCH/ext`);
3. `stock` (the stock tree; cap 240 s): writes every input, the stock Marlin outputs M of the numerics cases, and times M;
4. `num` (the patched tree; cap 300 s): 4.4, 4.5, 4.6 and S3's dispatch record;
5. three timing blocks `time_b1` / `b2` / `b3` (cap 200 s each), each inside its own P4 100-ms clock log
   (`rp_lib.sh` p4_start / p4_stop): the arm orders L-G-L2, G-L2-L, L2-L-G (a 3 x 3 Latin square: every arm once in
   every position, a fresh process per block);
6. `nsys` (cap 180 s, report only): L and G under `nsys profile`, then `nsys stats` (90 s).

**4.2 Inputs.**
- **Items (T3, 2026-11-14):** the six sampled ranks of layer 59 (r0, r1, r2, r4, r5, r6: the ranks the 2026-11-04 gate
  job measured), L6.r3 (the early layer) and L38.r1 (`manifest/items_ext.json`). DECISION 4.2 asks for "8 of the
  held-out items, including all sampled ranks of layer 59", but v16's 20 held-out items have no layer 59. L59.r2 and r6
  were v12's Part A calibration items; no bound is fitted any more, so that is moot. B1, B2, K1 and the nsys pass run
  on L59.r0.
- **Shapes:** T = 753, 3,012, 4,096, 6,144, 8,192, 8,704, 12,288, 16,384.
- **The experts' input x:** N(0, 1) as BF16, [T, 4096], seeded by T, the same for every item (it stands for the
  pre-expert norm's output).
- **Routing sets**, global ids, top-8, the rank's 32 experts local; route weights uniform in [0.05, 1.05) renormalised to
  sum 1; every slot that is not local holds a distinct expert outside the rank; slot order shuffled:
  - **U**: uniform top-8 over the 256 experts;
  - **S**: the prefill board's judge-like per-expert counts at 16,384 (`problems/prefill_layer/NOTES.md:322-325`):
    11,059 / 3,799 / 3,496 / 1,748 / 1,004 / 727 / 268 / 216 / 83 / 50 / 25 / 24 / 19 / 12 / 2 / 1 (22,533 local routes),
    scaled to T (rounded), on 16 of the 32 local experts (a seeded permutation picks which); each expert takes distinct
    tokens, largest first, no token more than 8 local routes;
  - **R**: the real router of the item's layer (its `mlp.gate.weight` and `e_score_correction_bias`) on proxy activations
    (N(0, 1) BF16, [T, 8192]), routed as `MuseSpark1xMoE._forward_experts` does: the split-BF16 router when
    `_use_split_bf16_router(T)`, else the FP32 linear, then `FusedMuseSparkRouting`;
  - **A** (K2 and M1 only, T = 16,384): all-local, 8 distinct local experts per token (the split path).
  The stock stage writes every input once; every patched stage records the md5 of each input as it read it, and the
  scorer requires them equal to the stock stage's (INVALID otherwise).
- **Arms:** **L** v2d's chunk loop (`FastMoe.forward`), **G** regrouping (the layer's eager node `_large_call_node`),
  **M** stock Marlin from the stock tree (the real `MuseSpark1xFp4Experts` and quantization hook), **L2** L of a second
  load of the same item (its own banks: the A/A arm). Every patched layer is the real experts class through the real
  quantization hook under EP8 (production admission, the v2e regroup check included).

**4.3 Speed** (clean, unprofiled; RUN_TEMPLATE items 2 and 5-8).
- L, L2 and M: CUDA-graph replays (one eager call, capture, 2 warm replays, then 7 timed replays per cell; CUDA events
  with a sync on each side). G: replays of a real `BreakableCUDAGraphCapture` of [captured copy -> the node -> captured
  copy], inside `enable_breakable_cuda_graph()`, on a shared pool and a capture stream after two eager warm-ups (2
  segments, 1 break), and also eagerly with a sync on each side (Ge, report only). Per cell the arms run interleaved,
  rep by rep, in the block's order.
- `s(T, set)` = the median of every L sample / the median of every G sample (8 items x 3 blocks x 7 reps).
- **INVALID** (no speed verdict; to Yannic): a block's P4 log is not VALID by
  `dev/research/timing_table/tools/p4_validity.py` (SM and memory clocks constant over the busy samples, no slowdown
  bit, at least 10 busy samples); the A/A ratio median L / median L2 is outside 1 +- 0.02 (the MoE band) at any T >=
  8,192 and set; a cell's path is wrong (L or L2 not v2d's chunk launches of 384, G not whole 64-row slots summing to
  sum_e 64 x ceil(n_e / 64) of the stock stage's route counts, or G's graph not 2 segments around 1 break); or a block's
  inputs differ from the stock stage's.
- **S1 GO:** s(16384, U) >= 1.60 and s(16384, S) >= 1.25.
- **S2 no jump at the threshold:** s >= 0.97 at T = 8,192, 8,704, 12,288 and 16,384 on U, S and R.
- **S3 dispatch** (both directions, from `num`'s plain eager forward of the real layer): at T = 753, 3,012, 4,096 and
  6,144 the module takes v2d's chunk loop (its launch rows) and not the node; at T = 8,192, 8,704, 12,288 and 16,384 it
  takes the node and its regrouped launches (stricter than DECISION's "small T" text: G is timed through the node
  directly, so a GO also needs the module itself to take it).
- **S-STOP:** s(16384, U) < 1.30, or s(16384, S) < 1.10, or S2 fails.
- **Verdict:** INCOMPLETE (a record missing) > INVALID > **STOP** (S-STOP) > **GO** (S1 and S2 and S3) > **BETWEEN**
  (anything else: to Yannic with the table; no check until he decides; T3 2026-11-14).
- Report only: M at every shape and set (median ms; M(16384) is the headroom round's missing input), the crossover per set
  (the smallest shape from which G is never slower than L), eager G against its replay (the host sync's cost), A/A
  ratios, per-block medians, and the nsys pass's per-kernel and NVTX tables (plan, launch, copy, finalize; the sync is
  in the CUDA API trace).

**4.4 Numerics against stock** (per item, T = 8,192 and 16,384, sets U and S). For outputs a and b ([T, 4096] BF16):
`d(a, b)` = sqrt(sum (a - b)^2 / sum b^2) in FP64 over the whole output; `rowmax(a, b)` = the largest per-token
||a_t - b_t|| / ||b_t|| over tokens with b_t != 0.
- **N1:** d(G, M) <= 1.25 x d(L, M) and rowmax(G, M) <= 1.5 x rowmax(L, M), every case.
- **N2:** d(G, L) <= 2.5 x d(L, M), every case.
- **N3 planted defects**, each through the patch's own module-global names that `run_regrouped` calls at run time (the
  harness interface of the v2e packet's REPORT.md section 3): a shifted `pos` (every local (token, slot) one row further,
  mod the pass's rows: `plan_routes`'s RoutePlan), one skipped `ybuf` copy (the second launch's `copy_route_rows` call)
  and one swapped expert slot (the first 64-row slot runs the next local expert: RoutePlan `row_ids`). Each must give
  d(G_defect, L) >= 25 x d(L, M); a defect that changed nothing is INCOMPLETE.
- **N4:** no nonfinite value in G; tokens without a local route are exactly +0 (every bit 0) in G.
- **N5:** `selftest.regroup_statistic` on every item is at most half `selftest.REGROUP_BOUND` (2^-4); a rejection by it
  is a FAIL; a process whose load-time regroup check failed (`runner.REGROUP_FAILED`) is a FAIL.
- Consistency (INCOMPLETE otherwise): every sum finite and non-negative, the reference's sum of squares positive, M's zero
  rows exactly the tokens without a local route, the route counts equal to the stock stage's. Stock's own A/A
  (d(M, M') of a second eager call) is report only.

**4.5 The eager node in a real breakable graph** (L59.r0, T = 8,192 and 16,384, set U):
- **B1:** capture [captured copy -> the layer's own forward (its dispatch takes the node) -> captured copy] with SGLang's
  `BreakableCUDAGraphCapture` inside `enable_breakable_cuda_graph()`, on a shared pool and a capture stream, after two
  eager warm-ups: 2 segments and 1 break; then 200 replays over 3 alternating inputs (U and two row-rotated copies), each
  bit-identical to the layer's eager forward on the same input.
- **B2** (T3, 2026-11-14): the same capture with the item's layer forced to stock (admission refuses it, as on a rank that
  kept stock Marlin; it stays eligible, so the node still runs, with stock inside): 2 segments and 1 break, and **each of
  the 200 replays within d <= 2^-10 of the layer's eager forward on the same input**. Not bit identity: **stock Marlin
  is not bit-repeatable**. MEASURED in the local dry run (the judge image on this PC's RTX 5070 Ti, sm_120, synthetic
  weights; not an H200 number): two eager forwards of the forced-stock layer on the same input differ by d = 4.9e-5 to
  5.5e-5, and every replay differed from the eager forward in bits, by at most d = 4.8e-5. Its likely source (CLAIMED,
  from the source): `moe_align_block_size` places tokens with atomics and Marlin's FP32 global reduce
  (`use_fp32_reduce=True`) splits work at points that depend on a tile's position. **Why 2^-10 still catches a plumbing
  error:** one garbled or zeroed token of typical norm among T tokens gives a relative L2 of about 1/sqrt(T): 7.8e-3 at
  16,384 and 1.1e-2 at 8,192, 8x and 11x above 2^-10 = 9.8e-4; a wrong or stale buffer gives d near 1. The bound is
  about 20x the measured stock noise. Report only: each replay's per-token maximum relative distance, the forced-stock
  layer's eager A/A (d between two eager forwards), and its eager forward against the stock tree's eager M.

**4.6 Soak and memory:**
- **K1:** 2,000 regrouped calls at 8,192 and 300 at 16,384 (L59.r0, set U), back to back (no sync but the node's own count
  read), each output compared on the device bit for bit with the first, synced, call.
- **K2:** all-local routing (A) at 16,384 completes through the split (at least two plan passes; one pass is a FAIL), and
  d(G, L) <= 2.5 x d(L, M) on it.
- **M1** (T3, 2026-11-14 13:40 UTC: set from the frozen design, not from a guess). **The window:** one regrouped call at
  16,384 tokens through the layer's node (`_large_call_node` -> `forward_regrouped` -> `runner.run_regrouped`), with the
  call's `x`, `ids`, FP32 `tw` and **the caller's `out` ([16384, 4096] BF16, 134,217,728 B) allocated before the window**,
  as in the server (`_forward_marlin` allocates `out` before the node; in a graph replay it is the graph's static
  buffer). The probe (`box/v2e_probe.py` `m1_record`) allocates `out`, makes one warm-up call into it, syncs, empties the
  allocator's cache, reads `memory_allocated()`, resets the peak (`reset_peak_memory_stats`), makes the measured call
  into the same `out` and syncs; M1's value is `max_memory_allocated()` minus that reading. The persistent buffers
  (`shared_state`'s scratch with `ybuf`, `xbuf`, `obuf`) are allocated at load and are outside the window.
  **The bound** is 1.10 x the v2e builder's analytic bound for that call (rounded down to the byte), capped at
  600,000,000 B (`box/v2e_score.py` `M1_ANALYTIC`, `m1_bound`), from the frozen packet's REPORT.md section 4b
  (`serving/m0e_v2e_20261114/`, MD5SUMS 4d083708):
  - **U:** analytic bound 405,996,032 B (any uniform realisation with at most 24,576 rows; the analytic peak at the builder's
    seed is 405,456,384 B: Y 402,653,184 + the plan outputs + `pos` + `le`), so **M1 <= 446,595,635 B**;
  - **A** (all-local, 8 passes of 2,048 tokens): analytic bound 305,346,304 B (analytic peak 305,284,096 B), so
    **M1 <= 335,880,934 B**.
  The builder MEASURED growth within 0.13 MB above the analytic peaks on this PC's GPU, with a stand-in launch that has
  its own small temporaries; the real kernel allocates nothing. DECISION 4.6's 450,000,000 B is replaced. With `out`
  inside the window U would read about 540 MB and fail falsely, which is why the window excludes it. The dry run's own
  M1 readings (563 MB and 463 MB) come from the stand-in kernel's temporaries and say nothing about the real call.

**Why the bit-identity gates (B1, K1) are sound** (RUN_TEMPLATE item 11 forbids them on kernels that are not
deterministic): they run only the fast path. Read from source (`patch.diff`): the WGS kernel's stream-K merge is
fixed-order by design (two shares of a split unit commute under `red.add`, a middle share stores into its own slot, and
the finisher adds the marked middle slots in a fixed order: `wgs_pipeline.cuh`, "Fixed-order (bit-repeatable) stream-K
merge"); the regrouped plan uses one sort of unique keys and index writes without duplicate targets; the finalize sums
slots in order 0..7. MEASURED in the local dry run, with the stand-in kernel: every B1 replay bit-identical, eager A/A
d = 0. K1 measures the claim under the regrouped launch pattern with the real kernel. B2, with stock inside, uses the
plumbing bound above instead, because stock Marlin is not bit-repeatable (measured; see B2).

**Verdicts and stage 3** (`box/v2e_score.py`, every value derived from the raw records; `box/verdicts.py`):
- **EXTENSION:** INVALID (the arms did not see the same inputs, trees or configuration) > FAIL (any rule of 4.4-4.6
  broken; an extension item whose real layer is not admitted on the fast path; the patched node raising on a valid
  input) > INCOMPLETE (a record or case missing, malformed or inconsistent) > PASS.
- **Stage 3** = Part B's verdict when Part B is not PASS; when Part B passes, the extension's: PASS 0, FAIL 1, INCOMPLETE
  3, INVALID 7; a missing extension result is INCOMPLETE. "Any failed rule in 4.4-4.6 is a stage 3 FAIL for this md5"
  (DECISION 4.6). It goes to Yannic as written.
- **SPEED** is reported beside the stage verdicts in `VERDICTS.md`; it never changes the exit code.

**Offline proof** (`tools/run_tests_v26.sh`, run from a private copy, TMPDIR under /var/tmp for v23's
`ff_b2_symlink_on_v18`): v25's suites, re-pinned, plus:
- `v2_stage1`: the v2e packet's own stage 1, from its own private copy, must report `STAGE1_SUITES PASS (23 of 23)`;
- four fail-first controls: v25's scorers refuse the v2e identity (X17a, P0), v25's tree md5s refuse the v2e tree, and
  v26's refuse the v2d tree;
- the extension: `ext_plan_regenerates`, `fixtures_v2e_score` (every rule at both sides of its bound, every INVALID and
  INCOMPLETE path, the verdict precedence), `mutation_v2e_score` (field mutations of the PASS / GO records: 0 false PASS,
  0 false GO, 0 crashes), `test_ext_section` (the launcher's extension section under stubs), and `v2e_dryrun_local`
  (every probe stage in the judge image on this PC's GPU with a stand-in kernel: plumbing only).

---

## v25's pre-registration (kept as written; section 0 above supersedes it where they differ)

# PRE-REGISTRATION: M0e v25 box job = v24 with the memory report's raw-snapshot consistency fix (Sol's v24 QA, B1), on the v2d patch 11cb23e8 on SGLang 297e54fd (made by tools/repin_v25.py from this template; NOT RUN)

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

**The patch: unchanged.** md5 **11cb23e8d49abd6c166fbf2f553a08b0** (the v2d patch), as in v24.

**The GO carries over (standing rule: a FIX FIRST-fixed version keeps its GO).** Yannic's GO of 2026-11-13 ~00:30 UTC
(AskUserQuestion; ledger `dev/research/T3_TASKS.md` 2026-11-13T00:27:14Z) covers this version: the same patch md5
11cb23e8d49abd6c166fbf2f553a08b0 and the same conditions:
- ONE H200 start of this job (stages 2b + 3 and the report-only memory part);
- stage 1 of the v2d md5 recorded as passed, and Sol's review of this sealed v25 job clean by the new rule;
- the eu-north1 spot price under $3/GPU-h;
- Cap 60 GPU-min; the numerics-only exemption (section 9, as for v16); v16's 20 stage 3 items.

As for every start, T3 also runs the operator prep; it is not a GO term. Under the round cap (Yannic 2026-11-13), if
Sol's review of v25 is FIX FIRST again (the second round on this job), the question goes to Fable 5.2.

**Status at sealing (corrects v24's section 0, Sol's NOTE N1).** v24's section 0 says that neither start condition
existed at sealing. That was already wrong for v24: v2d's STAGE 1 PASS line exists
(`serving/m0e_v2d_20261113/STAGES.log`, 2026-11-13T02:18Z, md5 11cb23e8d49abd6c166fbf2f553a08b0), and `tools/seal_v24.py` read it. For v25 the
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

---

## v24's pre-registration (kept as written; section 0 above supersedes it where they differ)

# PRE-REGISTRATION: M0e v24 box job, stage 2b (tiny model) then stage 3 (real weights), then a REPORT-ONLY memory part, on the v2d patch 11cb23e8 (v2c 75f5bab8 plus a host-only allocator-fragmentation fix) on SGLang 297e54fd (made by tools/repin_v24.py from this template; NOT RUN)

## 0. v24: what changes against v23 (this section governs; v23's pre-registration below governs everything else)

**Why v24.** v23's job ran CLEAN on the H200 on 2026-11-11/12, 23:54-00:07 UTC (12.53 GPU-min, MEASURED by T3):
STAGE 2 PASS and STAGE 3 PASS for v2c 75f5bab8 (`h200/results/m0e_20261111T232344Z/`). v2c's first scored serving run
then passed at 1.0988x. But the judge measured 82.16 GB/GPU of weight memory against stock's 69.85, and the KV cache
came out 36 % smaller (CLAIMED here: the judge's record as T3 reported it, `dev/research/memory_gap_v2c_20261113/`).
`DECISION_fable.md` traces the gap to the caching allocator: v2c's hook allocates each layer's banks and scratch while
the layer's checkpoint tensors are still alive. After they are freed, the blocks stay reserved and split, so they are
stranded: (N - 1) x 232 MiB + 99 MiB over N layers (MEASURED by the v2d builder's replay on the PC, M4: 700-850 MiB for
4 layers on v2c, under 64 MiB on v2d).

**The patch.** v2d (`serving/m0e_v2d_20261113/patch.diff`, md5 **11cb23e8d49abd6c166fbf2f553a08b0**, 157,274 B) is v2c with a host-only fix in
three files: `packing.py`, `admission.py` and the hook. The banks and scratch are allocated first, on an emptied cache,
and `empty_cache` runs after the checkpoint tensors are freed. The compiled input is unchanged (CUDA b3a158ce, tag
738f2613): MEASURED by the v2d builder, and re-checked here by `tests/prove_device_code.py --ref-tree` and by the v2d
packet's own stage 1. v23's sealed files are unchanged (PREREG a78453c2, PINS 83b14be3, MD5SUMS c0b63083); v23 is not
started again.

**The GO (Yannic, 2026-11-13 ~00:30 UTC, AskUserQuestion; ledger `dev/research/T3_TASKS.md` 2026-11-13T00:27:14Z; a
new patch md5, so nothing carries over).**
GO for ONE H200 start for md5 11cb23e8d49abd6c166fbf2f553a08b0 (stages 2b + 3, and this memory part). It may start only after all of these hold:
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
- `box/m0e_score.py` (`EXPECTED_PATCH_MD5`) and `box/stage2b_score.py` (`PATCH_MD5`): 11cb23e8.
- `tests/fixtures_scorer.py`: X17a is the v2d literal; X17d (new): 75f5bab8 as the run identity is INVALID.
- `tests/fixtures_stage2b.py`: P0's literal; L4c (new): an overlay built from 75f5bab8 fails.
- `tests/image_dryrun.py`: the literal.
- `tests/fixtures_cpu.py`: v2d's file (117 cases); only its usage path changes.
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
- `fixtures_cpu` at 117/117; the scorer fixtures at 128 (X17d); the stage 2b fixtures at 117 (L4c); the flow
  dry run at 30 (S1m: `mem_part` called once, in `s3_run`, after `S3_RAN=1`, as `mem_part || true`; its section has no
  stage 3 command but its own fetch, and no exit);
- `v2_stage1`: the v2d packet's own `tools/run_tests_v2d.sh`, from its own private copy, must report
  `STAGE1_SUITES PASS (18 of 18)` (its own count, read from it by the re-pin). Two of its suites run on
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

---

## v23's pre-registration (kept as written; section 0 above supersedes it where they differ)

# PRE-REGISTRATION: M0e v23 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the v2c patch 75f5bab8 (79ee7d9d with host-side changes only) on SGLang 297e54fd (made by tools/repin_v23.py from this template for the v2c patch 75f5bab8: v22's CLEAN job re-pinned to it; NOT RUN)

## 0. v23: what changes against v22 (this section governs; v22's pre-registration below governs everything else)

**Why v23.** v22's job ran CLEAN on the H200 on 2026-11-11, 11:11-11:30 UTC (18.57 GPU-min): STAGE 2 PASS and STAGE 3
PASS for 79ee7d9d (`h200/results/m0e_20261111T104616Z/`; `serving/m0e_rebase_297e54fd_20261110/STAGES.log`).

**The patch.** The v2c patch (`serving/m0e_v2c_20261111/patch.diff`, md5 **75f5bab8c5508f7b3e2645d2ce5fa42a**, 155,628 B) is 79ee7d9d with
host-side changes only, made for the organizers' 2026-11-11 PR-quality rule (`serving/m0e_v2c_20261111/REPORT.md`):
- **C1:** the online-update policy is decided once, in the hook, before any optional preparation, from the switch and the
  model configuration only (`_fast_moe_eligible`: quantization group, gating, dtype, geometry, EP size). It reads no
  device, build, tensor, runtime-context or admission fact, so every rank of a server decides alike on any GPU. This
  fixes the two issues Sol found:
  - the rank divergence in v2, `b581a51e`;
  - the mixed-architecture case in v2b, `5714677b`.

  Both patches are superseded. On an all-H200 VM it behaves exactly as v2b: the device facts it dropped were true there.
- **C2:** a ROCm guard.
- **C3:** a shorter attribution block.
- **C4:** one formatting move.

Admission is 79ee7d9d's again apart from the ROCm guard and a docstring line. Its compiled input is identical to
79ee7d9d's (CUDA b3a158ce, tag 738f2613, C++ a768b442; the build and launch files are byte-identical): MEASURED by the
v2c builder, and re-checked here by `tests/prove_device_code.py --ref-tree` and by the v2c packet's own stage-1 runner.
v22's sealed files are unchanged (PREREG 966f8b8c, PINS dd4cdd9a, MD5SUMS 1d77fc90); v22 is not started again.

**The GO (Yannic, 2026-11-11 ~22:42 UTC, AskUserQuestion; a new patch md5, so nothing carries over; it replaces the
b581a51e and 5714677b GOs).** GO for ONE H200 start of v23 for md5 75f5bab8c5508f7b3e2645d2ce5fa42a (stages 2b + 3). It may start only after all
of these hold:
- Sol's stage 1 re-check of v2c is CLEAN, and the v2c packet's STAGES.log has STAGE 1 PASS for 75f5bab8. Neither exists at
  sealing; `tools/seal_v23.py` reports the state;
- Sol's review of the sealed v23 packet is CLEAN;
- the operator prep passes;
- the eu-north1 spot price is under $3/GPU-h.

Cap 90 GPU-min. Also: the numerics-only exemption (section 9, the four rules as for v16) and v16's 20 stage 3 items.
Unchanged design parameter: the stage 2b health cap of 900 s.

**What changes.** All of it is made by `tools/repin_v23.py`, from v22's files and the v2c packet's md5-listed files. The
seal checks each against that script byte for byte, so a v2c byte change is re-pinned by rerunning it.
- `patch.diff`: the v2c patch.
- `manifest/tree_m0e.md5`: the v2c packet's `evidence/tree_v2c.md5`. Five of the 14 lines change against v22's
  (environ, the hook, `__init__`, admission, selftest).
- `box/m0e_score.py:30` (`EXPECTED_PATCH_MD5`) and `box/stage2b_score.py:59` (`PATCH_MD5`): 75f5bab8.
- `box/run_m0e.sh:5`: a comment.
- `tests/fixtures_scorer.py`: X17a is the v2c literal; X17c (new): 79ee7d9d as the run identity is INVALID.
- `tests/fixtures_stage2b.py`: P0's literal; L4b (new): an overlay built from 79ee7d9d fails.
- `tests/image_dryrun.py:167`: the literal.
- `tests/fixtures_cpu.py`: v2c's file (112 cases); only its usage path changes.
- `tests/prove_device_code.py`: v2c's file (`--ref-tree`). Item 10 reads its record and that record's manifest from the
  v2c packet, which holds them (`MD5SUMS`, `evidence/compiled_input_rebase_vs_v2c.json`).
- `manifest/proof_dependencies.md5` (new): the md5s of every file outside this packet that the offline proofs read (the
  v2c and rebase packets' patches, tree md5s, records, runner and MD5SUMS; the SASS and v4 records; the fixtures'
  inputs). The runner's `proof_dependencies` suite checks it. It is not in PINS_m0e.md5, because the VM has none of
  these files.
- `tools/run_tests_v23.sh`: 43 suites (below).

**Unchanged** (re-checked for v2c from its source, which changes who gets the update refusal):
- **The tiny model's log lines** (`stage2b_score.py:79-80`).
  - The tiny model has 32 global experts at EP1, so `_fast_moe_eligible` is false (it needs at least 64): the layer is
    not marked (v2c's policy reads no device fact, and on the H200 those facts were true anyway).
  - Admission still runs on it and refuses it in `_check_ep` with the same text and kind ("32 global experts: the
    self-test needs experts outside the rank", precondition).
  - v2c changes no `[fast-moe]` log string; admission and selftest are v2b's bytes.
- **The stage-3 update check** (`m0e_score.py:342-344`).
  - The probe builds the REAL `MuseSpark1xFp4Experts` (`realprobe_297e54fd.py:282-283`): 256 global and 32 local
    experts, 4096 / 4096, top-8, BF16; that class sets these attributes and `moe_runner_config.is_gated=True` from its
    arguments. NVFP4 group 16.
  - So the layer is eligible and marked, its fast admission raises nothing, and the mark carries the required prefix
    "Online weight updates are not supported".
- **Unchanged pins and inputs:** `BASE_MODIFIED`, the CUDA and extension pins, the base and image manifests, the items,
  the fetch plan, the bounds and the tiny tools.
- **Every other file is v22's bytes:** process control, the create gate, the sync list, the stop plan and the deadlines.

**Time and budget: unchanged.** No deadline moves (`stop_plan.py` is v17's bytes). Rows a-e are 78.25 to 84.67 GPU-min,
and the session's last local command by S+5,170 = **86.17 GPU-min**, as for v17 (v16). Expected use is 21.4 to 32.4
GPU-min (CLAIMED, v17's estimate; v22's CLEAN run took 18.57, MEASURED by T3).

**Offline proof (`tools/run_tests_v23.sh`, 43 suites, run from a private copy of the repo paths).** v22's 36, with
these changes:
- `proof_dependencies`: `manifest/proof_dependencies.md5` verifies;
- `make_tree_ref`: a 79ee7d9d tree, checked against the rebase packet's tree md5s, for `--ref-tree`;
- `fixtures_cpu` at 112/112, the scorer fixtures at 127 and the stage 2b fixtures at 116;
- the device proof and its one-CUDA-byte control, with `--ref-tree`;
- `v2_stage1`: the v2c packet's own `tools/run_tests_v2c.sh`, from its own private copy, must report
  `STAGE1_SUITES PASS (13 of 13)`;
- four fail-first controls: v22's scorers refuse the v2c identity (X17a, P0), v22's tree md5s refuse the v2c tree, and
  v23's tree md5s refuse the 79ee7d9d tree. The same runs show X17c / L4b failing on v22: v22 accepts 79ee7d9d, v23
  refuses it.

---

## v22's pre-registration (kept as written; section 0 above supersedes it where they differ)

**v22 title:** M0e v22 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the one-build patch rebased onto SGLang 297e54fd, md5 79ee7d9d (written 2026-11-11, `date -u` 09:45 UTC: v21 plus Sol's one v21 re-check fix and a sync-list fix; NOT RUN)

## 0. v22: what changes against v21 (this section governs; the sections 0 of v21, v20, v19 and v18 and v17's text below govern everything else)

**Why v22.** Sol's re-check of v19 -> v21 (`serving/m0e_20261110_v21/REVIEW_v21_sol.md`, 2026-11-11 09:32 UTC) was FIX
FIRST with one blocking item: lost or unreadable creation records failed open. Everything else held: only three
starts, all through create_run; the seal refuses bypasses; no stage logic changed and no PASS lost; the streaming relay
is a valid test; the budget is unchanged. T3 (09:37 UTC) added one separate small item, the sync list. v22 = v21 + those
two only. v21's sealed files are unchanged (PREREG 63852c88, PINS a2e8d96a, MD5SUMS a2a45937); none of v17 to v21 may
be started.

**The GO carries over (standing rule: a FIX FIRST-fixed version keeps the GO when the patch md5 and the conditions are
the same; recorded in `DECISIONS.log.t3`).** Yannic's decisions of 2026-11-10T20:22:59Z (AskUserQuestion, yes x3, as
recorded by T3; carried to v18 to v21): (1) GO for ONE H200 start of the sealed job, started only after Sol's QA of the
sealed packet finds nothing to fix and the operator prep passes, only while eu-north1 spot < $3/GPU-h, cap 90 GPU-min, any
failed condition back to Yannic; (2) the numerics-only exemption (section 9) GRANTED, exactly the four rules as for v16;
(3) keep v16's 20 stage 3 items. v22 has the same patch md5 **79ee7d9d931d8658f699fa49fed5a5e9** and the same
conditions: one start, spot strictly under $3/GPU-h, cap 90 GPU-min, the numerics-only exemption, v16's 20 stage 3 items,
and the stage 2b health cap of 900 s (Yannic, 2026-11-10 19:14 UTC). **Carried over to v22, decided; the start still
waits for Sol's QA of the sealed v22 packet and the operator prep.**

**B1 (Sol, MEASURED with injected record loss): the creation records failed open.** v21's gate counted empty values as
"no start yet", masked read failures (`tail ... || true`), and inherited the shared `wd_get`'s empty value on a failed read
(`rp_lib.sh:124-127`). A deleted, unreadable or truncated record therefore produced `verified: true` and `.cleanup_done`:
on the launcher's path, and on the watchdog-only path while a delayed create was still in flight.
**Fix (`box/run_m0e.sh`, the create gate; default deny).**
- "No start yet" is a record of its own: `CREATE_STATE=none` in the watchdog's state file, written before the watchdog
  is forked; `none <utc> session` as the first line of `create_state.txt`, written when the results dir is made, before
  any start. The launcher also keeps its own copy of the sequence (`CREATE_SEQ`).
- Verified cleanup needs every one of these:
  - both records present, readable and well formed (each line in its exact format);
  - their state sequences identical, starting with `none`, and every start `pending` then `resolved`. A trailing
    `pending` is incomplete, and one `unresolved` anywhere is final;
  - for the launcher, the sequence equal to its own copy;
  - the container named by the last recorded start equal to the receipt's container (CNAME);
  - the receipt's inputs known: CNAME in the launcher's scheme, SCRATCH, DOCKER. This is how the gate works around the
    shared `wd_get`, whose failed reads become empty values; `rp_lib.sh` is not edited (pin 229f9acb).
- Anything else counts as unresolved, for the launcher and the watchdog alike: missing, unreadable, malformed,
  truncated, inconsistent, pending, unresolved, or unknown inputs. Each record is read once, and no read error becomes an
  empty value.
- v21's sticky check (which read both records through masking reads) is gone: the sequence rules make `unresolved` final.
- Unchanged: the best-effort removals (helper_gone, s2b_teardown, cleanup(), the watchdog's) and the stop path (exit 6;
  the session's `finally` restores HOLD_START and stops the VM).
- **Limit (CLAIMED):** a coordinated rollback of both files to an earlier valid prefix is caught on the launcher's path
  (its own copy) but not by a watchdog whose launcher is gone, which has nothing else to compare with.

**Sync hygiene (`box/operator/SYNC_FILES.txt`).** The whole-packet line `serving/m0e_20261110_v22/` is replaced by the
packet's top-level files (`PREREG_m0e.md`, `PINS_m0e.md5`, `MD5SUMS_m0e`, `REPORT.md`, `patch.diff`, `PR_DESCRIPTION.md`,
`DESIGN_m0e_selftest.md`), its directories `box/`, `manifest/`, `offline/` and `tools/`, and its 16 `tests/*` files one by
one. The generated, unsealed `tests/out/` outputs (rewritten by every local run, which made the operator's sync hashes
stale twice) are therefore no longer synced. Nothing on the VM reads them: the VM runs only `box/`, and its pins check
reads `PINS_m0e.md5` and `MD5SUMS_m0e`, whose files are all listed. The seal checks that the packet lines expand to
exactly MD5SUMS_m0e's files plus `MD5SUMS_m0e` and `REPORT.md`. The dependency lines are unchanged.

**Time and budget: unchanged.** No deadline moves (`stop_plan.py` is v17's bytes). The gate's checks read two small
files. Rows a-e 78.25 to 84.67 GPU-min and the session's last local command by S+5,170 = **86.17 GPU-min** are v17's
(v16's); expected 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate).

**Offline proof (`tools/run_tests_v22.sh`, 36 suites, run from a private copy of the repo paths so the packet's files
stay unchanged):** v21's 35 with `tests/test_helper_cleanup.py` at 26 cases:
- G0 to G8: the exact gate on faulted records. G1 one deleted after resolution, G2 one unreadable, G3 both deleted after
  rc 124, G4 both unreadable, G5 both truncated, G6 both rolled back, G7 a forged resolution; G0 and G8 are controls.
- R5 and R6: Sol's launcher-path and watchdog-only cases, with real Docker and the delayed-create relay.
- N1 and N2: no-false-failure controls, a normal fully resolved session verified by the launcher and, its launcher gone,
  by the watchdog.

One fail-first control is added on v21 (`ff_b1_records_on_v21`: exactly G1 to G7, R5 and R6 fail there).

---

## v21's pre-registration (kept as written; section 0 above supersedes it where they differ)

**v21 title:** M0e v21 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the one-build patch rebased onto SGLang 297e54fd, md5 79ee7d9d (written 2026-11-11, `date -u` 08:30 UTC: v20 with its create rule extended to every container start; NOT RUN)

## 0. v21: what changes against v20 (this section governs; the sections 0 of v20, v19 and v18 and v17's text below govern everything else)

**Why v21.** v20's builder reported that the in-flight-create exposure fixed for section 2a's helpers also exists at
the two other container starts (CLAIMED from the code then; MEASURED now, section below). T3 (2026-11-11 08:05 UTC)
asked for v21 = v20 + the same rule for EVERY container start, before any review of v20. v20's sealed files are
unchanged (PREREG ff84c388, PINS b76631ee, MD5SUMS bcbfef65); none of v17 to v20 may be started.

**The GO carries over (standing rule: a FIX FIRST-fixed version keeps the GO when the patch md5 and the conditions are
the same; recorded in `DECISIONS.log.t3`).** Yannic's decisions of 2026-11-10T20:22:59Z (AskUserQuestion, yes x3, as
recorded by T3; carried to v18, v19 and v20): (1) GO for ONE H200 start of the sealed job, started only after Sol's QA of
the sealed packet finds nothing to fix and the operator prep passes, only while eu-north1 spot < $3/GPU-h, cap 90 GPU-min,
any failed condition back to Yannic; (2) the numerics-only exemption (section 9) GRANTED, exactly the four rules as for
v16; (3) keep v16's 20 stage 3 items. v21 has the same patch md5 **79ee7d9d931d8658f699fa49fed5a5e9** and the same
conditions: one start, spot strictly under $3/GPU-h, cap 90 GPU-min, the numerics-only exemption, v16's 20 stage 3 items,
and the stage 2b health cap of 900 s (Yannic, 2026-11-10 19:14 UTC). **Carried over to v21, decided; the start still
waits for Sol's QA of the sealed v21 packet and the operator prep.**

**The container starts of the job (MEASURED by reading every box file):** three. (1) section 2a's two helpers
(`run_helper`, `docker run --rm --name C2B`); (2) stage 2b's container (`s2b_setup`, `c2a S2B_RUN docker run -d --name
C2B`); (3) stage 3's container (`s3_run`, `bounded 120 docker run -d --name CNAME`). Nothing else starts a container:
the image pull (`docker pull`) creates image layers, not a container; every `docker exec` runs inside an existing
container and dies with it; `rp_lib.sh`'s watchdog only removes and lists; the Python steps, the operator files and
the preflight start none.

**The rule, for all three (`box/run_m0e.sh`, the create gate; no detection of when a request ends, no wait).** Every
start runs through `create_run WHAT CMD`. It records `pending` BEFORE the client starts (if that cannot be recorded, the
client is not started: exit 125). After the client returns it records `resolved`, or `unresolved` when the client timed
out, was killed or got no result from the daemon (exit 124, 125 or >= 128); `unresolved` is final for the session. The
records are kept in the watchdog's state file (`CREATE_STATE=`) and in `create_state.txt` in the results dir, so a gone
launcher cannot lose the state (one killed during a start leaves `pending`). While either record says pending or
unresolved, the gated `rp_verify_cleanup` (v20's gate; `rp_lib.sh` not edited, pin 229f9acb) writes `"verified": false`,
`"container_absent": null` and no `.cleanup_done`, for the launcher and the watchdog alike. The launcher still runs every
best-effort `docker rm -f` (helper_gone, s2b_teardown, cleanup(), the watchdog's) and exits 6. The session's `finally`
then restores HOLD_START and stops the VM on every path: exit 6 when its own inspection finds the containers gone, or
operator_error 90 when one is still listed or the record is incomplete.

**No PASS can be lost (checked on every branch, from the code):**
- (1) a helper's nonzero exit ends section 2a (exit 2);
- (2) stage 2b's start, any nonzero exit: `((rc == 0)) || return 1` in `s2b_setup`, so no arm runs, `ran` stays 0 and
  `STAGE2B` cannot be PASS;
- (3) stage 3's start is a plain statement under `set -e` in `s3_run` (`flow_main` is called plainly at the launcher's
  end, and `s3_run` sits in a `then` body, not a condition), so any nonzero exit ends the launcher before the scorer.

No branch lets a timed-out start continue toward PASS.

**Time and budget: unchanged.** No deadline moves (`stop_plan.py` is v17's bytes); each start adds two file appends.
Rows a-e 78.25 to 84.67 GPU-min and the session's last local command by S+5,170 = **86.17 GPU-min** are v17's (v16's);
expected 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate).

**Offline proof (`tools/run_tests_v21.sh`, 35 suites):** v20's 34 with `tests/test_helper_cleanup.py` at 13 cases: S1 / S3
run the packet's own stage 2b / stage 3 start statement with create completion delayed past its client's cap (14 s past
8 s; 130 s past the real 120 s), S2 / S4 are their zero-delay controls. The test's proxy now streams responses (Sol's
buffered them, which blocks `docker run -d`'s wait-before-start). One fail-first control is added on v20
(`ff_b1_stage_starts_on_v20`: exactly S1 and S3 fail there, each with a verified receipt, the marker, the late container
and a skipping watchdog); the v17 to v19 controls run the H cases only.

---

## v20's pre-registration (kept as written; section 0 above supersedes it where they differ)

**v20 title:** M0e v20 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the one-build patch rebased onto SGLang 297e54fd, md5 79ee7d9d (written 2026-11-11, `date -u` 07:44 UTC: v19 plus Sol's one v19 re-check fix only; NOT RUN)

## 0. v20: what changes against v19 (this section governs; the sections 0 of v19 and v18 and v17's text below govern everything else)

**Why v20.** Sol's re-check of the sealed v19 packet (`serving/m0e_20261110_v19/REVIEW_v19_sol.md`, 2026-11-10 23:01 UTC)
was FIX FIRST with one blocking item; everything else held (the runner 33/33, B2 closed, the C2B reuse for containers
that exist, the dropped session tests, the budget). v20 = v19 + that fix only. v19's sealed files are unchanged (PREREG
bf7825e0, PINS 718ca1bc, MD5SUMS c541a410); none of v17, v18 and v19 may be started.

**The GO carries over (standing rule: a FIX FIRST-fixed version keeps the GO when the patch md5 and the conditions are
the same; recorded in `DECISIONS.log.t3`).** Yannic's decisions of 2026-11-10T20:22:59Z (AskUserQuestion, yes x3, as
recorded by T3; carried to v18 at 21:00 UTC and to v19 at 22:26 UTC): (1) GO for ONE H200 start of the sealed job,
started only after Sol's QA of the sealed packet finds nothing to fix and the operator prep passes, only while eu-north1
spot < $3/GPU-h, cap 90 GPU-min, any failed condition back to Yannic; (2) the numerics-only exemption (section 9) GRANTED,
exactly the four rules as for v16; (3) keep v16's 20 stage 3 items. v20 has the same patch md5
**79ee7d9d931d8658f699fa49fed5a5e9** and the same conditions: one start, spot strictly under $3/GPU-h, cap 90 GPU-min, the
numerics-only exemption, v16's 20 stage 3 items, and the stage 2b health cap of 900 s (Yannic, 2026-11-10 19:14 UTC).
**Carried over to v20, decided; the start still waits for Sol's QA of the sealed v20 packet and the operator prep.**

**B1, the remaining case (Sol, MEASURED with injected delay, not a VM incident).** `run_helper` kills a helper's docker
client at its timeout, and `helper_gone` then accepts an empty daemon listing although the client's create request may
still be in flight; cleanup() then published the verified receipt and `.cleanup_done`. Behind a private RPC proxy that
delayed create completion 14 s past an 8-s cap, the launcher exited 2 with `verified: true` and the marker, C2B appeared
afterwards in Created state, and the watchdog stood down on the marker.
**Fix (`box/run_m0e.sh`, the "create gate"; no detection of when such a request ends, no wait).** If any helper's client
timed out or was killed (its exit 124 or >= 128; also 125, no result from the daemon), the C2B creation counts as
UNRESOLVED for the rest of the session. `run_helper` records the state BEFORE each client starts (`pending`) and after
it returns (`resolved` / `unresolved`; `unresolved` is final) in two places the watchdog reads: its state file
(`C2B_CREATE=`) and `00_image/c2b_create.txt`. A launcher killed during a helper therefore leaves `pending`, which counts
as unresolved. While either record says pending or unresolved, `rp_verify_cleanup` writes the receipt with `"verified":
false` and `"container_absent": null` (unknown; the shared receipt's keys) and removes or never writes `.cleanup_done`,
for the launcher and for the watchdog alike. It is gated by name, defined before the watchdog is forked; the watchdog in
`rp_lib.sh`, not edited (pin 229f9acb), calls it by name; the shared function is kept, byte for byte, as
`rp_shared_verify_cleanup` and is used unchanged when every create is resolved. The launcher still runs every
best-effort `docker rm -f` of C2B (helper_gone, cleanup()) and exits 6 (CLEANUP NOT VERIFIED). The watchdog never stands
down, and at its hard end it removes C2B by name but still writes no verified receipt. The session takes its existing
fail-closed path (this branch writes no `batch_env.txt`, so its inspection fails: operator_error 90, HOLD_START restored,
VM stopped). The rule costs no PASS: a timed-out or killed helper already ends the job in section 2a (exit 2, now 6),
before stage 2b.

**Time and budget: unchanged.** No deadline moves (`stop_plan.py` is v17's bytes); the gate adds two appends per helper.
Rows a-e 78.25 to 84.67 GPU-min and the session's last local command by S+5,170 = **86.17 GPU-min** are v17's (v16's);
expected 21.4 to 32.4 GPU-min (CLAIMED, v17's estimate).

**Offline proof (`tools/run_tests_v20.sh`, 34 suites):** v19's 33 with `tests/test_helper_cleanup.py` at 9 cases. H1,
H2 and H6, whose clients are killed, now require receipt false and no marker, by the rule above. H8 is Sol's
delayed-create case through a private RPC proxy (14 s), and H9 is its zero-delay causal control. One fail-first control
is added on v19 (`ff_b1_late_create_on_v19`: exactly H1, H2, H6 and H8 fail there; H8 with a verified receipt, the
marker, the late container and a skipping watchdog). The v17 and v18 controls now name their 9-case failure sets.

---

## v19's pre-registration (kept as written; section 0 above supersedes it where they differ)

**v19 title:** M0e v19 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the one-build patch rebased onto SGLang 297e54fd, md5 79ee7d9d (written 2026-11-10, `date -u` 22:26 UTC: v18 plus Sol's two v18 re-check fixes only; NOT RUN)

## 0. v19: what changes against v18 (this section governs; v18's section 0 and v17's text below govern everything else)

**Why v19.** Sol's re-check of the sealed v18 packet (`serving/m0e_20261110_v18/REVIEW_v18_sol.md`, 2026-11-10 22:08 UTC)
was FIX FIRST with two blocking items; everything else held (the unmodified runner 32/32, the seals and the recorded diff,
the budget controls). v19 = v18 + those two fixes only. v18's sealed files are unchanged (PREREG c39d2b4a, PINS 90f7158a,
MD5SUMS 022a6325); neither v17 nor v18 may be started.

**The GO carries over (standing rule: a FIX FIRST-fixed version keeps the GO when the patch md5 and the conditions are
the same; recorded in `DECISIONS.log.t3`).** Yannic's decisions of 2026-11-10T20:22:59Z (AskUserQuestion, yes x3, as
recorded by T3; carried to v18 at 21:00 UTC): (1) GO for ONE H200 start of the sealed job, started only after Sol's QA of
the sealed packet finds nothing to fix and the operator prep passes, only while eu-north1 spot < $3/GPU-h, cap 90 GPU-min,
any failed condition back to Yannic; (2) the numerics-only exemption (section 9) GRANTED, exactly the four rules as for v16;
(3) keep v16's 20 stage 3 items. v19 has the same patch md5 **79ee7d9d931d8658f699fa49fed5a5e9** and the same conditions:
one start, spot strictly under $3/GPU-h, cap 90 GPU-min, the numerics-only exemption, v16's 20 stage 3 items, and the
stage 2b health cap of 900 s (Yannic, 2026-11-10 19:14 UTC). **Carried over to v19, decided; the start still waits for
Sol's QA of the sealed v19 packet and the operator prep.**

**B1 (Sol, MEASURED): the receipt, the marker and the watchdog ignored v18's separately named helpers.** The receipt and
`.cleanup_done` come from the shared `rp_verify_cleanup` (`serving/m0_20261104_realprobe/box/rp_lib.sh:114-117`, sealed
realprobe v3), which asks the daemon about CNAME only; the watchdog removes and verifies CNAME only. So a surviving v18
helper left a verified receipt and the marker (the launcher still exited 6), the watchdog then skipped its cleanup, and
on the gone-launcher path the watchdog's own cleanup wrote a verified receipt while a helper ran.
**Fix (structural, `box/run_m0e.sh`): no separate helper name.** Both helpers (the container write test, then the base-tree
copy) run under **C2B**, the stage 2b container's own tracked name, which is CNAME from before section 2a until stage 3.
Each is KILL-bounded by the client and inside the container and is removed by name and verified gone with the daemon
(`helper_gone`, v18's code) before the next step may use the name. Every container the job may start is then C2B or the
stage 3 container, and the stage 3 container is named only after `s3_handoff_ok` has verified C2B absent with the daemon
(`stage2b_handoff.py check --require-clean`; nothing creates C2B again). So the receipt and the marker (CNAME), the
watchdog's final removal and verification (CNAME, by name) and the session's inspection (the receipt container and
`container_2b`) cover every container on every path, with no change to `rp_lib.sh` or the watchdog. A helper that
cannot be removed leaves C2B listed: the receipt is false, no marker, exit 6, and the watchdog acts at its stage end. A
late helper the daemon creates after its client died also carries C2B (the stage 2b `docker run --name` then fails, so
stage 3 never runs and CNAME stays C2B). v18's helper names (C2AW / C2AT), its `helpers_final.txt` and its extra cleanup
checks are removed: `cleanup()` and `batch_env.txt` are v17's bytes again; `box/operator/session.py` is v17's (packet path
aside).
*Why not `docker create` + `docker cp` + `docker rm`:* the write test needs a running process (it proves that a process in
a container running as this user can write the results dir); `docker cp` sets the copied files' owner to the CLI's user
(root under the launcher's `sudo -n docker` fallback) instead of `--user`, which changes the tree's ownership (CLAIMED from
Docker's `docker cp` documentation); and a created container must still be removed and verified like any other. *Why not
helper identities in the watchdog:* `rp_lib.sh` must not be edited, and gating it from v19's own code would add a second
removal and verification path to prove; reusing the tracked name needs neither.
**B2 (Sol, MEASURED): v18's disk block gave `stat` the path itself (no -L) while `df` followed symlinks**, so a symlinked
Docker root lent its target's free bytes to the link's own filesystem (v18 accepted a 6-GiB filesystem; v17 refused).
**Fix (`box/operator/remote_preflight.sh`):** each path is canonicalized once (`readlink -e`, every symlink resolved; `sudo
-n readlink -e` as the fallback; the result must be absolute, so a missing path is refused) and that one path goes to both
`stat` and `df`, including their sudo fallbacks. The floors and their per-filesystem sums are v18's.

**Time and budget: unchanged.** No deadline moves (`stop_plan.py` is v17's bytes). Section 2a's worst case stays v18's
1,780 s (two `helper_gone` calls, inside `LAUNCH_WINDOW`; `tests/test_stop_plan.py` C3b); `cleanup()` is v17's again, so
v18's two cleanup-time helper checks are gone from the 120-s reserve. The preflight adds one `readlink` per path. Rows a-e
78.25 to 84.67 GPU-min and the session's last local command by S+5,170 = **86.17 GPU-min** are v17's (v16's); expected 21.4
to 32.4 GPU-min (CLAIMED, v17's estimate).

**Offline proof (`tools/run_tests_v19.sh`, 33 suites):** v18's 32 with `tests/test_helper_cleanup.py` at 7 cases (H3 now
requires receipt false and no marker; H5 a TERM-ignoring helper with a failing `docker rm`, then the real watchdog; H6 / H7
the launcher KILLed while a helper runs, the real watchdog alone, without and with a failing `docker rm`) and
`tests/test_operator_paths.py` at 35 (v18's B5g-B5j, which tested the separate names, replaced by one B5g; P1b on a real
Docker-root directory; P1c four cases on real devices with a real symlinked Docker root); v18's session control on v17
dropped; two fail-first controls added on v18 (`ff_b1_on_v18`: exactly H3, H5, H6, H7 fail; `ff_b2_symlink_on_v18`: P1c's
Sol case fails).

---

## v18's pre-registration (kept as written; section 0 above supersedes it where they differ)

**v18 title:** M0e v18 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the one-build patch rebased onto SGLang 297e54fd, md5 79ee7d9d (written 2026-11-10, `date -u` 21:00 UTC: v17 plus Sol's two v17 QA fixes only; NOT RUN)

## 0. v18: what changes against v17 (this section governs; v17's section 0 below governs everything else)

**Why v18.** Sol's QA of the sealed v17 packet (`serving/m0e_20261110_v17/REVIEW_v17_sol.md`, 2026-11-10 20:36 UTC) was
FIX FIRST with two blocking items; everything else reproduced (28/28 suites, 0 unwhitelisted mutant passes or crashes,
the seals, the base and pins, the log contract on CPU, the deadlines). v18 = v17 + those two fixes only. v17's sealed
files are unchanged (PREREG b1ee1dcd, PINS 11df2856, MD5SUMS e40a8eb3); v17 must not be started.

**The GO carries over (standing rule: a FIX FIRST-fixed version keeps the GO when the patch md5 and the conditions are
the same; recorded in `DECISIONS.log.t3`).** Yannic's decisions of 2026-11-10T20:22:59Z for v17 (AskUserQuestion, yes x3,
as recorded by T3): (1) GO for ONE H200 start of the sealed job, started only after Sol's QA of the sealed packet finds
nothing to fix and the operator prep passes, only while eu-north1 spot < $3/GPU-h, cap 90 GPU-min, any failed condition
back to Yannic; (2) the numerics-only exemption (section 9) GRANTED, exactly the four rules as for v16; (3) keep v16's 20
stage 3 items. v18 has the same patch md5 **79ee7d9d931d8658f699fa49fed5a5e9** and the same conditions: one start, spot
strictly under $3/GPU-h, cap 90 GPU-min, the numerics-only exemption, v16's 20 stage 3 items, and the stage 2b health cap
of 900 s (Yannic, 2026-11-10 19:14 UTC). **Carried over to v18, decided; the start still waits for Sol's QA of the sealed
v18 packet and the operator prep.**

**B1 (Sol, MEASURED): section 2a's helper containers could outlive their timeout and a "verified" cleanup.** v17 ran
the container write test and the base-tree copy as unnamed `docker run --rm` containers under a client timeout; a killed
client leaves the container running, and `cleanup()` checked only C2B / CNAME. **Fix (`box/run_m0e.sh`):**
- both helpers get tracked, unique names in the launcher's scheme, `m0e2aw_<launcher pid>_<epoch>` (write test) and
  `m0e2at_<launcher pid>_<epoch>` (tree copy), written to `00_image/helper_containers.txt` before either starts and to
  `batch_env.txt` (`container_2a_write`, `container_2a_tree`);
- `run_helper` runs each with the client's KILL timeout (`IMG_WRITE` 60 s / `IMG_TREE` 180 s, clipped to the hard end)
  AND a KILL timeout inside the container (the cap minus 5 s), then `helper_gone` removes it by name (`docker rm -f`) and
  requires the daemon to list it no more (`docker ps -a`, gone, not just stopped; up to 5 reads 1 s apart); a helper not
  verified gone fails section 2a (exit 2);
- `cleanup()` runs `helper_gone` for both names on every exit and signal path, records `00_image/helpers_final.txt`, and
  reports cleanup verified only when both are gone; otherwise exit 6 (CLEANUP NOT VERIFIED);
- **`box/operator/session.py`:** its own post-run inspection also requires both helper names (same launcher pid, exact
  scheme) to be absent from the daemon; one still listed, or a record without them, is `CLEANUP_NOT_VERIFIED`: the
  session's exception path (operator_error, exit 90), then HOLD_START restored and the VM stopped, as for any exception.
**B2 (Sol, MEASURED): the Docker-root 45-GiB floor could be skipped** when Docker's filesystem held /var/tmp, the repo or
/tmp. **Fix (`box/operator/remote_preflight.sh`):** one block checks every filesystem against the SUM of the floors of the
paths on it (/var/tmp 100 GiB, repo 5, /tmp 5, Docker's data root 45), so no floor is skipped or counted twice. One
filesystem holding all four, the VM's layout (v16's preflight, 2026-11-09: 285 GB free of 484 GB), needs 155 GiB.

**Time and budget: unchanged.** No deadline moves (`stop_plan.py` is v17's bytes). The helper checks take their time
from the existing slack: section 2a's worst case grows from 1,470 s to 1,780 s (2 x `helper_gone`, at most 5 x (20 + 10
+ 1) s each, inside `LAUNCH_WINDOW`, out of stage 2b's part; a launch at S+300 still ends section 2a by S+2,080, before
S+3,610, so stage 3's 960 s are untouched; `tests/test_stop_plan.py` C3b); `cleanup()`'s two `helper_gone` calls lie inside
the existing 120-s reserve before the hard end, clipped like every cleanup step (a step left without time fails closed:
exit 6). In the normal case each check is one `rm -f` and one `ps` of an absent name (about a second). Rows a-e 78.25 to
84.67 GPU-min and the session's last local command by S+5,170 = **86.17 GPU-min** are v17's (v16's); expected 21.4 to 32.4
GPU-min (CLAIMED, v17's estimate). Cheaper failure path added by B2: the VM with less than 155 GiB free on its one
filesystem is refused by the preflight, before the launch (about 2 to 3 GPU-min).

**Offline proof (`tools/run_tests_v18.sh`, 32 suites):** v17's 28 (the operator-path suite now 34 cases, the image-section
suite 17) plus `tests/test_helper_cleanup.py` (real docker and the pinned image, no GPU: slow helpers past their timeout,
an unremovable helper, a control) and three fail-first controls that reproduce Sol's cases on v17 (B1 helpers, B1 session
inspection, B2 disk floors): each fails on v17 and passes on v18.

---

## v17's pre-registration (kept as written; section 0 above supersedes it where they differ)

**v17 title:** M0e v17 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the one-build patch rebased onto SGLang 297e54fd, md5 79ee7d9d (written 2026-11-10, `date -u` 19:59 UTC: v16's job with only what the new base, image and patch force; NOT RUN)

## 0. v17: what changes against v16 (this section governs; it supersedes every older statement below)

**Why v17.** The organizers moved the serving base on Nov 9 to SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90`
(v0.5.23) and the judge image to `lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f`
(`serving/organizer_snapshot_20261110T1646Z/serving_api.json`, DATA). The final patch was rebased:
`serving/m0e_rebase_297e54fd_20261110/patch.diff`, md5 **79ee7d9d931d8658f699fa49fed5a5e9**, 156,598 B, sha256
`702689da99a74031d12e8ee46035593fd9ffd3856de60a85534a8ecea7aea4cd`. STAGE 1 PASS 2026-11-10T18:45Z, Sol CLEAN
(`serving/m0e_rebase_297e54fd_20261110/STAGES.log`, `REVIEW_sol_r2.md`). Its assembled CUDA is unchanged: sha256
`b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`, tag `738f2613`. `patch.diff` here is that file's
bytes (`tools/seal_v17.py` refuses otherwise). v1 to v16 stay unchanged and must not be started for this patch.

**Yannic's decisions for v17:**
- 2026-11-10 ~19:05 UTC (relayed by T3): build this job. Building starts no VM.
- **2026-11-10 19:14 UTC (yes; relayed by T3), verbatim as relayed:** "the stage 2b server health cap becomes 900 s (was
  600 s) per tiny-model server, because the new image adds a FlashInfer autotune before graph capture (116 s cold
  locally; v16's cold first arm took 397 s). Fold it into the stop plan and keep the job cap <= 90 GPU-min including the
  image pull." **Decided, not pending.**
- **The GO for an H200 start is PENDING.** v16's GO (md5 8c74d628) does not carry over: the patch md5 changed. A start
  needs Yannic's separate GO, the reviews of this sealed packet, stage 1 recorded on 79ee7d9d (done), the eu-north1 spot
  price strictly under $3/GPU-h at start, and the cap below. The numerics-only exemption of section 9 is requested again
  for this md5, exactly as worded there; it is part of that GO and pending with it.

**What v17 changes (each forced by the new base, image or patch, or by the 19:14 decision; everything else is v16's):**

| item | v16 | v17 | where |
|---|---|---|---|
| patch | 8c74d628 (base a55ab7d5) | 79ee7d9d (base 297e54fd) | `patch.diff`; `box/m0e_score.py` `EXPECTED_PATCH_MD5`; `box/stage2b_score.py` `PATCH_MD5` |
| judge image | tag `lmsysorg/sglang:dev-muse-spark-open` (present on the VM) | `lmsysorg/sglang@sha256:f832b5c3...` by digest; absent on the VM, so the launcher pulls it (below) | `box/run_m0e.sh` `IMAGE`, `IMAGE_INDEX`, `IMAGE_CONFIG`; `manifest/image/` |
| base tree | the synced `serving/sglang` (an a55ab7d5 clone) + 3 base originals, exact a55ab7d5 file list | the pulled image's own package `/sgl-workspace/sglang/python/sglang` (the organizers' `base.source`), copied out by a `--rm` container running as the job's user, cut to 297e54fd's git file list (6,062 entries; its 6 extras `_version.py` and five `.so` removed; its 6 symlinks recreated), every one of its 6,056 files md5-checked, then the patch and the 14 patched files' md5s | `run_m0e.sh` section 2a; `manifest/297e54fd_files.txt`, `297e54fd_symlinks.tsv`, `base_297e54fd.md5`, `tree_m0e.md5` (= the rebase's `evidence/tree_m0e.md5`) |
| stage 2b health cap | 600 s per server | **900 s** (19:14 decision): `S2B_HEALTH=900`, scorer `HEALTH_MAX_S = 900.0`, driver default 900 | `run_m0e.sh`, `box/stage2b_score.py`, `box/stage2b_arm.py` |
| stage 2b step-cap sum | 3,520 s | 4,420 s (`STAGE2B_CAP`, v16's formula) | `run_m0e.sh` |
| the launcher window | `STAGE2B_CAP` 3,520 s = stage 2b alone | `LAUNCH_WINDOW` 3,520 s (the same number) for section 2a and stage 2b together; each step is clipped to it | `run_m0e.sh` `HARD_END = launch + LAUNCH_WINDOW + 960`; `box/operator/stop_plan.py` (`STAGE2B_CAP` renamed `LAUNCH_WINDOW`) |
| tiny-model tools | `serving/tools/tiny_muse/` (make_tiny a7bb80bd, st_io 539a6f4b, verify_tiny e816f345, launch_tiny 44852ff7) | `serving/tools/tiny_muse_297e54fd/` (make_tiny f1b88279, st_io 539a6f4b, verify_tiny b9ff570a, launch_tiny 8992c589, and its 5 `ref/` files); `client.py` stays `serving/tools/tiny_muse/client.py` 9d00f2b1 | `run_m0e.sh` `TINYT`, `CLIENTT`; `stage2b_score.py` `TOOLS`, `LAUNCHER`; `stage2b_arm.py` `TINY`, `CLIENT_DIR` |
| tiny model | 5 files (with `draft_config.json`), `MuseSpark1xForCausalLM` | 8 files, `MuseSparkForConditionalGeneration` with tiny vision and audio towers, no `--draft`; `make_tiny.py` and `verify_tiny.py` run with `python3 -I` | `stage2b_score.py` `TINY_FILES`; `run_m0e.sh` setup |
| launch args | the old `launch_tiny.sh` | the new `launch_tiny.sh`: the live args at TP1/EP1, incl. `--mm-feature-transport cpu`, `--enable-hierarchical-cache --hicache-size 1`, `--mem-fraction-static 0.85`, no drafter (so no `--speculative-draft-attention-backend fa4`), no local-only deviation | `serving/tools/tiny_muse_297e54fd/launch_tiny.sh` (pinned) |
| stock base files the scorer expects in the image | a55ab7d5's environ.py, `layers/muse_spark_fp4_moe.py`, `layers/quantization/muse_spark_nvfp4_moe.py` | 297e54fd's `srt/environ.py` 6a95b046, `srt/layers/muse_spark/muse_spark_fp4_moe.py` 3800ab7c, `srt/layers/muse_spark/muse_spark_nvfp4_moe.py` 6d1485fb | `stage2b_score.py` `BASE_MODIFIED` |
| overlay import check | `layers.quantization.muse_spark_nvfp4_moe` | `layers.muse_spark.muse_spark_nvfp4_moe` (moved) | `box/make_overlay_m0e.py:92` |
| stage 3 probe's realprobe | `serving/m0_20261104_realprobe/box/realprobe.py` 29f0846e (its two layer imports no longer exist on 297e54fd: MEASURED `ModuleNotFoundError`) | `box/realprobe_297e54fd.py` 7fc77198: 29f0846e with three lines changed (ROOT names the realprobe dir, so its manifest binding stays; the two moved imports) | `box/m0e_probe.py` `PINS`, `modules()` |
| host preflight | inspects the tag; a container write test; /var/tmp >= 50 GB; a separate Docker root >= 5 GiB | the token audit reads the image's environment from its content-addressed config (`manifest/image/config_f3a303d4.json`, sha256 checked); the image may be absent (Id or a marker printed); no container (the write test moved into the launcher, after the pull); /var/tmp >= 100 GiB; a separate Docker root >= 45 GiB | `box/operator/remote_preflight.sh` |
| sync list | `serving/sglang/python/sglang/`, `realprobe.py`, the old tiny tools | no `serving/sglang`, no `realprobe.py`; the new tiny tools and their `ref/`; `client.py` | `box/operator/SYNC_FILES.txt` |
| `check_pins.sh` | also `md5sum -c` of `serving/sglang`'s base list | that line removed (no longer an input) | `box/operator/check_pins.template.sh` |
| operator session | v16 | v16's code; only the packet path (2 lines) | `box/operator/session.py` |
| offline qualifier (never run, needs an H200) | the old norm import | the moved import (1 line) | `offline/qualify_offline.py:66` |

**Unchanged from v16:** the 20 held-out items and the fetch plan (`manifest/items.json`, `fetch_plan.json`: every rank of
layers 17 and 44, plus L6.r3, L24.r5, L38.r1, L52.r7; v16's stage 3 ran them once as test items and no bound, diagnosis or
design choice has used them); the stage 3 bounds (MAIN 0.130 / 2.70e-3, mixed 2^-4), the five required defects, the
scorers' rules and strict schemas, `flow.sh`, `detached.sh` (path), the idle guard, `verdicts.py`, `stage2b_handoff.py`,
`strict_schema.py`, the stage 2b arms and order, the stage 3 window (960 s), every session deadline, the fuse, the price
gate and the stop sequence. No bound was widened and no check dropped; the health cap is Yannic's decision above.

**Section 2a of the launcher (new; `box/run_m0e.sh`, after the idle guard is set and the cleanup traps are armed, before
the GPU lock and stage 2b):**
1. `docker image inspect` of the digest reference: present only if its Id is the amd64 config `f3a303d4...` (a classic
   store; the VM's v16 record shows the config Id for the old image) or the index `f832b5c3...` (a containerd store), and
   its repo digests name `lmsysorg/sglang@sha256:f832b5c3...`.
2. Absent: /var/tmp must have 100 GB free (`IMG_FREE_GB`), then ONE `docker pull` by digest, bounded by `IMG_PULL` =
   900 s (clipped to the hard end), then the same identity read-back. Any failure: exit 2.
3. Then /var/tmp >= 30 GB (v16's floor); the image's environment has no HF token variable (the preflight's predicate);
   a `--rm --network none --user <job user>` container writes and removes a file in the results dir.
4. The base tree as in the table; then the patch; then `tree_m0e.md5`.
Every docker call is bounded; their caps sum to 1,470 s at most (`tests/test_stop_plan.py` C3b). Exit 2 at any refusal,
before any GPU work; the session then fetches and stops as for any launcher exit.

**Time and budget (v17; the arithmetic is MEASURED, durations CLAIMED unless marked):**
- **The bounded rows do not move.** Every session deadline is v16's number (`stop_plan.py`: box hard end S+4,570, polls to
  S+4,600, recovery S+4,660, attempt 2 S+4,790, fuse S+4,840, watching ends S+5,080; `tests/test_stop_plan.py` C2b):
  rows a-e 78.25 / 80.40 / 81.15 / 83.67 / **84.67** GPU-min; the session's last local command by S+5,170 = **86.17 GPU-min,
  the cap of this job, below Yannic's 90 by 3.83**, with the pull and the 900-s health cap inside it.
- **How they fit:** the 3,520-s window now holds section 2a (at most 1,470 s) and stage 2b (caps summing to 4,420 s). The
  launcher already clips every stage 2b step to the window (v16's code: `T2B_END` at most `HARD_END - 960`, an arm is not
  run with less than its minimum, setup steps clipped to the arms' end). A step left without time fails closed: stage 2b
  FAIL, no stage 3, exit 20. Stage 3 keeps its full 960 s on every path (section 2a ends by S+300+1,470 = S+1,770 at the
  latest, before S+3,610).
- **What fits (window from a launch at S+104 as MEASURED in v16, to S+3,610 = 3,506 s; the setup, warm-arm, teardown
  and stage 3 times are v16's MEASURED ones):**
  - the pull at its full 900-s cap AND the cold first arm at its full 900-s health cap (1,160 s with clients, proof and
    stop) AND two warm arms as in v16 (96 / 98 s) AND setup 73 s: about 900 + 30 + 73 + 1,160 + 194 + 6 = 2,363 s: fits;
  - every arm at the full 900-s health cap (3 x 1,180 s with margins and gates) with no pull: 30 + 650 + 3,540 > 3,506:
    does NOT fit; the last arm is clipped or not run, stage 2b fails closed;
  - so two cold servers at the full cap fit only when the pull and setup are short. CLAIMED: the patched and second stock
    servers start warm in the same container, as in v16 (79 / 81 s); the new image's FlashInfer autotune cache is in the
    container too (the local rehearsal's warm servers were healthy in 21-43 s with caches kept).
- **Expected (CLAIMED):** v16's measured session 953 s (15.88 GPU-min) plus the pull (4 to 8 min: 11.79 GB compressed /
  about 32.4 GB unpacked are new, MEASURED from the registry manifests and the image's layer sizes; a 23.9-GB pull of the
  old image on an H200 VM of the same provider took about 8 to 9 min, extraction-bound, MEASURED
  `h200/results/rental_mirror/20261027_083818/go.log`) plus section 2a's other steps (about 0.5 min) plus the cold arm's
  autotune (1 to 4 min; 116 s on the RTX 5070 Ti) plus, if the warm arms re-run it, up to 4 min more: **21.4 to 32.4
  GPU-min** ($1.07 to $1.62 at the $3 ceiling). Cheaper failure paths: the pull refused or the image not the digest,
  about 3 to 19 GPU-min depending on how long the pull ran.
- **Disk (MEASURED 2026-11-09 13:20Z, v16's preflight):** the VM's root filesystem (also /var/tmp, /tmp, the repo and
  Docker's root) had 285 GB free of 484 GB. The new layers need about 32.4 GB plus up to 11.8 GB of downloads during
  the pull; then the 25-GB weight scratch and 3-GB tiny model. The old image stays (no deletion).

**Pins (`PINS_m0e.md5`, v16's list with the forced changes):** this prereg and the patch; the box scripts (now with
`box/realprobe_297e54fd.py`); `session.py`, `stop_plan.py`; the manifests (items, fetch plan, tree, the 297e54fd file
list, symlinks and md5s, the image index, amd64 manifest and config); the five stage 2b tools (four new, `client.py`) and
the five `ref/` files `make_tiny.py` reads; the reused pins of v2 apart from `realprobe.py` (no longer read) and
`sglang_base_tree.md5` (no longer an input). `MD5SUMS_m0e` covers this directory except `REPORT.md`, `STAGES.log`,
`DECISIONS.log.t3` and `tests/out/`.

**Offline proof (`tools/run_tests_v17.sh`, one runner, 28 suites; REPORT.md):** stage 1's suites on the patch; every v16
suite on v17's bytes; the new section 2a under stubs (16 cases, every refusal); a dry run in the real image f832b5c3 on
CPU (section 2a with the real docker, the overlay, the stage 3 probe's realprobe calls incl. `publish_judge()`); and
fail-first controls showing v16's pins refused against the new patch, base and tools.

**Not covered offline (first seen on the H200):** the pull's real time and the VM's Docker store; the new image's server
start on an H200 (autotune, graph capture, HiCache with `--hicache-size 1`); the patch's admission in a live server
(the `[fast-moe]` refusal and summary lines are CLAIMED from source, as the tiny-model REPORT says); every stage 3
number on 297e54fd's stock reference (its finalize is now one Triton kernel at T < 32; the CPU interpreter rounds
differently, so the GPU result is first seen here).

**Reading the rest of this file:** sections 1 to 10 are v16's text, kept as written (history and the unchanged rules).
Where they name a55ab7d5, the tag `dev-muse-spark-open`, `serving/sglang`, md5 8c74d628, a 600-s health window, a
3,520-s stage 2b cap or the old tiny_muse tools for make_tiny / verify_tiny / launch_tiny, section 0 replaces them.

---

## v16's pre-registration (history, kept as written)

**v16 title:** M0e v16 box job, stage 2b (tiny model) then stage 3 (real weights) ONLY, on the one-build patch 8c74d628 with the restored self-test calls (written 2026-11-09, `date -u` 12:36:36 UTC: v14's mandatory path with every report-only step removed, Yannic's decision F; NOT RUN)

**What this is.** One sealed job for one VM session (one start) on one H200, following `serving/tools/STAGES.md`, pinned at md5
423953bf33c22c608fd038c094aba3ed:
- **Stage 2b runs first.** The job stops there if it fails.
- **Stage 3** is the v2 smoke test's Part B on the one-build patch (section 5): at least 20 held-out (layer, rank)
  items, no false fallback, every planted defect caught, no crash or nonfinite output (STAGES.md stage 3), with v2's
  main-build defects and bounds (0.130 / 2.70e-3) and mixed bound (2^-4) unchanged. Each item runs the iso1024 batch
  twice, as the patch's self-test does: as 32 runner calls of 32 rows (`t32`), then as one call (`main`); both runs and
  their planted defects are judged by the main bounds. There is no Part A and no finalizer (v13). Its scorer rejects
  records that cannot be real (section 5); v7 made that a strict schema check at load.
- **The patch** is `patch.diff`, md5 **8c74d628c594bf6cc44854312005b360** (156,623 B, sha256
  `c50d52cc14a45f87e28ca948c088f8136808250d13f01252ad8983bdc52b339b`), byte-identical to
  `serving/m0e_reshape_20261109_v4/patch.diff` (`tools/seal_v16.py` refuses otherwise). These are the scored bytes: no
  pre-run / finalized pair. Assembled CUDA sha256 `b3a158cece92cfef99bc788c259fa288966034465a9573259c8c95c32bff1ab9`,
  extension-name tag `738f2613`. **Stage 1 on these bytes is T3's to record** (STAGES.md: new bytes restart at stage 1);
  T3 checked CLEAN and the apply to a55ab7d5 at 09:27 UTC, and this packet's own stage 1 commands passed (REPORT).
- **v1 to v15 stay unchanged** and must not be started.
- **Yannic's decision (F), 2026-11-09 about 12:35 UTC (AskUserQuestion; relayed by T3, recorded at `date -u` 12:36:36 UTC),
  verbatim as relayed:** "Decision (F): the main box job runs ONLY stages 2b + 3 on the final patch 8c74d628. The decode
  rows and the companion GPU test move to a separate, later, report-only job on its own H200 start." **Decided, not
  pending.**
  - **Why** (as relayed): Sol's re-check of v15 (`serving/m0e_20261109_v15/REVIEW_v15_sol.md`) was FIX FIRST again, with
    both findings in the report-only machinery (a failed archive recovery deleted correct verdict inputs; the companion's
    optional setup had no time limit and could consume cleanup time). Sol found no issue in the mandatory stage 2b + 3
    path in v14 or v15.
  - **So v16 is v14's mandatory path** with all report-only machinery removed: no decode rows, no decode process, no
    archive / restore, no companion step or tree build, no sync of the companion's files, and the mutation test's
    whitelist rules for them removed. `tools/seal_v16.py` proves it file by file (REPORT section 3):
    - a file is v14's bytes apart from the packet path;
    - or v14's text with characters deleted only (a character subsequence, with the pinned number removed), every
      deletion a report-only line or clause;
    - or, where v14's change was report only, v13's bytes (`tests/mutation_scorers.py`, `box/operator/SYNC_FILES.txt`),
      or the reshape builder's copy (`tests/dryrun_probe_cpu.py`, `tests/schema_vs_dryrun.py`).

    The scorer's `load` / `load_items` / `final` are v13's code (Part B's strict loading).
  - **The separate report-only job** is a plan only, not built: `REPORT_ONLY_JOB_PLAN.md` beside this file. T3
    commissions it after this job has run.
- **Yannic's GO for v16, recorded as decided for patch md5 8c74d628c594bf6cc44854312005b360:** the GO below (v14's)
  carries over under the standing carry-over rule: the same patch md5 and the same conditions (sealed, Sol's narrow
  re-check finds nothing to fix, stage 1 recorded on 8c74d628, spot strictly under $3/GPU-h, cap 90 GPU-min, the
  numerics-only exemption). Stage 1 on 8c74d628 was recorded by T3 at 2026-11-09T11:06:57Z
  (`serving/m0e_20261109_v14/STAGES.log`) and stays valid: the patch bytes are unchanged. **Decided, not pending.**
- **History, v15 (sealed 2026-11-09 12:02:35 UTC) and v14 (sealed 10:52:19 UTC):** both superseded before any start.
  - Sol's re-checks of v14 (11:21 UTC) and v15 (12:23 UTC) were each FIX FIRST on the report-only additions only.
  - The v14 text below describes v14 and keeps its report-only parts as history; none of them is in v16.
- **History: what v14 changed against v13: the re-pin to the one-build patch with the restored self-test calls** (Yannic's
  decision after Opus's final review of the reshape, 2026-11-09; the builder's handoffs
  `serving/m0e_reshape_20261109_v3/BOXJOB_HANDOFF.md`, REPORT.md, tests/README.md, and
  `serving/m0e_reshape_20261109_v4/BOXJOB_HANDOFF.md`):
  - **The patch:** v3 (cc8c9b82) restored the self-test's 32-row single-expert calls and the T8 empty-route launch on
    the one build, judged by the main bounds, and added an Apache section 4(b) notice to `runner.py`. v4 (8c74d628) adds
    three comment lines, a derivation notice, to the license header of `csrc/wgs_api.h`, which the build strips. v4's
    compiled input is byte-identical to v3's (CUDA text, stripped C++ text, extension names, `load_inline` calls;
    `serving/m0e_reshape_20261109_v4/evidence/compiled_input_v3_vs_v4.json`, checked by `tests/prove_device_code.py`).
  - **Identities:** the patch md5, size and sha256; the CUDA sha256 `b3a158ce...` (v13: `2a541f34...`); the sha1 tag
    `738f2613` (v13: `2f21aa7a`) and the extension names `sgl_muse_wgs_moe_738f2613_..._sm90a`; five md5s of the 14-file
    inventory (`manifest/tree_m0e.md5`: `__init__.py`, `csrc/wgs_api.h`, `csrc/wgs_pipeline.cuh`, `runner.py`,
    `selftest.py`); stage 2b's `PATCH_MD5`. Unchanged: the define tuples, the entry point `wgs_moe_forward`, the build
    child `wgs_build_child` / `WGS_BUILT`, the other nine file md5s.
  - **The self-test's launch order** (patch side): T8 and T40 without local routes, then 32 calls of 32 rows, then one
    call of 384/384/256, then (once per build) the mixed check. Admission log tokens `t1024:` (was `main:`) and `t32:`;
    new error texts (`iso1024 in one call, ...`, `iso1024 in 32-row calls, ...`).
  - **Records** (section 5): the path sequence 32 x `["main", 32]` then main 384/384/256 (one extension, so every launch
    is labelled `main`); the clean record `{t32, main}`; ten defect records per item (five defects x {main, t32}); all
    judged by `MAIN_BOUNDS`. The probe runs `t32` as 32 runner calls of the item's 32-row blocks.
  - **Comments only** (`tools/seal_v14.py` checks it): `box/flow.sh` and `box/run_m0e.sh` lose their stale Part A
    mentions (`run_m0e.sh` also carries the new CUDA pin and its message); `tests/test_idle_guard.py` explains its "v12"
    label (this packet's guard, v12's bytes) in a comment. Apart from that, the two shell files change only inside the
    marked report-only blocks below (three code lines in all).
  - **Docs:** `PR_DESCRIPTION.md` and `DESIGN_m0e_selftest.md` rewritten for the one-build patch with the restored checks,
    including the basis of the two width heuristics (the `p.M <= 64` pacing, from upstream; the cost tables fitted
    upstream at 96..256 tokens, the phase-A table then taken from an upstream tuner run).
  - **Two REPORT-ONLY additions (v14's section 10; Yannic, 2026-11-09), neither a verdict input (REMOVED in v16,
    decision F):**
    - the decode-width rows: T = 1 and T = 8 per Part B item against the item's FP64 reference, and the t32 / t1024
      margins reported apart (Opus's final re-check of 8c74d628, notes N2 and N3);
    - the companion SM90 GPU regression test, after both verdicts, in its own container (Sol's final re-check of
      8c74d628, FIX FIRST on that one item).
  - **Unchanged (`tools/seal_v14.py` refuses otherwise):** the items and fetch plan, the idle guard and its tests' code,
    the operator session, the stop plan, the deadlines, the fuse, the price gate, `detached.sh`, the schema module, the
    stage 2b producers and their tests; every other file is v13's apart from the packet path (REPORT section 3 lists the
    changed, marked, comment-only and new files).
  - **Operator preparation (SESSION_DIFF.md "Preparation"):** v13's two required steps, kept.
- **Yannic's GO for v14, recorded as decided for patch md5 8c74d628c594bf6cc44854312005b360** (relayed by T3 in the
  v14 brief and the final-md5 message of 2026-11-09, received before `date -u` 09:32 UTC), as relayed: "Yannic's GO
  applies to the reshaped one-build patch under the same conditions: sealed, a narrow Sol re-check finds nothing to fix,
  stage 1 recorded, spot < $3, cap 90 GPU-min, numerics-only exemption. The standing carry-over rule covers fixed
  versions for that md5." **Decided, not pending:** one H200 start for stages 2b + 3 of this job, once the job is
  sealed, Sol's narrow re-check finds nothing to fix and T3 has recorded stage 1 on 8c74d628; spot strictly under
  $3/GPU-h; cap 90 GPU-min; the numerics-only exemption (section 9). Decisions A-E of the v7-v12 harness stay (below).
- **History: Yannic's decisions on the report-only additions, 2026-11-09 (AskUserQuestion; relayed by T3), as relayed
  (decision F moves both to a separate job):**
  - about 09:45 UTC: "Opus's final re-check of 8c74d628 is SUBMIT-READY ... Its notes 2 and 3 become report-only additions
    to stage 3. Neither may change any verdict": decode-width rows at T = 1 and T = 8 per Part B item (values and fractions
    of the MAIN bounds, finiteness; never in the PASS/FAIL logic; a nonfinite or out-of-bound value is a finding for
    Yannic, never a verdict), and the t32 margins reported apart from t1024, per item and as a min/max summary;
  - about 09:55 UTC: "Sol's final re-check of 8c74d628 ... is FIX FIRST on one item: the companion SM90 GPU regression
    test has never run. Yannic wants it run in the same H200 session, as a REPORT-ONLY step, after stages 2b and 3", with
    the GPU_RUN.md CPU command too; no effect on verdicts; not run if stage 2b or stage 3 failed; inside the existing
    deadlines with its own hard timeout; within the 90 GPU-min cap.
  **Decided, not pending.** They add work inside the same GO (section 7 re-derives the budget; the deadlines do not move).
- **History, v13 (1f448599, sealed 2026-11-09 01:20 UTC):** superseded by v14 before any start (no v13 results dir
  exists under `h200/results/`). Its GO and change list are kept below.
- **History: what v13 changed against v12** (the re-pin to the one-build patch 1f448599; v13's own text follows):
  **What this is.** One sealed job for one VM session (one start) on one H200, following `serving/tools/STAGES.md`, pinned at md5
  423953bf33c22c608fd038c094aba3ed:
  - **Stage 2b runs first.** The job stops there if it fails.
  - **Stage 3** is the v2 smoke test's Part B on the one-build patch (section 5): at least 20 held-out (layer, rank)
    items, no false fallback, every planted defect caught, no crash or nonfinite output (STAGES.md stage 3), with v2's
    main-build defects and bounds (0.130 / 2.70e-3) and mixed bound (2^-4) unchanged. v13 removes Part A (the small-build
    calibration) and the finalizer: the patch has no small build and no `SMALL_BLOCK_BOUNDS`. Its scorer rejects records
    that cannot be real (section 5); v7 made that a strict schema check at load.
  - **The patch** is `patch.diff`, md5 **1f44859940ceed1bb555e70858339aac** (155,107 B), byte-identical to
    `serving/m0e_reshape_20261109_v2/patch.diff` (`tools/seal_v13.py` refuses otherwise). These are the scored bytes: no
    pre-run / finalized pair any more. Assembled CUDA sha256 `2a541f3405c19f8a09da6bca6407dd7f4b99b2bd67ec5c11d5c0c62350d344d7`.
    **Stage 1 on these bytes is T3's to record** (STAGES.md: new bytes restart at stage 1); this packet's own stage 1
    commands passed (REPORT).
  - **v1 to v12 stay unchanged** and must not be started.
  - **What v13 changes against v12: the re-pin to the one-build patch** (Yannic's reshape before the first scored run,
    2026-11-09; the builder's handoff `serving/m0e_reshape_20261109_v2/BOXJOB_HANDOFF.md`, REPORT.md and tests/README.md):
    - **Identities (handoff section 1):** the patch md5, the CUDA sha256 `2a541f34...` and sha1 tag `2f21aa7a`, the define
      tuples (SC6 `-DWGS_PRMT_SCALES=1 -DWGS_SC6_SCALES=1`, PRMT `-DWGS_PRMT_SCALES=1`, LUT none), the extension names
      `sgl_muse_wgs_moe_2f21aa7a_..._sm90a`, the entry point `wgs_moe_forward`, the build child `wgs_build_child` /
      `WGS_BUILT`, the 14-file patched inventory (`manifest/tree_m0e.md5`; `csrc/wgs_common.cuh` and `csrc/wgs_pipeline.cuh`
      renamed) and stage 2b's `PATCH_MD5`.
    - **Removed (handoff section 4):** Part A (stage `10_part_a`, `m0e_probe.py part_a`, `m0e_score.py part-a`, its
      artifact, the NOT SEPARABLE verdict and exit 5), the Part B bounds hand-off, the finalizer (`tools/finalize_bounds.py`,
      `tests/test_finalizer.py`) and the four Part A items with their 31 fetch entries (3,623,921,664 B).
    - **Records (handoff section 5):** one build per record (one define list, one name, sequence main 384/384/256, a
      `main`-only clean record, five `main` defect records, a warm-up `built` of one time, gates without `small`).
    - **Probe fix beyond the handoff's copy:** the build label uses a local mapping of the one define tuple. The builder's
      CPU-test copy passed `fast.defines[0]` (one define string, not the tuple) and would label every build LUT; v13 passes
      the tuple (`tests/prove_device_code.py` checks the label for all three families).
    - **Unchanged (`tools/seal_v13.py` refuses otherwise):** the idle guard and its tests, the operator session, the stop
      plan, the deadlines, the fuse, the price gate, `flow.sh`, `detached.sh`, the schema module, the stage 2b producers and
      their tests; every file but the 19 listed in REPORT section 3 is v12's apart from the packet path.
    - **Operator preparation (SESSION_DIFF.md "Preparation"):** two required steps added from the v12 session's lessons.
  - **Yannic's GO for v13, 2026-11-09 ~00:20 UTC (relayed by T3, received at `date -u` 00:43:56 UTC), as relayed:** "one
    H200 start for stages 2b + 3 of this patch. It applies once three things hold: the re-pinned job is sealed, a narrow
    Sol re-check finds nothing to fix, and T3 records stage 1 on these bytes. Limits: spot < $3/GPU-h, cap 90 GPU-min,
    numerics-only exemption as before." **Decided, not pending.** Decisions A-E of the v7-v12 harness stay (below).
- **Yannic's decision E, 2026-11-08 (AskUserQuestion; relayed by T3, received at `date -u` 18:03:27 UTC), verbatim:**
  "During a session nothing but this job writes in ~/okc_dev on our VM. The stale-flag step simplifies to: under the
  lock, if the flag is a regular file older than the current boot, delete it. Timing windows are judged against that
  rule; it also covers the end-of-job flag delete (residual R6)."
  It is the idle guard's threat model (section 1).
- **What v12 changes against v11, and nothing else: an exact byte grammar for btime** (Sol's re-check of v11,
  `serving/m0e_20261105_v11/REVIEW_v11_sol.md`, FIX FIRST, one blocker; the v10 issue confirmed closed):
  - **The finding:** v11 split `/proc/stat` with `str.splitlines()`, which also breaks lines at `\v`, `\f`, `\x1c`-`\x1e`,
    U+0085, U+2028 and U+2029. An extra field after such a character became a separate "line", so a three-field btime
    record looked like two fields. Sol's eight synthetic cases each deleted a flag of the current boot.
  - **The fix closes the class with one grammar, not more filters** (`box/idle_guard.py` `boot_time`, T3's spec):
    - read `/proc/stat` as bytes, and split ONLY on `b"\n"`;
    - a line is a btime candidate if its first ASCII-whitespace token (`bytes.split()`) is `b"btime"`;
    - exactly one candidate in the whole file;
    - that line must fullmatch `rb"btime [0-9]{1,20}"`: exactly one ASCII space, ASCII digits only, nothing else (no CR,
      tab, VT, FF, NUL or trailing space);
    - `int()` of the digits must be > 0;
    - any other condition, or any exception, is None: the start refuses with the flag untouched.
  - Tests: `tests/test_idle_guard.py` D6c (Sol's eight separators, CR, CRLF, NUL, a trailing space, an all-zero value, 21
    digits, two candidates of which one is valid) and D12 (positive controls: T3's real-format bytes, this PC's own
    `/proc/stat`). They fail first on v11's code where v11 is wrong (`REPORT.md` section 2).
  - **One v11 expectation changes, because the grammar reads only the btime record:** v11's D6b "a byte that is not
    UTF-8" (on another line) refused, because v11 decoded the whole file. v12 does not decode, so that byte no longer
    matters: the case now puts the byte inside the btime record (refuses), and D12 checks that a non-UTF-8 byte on another
    line parses.
  - Everything else is v11's bytes apart from the packet path; `tools/seal_v12.py` refuses otherwise. Only
    `box/idle_guard.py`, `tests/test_idle_guard.py` and the docs may differ (`box/run_m0e.sh` stays path-only, so its
    comment header still names v10).
- **What v11 changed against v10: ONE fix within decision E** (Sol's re-check of v10,
  `serving/m0e_20261105_v10/REVIEW_v10_sol.md`, FIX FIRST, one blocker):
  - **The finding:** v10's `boot_time()` kept only lines starting with the literal `btime ` (a space). A second btime
    record written with a tab, leading whitespace or no value was not seen, so "exactly one" passed on the wrong row.
    With Sol's bytes `b"btime 1794166548\nbtime\t1793964981\n"`, `start()` returned 0, took the wrong boot time and
    deleted a flag of the current boot.
  - **The fix** (`box/idle_guard.py`; Sol's smallest-fix direction, T3's spec):
    - every line whose first whitespace-delimited token is exactly `btime` is a candidate, also one with no value;
    - there must be exactly one, with exactly two fields;
    - its value must be ASCII digits only (`re.fullmatch(r"[0-9]+", v)`; `str.isdigit()` would also take Unicode
      digits) and greater than 0;
    - anything else, and any error reading or decoding the file, means no boot time, so the start refuses.
  - **No unexpected error escapes decision D.** `boot_time()` returns None on any error. `stale_flag()` builds its log
    record before the unlink, and turns any unexpected error into a refusal (the flag is untouched if the error came
    before the unlink).
  - Tests: `tests/test_idle_guard.py` D6b (Sol's three duplicates, two Unicode-digit values, a duplicate with extra fields,
    a non-UTF-8 byte) and D11 (an error injected inside D before its unlink); all fail first on v10's code where v10 is
    wrong (`REPORT.md` section 2).
  - Everything else was v10's bytes apart from the packet path; `tools/seal_v11.py` refused otherwise. Only
    `box/idle_guard.py`, `tests/test_idle_guard.py` and the docs may differ (`box/run_m0e.sh` is now path-only too, so its
    comment header still names v10).
- **What v10 changed against v9: decision E** (Sol's re-check of v9,
  `serving/m0e_20261105_v9/REVIEW_v9_sol.md`, FIX FIRST, found two more windows in decision D's private-directory
  handling; both need another program renaming entries in `~/okc_dev` between two guard steps, which decision E rules
  out of scope):
  - decision D is a plain unlink under the lock (section 1). The private directory, the `renameat2` / ctypes code and the
    put-back are gone; R11 goes away;
  - `tests/test_idle_guard.py`: the cases that need a second writer (v8's D7, v9's E1-E10 and S1a) become OUT OF SCOPE rows
    (printed, not counted); D8 becomes a SIGKILL just before and just after D's unlink; a new source check S6;
    `tests/test_d_interleave.py` is dropped (its v9 evidence stays in the v9 packet);
  - comment lines of `box/run_m0e.sh`, the path rename v9 -> v10, `tools/seal_v10.py`, and the docs.
  - Everything else is v9's bytes apart from the packet path: both scorers (with v9's sealed stage 2b limits, which Sol
    confirmed closed), the schemas, the patch, every deadline, the fuse, the price gate and the budget.
    `tools/seal_v10.py` refuses otherwise and keeps v9's checks against v8, v7, v6 and v2.
- **What v9 changed against v8: the fixes for Sol's narrow re-check of v8**
  (`serving/m0e_20261105_v8/REVIEW_v8_sol.md`, FIX FIRST, three blocking findings):
  - **Findings 1 and 2** (decision D's move aside and its put-back could overwrite, delete or replace an entry the job
    did not create): decision D now moves only with `renameat2(RENAME_NOREPLACE)` into a fresh private directory,
    verifies the moved inode through a held fd, puts a mismatch back only with `RENAME_NOREPLACE` (or leaves it in the
    private directory, reports it and refuses), and deletes nothing but the verified private slot (section 1). The
    contract: no step overwrites or replaces an existing entry.
  - **Finding 3** (stage 2b judged readiness against a cap read from the arm record): the stage 2b scorer now holds the
    launcher's limits as sealed constants (health window at most 600 s and at least 60 s, in whole seconds; clients 60 s;
    stop 90 s), and an arm record whose caps fall outside them is a finding (section 2). A sweep of both scorers for any
    other limit, threshold, cap or expected value read from a record found no other site that decides a verdict
    (`REPORT.md` section 3).
  - Tests: `tests/test_idle_guard.py` E1-E10 and S1a; the new `tests/test_d_interleave.py` X0-X7, which runs the same
    cases on v8's guard; `tests/fixtures_stage2b.py` H1-H12 and L1-L4; `tests/fixtures_scorer.py` L5-L7.
  - Comment lines of `box/run_m0e.sh`; the path rename v8 -> v9; `tools/seal_v9.py`.
  - The patch, every deadline, the fuse, the price gate, the budget, the stage 3 scorer, the schema module,
    `verdicts.py`, the producers, `flow.sh` and `stop_plan.py` are v8's bytes (`session.py` is v8's apart from its
    paths); `box/stage2b_score.py` differs from v8's only in its sealed limits, `arm_schema` and `arm_problems` (AST).
    `tools/seal_v9.py` refuses otherwise, and keeps v8's checks against v7, v6 and v2.
- **What v8 changes against v7, and nothing else: Yannic's decision D** (below), in the guard's start path
  (`box/idle_guard.py`), with its fixtures (`tests/test_idle_guard.py` D1-D10), the path rename v7 -> v8, comment lines of
  `box/run_m0e.sh` and `box/flow.sh`, and `tools/seal_v8.py`. The patch, every deadline, the fuse, the price gate, the
  budget, both scorers, the schema module, `verdicts.py`, the producers and `stop_plan.py` are v7's bytes (`session.py`
  is v7's apart from its paths); `tools/seal_v8.py` refuses otherwise, and keeps v7's checks against v6 and v2.
- **Yannic's decision D, 2026-11-08 (AskUserQuestion; relayed by T3, received at `date -u` 13:37:43 UTC), verbatim:**
  "Before the guard starts, delete the flag only if it is a regular file last modified before the VM's current boot, so
  no process alive now can own it, and log that. In every other case it still refuses, as now."
- **History: the GO carried over to v8 to v12** under Yannic's standing carry-over rule (decision C's conditions); v12
  ran once on 2026-11-08 (stages 2b and 3 PASS on 6afbe2f6, `serving/m0e_20261105_v12/STAGES.log`). v13 and v14 each
  have their own GO (above).
- **History, v4 to v6** (each a FIX FIRST round on the harness): v4 fixed Sol's v3 review (stage 3 record validation,
  the stage 2b package proof, idle-flag fallbacks, the stop envelope, the container inspection); v5 fixed Kimi's v4 review
  (a transactional idle guard, process-record keys, the TreeCore `.so`, a recorded null mutant, an absent-versus-null
  sweep); v6 fixed Kimi's v5 re-check (owner read-back, partial rollback, `pythonpath_given`, a truthiness sweep). Sol's
  narrow re-check of v6 (`serving/m0e_20261105_v6/REVIEW_v6_diff_sol.md`) found six more blocking holes: four in the
  guard's owner / state / releaser machinery, two in the scorers' handling of malformed records. Each round found new holes
  (3, 3, 6), so Yannic changed the method for v7.
- **What v7 changes against v6, and nothing else:**
  - **Decision A:** a minimal idle guard, `box/idle_guard.py`, replaces `box/idle_guard.sh` (section 1). The launcher
    and the session call it; the session's one release call names the results dir.
  - **Decision B:** strict schema validation at load in both scorers (`box/strict_schema.py`, used by
    `box/stage2b_score.py` and `box/m0e_score.py`; sections 2 and 5), with Sol's v6 findings 5 and 6 fixed, and an
    automated mutation test (`tests/mutation_scorers.py`).
  - Tests: `tests/test_idle_guard.py` rewritten from the new contract; new named fixtures in `tests/fixtures_scorer.py`
    and `tests/fixtures_stage2b.py`; new `tests/mutation_scorers.py` and `tests/schema_vs_dryrun.py`; the passing
    fixtures are now producer-complete; `tests/test_stop_plan.py` detects the new release call.
  - Two comment and docstring lines of `box/operator/stop_plan.py` name the new guard; its code is v6's (AST-identical
    apart from docstrings, `tools/seal_v7.py` refuses otherwise). `session.py` differs from v6's only in its paths and
    the release call.
  - The path rename v6 -> v7.

  No producer changes: `stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_handoff.py` and `m0e_probe.py` are v6's bytes
  (the probe v2's). The operator's deadlines, the fuse, the price gate and the budget rows are v4's (= v5's, v6's).
- **Yannic's decisions, 2026-11-08 (AskUserQuestion), recorded verbatim as T3 relayed them:**
  - **(A) Minimal idle guard.** "Replace the transactional guard with a minimal one: refuse if any flag already exists;
    create its own regular file; refresh it while the job runs; delete it at the end; no owner, state or releaser
    machinery. Any leftover flag then relies on the PC-side stop plan, the independent stop fuse (both of which stop the
    VM anyway) and the STOP_NOT_CONFIRMED alert."
  - **(B) Strict schema validation in both scorers** (`box/stage2b_score.py` and `box/m0e_score.py`). "Every record the
    verdict reads is checked ONCE at load against a strict schema: required keys; exact types (bool never counts as int
    or float); value domains: finite, nonnegative where the producer can only write that, 32-hex md5 strings, nonempty
    inventories, list element types, path strings, and so on; duplicate JSON keys rejected (object_pairs_hook). Anything
    else is INCOMPLETE, or FAIL where the rule text says FAIL. Decision code then reads only validated data. Take the
    schemas from the PRODUCERS (m0e_probe.py, stage2b_arm.py and the launcher) and from the rule text, not from the
    scorers. Add an automated mutation test. For every leaf and container field in every record of the passing fixtures,
    apply: delete, None, True, False, "", [], {}, 0, -1, NaN, inf, a wrong-type string, and an extra or duplicate element.
    Run the FULL scorer on each, and require that no mutation still scores PASS. The only exceptions are an explicit,
    justified whitelist (e.g. diagnostic-only fields). Report the counts per scorer and the whitelist. Include every
    reproduction from all three reviews as named fixtures, especially Sol's v6 findings 5 and 6."
  - **(C) GO for v7.** "Yannic's H200 GO carries over to v7 with the same conditions: v7 sealed; a narrow re-check by Sol
    finds nothing to fix; stage 1 recorded by T3; spot under $3/GPU-h; a cap of 90 GPU-min for ONE start; the
    numerics-only exemption (PREREG section 9) granted." **Decided, not pending.**
  - Earlier decisions stand as recorded: the GO of 2026-11-08 ~10:12 UTC for one H200 start (v5, carried to v6 at 11:05:16
    UTC, `serving/m0e_20261105_v6/DECISIONS.log`), the exemption (section 9), and the report-only offline qualifier add-on,
    which is not part of v7 and changes nothing here.
- **Before a start of v16, it needs:** the seal; Sol's narrow re-check finding nothing to fix; stage 1 on 8c74d628
  recorded by T3; the operator preparation steps (SESSION_DIFF.md, including v13's two); a fresh price strictly
  under $3/GPU-h, which the session's price gate enforces in code. The stale `NO_IDLE_SHUTDOWN` flag
  the box most likely holds (section 1, "Stale flag") is deleted by decision D on the next start, as it predates that
  boot; anything else at the path still refuses and wastes the start.
- Seals: `PINS_m0e.md5` and `MD5SUMS_m0e` in this directory, made by `tools/seal_v16.py` only after every test has run on
  the final bytes.

**Labels:** MEASURED = a named record or command. CLAIMED = an estimate, with its basis.

## 1. Order of the job (`box/flow.sh`, run by `box/run_m0e.sh`)

1. **Preflight**, as v2: pins, the a55ab7d5 base list, H200, Docker, image, at least 30 GB free on `/var/tmp`, a fresh
   results dir, the patched tree. The tree is rebuilt from the pinned a55ab7d5 base (section 5). Then the GPU lock.
2. **Stage 2b** (section 2): setup, then the arms stock_a, stock_b and patched. Each arm is gated by the stage 2b scorer,
   and a failed gate ends stage 2b with no later arm. Then the teardown and handoff record, then the stage 2b final scorer.
3. **Stage 3 starts only if** the stage 2b scorer prints `STAGE 2 PASS`, all three arms ran, and the handoff check before
   stage 3 is clean (section 3). Otherwise:
   - no weights are fetched;
   - no stage 3 container starts;
   - there is no warm-up or Part B (there is no Part A since v13);
   - `30_stage3/not_run` holds the reason.
4. **Stage 3**: the warm-up, then Part B on the one build, each item's iso1024 batch as 32 x 32-row calls and as one
   call (section 5), with section 5's record validation.
5. **Cleanup**, as v2, covering both containers and the scratch; then **two separate verdicts** (`box/verdicts.py`, section 4).
6. **Nothing else** (v16, decision F): no report-only step runs in this job. The job's exit code is the verdicts' code.

**The box's own idle auto-shutdown and the v7 guard (`box/idle_guard.py`).** The VM runs `/usr/local/sbin/okc-idle-check`
every 5 min (`h200/h100_cloud_init.yaml` lines 20 to 56).
- **The yaml version** (20 idle min, 15 min grace after boot) was applied in place to the live VM (NOTES.md:699). It
  powers the VM off unless one of these holds:
  - `~/okc_dev/NO_IDLE_SHUTDOWN` is under 90 min old;
  - a `~/okc_dev/jobs/*/state` says queued or running;
  - a GPU compute process exists at that instant;
  - a tty login exists.
- **The creation-time version** (45 / 60, a flag of any age;
  `h200/results/rintv4_p7_i4obsv4_20261101T174647Z_control/api_final_close.stdout`) has the same routes.
- **Neither version reads `run.lock`, and both count idle time from boot** (or the newest `jobs/*/` file): once the flag
  is gone on a box that has been up longer than IDLE_MIN, the next check powers it off. `tests/test_idle_guard.py` runs
  both real scripts (MEASURED).
- **Why this job is exposed:** it runs up to about 76 min with GPU-free gaps (stage 2b setup, arm restarts, builds, fetch
  waits), and it creates no job file.
- **The live script is read, not assumed (v4, B3; unchanged in v7).** Right after SSH is up, before the sync and the
  launch, the session saves the VM's `/usr/local/sbin/okc-idle-check` into its ops receipts (`vm_idle_check.sh`,
  `vm_idle_check.json`). It goes on only if the script's normalized md5 is one of the two known versions: yaml
  `11132f75...` or creation-time `152143b3...` (`box/operator/stop_plan.py` `IDLE_CHECKS`). Otherwise it **STOPS** before
  the sync, with no launch, and its cleanup stops the VM.

**The guard's threat model (v10, Yannic's decision E, header):** during a session nothing but this job writes in
`~/okc_dev` on our VM. Every timing window that needs another writer there between two guard steps is judged against
that rule and is out of scope (row E of the residual table). The directory lock serializes this guard's own calls; it
does not defend against another writer.

**The guard contract (v7: Yannic's decision A and T3's design notes; v8 adds decision D to `start`; v10 makes it a plain
unlink under decision E):**
- **The calls.**
  - The launcher runs `start RESULTS HARD_END $$` right after its results dir exists, before the tree, and refuses (exit
    2) if it fails.
  - Its cleanup and its early EXIT trap run `stop RESULTS`.
  - The operator session runs `release <remote>/<results dir>` once, after its final fetch and before the stop sequence:
    at most 20 s, ending by S+4,660, skipped at or after it and when no results dir is known (`session.py` cleanup).
  - v6's expiry releaser, delayed release and owner / state files no longer exist.
- **One lock.** Every `start` and `release` takes an exclusive `flock` on the flag's directory (`~/okc_dev`; no file is
  created), waits at most 10 s, and otherwise refuses having done nothing.
  - **Does the launcher's `run.lock` suffice? No, not alone.** It serializes the session's launches (`flock -n` in the
    launch line), which stays as a second layer. But the session's release runs over SSH without it, a direct
    `run_m0e.sh` takes none, and `flock(1)` passes the lock's fd to its command and to every child that inherits it, so
    holding `run.lock` says nothing about which guard acts. The guard's own lock serializes the guard's own steps.
- **start.**
  - **v8, decision D (as built in v10, decision E), first, under the same lock:** if `lstat` shows a **regular file**
    whose mtime is **strictly earlier than the current boot** (`btime` of `/proc/stat`, compared in nanoseconds against
    btime x 10^9), the guard unlinks the flag path and logs it. No rename, no private directory, no put-back.
    - It logs the deletion in `RESULTS/idle_guard_stale.json` (path, dev, inode, mtime, btime, both in UTC too, the
      deletion's UTC, the rule) and as one plain line in `RESULTS/idle_guard.log`. The session's fetch brings both back
      with the results. Neither is ever a verdict input.
    - btime is read only beside a regular file, by an exact byte grammar (v12, Sol's v11 finding): `/proc/stat` is read as
      bytes and split only on `b"\n"`; a line is a candidate if its first ASCII-whitespace token is `b"btime"`; exactly one
      candidate, which must fullmatch `rb"btime [0-9]{1,20}"`, with a value > 0. Anything else, or any error, refuses
      (the file is left). The kernel writes the record as `btime <digits>` (MEASURED on this PC: `btime 1793964981\n`).
    - v11: the log record is built before the unlink, and any unexpected error inside D refuses; before the unlink it
      leaves the flag untouched.
    - A failed unlink refuses; a failed log write refuses (the deletion stands).
    - Anything else at the path (a file of this boot, a symlink, a directory, a FIFO, a device) or a failed `lstat` goes
      on to v7's refusal below, exactly as in v7 to v9.
  - **Then, as v7,** it `lstat`s the flag path again. Any entry (a regular file of this boot, a symlink, also a dangling
    one, a directory, a FIFO, a device) or an `lstat` error other than "absent" **refuses before anything is written**,
    and the existing entry is left exactly as it is.
  - It creates the flag with `O_CREAT|O_EXCL|O_NOFOLLOW` (never through a link, never over an entry) and records the
    new inode (`st_dev`, `st_ino`) with the job's pid and start time in `RESULTS/idle_guard.json`. The record is written
    exclusively, without following a link, then renamed into place.
  - It forks the refresher and records its pid and start time in `RESULTS/idle_guard.pid`.
  - Any failure after the create deletes the flag again, but only while the path is still that inode, and refuses.
- **The refresher.**
  - It holds an fd of the flag and every 120 s touches the inode through that fd (`futimens`, never a path), and only
    while `lstat` still shows that same regular-file inode.
  - It ends at HARD_END, within 5 s of the launcher's death (pid and start time), when the path is not its inode any more,
    or on SIGTERM.
  - It closes every inherited fd (no `run.lock`, no pipe, no guard lock).
  - It never creates, deletes or follows anything.
- **stop** ends the refresher, identity-bound (TERM, then KILL after 5 s). The flag stays, at most 120 s old, for the
  session's fetch: deleting it in the launcher's cleanup would let the next 5-min check power the box off during that
  fetch (see the boot-based idle count above).
- **release.**
  - Under the lock it reads the start record strictly: exact keys and types, a bool is not an int, this guard's flag path.
  - It stops the refresher, then deletes the flag only if `lstat` still shows the recorded inode, and verifies that it is
    gone.
  - Exit codes: 0 deleted or already absent; 1 cannot verify or delete (record missing, unreadable or malformed, lock
    busy, unlink failed), nothing removed; 3 the path holds something that is not this job's flag, left untouched.

**Residual cases and the fallback that covers each (the contract's own, by decision A; nothing on the box retries):**

| case | left on the box | fallback |
|---|---|---|
| R1 `start` killed (SIGKILL, crash) between its create and its record, a window of microseconds | a flag without a record | release cannot verify it (exit 1); the session's stop sequence (attempt 1 by S+4,661), the independent fuse (S+4,840), `STOP_NOT_CONFIRMED` (S+5,080); the next start refuses |
| R2 the session's release fails, times out, is skipped at or after S+4,660 or without a results dir | the flag, a few minutes old | the same stop sequence, fuse and `STOP_NOT_CONFIRMED` |
| R3 the PC session dies | the flag | the fuse (a systemd-user timer, armed before the start); without the session nobody prints `STOP_NOT_CONFIRMED`, so the fuse's own log is the record |
| R4 the launcher killed with SIGKILL, a box crash or power loss | the flag (the refresher ends within 5 s if the box still runs) | the session's release still deletes it (its record is intact); otherwise as R2 or R3 |
| R5 the release's own unlink fails (EIO, EACCES) | the flag | as R2 |
| R7 (v8, decision D) a flag from an earlier session | a regular file last modified before this boot: deleted (v10: a plain unlink under the lock, decision E) and logged, then the start proceeds; anything else (a regular file of this boot, a symlink, a directory, a FIFO, a device, an unreadable btime): untouched | the deletion needs nothing; for the rest the start refuses (launcher exit 2) and the start is wasted (CLAIMED about 3-4 GPU-min) |
| R8 (new) a flag written in THIS boot but stamped with an mtime before btime: written before the clock was stepped forward (an NTP correction early after boot), or given an old mtime on purpose (`touch -d`) | deleted as stale although it is of this boot | none in code. Nothing of ours writes the flag before the guard, which runs minutes after boot (after SSH, CLAIMED synced by then), and nothing of ours sets an old mtime (v6's mtime-restoring release never ran on the box) |
| R9 (v10: changed) `start` killed just before or just after decision D's unlink | before: the stale flag, untouched; after: nothing (the path is free, no stale log) | the next start deletes the stale flag (logged) or proceeds (`test_idle_guard.py` D8) |
| **E (v10, decision E; replaces v7's R6 and v9's R10 and R12; v9's R11 is gone with its code)** another program writes in `~/okc_dev` during a session, between two guard steps: between decision D's `lstat` and its `unlink`, between release's `lstat` and its `unlink`, or anywhere in the lock-free refresher and stop | another program's entry at the flag path may be deleted, or the guard acts on or refuses a changed entry | none in code: out of scope by decision E, nothing but this job writes there during a session (the weekend keepalive, the only other writer, has been disabled since 2026-10-31, `dev/research/T3_TASKS.md:27`). The cases that model such a writer (v8 D7, v9 E1-E10, S1a, X0-X7, Sol's v8 and v9 attacks) are listed OUT OF SCOPE; their evidence stays in the v8 and v9 packets |

**After any leftover flag:**
- the creation-time check honours it at any age on every later boot, so the VM no longer idles itself off;
- the yaml check honours it only within 90 min of its mtime;
- every later session of ours stops the VM explicitly. On the next boot a v12 start deletes a leftover regular flag (it now
  predates the boot, R7), and refuses on anything else.

**What `tests/test_idle_guard.py` shows (MEASURED, CPU, both real check scripts, a private flag):**
- a pre-existing flag of each type refuses with nothing written;
- a symlink swapped in, or another file put in its place, is never touched, and release answers 3;
- eight concurrent starts give exactly one winner;
- an unreadable, truncated, mistyped, duplicate-key or deleted record makes release refuse;
- each write fault rolls back or refuses;
- a SIGKILL at each of the eight steps of start and release leaves the state of the residual table;
- the refresher stops with its job, at HARD_END, after a release, and without its pid record;
- the lock serializes;
- **v8, decision D as v10 builds it (D1-D6, D8-D10):** a regular file older than the boot is deleted, logged and the
  start proceeds; a file of this boot (also one exactly at btime), a symlink, a directory or a FIFO older than the boot,
  and a missing, lineless, malformed or duplicated btime all refuse with the entry untouched; a SIGKILL just before D's
  unlink leaves the stale flag for the next start, just after it leaves nothing; an unwritable log refuses; with no flag,
  btime is not needed.
- **v11, D6b and D11:** a second btime record with a tab, leading whitespace or no value; a value in Arabic-Indic digits
  or a superscript digit; a duplicate with extra fields; a byte that is not UTF-8 inside the btime record (v12: moved
  there from another line): each refuses with the guard's own message, the flag left. An error injected into D's time formatting or into `boot_time`'s value conversion: D returns
  a refusal, no exception escapes, the flag is untouched.
- **v12, D6c and D12:** one btime record with Sol's eight separators (`\x0b`, `\x0c`, `\x1c`, `\x1d`, `\x1e`, U+0085,
  U+2028, U+2029) before a third field, CR before a third field, a CRLF record, NUL before a third field, a trailing space,
  an all-zero value, 21 digits, and two candidates of which one is valid: each refuses with the guard's own message, the
  flag left. Positive controls: T3's bytes `cpu ...\nbtime 1794000000\nprocesses 9\n`, this PC's own `/proc/stat`, and a
  non-UTF-8 byte on another line all parse to the record's value.
- **v10, decision E:** v8's D7 (three swaps between the check and the unlink), v9's E1-E10 and S1a and v9's
  `tests/test_d_interleave.py` X0-X7 need a second writer in `~/okc_dev`. They are printed as OUT OF SCOPE rows, not run
  and not counted; their logs stay in the v8 and v9 packets.
- **v10, S6 (source):** no rename, `renameat2`, link, or directory creation or removal anywhere in the guard; no ctypes;
  decision D's one filesystem change is `os.unlink`. The guard's only `os.replace` is v7's `write_atomic` (its own record,
  inside RESULTS), and its only `os.makedirs` is v7's `lock()` (the flag's directory, only if absent).

v7's contract run against v6's guard failed 11 of its 23 applicable checks (`serving/m0e_20261105_v7/tests/out/fail_first/`).
History, out of scope under decision E: v9's interleavings failed on v8's guard
(`serving/m0e_20261105_v9/tests/out/fail_first/F9_test_d_interleave_on_v8.log`), and Sol's v9 re-check found two more
windows in v9's private-directory handling (`serving/m0e_20261105_v9/REVIEW_v9_sol.md`). All of them need another
writer in `~/okc_dev`.
**v8's D cases run against v7's guard** (`serving/m0e_20261105_v8/tests/out/fail_first/F8_test_idle_guard_on_v7.log`, MEASURED): D1 and D1b fail
there (v7 refuses the stale file); the refusal cases D2-D6 and the control D10 pass unchanged; D7-D9 need v8's hooks and
are N/A.

**Why `/proc/stat` btime is a sound boot time here:**
- **What it is.** The kernel reports btime at read time as the realtime clock minus the time since boot
  (`getboottime`; CLAIMED from the kernel's `fs/proc/stat.c`). So it is the boot instant on today's clock, and it follows
  any clock correction made since.
  MEASURED on this PC at 13:43 UTC: btime + uptime - now = -0.03 s.
- **The file's mtime is on the same clock** (`CLOCK_REALTIME`, stamped when written).
- **A preemptible restart is a full guest boot,** so it sets a new btime. Every session starts the VM from STOPPED, so the
  guard always runs in a fresh boot, a minute or more after it (start to SSH 63 s, MEASURED in gate start 2).
- **A flag from any earlier boot** was written before that boot ended, so its mtime is earlier than the new btime,
  provided the clock did not run backwards across the reboot.
- **Clock sync on the box is CLAIMED, not inspected:** the cloud guest's NTP. A clock that was still behind at boot and
  only corrected later makes an earlier boot's flag look newer, which is refused: the safe direction. The unsafe
  direction is R8.
- **btime is whole seconds, rounded down,** and the rule is strictly earlier, so a file written in the boot's first
  fraction of a second is never taken for stale.

**Stale flag (evidence for T3, read-only; no cleanup logic added):**
- The last recorded write to the box's `NO_IDLE_SHUTDOWN` is the weekend keepalive's `touch` at 2026-10-31T11:00:04Z
  (`h200/results/vmctl.log:448-454`, every 15 min from 09:30). `h200/weekend_keepalive.sh` only ever touches the flag and
  never removes it. The weekend GO was revoked and the box stopped at 11:07 UTC (`dev/research/T3_TASKS.md:27`); that
  record removes WANT_BOX and WEEKEND_GO on the PC and disables the keepalive timer, and names no removal of the VM's flag.
- The 2026-11-04 sessions (m0qual 00:16; realprobe 13:59; realprobe2 14:14; gate 18:51 and 19:03 UTC) used launchers with
  no idle guard: `grep` finds no `NO_IDLE_SHUTDOWN`, `okc-idle` or idle guard in `serving/m0_20261103/`,
  `serving/m0_20261104_realprobe/`, `serving/m0_20261104_gate/`, `serving/release_m0d_20261104/` or their receipts under
  `h200/results/`. They neither created, removed nor restored the flag.
- No m0e guard (v3 to v6) has ever run on the box.
- The flag's last earlier removal on record is 2026-10-27 23:46 UTC (`problems/moe_w4a16/rebase/HANDOFF.md:65`).
- **So the box most likely still holds a regular file `NO_IDLE_SHUTDOWN` with an mtime of about 2026-10-31 11:00 UTC**
  (CLAIMED, from the absence of any later removal record; it was made by `touch` over SSH, so a regular file). The live
  yaml check ignores it (over 90 min old). v7's guard would have refused on it. **v8, decision D: it predates every later
  boot, so the next start deletes it (logged) and proceeds.** If it is not a regular file, or its mtime is not older than
  that boot, the start still refuses.

## 2. Stage 2b (expectations written from STAGES.md; scorer `box/stage2b_score.py`)

**Container 2b.** Its own container from the judge image (`--gpus all --ipc=host --ulimit memlock=-1`, the flags of
the tiny runs of 2026-10-27), with no PYTHONPATH. The repo is mounted read-only. The tiny model and the overlay live in
`<weight scratch>/stage2b`, which is removed before stage 3.

**Setup:**
- **Tiny model, built fresh on the box:** `python3 serving/tools/tiny_muse/make_tiny.py --out <scratch>/tiny`, then
  `verify_tiny.py`, which must print `verify_tiny: PASS`. The model files' md5s are recorded, and must be unchanged after
  the three arms.
  - **Building on the box is cheaper than uploading:** 11 to 31 s for the write, plus 2 s for the verify (MEASURED, H200,
    session 3 jobs 0089, 0117, 0100). Uploading would mean 3.00 GiB over the PC's uplink while the VM bills (CLAIMED:
    minutes).
  - `~/tiny-muse` is not used; it fails `verify_tiny` (STAGES.md, MEASURED by T3).
- **Tool bytes:** the five tiny_muse tools must have the pinned md5s: `make_tiny.py` a7bb80bd, `st_io.py` 539a6f4b,
  `verify_tiny.py` e816f345, `launch_tiny.sh` 44852ff7, and `client.py` 9d00f2b1 (the uncommitted bytes of another
  thread). The box refuses others (PINS); the scorer checks them again.
- **Overlay** (`box/make_overlay_m0e.py`, the method of `serving/rehearsal_2026-10-30/make_overlay.py`):
  - a copy of the image's installed `python/sglang`, with its bundled `.so` files;
  - this patch applied with `git apply --whitespace=error-all`;
  - every other entry of the image's repo symlinked.

  It refuses unless all of these hold:
  - every file of the reviewed tree (a55ab7d5 + this patch) is byte-identical in the overlay;
  - the overlay adds only `.so` / `_version.py`;
  - its `.so` md5s equal the image's;
  - a fresh interpreter with only PYTHONPATH set imports `sglang` from the overlay, the Rust TreeCore bindings and
    `muse_spark_wgs.admission`.

  `pip install -e` is not used: the Rust `.so` files live only in the image's package (STAGES.md).

**Three servers, each started fresh, in this order: stock_a, stock_b, patched** (`box/stage2b_arm.py`, one call each):
- **Server:** `MODEL=<tiny> PY=python3 bash serving/tools/tiny_muse/launch_tiny.sh`, in its own process session, with cwd
  in its results dir. Stock arms run without PYTHONPATH (the image's package); the patched arm runs with
  `PYTHONPATH=<overlay>/python`.
  - `PY=python3` is used because `python3` is the interpreter v2's box runs use inside this image (MEASURED, gate run).
    `launch_tiny.sh` defaults to `python`, which is not known to exist there.
  - `H200_COMMANDS.md` is stale and not used.
- **Fresh start:** before it starts, port 30000 must be closed and GPU memory at most 1,024 MiB.
- **Health:** `/health_generate` is polled every 2 s; the window is 600 s (section 7). A server that exits first, or is
  not healthy within the window, fails the arm.
  - **v9 (Sol's v8 finding 3): the scorer's limits are sealed, never read from a record.** `box/stage2b_score.py` holds
    the launcher's values as constants: `HEALTH_MAX_S` 600, `HEALTH_MIN_S` 60, `CLIENT_S` 60, `STOP_S` 90
    (`box/run_m0e.sh` `S2B_HEALTH=600 S2B_CLIENT=60 S2B_STOP=90`; the launcher clips the health window for a late arm but
    runs none with less than 60 s, and passes whole seconds).
  - The arm record's `caps` must agree: `health_s` a whole number in [60, 600] (a clipped window is genuine), `client_s`
    exactly 60, `stop_s` exactly 90. Anything else is a schema finding, so STAGE 2 FAIL.
  - Readiness must be within the recorded window AND within the sealed 600 s. Sol's reproduction (healthy at 601 s with
    a recorded cap of 602 s, which v8 scored STAGE 2 PASS) is FAIL, as are 601 s against 600 s and 61 s against a
    clipped 60 s; 87 s against 600 s and 59 s against a clipped 60 s still PASS (`tests/fixtures_stage2b.py` H1-H12).
  - Health is a verdict input in this sense (healthy within the window or not); its seconds are compared with nothing
    else.
- **Clients:** `python3 -I serving/tools/tiny_muse/client.py --concurrency 1 --turns 3 --save-ids ids_c1.json`, then the
  same with `--concurrency 4` and `ids_c4.json`, 60 s each.
- **Package proof, while the server runs:**
  - every file mapped by every process of its session (`/proc/<pid>/maps`), with path and md5;
  - each process's PYTHONPATH (`/proc/<pid>/environ`);
  - the md5 of all 14 files of `manifest/tree_m0e.md5` under both package roots.
- **Stop:** TERM to the process group, KILL after 90 s; then no process of the session may be left, the port must be
  closed and GPU memory back at or under 1,024 MiB.

**PASS needs every one of these (anything else is `STAGE 2 FAIL`, as written, with the findings listed):**

| # | condition | from |
|---|---|---|
| 1 | every arm at both loads: `client.py` exit 0; its own summary says "3 of 3" / "12 of 12 turns ok, 0 bad"; every planned turn line says `tokens 220` and there is no other turn line; the ids file holds exactly the planned turns, each 220 ids in [0, 8192) | STAGES.md stage 2b pass 1 |
| 2 | at each load: identical(patched, stock_a) >= identical(stock_a, stock_b): the patched arm against **the first stock run** (STAGES.md's command). Both counts are recorded, and identical(patched, stock_b) as well, report only. **If stock matched itself on no turn, condition 2 is NOT INFORMATIVE at that load**: neither a pass nor a fail of this condition, never a pass on agreement | STAGES.md 423953bf, pass 2; Yannic 2026-11-06 |
| 3 | the patched log has exactly the two per-layer refusals `[fast-moe] experts@0: stock Marlin (AdmissionRejected: 32 global experts: the self-test needs experts outside the rank)`, exactly one summary `[fast-moe] EP rank 0 of 1: 2 experts layers prepared: 0 fast, 2 stock Marlin (reasons: precondition: 2)`, and no other `[fast-moe]` line. A fast layer is a FAIL to be explained, not a pass. Stock logs have no `[fast-moe]` line | STAGES.md pass 3; the patch source (`admission._check_ep`, `_record`, `_rank_label`) |
| 4 | **package, by file path and md5** (v4 rule a-f below): the stock servers map files only under the image's package, the patched server only under the overlay. The overlay holds tree_m0e.md5's bytes for all 14 patched files. The image holds a55ab7d5's bytes for the 3 modified ones (`environ.py` bd3fb344, `muse_spark_fp4_moe.py` dd41076f, `quantization/muse_spark_nvfp4_moe.py` 760f08d7) and none of the 11 new ones | the brief; Sol B2 and T3's additions; no producer flag is trusted |
| 5 | setup: tools, make_tiny, verify_tiny, the overlay (above); the model unchanged | STAGES.md 2a, 2b |
| 6 | hygiene: each server started fresh and was stopped (above). After the teardown the handoff record is clean: the container is gone, no `sglang.launch_server` / `sglang::` process is alive, GPU memory is at most 1,024 MiB with no compute process, MemAvailable is at least 180,000 MiB, and the stage 2b scratch is gone | the brief; section 3 |

**Condition 4, the package rule (v4, Sol B2; v5, Kimi 2 and the sweep; each part is a package finding when it fails):**
- **(a) Readable evidence.** Every recorded process needs a readable command line, environment and maps. An unreadable
  one proves nothing, so the arm fails closed. **v5 (Kimi 2a):** every process record must carry its `pythonpath` key.
  An absent key is an incomplete record, never the recorded None that (c) allows.
- **(b) Python processes.** In the patched arm, every python process carries exactly the overlay's PYTHONPATH. **v6:** a
  recorded PYTHONPATH must be a str or None (the producer's types); any other type is a finding, not a path to compare.
- **Stock arms:** no process of any kind carries a PYTHONPATH. Any recorded value is a finding, the overlay's included.
- **(c) Renamed SGLang workers** (`sglang::scheduler`, `sglang::detokenizer`). SGLang renames them with setproctitle
  (`scheduler.py:5882`), which overwrites the process's environ area. Their `/proc/<pid>/environ` therefore cannot show
  their environment after the rename. **MEASURED** in the judge image (image id `sha256:8cfc5a72...`, its own
  setproctitle 1.3.7, CPU only, `tests/out/setproctitle_image_probe/`): a spawned child's PYTHONPATH was in its
  `/proc` environ before the rename and gone after it, while its own `os.environ` kept it. So for a renamed worker:
  - None means "not readable after the rename" and is no evidence either way;
  - any other value that is not the arm's expected one is a finding.
- **(d) The scheduler.** There is exactly one `sglang::scheduler`. Its own maps hold the arm's **TreeCore** `.so` (a
  bundled `.so` under `srt/mem_cache/rust_tree_core/` that is in the image's `.so` md5 list) under the arm's root, and
  nothing of the other package. **v5 (Kimi 2b):** v4 accepted any bundled `.so` here.
- **(e) Aggregate equals raw.** The aggregate `mapped_package_files` equals the package files of the processes' own raw
  maps, selected as the producer selects them.
- **(f) Library hashes.** Every mapped bundled `.so` has the image's md5, in both arms.
- **(g) Complete records (v5 sweep).** Every `tree_m0e_files` entry carries its `image` md5 key; absent would read as
  "the image lacks the new file". Every arm record carries its `pythonpath_given` key; absent would read as stock's None.
  The producer always writes both. **v6 (Kimi 3):** `pythonpath_given` is judged explicitly, never by truthiness: on the
  patched arm a str whose realpath is the overlay's path, on a stock arm exactly None. False, "", a list or any other
  value is a finding.
- **Setup records (v6 sweep).** The overlay record's `ok` must be exactly True, and `so_image` / `so_overlay` must be
  equal, non-empty `{path: md5}` dicts (`make_overlay_m0e.py` writes a bool and dicts).

- **v7: strict schemas at load (Yannic's decision B; `box/stage2b_score.py`, `box/strict_schema.py`).**
  - **Which records.** Every JSON record the verdict reads (`overlay.json`, each `arm.json`, each ids file,
    `handoff.json`) is checked once at load against its producer's schema. The producers are `make_overlay_m0e.py`
    (a success and a refusal shape), `stage2b_arm.py` (a healthy, an exited and a never-healthy shape, per arm),
    `client.py --save-ids` and `stage2b_handoff.py check`.
  - **What the schema requires:**
    - the producer's exact keys, required and optional;
    - exact types, so a bool is never an int and an int is never a float;
    - the domains: 32-hex md5s, absolute paths, ints >= 0 where they are counts or MiB, pids >= 1, a port in 1..65535,
      `mapped` sorted and unique as `sorted(set(...))` writes it and non-empty unless maps were unreadable, unique
      process pids, the session leader (`server_pid`, the `sglang.launch_server` process that `launch_tiny.sh` execs)
      among the recorded processes;
    - no duplicate JSON key.
  - **A violation is a finding, so STAGE 2 FAIL, and the record is withheld:** no decision reads it.
  - **The md5 listings** (`tools_md5.txt`, `tiny_md5_before.txt` / `_after.txt`) are parsed strictly: a malformed line
    or a name listed twice is a finding.
  - **Real records:** all 11 JSON records of local rehearsal 3 (v3's producers, byte-identical to v7's) pass these
    schemas with no violation (MEASURED, `tests/out/rescore_rehearsal3/`).
- **v7, Sol's v6 review finding 5 (each reproduced as a named fixture, J1-J5, and failing on v6's scorer first):**
  - (f) is now "every mapped bundled `.so` is LISTED in the image's inventory and carries its own md5 string equal to
    the listed one". An unlisted `.so` whose md5 is absent or null no longer matches a missing expectation (None ==
    None).
  - The setup inventories must be `{relative .so path: 32-hex md5}` with at least one entry.
  - A client's exit must be exactly the int 0; the producer writes an int or "timeout", never a bool.
  - `compare_error_count` must be an int (0 on success); a bool is not.
  - GPU memory must be an int >= 0 or null.
- **v7, two record checks the producers make certain:**
  - the proof's package roots must be the setup's (the driver's own `--image-pkg` / `--overlay-pkg`);
  - the overlay record's `image_root` must be its package's repo root.

**What each piece proves, and what it doesn't:**
- **On the H200, (d) together with condition 3 is the proof that the patched Python ran in the scheduler.**
  - (d) shows that the scheduler process mapped the overlay's TreeCore `.so`, so it imported `sglang` from the overlay.
  - Condition 3's `_check_ep` refusal lines and summary line can only come from the patched code running there.
- **(b) shows** that the launcher and the resource tracker got the overlay's path.
- **(c) does not show** the renamed workers' environment.
- **The detokenizer maps no package file in either arm** (rehearsal 3, MEASURED). Nothing records which package it
  imported, and nothing here claims it. The patched code runs in the scheduler.
- **(d) assumes one scheduler** (stage 2b is TP1, DP1); another layout needs this rule revisited.

**Condition 2 on random weights: what it can and cannot show.**
- **The rule (STAGES.md 423953bf):** patched against the first stock run, at least stock against stock, never a bare
  bit-identity bar. "If stock matches itself on no turn, this rule gives no evidence; report it as not informative, never
  as a pass on agreement."
- **What was measured** (MEASURED): random-weight stock matched itself on **0 of 3** turns at c=1 and **0 of 12** at c=4
  (RTX 5070 Ti, `serving/tools/verification_20261106/arms`, and again in local rehearsal 3), and on **0 of 80** on the
  H200 (`h200/results/serving_rehearsal/det/summary_det.json`, image vs image, shard2). The cause is not established.
  **The expected case is therefore 0 >= 0: condition 2 NOT INFORMATIVE at both loads.**
- **No stage 2b verdict is agreement evidence.** The score record, `SUMMARY_2b.md` and `VERDICTS.md` always carry both
  counts, the per-load status, and the line "Stage 2b is not agreement evidence". Real output agreement is first
  evidenced at stage 4.
- **A chance failure stays a failure.** If stock matches itself on at least one turn, and a patched arm that behaves like
  a third stock server matches stock_a on fewer, the rule text gives FAIL. It goes to Yannic as written.
- **Decided by Yannic, 2026-11-06 (AskUserQuestion), each as recommended:**
  1. **Stage 2b may PASS on its other conditions** (220 tokens, the correct package, the log counts) while condition 2 is
     NOT INFORMATIVE. The label stays on the verdict: "STAGE 2 PASS (output match: not informative; not agreement
     evidence)". The verdict logic gives condition 2 no finding in that case. Fixtures Z0 and Z1 assert the verdict itself.
  2. **NOT INFORMATIVE is exactly 0 stock self-matches.** From 1 match up, patched below stock is **FAIL as written, even
     by chance**, and goes to Yannic with no rerun (fixtures CF and CF1). **This can stop the job after the VM has started
     and stage 2b has been paid for:** stage 3 then does not run in that session.
  3. **Local rehearsals of stage 2b on the RTX 5070 Ti**, each GO'd once by Yannic. None is a stage 2b pass, and none is
     recorded in STAGES.log (receipts: `serving/m0e_20261105_v3/tests/out/local_rehearsal*/`):
     - rehearsal 1 found v3's over-broad package filter, fixed in v3's reseal;
     - rehearsal 2 stopped on its own disk abort in stock_b;
     - rehearsal 3 ran all three arms.

**Local rehearsal 3 (2026-11-06 08:07 to 08:11 UTC; v3's code; RTX 5070 Ti with local deviations: a launcher wrapper
with `--mem-fraction-static 0.6` and the card's flags, a 16 GB container, the Triton fused-op backend): local-only
evidence.** It is no H200 evidence and no stage 2b pass.
- **What it shows (MEASURED, `serving/m0e_20261105_v3/tests/out/local_rehearsal_3/README.md`):**
  - **The full stage 2b flow ran:**
    - setup and the three arms;
    - the teardown and the final scorer;
    - stage 3 NOT RUN with no fetch, job exit 20, cleanup verified.
  - **Every arm served** 3 of 3 turns at c=1 and 12 of 12 at c=4, each of 220 ids.
  - **The verdict and its 6 findings were exactly those predicted beforehand:**
    - "STAGE 2 FAIL (output match: not informative; not agreement evidence)";
    - the local launcher wrapper on all 3 arms;
    - the patched arm's missing summary line and its 0 of 2 `_check_ep` refusals;
    - MemAvailable below 180,000 MiB.
  - **Output match:** stock vs stock 0 of 3 and 0 of 12, so not informative at both loads.
  - **Package:**
    - the patched scheduler mapped the overlay's TreeCore `.so`, md5 f9ad0301, equal to the image's;
    - the stock schedulers mapped the image's;
    - the patched python processes carried the overlay's PYTHONPATH;
    - the renamed workers read None in both arms.
  - **v4's rule a-f rescored these real receipts with no package finding**, the same as v3's scorer on the same copy
    (`serving/m0e_20261105_v4/tests/out/rescore_rehearsal3/comparison.md`).
  - **v7's scorer rescored them on a copy (2026-11-08, `tests/out/rescore_rehearsal3/`, MEASURED):**
    - all 11 JSON records pass v7's strict schemas with no violation;
    - as multisets, v7's findings equal v6's in every arm and the final score, and without the 6 copy-path findings they
      equal the original records; only their order differs (v7 reads the server log before the arm record);
    - there is no package or schema finding, the label is unchanged, and all 75 receipt files are md5-identical before
      and after.
  - **v6's scorer rescored them on a copy too (2026-11-08):** its findings equal v5's, and without the copy-path findings they
    equal the original records, with no package finding (`tests/out/rescore_rehearsal3/rescore.json`).
  - **v5's scorer rescored them again on a copy (2026-11-08), with no new finding** (`tests/out/rescore_rehearsal3/rescore.json`):
    - its findings equal v4's on the same copy;
    - without the 6 copy-path client findings, they equal the original records exactly;
    - there is no package finding;
    - every process carries its `pythonpath` key, and each scheduler maps its arm's TreeCore `.so`.
  - **The patched arm started warm,** healthy after 21 s against stock_a's 141 s cold, despite its other package path.
- **What it does not show:**
  - **Anything that needs SM90.** On this card `_fast_moe_may_run()` is false, so no `[fast-moe]` line was printed.
    Condition 3 and the patched half of the H200 proof above were not exercised.
  - **Any H200 duration.** 141 s cold, 23 s and 21 s warm are this card's numbers with local flags; they do not enter
    section 7.
  - **That the patched arm starts warm on the H200.** It supports the cache assumption in section 7; it does not
    establish it.
  - **The rest of the job:** the operator session, the idle guard on the box, the stop plan and stage 3 did not run.

**Not used as evidence anywhere in this plan:**
- the staged-rules thread's CPU replacement check (`serving/tools/verification_20261106/cpu_check*.json`). Its noise does
  not track the hardware (iso1024 |bias| CPU vs H200: L1.r0 1.9e-4 vs 0.034; L59.r6 0.016 vs 0.013), so it supports no
  bound or margin;
- the local rehearsals, beyond what is stated above.

## 3. The handoff from stage 2b to stage 3 (what a left-behind server could change)

| channel | how it is closed | asserted where |
|---|---|---|
| processes | every server is stopped by its arm (session empty); container 2b is removed | arm records; `handoff.json` (no `sglang.launch_server` / `sglang::` process on the host) |
| GPU memory | each arm waits until GPU memory is at most 1,024 MiB | arm records; `handoff.json` and, again right before stage 3, `30_stage3/handoff.json` (`--require-clean`): at most 1,024 MiB and no compute process |
| host memory | the tiny server allocates hierarchical KV host pools of 74.07 + 59.25 GB (MEASURED, session 3 job 0118) | MemAvailable at least 180,000 MiB; the box had 199,095 MiB available before the gate run (MEASURED, gate host_memory.log) |
| caches | stage 3 runs in a **new** container, so 2b's compile caches stay in the removed container. M0e builds nothing in 2b: `_check_ep` refuses before any build (patch source) | before the warm-up and before any fetch, torch's extension build root in the fresh stage 3 container (`get_default_build_root()`, where M0e's `load_inline` builds) must hold no `sgl_msfm_m0d_*` directory, and the check must complete (`30_stage3/m0e_build_dirs_before_warm.txt`); else stage 3 is not run (exit 21). v2's scorer still requires the warm-up's 2 builds |
| disk | the tiny model and the overlay are removed with the stage 2b scratch | `handoff.json`; at least 25 GB free before the fetch (v2's rule) |
| `/dev/shm` (`--ipc=host`) | new entries since the snapshot are recorded | report only: they hold host memory, which the MemAvailable check bounds, and cannot change numerics |

## 4. Verdicts (two, kept apart; `box/verdicts.py` writes `VERDICTS.md` and `verdicts.json`)

| stage 2b | stage 3 | job exit |
|---|---|---|
| STAGE 2 FAIL, or no record | NOT RUN (no fetch, no Part B) | **20** |
| STAGE 2 PASS | NOT RUN: the handoff checks or the free-space check refused | 21 |
| STAGE 2 PASS | the stage 3 verdict: PASS (smoke) 0, FAIL 1, INCOMPLETE 3, FETCH FAILED CLOSED 4, INVALID 7 (since v13: no NOT SEPARABLE 5; a record that says it is INVALID) | that code |
| STAGE 2 FAIL | stage 3 records present anyway | 7 (INVALID) |
| any | a stage 3 record that contradicts its scorer's exit code | 7 (INVALID) |

- Other exits, as v2: 2 = preflight refused; 143 = signal; 6 = cleanup not verified. Cleanup now also asks the daemon
  about container 2b.
- **The session keeps the launcher's verdict (v4, B5).**
  - **What the cleanup inspection checks:**
    - the receipt's container must be one the launcher recorded in `batch_env.txt`: `container_2b`, or `container` when
      stage 3 ran;
    - both names follow the launcher's exact scheme, `m0e2b_<pid>_<epoch>` and `m0e_<pid>_<epoch>`, with no wider
      pattern;
    - the daemon must report each recorded container gone.
  - **What this keeps:** a stage 2b negative stays exit 20, apart from an operator error (90). MEASURED with a
    real-shaped stage-2b-only receipt and a stub daemon (`tests/test_operator_paths.py` B5a-f).
- Stage 3's verdict table is v2's without NOT SEPARABLE, and the 13.9 % reading of a smoke PASS is v2's (20 held-out
  items). Section 5 says where the validation rules fall in it.
- **v16: no report-only step runs in this job** (decision F, section 10).

## 5. Stage 3 on the one-build patch (v14, v16): Part B on the one build, two iso1024 runs per item

**The verdict (STAGES.md stage 3):** Part B on the one build, unchanged in its rules: at least 20 held-out (layer, rank)
items (`manifest/items.json`: the 20 Part B items of v2, sealed selection unchanged), no false fallback, every planted
defect caught against the main build's bounds `MAIN_BOUNDS` = (0.130, 2.70e-3), every mixed-route mutant caught and the
clean mixed statistic below `MIXED_BOUND` = 2^-4, no crash or nonfinite output, one real hook path with finite,
runner-equal forwards at T = 1, 8, 33, 400. A smoke PASS bounds the per-item false-fallback rate only at 13.9 %
(one-sided 95 %, 0 of 20).

**v14: both iso1024 runs of the patch's self-test, under the same bounds** (Yannic, 2026-11-09). Every item runs the
batch as 32 runner calls of 32 rows (`t32`) and then as one call (`main`), the production order of `selftest._check_blocks`.
Every clean block of both runs must lie inside `MAIN_BOUNDS`, and each of the five planted defects must be caught in both
runs (ten defect records per item). Applying the main bounds to the 32-row calls is Yannic's decision, not a new
calibration: v12's real-weight run measured the same 32-row arithmetic (then on a second build) with its clean maxima at
0.27 (bias) and 0.09 (excess) of these bounds and every planted defect at least 3.58x outside (CLAIMED to carry over to
the one build; this job is its first real-weight measurement).

**What v13 removed, and why (BOXJOB_HANDOFF.md section 4):**
- **Part A** existed only to calibrate `SMALL_BLOCK_BOUNDS` for the small build. The one-build patch has no small build
  and no `SMALL_BLOCK_BOUNDS`, so there is nothing to calibrate: no stage `10_part_a`, no `m0e_probe.py part_a`, no
  `m0e_score.py part-a`, no frozen artifact, no NOT SEPARABLE verdict (exit 5).
- **Part B takes no bounds:** no `--bounds` / `--bounds-sha256`, no "Part A scorer exit" gate; Part B runs after a clean
  warm-up (`run_m0e.sh`). Its stage record has no `small_bounds` / `bounds_sha256`.
- **The finalizer** rewrote `SMALL_BLOCK_BOUNDS = None` into the calibrated tuple; that line does not exist, so the run's
  patch is the scored patch with no post-run byte change. STAGES.md's "reviewed finalizer" exception does not apply.
- **The four Part A items** (L1.r0, L31.r3, L59.r2, L59.r6) and their 31 fetch entries are dropped (the handoff's
  recommended option; their layers 1, 31, 59 are used by no Part B item): `tools/make_plan.py` with `PART_A = []`
  regenerates the plan; it equals v12's minus those entries, every other entry and key equal (`tools/seal_v13.py` checks
  it): 110 entries, 18,119,479,296 B (was 141, 21,743,400,960 B).

**What changed in the records (handoff section 5) and the scorer's schemas, only where the producer's record changed:**

| record | field | v12 | v13 | v14 |
|---|---|---|---|---|
| `01_warm/run/stage_warm.json` | `built` | 2 times | 1 time (schema `n=1`) | as v13 |
| same | `bounds_before`, `bounds_after` | `{small: null, main, mixed}` | `{main, mixed}`; the warm-up opens and restores two gates | as v13 |
| item `path` | `defines`, `names` | 2 lists, 2 names | 1 list (empty for LUT), 1 name (`n=1`) | as v13 |
| item `path` | `sequence` | 32 x `["small", 32]` then main 384/384/256 | main 384/384/256 only; choices `{main}` | 32 x `["main", 32]` then main 384/384/256 (one extension, so every launch is `main`); choices `{main}` |
| item `path` | `cuda_sha256` | `2db4a3d2...` | `2a541f34...` | `b3a158ce...` |
| item `clean` | | `{small, main}` | `{main}` | `{t32, main}`, both judged by `MAIN_BOUNDS` |
| item `defects` | | 10: 5 defects x {main, small} | 5, build `main` | 10: 5 defects x {main, t32}, all judged by `MAIN_BOUNDS` |
| item `build` | | `realprobe.build_of` | a local mapping of the one define tuple (section header) | as v13 |
| `20_part_b/run/stage_part_b.json` | `small_bounds`, `bounds_sha256` | present | absent | absent |
| `summary.json`, `SUMMARY.md` | `part_a`, the "Small-build bounds" line | present | absent | absent |

The record keys `t32` and `main` name the two runs of the one build, not two builds: `path.names` and `path.defines`
hold one entry. The scorer recomputes the expected sequence and rejects any other (`tests/fixtures_scorer.py` Y6-Y8:
v13's sequence, the runs labelled `t32` in `path`, 31 calls: INVALID).

**v16: Part B's item records carry no report-only field**, and their loading is v13's strict one (`load`, `load_items`:
`tools/seal_v16.py` checks they are v13's code). A record with v14's `decode_rows` field would be malformed: INCOMPLETE.

**Kept (MEASURED by `tools/seal_v16.py`, AST-identical to v2's, v12's and v13's):** `MAIN_BOUNDS`, `MIXED_BOUND`, `REQUIRED`,
`MUTANTS`, `NATIVES`, `BUFFERS`, `HOOK_WIDTHS`, and the per-item rules on the main build. `R` (Part A's separation
ratio) is gone. **Pinned to the handoff:** `EXPECTED_PATCH_MD5`, `CUDA_SHA256`, `CUDA_SHA1_TAG`, `SEQUENCE` (v14: the
32 x 32-row calls first), `MAIN_DEFINES`
(empty: the constant defines are fixed in the source), `FAMILIES`, `CODES` / `ORDER` without NOT SEPARABLE.

**The run identity check moved:** v2-v12 checked `patch_md5.txt` and `cuda_sha256.txt` inside Part A's scoring; v13
checks them in `final()` directly (`run_identity`, INVALID on a mismatch; `tests/fixtures_scorer.py` R23, R24, X6, X7).

**Caps:** warm-up 420 s and Part B 420 s inside the stage 3 window of min(start + 960 s, HARD_END), as before; the Part A
cap of 240 s is gone. No deadline changed.

**Stage 3 record validation (v4, Sol B1 and suggestions; tests `tests/fixtures_scorer.py` V1-V8d):**
- **Impossible statistics are INVALID.** Excess (`selftest.block_stats`: the L2 of non-negative overshoots over a
  positive reference norm) and the mixed statistic (`selftest.mixed_statistic`: a norm over positive route weight times
  sqrt(H)) cannot be negative. A negative value is an impossible record, INVALID wherever it appears:
  - a clean block, in the warm-up or in Part B;
  - either statistic of a defect record;
  - a mixed clean or mutant value.
- **Excess detection is one-sided:** detected iff value >= bound, as the gate's `excess < bound`. Only bias, a signed
  statistic, uses its absolute value, in Part B's detection.
- **Both statistics on every defect record.** The probe records both (`m0e_probe.py:254`), so a missing or nonfinite
  unselected statistic is INVALID.
- **The completed inventory must equal the planned one.** A tag in `items_done` that is not planned is an unplanned item,
  INCOMPLETE (v2's verdict table).
- **Mixed-mutant witness:** a mutant counts as rejected only if its value is recorded as null and its witness is
  exactly "AdmissionRejected: mixed routes: " plus one of `selftest.mixed_statistic`'s three messages (the runner raises
  none). Any other witness, or a witness beside a value, is INVALID. **v5 (Kimi 3):** the value key must be present. An
  absent value beside a valid witness is INVALID, because `m0e_probe.py:307` always writes the null.
- **v6 sweep:** the hook's `natives_freed` must be a list (V11a) and its `update_refusal` a str holding the refusal (V11b),
  else FAIL (the hook check). The warm-up's `built` must be a list of the builds' times (V11c; v13: one), else
  INCOMPLETE. These are the probe's types; in v5, a dict, a list or a 2-character string stood in for them.
- **v5 sweep:** a Part B stage record without its `items_failed` list is INCOMPLETE. The probe always writes it
  (`m0e_probe.py:431`); v4 read an absent list as "no failures".

- **v7: strict schemas at load (Yannic's decision B; `box/m0e_score.py`, `box/strict_schema.py`).**
  - **Which records.** Every record the verdict reads is checked once at load against its producer's schema:
    - `box/m0e_probe.py`: the warm-up and Part B stage records (DONE or CRASH), each item record (Part B in two
      shapes: admitted, or refused with only its admission, meter and envelope, as `part_b_item` returns early);
    - the pinned fetcher `hfrange.py` (`fetch_state.json`, with this packet's fetch plan's groups, items and mirror);
    - `rp_lib.sh` (`cleanup_receipt.json`, with the launcher's container and scratch names).
  - **The category of a violation is the rule text's:**
    - INCOMPLETE by default: a missing or malformed record, memory, phases, clean inventory, admission or stage record;
    - INVALID for path records, defect records (with their inventory), mixed-mutant records, impossible negative norms,
      the warm-up thresholds (v13: Part B has no bounds or hash);
    - FAIL for the hook record (the hook check, v6 rule);
    - a required defect without its record is INCOMPLETE.
  - **The rejected unit is withheld from every decision.** A unit is one subtree of a record, such as its path, clean,
    defects, mixed, hook, admission, memory or phases. A violation outside every unit rejects the whole record, which is
    then counted as present but rejected, never as missing.
  - **The schema reports every violation in a unit,** so a withheld unit can hide only a lower-ranked finding of that
    same unit, never raise the verdict to PASS.
  - **Producer certainties now checked:**
    - the defect positions (`row` 167, `group_start` a multiple of 16 up to 4080, K-scale16 on expert 5 with 16
      k-blocks, doubled + halved = 16);
    - the planted constants (share 0.465, factors 1 +/- 3.8e-3);
    - finite doses >= 0;
    - each phase list's minimum (an admitted item ran verify_banks and `_reference`);
    - the probe's `items_planned` equal to the sealed plan;
    - a "complete" fetch state with every planned item and byte done.
  - **Real records:** the CPU dry run of the real probe code (`tests/dryrun_probe_cpu.py`) writes path, defect and mixed
    records that pass these schemas with no violation (`tests/schema_vs_dryrun.py`, MEASURED). The stage and item
    envelopes, `item_meter`, admission and the hook need CUDA and rest on the probe's source alone (REPORT, unverified).
- **v7, Sol's v6 review finding 6** (each reproduced as a named fixture, W1-W5, and failing on v6's scorer first):
  - a hook forward width `true` is FAIL;
  - a warm-up `built` of `[null, {}]` is INCOMPLETE;
  - `items_done` as a mapping is INCOMPLETE;
  - boolean memory counts are INCOMPLETE;
  - an admitted item's empty `inverse_s` or a negative phase time is INCOMPLETE.
- **The mutation test** (`tests/mutation_scorers.py`) applies Yannic's mutation list to every field of every record of
  both passing fixtures and runs the full scorer on each. No mutation scores PASS outside its explicit, justified
  whitelist; the counts and the whitelist are in REPORT section 2 (v16: v13's test bytes, without v14's report-only
  rules).

**Finalizer:** removed in v13 (above). v4-v12's finalizer preconditions are history (`serving/m0e_20261105_v12/PREREG_m0e.md`).

**Launcher-level changes, none of them a stage 3 rule:**
1. **Tree base fix** (v3; also present in v2, never run there). The session syncs `serving/sglang`'s working tree, which
   still carries the M0d overlay:
   - `environ.py`, `muse_spark_fp4_moe.py` and `quantization/muse_spark_nvfp4_moe.py` are modified;
   - `moe/muse_spark_fast_moe.py` is added.

   The launcher:
   - restores the three a55ab7d5 originals (`manifest/base_a55ab7d5/`, blob ids equal to the patch's `index` lines);
   - removes every file a55ab7d5 does not have;
   - recreates its one symlink. **v4:** an existing symlink with a wrong target is replaced too
     (`tests/test_operator_paths.py` L2);
   - requires the exact a55ab7d5 file list (`manifest/a55ab7d5_files.txt`, 5,530 entries) before `git apply`.
2. **Window:** stage 3 gets `min(its start + 960 s, HARD_END)`, as v2's launch + 960 s.
3. **Order:** inside stage 3, the container and its CUDA check (v14: `b3a158ce...`) come before the fetcher and the NVML
   sampler, so the M0e build-cache check (since v13: no `sgl_muse_wgs_moe_*` directory) runs before any byte is fetched. The
   fetch still overlaps the warm-up.
4. **v4:** `stop_fetcher` reads a missing pid file silently. v3 printed one stray "No such file" line when stage 3 never
   started a fetcher; it was harmless (L1).
5. **v4, the operator's remote preflight:** if Docker's data root is on a filesystem none of the other checks covers, it
   needs at least 5 GiB free. That is a chosen floor, the same as the repo and `/tmp`, not a measured need of this job
   (P1). The other floors are unchanged: 50 GB on `/var/tmp`, and the launcher's 30 / 25 GB.

## 6. Data

- The tiny model has random weights and lives only in the stage 2b scratch.
- Real weights live only in `/var/tmp/m0e_weights_*`, as v2. No weight or scale value, and no digest of one, is recorded.
- The ids files hold token ids of random-weight outputs.
- The live idle-script receipt is a copy of a system script (no secret).

## 7. Time and budget (three numbers kept apart)

**v16: the budget of the main path only (decision F), as v13's and v14's before the report-only additions: without Part A
or a second build, with the 32-row calls back (durations CLAIMED; the arithmetic and the v12 times MEASURED):**
- **MEASURED, v12's H200 stage 3 of 2026-11-08** (`h200/results/m0e_20261108T210612Z/raw_results/`, stage records and
  `batch_env.txt`):
  - stage 3 started 21:56:07Z; warm-up 154 s, with `built` at 67.7 s and 131.9 s, so the second (small) build took 64.2 s;
  - Part A 15 s (4 items, 6.3 s of item time); Part B 39 s (20 items, 30.3 s of item time); Part B ended 21:59:49Z, so
    stage 3 ran 222 s up to Part B's end;
  - the fetch (21,743,400,960 B) completed in 74.9 s, inside the warm-up;
  - the launcher started at 21:44:11Z, so preflight, tree and stage 2b with its handoff took 716 s;
  - the whole session, per T3's `serving/m0e_20261105_v12/STAGES.log`: 21:42:53-22:00:38Z, 1,065 s = 17.75 min.
- **Stage 3 (CLAIMED):** 222 s minus the second build (64 s), Part A (15 s) and its scorer (about 2 s), about
  141 s; at most v12's 222 s if none of that saving shows. v12's measured Part B (39 s) already contained the 32-row
  calls per item (then on the small build), so restoring them on the one build adds nothing to this estimate: v13's
  estimate had not subtracted them either. Their time on the one build is not measured yet; the estimate assumes it is
  close to v12's small build (CLAIMED). The fetch is 3.6 GB smaller than v12's and stays inside the warm-up.
- **No report-only step** (decision F): v14's decode rows ([1, 10] s CLAIMED) and companion ([330, 480] s CLAIMED) are
  not in this job; the separate report-only job carries its own budget and cap (`REPORT_ONLY_JOB_PLAN.md`).
- **Rows against the 90 GPU-min of Yannic's GO** (v14's, carried over to v16; one H200; $ at the $3/GPU-h price
  ceiling, the most the price gate lets through):

| row | formula (s) | GPU-min | vs 90 | $ at the $3 ceiling |
|---|---|---|---|---|
| **expected**: section 7's v4 durations, stage 3 re-derived | (63+30+10+743+[141,222]+46+4)/60 | **17.28 to 18.63** | below, by 72.72 to 71.37 | 0.86 to 0.93 |
| v12's measured session minus the removed work | (1,065 - 81)/60 | 16.40 | below, by 73.60 | 0.82 |
| patched arm cold too | expected + 303 | 22.33 to 23.68 | below, by 67.67 to 66.32 | 1.12 to 1.18 |
| **every arm cold** | expected + 606 | **27.38 to 28.73** | below, by 62.62 to 61.27 | 1.37 to 1.44 |
| (v14 / v15 with the report-only additions: expected; every arm cold) | their rows | 22.80 to 26.80 / 23.37 to 28.30; 32.90 to 36.90 / 33.47 to 38.40 | | |
| bounded rows a-e (unchanged deadlines, below) | stop_plan.py | 78.25 to **84.67** | below, by 11.75 to 5.33 | 3.91 to 4.23 |
| the session's last local command (arithmetic ceiling) | S+5,170 s | 86.17 | below, by 3.83 | 4.31 |

- **The bounded rows do not move:** they come from the deadlines (`stop_plan.py`, `run_m0e.sh`'s HARD_END and stage 3
  window), which v13, v14 and v16 leave unchanged (v16: `run_m0e.sh` differs from v13's only in comments and the CUDA
  pin, as v14's mandatory path). Removing Part A shortens the expected run, not the worst case.
- **v12 and earlier, with Part A (history, kept below):** the v4 table with stage 3 at v2's CLAIMED 400 to 560 s.

**Per-arm basis (H200 receipts only; the local rehearsals' times are this PC's card and do not enter here):**

| fact | value | label |
|---|---|---|
| cold tiny server, H200, judge image, same flags | prefill CUDA-graph capture 280.41 s, decode capture 6.95 s; not healthy when its 361-s wait ended (still allocating the host KV pools) | MEASURED, `h200/results/dev_20261027/session3/jobs/0118-srv-serve3/log` |
| warm tiny server, same container, minutes later | prefill capture 7.83 s, decode 0.88 s; healthy after 87 s | MEASURED, job 0119 |
| warm again | healthy after 81 s; client c=1 3 turns in 1.0 s, c=4 12 turns in 1.3 s | MEASURED, job 0120 |
| cold time to healthy | 365 to 390 s: 87 + (280.41 - 7.83) + (6.95 - 0.88) = 366 s by phases; 0118's timestamps extrapolated to the end of its host pool allocation give about 380 to 390 s | CLAIMED, derived from the MEASURED phases |
| STAGES.md's "healthy after more than 6 min" | the cold case only | correction for T3 (REPORT) |

**What this job does about caches.** All three servers run in one container, one after another. Arm stock_a starts cold
and writes the compile and JIT caches inside the container; stock_b reuses them, as 0119 reused 0118's. The patched arm
imports its package from another path (the overlay), with 14 changed files, none in attention, norm, sampling or the
prefill graph pieces. On tiny it runs stock Marlin.
- **Assumption (CLAIMED, not measured on the H200):** the Inductor, Triton and JIT caches key on generated code and graph
  structure, not on package paths, so the patched arm starts warm.
- If they key on paths, the patched arm starts cold; the second row below covers that.
- Local rehearsal 3 started its patched arm warm on the RTX 5070 Ti (21 s against 141 s cold, MEASURED there). That
  supports the assumption; it does not establish it for the H200.
- Nothing carries caches between sessions: the container is new, so stock_a is always cold.

**Expected stage 2b: about 743 s = 12.4 min (CLAIMED):**

| step | seconds |
|---|---|
| setup | 94: container 5, package probe 2, make_tiny 34, verify 2, model md5 6, overlay 45 |
| stock_a, cold | 413: health 390, clients 5, proof 3, stop 15 |
| stock_b, warm | 110: health 87, clients 5, proof 3, stop 15 |
| patched, warm | 110 |
| teardown, handoff, scorer | 16 |

**Session, counted from S** (the price-gate epoch):
- start to SSH: 63 s (MEASURED, gate start 2);
- sync, verify, pins and preflight: 30 s (CLAIMED; 12 s on the gate, MEASURED);
- launcher preflight and tree: 10 s (CLAIMED);
- stage 2b, as above;
- stage 3: 400 to 560 s (v2's CLAIMED estimate);
- fetch-back and stop: 46 s (MEASURED, gate start 2, which had no idle-flag release);
- v4's two extra SSH calls, the idle-script receipt and the release: about 4 s (CLAIMED, about 2 s each).

GPU-minutes are the arithmetic of the CLAIMED durations above (the arithmetic is MEASURED; the durations are not). Prices
are MEASURED spot quotes of eu-north1: 1.40 / GPU-h at 2026-11-06 06:56 and 07:31 UTC, 0.79 at 00:14 UTC; 2.20 is the
brief's figure.

| row | formula (s) | GPU-min | vs Yannic's 90 for this start (2026-11-08) | vs 33.28 left | vs Yannic's 9-12 (v2 without 2b) | 11.72 + row, of 45 | $ at 1.40 | $ at 0.79 | $ at 2.20 |
|---|---|---|---|---|---|---|---|---|---|
| **expected**: stock_a cold, stock_b and patched warm | (63+30+10+743+[400,560]+46+4)/60 | **21.60 to 24.27** | below, by 68.40 to 65.73 | below, by 11.68 to 9.01 | **above**, about twice | 33.32 to 35.99 | 0.50 to 0.57 | 0.28 to 0.32 | 0.79 to 0.89 |
| patched cold too (the cache assumption fails) | expected + 303 | 26.65 to 29.32 | below, by 63.35 to 60.68 | below, by 6.63 to 3.96 | above | 38.37 to 41.04 | 0.62 to 0.68 | 0.35 to 0.39 | 0.98 to 1.07 |
| **every arm cold** | expected + 606 | **31.70 to 34.37** | below, by 58.30 to 55.63 | below by 1.58 to **above by 1.09** | above, about three times | 43.42 to 46.09 | 0.74 to 0.80 | 0.42 to 0.45 | 1.16 to 1.26 |
| **bounded, a**: every stage 2b step at its cap, stage 3 to its hard end, stop attempt 1 succeeds in the measured 29 s, one 5-s status read | (4660+1+29+5)/60 | **78.25** | **below, by 11.75** | **above, by 44.97** | above | 89.97 | 1.83 | 1.03 | 2.87 |
| b: attempt 2 succeeds | (4790+29+5)/60 | 80.40 | below, by 9.60 | above, by 47.12 | above | 92.12 | 1.88 | 1.06 | 2.95 |
| c: the fuse's stop succeeds | (4840+29)/60 | 81.15 | below, by 8.85 | above, by 47.87 | above | 92.87 | 1.89 | 1.07 | 2.98 |
| d: the fuse's stop runs to its timeout | (4840+180)/60 | 83.67 | below, by 6.33 | above, by 50.39 | above | 95.39 | 1.95 | 1.10 | 3.07 |
| e: the session stops watching (`STOP_NOT_CONFIRMED` after that) | 5080/60 | **84.67** | **below, by 5.33** | above, by 51.39 | above | 96.39 | 1.98 | 1.11 | 3.10 |

- **Yannic's decision, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given (it named the v5 job; carried over to v6 at
  11:05:16 UTC, and to this v7 job by decision C, with the same conditions; decided, not pending):** "GO for ONE H200
  start for stages 2b + 3 of
  patch 6afbe2f6 with the sealed v5 job. T3 starts it once v5 is sealed, a narrow re-check finds nothing to fix, and stage
  1 is recorded. Limits: up to 90 GPU-min for this start, and the eu-north1 spot price under $3/GPU-h (it was $0.79 at
  10:05 UTC)." **This replaces "33.28 left of 45" as the budget line for this start.** The 33.28 and 9-12 columns stay as
  the history of the earlier allowances.
- **Against the 90 (the arithmetic is MEASURED, the durations CLAIMED):** every row is below it.
  - expected: 21.60 to 24.27;
  - every arm cold: 31.70 to 34.37;
  - the session stops watching (row e) at S+5,080: 84.67, below by 5.33;
  - **the session's last command (v6, Kimi's note):** after the watch, up to three local commands may each take their
    default 30 s: the fuse disarm (only when STOPPED was observed) and two systemd timer checks (`session.py` cleanup).
    **The ceiling is arithmetic:** they end by S+5,080 + 90 = S+5,170 s at most, 86.167 min, below 90 by 3.833.
    **MEASURED, one scenario, not the bound:** Kimi's fake-clock audit with hanging commands ended at S+5,169.2 s =
    86.153 min (`tests/out/kimi_scripts/on_v12/post_watch_audit.json`; the same script on v7 is in
    `serving/m0e_20261105_v7/tests/out/kimi_scripts/on_v7/`). Neither number shows that the cloud actually stopped
    billing; that rests on the stop sequence, `STOP_NOT_CONFIRMED` and the manual stop.
  - **These three are PC-side commands, not VM work.** When they run, the VM is already STOPPED, or
    `STOP_NOT_CONFIRMED` was declared.
- **Both limits are enforced in code already; no bound was widened and none is added in v5, v6 or v7:**
  - **The 90 GPU-min:** the session's absolute deadlines (`box/operator/stop_plan.py`: `CONFIRM_END` = S+5,080) and the
    independent systemd-user fuse, armed before the start (S+4,840, stop timeout 180 s), end every stop and status
    command by 84.67 GPU-min (B4; `tests/test_stop_plan.py`). The session's last local command ends by S+5,170 s =
    86.167 min at most (arithmetic ceiling; 86.153 is one measured scenario), above.
  - **The price:** `box/operator/session.py:207-213` refuses the start unless there is exactly one eu-north1 `gpu-h200-sxm`
    quote, finite, in USD per GPU hour, with 0 <= price < 3. It must be used within 20 s (`:225`).
  - **Not bounded from our side:** a cloud that never honours a stop. Then `STOP_NOT_CONFIRMED`, and Yannic stops the VM
    from the Nebius console.
- **v5, v6 and v7 change no deadline, cap or duration:** `remote_preflight.sh` is v4's bytes; `stop_plan.py` is v4's code
  (v7 changes two comment / docstring lines; AST-identical apart from docstrings, `tools/seal_v14.py`); `session.py`
  differs from v6's only in its paths and the one release call (decision A). The rows are v4's. v8 to v13 change no
  deadline, cap or duration either (`tools/seal_v13.py`: `session.py`, `stop_plan.py`, `remote_preflight.sh`, `flow.sh`
  and the launcher's deadline lines are v12's apart from the packet path; v13 removes only Part A's stage cap of 240 s
  inside the unchanged stage 3 window). Nor do v14 and v16 (`tools/seal_v14.py`, `tools/seal_v16.py`: `session.py`, `stop_plan.py` and
  `remote_preflight.sh` are v13's bytes apart from the packet path; `flow.sh` and `run_m0e.sh` differ from v13's only in
  comments and the CUDA pin).
- **The report-only offline qualifier add-on** (Yannic's decision 3) is not part of v5. It changes nothing in this
  section.
- **No check was cut and no deadline shortened to fit.**
- **v4 makes rows a and e enforced bounds on our own commands (B4), not on the cloud:**
  - the idle-flag release now fits inside the recovery deadline, so attempt 1 starts by S+4,661 even when the release
    times out;
  - no session stop starts at or after S+4,835, and no status read runs past S+5,080, also on a late entry.
  - **MEASURED** on fake clocks with the enclosing cleanup (`tests/test_stop_plan.py` C10-C13, F10-F12):
    - v3 started attempt 1 at S+4,680.2 in Sol's case;
    - v4 starts it at S+4,660.0.
- **What a test now backs (MEASURED on CPU, 2026-11-06):**
  - the deadline arithmetic, the stop sequence and the envelope rows, through the enclosing cleanup (`tests/test_stop_plan.py`);
  - `STAGE2B_CAP` = the launcher's step-cap sum (C3);
  - that no stage 3 step starts after any stage 2b failure (`tests/dryrun_flow.py`);
  - that the box's idle check cannot stop the job while the guard runs, and v7's guard contract with its residual cases
    (`tests/test_idle_guard.py`, section 1);
  - the arm driver's mechanics with the real `client.py` (`tests/test_stage2b_arm.py`).
- **Still CLAIMED:**
  - every H200 duration: cold 365 to 390 s, derived; warm 81 to 87 s and the client times, MEASURED on 2026-10-27 with the
    image of that date;
  - the patched arm's cache carry-over on the H200;
  - setup and overlay times;
  - stage 3's 400 to 560 s;
  - sync and preflight, and the two new SSH calls;
  - that a cloud stop takes the 29 s measured in three sessions.

**Stage 2b step caps (CLAIMED; their sum is `STAGE2B_CAP` = 3,520 s, which `tests/test_stop_plan.py` recomputes from the
launcher):**
- setup 650: snapshot 20, container 120, probe 30, make_tiny 120, verify 60, model md5 60, overlay 240;
- each arm 840 inside the driver (health 600, two clients 60 each, proof 30, stop 90), plus a 20-s outer KILL margin and
  a 20-s gate;
- teardown and handoff 200;
- final scorer 30.

The health window is about 1.5x the cold estimate. An arm that runs past its cap fails as written.

**Deadlines, from S** (`box/operator/stop_plan.py`; v2's offsets after the box hard end, moved out by `STAGE2B_CAP`):
- launch by S+300; the idle-script receipt, like every pre-launch step, by S+290;
- box hard end S+4,570;
- polls until S+4,600;
- recovery by S+4,660. v4: its retries end by S+4,640. The one idle-flag release (at most 20 s) is clipped to end by
  S+4,660, and skipped at or after it (v7: the flag then stays, covered by the stop sequence and the fuse, section 1 R2);
- stop attempt 1 by S+4,661 (120 s);
- attempt 2 by S+4,790, cut at S+4,835; no session stop command at or after S+4,835, also on entry;
- fuse at S+4,840 (stop 180 s, then status 60 s);
- watching ends at S+5,080, absolute, also on a late entry.

If the VM is not STOPPED by then: `STOP_NOT_CONFIRMED`, and Yannic stops it from the Nebius console. A cloud that never
honours a stop has no bound from our side.

**Cheaper failure paths (CLAIMED):**
- the live idle script is neither known version: the session stops before the sync, about 2 to 3 GPU-min;
- a flag on the box that decision D does not delete (section 1, R7: of this boot, not a regular file, or btime
  unreadable): the guard refuses, the launcher exits 2 seconds after its start, and the session fetches and stops: about
  3 to 4 GPU-min;
- setup refused, e.g. the overlay differs from a55ab7d5: about 4.3 GPU-min;
- stock_a never healthy: about 14.5;
- a failed stock_b or patched arm: in between.

## 8. Pins

`PINS_m0e.md5` lists every input the launcher reads:
- this prereg and the patch;
- `box/run_m0e.sh`, `flow.sh`, `detached.sh`;
- the stage 2b scripts (`stage2b_arm.py`, `make_overlay_m0e.py`, `stage2b_score.py`, `stage2b_handoff.py`, `verdicts.py`)
  and the idle guard (v7: `idle_guard.py`) with the scorers' shared schema module (`strict_schema.py`);
- the stage 3 probe and scorer (v13: re-pinned to the one-build patch; v14: to 8c74d628 with the 32-row calls);
- the operator `session.py` and `stop_plan.py`;
- the manifests: items, fetch plan, tree, the a55ab7d5 file list, symlinks, base originals and their md5s;
- the five tiny_muse tools;
- the nine reused pinned files of v2.

`MD5SUMS_m0e` covers this directory except `REPORT.md`, `STAGES.log` and `tests/out/`. The operator files outside PINS
(`remote_preflight.sh`, `host_memory.sh`, `check_pins.template.sh`) are covered by MD5SUMS, and `check_pins.sh` compares
the ops copies with them.

## 9. Exemption: numerics only (GRANTED by Yannic, 2026-11-08 ~10:12 UTC; carried over to v6 to v12; granted for v13 by its GO, 2026-11-09 ~00:20 UTC; for v14 by its GO for md5 8c74d628; carried over to v16, the same md5)

**Requested (v4's text, unchanged), and now granted:** that the standing rules for timing work are not applied to this job:
- renamed A/A;
- balanced arm order;
- the P4 clock gate;
- the per-kernel nsys pass on both arms.

**Yannic's decision, 2026-11-08 ~10:12 UTC (AskUserQuestion), as given:** "Numerics-only exemption (section 9): GRANTED
for this job, exactly as requested there (renamed A/A, balanced arm order, P4 clock gate, per-kernel nsys pass not
applied)." It was given for the v5 job and covers nothing beyond these four rules. **It carries over to v7 (decision C),
to v8, to v9, to v10, to v11 and to v12 with the GO. Yannic's v13 GO granted it for v13 ("numerics-only exemption as
before"); Yannic's v14 GO (header) grants it for this job, md5 8c74d628c594bf6cc44854312005b360 ("numerics-only
exemption"). Decided, not pending.**

**Basis (CLAIMED):**
- **Neither stage makes a timing, speed or performance claim,** and no verdict compares durations.
- **Stage 2b has stock controls, for output comparison only.** Two stock servers (stock_a, stock_b) are the controls of
  condition 2. The fixed order stock_a, stock_b, patched is part of that condition's definition (patched against the
  first stock run, STAGES.md), not a timing design. Its other conditions are token counts, package identity and log
  lines, none of which depends on clocks or order.
- **Stage 3 has no second arm.** Its verdicts are bit-level and statistical numerics on one GPU from deterministic builds
  (v2-v12: `-DOKC_DET=1`; the one-build patch fixes its former constant defines in the source, CLAIMED from the
  builder's REPORT).
- **Seconds are diagnostics, except one cap.** Admission seconds, phase times and startup seconds are budget
  diagnostics, compared with nothing and never a verdict input. The one exception (v9, Sol's v8 finding 3 note): a
  stage 2b server must be healthy within its window (section 2, at most the sealed 600 s), a pass/fail cap on readiness;
  no verdict compares durations between arms or runs.
- **An nsys pass** would spend box minutes without informing any verdict.

## 10. Report-only work: not in this job (v16, Yannic's decision F)

- **No report-only step runs in this job.** The decode-width rows (Opus's notes N2 and N3 on 8c74d628) and the companion
  SM90 GPU regression test (Sol's FIX FIRST item on 8c74d628) move to a separate, later, report-only job on its own H200
  start (decision F, header). It is planned in `REPORT_ONLY_JOB_PLAN.md` and not built.
- **History.** v14 and v15 ran both inside this job, as report-only additions. Sol's re-checks found that they could still
  move a verdict:
  - v14: a decode-row fault inside Part B lost the items; the companion's pre-cleanup snapshot spent the cleanup's time;
  - v15: a failed archive recovery deleted correct verdict inputs; the companion's optional setup was not time-bounded.

  Their texts are in `serving/m0e_20261109_v14/PREREG_m0e.md` and `serving/m0e_20261109_v15/PREREG_m0e.md` section 10.
- **What v16 has of them: nothing.**
  - no decode stage or rows; no `25_decode/` or `40_companion/`; no archive or restore; no companion, tree copy or
    companion pins or sync line;
  - the scorer's `load` / `load_items` / `final` are v13's code, and it writes no report-only section;
  - the mutation test is v13's bytes (no report-only whitelist rules).

  `tools/seal_v16.py` checks each of these (REPORT section 3).
- **The t32 / t1024 margins** (note N3) need no box time: they are in the verdict's own records (`clean.t32`, `clean.main`
  and the defects) and can be computed afterwards from this job's fetched results, read only (`REPORT_ONLY_JOB_PLAN.md`).
