# PRE-REGISTRATION: M0e v29 box job, v28 re-pinned to the v2f patch {{NEW8}} on SGLang 297e54fd, with the stop-rule harness repairs and v2f's H200 rules (made by tools/repin_v29.py from this template; NOT RUN)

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

- **v2f {{NEW}}**, {{SIZE}} B, {{NFILES}} files ({{NMOD}} base files modified, {{NADD}} new). The packet is
  `serving/m0e_v2f_20261115`, its MD5SUMS md5 {{V2SUMS}}.
- Its stage 1: {{V2N}} of {{V2N}} suites and the fixtures {{NFIX}} of {{NFIX}} (`evidence/stage1/`), re-run here as the suite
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
