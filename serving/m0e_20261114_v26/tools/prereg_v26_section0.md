# PRE-REGISTRATION: M0e v26 box job, stage 2b (tiny model), stage 3 (real weights) with its v2e extension, then the report-only memory part, on the v2e patch {{NEW8}} on SGLang 297e54fd (made by tools/repin_v26.py from this template; NOT RUN)

## 0. v26: what changes against v25 (this section governs; v25's pre-registration below governs everything else)

**Why v26.** v25's job ran CLEAN on the H200 on 2026-11-13, 06:08:51-06:23:00 UTC (14.667 GPU-min, MEASURED by the
operator): STAGE 2 PASS, STAGE 3 PASS and the memory part PASS for v2d 11cb23e8 (`h200/results/m0e_20261113T051840Z/`).
v2e is v2d plus the large-call path of `serving/m0e_v2e_20261114/DECISION_fable.md` (Fable 5.2, md5 5c73b1e5): for calls
of at least 8,192 tokens, the routes are regrouped by expert in front of the unchanged WGS kernel, as an eager node of
SGLang's breakable prefill graph. This job is DECISION section 4: the one H200 start for v2e. v25's sealed files are
unchanged (PREREG 251a51ec, PINS b7c3c603, MD5SUMS 4fddb513).

**The patch.** `serving/m0e_v2e_20261114/patch.diff`, md5 **{{NEW}}**, {{SIZE}} B, {{NFILES}} files ({{NMOD}} modified base
files, {{NADD}} new), from the v2e packet (its MD5SUMS md5 begins {{V2SUMS}}; the full md5 is in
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
- `patch.diff`; `manifest/tree_m0e.md5` (the v2e packet's `evidence/tree_v2e.md5`: {{NFILES}} paths, v25's 14 among them);
- `box/m0e_score.py` (`EXPECTED_PATCH_MD5`) and `box/stage2b_score.py` (`PATCH_MD5`): {{NEW8}};
- `box/stage2b_score.py` `BASE_MODIFIED`: the 297e54fd md5s of all {{NMOD}} modified base files, read from
  `manifest/base_297e54fd.md5` (v25 listed v2d's 3; v2e also modifies `srt/models/muse_spark.py` and
  `srt/managers/scheduler.py`; without them the package proof would call those two "new files in the image");
- `tests/fixtures_scorer.py` (X17a the v2e literal; X17e new: 11cb23e8 as the run identity is INVALID),
  `tests/fixtures_stage2b.py` (P0; L4d new: an overlay built from 11cb23e8 fails), `tests/image_dryrun.py`;
- `tests/fixtures_cpu.py` ({{NFIX}} cases) and `tests/prove_device_code.py`: the v2e packet's files, usage path only
  (item 10's record read from that packet);
- `manifest/proof_dependencies.md5`; `tools/run_tests_v26.sh`; this section.

**Stage 2b: v25's rules, unchanged.** The tiny server's `[fast-moe]` lines stay exactly v25's two forms (the two
per-layer refusals by `_check_ep` and the per-rank ledger line). v2e's one new line, the startup summary
(`admission.SUMMARY_FORMAT`), is **not logged on the tiny model**: the model's `log_startup_summary` returns before
logging when no experts layer is eligible (`patch.diff`, `MuseSparkTextForCausalLM.log_startup_summary`), and
`_fast_moe_eligible` is false on the tiny model (32 global experts at EP1; it needs at least 64), as stage 2b's "STAGES 3"
rule already states. So the scorer's rule "any other `[fast-moe]` line fails" stays, and that line would fail it too
(DECISIONS.log.t3: stricter than the agreed default of accepting it, because it cannot legitimately appear). The
package proof checks {{NFILES}} paths (re-pin above). The tiny model does not exercise the node (DECISION F10).
For the record (the frozen packet's REPORT.md section 3): the summary line's literal is `"[fast-moe] %d experts layers:
%d fast, %d stock Marlin (reasons: %s); calls of %d tokens or more regroup routes by expert: %s"`, and the first fast
layer's per-layer line gains a `regroup:<stat>` token. No scorer of this job pins a fast layer's line: stage 2b pins
only the stock refusal line (`LAYER_LINE`) and the per-rank ledger line (`SUMMARY_RE`), both unchanged in v2e, and the
tiny model has no fast layer; stage 3 and the extension match no `[fast-moe]` text. So no allowance is added for it.

**Stage 3: v25's Part B on the 20 held-out items, unchanged**, then the extension (0.X) inside stage 3's window. **Stage
3 PASS needs both**: `box/verdicts.py` takes the extension's verdict when Part B passes (below).

**The memory part: v25's, report only, unchanged** apart from one consequence of the larger file set: its v2c arm's
expected file md5s now cover all {{NFILES}} recorded paths (a path v2c does not touch has 297e54fd's bytes or is absent,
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
  - **U:** analytic bound {{M1_U}} B (any uniform realisation with at most 24,576 rows; the analytic peak at the builder's
    seed is 405,456,384 B: Y 402,653,184 + the plan outputs + `pos` + `le`), so **M1 <= {{M1_BU}} B**;
  - **A** (all-local, 8 passes of 2,048 tokens): analytic bound {{M1_A}} B (analytic peak 305,284,096 B), so
    **M1 <= {{M1_BA}} B**.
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
- `v2_stage1`: the v2e packet's own stage 1, from its own private copy, must report `STAGE1_SUITES PASS ({{V2N}} of {{V2N}})`;
- four fail-first controls: v25's scorers refuse the v2e identity (X17a, P0), v25's tree md5s refuse the v2e tree, and
  v26's refuse the v2d tree;
- the extension: `ext_plan_regenerates`, `fixtures_v2e_score` (every rule at both sides of its bound, every INVALID and
  INCOMPLETE path, the verdict precedence), `mutation_v2e_score` (field mutations of the PASS / GO records: 0 false PASS,
  0 false GO, 0 crashes), `test_ext_section` (the launcher's extension section under stubs), and `v2e_dryrun_local`
  (every probe stage in the judge image on this PC's GPU with a stand-in kernel: plumbing only).
