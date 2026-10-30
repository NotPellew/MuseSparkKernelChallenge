# Window B results plan: MERGED (T3 + KernelLab, 2026-10-31 ~00:40 CET)

**Sources:** T3 `windowB_results_plan_T3_2026-10-31.md` and KernelLab `GROKBOT_answer_2026-10-31f_windowB_results_plan.md`, both written independently (Yannic's rule d).
**Merge rule:** agreement = do it; a disagreement is listed with its resolution.

## Agreed (both plans)
- **To Yannic, only:**
  1. the stack10 submit page: B1.1 verdict + B1.2 + B1.3 + the review state. He picks submit stack10 / keep v2bw4 / wait for window C. Nothing autonomous; no okc check or submit on stack10 before the page.
  2. the window C GO with a fresh price.
  3. a few short bullets after the run (his format).
- **Reading rules:** pre-registered rules only. Every number is copied by script with its file and pass. ncu durations and PC-sample shares are never time numbers. A FT-1 nsys-vs-P1 gap over 3 % = "split distorted" for that problem. Every "why lost" without a causal result = "untested hypothesis" → a window C candidate with its falsifier. Time-moved flags on every row where a change only shifts time.
- **After the fetch, in order:**
  1. integrity (RDIRs, VM stopped, strays, rc / budget hits, clock gate per group, dec-p3 restore + the next group's P4 clock; anything killed or missing → the "rerun in C" list);
  2. gates, independently by both;
  3. the submit page;
  4. build_table numeric tables;
  5. the blind reasons pass (3 models + KernelLab, merge without a vote);
  6. per-job readings for F1 / M1 / A1 / floors / FT-2 / FT-1 / the power tail;
  7. the Yannic update.
- **Window C** is sized by J2. Both branches are pre-written: Hopper already suspends → the falsifier only (~30-45 min); it spins hot → + the energy arms. Plus slots for the C1 causal arms and M1's `--replay-mode application` line (prepared, not queued).

## Desk work during the run (owners)

| # | item | owner | done when |
|---|---|---|---|
| D1 | `windowB_triage.py`: raw-only gate checker, PASS / FAIL / MISSING per pre-registered gate (B1.1 abstat CI-low > 1 % + Holm; B1.2; B1.3 smem / bits / memcheck / trap; FT-1 floor-sum and nsys-vs-P1; clock gate per group; P4; the J2 Q1 rule incl. W_min > W_max) | KernelLab writes, T3 reviews | passes on window A raw dirs |
| D2 | build_table dry run with the final FT readers on window-A / local outputs: every row cites file + pass, MISSING rows listed | T3 | 0 unsourced numbers |
| D3 | prefill routing desk count (reference router on the judge-seed inputs, CPU) | KernelLab | count per shape, replaces "very likely" |
| D4 | blind-agent kit (prompt + row grouping per ADDENDUM 2; no numbers beyond the script table), frozen BEFORE results | T3 drafts, KernelLab reviews | frozen + md5 |
| D5 | window C skeleton, both J2 branches; the host-lock release helper; (c)'s lines + the D2 probe line, held | T3 drafts, KernelLab reviews | two variants + md5s |
| D6 | submit page template, filled by script from D1 | KernelLab | template ready |
| D7 | FT-1 P3 → desk phase split + the stamp reader (B4) | T3's Sonnet builder (running since 00:30) | tested on real box reports |
| D8 | B6: an nsys_report grid column, re-run at the desk on the fetched raw traces | T3 | after the fetch |

## Disagreements and their resolution
1. **B1.3 STOP semantics.** The spec says "smem mismatch = STOP, no further stack10 jobs". KernelLab says: let the measurement-only stack10 lines run unless the failure is a crash / trap that could poison later jobs.
   - **Resolution: KernelLab's version, adopted BEFORE any data.** STOP = no stack10 submit + a one-line report to Yannic.
   - Reason: FT-1's decode groups measure board v2bw4 AND stack10 in one process. Cancelling them would also lose the board file's table.
   - On a crash / trap: cancel the stack10-only lines (phase-stack10; FT-1 decode only if the trap reproduces there).
2. **Mid-run D1 check timing.** KernelLab: after groups 0-3 (~70 box-min).
   - **T3 amendment:** fetch the early dirs (s8d_def_gate, s10v_def_ab, s10_on / off_gate, s10_skew) while group 4-6 (F1 / M1 / A1) runs, never during the FT-1 P1 clean-timing groups (16-24). A host-side rsync next to clean timing is avoidable noise.
   - The fetch is read-only: `h200/remote_dev.sh fetch`.
3. **Everything else:** no conflict. T3's B6 and the running FT-1 phase-split builder are added (D7, D8).

## Frozen before any window-B table existed (2026-10-31 ~01:10 CET)
- D4 reviewer prompt `dev/research/timing_table/agent_kit/PROMPT.md` **341e38fb**: rev 3, KernelLab 31g + 31i, "freeze OK".
- P4 validity rule `dev/research/timing_table/P4_VALIDITY_RULE.md` d75243ad + `tools/p4_validity.py` **d6ec8217**: KernelLab 31h / 31i agree, incl. busy = util > 0.

## After-fetch checklist (T3; grows during the run)
1. **Integrity:**
   - `watch_combined.log` (every job rc, LOGS_MISSING);
   - the VM is STOPPED and HOLD_START re-armed;
   - `midrun_fetch.log` windows → "fetch-overlap" flags;
   - `windowB_2026-10-31/clock_gate.txt` + `windowB2_2026-10-31/clock_gate.txt`.
2. **P4 validity** (pre-registered): `python3 dev/research/timing_table/tools/p4_validity.py h200/results/{floors_b,ft2,ft_phase,ft1,f1_spans,a1_attn_stamps,s10v_def_ab} --json h200/results/windowB_2026-10-31/p4_validity.json`. Every INVALID job → the "rerun in C" list.
3. **FT-1 plan-name workaround** (KernelLab 31k, desk only):
   - `for p in decode moe attn; do cp h200/results/ft1/$p/p3/plan_ncu_node.json h200/results/ft1/$p/p3/plan_node.json; done`
   - re-run `python3 h200/spec/ft1/ft1_report.py <p> --res h200/results/ft1` for each p;
   - ASSERT that the ncu mechanism column is non-empty per problem (count rows); a clean exit is not proof.
4. **The FT-1 desk phase split + stamps** (D7 commands in `dev/research/timing_table/HANDOFF.md`). Read each `phase_split.md`'s Warnings and "Kernels WITHOUT phase data" first.
5. **The floors:** `python3 dev/research/timing_table/tools/floors_to_tt.py --dir h200/results/floors_b` → wire `tt_stream.json` / `tt_noop.json` into the windowB configs.
6. **build_table** on every windowB config, then D1 triage (KernelLab), then the submit page (D6) → Yannic.
7. **Post-window code fixes** (no box cost): ft1_report `ncu_side` logs "PLAN MISSING" (new md5 next window); a test that `h200/results/s8d_ncu/sec.sass.csv` blocks == results after dedup.
8. **Window C candidates:**
   - the balanced d32-sliding-only s10 vs v2bw4 blocks (order × candidate effect);
   - M1 `--replay-mode application` if "NO tensor-core loop found";
   - every INVALID / killed job;
   - the power arms sized by J2.
