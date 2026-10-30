# Window B results plan: T3's INDEPENDENT plan (2026-10-31 00:30 CET)

Written before KernelLab's plan, per Yannic's rule (d). KernelLab writes its own first, then we compare and agree.
Yannic 00:2x CET: "You may run a VM run when everything is ready then prepare everything that is clear after the run. Coordinate with Grok Bot on what to do with the results of the run."

## 0. Principles
- **Read pre-registered rules first, then look at numbers.** Every job's reading rule was fixed before the data: spec Gates, each README, power b §6. A result that doesn't fit its rule is reported as is, never re-cut.
- **Every number is copied by script** (abstat, build_table, ft1_report, the floors converter), with its source file and pass. No agent writes a number.
- **"Time moved, not removed":** every A/B and every timing row reports where time moved from and to.
- **Rejection standard (KB Rule 5):** a failed or NOISE arm closes that implementation only, never the direction.

## 1. Per job: what is clear right after the fetch (no judgment needed)

| job | output | pre-registered reading | produced by |
|---|---|---|---|
| t3-dab-warm-b | s8d_def_gate | warm-up OK (the O1 / RR path lines) | T3 |
| +t3-s10v-ab-b | s10v_def_ab | abstat v2.1 aggregate + per-shape Holm vs **v2bw4**. The working agreement needs CI-low above the 1 % decode band for a claim. Any per-shape REAL LOSS = no submit (watch d32 full) | T3 runs abstat; KernelLab re-runs it independently |
| W10 ON / OFF | s10_on_gate, s10_off_gate | GATE ALL OK + SOAKS OK in both O1 states; judge-like soaks 0 fails; b2b v1f 0 fails; synccheck 0 errors | T3 |
| t3-s10-skew-b | s10_skew | smem 147,328 B (else STOP); router ids + weight bits match stack8d and the reference in both O1 states; memcheck 0 errors; a `__trap` = FAIL | T3 |
| t3-f1-spans-b | f1_spans | Q6: per-kernel spans np2c / np2d / np2f vs np2cb (the noise / drift check), where the boundary fold lost | T3 table, KernelLab reads |
| t3-m1-b | m1_moe_ncu | Q2: SASS instruction mix + stall reasons of c1b's WGS consumer loop at bs32 / 256. "NO tensor-core loop found" → `--replay-mode application` in a later window | T3 table |
| t3-a1-b | a1_attn_stamps | Q1: per-step stamps in one KV tile + the finalize / merge chain, sd1 / sv1, 2 processes. Read as an ordering / phase map, not additive µs | T3 table |
| t3-floors-b | floors_b | `floors_to_tt.py --dir` → tt_stream.json / tt_noop.json; compare with job 0245's curve and the cited 0.55 µs | T3 |
| FT-2 bf16 / prefill | ft2/<key> | README gates G1-G5 (A/A, nsys vs P1 within 3 %, route tables per process) | T3 (build_table) |
| phase bf16 / prefill | ft_phase/<key> | shapes_sel.txt (covered % of weight × excl_us), phase CSVs; rows labelled "ncu-proportion x clean time" | T3 |
| FT-1 p0 | ft1/p0/capability.json | which tools work (ncu full node / graph, import source, gpu-metrics, counters) | T3 |
| guarded phase × 4 | ft_phase/<key>/guard.txt | SKIP or RUN, by the capability file | T3 |
| FT-1 P1 / P1s / P2 / P3 / report | ft1/<p>/ | GATE_FLOOR (floor sum within 1 % of SOL), "split distorted" (nsys vs P1 > 3 %), stamp A/A ≤ 1 %, `PHASE DATA MISSING` lines, the clock-after-restore + P4 rule (README 31a nits) | T3 |
| power tail J2 / J1 | power_cap_b | D1, pre-registered: positive if trywait−none ≥ 3 × (trywait_h−none) AND ≥ 2 W; the smoke shows every arm's ref_ok | T3 → sizes window C |

Also, for every job: `windowB_2026-10-31/clock_gate.txt` (if not PASS, groups 7-28 never ran), LOGS_MISSING, every rc, and the P4 busy-clock summary.

## 2. Decisions that follow (each with its owner)
1. **stack10 submit package → Yannic.** Contents:
   - s10v verdict + W10 + skew;
   - the clean reviews (Kimi, DeepSeek, KernelLab);
   - the judge check b51f1ab5 (2.144× on one draw vs the v2bw4 mean 2.1091).

   The decode submit stays HIS decision: the 10-30 agreement is "Wed 4 Nov ~20:00 CET", and his 21:32 note says "hold until the checks have run". I prepare the package and ask him once (AskUserQuestion). No autonomous submit.
2. **Window C (power)** sized by D1: the falsifier only (~30-45 min) if Hopper already suspends, else + the energy arms. A proposal to Yannic with the price after KernelLab's review. It needs the host-lock release helper (build now, §3).
3. **Q1 / Q2 / Q6 answers** (A1 / M1 / F1) → a short answer note each, MEASURED vs CLAIMED, with the next causal test if open. T3 drafts, KernelLab reviews.

## 3. Desk work to PREPARE NOW, during the run (all of it is clear before the data)
1. **FT-1 P3 → desk phase split (Option 2).** Export `--page source --print-source sass --csv` from every FT-1 `ncu_node.ncu-rep` with the local ncu 13.4 (MEASURED to work on box reports). Map the results to (side, shape, kernel) with FT-1's `plan_ncu_node.json`. Run `phase_attr` → the `ft_phase` reader format. A builder (Sonnet high), tested on the local FT-1 run's files and the c7 reports.
2. **build_table window-B configs:** fill the real result paths into `configs/windowB/*` (templates exist). One config per problem + stack10, with `tt_stream.json` / `tt_noop.json` from floors_b (fallback: `measured_floors_earlier/`).
3. **B4:** a reader for FT-1's stack10 stamp npz (start from `ft1_stamps.py`), so decode gets per-phase rows from stamps (the only per-phase gain source).
4. **B6:** an `nsys_report.py` grid column, re-run at the desk on the fetched raw traces.
5. **B1 (optional):** count distinct experts per prefill shape with the reference router on the judge-seed inputs (CPU) → turns IMPLIED into actual.
6. **The power host-lock release helper** for window C (KernelLab offered to review it), plus the D2 probe line and (c)'s two queue lines, all held.
7. **The results report template:** one table per job with the reading rule, the verdict, the source file and "time moved from / to".

## 4. The timing table (after the numbers exist; the agreed t264u process)
1. `build_table.py` on every window-B config → numeric tables (script only).
2. Blind reasoning agents, each on a DIFFERENT model, each blind to the others and to KernelLab: Kimi K3.1 Pro, DeepSeek V4.1, and one more that built nothing in window B. KernelLab zw: prefer reviewers that built nothing, so not Opus / Sonnet, which built FT-1 / FT-2. A third non-Anthropic model if available, else Opus as the least-involved Anthropic model.
   - Plus KernelLab independently.
   - Per row they write only: the timing reason (or "at floor"), cuttable or not / needed or not, and how to cut.
3. **Merge (T3):** agreement = confirmed; any disagreement → listed with a causal test; never a majority vote.
4. **Output:** per problem, the rows sorted by µs-to-gain, with the levers ranked by expected score % (the per-load conversion). Then the plan for the remaining kernel-track days (deadline Nov 4 23:59 PT) and the serving desk list.

## 5. Order of work after the fetch (proposal)
1. **Within ~30 min:** the clear verdicts (§1), the stack10 package question to Yannic, the D1 verdict.
2. **Next:** build_table on FT-2 / phase / FT-1 + floors; the FT-1 desk phase split.
3. **Then:** the blind agents + KernelLab on the tables; the Q1 / Q2 / Q6 notes; the window C proposal.
