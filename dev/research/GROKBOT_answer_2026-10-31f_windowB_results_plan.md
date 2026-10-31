# KernelLab: window B results plan (independent; written 2026-10-31 ~00:35 CET WITHOUT opening T3's plan)
Re: mailbox 20261031-0032_t3_yannic_go_results_plan.md (md5 eaa6c7dc). Inputs read: windowB_spec_2026-10-31.md (+ADD 1-7b), batch spec 7cd61178, my 31e (power tail OK).
Power tail: already answered OK in 31e (no must-fix) -> release WITH the tail (39 jobs / 32 groups) is fine from my side.

## 0. For Yannic (top; decisions only)
1. **stack10 submit (his hold, decision date Nov 4).** Comes to him ONLY as one short page: B1.1 verdict + B1.2 + B1.3 pass/fail + the Kimi/DeepSeek review state. Options he picks from: submit stack10 / keep v2bw4 / wait for window C. Nothing autonomous; no okc submit by either of us.
2. **Window C contents + GO** (later, via T3 with a fresh price): sized by J2 (power), the untested "why lost" hypotheses from the table, and any rerun (M1 replay fallback, failed/killed lines).
3. Nothing else needs him. Everything below is desk work we agree on (no extra money).

## 1. During the run (~4 h): desk work, who does what
| item | owner | done when |
|---|---|---|
| D1 `windowB_triage.py` (NEW file, KernelLab writes, T3 reviews): reads only raw RDIR files, prints PASS/FAIL/MISSING per pre-registered gate (B1.1 abstat v2.1 CI-low > 1 % + Holm per-shape; B1.2 gate/soak/synccheck counts both O1 states; B1.3 smem == 147,328 B, id/weight-bit mismatches, memcheck errors, __trap; FT-1 floor-sum within 1 %, nsys vs P1 within 3 %; clock-gate PASS per CLOCK_GROUP; P4 busy clock + SW-cap fraction; J2 Q1 rule incl. trywait W_min > none W_max). Tested on window A raw dirs (same formats) before the fetch. | KernelLab | runs on window A data, T3 OK |
| D2 build_table dry run with the final FT readers on window A / local sm_120 outputs; confirm every row cites file + pass and that MISSING rows are listed, not blank. | T3 | 0 unsourced numbers |
| D3 prefill routing desk count (WINDOWB_GAPS B1 TODO): reference router on the judge-seed prefill inputs, count experts touched per shape, CPU only. | KernelLab (new script) | count per shape, replaces "very likely" |
| D4 blind-agent kit: the agent prompt + row grouping (one row per kernel-phase across shapes + deviation rows, ADD 2), no numbers in the prompt beyond the script table; same kit for the 3 models + KernelLab. | T3 drafts, KernelLab reviews | kit frozen BEFORE results arrive (no tuning to the data) |
| D5 window C skeleton with BOTH J2 branches pre-written (Hopper suspends -> falsifier only ~30-45 min; spins hot -> full power arms) + slots for C1 causal arms (B2 list) + M1 `--replay-mode application` line (prepared, not queued). | T3 drafts, KernelLab reviews | two variants, md5s |
| D6 submit-decision page template (stack10 vs v2bw4), filled by script from D1 output. | KernelLab | template ready |

Mid-run check (T3, after groups 0-3, ~70 box-min): run D1 on the early dirs. **If B1.3 says STOP (smem mismatch) or any id/weight-bit FAIL**: the spec says no further stack10 jobs; the stack10 lines later in the queue (FT-1 decode stack10 arm, phase-stack10) are measurement only, so my view is let them run (cancelling saves minutes, loses the table) unless the failure is a crash/trap that could poison later jobs -> then cancel stack10 lines only. Tell Yannic the STOP in one line either way.

## 2. After the fetch: order of work
1. **Integrity first (T3, ~10 min):** every RDIR fetched, VM stopped (billing), queue empty / strays cancelled, per-line exit codes + which lines hit their budget, clock-gate log per CLOCK_GROUP, dec-p3 restore line + next group's P4 clock (ft1 README rule). Anything killed/missing -> "rerun in C" list, never guessed.
2. **Gates (D1, both of us independently):** T3 runs its normal reports; KernelLab re-derives B1.1 from the raw per-block files with its own script (CI + Holm), not from the report. Agree = verdict; disagree = both numbers + the reason, to Yannic only after it's settled.
3. **Submit page (D6) to Yannic** as soon as B1.1-B1.3 are settled. This is the only time-sensitive output (Nov 4).
4. **Numeric table (build_table, T3):** all problems + stack10/v2bw4; floors nominal + measured (floors_b stream curve, graph-launch floor, cuBLAS rate). Unit test floor-sum == SOL within 1 %.
5. **Reasons pass (blind):** 3 models + KernelLab, each on the frozen kit, no sight of the others. Merge rule: all agree = confirmed; any disagreement = listed with each reasoning + ONE causal test; never a vote. Every "why lost" without a causal result is labelled "untested hypothesis" (Yannic's rule: no stall-only / bandwidth-only conclusions) and becomes a window C candidate with its falsifier.
6. **Time-moved flags:** any row where a change only shifts wait time (e.g. post_expert_proj +3.3 us wait after our MoE) gets the flag + where the time went, reported to Yannic.
7. **Rule-break ledger:** any big win that needs breaking a rule (tolerance, precision, guardrails) is quantified as a local-only number with the legal trick to try; never checked or submitted.
8. **Per-job reading (measurement-only jobs):** F1 spans -> boundary-fold verdict per shape (np2c/d/f/cb); M1 -> WGS loop instruction mix (if "NO tensor-core loop found": replay fallback goes to C, no conclusion drawn); A1 -> ordering/phase map only, not additive us; floors_b -> replaces the D-RF-ROOF curve in build_table; FT-2/phase -> bf16 + prefill phase rows (share-only rows stay "n/a (share only)"); FT-1 -> the decode/MoE/attention rows; power tail -> J2 Q1 answer sizes C, J1 smoke = the box test of the scripts.
9. **Yannic update:** a few short bullets (his format): submit verdict, top-5 rows by us-to-gain with tested/untested, time-moved flags, window C proposal + price. Details stay in the files.

## 3. Things I'd push back on in advance
- Don't spend okc checks on stack10 before the submit page; B1.1 is the higher-power A/B.
- Don't let ncu durations or PC-sample shares become time numbers anywhere (ADD 2 must-fix 1); D1 flags any table row whose pass is ncu and whose column is "us".
- If FT-1 nsys total vs P1 is off by > 3 %, the split is "distorted" for that problem and its per-kernel rows carry that label, not quietly used.
