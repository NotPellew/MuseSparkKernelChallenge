# PRE-REGISTRATION: balanced d32-sliding-only A/B, stack10 vs the board file v2bw4 (window C optional group `wc-s10v-d32s-bal`)
Written 2026-10-31 (~01:25 CET) by the window-C builder (Sonnet 5.5) BEFORE any data of this test exists. Needs KernelLab's review before release. Labels: **MEASURED** = a file/number in the repo, **SIMULATED** = my Monte Carlo with an ASSUMED noise, **CLAIMED** = an estimate or someone's statement.
The rule, the blocks, the thresholds and the verdict names below do not change after data exists; a change = a new pre-registration + a new run (same discipline as `dev/research/skew_ratetest_prereg_2026-10-31.md`).
This test only reads a timing; the submit decision stays with Yannic (the pre-registered v2.1 gate B1.1 "any per-shape REAL LOSS -> no submit" is not touched by it).

## Question
Window B job 0719 (KB `D-WINDOWB-S10V`, `h200/results/s10v_def_ab/`, 6 blocks, 12 shapes): stack10 vs v2bw4 read REAL WIN overall (0.9825), with **d32 sliding the only per-shape REAL LOSS** (1.0041, Holm CI [1.0018, 1.0060]) under abstat v2.1. KernelLab's own re-derivation (paired t, df 5) read the same shape as NOISE (1.0037 [0.9962, 1.0112]) and showed an **order x candidate interaction**: AB blocks higher than BA blocks, A/A without that effect. Two explanations, and they predict different things in a balanced one-shape test:
- **H_pos, position-dependent state** (the process/graph/capture position, clock or cache state that favours the candidate captured/timed FIRST or SECOND): the order effect belongs to the harness. Prediction: it **also shows in the A/A** (a renamed copy of v2bw4 as B) once the blocks are balanced.
- **H_s10, stack10 itself** is slower at this shape (e.g. the carveout/driver-switch story in KB `D-V1Z-INLAYER-T8`, which is still a HYPOTHESIS): prediction: **B/A > 1 in BOTH orders**, A/A clean.
They can both be true (MIXED) or neither (NO_EFFECT). The test does not locate a mechanism.

## MEASURED background (the real window-B block files, `h200/results/s10v_def_ab/{ab,aa}/block_<i>.json`, d32 sliding key only; per block r = median over the 40 reps of B/A, in % above 1)
| arm | AB blocks (1, 3, 5) | BA blocks (2, 4, 6) |
|---|---|---|
| ab (stack10 / v2bw4) | +0.88 +0.48 +0.56 (mean +0.64) | +0.25 +0.29 -0.02 (mean +0.18) |
| aa (v_aa_v2bw4 / v2bw4) | +0.05 +0.06 -0.03 (mean +0.03) | -0.04 +0.12 -0.06 (mean +0.01) |
My per-block numbers differ from the KB row (AB +0.96 / +0.71 / +0.47, BA +0.18 / +0.13 / -0.18); I did not find out why (a different statistic in KernelLab's script is my guess, CLAIMED). Block-to-block sd about 0.2-0.3 % (MEASURED, 3 blocks per cell: a weak estimate). Replay about 175 us (MEASURED), so one block is cheap.
Applying THIS pre-registration's rule to those 3 + 3 blocks (not valid: it needs >= 4 per order) would read UNRESOLVED (ab pooled +0.41 % [+0.09, +0.73]; BA mean's interval contains 1.0; no order effect in the A/A at that n). Descriptive only.

## Design
- **One shape**: `batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft` = index 4 of lab's `SCORED`, case seed 4246 (the seed it had in window B's 12-shape blocks: the INPUT is the same). `problems/decode_layer/rebase/lab/ab_block.py` cannot restrict shapes (MEASURED by reading: it loops over all `lc.SCORED` with seed 4242 + index), so `h200/spec/windowC/ab_block_d32s.py` imports it, replaces `SCORED` by that one shape, keeps the seed, and calls its **unmodified** `main()` (load/prepare order, capture order, cold-L2 flush, event timing, empty-graph correction, JSON).
- A = the board file `problems/decode_layer/np2rr_v2b/cand_v2bw4.py` (md5 7e60888d, pinned in the job), B = `stack/stack10/cand_stack10.py` (md5 1c7a451e, the file window B timed, pinned). A/A: B = `o1_nobarrier/v_aa_v2bw4.py` (a renamed copy of A, same as window B).
- **12 blocks per arm = 6 AB + 6 BA** (`S10V_BLOCKS`, must be >= 8 and a multiple of 4), **100 reps per block** (`S10V_REPS`; window B used 40), each block a fresh process. The A/A arm runs in the SAME balanced pattern. Within each pair of blocks (same index, same order) the arm that goes first alternates every second pair (aa, aa, ab, ab, ...), so (order x arm-first) is balanced as well.
- Same infrastructure as `s10v_jobs.sh`: `merge_ab.py` -> `abstat.py` v2.1 (printed, context only; its Holm "REAL LOSS/WIN" is NOT the decision rule here) and the pre-registered reading below (`s10v_d32s_analyze.py`).
- Correctness gate: each block's reference check (`ok`; `BAD` fails the block); window B's soaks/gates are not repeated (their logs are not synced to the box; the job prints them if present).

## The rule (`s10v_d32s_analyze.py`; all intervals two-sided 95 %, Student t, df floored to an integer)
Per block: r = median over reps of (B/A). Per arm and order: mean of r, t interval (df = n - 1, n = 6). Order effect D = mean(AB) - mean(BA) with a Welch interval. Pooled ab mean over all 12 blocks (t, df 11).
- **S_STACK10** := arm ab: the lower bound of the mean ratio is > 1.0 in **both** orders, AND arm aa's pooled interval contains 1.0 (a control that is itself above 1.0 cannot support "the candidate"). *(The second clause was added after my simulation: without it, a pure order effect with BA slightly above 1 read MIXED 38 % of the time.)*
- **S_POS** := arm aa: D_aa's interval excludes 0 and D_aa has the sign of D_ab ("the order effect also shows in the A/A in balanced blocks").
| signatures | verdict | meaning |
|---|---|---|
| S_STACK10 only | **STACK10** | B/A > 1 in both orders with a clean A/A: stack10 itself is slower at d32 sliding by about the pooled amount. The localisation work (FT-1 P2, carveout arms) is then justified; the gate B1.1 stands. |
| S_POS only | **POSITION** | the order effect reproduces in the A/A: window B's d32 sliding "loss" is explained by position-dependent state of the harness, not by stack10; stack10 is not implicated by THIS shape. (Does not clear the pre-registered v2.1 gate by itself: Yannic decides.) |
| both | **MIXED** | both signatures; report the two effects separately, no single cause. |
| neither, pooled ab interval contains 1.0 | **NO_EFFECT** | the d32 sliding loss is not reproduced at this power: window B's reading was noise. Not a proof of "no loss" below the power below. |
| neither, pooled ab interval entirely above 1.0 | **UNRESOLVED** | slower on average but neither signature explains it: report as is, no mechanism claim. |
| neither, pooled ab interval entirely below 1.0 | **WIN** | stack10 faster here. |
| INVALID | rerun everything, no salvage | fewer than 4 blocks per order in an arm, unequal AB / BA counts, a block without the shape or with `ok` false (a block that FAILED also makes the job exit 3), a non-finite ratio. |

## Operating characteristics (SIMULATED, `python3 -I h200/spec/windowC/s10v_d32s_analyze.py --selftest`, 2000 runs per row, block sd ASSUMED 0.20 %; real sd is only weakly known, see above)
| truth | NO_EFFECT | STACK10 | POSITION | MIXED | UNRESOLVED | WIN |
|---|---|---|---|---|---|---|
| nothing anywhere | 93.3 % | 0.1 | 1.6 | 0 | 2.2 | 2.7 |
| stack10 +0.4 % both orders, A/A clean | 0 | **87.7** | 0.4 | 2.1 | 9.8 | 0 |
| stack10 +0.2 % both orders, A/A clean | 11.6 | 23.4 | 1.7 | 0.6 | 62.6 | 0 |
| order effect AB +0.64 % / BA +0.18 % in ab AND aa (window B's d32 numbers) | 0.1 | 0 | **93.5** | 0 | 6.4 | 0 |
(Values from one selftest run; the Monte Carlo starts from `random.Random(1)`, so they are reproducible while the selftest is unchanged.) So the test separates a +0.4 % stack10 effect and a window-B-sized order effect, and cannot separate a +0.2 % effect from noise: it will mostly read UNRESOLVED there. The false-alarm rate on a null (any verdict other than NO_EFFECT) is about 6.7 %. Under the EARLIER rule (without the clean-A/A clause) that order-effect row read MIXED 38.5 % (SIMULATED), which is why the clause is there.

## Cost and time (CLAIMED)
24 blocks x about 15-25 s (two module loads + one shape + 100 reps) + 2 warm runs: about 8-12 min; queue timeout 40 min. Flat 1830 MHz box clock, no lock (it runs in the unlocked part of window C, before the host lock).

## What this does NOT do
No submit decision; no mechanism proof; no new shapes; the 11 other shapes are not retested (window B's reading of them stands). A NO_EFFECT or POSITION result still leaves the v2.1 gate B1.1 text as written: Yannic decides.
