# Window B: FINAL SPEC (T3, 2026-10-30 ~22:55 CET; Yannic: "finalize window B tonight")
Base: `dev/research/windowB_draft_2026-10-31.md` (everything agreed with KernelLab on 10-30). Process: **KernelLab reviews this spec + each job's md5 → only then the GO request (with the price) goes to Yannic.** Measurement only; nothing is submitted. The power-cap falsifier is NOT in window B (a separate later request).

## Status legend
READY = the script exists, syntax-checked, md5 below. BUILDING = a builder started 22:5x CET (overnight); the job joins only after its build + KernelLab's md5 review. B2 = not in this GO (builds start 10-31, a later window).

## Queue order at release (file order = enqueue order; "+" = fail-stop chain)
| # | label | job | status | est. box min (actual / line budget) |
|---|---|---|---|---|
| 0 | `t3-dab-warm-b` | decode warm-up: `bash problems/decode_layer/stack/s8d_jobs.sh smoke def` (the cold-prepare rule: any decode spec starts with this) | READY (same command as window A's 0705) | 5 / 15 |
| **B1.1** | `+t3-s10v-ab-b` | **DIRECT A/B stack10 (1c7a451e) vs the BOARD FILE v2bw4 (7e60888d)**, 6 blocks, A/A = v_aa_v2bw4.py: `bash problems/decode_layer/stack/stack10/s10v_jobs.sh abv def` | **READY** (s10v_jobs.sh **fb845343**; needs the s10 def gate log from window A, present on the box) | 8 / 45 |
| **B1.2** | `opus-s10-on-gate` `+opus-s10-on-judge` `+opus-s10-on-b2bv1f` `+opus-s10-on-san` / `opus-s10-off-gate` `+opus-s10-off-judge` `+opus-s10-off-san` | **stack10 W blocks: gate / judge-like soak 1000 / b2b v1f 3000 / synccheck, O1 forced ON and OFF** (s10_jobs.sh; the 10-29 stack8b lesson: every prepare-time switch in BOTH states) | **READY** (existing #HOLD lines 350-356; s10_jobs.sh per stack10/MD5SUMS f295a5be) | 35 / 200 |
| **B1.3** | `t3-s10-skew-b` | **skew stress:** T8 / T9 / T16 exact split edges with ALL tokens on the same top-k set + a 15-route uneven case; outputs vs the reference AND stack8d in BOTH O1 states; **router top-k ids + routing-weight bits compared**; memcheck at T9 / T16; **`cudaFuncGetAttributes` smem of both moe_fused instantiations = 147,328 B, else STOP** | BUILDING (Sonnet high) | 15 / 25 |
| core Q6 | `t3-f1-spans-b` | **F1 boundary fold:** nsys spans np2c / np2d (6fd09bea) / np2f (4ddaab89) / np2cb, all 12 shapes: `bash problems/decode_layer/rebase/lab/np2f_spans.sh` | **READY** (np2f_spans.sh **89e86362**, after the zv nits; was 39595604) | 8 / 25 |
| core Q2 | `t3-m1-b` | **M1 MoE math:** ncu `--clock-control none` instruction mix + stall reasons of c1b's WGS consumer loop at bs32 / bs256 | BUILDING (Sonnet high) | 6 / 15 |
| core Q1 | `t3-a1-b` | **A1 attention:** per-step globaltimer stamps inside one KV tile + the finalize / merge chain, sd1 + sv1, standalone, 2 processes | BUILDING (Sonnet high) | 8 / 20 |
| **B1.4 (LAST)** | `t3-ft1-*` (one per problem, resumable) | **FT-1 full timing**, decode (board v2bw4 + stack10) + MoE c1b + attention hard3, all judge shapes: **P0** capability probe; **P1** clean CUDA-graph timing + A/A + a poller-OFF A/A (+ stamps where builds exist); **P2** nsys `--cuda-graph-trace=node` + `--gpu-metrics-devices` in its OWN run (+ SGLang per-kernel for decode / MoE); **P3** ncu `--set full --import-source yes --clock-control none` on a capped top-N at 4 shapes + a base-clock subset + 1 graph-mode run per problem; **P4** nvidia-smi 100 ms, busy-only clocks + SW-cap flag fraction. Last in the window because the P3 base-clock subset can leave clocks locked if killed | BUILDING (Opus high) | 65 / 120 |
| optional | `t3-u1-b` (A2, F1s not started) | U1: %smid on the U01 V3s stamps (only if the M1 / A1 builder finds it cheap) | optional | 5 |

**Expected total ≈ 150 box-min actual (≈ 2.5 h), line budgets up to ~6 h.** Price (spot eu-north1 **$4.49 / GPU-h at 21:41Z**, capacity HIGH): **≈ $11-12 expected**, ≈ $27 if every line ran to its budget. VM stops right after the batch (release_batch watcher).

## Gates (pre-registered)
- **B1.1 → the stack10 submit decision (Yannic's hold):** abstat v2.1 aggregate vs v2bw4 with the CI low end above the 1 % decode band for an autonomous claim (the working agreement); **any per-shape REAL LOSS (Holm) → no submit, report** (watch d32 full: the judge check b51f1ab5 showed +3 % on one draw; the box bound ≤ +0.1 % via the chain). Then Yannic decides (his hold; nothing autonomous).
- **B1.2:** GATE ALL OK + SOAKS OK in both O1 states; judge-like soaks 0 fails; synccheck 0 errors on sk2_kernel + moe_fused.
- **B1.3:** smem ≠ 147,328 B → STOP (no further stack10 jobs); any id / weight-bit mismatch vs stack8d or reference FAIL → no submit; memcheck 0 errors; a `__trap` counts as FAIL.
- **FT-1:** per-kernel floors sum to the judge's speed_of_light_ns within 1 % (unit test); nsys total within 3 % of P1, else "split distorted"; ncu node rows labelled standalone; ncu durations are never timing.
- M1 / A1 / F1: measurement only (they answer Yannic's Q1 / Q2 / Q6); readings pre-registered in each README.

## Not in this GO (B2, builds start 10-31)
C1 causal arms (SOL stream, null-compute per sk2 + all-four-null-in-place, moe compute-only, barrier-removed, experts-touched knob, glue removed-ideal), carveout arms (nsys s9 vs s10 at T8 v1 full + sliding with the moe span / pr→moe / moe→un gaps; smid same-SM gaps; c1 carveout 100; c3 71 % with read-back; c2 uniform), C5 tail-fill ceiling (T1 / T8, the gates in the draft), MoE module A/A (Latin square), FT-2 (bf16 + prefill), C10 gate 2.

## Release mechanics
- After all BUILDING jobs land + KernelLab's md5 review: write `h200/batches/windowB_2026-10-31.spec` (groups in the order above, RDIRS incl. s10v_def_ab / f1_spans / skew / m1 / a1 / ft1 dirs), `release_batch.sh --check`, then ONE GO question to Yannic with the fresh price.
- The box queue was empty after window A (0702 cancelled, the rest finished); release_batch's stale-job cancel (the agreed TODO) is not built yet, so read the `devbox: queue:` line at release and cancel strays by hand, as in window A.
- md5 of this spec file: see the note that announces it (computed after writing).

## ADDENDUM 1 (T3, ~23:05 CET): Yannic's lowest-level per-operation timing table (t262u + correction t264u)
**What it is:** ONE table per current best candidate (all 5 problems + decode stack10 / v2bw4), at the judge shapes: every kernel, every phase inside the big kernels (loads, dequant, MMA, epilogue / store, barriers / waits, atomics / merge) and every launch gap. Per row: measured µs (clean pass), the phase-split source, byte + FLOP floor (which binds), verdict (≤ ~5 % over floor = optimal, else time to gain µs and %), why lost (a causal test result or "untested hypothesis"; never stall-only or bandwidth-only), needed?, how to cut (change, est. µs, rule risk), time-moved flag. Sorted by time to gain.

**Measurements that produce it (all in window B now):**
| source | gives | job | status | box min |
|---|---|---|---|---|
| P1 clean timing | kernel + layer µs (the ONLY time numbers) | FT-1 (decode, MoE, attention) + **FT-2 (bf16, prefill)** | FT-1 BUILDING (Opus); **FT-2 BUILDING (Sonnet high, started 23:0x)** | in FT-1 / FT-2 |
| P2 nsys node trace | per-kernel exclusive µs (both PDL credit rules), launch gaps, overlap | FT-1 / FT-2 | BUILDING | in FT-1 / FT-2 |
| stamps (in-graph globaltimer) | phase µs where builds exist: decode via the stack9 stamp build (device code = stack10's, V1z is host-only), MoE via the c1b STP stamps; attention sd1 / sv1 via A1 | FT-1 + A1 | BUILDING | in FT-1 / A1 |
| **NEW: all-kernel phase pass** | the phase split for EVERY kernel at EVERY judge shape: ncu node mode `--clock-control none` SourceCounters / PC sampling + WarpStateStats, SASS-class → phase attribution, phase µs = sample share × the P1 clean kernel µs (labelled "ncu-proportion × clean time") | `h200/spec/ft_phase/`, all 5 problems + stack10 | **BUILDING (same Sonnet builder as FT-2)** | ~40 (estimate; the builder caps it) |
| P4 nvidia-smi | busy-only clock, SW-cap fraction (context for every row) | all | in FT-1 / FT-2 | 0 |

**Updated estimate:** ≈ 150 (the original list) + FT-2 ≈ 35 + phase pass ≈ 40 → **≈ 225 box-min actual (≈ 3.75 h)**; at **$4.49 / GPU-h ≈ $17 expected**, ≈ $40 if every line ran to its budget. The order stays: warm-up → B1.1 → B1.2 → B1.3 → core arms → FT-2 → phase pass → **FT-1 last** (its base-clock subset).

**The table pipeline (desk, after the run; Yannic's correction t264u):**
1. `build_table.py` (to build): COPIES every number (measured µs, floors, % of total) from the raw files by script, each citing its file + pass (clean / nsys / ncu / stamps / smi). No agent writes or edits a number.
2. ≥ 3 blind sub-agents on DIFFERENT models (proposal: Opus, Kimi K3.1 Pro, DeepSeek V4.1; each blind to the others and to KernelLab) + KernelLab independently. They write ONLY, per row: the timing reason (or "at floor"), cuttable or not / needed or not, and what would have to happen to cut it.
3. Merge: all agree = confirmed; any disagreement → listed with each agent's reasoning + a causal test to settle it; **never a majority vote.**

**T3 pushback on cost (proposed, for Yannic's call):** at full resolution the table has well over 1,000 rows (decode alone: 12 shapes × ~8 kernels × ~5 phases × 2 candidates). Four reasoning passes over every row would be very expensive and mostly repetitive, because the cause of a kernel phase is usually the same across shapes. Proposal: the NUMERIC table stays complete (script); the agents reason once per **kernel-phase across shapes** (per-shape numbers in columns), ~50-100 rows per problem, plus any shape whose numbers deviate (a different binding floor or a > 2× excess ratio) as its own row.

## ADDENDUM 2 (T3, ~23:10 CET): KernelLab zw must-fixes, accepted
1. **No per-phase time-to-gain from ncu PC-sample shares** (phases overlap, e.g. loads under MMA). Phase rows from shares are descriptive only ("n/a (share only)"); a phase's time-to-gain comes only from stamps or a causal arm.
2. **Floors are computed by `build_table.py`**: nominal (4.8 TB/s, 989 TFLOP/s) + measured-achievable (the size-dependent streaming curve, D-RF-ROOF / 0245, until the C1 SOL arm exists). The per-kernel floor sum = the shape's speed_of_light_ns within 1 % (unit test). Builder started 23:0x (Sonnet high), tested NOW on window A / earlier raw data → `dev/research/timing_table/`.
3. **ft_phase at 3 shapes per problem** (+ any shape with a different kernel mix), not every shape. T3 applies it to the builder's job when it lands. Estimate: phase pass ~40 → ~15-20 box-min.
4. **FT-1: a clock unlock in a trap** (the base-clock subset; reset clocks on EXIT / TERM if the container is allowed to; FT-1 stays LAST either way). T3 applies it when the FT-1 build lands.
- Agent grouping as agreed: one row per kernel-phase across shapes + its own row for a binding-floor change, > 2× excess ratio, a time-moved flag, or the top-10 by µs-to-gain. Agents see only the raw files + the numeric table + the sources.
- **Updated estimate:** ≈ 150 + FT-2 ≈ 35 + phase ≈ 15-20 → **≈ 200-205 box-min (≈ 3.4 h); ≈ $15-16 at $4.49 / GPU-h (≈ $37 worst case)**. The +55-60 min / ~$4-5 for FT-2 + the phase pass is Yannic's call → **top line of the GO request.**

## ADDENDUM 3 (T3, ~23:55 CET): FT-2 + ft_phase landed; must-fix 3 applied; a duplication pushback (note `mailbox/to_kernellab/20261030-2355_t3_ft2_phase_landed_md5s.md`)
- **Landed** (Sonnet high builder; nothing has run on the H200; ncu side UNTESTED, because counters are blocked on the PC):
  - `h200/spec/ft2/`: ft2.sh 32864203, ft2_report.py be9c0435;
  - `h200/spec/ft_phase/`: 15 files, MD5SUMS verify; phase.sh **630cae0c** after the cut.
  - Tests OK.
  - The local sm_120 run of `ft2.sh bf16 all` (P0 / P1 A+B / P2 / report) ran end to end.
- **Must-fix 3 applied:**
  - The phase pass `times` still covers every shape.
  - ncu runs only at `phase_shapes.py`'s pick (c96bd3af): the smallest / lower-median / largest TASK-floor shape, plus a greedy cover so every kernel family is profiled at ≥ 1 shape.
  - Local bf16: 7 of 30 shapes. `MIX=inst`: 20 of 30. The family-vs-inst choice is open to KernelLab.
- **T3 pushback: the phase pass duplicates FT-1** for decode / stack10 / MoE / attention:
  - FT-1 P1s already stamps decode (stack10 itself) and MoE (STP).
  - FT-1 P3 runs ncu `--set full --import-source yes` on the top-8 kernels per shape and file at 4 shapes, a superset of the phase pass's sections.
  - Local ncu 13.4 reads box reports and exports the SASS page (MEASURED on c7's graph_base.ncu-rep: 56,850 lines). So the phase split for those problems can run at the desk on FT-1's reports.
  - Loss: kernels outside the top-8; and FT-1's 4 decode P3 shapes are all sliding → add d32f (~+2 min).
- **Corrected totals (CLAIMED; the ADDENDUM 2 total of 200-205 counted only the ncu part of the phase pass):**

  | option | FT-2 + phase | window B total | price at $4.49 / GPU-h |
  |---|---|---|---|
  | 1, as built + cut | ~109 box-min (FT-2 47 + phase 45 + phase stamps 17) | **≈ 259 min ≈ 4.3 h** | ≈ $19 |
  | **2, no duplicates (T3 recommends)** | ~62 box-min (FT-2 47 + phase bf16 / prefill 13 + d32f 2) | **≈ 212 min ≈ 3.5 h** | ≈ $16 |

  Fresh price at the GO. The option is Yannic's call → top line of the GO request, after KernelLab's view.
- **build_table can't read the FT outputs yet:**
  - nobody writes tt-clean-v1 / tt-phases-v1 / tt-routing-v1;
  - the FT nsys output is one combined trace, processed into `kernels_n.csv`.
  - A Sonnet (high) builder is adding the readers now. Its first deliverable is the gap list (fields the box jobs don't write); any box-side gap is fixed before the GO. A suspect: no window-B job writes tt-routing-v1 (the MoE actual-routing floor).

## ADDENDUM 4 (T3, 2026-10-31 ~00:05 CET): Yannic picked OPTION 2 (t265u); KernelLab zzc F1-F3 applied
- **Option 2 is the spec** (Yannic t265u; a spec choice, NOT the box GO):
  - phase pass only for bf16 + prefill;
  - decode / stack10 / MoE / attention phases at the desk from FT-1's P3 reports;
  - d32f added to FT-1's P3 shapes (when FT-1 lands);
  - the phase stamp jobs dropped (FT-1 P1s stamps stack10 + MoE).
- **zzc F3 guard:** `t3-phase-attention / -moe / -decode / -stack10` now carry `PHASE_GUARD_FT1=1` and sit right after `t3-ft1-p0-b`.
  - Each reads FT-1's `p0/capability.json`. It exits 0 at once when FT-1's P3 has `--set full` + source, or when the counters are blocked.
  - It RUNS when the file is missing or unreadable, or when FT-1 falls back.
  - Locally tested on 6 cases.
- **zzc F1 time-weighted pick (`MIX=time`, the new default):**
  - greedy by uncovered weight x excl_us of the kernel instantiations to >= 90 % (cap 14), plus a family fill;
  - on the local bf16 table it reproduces KernelLab's numbers: 90.2 % at 14 shapes, then 16 shapes / 93.6 % with the fill.
- **zzc F2:** every ncu done-marker stores its shape list and counts only on a match. A chunk's stale schedule is deleted before the chunk runs. Tested: fresh / resume / changed pick.
- **md5s:**

  | file | md5 |
  |---|---|
  | phase.sh | 1ca117a9 |
  | phase_shapes.py | a0625bdd |
  | test_phase_shapes.py | 5b6bf179 |
  | README | cf8dff60 |
  | h200/batches/windowB_2026-10-31.spec (DRAFT) | 80301250 |
  | release_batch.sh (0b order / '+' check) | 3646034e |

  TEST_FTLIB OK.
- **Estimate (CLAIMED):** Option 2 ≈ 212 box-min (≈ 3.5 h). Add ~32 if the guard fires. phase-bf16 ~5 (16 shapes now). Fresh price at the GO.

## ADDENDUM 5 (T3, 2026-10-31 ~00:15 CET): FT-1 landed + landing fixes; queue reordered, --check passes; fresh price
- **FT-1 landed** (Opus builder; nothing has run on the box): 13 #HOLD lines, 32 CPU checks + local GPU groups ran on the PC (counters blocked locally),
  est. ~50-64 box-min after the d32f change. Box-only untested: every board / stack10 kernel through P1-P3, the gpu-metrics reader, ncu graph mode + SASS export, the stack10 stamp copy.
- **T3 landing fixes** (ft1/MD5SUMS **8a977532**; ft1.sh df06cbe6, ft1_common.py f2209429, ft1_pick.py 9112566f, test_ft1.py 41661b4b, README 05c65797; FT1 TESTS ALL OK incl. the new `t_pick_outside`):
  - must-fix 4: `BASECLK` + `restore_clocks` in ft1.sh (re-applies `up`'s `-lgc 1980,1980` / `-lmc 3201,3201` after every base subset and on TERM / INT / EXIT while it runs; logs the clocks);
  - all three FT-1 P3 groups now run AFTER every P1 / P1s / P2 group (a base-clock run never precedes clean timing);
  - d32f (decode idx 5) added to FT-1's P3 shapes (Option 2);
  - `pick.json` gains `outside_top_n` (+ `stem_profiled`), stderr names the kernel rows with NO phase data (KernelLab zzc).
- moe-p1s writes `round2_opus1/stp_h200_pft1a / pft1b.json` (never p1 / p2; no `--agree`, so gate_c1.txt is untouched) and copies them into `h200/results/ft1/moe/p1` (in RDIRS).
- The two capability probes without a clock flag (FT-2 `p0_ncu`, phase `ncu_probe`) now pass `--clock-control none` (ncu's default is base): ft2.sh **406a47f3**, phase.sh **7bacf4e6** (FT-2 / phase MD5SUMS regenerated). FT-2 P3, the phase ncu, M1 and FT-1's runs already used `none`.
- **Queue reordered** (`dev/tools/queue_block.py`, 35 lines into one block at the end of queue.txt; sorted diff vs before = the '+' on t3-s10v-ab-b + the header). `release_batch.sh --check` on the real queue: **spec OK, 35 jobs in 28 groups**, clock-gated groups 7-27. Batch spec **5f733129** (DRAFT until KernelLab's FT-1 review + the build_table gap list + Yannic's GO).
- **Fresh price (2026-10-30 23:11Z):** spot eu-north1 preemptible H200 **$3.89 / GPU-h** (effective 23:01Z), capacity HIGH, pricing follows spot.
  Expected ≈ 211 box-min + ~10 start / fetch ≈ **3.7 h ≈ $14**; **≈ $16** if the FT-1 guard fires (+~32 min); the sum of all 35 line budgets is 15.6 h (≈ $61, every line hanging to its budget).

## ADDENDUM 5b (T3, 2026-10-31 ~00:20 CET): KernelLab zze nits fixed (F1-F3 confirmed OK there)
- **N1:** `shapes_sel.src` tags the stored pick (auto / override / fallback). A plain resume reuses only an AUTO pick, so an override is never reused silently.
- **N2:** `report()` counts a chunk only when its done-marker's shapes lie inside the current pick and don't overlap an earlier chunk. Stale chunks of an earlier pick drop out; a CHUNKS change keeps the data.
- Tested with a stand-in ncu: a fresh 3-chunk run; the same pick with CHUNKS=2 (all 3 old chunks kept); an override pick (the stale c2 skipped). Also tested: override, then a plain resume re-picks.
- **R1:** FT-1's `report` group prints `PHASE DATA MISSING: <key>` and exits 1 for every guard-SKIPPED phase job whose FT-1 P3 has no finished `ncu_node` report. Local test: attention flagged; MoE (report present) and decode (guard RUN) not flagged.
- **md5s:**

  | file | md5 |
  |---|---|
  | phase.sh | 6dc20fef |
  | ft_phase README | bb3998be |
  | ft_phase MD5SUMS | 36ed4701 |
  | ft1.sh | 083db084 |
  | ft1 README | 6009a579 |
  | **ft1/MD5SUMS** | **be5fc454** |

  These supersede the ft1.sh / ft1 MD5SUMS / phase.sh md5s in ADDENDUM 5. FT1 TESTS ALL OK, TEST_FTLIB OK, `--check` spec OK.

## ADDENDUM 5c (T3, 2026-10-31 ~00:25 CET): KernelLab 31a: FT-1 OK for the GO, no must-fix; both optional nits applied
- **Nit 1:** ft1.sh labels the post-restore clock line as an IDLE read, not a lock readback. A local run showed exactly that: 382 MHz idle.
- **Nit 2:** the README reading rule: moe / att P3 ncu durations count as absolute only if dec-p3's restore logged OK AND the next group's P4 log shows the usual clock under load. A SIGKILLed base run runs no trap.
- **md5s:**

  | file | md5 |
  |---|---|
  | ft1.sh | c480c9fb |
  | ft1 README | 334e339e |
  | **ft1/MD5SUMS** | **48f97532** |

  FT1 TESTS ALL OK.
- **Remaining gate before the GO question:** the build_table gap list (Sonnet builder).

## ADDENDUM 6 (T3, 2026-10-31 ~00:35 CET): build_table gap list handled; one new small job (t3-floors-b)
- **The build_table FT readers landed** (Sonnet high): `ft_clean`, `ft_nsys`, `ft_phase`, `ft1_clean`, plus case mapping. 102 tests (was 68).
  - Must-fix 1 labels are in every ncu-share row.
  - Floors equal FT-2's ref floors to 1e-6 on 30 / 30 local bf16 shapes.
  - Gap list: `dev/research/timing_table/WINDOWB_GAPS.md` (+ the T3 resolution at its end).
- **Box-side gaps:**
  - **B1** (actual routing for the traced inputs): no change. FT-1's judge-seed routing covers decode / MoE under Option 2; prefill saturates (all 32 local experts touched at every shape, DERIVED).
  - **B2** (P1 for attention / MoE / decode): taken from FT-1.
  - **B3** (no measured stream / no-op floors): NEW job **`t3-floors-b`** (`h200/spec/floors_b/`, MD5SUMS pins both reused probes; floors.sh b36b28af, gemm_rate.py be7938c1). It re-runs job 0245's bw_probe and job 0204's graph-floor probe in this window, plus a cuBLAS BF16 rate. ~6-8 min, clock-gated, group 7 (after A1, before FT-2). `gemm_rate.py` smoke-tested locally.
  - B4-B6: desk after the window.
- **Queue + spec:** the new line sits in the release block after `t3-a1-b`. `--check` on the real queue: **spec OK, 36 jobs in 29 groups**, clock-gated 7-28. Batch spec **1b9ce828**.
- **Estimate now:** ≈ 218 box-min + ~10 start / fetch ≈ **3.8 h ≈ $15** at $3.89 (23:01Z spot); ≈ $17 if the FT-1 guard fires.

## ADDENDUM 7 (T3, 2026-10-31 ~00:50 CET): power-study tail on window B (KernelLab 31c; Yannic decides at the GO)
- **3 lines appended after the FT-1 report** (power study b): `b-pcap-warm` (J0, cpu lane, compiles the bw1 / bw2 builds), `b-pcap-waitbench` (J2 = D1, ~8 min), `b-pcap-smoke` (J1, ~2 min).
  - J2 answers whether Hopper's hint-less `try_wait` spins hot. That sizes window C: the falsifier only (~30-45 min) if Hopper already suspends.
  - No clock lock and no interaction with B's gates; ungated (same-run relative). Output `h200/results/power_cap_b` (in RDIRS).
  - Script md5s, never run on the box (the smoke is the test):

    | file | md5 |
    |---|---|
    | box_jobs.sh | fbf9bbca |
    | box_energy.py | 3ead6a10 |
    | box_warm.py | d5de0519 |
    | waitbench.py | 374dce33 |
    | nvml_energy.py | f2043095 |
    | c1b_bw1 | 7f300b4a |
    | c1b_bw2 | 9f5529cb |

- **KernelLab 31c's "waitbench_out.json summary is empty": REFUTED by measurement.** The committed and on-disk file has a full summary (12 modes). The per-rep dump writes rows without a summary, so a mid-run read sees none. No writer change.
- **`--check` on the real queue: spec OK, 39 jobs in 32 groups**, clock-gated 7-28; the tail (29-31) is ungated. Batch spec **7cd61178**.
- **Estimate:** ≈ 228 box-min + ~10 ≈ **3.97 h ≈ $15.5** at $3.89 (23:01Z spot); ≈ $17.5 if the FT-1 guard fires.

## ADDENDUM 7b (T3, 2026-10-31 ~00:55 CET): KernelLab 31d (floors_b) fixes
- **Must-fix:** the graphfloor step passes `--budget-s 240` (the probe's own default of 420 s was above the 300 s step timeout, which would kill it before `graph_floor.json` is written).
- **Should-fix:**
  - gemm_rate's `source` now says "time per graph replay INCL. the graph launch";
  - B1's prefill note is relabelled "very likely all 32 touched, not counted" (not DERIVED). A desk count with the reference router is a TODO.
- **md5s:**

  | file | md5 |
  |---|---|
  | floors.sh | 0b13df18 |
  | gemm_rate.py | 77c7e1d5 |
  | README | 8568db14 |

  MD5SUMS OK. `--check`: spec OK, 39 jobs in 32 groups. Batch spec unchanged (7cd61178).

## RELEASED (T3, 2026-10-31 00:32-00:39 CET; Yannic's GO 00:2x)
- **Part 1** (`windowB_2026-10-31.spec`, 7cd61178), released 23:32-23:36Z.
  - Capacity HIGH, spot $3.89; the box queue was empty before the flush (no strays).
  - **The clock gate read FAIL** (target 1980; the box reads 1830-1830 idle and loaded), so its CLOCK_GROUPS 7-28 stayed #HOLD.
  - Released jobs **0718-0734** (17): warm + s10v, W10 ON / OFF, skew, F1, M1, A1, the power tail.
- **Part 2** (`windowB2_2026-10-31.spec`, CLOCK_GROUPS empty, the same reviewed lines), released 23:37-23:38Z on the running VM: jobs **0735-0756** (22): floors, FT-2, phase, FT-1 p0, guarded phase × 4, FT-1 P1 / P1s / P2 / P3, report.
- **ONE combined watcher** (`batch_watch.sh`, 0718-0756, all 15 dirs; log `h200/results/windowB_2026-10-31/watch_combined.log`) replaced both parts' watchers. It fetches everything, re-arms HOLD_START and stops the VM after the last job.
- **Order on the box:** part 1's GPU jobs, then part 2's (FIFO by id). The cpu-lane `b-pcap-warm` (0732) started at once (cpu jobs are not ordered against GPU jobs), next to the warm-up / s10v.

## Review status (as of ~23:15 CET)
- READY subset: OK (KernelLab zv; nits fixed → np2f_spans.sh 89e86362, +opus-s10-off-b2bv1f).
- **M1 + A1: OK** (KernelLab zx: md5s verified, the A1 audit PASS reproduced). Known risk (non-blocking): ncu may refuse the cooperative moe_fused under kernel replay. **Fallback: `--replay-mode application`** (not wired in; if M1 reports "NO tensor-core loop found", rerun with it in a later window). A1 tables read as an ordering / phase map, not additive µs.
- **B1.3 skew stress: OK** (KernelLab zy: md5s match, MD5SUMS + MD5SUMS_skew verify, selftest re-run OK, the replicate / local_start / U-case / ROUTE_SCALE logic checked against reference.py).
  - Non-blocking: (1) the selftest's `peak` injector isn't exercised (R8 INCONCLUSIVE untested).
  - (2) A possible false STOP if the query copy fails and static smem ≠ 0. **Moot by data:** moe_fused static smem = 0.000 MB in the s8d nsys trace (StcSMem column), so the profiler value = dynamic only.
  - (3) nvcc build flakes → exit 4, never a false pass.
- **build_table.py: OK for window B** (KernelLab zz → zz fixes → G1 closed, zzb): 68 tests, floor-sum = the judge SOL on 41 sample shapes; the agent table carries floor_kind / floor_note.
- **FT-2 + ft_phase: LANDED** (ADDENDUM 3); KernelLab zzc review: cut OK, F1-F3 applied (ADDENDUM 4), re-check pending. build_table FT readers + gap list: building (Sonnet high).
- **FT-1: LANDED** (ADDENDUM 5); KernelLab 31a: OK for the GO, no must-fix (nits applied, 5c). Power research (b) still running (not in window B).
