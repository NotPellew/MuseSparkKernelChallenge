# Astra — blind strategy analysis, 2026-10-31

**Decision: secure the existing stack gain, then fund two MoE architecture probes. Top 50 is a stretch requiring both to work; it is not the expected outcome.** A new final-normalization design is a cheap third falsifier, not a third full implementation lane. No presently demonstrated new lever closes the gap.

Scope: desk/CPU only; no GPU, H200 connection, okc, git, or candidate execution. Only this file written. Brief verified: `2fe888865be71ff0ea8b1c7ae0a8b90b`; the other strategy analyst's output was not opened. Historical memory was used only as a search lead; the evidence below was read from this checkout.

## Evidence key and conventions

**M = MEASURED in the cited file, not reproduced here. C = CLAIMED: derived arithmetic, a model, an extrapolation, or a future budget, never a measured speed gain.** Numbers inherit their table-column/paragraph label. Shape dimensions and scoring constants are specifications. CSV references count the header as row 1; JSON citations are physical lines. All times are µs unless stated otherwise.

| Alias | Source |
|---|---|
| Jb | `problems/decode_layer/np2rr_v2b/profiles/cand_v2bw4.72eeacf87bc548ee.json` |
| Jc | `problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.json` |
| FT | `h200/results/ft1/decode/ft1_decode.csv` — P1 clean whole graphs; P2 exclusive kernel times |
| N / Nb | `dev/research/windowB_results_2026-10-31/final/decode_stack10_numeric.csv` / `decode_v2bw4_numeric.csv` |
| A / Ab | Same directory, `decode_stack10_agent.csv` / `decode_v2bw4_agent.csv` |
| ST | Same directory, `decode_stack10_shape_totals.csv` |
| BW | `dev/research/timing_table/measured_floors_earlier/tt_stream.json:2-107` |
| D / MKB / AKB | `dev/kb/decode_layer.md` / `dev/kb/moe_w4a16.md` / `dev/kb/attention_decode.md` |
| RULE | `problems/decode_layer/TASK.md:36-54,74-105`; root `TASK.md:93-103`; `AGENTS.md:24-34` |
| TEAM | `dev/research/plans/agents_team_rules_merged_draft_2026-10-31_v4.md` |

M status correction to the brief: D:408 records the completed window-C tests, **NO SUBMIT**: wrong-path lab skew arm and a real d32-sliding regression of **0.354% [0.204,0.504]**. This does not erase stack10's aggregate gain, but its adoption is conditional. D:410 also closes the top-k-fold idea: it already exists, with no relevant branches/spills. These are local records, not a fresh board query.

## 1. Exact score arithmetic and the gap

Let `b_ls` be the paired run's SGLang effective time, `t_ls=b_ls/speedup_ls` our reported time, and `w_s=46` sliding or `16` full. Define `B_l=Σ_s w_s b_ls`, `L_l=Σ_s w_s t_ls`.
`S=exp[(1/6)Σ_l log(B_l/L_l)]`. Saving `δ_ls` changes it by
**`R(δ)=S_new/S_old=exp[-(1/6)Σ_l log(1-(46δ_l,sl+16δ_l,full)/L_l)]`.** Every projected score below uses this equation; unchanged shapes have δ=0.
The differential is `d(score%)/dδ_ls = 100 w_s/(6L_l)`, not the load coefficient when only its full shape improves. Never average the twelve shape ratios or add phase savings to their containing kernel.

M Jb:2248-2250 gives **2.122859×**; Jc:2248-2250 gives **2.143705×**, a single cross-node check. C: the latter is only **+0.982%** versus the board draw, not a measurement of the same-node gain. M direct A/B time ratio **0.9825 [0.9822,0.9828]** (D:405) corresponds to C score multiplier `1/0.9825=1.017812`, or **+1.781%**, if it transfers.

| Target, M brief:10-11 | C score gain from Jb | C equal proportional load-time cut |
|---|---:|---:|
| Rank 100, 2.2198× | 4.5665% | 4.3671% |
| Rank 50, 2.2460× | 5.8007% | 5.4827% |
| Rank 25, 2.3009× | 8.3868% | 7.7379% |
| Rank 10, 2.3539× | 10.8835% | 9.8152% |
| Rank 1, 2.4178× | 13.8936% | 12.1987% |

C formulas: gain=`target/2.122859−1`; cut=`1−2.122859/target`. With the A/B stack gain banked, the projected anchor is **2.160671×** and the remaining rank-50 multiplier is `2.246/2.160671=1.039492`: **+3.9492%**, not +4.02 percentage points by subtraction.

### Per shape: judge times and leaders' implied times

**Identifiability limit:** one leaderboard scalar does not determine twelve leader times. The requested `b_ls/S_leader` is a C **uniform-speedup scenario**, not the leader's measured shape profile. Negative gaps are meaningful: that scenario is slower than us on some shapes. Other allocations can produce the identical leaderboard score.

| Shape | Jb/Jc source lines: baseline, time | M SGLang Jb | M ours Jb | M stack10 Jc | C rank-50 time / Jb gap | C rank-1 time / Jb gap |
|---|---|---:|---:|---:|---:|---:|
| d1 sliding | 4,94 | 171.728 | 73.147 | 70.147 | 76.459 / −3.313 | 71.027 / 2.120 |
| d1 full | 307,397 | 183.120 | 81.209 | 76.909 | 81.532 / −0.323 | 75.738 / 5.471 |
| d16 sliding | 610,660 | 265.552 | 135.542 | 130.114 | 118.233 / 17.309 | 109.832 / 25.710 |
| d16 full | 753,803 | 437.472 | 214.391 | 215.947 | 194.778 / 19.613 | 180.938 / 33.453 |
| d32 sliding | 896,946 | 263.792 | 160.386 | 156.223 | 117.450 / 42.936 | 109.104 / 51.282 |
| d32 full | 1039,1089 | 635.312 | 303.583 | 312.743 | 282.864 / 20.719 | 262.765 / 40.818 |
| v1 sliding | 1182,1232 | 260.272 | 110.923 | 105.458 | 115.882 / −4.959 | 107.648 / 3.275 |
| v1 full | 1325,1375 | 274.096 | 118.738 | 115.357 | 122.037 / −3.300 | 113.366 / 5.372 |
| v16 sliding | 1468,1519 | 525.920 | 251.018 | 252.506 | 234.159 / 16.859 | 217.520 / 33.498 |
| v16 full | 1612,1663 | 698.560 | 335.083 | 333.241 | 311.024 / 24.059 | 288.924 / 46.159 |
| v32 sliding | 1756,1807 | 736.000 | 328.299 | 325.625 | 327.694 / 0.605 | 304.409 / 23.890 |
| v32 full | 1900,1951 | 1089.824 | 496.225 | 497.272 | 485.229 / 10.996 | 450.750 / 45.475 |

| Load / T | C Jb weighted time | C Jc weighted time L | C rank-50 / rank-1 weighted time | C score %/µs: sliding / full / both |
|---|---:|---:|---:|---:|
| d1 / 1 | 4664.10 | 4457.29 | 4821.64 / 4479.03 | .172003 / .059827 / .231830 |
| d16 / 16 | 9665.20 | 9440.41 | 8555.18 / 7947.28 | .081211 / .028247 / .109459 |
| d32 / 32 | 12235.06 | 12190.16 | 9928.51 / 9223.02 | .062892 / .021876 / .084768 |
| v1 / 8 | 7002.27 | 6696.78 | 7283.19 / 6765.68 | .114483 / .039820 / .154303 |
| v16 / 128 | 16908.15 | 16947.13 | 15747.68 / 14628.70 | .045239 / .015735 / .060974 |
| v32 / 256 | 23041.35 | 22935.09 | 22837.57 / 21214.82 | .033428 / .011627 / .045055 |

C example: 1 µs off every shape gives first-order **0.686388%**, exact **0.691867%**. The Jb observed baseline geomean is **22724.403 µs** and our geomean **10704.622 µs**; their ratio reproduces Jb's score. The displayed score_us instead uses a fixed baseline **22620.3 µs**, inferred from `summary.score_us×summary.speedup` in both Jb and Jc. Do not mix display times with per-run load sums.

### Per shape and load: floor accounting

The honest answer to “achievable floor” is **not measured**. BW is a measured contiguous streaming envelope, not a demonstrated implementation of this dependency graph. Below, `Fnom` is FT's actual-routing nominal byte model; `Fcurve = B/BW(B)`, with `B[MB]=4.8×Fnom[µs]`, log-size interpolation of BW and its endpoint clamp. All these modeled shapes are byte-bound at whole-layer level. The five ST rows agree with this calculation; the other shapes are C extensions of the same formula, not additional measurements.

| Shape | FT row, M clean stack10 | C Fnom actual routing | C Fcurve | C clean−Fcurve |
|---|---:|---:|---:|
| d1 sliding | 27: 68.064 | 40.762 | 45.59 | 22.47 |
| d1 full | 75: 80.624 | 50.818 | 56.42 | 24.20 |
| d16 sliding | 123: 141.856 | 101.996 | 110.82 | 31.04 |
| d16 full | 173: 201.872 | 145.831 | 158.39 | 43.49 |
| d32 sliding | 228: 163.584 | 103.940 | 112.88 | 50.71 |
| d32 full | 288: 320.016 | 227.000 | 244.79 | 75.23 |
| v1 sliding | 343: 105.952 | 70.397 | 77.26 | 28.69 |
| v1 full | 391: 125.632 | 86.351 | 94.23 | 31.40 |
| v16 sliding | 446: 243.856 | 151.476 | 164.40 | 79.46 |
| v16 full | 510: 319.616 | 201.209 | 217.21 | 102.40 |
| v32 sliding | 574: 325.312 | 179.306 | 193.99 | 131.32 |
| v32 full | 638: 501.440 | 302.367 | 326.06 | 175.38 |

| Load | C FT clean weighted sum | C weighted Fcurve | C gap |
|---|---:|---:|---:|
| d1 | 4420.9 | 3000.1 | 1420.9 |
| d16 | 9755.3 | 7631.9 | 2123.4 |
| d32 | 12645.1 | 9108.9 | 3536.3 |
| v1 | 6883.9 | 5061.7 | 1822.2 |
| v16 | 16331.2 | 11037.8 | 5293.4 |
| v32 | 22987.4 | 14140.4 | 8847.1 |

**Physics restrictions on those gaps:**
- C physical roofline for compulsory bytes `B` and operations `F` is `t≥max(B/β,F/φ)`. Independent resource bounds take a **max**, not a sum. Sequential non-overlapping phases can require a sum of maxima; PDL-overlapped intervals cannot. Neither formula includes dependency latency automatically.
- M ST:3 has **10** touched experts versus C **5.715** implied by the official SOL. FT:145 consequently changes the d16s MoE nominal floor from C **33.708** to **58.982 µs**. The apparent excess **44.548** shrinks to C **19.274 µs** even before a practical streaming rate. These are one input's routes, not a distributional mean.
- The reference model counts raw BF16 dense weights. M source `cand_stack10.py:9484-9495,12070,12997-13005` supports lossless **12-bit** packing. Thus the raw-byte floor is **not an unbreakable lower bound for the legal packed path**. C qkv: raw **37.748736 MB** becomes **28.311552 MB plus escape/metadata traffic**. At BW's neighboring measured rate near **3.79 TB/s**, its payload takes about **7.47 µs**, not N's raw-weight **9.6462 µs** curve floor. Likewise compressed dense payload reduces total B by C **32.505856 MB** at T≤8 or **47.185920 MB** at T16/32, before escapes. Whole-graph packed-payload Fcurve examples become C **38.19 µs d1s**, **100.41 d16s**. This exposes modeling error, not a new gain: compression is already shipped.
- RULE's context model uses shortest-share lengths; FT's actual-routing correction does not replace that with every realized KV address. Extra expert re-reads, staging, dirty-L2 writeback, reductions, and integer dequantization are missing. Conversely, within-call cache reuse can avoid some nominal traffic. Hence **no certified reachable floor** follows from the table.
- M `timing_table/README.md:28-43,110-123`: nsys rule-A/B are accounting conventions; PC-sample shares are not elapsed phases. M stamps `h200/results/ft1/phase_split/decode/phases_stamps.json` expose waits, not free savings. PDL waits overlap predecessors; a phase plus its parent kernel is double counting. M N:45 reports o **5.280 µs rule A / 6.896 rule B**; attribution alone moves **1.616 µs**.
- M N:58/FT:245 disagree on the d32 role assigned to the **13.680 µs** sk2 instance (pooler versus unpooler). Their combined dense budget is unchanged; do not optimize from the individual label until call-site mapping is settled.

## 2. Structural bets, with explicit ≥1.5% success contracts

These are **conditional engineering targets, not expected measured wins**. Three are listed because padding the list to five would promote already-refuted ideas. All use the Jc L values above; porting box µs to judge µs is itself C. Measure the final whole-layer ratio against the board, never promote the modeled sum.

### L1 — WGS MoE: jointly redesign stage retirement and split-unit tails

| Item | Evidence, mechanism, decision |
|---|---|
| M time at stake | FT:243,303,464,528,592,656: MoE d32 s/f **90.656/88.128**, v16 **144.000/130.816**, v32 **198.768/195.825 µs**. N:3-4 actual-routing curve gaps **25.511/22.983 µs** at d32. MKB:392 read-only-flush standalone causal budgets at T32/128/256: structure **11.4/13.1/23.4–24.8**, math **9.9/10.4/14.3–16.4**, final **4.1/4.0/7.5–9.6 µs**; those standalone absolute budgets are not in-layer wins. |
| C design / physics | Keep full arithmetic; redesign the coupling of stage retirement, split-unit fixup and deferred epilogue so that tail work overlaps independent tensor work without serial claims. Existing TMA transport is already fast. The target needs both shorter stage cadence and less exposed tail, not just fewer instructions or another cost-table tweak. This is an open architecture problem, not an implementation-ready patch. |
| Why earlier attempts failed | D:359-360 static rebalance/noise and coarse dynamic tickets/loss; MKB:360,380 split-expert reorder costs and occupancy failure; MKB:389 scalar-sums-in-epilogue spills; MKB:403 fragment repack already done and scale LUT loses. Do not rerun these configurations. |
| What differs now | Read-only-flush causal split (MKB:392) and current in-layer ledger replace raw-TB/s guesses. First isolate fixup/epilogue dependence versus steady cadence, then change that dependence; do not resweep closed pipeline flags. Preserve kernel text/smem layout in OFF control: MKB:360 shows edits can change ptxas scheduling without changing work. |
| C success / conversion | Save **8/12/18 µs on BOTH shapes at T32/128/256**, zero elsewhere. Load cuts = **.040689/.043901/.048659**; `R=[(1−.040689)(1−.043901)(1−.048659)]^(−1/6)=1.022979`: **+2.298%**. Modest **5/8/10 µs** gives only **+1.391%**, below the requested structural bar. |
| Physics challenge | M source `cand_stack10.py:7850-7867,8320-8390`: four warpgroups own **disjoint 64-row weight slices**; `WGSMMA<NTT>` already reuses decoded A across the token tile. Sharing weights between those groups does **not** halve today's dequantization. Even granting half of the entire measured math gap—**4.95/5.2/8.2 µs**—gives C only **+1.125%** via R. MKB:336 already sizes the simple PIPE4 variant below the structural bar. Additional saving must come from a distinct exposed structural interval. |
| Resource check | M source :7851-7865: a packed stage is **36 KiB**; C expanding its codes/scales to BF16 is **128 KiB** (`2/(.5+1/16)=3.556×`). MKB:395 records **231168 B** dynamic smem in the related WGS build. A second full decoded-stage ring does not fit by assertion; it must replace storage or use bounded substages, and delayed slot release may erase its benefit. Reject a shared-ring design on desk if its live-byte/register ledger does not close. |
| Cheapest causal falsifier, C budget | **25 min box**, prepared locally in **0.5 day**: matched in-layer bytes-only, compute-only, normal, and renamed-copy A/A arms; same job list, page/weight addresses, grid, ring capacity and residency. Hold downstream work fixed in diagnostic bypasses. Separate nsys/stamps for first weight, stage cadence, last A/B, final. Stop full build if the compatible removable budget cannot support the target above, or the same-build OFF arm already loses. |
| C effort / risk / legality | **2–2.5 engineering days**, high occupancy/codegen/synchronization risk; success prior **20%** for portfolio arithmetic only. Lossless NVFP4 stored weights; transient decode inside timed kernels; BF16 activations/FP32 accumulation; no omitted experts or cross-call data reuse. Proxy fences and cooperative-launch contracts remain. |

### L2 — Small MoE: remove exposed per-unit publication/epilogue latency

| Item | Evidence, mechanism, decision |
|---|---|
| M time at stake | FT:36,84,352,400,134,184: MoE T1 s/f **22.128/28.672**, T8 **56.016/69.680**, T16 **78.256/57.776 µs**. N:7,6,5 curve gaps on sliding **8.200/9.854/13.111**. MKB:384 read-flush structure gaps **5.98/8.26/9.39 µs** at T1/8/16; its stamps perturb time and must not be added to this causal gap. |
| C design / physics | Preserve consumer count, ring depth and static work ownership; shorten the per-unit helper/epilogue publication path and overlap it with already-independent units. A proposed design must delete a dependency round trip or put its real work in demonstrated slack. Simply deleting a fence or adding warps is not that design. |
| Why earlier attempts failed | MKB:386 async release/refill loses; :391 helper issue-contention hypothesis fails its own falsifier; :393 matched MIO control inconclusive; :397 extra warps, release diet and two-group variants fail; :401 one-atomic tail pool spends its benefit on the claim round trip. |
| What differs now | Target the measured **cadence** term, not a generic “barrier-bound” label, extra ring slots, or slowest-CTA ticket stealing. Helper-lite saves M **2.70–2.80 µs at T16** (:391), which is diagnostic evidence that real helper work matters, not a legal implementation or enough score by itself. Same-build add-back control must reproduce the cost before redesign. |
| C success / conversion | Save **3/4/5 µs on BOTH shapes at T1/8/16**. In load order d1/d16/v1, cuts = **.041729/.032838/.037033**; `R=[(1−.041729)(1−.032838)(1−.037033)]^(−1/6)=1.019139`: **+1.914%**. This asks for roughly half the standalone structural budget, and is deliberately ambitious. |
| Physics challenge | Small-build math-removal deltas are near M **0–1.2 µs** (MKB:383); a faster dequant instruction sequence alone cannot buy the proposed **3–5 µs**. Tail/barrier/credit-lag intervals overlap. No existing micro-optimization demonstrates this target. |
| Cheapest causal falsifier, C budget | **20 min box**, **0.5 day** prep: keep routing, B inputs and tile counts fixed; compare normal, helper-work bypass, dependency-preserving add-back, and equivalent-cost control. Measure whole layer plus per-unit cadence and next-kernel start. Stop if the *net compatible* budget at T1/8/16 falls below the target; no new ticket/release variant on a stall-share argument. |
| C effort / risk / legality | **1.5–2 engineering days**, high correctness risk and low performance odds; success prior **20%**. Same-call integer schedule publication is legal; cached input-dependent tables are not. Real candidates must perform all helper work, retain required synchronization and keep numerical gates in both switch states. |

### L3 — Algebraic row moments and a tiled final-output kernel (long shot)

| Item | Evidence, mechanism, decision |
|---|---|
| M time at stake | FT:40,88,356,404,138,188,247,307: current `_boundary2` costs **4.272–4.960 µs** at T≤32. D:395's last-arriver tail already costs **3.68–5.31 µs T1**, **8.93–24.74 T8**; simple last-CTA fusion is closed. |
| C distinct mechanism | Keep a separate, parallel output kernel. Have unpooler **completed-output** tile finalizers publish row moments, then let output CTAs read those completed moments under the ordinary kernel/PDL dependency. This avoids making one last CTA write all tokens, and avoids a resident grid spin. It accelerates the two reductions; it does not claim the kernel launch disappears. |
| Algebra / risk | For `z_i=f_i(1+wpost_i)`, `u_i=α_i s1_i`, `v_i=β_i z_i`, let `Z=Σz_i²`, `A=Σu_i²`, `B=Σu_i v_i`, `C=Σv_i²`, `κ=(Z/H+εpost)^−1/2`. Then `s2_i=u_i+κv_i` and `Σs2_i²=A+2κB+κ²C`; `hout_i=s2_i(Σs2²/H+εnext)^−1/2(1+wnext_i)`. Source: `cand_stack10.py:14315-14338`. **Do not sum squares of split-K partials**: cross terms are required. Moment cancellation and the difference from explicitly rounded FP32 s2 require a stable/compensated implementation or fallback, not blind clamping. |
| What differs / prior failures | D:323-324 cooperative epilogue folds moved the latency; :344-345,395 centralized output writes serialized. This proposal retains distributed output work and uses algebra to reduce its critical dependency chain. T≤32 sk2 finalizers are accessible; cuBLAS large-T epilogues are outside scope. O1/routing already banked is not counted again. |
| C success / conversion | Net savings after producer cost: **3 µs at T1/T8; 2.5 at T16/T32**, both shapes; zero large-T. Cuts d1/d16/d32/v1 = **.041729/.016419/.012715/.027775**; product in R gives **+1.683%**. This leaves only about **1.3–2.4 µs** for final output **plus added producer work** against the measured boundary budget. There is no evidence yet that this is attainable. |
| Cheapest causal falsifier, C budget | **10 min box** rider, **0.5 day desk/local**: geometry-matched oracle moments + real tiled writes, a moments-production-only arm, normal boundary2 and add-back control. Oracle is diagnostic only, never a candidate. Kill if producer overhead plus output tail cannot satisfy the net-saving contract; also kill on cancellation/near-zero-row failures. |
| C effort / risk / legality | Full implementation **2–3 days**, very high numerics/reg pressure risk; success prior **5%**. Run the falsifier but build only if L1/L2 die early. Extra weight/activation precision reduction is forbidden; moments are fresh same-call intermediates. Higher-precision scalar accumulation is legal, but its real cost counts. |

## 3. What does not pass the structural bar

| Temptation | Evidence and rigorous disposition |
|---|---|
| “Full q8 attention alone is +2.4% decode” | The earlier `GROKBOT_answer_2026-10-29zu_topfifty_push_view.md:15-21` applies whole-load sensitivities to full-only savings. C **16/29 µs at v16f/v32f** gives `R(δ)−1=+0.596%`, not about +2.4%. M AKB:187 consumers add only **7.1/7.9 µs**; C removing **7 µs at both full q8 shapes** gives **+0.192%**. |
| “The d32f attention gap is 33 µs we can take” | M N:2 **170.321 µs**, model bytes **606.208 MB**, C generic floor **137.206**. M AKB:200 real-page stream **4.053 TB/s**, not bulk-copy **4.45**. C using that pattern rate gives **149.570 µs**, leaving only **20.751 µs** even with no other cost: `R(δ_d32f=20.751)−1≈0.46%`. Further caveat: realized page lengths/geometry must match. |
| An attention pipeline overhaul | C an ambitious full-only vector d1/d16/d32/v1/v16/v32 = **3/10/20/3/15/30 µs** buys **+1.632%**. M AKB:191-210 and D:400 already reject ping-pong, deeper rings, scheduling/merge variants and q8 flags. There is no new supported mechanism to hit that vector; do not buy a multi-day fourth lane. A small proven attention gain may ride along. |
| “Glue is ~6% free launch overhead” | `GROKBOT_answer_2026-10-30i_action_plan_kernellab.md:7-9` reverses its own arithmetic. M old D:316 removal **9.42%**, work-skip roughly **2.0–2.2% each** for three kernels: C roughly **6–6.6% work**, **2.8–3.4% additional structure**, subject to nonadditivity—not **6% structure**. Those old-base removals also include work stack10 already removed. Wrong-output removals can change routing and manufacture savings (D:346). |
| Treat the blind ranking as a result | M A:2,8,14 list summed curve gaps **79.660/55.764/36.674 µs** for MoE/attention/glue, covering only five shapes. C plugging each kernel-only gap vector into R gives **6.178/3.232/2.745%** ceiling scenarios; they are neither attainable nor mutually additive. D:409: no confirmed cause. |
| Scale compression as ≥1.5% | C NVFP4+scales uses `(4+8/16)=4.5 bits/weight`; five-bit scales save `(8−5)/72=4.167%` of bytes. With the M-derived MoE time share **47.820%** (FT expert rows, Jc load weights), even the generous “all MoE time scales with bytes” scenario gives C about **2.03%** via R. Actual only-bandwidth fractions and decode overhead lower it; MKB:272 measured six-bit variants **0.996/0.992**. No standalone ≥1.5% case established. |
| Existing routing table work | `ideas2_3_merged_plan_2026-10-31.md:23-27`, sub-A §8: C **+0.3–0.5%**, useful only as a rider. Do not double count it inside L2's prologue budget. Idea 3 primarily protects nearby/serving shapes; D:389 measured minimum **1.519× SGLang**, not a missing scored-shape win. |
| Public code / leader inference | `/home/yannic/okc_ext/okc-2026/LICENSE:1-3` is Apache-2.0; `muse_decode_layer.py:1-24` already describes the fused/repacked design we rebased onto. D:253-260 confirms adoption. `VJEUX_vs_OURS_beam.md` describes the old base and contains tentative mechanism guesses; it is not a second unclaimed rebase gain. The 29q component-score fit is suggestive, but a small residual cannot identify or exclude a leader's fusion strategy. |

## 4. Four-day plan and expected result

All times/odds/forecast scores below are **C planning assumptions**. Future box batches need Yannic's GO through T3 under TEAM; nothing here releases a batch. Count only improvements ported into decode. Use the current board as A until a replacement actually qualifies.

| Day, CET | Parallel desk/build work | Proposed box budget and decision |
|---|---|---|
| Nov 1 | Integration lane resolves stack10/stack10o d32 cause and wrong-path skew gate; separate lanes prepare L1 and L2 causal arms; L3 remains a desk algebra/occupancy design. | **80 min**: warmed, path-asserted repair validation **25**; L1 **25**; L2 **20**; L3 oracle rider **10**. Batch review and local preflight precede GO. Kill mechanisms that miss their net contracts. |
| Nov 2 | At most two passing mechanisms build in parallel; one local GPU job at a time, bounded compiles. Integration reviews actual SASS, buffer lifetimes and fresh-input paths. | **90 min**: retained-lane matched A/B + A/A with nsys and stamps; routing-table rider only if already prepared. Stop weak variants rather than spending the third day polishing them. |
| Nov 3 | Freeze the winning combined source; two-vendor review in parallel with preparation of scored, nearby, skew, forced-switch and changing-input gates. | **90 min**: full layer, balanced independent blocks, varied routings; queued-back-to-back versus synchronized replay correctness; touched-kernel sanitizer passes. If a lane fails, freeze the last qualified base. |
| Nov 4 | No new architecture. Reconcile exact hashes, prepare budget, reviews and measured critical-path ledger. | **45 min contingency**, not an automatic rerun. One exact-file judge check, then submit only under TEAM D1: decode CI-low above **1%** noise band vs board, checked hash beats board mean, both switches gated, two clean vendor reviews. No renamed re-rolls. Target completion **20:00 CET**. |

C total box reservation **305 min**; queue only ready work. All measured jobs assert the resolved path after warm-up and use supported read-back clocks; separate profiler passes from clean timing. TEAM's no-permission submit rule does not override failed pre-registered gates: the existing stack10 hold must actually be resolved. C deadline conversion from the brief: Nov 4 **23:59 PT = Nov 5 08:59 CET**.

C portfolio arithmetic: use adoption probabilities **80% stack repair, 20% L1, 20% L2, 5% L3**, and **50%** for a **+0.35%** routing-table rider, credited only when L2 fails to prevent double counting. These are judgment calls, not fitted frequencies. For each Bernoulli outcome, add accepted per-shape δ vectors and apply R once, using Jc loads if stack repair qualifies and Jb loads otherwise; multiply by `1/0.9825` only for qualified stack repair; anchor at Jb **2.122859×**. Sum outcome scores weighted by `∏ p_i^z_i(1−p_i)^(1−z_i)`: **E[S]≈2.1761×**. Independence and the ability to finish passing lanes are optimistic; resource competition/correlated failures can lower this.

C the only defensible rank bracket at that score from the supplied snapshot is **101–233**; linear interpolation between rank 233 at **2.122859×** and rank 100 at **2.2198×** gives **about rank 160**. This is a snapshot planning estimate, not a deadline forecast. I would budget around **2.18×**, not promise top 50; failed promotion can leave the existing row unchanged.

C successful L1 and L2 occupy disjoint token regimes, so their exact combination is `R=1.042558`; with the stack multiplier, **2.122859/0.9825×1.042558=2.252625×**, narrowly above the snapshot rank-50 line. This requires **both ambitious untested mechanisms** and a successful stack repair. No individual lever here is expected to deliver **+5.8007%**.

## 5. Stop list

- Stop broad megakernel/partition builds: D:396-397 already measures the handoff penalty and refutes early qkv readiness. Reopen only with a genuinely cheaper demonstrated handoff.
- Stop last-arriver final-output folds, coarse dynamic scheduling, ring-depth sweeps, scalar scale-LUT tricks, and fence deletion; the cited KB failures apply to the present proposals unless their mechanism changes.
- Stop using ncu duration/share or PDL wait as removable time. `dev/kb/infra.md:449-452` explains profiler inflation; critical-path changes must appear in clean whole-graph timing.
- Stop expecting standalone-only submissions, prefill work, or speculative serving improvements to close this decode score gap. Preserve serving relevance, but port the measured win before claiming board impact.
- Stop a dedicated box window for sub-percent routing/flags, historical blind re-ranking without new causal evidence, and reruns hoping the held stack changes verdict. Keep those as bounded riders or correctness work.
- Stop carrying the brief's pending status forward: reconcile D:408 first, then spend the remaining days on causally large work. Do not spend them defending an optimistic floor subtraction.
