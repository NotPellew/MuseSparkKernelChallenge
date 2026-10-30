# Combined plan of action, KernelLab + T3 (DRAFT v1, awaiting T3 agree / object) — 2026-10-30 ~19:50 CET

Inputs, written independently: KernelLab `GROKBOT_answer_2026-10-30i_action_plan_kernellab.md` (md5 add28907) and T3 `mailbox/done/20261030-1905_t3_independent_plan.md` (md5 f33c141c, written 18:05Z before T3 read our brief). Status: DRAFT until T3 replies. Any box time goes to Yannic via T3.

## 1. Where the two plans agree
- Tweaks cannot close the gap: +5.2 % to rank 50 (≈ 13.7 µs per T<=8 shape at 0.38 %/µs; T3: ≈ 600 µs of the 12.4 ms summed value). Queued leads add up to ~+1.1 %.
- Measure where the +5 % can come from **before** picking an architecture (T3 P0, KernelLab K2).
- The architecture bet is **fewer kernel boundaries** (T3 A1 = KernelLab K8).
- Run the staged decode retry (stack9 / stack10), serving rev 4 with traces, and U01 "V3p" in the next window.

## 2. Disagreements and how the draft resolves them
| # | T3 | KernelLab | Resolution in this draft |
|---|---|---|---|
| D1 | P0 = new nsys + `ncu --set full` profile of v2bw4 at all 12 shapes | Descriptive profiles cannot answer "how much time disappears if X is removed" (Yannic's challenge). Also, much of P0 already exists: `h200/results/v2bw4_gate/census.nsys-rep` + `census_cuda_gpu_trace.csv` (12.7k rows, v2bw4), the stack-spans nsys traces (v2bw4 + stack8b, D-L1-O7SPLITK), and `s8d_nsys` / `s8d_ncu` (jobs 0646 / 0647, stack8d, T1/8/16, 12 kernels) | **D0 desk first (0 box):** the per-shape kernel / gap table from the existing traces. **P0' on the box:** nsys node-trace at the 12 shapes on the *current* base (stack9, v2bw4 as reference arm) **plus** the counterfactual arms: removed-ideal per glue kernel with valid outputs (re-run D-RF-ABL on the current stack) and null-compute per projection. ncu `--set full` only on the top 3 kernels, for ratios. |
| D2 | A1 falsifier: if nsys gaps + tails < ~2 %, A1 can't pay | Under PDL the boundary cost hides **inside** kernels (prologue waits, grid barriers, consumers absorbing chains), not as visible gaps. D-RF-ABL measured +9.42 % for removing the three glue kernels, ~6 % of it structure, and the nsys gap at T128/256 was only 1.22 µs (D-L2-FOLD-NSYS). A gap-share falsifier would wrongly kill A1 | Falsifier for A1 = the **removed-ideal** share from P0' (≥ 8 µs per T<=8 shape → design; < 4 µs → close A1 on measurement), not the gap share. |
| D3 | A2: overlap the MoE with the attention / projection chain | Inside one layer the MoE input h depends on attention → o → s1, so the MoE math cannot overlap attention. Only weight streaming is independent, and zzf showed o-weight prefetch to L2 did not help; expert ids are known only after routing | A2 held: T3 to name which work is independent of h (e.g. pooler weight pre-stage into L2 / smem) and give a falsifier; otherwise rule 5(b) impossibility argument, reviewed. |
| D4 | No causal tests, gain arithmetic or pre-registered rules per item; ncu absolute numbers used | Required by Yannic's challenge; box runs at a flat 1830 MHz (infra.md:386), ncu reads 1.75-1.80 GHz, judge 1980 | Every item below carries hypothesis / causal test / gain arithmetic / rule; ncu = ratios only. |
| D5 | Window 75-90 min | Decode retry alone was staged at ~90 min, serving rev 4 at ~45 | Window A ≈ 165 min (below). |
| D6 | (not in T3 plan) | Time-moved rule and phase stamps in every test | Adopted for all items (section 4). |

## 3. Combined ranked plan
Weights: T8 0.164 %/µs, T16 0.108 %/µs, all four T<=8 shapes 0.38 %/µs. Costs: desk / local 5070 Ti (dev/gpurun, one job) / H200 box minutes.

| # | Owner | Problem | Hypothesis | Falsifying causal test + pre-registered rule | Gain (arithmetic) | Cost |
|---|---|---|---|---|---|---|
| 1 | T3 runs, KernelLab reviews | decode stack9 + stack10 | A2 routing spread and V1z shorten the **layer**, not only their own phase | same-run A/B after warm-up (staged); + **V1z pad arm** (smem padded back to 214,912 B, L1 ~28 KB, code unchanged): gain gone → L1 capacity is the cause → audit every decode kernel's smem reservation; + stamps on the next kernel's start gap. Rule: KEEP if A/B ≥ +0.15 % and A/A within ±0.43 % | stack9 +0.26 % realistic (tail -1.0/-2.3/-1.5 µs at T1/8/16 × weights); stack10 +0.21 % (V1z -0.83 bs8 / -0.56 bs16 µs) | box ~95 min |
| 2 | T3 + serving builder | serving (cash) | step time is kernel time, not launch / scheduling gaps | rev 4 rehearsal with traces → nsys gap accounting per decode step (Σ kernels, Σ gaps, CPU time); null-MoE step as counterfactual upper bound | rehearsal MEASURED 23-39 % faster than stock; the split ranks the Nov 5-19 levers | box ~45 min |
| 3 | KernelLab | decode budget | — | **D0 desk:** gap table per shape from existing v2bw4 census + s8d traces | 0 | desk 2-3 h, tonight / Sat |
| 4 | KernelLab builds, Sonnet lane scripts, T3 runs | decode: where +5 % can come from (T3 P0 + KernelLab K2) | ~6 % of D-RF-ABL is structure on the critical path | **P0'**: nsys node-trace, 12 shapes, graph replay, stack9 + v2bw4; removed-ideal per glue kernel (outputs valid); null-compute per projection; stamps; ncu set full top-3 kernels (ratios, `--graph-profiling graph`, `--cache-control none`, clock logged). Rule: removed-ideal ≥ 8 µs per T<=8 shape → build A1; < 4 µs → close A1 on measurement | none directly; gates #8 (+3 to +6 % if real) | box ~10 min (nsys part, window A) + ~25 min (arms, window B); build 0.5 day |
| 5 | T3 (Sonnet build) | MoE end-game (U01 V3p) | per-CTA end-game imbalance ≥ 0.4-0.6 µs | pre-registered: V3 − V3p exit_max ≥ 0.6 µs bs16 and ≥ 0.4 bs8; phase stamps | +0.27 % realistic, +0.66 % best (replay, fragility 4) | box ~10 min |
| 6 | KernelLab | MoE skinny bs8/16 | R-FEED "barrier / wait-led" is causal | removed-ideal (credit barrier / waits deleted, timed) + null-compute arm on c1b, stamps, 2 proc × 120 rounds. Rule: ≥ 1.0 µs at bs16 → barrier lever real; < 0.4 µs → close family on measurement | bound; if real 1-2 µs × 0.108-0.164 = +0.1-0.3 % | box ~10 min; build 0.5 day |
| 7 | KernelLab | measurement | ncu ratios / µs clock-distorted | clock job: same kernel under ncu `--clock-control base` / `none` + nvidia-smi log vs timed run; fold into P0' | 0; makes ratios trustworthy | box ~5 min |
| 8 | Opus lane design + Kimi race, KernelLab review | decode architecture A1 | fewer grid-wide handoffs gains ≥ 3 % | gated on #4. Design constraints from the time-moved table: glue work never on the weight-issue warp, per-part readiness flags instead of full grid barriers, no chain after a GEMM tail. First falsifier: persistent glue-lane proxy, removed-ideal vs real | +3 to +6 % if the structural share holds; 0 otherwise | design now (desk), build 2-3 days, box ~20 min |
| 9 | T3 | lossless compression A3 / U04 | sub-12-bit is reachable on the dense weights at T <= 32 | CPU entropy round trip on the real weights first (0 box); then loads-only + decode-ALU microbench | bytes × 0.38 %/µs; pooler at 1.5 B/value: a 10 % byte cut ≈ 1 µs per shape ≈ +0.4 % (DERIVED, if stream-bound — which #4's null-compute arm checks) | desk 0.5 day; box ~10 min later |
| 10 | KernelLab | bf16_proj small m | small-m cost is a fixed term, not stream | bytes sweep m = 1..32, fit t = a + b·bytes + null-compute stream arm (replaces the E0 stall-share rule) | only if a ≥ 2 µs | box ~12 min, window B |
Held: A2 (D3), U03 (1 day build, after #5/#6).

## 4. Time moved, not removed (both plans now apply this)
Rule: whenever a change shifts delay from one part to another (even net zero or slower), report where it moved from and to. Every test above carries per-phase stamps (prologue, first-weight issue, cadence µs/unit, A→B handoff, tail, next-kernel start gap).

| Case | From → to (MEASURED) | Source | Reclaim idea |
|---|---|---|---|
| NP2G routing into MoE prologue | `_route_split` 3.7-4.4 µs gone → MoE +3.7…+6.0, pooler +0.55…+0.97 µs; net -1.38 % | decode_layer.md:330 | top-8 on spare warps while FAST1 streams |
| NP2RR P4 | MoE +2.4 / +3.6 µs (T8/T16) = rstd prologue +0.45/+0.72 + route() +1.36/+1.79 + phase A +0.27/+0.37 + tail | decode_layer.md:338 (job 0530) | exclude FAST1 warp from rstd; residual 0.3-1.0 µs, v2b ~+1.3 % est. |
| B1PX `_boundary1` into pooler prologue | ideal saves 3.2-4.2 µs; the barrier chain costs +5.8 / +13.1 / +21 / +47 µs at T1/8/16/32 | decode_layer.md:383 | per-part readiness, no full barrier |
| F2 `_boundary2` into unpooler epilogue | chain moved into 4 consumer warps after the GEMM tail, -2.23 % | decode_layer.md:323 | start the chain per tile |
| O7 split-K desk count | S5 already hidden (K8 starts 0.9-1.7 µs before K7 ends); only the 0.8-1.0 µs grid barrier is removable | decode_layer.md:392 | cheaper K8 (4.6 vs 1.3 µs floor) |
| stack9 A2 routing tail | 2.30→1.28 (T1), 3.84→1.54 (T8), 3.33→1.79 (T16); next kernel's wait not yet measured | 0667 re-stamp | #1 next-kernel start-gap stamps |
| helper-lite | -2.7/-2.8 µs at bs16 came from cadence (-0.033 µs/unit); credit lag and A tail unchanged | moe_w4a16.md:391 | tail is its own pot (#5, #6) |
| L2 fold nsys T128/256 | visible gaps only A 0.43 + B 0.78 µs | decode_layer.md:399 | (shows gap share understates structure) |
| PDLKV early K/V loads | moved before gdc.wait → +0.6-0.8 % loss | decode_layer.md:329 | stamp which phase grew first |
| M-R14 / M-PW K2 prologue above gdc.wait | moved INTO the PDL overlap window: the move that paid (1.694×) | moe_w4a16.md:56, :100 | audit all kernels for loads sunk below gdc.wait |
| Opus c1b budget | c1b − pure stream 6.6/10.5/16.8 µs = cadence 2.5/3.7/9.7 + A→B 0.9/2.4/3.0 + end 2.1/3.5/2.2 + prologue 1.1/1.0/1.8 | Opus.md:67-74 | bs16 cadence is the biggest MoE pot |
| NW=16, V1z, RELDIET, R1-lite | totals only (+8.8; -0.56…-0.86; ~0.03; +0.86…+2.02 µs); phase split not yet extracted | moe_w4a16.md:397-398 | desk: extract round 3 / r1cut stamps before window B |

## 5. Conclusions we need to re-test
Opus.md "consumer stall-bound, not pipe-bound" (→ #6); R-FEED barrier/wait-led (→ #6); M-WARM "issue bound" (→ #6 compute-only); M-FEED LDG ceiling (→ #6 null arm); D-NCU-PROJ per-projection stall attribution (→ #4 null-compute, #7); bf16 E0 decision rule (→ #10); bottlenecks_2026-10-27 labels (→ #4); 30f fixed-cost fit and D-BW "launch fixed cost" (→ #4 stamps decompose the fixed term). Already causal, keep: attention load-only, zzf o prefetch, helper-lite, WGS read-flush V1 vs V3, ablation E1-E3, D-RF-ABL.

## 6. Box batch (T3 brings the GO to Yannic)
- **Window A:** #1 (~95) + #2 (~45) + #4 nsys part (~10) + #7 (~5) + #5 (~10) = **~165 min**.
- **Window B (after builds, ~Sun Nov 1):** #4 arms (~25) + #6 (~10) + #10 (~12) = **~47 min**; +#8 proxy (~20) only if #4 clears its bar.
- Total ≈ 3.5-3.9 h before Nov 4.

## 7. Timeline (CET)
- Fri 30 eve: this draft → T3 agree / object (one iteration). D0 desk table starts.
- Sat 31: Window A. Builds for #4 arms, #6, #10 locally; Opus / Kimi A1 designs from D0 numbers; extract round 3 phase splits.
- Sun Nov 1: Window B. Evening: A1 GO / NO-GO on #4's rule.
- Nov 2-3: A1 build + proxy if GO (else promote #1 / #5 winners, #9 if its CPU round trip clears); one window ≤ 60 min.
- Nov 4: freeze; submit decision T3 + Yannic by ~20:00 CET (deadline 23:59 PT = Nov 5 08:59 CET).
- Nov 5-19 serving: #2's gap accounting ranks levers; re-run it after each change (time-moved rule applies to step time).
