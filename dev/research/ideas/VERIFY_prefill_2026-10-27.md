# Verify prefill ideas — 2026-10-27

Adversarial check of `dev/research/ideas/IDEAS_prefill_2026-10-27.md` against
`problems/prefill_layer/TASK.md`, `reference.py`, `NOTES.md` (rounds 4–10), the scored profile
`problems/prefill_layer/r10/profiles/cand_r10_f4.d60fc443fc794011.txt` (1.465154×), and the
attention-track record of `ex2.approx.f16x2`. Read-only. No GPU, no `okc`, no source edits.
Arithmetic is in `/tmp` and is reproduced below.

Base row 1.4652 and leader 2.0252 (`to_first` 1.3822) match `dev/research/ideas/lb_muse_prefill_layer.json`.
Prefill is off the overall board, so the shortlist is four items.

## What is wrong in the source note

Two claims reorder the whole list. Both are wrong.

1. **The score is not a geomean of 8 shapes.** TASK.md: a load's time is the sum of its shapes' times each times its weight, and the speedup is the geomean of the three loads (turn 1, turn 4, first turn). Recomputed from the printed shape times, that geomean is **1.4651545**, against the judge's **1.4651541**. The 8-shape geomean is 1.46533. It is 0.012% off on this one vector, which is why it looked confirmed, and it is not the definition. Their "weighted model gives 1.4438" is the three-load formula with the first-turn sliding shape's weight set to 16 instead of **138**. That is the entire discrepancy. `dev/research/hypotheses_prefill_layer.md` §1.1 already matched this formula to a judge number (1.2146 vs 1.2145 on cand_f1_nw).

2. **Packed `ex2.approx.f16x2` does not halve the exp, and the no-max safety proof is arithmetically wrong.** Recorded refutation: `problems/attention_decode/NOTES.md` (SASS paragraph, "no packed MUFU") and `dev/research/attention_opus.md` (R7 and the sm_90a SASS table). H200 measured scalar `ex2` at 16 lanes/clock/SM, which is the 4.18 T/s floor they used, and did not find a packed MUFU. Detail in the P2 section. This is the cross-cut claim ("sm_90a has no packed MUFU"): the sentence sits in those two files; `IDEAS_crosscut_2026-10-27.md` discusses softmax/PV overlap (XA1) and does not restate the SASS line.

Corrected per-µs sensitivity (percent of geomean per µs removed from that shape):

| shape | weight | yours µs | ideas %/µs | actual %/µs | ideas / actual |
|---|---:|---:|---:|---:|---:|
| t1 sliding | 46 | 739.94 | 0.01689 | **0.02906** | 0.58× |
| t1 full | 16 | 1170.65 | 0.01068 | 0.01011 | 1.06× |
| t4 sliding | 46 | 2261.19 | 0.00553 | **0.00936** | 0.59× |
| t4 full | 16 | 3734.25 | 0.00335 | 0.00326 | 1.03× |
| ft ctx 0 | 16 | 11231 | 0.00111 | **0.000258** | 4.3× |
| ft sliding 32k | 138 | 9988 | 0.00125 | **0.00223** | 0.56× |
| ft full 32k | 16 | 14152 | 0.00088 | 0.000258 | 3.4× |
| ft full 64k | 16 | 17616 | 0.00071 | 0.000258 | 2.7× |

The backlog line "earlier sensitivities were ~1.7× too high" is this note's conclusion, and it is backwards on the shape that matters. True t1-sliding sensitivity is **1.72× the 8-shape number**, because weight 46 sits on a 52.8 ms load. The 8-shape model also inflates ft-ctx0 and ft-64k by 3–4× and deflates the weight-138 sliding shape. A concrete split: −200 µs on t1 sliding is **+6.6%** geomean (they would have said +3.4%); −3000 µs on ft-64k is **+0.8%** (they would have said +2.1%).

`score_us` 264411.7 × 1.465154 = 387.40 ms, the frozen SGLang load geomean (same constant as `problems/prefill_layer/PLAN.md`). This run's own SGLang load geomean is 383.0 ms. The paired-ratio speedup cancels that. An 8-shape average of shape times is ~7–12 ms and cannot be `score_us`.

Load ratios on this profile: t1 **1.337**, t4 **1.451**, ft **1.622**.

The profile component table for t1 sliding and t1 full reproduces exactly once `_wsum` is included in "MoE" and rows are scaled by `yours/total` (t1 sliding scale 0.938 → MoE 452.7, dense 195.1, attention 30.0, boundary+glue 51.7). That reading is fine. The error is what those microseconds are worth.

Gains below use the three-load model. Their published percents are cited next to the correction.

## P2 rule verdict

**RULE-RISK, and the mechanism is already refuted. Do not build it. Corrected gain of the stated mechanism: 0%.**

Rules that apply (`problems/prefill_layer/TASK.md`, `AGENTS.md`):

- Activations stay BF16 where SGLang keeps BF16. Queries may be E4M3 and no coarser. The KV cache stays FP8.
- Submissions that compute at a lower precision than the rules allow are removed.
- Every key is attended. No skipping values by their attention weight. No NaN or Inf.

What F4 actually does (`r10/cand_r10_f4.py`): Q is the RMSNorm'd query stored as E4M3 **without** the 5.473 factor; FA3 is called with `softmax_scale = sm_scale * qk_scale_factor` = 0.125 × 5.4730064863875 = **0.68413**. K is unit-RMS (reference: cached keys are post-norm). FA3's softmax is FP32 `ex2`, with a running max. That is the precision the baseline keeps.

**Throughput.** `ex2.approx.f16x2` and `ex2.approx.ftz.bf16x2` compile on sm_90a to `MUFU.EX2.F16` ×2 plus `PRMT`. There is no packed MUFU on this chip; the packed opcode is cuDNN cc 10.7 only (`dev/research/attention_opus.md`, probe table, nvcc 13.4, `-arch=sm_90a`). `problems/attention_decode/NOTES.md` states the consequence in the consumer-SASS section: FP16x2 exponentials cannot halve the XU work, they only add conversions. The same conclusion is in `DESIGN_r9_prior-art.md` ("f16 S / ex2.f16x2") and `dev/research/hypotheses_attention_decode.md` H8. H200 XU microbench (attention NOTES, R9-1): scalar `ex2` is 0.500 warp-instructions/clock/SM = **16 lanes/clock**, which is exactly their 132 × 16 × 1.98 GHz = 4.182 T/s. The f16x2 figure on that line (1.45–1.78) is a higher instruction rate, consistent with two MUFU ops plus a `PRMT`, not with two exps per MUFU issue. The note's "there is no `ex2.approx.f16x2` anywhere in the tree" is false; the tree records the refutation in the files above. The instruction was never a prefill win because attention already measured it.

**The 58–67% table is a real roofline ratio, and it does not mean a 35% cut is available.** Element counts match causal full attention (t1 full 0.968 G scores, floor 232 µs; t4 full 3.87 G, 926 µs; ctx0 2.15 G, 514 µs; f32k 10.74 G, 2568 µs; f64k 19.33 G, 4622 µs). Their printed floors (231 / 922 / 514 / 2569 / 4624) match. Measured attention over those floors is 58–67%. That is "the kernel takes 1.5–1.7× the pure-exp roofline", which also has to cover FP8 QK and PV. Hitting the exp floor on all five full shapes, with MMA free, is **+4.6%** geomean. Their −35% case is **+4.3%**, not +7.3%. The 8-shape model produced the +7.3%. f16x2 does not move the floor, so the gain of the proposal is **0**.

**Numerics of "no running max".** The bound "|logit| ≤ 448²·64·scale ≈ 34" is an arithmetic error.

- Saturated E4M3 Q and K: 448 × 448 × 64 × 0.68413 = **8.79×10⁶**. That overflows fp16, bf16, and fp32. They did not evaluate the product.
- The inputs are not saturated. Q and K are unit-RMS, so ‖q‖₂ = ‖k‖₂ = 8 and |q·k| ≤ 64. Times the real scale: **43.8**. The same bound is already in `attention_opus.md` (FlashDecoding++ unified max, rejected). `dist=soft` and `dist=outliers` do not raise it: RMSNorm runs before the FP8 cast, and RoPE preserves it. `k_scale` is multiplied back by FA3, so it does not raise it either.
- fp16 `ex2` overflows at logit ≈ **11.1** (65504). A row at the Cauchy bound becomes Inf. That fails "no NaN or Inf" on ordinary soft keys, which are built to share a direction (`SOFT_C2` up to 0.75). fp32 `exp` overflows near 88, so 43.8 is finite in fp32.
- Skipping the max in fp32 is still not safe. A sum of `exp(logit)` in fp32 drops every score more than ~16 nats below the row max (the large term's ULP swallows them). That is mass discarded by rounding. The rule forbids skipping values by their attention weight. The output tolerance (2.5× the FP8-query reference, 3–15%) does not license Inf, and it does not license a softmax that is wrong on the outlier test. FA3's running max is what keeps those scores.

fp16 softmax is below the precision FA3 keeps (fp32 exp, bf16/fp8 output) and below BF16's exponent range. That is the lower-precision case the rules name. A bf16 `ex2` with the running max left in would be a smaller precision step and still would not be faster: `ex2.approx.ftz.bf16x2` lowers the same way.

What would be legal and is a different idea: keep fp32 `ex2` and the running max, and overlap softmax with PV (the attention track's XA1). On these shapes that is at best a fraction of the +4.6% floor gap, and prefill is off the overall board. Not this proposal.

## P1 — dequant time, weight width, gain

**Rule: clean, if the stored weights stay NVFP4 at the given width.** TASK.md allows dequantizing inside the kernel and forbids a wider copy. A BF16 bank in `prepare` is the violation (also useless: every replay starts cold in L2). Register decode plus a lossless permutation, which `_ckw_repack_one` already is, matches the rule. The note says this correctly.

**The 331–442 µs figure is the profile row, and the row is two launches, not one call.**

| shape | `_dequant_p_kernel` row | calls | per launch |
|---|---:|---:|---:|
| t4 sliding | 331.9 µs | 2 | 166 µs |
| t4 full | 441.8 | 2 | 221 |
| ft ctx 0 | 373.1 | 2 | 187 |
| ft sliding 32k | 404.9 | 2 | 202 |
| ft full 32k | 372.7 | 2 | 186 |
| ft full 64k | 406.7 | 2 | 203 |

t1 has **no** `_dequant_p_kernel`. The 753 bucket is already `ckw_gemm` (315+156 µs sliding, 309+157 full): in-register NVFP4 decode into RS-wgmma. "Dequant fusion never" is false for 753 and true for the hot experts at 3012 and for 16K.

The profile's own caveat applies: an overlapping kernel's row includes wait for the kernel before it. 332–442 µs is an upper bound on the two launches together, not device time of one kernel.

**The 3.0 / 2.9 / 2.6 TB/s line does not follow from the bytes.** One expert's BF16 expansion is 100.7 MB (w13 8192×4096×2 + w2 4096×4096×2). Eight hot experts, the count R8's persistent dequant was timed on, are **0.81 GB**. 0.81 GB in 332 µs is **2.43 TB/s**, not 3.0. The re-read of that scratch is the quack GEMM, not `_dequant_p_kernel`, so it must not be charged to this row. NVFP4 for 15 experts is 15 × 28.3 MB = 425 MB, which matches their weight line and is the whole touched set, not the hot subset the dequant kernel writes. Mixing those two counts is how the bandwidth came out high.

**Gain.** Removing the six dequant rows, scaled by `yours/total` the way their component table scales (301 / 389 / 365 / 395 / 366 / 399 µs of scored time), and leaving every GEMM alone, is **+5.7%** geomean. That is the floor of "stop writing the scratch", and only if the fused GEMM is not slower than quack-on-scratch.

Their headline (+16%, range +8…+23%) assumes −40% MoE at 753, −25% at t4, and −30% at 16K. Under the real score that mix is **+18.3%**, not +16%. The 753 half of it is not a new kernel: ckw is already the fused W4A16 path, it is ~3.6× the 127 µs MMA floor, and the warp-specialized TMA rewrite (ckw2) was slower (NOTES R10-4: 221/345 vs 201/312 µs cold-alone). Take 753 out and the same −25/−30% at t4/16K is **+9.3%**. A modest −15% on those MoE blocks is **+4.9%**.

Honest range for a new kernel: **+5 to +9%** if it deletes the dequant rows and stays within ~15% of today's quack TF at 16K. Not +16%, and not a 753 project. ckw's lesson (R10, lesson 3) still applies at small N: decode latency, not bytes, bound the 753 kernel at ~1.3 TB/s. 16K has more math per byte, so the same skeleton can hide the decode there. That is a hope, not a measurement.

Quack `gemm_w4a16` is dense-only and was NO-GO at small M (R4 L1, 0.89 TB/s). Agreed. CUTLASS example 69's limitation (row-wise or identical-shape group scales, not block-16 with ragged M) is a real engineering gap; it was not re-read for this note.

## "Never measured" against NOTES.md

| claim in the idea note | record |
|---|---|
| "KPS2 and MINB2 never measured" | **False for the family, true only for ckw's copies.** ck KPS2 was measured on H200 in R10-1 (`r9/cand_r9_lab4.py`, job 9b84f29e): cold-alone −10% vs F2's ck pair, in-layer at 753 **−1.3 to −2.7%**. ck minb2 was measured in R9-3 and **lost** (472/461/455/472 µs vs ck ~250–360, 128 regs and a 48 B spill). |
| "`r10/cand_r10_lab4.py` ready, unlaunched" | **True.** NOTES header and the stage-B paragraph: sha256 86823286…, timed path = F4's table, LAB = ckw KPS2 and 2-CTA/SM (MINB2) plus PR1/PR2. Local twin smoke on sm_120 printed every section (06:07 UTC). Not launched. R10-6 died in prepare on `cp.async` + `.L2::cache_hint` before any probe timing; that was lab3, not lab4. |
| "the attention math was never touched" | **False on the chip.** The prefill file still calls FA3, but the attention track compiled `ex2.approx.f16x2`, rejected it, and measured the XU pipe on H200. DR/LZ (lazy max, the closest thing to "no running max") were 2–3% slower (cross-cut XA1, citing attention NOTES). |
| "dequant fusion never" | **753 is shipped fusion** (ckw, R10-4/R10-5). 3012 hot experts and 16K are still dequant + quack. |
| "epilogue fusion of the boundary never tried" | **True**, and it is not the same experiment as "rc". rc (recompute `s1`, 1-D and 2-D) lost on H200: R4 L1 and R8-1 (16K 839.6 → 927–955 alone, 941 in situ). Streaming hints lost in R6 and R8-4. |
| "per-shape cuBLASLt sweep never run" | **Mostly true.** Round 1 concluded dense kernels at 660–790 TF and dropped writing one. The t1-full splitK qkv (73.4 + 3.8 µs vs a 29 µs floor) was not retuned. |
| "pre-gather tried, rectangular M not tried" | Pre-gather at 16K lost (R8-4: the copy exceeded the gain). Rectangular grouped M was not timed. Fair distinction, easy to over-read as a new 200 TF. |
| FA3 `num_splits` / `pack_gqa` exhausted | **True.** Check 2: paged knobs give nothing; `num_splits=1` doubles t1-full. `fa3c` is already the TUNED choice on the full shapes that it won. |

## Per idea

Gains are three-load geomean versus 1.46515. "Their %" is the number in the idea note.

| idea | verdict | corrected gain | priority | venue |
|---|---|---|---|---|
| P1 fused W4A16 grouped GEMM | **PARTLY.** Rule-clean in registers. 753 already is this kernel. Dequant rows are 2 calls, ~166–221 µs each, not 331–442 per call, and not 3.0 TB/s. | **+5 to +9%** (dequant rows gone, GEMM near today's quack). Their +16% needs a −40% at 753 that ckw2 already missed. | **1** | H200 dev session. Local sm_120 only for decode-vs-reference. `okc check` after a frozen file, not before. |
| P2 f16x2 exp, no running max | **WRONG + RULE-RISK + ALREADY-TRIED.** See the P2 section. | **0%.** Even the exp-floor fantasy is +4.6%, and their +7.3% is the wrong score. | drop | — |
| P3 16K grouped schedule 492→700 TF | **PARTLY.** 3071 µs and ~22500 routes × 67.1 MF is ~492 TF if that route count is right. SOL-implied busiest GPU is ~30k routes (`hypotheses_prefill_layer.md`), which would make the in-situ TF higher. Lab 755–781 TF was a different routing (R4 L1); the judge-like rerun was slower (L2). Pre-gather lost. | **+2.9%** if 16K MoE really falls 20%. Overlaps P1. Do not add it. | **2**, as a constraint on P1 | H200: one quack replay at ft-ctx0's route histogram. Not a check. |
| P4 753 KPS2 + 2 CTA/SM, −40% MoE | **PARTLY / ALREADY-TRIED** on the ancestor. −40% is not what this lever did. ck KPS2 was −2% in-layer; ck minb2 was slower. ckw's own copies are the unlaunched lab4. | **+0.7%** if ckw KPS2 repeats the ck in-layer result (753 shapes −2%). **+8.3%** only if MoE at 753 falls 40%, which is a new kernel, not a template flag. Their +5.75% is the 8-shape arithmetic on that −40% (reproduced: 8-shape +5.75%, three-load +8.3%). | **1** for the measurement, not for a v2 | H200: run `r10/cand_r10_lab4.py` as-is. Timed path is F4, so it cannot regress a row, but a judge check is the wrong instrument while the dev session exists. |
| P5 boundary 24→16 B/elt via epilogues | **PARTLY.** Byte story is the right lever (pair is ~3.8 TB/s of 4.8; rc lost). Fusing both epilogues and keeping `s1` coherent is unproven. Their µs cuts (−13/−13/−52/−52/−280×4) are **+2.0%** here, close to their +1.87% because the cut is spread across every shape. One fusion (−17%) is ~**+1.2%**. | **+1 to +2%** if the bytes actually disappear at the same TB/s. | **2** | H200 micro at T=16384 / 3012 / 753 (`h200/bare_env.sh`). Check only after the micro beats 25% of the pair. |
| P6 per-shape GEMM algo sweep | **PARTLY.** "−8% dense at 753 and −5% at 16K" has no measurement; dense is already 740–790 TF. The one real gap is t1-full qkv splitK, 73.4+3.8 µs for 28.4 GF (floor 29 µs). | **+0.4%** for that call (−38 µs on t1 full). Their +1.82% does not survive. | **3** | H200: enumerate heuristics for that one (m, n, k). One check only if the winner is ≥30 µs on a graph replay. |
| P7 per-expert K1→K2 pipeline | **WRONG as a +2% plan.** R10 pre-analysis: all overlap in the layer is ~70 µs; the hot/cold streams serialize at the SM. Two more streams of the same GEMMs hit the same SMs. Deqside was neutral (R4 L1, 2731.7 vs 2732.6). | **0 to +0.5%.** Their −10% of 16K MoE is +1.4% on the real score and is not available. | drop | If an nsys of ft-ctx0 is already being captured, read K1-end vs K2-start. Do not build it. |
| P8 `_wsum` into K2's epilogue | **PARTLY.** Not tried. wsum is 10 / 10 / 25 / 24 / 137 / 125 / 127 / 130 µs. The whole kernel is **+1.1%**; −65% of it is **+0.7%**. fp32 atomics over T×8192 are a contention risk they already name. Under the ±1.5% CI and ±3% router noise, one check cannot see this. | **+0.7%** | **3** | H200 micro at T=3012. Not a check. |
| P9 16K glue consolidation | **PARTLY, and the header overstates the body.** The body says +1.12% only with P5, and alone ~+0.1%. PDL chaining is already in (ft-ctx0 sum 11475 vs busy 11248). | **~0%** alone. | drop | — |
| P10 FA3 per-shape re-sweep | **ALREADY-TRIED.** `num_splits` and `pack_gqa` gave nothing (check 2). `fa3c` is already per shape in `TUNED`. A −6% attention cut would be **+0.7%**, not +1.15%, and there is no evidence for the −6%. | **0 to +0.3%** | drop | — |
| P11 RoPE / FP8 write into attention and qkv | **PARTLY.** Not tried. qkpost at 16K is ~34 µs (R8-3). Page size is 1 or 64; the tail-NaN bug (empty KV rows) already cost a fix once. Their +0.42% needs −60 µs at 16K, which is larger than the kernel. | **< +0.3%** | drop | — |
| P12 KPS2/MINB2 as a flag | **Same as P4's cheap half, and not unmeasured in the family.** | **~+0.7%** if it repeats ck. Not +1.29%. | with P4 | H200, lab4. |
| P13 router + align + `cnt.zero_` | **PARTLY.** Routing is 11 µs at 753 and 51–65 µs at 16K. One less launch is real and small. The align race (load `cnt` then zero it) is a scar; a fusion has to keep the memset outside. | **~+0.2%**, inside noise. | drop | — |
| P14 PDL order of 16K tails | **ALREADY-TRIED in spirit.** 227 µs of overlap at ft-ctx0 is sum−busy, correctly copied. Persistent megakernel was −2 µs. Side-stream dequant was neutral. | **0** | drop | — |

### Long shots

| id | verdict | why |
|---|---|---|
| L1 | **DROP, RULE-RISK.** P2 taken to −60%. Same refuted exp, same fp16 overflow. | |
| L2 | **DROP as a separate bet.** ckw2's TMA multicast-style ring was slower (R10-4). Weight bytes are not the 16K MoE bound. If P1 is built, multicast is a knob inside it, not a project. | |
| L3 | **DROP.** They flag it. Persistent megakernel −2 µs. Confirmed. | |
| L4 | **Do not schedule.** Split-K on the 753 MoE adds a reduction. lab4's PR1/PR2 answer "is the load path the bound?" for free. ck's memory-only probe (R10-1 PR1) was already 154 µs vs full ck 238 µs, so the ring is not idle. | |
| L5 | **DROP, RULE-RISK.** fp8 dense GEMMs. They flag it. TASK.md: BF16 where SGLang keeps BF16. Confirmed invalid. | |
| L6 | **DROP.** A dequantized bank resident in L2. Cold L2 is the timing rule, and ~0.8 GB does not fit a ~50 MB L2. Confirmed invalid. | |
| L7 | **DROP.** Router on a side stream. Neutral in R4 L1, and the router reads the post-attention residual. Confirmed. | |
| L8 | **DROP.** 42 µs gather. Their own +0.005% used the wrong score; on the real score it is smaller. | |
| L9 | **DROP.** `num_splits` already swept. DSMEM merge is an attention-decode item (XA3), not a prefill check. | |
| L10 | **DROP.** hdim 64 is already FA3's special case. | |

### Do-not-repropose table

Spot-checked against NOTES. The killed-idea table (rc, deqside, ckw2, `.L2::cache_hint`, pre-gather, BK-512 grid dequant, boundary streaming hints, own dense GEMM, persistent megakernel) matches the round writeups. Two additions the table should have had: **ck KPS2 already measured, small; ck minb2 already measured, slower; packed f16x2 exp already refuted on sm_90a.**

## Ranked shortlist

1. **Fused NVFP4 W4A16 for the buckets that still dequant** (t4 hot experts and 16K), decode in registers, no BF16 weight stored. 753 stays on ckw. First H200 question: can that kernel match quack's in-situ TF while deleting the two `_dequant_p_kernel` launches? Floor if yes and the GEMM does not slow down: **+5.7%**. Stretch if t4/16K MoE also drops ~25–30%: **~+9%**. Not +16%, and not a 753 occupancy project.
2. **Run `problems/prefill_layer/r10/cand_r10_lab4.py` on the H200 session**, unchanged. It is smoke-tested and unlaunched. Read KPS2 and MINB2 against F4's 753 pair, and read PR1/PR2. Expect about **+0.7%** if KPS2 repeats the ck result, and a loss if MINB2 repeats the ck minb2 spill. Build a v2 only if in-layer 1×753 wins on the paired seeds by the note's own ≥5% rule. Do not spend an `okc check` on a lab the dev box can run.
3. **One boundary epilogue, not both.** Take `f` from `_wsum` so boundary-2 loses a write and a read (−4 B/elt). H200 micro at T=16384 first. rc stays dead. Worth doing only if the micro is ≥25% of the pair; the geomean if the full 24→16 B story worked is ~+2%.
4. **t1-full qkv splitK only**, if the box is already up. 77 µs vs a 29 µs floor, **+0.4%** if it hits the floor. Skip the general "−8% dense" sweep.

P3's rectangular grouping is a property of item 1, not a fifth project. If item 1 is not started, the only P3 action is the one quack TF print at the real ft-ctx0 histogram, and a result near 700 TF retires P3.

## Dropped, and why

- **P2, L1.** Packed f16x2 exp is two scalar MUFU ops on sm_90a. The logit bound is 43.8, not 34; the saturated product they wrote is 8.8×10⁶. fp16 exp overflows at 11. No-max fp32 drops scores ~16 nats down. Rule-risk and zero throughput.
- **P7.** Streams already serialize at the SM (~70 µs of overlap in the whole layer). Another K1/K2 pipeline does not create a second SM.
- **P9.** Authors' own body: ~+0.1% without P5. The +1.12% header is P5 counted twice.
- **P10.** `num_splits` and `pack_gqa` were swept; `fa3c` is already per shape.
- **P11.** The kernel being fused is smaller than the cut they priced, and the paged tail is a known NaN trap.
- **P13.** ~+0.2%, inside one run's CI.
- **P14.** The 227 µs gap is real and the history of chasing it (megakernel, side stream, L2 prefetch) is flat.
- **P8 as a check.** +0.7% at best, atomics, invisible under router noise. A micro is optional and is not on the shortlist.
- **P6's general sweep.** Dense is at 740–790 TF. Only the splitK qkv survives, as shortlist item 4.
- **P4's −40% / +5.75% story, and P12's +1.29%.** The ancestor of this lever was measured. Keep the lab4 run; drop the gain.
- **L2, L3, L5, L6, L7, L8, L9, L10.** Refuted, illegal, or smaller than the noise. L4 is answered by lab4's probes, not by a new kernel.
- **The 8-shape sensitivity model**, and every stack in §3 of the idea note (A through S6). Those geomeans are `exp(mean(ln(sglang/t)))` over eight shapes. Recompute any keep against the three load ratios before it is scheduled. The coincidence that both formulas give 1.465 on today's vector does not survive the cuts in that note (P2 −35% attention is +7.3% there and **+4.3%** here; P4 −40% at 753 is +5.75% there and **+8.3%** here).
