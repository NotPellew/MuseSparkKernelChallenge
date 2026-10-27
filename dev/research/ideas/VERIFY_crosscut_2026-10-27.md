# VERIFY crosscut 2026-10-27

Adversarial check of `dev/research/ideas/IDEAS_crosscut_2026-10-27.md` (19 ideas XA1–XF2, plus §5 FW1–FW5 and §6). Read-only except this file. No GPU, no `okc`, no ssh. Board rows used: `h200/BOARD.json` and the 14:56 UTC problem-board dumps (`bf16` 1.3665, attention 2.1278, MoE 1.9300, decode 1.7944, prefill 1.4652). `problems/moe_w4a16/NOTES.md` was being appended by the in-flight r20 work while this was written, so MoE line numbers below are quoted by the sentence and the job id; they drifted by about a dozen lines during the review.

Default used throughout: a gain that is a plan, a pipe percentage from one kernel, or a profile row that includes a PDL wait is not a measured board delta.

---

## How the overall board actually moves

`TASK.md` and `dev/research/CATCHUP_2026-10-26.md` say the overall board ranks "how much your best runs together would speed up one decode step," over the four decode-step problems. The survey turns that into **+4% on one problem ≈ +1% overall**, and every "overall Δ" column is `(own-board geomean gain) / 4`, or `(a + b) / 4` when an item is claimed to pay on two boards.

The live overall list (session fetch; `pjmullin3` rank 1, 1323 teams) does not work that way.

- For every team that has a `muse_decode_layer` row, overall rank equals decode-layer rank for ranks 1 through 176. Spearman of decode-step microseconds against overall rank is 1.0 on that prefix. The first team with no decode row is `ymiled` at overall 177 (`solved` 3); after that insertion, later decode teams sit one place lower.
- `caoshiyi` has `solved` 2 and is overall 7, which is also decode rank 7 (10022 µs, 2.257×). The other two boards do not place that team.
- A four-way geomean of the four speedups does not order the board. `colinlikescode` (overall 2) has four-way geomean 2.342 against `pjmullin3`'s 2.336, and a worse decode time (9505 µs vs 9431 µs). 963 of 4465 pairs in the top 100 have the worse-ranked team holding the higher four-way geomean.
- Our own history matches: after `50a62b8b7d9f427b`, decode rank 166 and overall rank 166 (`NOTES.md` 12:18 UTC). A MoE-only submit does not show up in that ordering. The 10-26 note that overall moved while decode still ran the r17 MoE kernels says "field moving" in the same sentence.

**Carry rule used below.** A change to the standalone MoE, attention, or bf16 submission moves that problem's board and leaves overall where it is. Overall moves only when the decode-layer submission's load-weighted time moves, and it moves by that decode geomean change, once. "Pays on both boards, divide by four" double-counts the MoE file and then throws away three quarters of the only number that ranks.

Decode score, recomputed from the 12 scored medians in `problems/decode_layer/profiles/cand_o10k_cz_frozen.50a62b8b7d9f427b.txt` with the 46:16 sliding:full weights and a geomean over the 6 loads: **1.79439**, matching the judge's 1.7943958. The per-microsecond weights in `IDEAS_decode` §0.2 were used only as a cross-check; the percentages below recompute the geomean.

---

## (a) "MoE is the whole board" — PARTLY, and the +10% is the wrong formula

Profile `cand_o10k_cz_frozen.50a62b8b7d9f427b`. Every profile says the rows include PDL wait, so the row sum is larger than GPU busy, and GPU busy is not the scored median.

| shape | scored µs | MoE rows µs | rows µs | GPU busy | MoE/scored | MoE/rows | proportional / scored | all-overlap-in-MoE / scored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| d16 sliding | 143.67 | 112.8 | 193.2 | 169.1 | **78.5%** | 58% | 69% | 62% |
| d16 full | 229.88 | 90.0 | 256.3 | 235.2 | **39.2%** | 35% | 36% | 30% |
| d32 sliding | 170.90 | 132.5 | 229.6 | 185.5 | **77.5%** | 58% | 63% | 52% |
| d32 full | 343.42 | 144.1 | 421.5 | 364.9 | **42.0%** | 34% | 36% | 25% |

"Proportional" gives the MoE rows the same share of the overlap as of the row sum (`moe × busy / rows`), then divides by the scored median. "All-overlap-in-MoE" subtracts the entire overlap from the MoE rows first. The true exclusive share sits between those two; the profile cannot split it more tightly. Hidden tail rows (`… N more`) are the small kernels; the `moe::` rows are in the listed head.

What the survey says, and what the file shows:

- "132.5 of 170.9 µs (78%)" at T32/sliding is the arithmetic 132.5/170.90 = 77.5%. The numerator is a PDL-inflated row sum and the denominator is the scored median. `IDEAS_decode` §0.3 prints **58%** for the same shape, which is 132.5/229.6. Both documents are using a real ratio. They are not the same ratio.
- "at T16/full ≈ 79%" is the T16/**sliding** figure. T16/full MoE rows are 90.0/229.88 = **39%** of scored. Attention `c1::dec_kernel` on that shape is 95.9 µs.
- "44% attention at T32/full" is 187.9/421.5, the row share. The same kernel is 187.9/343.42 = **55%** of the scored median. The survey's MoE percentage and its attention percentage use different denominators.
- Across all 12 shapes the MoE rows are a large piece of the geomean (verify-sliding is 71–91% of scored on the inflated ratio, and the 46-weight on sliding makes that matter). The slogan "MoE dominates the decode step" survives. The slogan "78–79% at T16/T32" does not: it is two sliding shapes, one denominator, and it ignores the full layer where attention is the large row.

**What one MoE speedup is worth, after it is inside the decode candidate.** Take the plan the survey cites, "all shapes at 3.7 TB/s = 2.518×" (`NOTES.md`, Design r9 roofline; currently near L891, it was L879 when this review started). That is 2.518/1.930 = **1.305×** on the MoE call, and it was written as equal to the then-leader. It is not a measurement. Applying 1.305× only to the MoE-kernel portion of each decode shape, and leaving every other kernel alone:

| fraction used | decode geomean change | which is the overall change |
|---|---:|---:|
| MoE rows / scored (survey's denominator) | +19.9% | same |
| proportional exclusive | **+16.9%** | same |
| row share (IDEAS_decode's denominator) | +14.9% | same |
| all overlap charged to MoE | +14.6% | same |

The survey's **decode +10–14%, overall +9–11%** is `(+27–32% + +10–14%) / 4`. That expression counts the MoE-board gain and the decode gain as two payments and then divides by four. The standalone MoE board contributes **0** to overall. The decode geomean, if this plan landed inside `cand_o10k` and the 1.305× actually hit the MoE rows, would move overall by about **+15 to +17%**, not +9–11%. r20's checks at 1.927–1.933× versus the 1.930 board have not started that move. Leader on the survey's own table is already 2.620, so 2.518× is no longer "the leader."

A MoE-file edit also does not update the decode row by itself. `NOTES.md` (10-26) records decode still running r17 kernels after the MoE r18 submit. The port is a second submission.

---

## (b) The TMA rate card — PARTLY, and it was measured on the H200

`problems/moe_w4a16/NOTES.md`, r20b check **78ea6fad54d24821** (timed FC 1.933×, which is the 5th sample of the board file, not the microbenchmark). The table and the cost-model sentence are the paragraph after "Streaming microbenchmarks over 512 MB." The survey's "L100–118" is the hypothesis setup and the top of the table. The sentence it quotes is the next paragraph (L127–129 at the start of this review; the "110–130 ns" cost-model line was L128 when rechecked).

Measured on the judge, over a 512 MB buffer, graph replay, median of 7. Local sm_120 on the same kernels was **0.84 TB/s**. The card is an H200 number.

| claim in the survey | what the note says |
|---|---|
| 110–130 ns per TMA warp-instruction | yes, the cost-model sentence |
| 1 lane × 2 KB = 2.38 TB/s | table: op 2K S32 = **2.38**, S64 = **2.33**. Prose rounds to 2.4. Same row: **2 CTA/SM reaches 4.25**, which the survey drops |
| ≥8 KB or 8 lanes = 4.38–4.41, and "4 independent issuers" | 8 lanes × op 2K = **4.40**. op 8K = **4.37–4.38**, op 32K = **4.38–4.41**. op 4K is only 4.14–4.33. The prose says "**2** independent issuers or 8 lanes = 4.3–4.4," not 4 issuers |
| LDG 4.31–4.37, cp.async 4.38–4.41 | matches the table |
| 128 B tensor-map row = 28–51 ns | table: NR 8/32/64 = **50.6 / 30.9 / 28.4 ns** per row per SM. Prose says ~30 ns |

The useful consequence is in the note, and it is the part worth keeping: wsk v1 issued about 4 TMA warp-instructions per stage and landed at 2.78 TB/s (P6) and 1.6 TB/s (P2). A stage made of several 2 KB copies does not get to 4.4 TB/s by adding ring depth. r20b refuted "TMA is capped," which the survey states correctly. "4 independent issuers" and "4.38–4.41 for anything ≥8 KB" are looser than the table.

---

## (c) Attention: shared barrier is real; the 61–74% and the ping-pong gain are not

**Shared barrier.** `problems/attention_decode/cand_r11_frozen_b.py` lays the stage barriers out once: `landed[ST], full[ST], empty[ST], qfull, qempty[2]` (the `BOFF` line, currently 5854). Both consumer warpgroups wait on that `full[s]`. The header comment in the R11 budget (`NOTES.md` L106–108) says the same thing: both consumer WGs run the same phase on the same full barrier. That part of XA1 is verified.

**XWG is already in that file, and it already lost on the shapes XA1 cares about.** `VAR & 16384` reorders the two warpgroups' phases (comment at the `XWG` line, currently 4822–4825): WG0 does issue → QK → V^T → wait → softmax → PV, WG1 does QK → wait → softmax → issue → V^T → PV. That is a phase offset on the shared barrier, not a second ring. The frozen WV9 configs leave the bit at 0. On WV8 the same idea was measured and closed: full v16/v32 stayed on FA3 h128 because WV8 was +5..7% / +9..11% on every seed (`NOTES.md` around the R8-4 / R8-6 results, including check `b04798743e354161`). The note's own next step is "an FA3-style producer/consumer rework." XA1 is that rework. It is not "untried" in the sense the ranking uses, and it is not a measured +5–7%.

**61% and 74%.** RENTAL §4 and the R11 budget are one ncu of `wv9_kernel<128,4,2,1,32>` at full v16: kernel **113.6 µs**, pipes XU 43, ALU 48, FMA 23, LSU 19, tensor ~21, issue 57, MUFU stalls 29% of samples. 327 MB / 113.6 µs = 2.88 TB/s = 60% of the repo's 4.8 TB/s floor. The survey says 61%. That is this kernel, not "the full shapes."

The board times in `cand_r11_frozen_b.6a40ca411b9549c4.txt` are full d16 **94.40**, full d32 **184.77**, full v16 **106.46**, full v32 **194.97**. The survey's "655 MB / 184.8 µs = 74%" uses 184.8, which is decode-32 full (184.77), and then labels it v32. Verify-32 full is 194.97 µs. 655e6/194.97e-6 = 3.36 TB/s = 70% of 4.8, if 655 MB is the right byte count (not re-derived here). The pipe percentages are not repeated for d16/d32/v32.

**ptxas hoists `wgmma.wait_group 0`.** That is the note's reading of SASS 1348, not a dump repeated in this review. DR/LZ/LZW at 2–3% slower and double-buffered P slower are in the same note, the paragraph "Measured and rejected" (L77–79), with the ratio table at L157–165. Those two rejections are real and are not XA1.

---

## (d) Packed `f16x2` exp — the refutation is right; the wording "no packed MUFU" is slightly loose; the sentence is not in the crosscut file

`IDEAS_crosscut_2026-10-27.md` does not contain `f16x2`, `ex2.approx`, or "packed MUFU." The claim the brief asks about is in `problems/attention_decode/NOTES.md` L114–115, in `dev/research/attention_opus.md`, and in `BACKLOG_2026-10-27.md` ("do not repeat"). `IDEAS_prefill` P2 proposes exactly the instruction the note already lowered. `VERIFY_prefill_2026-10-27.md` and `SECOND_prefill` already dropped P2 for this reason plus a wrong logit bound (43.8, so fp16 overflows).

Re-lowered here with `/usr/local/cuda-13.4/bin/nvcc` 13.4.92, `/tmp/ex2_probe.cu`, `-cubin -O3` for sm_90a, sm_100a, and sm_120a, then `cuobjdump -sass`. PTX for sm_90a keeps `ex2.approx.f16x2` and `ex2.approx.ftz.bf16x2`. SASS on all three arches is the same:

- `ex2.approx.f16x2` → `MUFU.EX2.F16` on the low half, `MUFU.EX2.F16` on `R.H1`, then `PRMT …, 0x5410`
- `ex2.approx.ftz.bf16x2` → two `MUFU.EX2.BF16` plus the same `PRMT`
- scalar `ex2.approx.ftz.f32` → one `MUFU.EX2`

So the PTX opcode exists, and it does not issue one MUFU for two exponentials. "sm_90a has no packed MUFU" is the right conclusion about the machine. It is the wrong conclusion about the assembler input. P2's "2 exps per MUFU issue" half is dead on the judge's architecture and on sm_120 as well. Whether `MUFU.EX2.F16` has a different issue rate from `MUFU.EX2` was not measured; the instruction count is 2, not 1. The no-running-max half of P2 is a different idea, and attention already measured lazy max 2–3% slower on the decode kernel. That result does not automatically transfer to FA3 prefill, but P2 as written is already dropped by both prefill verifiers.

---

## (e) decode_layer "no independent lever" — the chain-tax sentence is true; the conclusion is not

`problems/decode_layer/NOTES.md` L741–748, LAB-CT, one shape (d1s weight chain), graph replay, cold L2: plain 91.17, PDL 88.24, PDL+32 KB **80.98**, 64 KB 83.06, megakernel 82.98, sum of isolated stages **84.00**. Isolated: qkv 19.09, attn 2.46, o 7.33, pooler 21.94, w13×2 16.37, w2×2 11.28, unpooler 5.54. `fuse_boundary` is worse everywhere, T1 +17 µs, T32 +46 µs (L1021). RENTAL §8's "chain pays about 7.5 µs; PDL saves 1.5 µs" is a coarser retelling (the note's tax is 7.17 and PDL saves 2.93; the 32 KB pre-stage saves another 7.26). The survey quotes the note, which is the right source. These are one shape, not the board.

`IDEAS_decode` §0.4 uses those same microseconds:

| stage | µs | MB | TB/s |
|---|---:|---:|---:|
| qkv | 19.09 | 37.75 | 1.98 |
| o | 7.33 | 16.78 | 2.29 |
| pooler | 21.94 | 67.11 | 3.06 |
| unpooler | 5.54 | 8.39 | 1.51 |
| MoE W13 ×2 | 16.37 | 75.50 | 4.61 |
| MoE W2 ×2 | 11.28 | 37.74 | 3.35 |

The rates match the bytes as printed. The bytes were not re-derived from tensor shapes in this review. Sum of the four projection stages is 53.9 µs, which is 66% of scored d1s (82.07). O9-3 (same NOTES file, the TUNE12 paragraph) concluded "T≤8 projections are DRAM-bound (pool stage 22.4 µs ≈ 3.4 TB/s with the router)" and dropped router-into-pooler fusion because LAB12 showed a fused launch still streams the bytes (≤ ~0.5 µs) and pooler PDL loses (T1 +4 to +6, T32 +8). `IDEAS_decode` I1 says that 3.4 TB/s mixed the router into the pooler, and the per-stage rates above were never turned into a D-sweep. Both statements can be true: the launch/fusion round is finished, and the projection kernels at T=1 are still at 1.5–3.1 TB/s against a MoE stream that already hits 4.61 and a floor the decode note solves at 4.17 TB/s.

XC1's "anything that only reshuffles launches is fighting for ≤1 µs" is the right description of fusion. XC1's "no independent lever left" equates that with "the kernels are at the roof." At d1s the projections are the majority of the scored time. At T16/T32 sliding the MoE rows are the majority. The two idea files are talking about different shapes, and the evidence supports both the retired chain tax and the projection gap.

The m=128/256 cuBLAS gap is a third object. Survey M5 (qkv 128 at 16.17 µs vs floor 8.42, pooler 23.82 vs 14.64, RENTAL "2.0–2.7 TB/s") agrees with `IDEAS_decode` I2 (v32s `nvjet` rows 128 µs / 188.7 MB = 1.47 TB/s) and with `IDEAS_bf16` I3. That work is already assigned (backlog B2/B3, lab check `9085c5444b1a463d`, `dev/r12`). O9-5 and O9-6 never ran the cuBLASLt sweep (nvcc crash / link). Three earlier attempts to beat `F.linear` at those shapes were not adopted.

---

## (f) Free wins and the L2 verdict

| id | survey | check |
|---|---|---|
| FW1 `__grid_constant__` | "0 uses"; XE2 says none of the three appears anywhere in `problems/` or `dev/` | **Wrong as a repo claim.** 56 files under the repo, 20 under `problems/`, including `dev/r5/cand_r5*.py`, `dev/r10` `zg_kernel`, and prefill r10. The frozen attention file `cand_r11_frozen_b.py` really does pass `Params` by value with **zero** `__grid_constant__` (13 `__global__` kernels). A narrow experiment on those structs is untried. The expected 0–0.5 µs is not measured. |
| FW2 carveout | 0 uses | **Stands.** `cudaFuncAttributePreferredSharedMemoryCarveout` has no code use outside the idea file. "carveout" elsewhere is prose or a different torch API. Gain is speculative. |
| FW3 cluster scheduling policy | 0 uses | **Stands.** `ClusterSchedulingPolicyPreference` has no code use. Gain is speculative. The "default LoadBalancing packs clusters onto the same GPCs" mechanism was not checked against a CUDA doc in this review. |
| FW4 one-wave audit | "used (580 files)" | The symbol `cudaOccupancyMaxActiveClusters` is in **467** files. Direction (used, not asserted per bucket) is fair. "LOADONLY 2.8 TB/s ran 2 waves" is in the attention R9 design paragraph (NOTES L405). |
| FW5 `try_wait` → `test_wait` + sleep | spin form is what we ship | Not re-audited instruction by instruction. The 60 ns figure is Hazy's, not ours. |
| L2 in-call `createpolicy` | shipped in the three streaming kernels; `evict_last` in two of them | **Verified.** `cand_r19_fc.py` has `evict_first`, `evict_last`, and `evict_normal`. `cand_o10k_cz_frozen.py` has the same family plus Triton's `eviction_policy="evict_first"`. `dev/r11/cand_r11_b.py` has `evict_first` and `evict_normal`. |
| Cross-call `cudaLimitPersistingL2CacheSize` | illegitimate | **No code use** anywhere outside the idea file. Matches TASK.md's cold-L2 flush and `attention_opus.md`'s rejection of a window that is meant to survive it. The survey's split (in-call policy legitimate and already shipped; cross-call persistence illegitimate) is right. |

Do not schedule FW1–FW3 as free. FW1's repo-wide absence is false, and the other two are unmeasured one-liners.

---

## (g) Marlin / NVFP4 exactness — right for signed int4×scale, wrong as a fact about 4-bit storage

E2M1 finite magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6} = {0, 1, 2, 3, 4, 6, 8, 12} in half-units. Any uniform scale `s` with integer codes produces an arithmetic progression. The ratio of the largest magnitude to the smallest nonzero magnitude is 12, so the code set has to contain two positive codes whose ratio is 12. Signed int4's positive range stops at 7, and 7 < 12, so no scale works. Unsigned nibble 0..15 does work: code 12 × scale 0.5 is magnitude 6, and the other seven magnitudes fall on codes {0, 1, 2, 3, 4, 6, 8, 12}.

The survey's "12 > 7 ⇒ no int4 code × scale reproduces it" is the right reason to refuse a stock Marlin signed-int4 dequant as an exact NVFP4 path. It is not a property of 4-bit storage. The repo already decodes the E2M1 nibble (prefill `ckw`, the MoE dequant). Requantizing NVFP4 to int4 inside the kernel would miss magnitudes and is a precision **RULE-RISK**. The Marlin dequant source line was not opened; the argument above is the set arithmetic, which does not depend on that line.

---

## Per-idea verdicts

Corrected gains are decode-geomean changes where the kernel has to be ported to count, and 0 overall when it stays in a standalone file. "Plan" means the survey's number was never a measurement.

### XA1 — per-warpgroup stage ring (FA3 ping-pong) — PARTLY

Shared `full[ST]`/`empty[ST]` verified. Issue-bound 61% DRAM verified for one WV9 full-v16 kernel at 113.6 µs, not for the six full shapes. The 74% / 184.8 µs figure is decode-32 full, mislabeled as v32. XWG phase-reorder already lost on v16/v32 (NOTES R8-4, R8-6). A second per-WG ring was not built.

- Corrected gain: unmeasured. A 10% cut of the full-layer attention rows, if it survived the port into decode, is on the order of **+1% decode** (sensitivities × 10% of those profile rows). That is the overall move. It is not +1.3–1.8% from a four-way divisor, and it is not in hand.
- Priority: P2. Do not rank it second in the file.
- Venue: H200 dev session (wgmma). Local sm_120 can check the barrier protocol only.
- Owner: Opus attention, and only after the small-batch work. `VERIFY_attention` already proposed dropping the large attention items; this one was not in that drop list by name. Do not start a second attention agent.

Rules: every key, FP8 KV, E4M3 queries, all inside the call. The survey's rules line is fine.

### XA2 — loader address-math diet — PARTLY, and already cut by VERIFY_attention

The 522 instructions and ~490 address-math ops are the R11 note's count for one kernel, not re-dumped here. `LD` (32-bit loader offsets) is already shipped; the note credits TR (transposer hoisting) with +6–7% alone, which is evidence the pattern can pay and also evidence the consumer side was the one that paid. `VERIFY_attention` kept "idea 2, loader SASS count only" at **≤ +0.6% attention, P3**.

- Corrected gain: ≤ +0.6% attention, and overall only after a decode port, so well under 0.5% decode. The survey's +2–4% attention is the optimistic reading of "4× fewer instructions captures the issue half of a 9–12% loader ceiling."
- Priority: P3.
- Venue: H200 for the page-table geometry; local sm_120 for bit-identical addresses.
- Owner: Opus attention. Not a new item.

### XA3 — in-cluster split-KV merge — ALREADY-TRIED as a backlog assignment

Backlog A2, owner Opus attention. The survey says so. XQA last-arriver "slower" is the parenthetical in attention NOTES L405 ("XQA last-arriver merge (MoE/bf16 measured slower)"), inside the R9 design paragraph, not a dedicated attention A/B at that line. The cluster-scoped variant (≤8 CTAs) was not the thing that was measured. `VERIFY_attention` kept a narrower split-count item (idea 4) at +0.4–0.9% attention.

- Corrected gain: do not add the survey's +2–3%. The surviving piece is the attention verifier's +0.4–0.9% attention.
- Priority: P2 only as the item Opus attention already has.
- Venue: `okc check`, then H200 if the cluster path needs timing.
- Owner: Opus attention.

### XB1 — ≥8 KB bulk copy + wgmma consumer (r20, every shape) — PARTLY

The rate card is real (section b). The failure mode of the earlier rings (several small TMA ops per stage) matches the note's own diagnosis of wsk v1. "All shapes at 3.7 TB/s = 2.518×" is the r9 roofline plan, equal to that day's leader, not a scored result. r20 checks 1.927–1.933× are no regression against 1.930. `DESIGN_r20.md` is the warp-specialized wsk engine for buckets 8–128, base `cand_r19_fc.py`, and it is in flight. Its own plan is ~2.59× at 4.0 TB/s plus 5 µs.

- Corrected gain: **0 measured.** If a 1.305× MoE-call improvement landed on the MoE rows inside the decode candidate, decode geomean (and therefore overall) moves about **+15 to +17%** (section a). The MoE board would move by ~+30% and that board move is worth 0 overall until the port. The survey's +9–11% overall is the double-counted formula.
- Priority: **P1 as continuation of the existing r20 work.** Not a new track, and not "geometry only, then declare +10%."
- Venue: H200 dev session (r20d is already the next check in the note), then an `okc check`, then a decode-layer port before it can rank.
- Owner: Opus MoE. Do not assign a second owner.

Rules: NVFP4 stays in memory, dequant inside the kernel. Fine, as long as the repack is the lossless permutation the note already uses and not a wider copy.

### XB2 — fold combine into K2 — ALREADY-TRIED, retest already assigned

`cand_r19_fc.py` has `FEATURES = {…, 'FUSE': 0}` and the fused tail behind `MOE_FUSE && a.fuse`. Presubmit notes r4/r6 say the same. The earlier loss (ring-load stalls before mkw) is why backlog M1 scopes the retest to bs ≥ 256, low priority, Opus MoE. Decode's copy is backlog D1, and `IDEAS_decode` I4 reprices that tail at about **0.27%** decode, not the survey's +1.9%.

- Corrected gain: the decode verifier's ~0.27% if the retest wins, once, on the decode submission. Not +0.85% overall.
- Priority: P3. Leave it where it is.
- Venue: `okc check` on the MoE file first; decode only if that wins.
- Owner: Opus MoE (M1). Decode round only picks up D1 after that.

### XB3 — bs256/128 occupancy (221 regs, 12%, 46% DRAM) — PARTLY

RENTAL §4 states those three numbers for the bs256 dequant-once K1. `IDEAS_moe` I1 is the same bucket (K1 188.2 µs at 1.83 TB/s in that file's table) and proposes 2 CTA/SM. The survey's "188.2 → ~130 µs" is a proportion of DRAM headroom, not a measured kernel. Occupancy was already known to be worth something: the m1 control in the MoE notes costs on the order of 9% when forced to 1 CTA/SM, and dequant-once was adopted because it won on the full call anyway.

- Corrected gain: unknown. Do not book +3.6% MoE or +0.9% overall. A win here moves overall only through the decode port, and at T=256 the decode profile's projections are cuBLAS (`nvjet`), so the MoE share of v32s is large (MoE rows 351 µs on a 454 µs scored shape) but the 221-reg kernel is the MoE file's K1, which decode may or may not still be running.
- Priority: P2, behind r20, because r20's consumer is the occupancy redesign.
- Venue: H200 ncu, then `okc check`.
- Owner: Opus MoE. Overlaps `IDEAS_moe` I1. Do not fork it.

### XB4 — K2 stage bytes (3.0 vs 3.78 TB/s) — PARTLY, and it is r20's K2, not a new sweep

bs32 K1 78.3 µs and K2 49.3 µs match `IDEAS_moe`'s profile table. That file computes K1 at **3.85 TB/s** and K2 at **3.06 TB/s**. The survey's 296 MB / 78.3 µs = 3.78 and 148 MB / 49.3 µs = 3.00 are the same times with a slightly smaller byte count. The rate-card moral (K2's tile is half of K1's, so it falls off the 2 KB cliff) follows from section b if K2's copy is actually a 2 KB TMA op. That last fact was not re-derived from the K2 template in this review. Stream-K on K2 is already measured: the 0.96–0.98 busy / no faster, and pure stream-K 5–17% slower, sentence is MoE NOTES around the r12 hybrid paragraph (L1198 when first read; the survey's "L1176–1181" is the earlier xs3 check, which is a different negative result).

- Corrected gain: do not add +2.5–3.5% on top of XB1. It is one row of the r20 geometry sweep.
- Priority: P1 only as part of XB1.
- Venue: H200, inside the r20d K2-alone arm the note already lists.
- Owner: Opus MoE.

### XB5 — Marlin in registers for m<64 — PARTLY, and a RULE-RISK if it means int4

Register dequant of the real E2M1 nibble already exists (`ckw`, and the MoE dequant). The open "where per bucket" question is XB3's occupancy trade, not a reason to import Marlin. Section g: stock int4×scale cannot hit E2M1; an unsigned nibble can, and we already do.

- Corrected gain: 0 as a new path. Count any occupancy win under XB3.
- Priority: drop as a Marlin port.
- Venue: do not spend a check.
- Owner: none. If someone requantizes NVFP4 to int4, that is a precision violation, not an experiment.

### XC1 — "no independent decode lever; boundary warp only if O3 shows gaps" — PARTLY, and the headline is wrong

Chain tax and `fuse_boundary` verified (section e). The boundary kernels are 2–10 µs and the folded version lost. A dedicated warp overlapping the GEMM prologue is a new mechanism on top of a design that lost; the survey's own gate (do not start until the nsys timeline shows a gap) is the right gate, and the expected +1–2% is the survey's ceiling, not a measurement.

The sentence "there is no independent lever left" is the part that fails. `IDEAS_decode` I1 (projection D-sweep, then split-K, then a TMA ring on `lsk`) is the lever the chain-tax result does not touch. I1's own number is **+5% decode (range +2 to +9)** if the 1.5–3.1 TB/s rates are real. Those bytes were not re-derived here, so the +5% stays the decode list's estimate, not a confirmation. It is still a better-supported claim than "nothing left."

- Corrected gain: boundary warp **≤ +1–2% and probably ~0** given `fuse_boundary`. Projection D-sweep: the decode file's +2 to +9%, and that percentage is the overall move, because it lives in the decode candidate already.
- Priority: drop the boundary warp (P3 at most, after O3). The projection sweep is **P1 on the decode list**, not on this one.
- Venue: H200 dev session (`LAB-D` in `IDEAS_decode`). Local sm_120 for correctness of a new `lsk` variant only.
- Owner: decode round. Not the MoE agent, and not a restatement of XC1.

Backlog D2 ("router fused into pooler, never built, a few %") conflicts with O9-3, which dropped that fusion at ≤ ~0.5 µs. `IDEAS_decode` I9 agrees with the drop. Do not revive D2 from this file.

### XC2 — dynamic-dispatch megakernel — WRONG as a near-term bet

Static megakernel 82.98 vs PDL+32 KB 80.98 is a measured loss of 2.0 µs on the one chain that was built. A dynamic dispatcher might remove idle-phase cost. It has not been built, the literature does not measure our chain, and the survey's +2–3% decode assumes the 2 µs was the idle and that smem paging adds the pre-stage's 7 µs again. The pre-stage is already in the 80.98 number.

- Corrected gain: unmeasured, and the base rate is a loss. Not +0.5–0.75% overall.
- Priority: drop.
- Venue: do not schedule.
- Owner: none.

Rules line (PDL reads only after `griddepcontrol.wait`) is the right constraint. A dynamic dispatcher makes it easier to get wrong, which the survey understates by saying the constraint gets easier.

### XD1 — weight-stationary TMA ring at m=128/256 — PARTLY, already owned

M5's 2.0–2.7 TB/s is RENTAL §5. The shape times 16.17 / 23.82 / floors 8.42 / 14.64 match the survey and the bf16 profile (`cand_r11_b.22ea3f25cceb483b.txt` prints pooler verify-16 m=128 at 23.82 µs). Pooler is 23.82/73.91 = 32% of the verify-16 load (`IDEAS_bf16` §0), which the survey states. W4 "never built" was not re-read past the survey's citation of `dev/tough` NOTES L72. The neighbouring losses (lzx, zg, wstream) are the survey's citations; the zg multicast-filtered claim was not re-opened.

This is `IDEAS_bf16` I3 and the m=128/256 half of `IDEAS_decode` I2. Grok bf16 is on it (`dev/r12`, B2/B3, check `9085c5444b1a463d`). A bf16-board win is 0 overall until the same kernel is selected inside decode at T=128/256.

- Corrected gain: do not book +0.9% overall. The decode-side estimate is I2's **+1.5% decode (range +0.6 to +2.5)** if the 1.47 TB/s reading of the `nvjet` rows is real.
- Priority: P2, as the assigned bf16 agent's work. Not a second design.
- Venue: H200. sm_120 has no wgmma cluster multicast.
- Owner: Grok bf16. Decode round only if the bf16 result beats cuBLAS and is then wired into the layer.

### XD2 — time the in-image BF16 GEMMs — PARTLY

"Never measured at these shapes" matches the MoE research notes, which rejected the image for FP4/W4, not for dense BF16. DeepGEMM's SM90 BF16 entry points were not imported and timed here. The survey is right that a measurement is cheaper than writing W4. It is also somebody else's current task: the bf16 agent is already sweeping cuBLAS algorithms at m=128/256.

- Corrected gain: 0 until a number exists. Not +0.8% overall at P=0.25.
- Priority: P3, and only if the bf16 agent does not already cover `deep_gemm.bf16_gemm_nt` / `flashinfer.gemm.mm_bf16` in the same session.
- Venue: H200 or `okc check` for timing. Local sm_120 can answer "does it import."
- Owner: Grok bf16. Watch the prepare budget (the decode track already spent ~217 s on a cold ninja compile).

### XD3 — kill `splitKreduce` — ALREADY-TRIED as B2/B3

The 2.8 µs and 3.3 µs figures are the backlog's. B3's note says the precision-checked `lt` line **is** the installed split-K algorithm, and the no-reduce sibling is what check `9085c5444b1a463d` is testing. The survey's "route to the existing non-split-K `lt` variant (already compiled)" is the claim B3 corrects.

Stream-K's MoE result (L1198 region, not L1176) does not transfer, which the survey says. Agreed.

- Corrected gain: the backlog's +0.6% and +0.5% bf16 if the sibling wins. 0 overall until decode's T=128/256 plan uses it (that is I2, not a second +0.3% overall).
- Priority: P2 inside the assigned check. Not a new item.
- Venue: the check already in flight.
- Owner: Grok bf16.

### XE1 — instruction-cache diet — PARTLY

The "+2 µs at 32 KB, +31 µs at 128 KB" sentence is the orchestrator research note inside MoE NOTES (currently L922; the survey's L889 is the r9 design paragraph, which does not contain it). It is a lab quote about code size, not a cold-versus-codewarm delta on our SL kernel. Attention NOTES L47–60 predicts cold − codewarm ≥ 1.0 µs at sd1 and fd1 and says SL is above the 32 KB that cost ~+2 µs (RESULTS `ca88fb48`). `ver_kernel` 124–125 KB is the research note at attention NOTES L701. No compact kernel has been built, which the survey says.

- Corrected gain: the hypothesis is about 1 µs on the small attention shapes. That is a fraction of a percent of decode after a port, not +0.5–0.9% overall from adding an attention percentage to a MoE percentage and dividing by four.
- Priority: P3. Measure cold vs codewarm before writing a second kernel.
- Venue: `okc check` (the harness already has cold / codewarm / warm).
- Owner: Opus attention if it is still the R12-2 plan. Do not give the MoE 75 KB split to a new owner while r20 is changing that kernel.

### XE2 — the free-win bundle — WRONG as stated

Section f. `__grid_constant__` is all over `problems/` and `dev/`. Carveout and the cluster policy are absent, and their gains are guesses. Batching three changes into one check makes a ±1% A/B unattributable, which is the opposite of the survey's reason for doing it.

- Corrected gain: ~0 until measured. A narrow `__grid_constant__` on the five frozen attention `Params` structs is the only untried piece that is actually absent.
- Priority: P3 for that one attribute, on the attention file, after the real attention work. Drop FW2/FW3 from the schedule.
- Venue: local sm_120 compile, then one `okc check` if SASS or the small shapes move.
- Owner: whoever next touches `cand_r11_frozen_b.py`. Not a cross-cutting bundle.

### XE3 — DFloat11 / ZipNN past 12-bit — the survey's own "not recommended" stands

cz7 at 12 bits is shipped and is denser than DFloat11's ~70% of BF16. An 11-bit format on the two small bf16 loads does not close the 20% gap, which is at m≥128. No rule issue if it stays lossless and the same width or narrower. Not worth a judge run.

- Corrected gain: ~0 on the overall board.
- Priority: drop.
- Venue: none.
- Owner: none.

### XE4 — one shared GEMM engine — drop for this round

No board number. Nearby-shape risk (bf16 m=192 at 0.93×, edges at 0.95×) is real (RENTAL §2) and is already answered there by "send untuned m to `F.linear`," which is a smaller change than a CuTe rewrite of four families.

- Priority: drop this week.
- Owner: none.

### XF1 — fused W4A16, no dequant scratch — VERIFIED as a prefill item, 0 overall

Both prefill verifiers kept the fused NVFP4 GEMM for the turn-4 hot experts and 16K, at about **+5.7% prefill** if the quack rate holds, not the idea list's +16%. In-kernel dequant is allowed. A prepare-time BF16 copy of the weights is not, and the survey says so. Prefill is off the overall board.

- Corrected gain: ~+6% prefill, **0 overall**.
- Priority: P2 relative to prefill, after the four decode-step problems.
- Venue: H200, then one `okc check`.
- Owner: prefill round (backlog P1). Not this week if the H200 slot is short.

### XF2 — prefill boundary at 1.3 TB/s — PARTLY, and the decode precedent lost

`fuse_boundary` lost on decode (T1 +17, T32 +46). Prefill's boundary is a different size, so the loss does not logically kill it, and it also does not support the survey's ~3%. Backlog P2, as verified, is the narrower "one boundary epilogue, take `f` from `_wsum`," at +1–2% prefill, with an H200 micro first. The survey's "keep the fp32 `s1` in bf16" has to stay inside the reference tolerance; that was not re-checked numerically here.

- Corrected gain: the verified +1–2% prefill if the bytes actually disappear. 0 overall.
- Priority: P3, off the board.
- Venue: H200 micro at T=16384 before any check.
- Owner: prefill round.

### FW4, FW5, and the rejected launch-attribute list

FW4's one-wave story is a real historical bug (LOADONLY ran 2 waves). Asserting it is hygiene, not a speedup. FW5 is an unmeasured 60 ns claim. The rejected list (graph priority, memsync domains, `cudaLimitMaxL2FetchGranularity`, `cudaGraphUpload`, clock locks) was not re-derived from the driver docs; nothing in it asks us to do the thing, and the persisting-L2 rejection in §6 is the one that matters. Leave them rejected.

---

## Ranked shortlist

Only items that can move the decode-step time, or that are already in flight and should not be restarted. Gains are decode geomean, which is the overall move.

1. **XB1, continued, not restarted.** Opus MoE, `DESIGN_r20.md`, H200 then `okc check`, then a decode port. Measured gain today: 0 (1.927–1.933× vs 1.930). If the 3.7 TB/s plan hits the MoE rows inside decode, about **+15 to +17%** overall. The MoE-board gain alone is 0 overall. XB4 is a row of this sweep, not a second project.
2. **Decode projection D-sweep (`IDEAS_decode` I1), which XC1 said did not exist.** Decode round, H200 `LAB-D`. The decode file's estimate is **+5% (range +2 to +9)** if qkv/o/pooler/unpooler are really at 1.5–3.1 TB/s. This review confirmed the microseconds and the arithmetic, not the byte counts. It is already inside the decode candidate, so a win counts without a second port.
3. **m=128/256 projections, already assigned.** Grok bf16, `dev/r12`, check `9085c5444b1a463d` (B2/B3). Decode I2's **+1.5% (range +0.6 to +2.5)** is the overall piece, and only after the winning algorithm is selected in the layer. XD1/XD2/XD3 are this item. Do not open W4 in parallel.
4. **XB3 occupancy, only if r20 does not already cut the 221-reg K1.** Opus MoE, H200 ncu. Gain unmeasured. `IDEAS_moe` I1 is the same idea.
5. **XA1 ping-pong, only as a follow-on for the Opus attention agent.** H200. Shared barrier is real; XWG already lost; a 10% cut of the full-layer attention rows is about **+1% decode** after a port, and that 10% is not measured.
6. **XE1 cold-vs-codewarm measurement, not a new kernel.** Opus attention, `okc check`. The prize on the table is ~1 µs on sd1/fd1, not +0.5–0.9% overall.

## Dropped

| id | why |
|---|---|
| XC1 as a finding ("no lever left") | Chain tax is retired; the projection gap is not. The boundary-warp variant lost once as `fuse_boundary` and waits on a timeline that has not been shown. |
| XC2 | Static megakernel already 2 µs slower than PDL+32 KB. Dynamic dispatch is a large rewrite aimed at that 2 µs. |
| XB2 as new work | Code is gated off (`FUSE: 0`), the retest is M1, and the decode verifier repriced it at ~0.27%. |
| XB5 | Stock int4×scale cannot represent E2M1. The exact nibble decoder already exists. An int4 requantize is a precision rule break. |
| XE2 bundle | `__grid_constant__` is not absent. Carveout and cluster policy are unmeasured. Not free, and not ahead of 1–3. |
| XE3 | 12-bit cz7 is already denser than DFloat11. The remaining bits are not where the bf16 gap is. |
| XE4 | No board gain this round. Nearby shapes already have a smaller fix (`F.linear`). |
| XF2 as stated | The decode fold of the same boundary lost by 17–46 µs. The verified prefill remainder is a different, smaller epilogue and is off the overall board. |
| XA2 as a +2–4% item | `VERIFY_attention` already cut it to ≤ +0.6% attention, P3. |
| XA3 as a new +2–3% item | Backlog A2. The surviving slice is the attention verifier's split-count item. |
| The whole "overall Δ = board/4" column | Overall rank is the decode-layer order. Dividing by four, and adding a standalone board to a decode board, mis-orders the file. XB1 ranked first for a reason the arithmetic does not support; it stays first because the mechanism and the owner are real, with a different gain. |

## Contradictions between this list and the per-problem lists

1. **Overall arithmetic vs every per-problem file.** Crosscut §1 says +4% on one problem ≈ +1% overall. The live board says a problem moves overall only by changing the decode-layer geomean. `IDEAS_decode` §0.1–0.2 is the scoring model that matches the judge (1.79440 recomputed). The other four idea files score their own boards, which is correct for those boards and invisible to overall until a port.

2. **XC1 vs `IDEAS_decode` I1.** Crosscut: no independent decode lever, the remaining 30% is the MoE rows. Decode list: the four projection GEMVs run at 1.5–3.1 TB/s, are 53.9 of 82.07 µs at d1s, and a D-sweep is worth about +5%. The chain-tax table supports the retired-launch half. The same microseconds support the bandwidth half. **The evidence agrees with I1 and disagrees with "nothing left."** O9-3's "projections are DRAM-bound at 3.4 TB/s" mixed the router into the pooler and is the sentence I1 is correcting, not a measurement that kills I1.

3. **MoE share, two denominators.** Crosscut: 78% of scored at T32/sliding, and "T16/full ≈ 79%." Decode list §0.3: 58% and 35% for those two shapes, as a share of the profile row sum, and it warns that profile microseconds are inflated 0–28% against the scored medians. T16/full is **39%** of scored (90.0/229.88), so the crosscut's "T16/full ≈ 79%" is simply the wrong shape. At T32/full the crosscut's "44% attention" is the row share of `c1::dec_kernel` (187.9/421.5); over the scored median that kernel is 55%.

4. **XB1's +9–11% overall vs `IDEAS_moe`'s rate table.** `IDEAS_moe` §0 puts a uniform 4.05 TB/s at the leader's 2.62× on the **MoE** board, and it does not claim that number twice. Crosscut takes an older 2.518× plan, adds a decode +10–14%, and divides by four. The MoE list is the consistent one. Neither number has been scored: r20 is flat at ~1.93×.

5. **XB2's +1.9% decode vs `IDEAS_decode` I4.** Same fuse, two prices. The decode list's ~0.27% is the load-weighted number. The crosscut's +1.9% treats the T32 combine row as if it were the geomean.

6. **Backlog D2 vs O9-3 vs crosscut silence.** D2 still says router-into-pooler was never built and is worth a few percent. O9-3 dropped it (LAB12, ≤ ~0.5 µs, pooler PDL loses). `IDEAS_decode` I9 records the drop. Crosscut never mentions it and instead says fusion has nothing left, which is right for this particular fusion and wrong as a global claim.

7. **M5 / XD1 vs `IDEAS_decode` I2 vs `IDEAS_bf16` I3.** All three describe the same m=128/256 cuBLAS gap (about 1.5–2.7 TB/s against a ~4.2–4.8 floor). They agree. The contradiction is ownership and scoring: crosscut books +0.9% overall on the bf16 board via the /4 formula; the decode list books +1.5% on the decode geomean, which is the number that ranks; the bf16 list books a bf16-board gain. One agent (Grok bf16) already holds B2/B3.

8. **XA1 vs `IDEAS_attention`.** The attention list's top idea is `cp.async.bulk` row loads at a claimed +9%, which `VERIFY_attention` proposed dropping (per-row TMA `/t` was 2.1× slower on the H200, r7 lab `4bb66d03`). The attention list does not lead with ping-pong. Crosscut leads with ping-pong and treats the loader diet (attention idea 2) as +2–4%. `VERIFY_attention` kept idea 2 at ≤ +0.6%, P3. XWG, which is the phase-offset version of XA1, is already in `cand_r11_frozen_b.py` and lost on WV8 at full v16/v32.

9. **Packed exp vs `IDEAS_prefill` P2.** P2's +7.3 to +11.1% assumes `ex2.approx.f16x2` issues two exponentials per MUFU. Attention NOTES L114–115, and a nvcc 13.4 cubin on sm_90a / sm_100a / sm_120a, show two `MUFU.EX2.F16` plus a `PRMT`. The crosscut file never says this; the backlog attributes the refutation to the crosscut. Both prefill verifiers have already dropped P2. The crosscut §7 line that calls FlashDecoding++ unified-max "measured 2–3% slower here" is the decode-kernel result (DR/LZ/LZW), which is real, and it is a different half of P2.

10. **XB3 / XB4 vs `IDEAS_moe` I1 / I6.** Same kernels, same profiles (bs32 K1 78.3 µs, K2 49.3 µs, bs256 K1 188.2 µs, 221 registers). The MoE list puts the rate gap at 3.85 vs 3.06 TB/s; the crosscut says 3.78 vs 3.00. Small byte-count difference, same conclusion, and both are the r20 owner's work. Crosscut adds a second overall percentage on top of XB1. Do not.

11. **`IDEAS_bf16` I8 (L2 `evict_first` / `evict_last`) vs crosscut §6.** Crosscut is right that the policy is already emitted and that the MoE experiments were neutral to worse (backlog "do not repeat"). A new bf16-only eviction idea has to beat that record, not assume the API is missing.

## Citation errata (the ones that change a reading)

- MoE "L100–118" is early. The cost-model sentence is the paragraph that begins "Cost model: each TMA warp-instruction costs the issuing warp ~110–130 ns." Job `78ea6fad54d24821`.
- "4 independent issuers" does not appear. The note says 2 issuers or 8 lanes.
- MoE "L889" for the icache lab is the r9 design paragraph. The 32 KB ≈ +2 µs / 128 KB ≈ +31 µs sentence is the orchestrator note, currently L922.
- MoE "L1176–1181" for stream-K 0.96–0.98 / 5–17% is the xs3 check. The quoted percentages are the r12 hybrid paragraph (L1198 at first read).
- MoE "L143–145" for mkw switching at **> 32 pairs** is the wsk-v3 build. The pair threshold is the r19 FC paragraph (currently L178, and again near L390).
- Attention "v32 at 74% / 184.8 µs" matches full **decode-32** (184.77), not full verify-32 (194.97).
- FW4 "580 files" is 467 files with `cudaOccupancyMaxActiveClusters`.
- XE2 / FW1 "0 uses in the repo" is false (56 files). It is true of `cand_r11_frozen_b.py`.

## Work in flight, so nothing here is a new owner

- Opus MoE: `problems/moe_w4a16/DESIGN_r20.md`, wsk for buckets 8–128. That agent owns XB1, XB4, and the occupancy question XB3. NOTES.md was changing during this review.
- Opus attention: small-batch fixed cost, backlog A1–A3, `cand_r12_frozen_b.py` at 2.150× per `VERIFY_attention`. XA1/XA2/XA3 land there or nowhere.
- Grok bf16: m=128/256, `dev/r12/NOTES.md`, B2/B3, lab check `9085c5444b1a463d`. XD1–XD3 land there or nowhere.

## What this review did not do

Did not re-dump the rental SASS csv, did not re-derive the 37.75 / 67.11 / 655 MB byte counts from tensor shapes, did not open Marlin's dequant source, and did not re-time anything. The packed-exp cubin is `/tmp/ex2_{90a,100a,120a}.cubin` from nvcc 13.4.92. The geomean script was a CPU parse of the decode profile only.
