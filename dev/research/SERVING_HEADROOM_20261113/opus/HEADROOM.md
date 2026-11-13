# Serving headroom, v2d vs stock: where we are below the hardware limit, and how to get there

Analyst `opus` (Opus 5.5), blind round, written 2026-11-13 22:37 to 23:40 UTC. The brief's md5 was 6de22c12…f118f, as T3 sealed it. All 21 input md5s in
`INPUTS.md5` checked OK (dev-job `opus-serving-headroom`). This was analysis only: no okc, no box, no GPU, no git.

I read the SGLang source at `297e54fd` from a fresh shallow fetch in my dev-job scratch, not from `serving/sglang/`.
The model script and its full output are retained in the dev-job artifacts:
`/home/yannic/.local/state/dev-job/jobs/20261113T223703-opus-serving-headroom-5225216e33e9/artifacts/`

| file | md5 |
|---|---|
| `headroom_model.py` (stdlib, CPU) | `9c1052354f412559718f855488e154a0` |
| `report.txt` | `9a6a64dd88e627e405c0f408fb76cde6` |
| `headroom.json` (the same file as the one here) | `548cfd364a9d276cf6aadd9bdc11a1a7` |

**Labels.**
- **MEASURED:** copied from a judge, box or trace file, with file:line.
- **DERIVED:** arithmetic on measured numbers; the formula is shown.
- **CLAIMED:** a model, an estimate or a spec-sheet number.

Every score effect in this file is CLAIMED, because it comes out of a model. Short names for the sources:
- SR = `serving/m0e_v2d_20261113/scored_run_d491aa678105471b_20261113T084649Z.json`
- CK = `serving/m0e_v2d_20261113/stage4_check_392431a0710c44cd_20261113T221734Z.json`
- PROF = `problems/prefill_layer/profiles/cand_f1_nw.f389dcd49df14791.txt` (a judge run on the prefill-layer kernel board; it shows SGLang's per-layer times at the serving prefill shapes)
- PN = `problems/prefill_layer/NOTES.md`
- KB = `dev/kb/serving.md`
- CP = `dev/research/serving_critical_path_2026-10-30.md`

---

## 0. Answer first

1. **The score is decided mostly by the 74,160-token first-turn prefill, not by the verify step.**
   - The first turn takes about this share of our wall time (DERIVED, §B): **32 %** at c1, **52 %** at c4, **65 %** at c16 and **67 %** at c32.
   - v2d does not speed this phase up. Its fast MoE also runs in prefill, as a loop of 384-token WGS launches that re-stream all 32 local experts every 384 tokens. That is about as fast as stock Marlin: the first-turn TTFT is 1.01× stock (MEASURED, CK:235).
   - So v2d's whole gain comes from the verify steps and later-turn prefill: 20-61 % of our wall time, depending on the rung.
2. **Why the first turn dominates:**
   - `tok_s_per_gpu` counts every prompt token, cached ones included, so cached tokens are 92 % of what is counted. The score is therefore conversations per second.
   - In every rung, all users start together (DERIVED: the first-turn TTFT p90 grows as ~k × 6 s with the user count), and SGLang runs prefill before decode (`managers/scheduler.py:3992-3994`, "Run prefill first if possible"). So 2c first turns of about 6.0 s each run back to back.
3. **The single biggest gap to the hardware is the routed MoE inside prefill.**
   - Measured: 11.3 ms per layer per 16K-token chunk for Marlin (MEASURED H200, PN:95, PN:221); v2d's chunked WGS is about the same (DERIVED from TTFT 1.01×).
   - Floor: about 2.8 ms (1.65 TFLOP at the 600 TFLOP/s our grouped GEMMs measured).
   - Our own prefill-board path already measured **5.1-6.6 ms** (exact NVFP4→BF16 dequant + BF16 grouped GEMM, MEASURED PN:95, PN:221).
   - That is 3.2 s of every 6.0 s first turn.
4. **Top 5 levers.** Score effects are CLAIMED, each lever alone, from 1.1251:

   | # | lever | score effect |
   |---|---|---|
   | L1 | **prefill MoE large-T path**: dequant + BF16 grouped GEMM for T > ~2K, WGS kept below | **+15 to +19 % → 1.29-1.33** (1.20 if v2d's prefill MoE is only 9 ms) |
   | L2 | **token-sharded pooler/unpooler in prefill**: the two 67 MB GEMMs that every rank now computes in full | **+5.5 % → 1.19** |
   | L10 | **prefill comm/compute overlap**: 2 micro-batches per 16K chunk | **+2.5 %** |
   | L4 | **small-T MoE at c1**: T = 8 at 89 µs/layer vs a ~45 µs floor | **+1.4 to +2.5 %** |
   | L9/L3 | **later-turn MoE in one launch** (+1.4 %) and **the SM90 gemm_ag path for verify** (+1.3 %) | **~+1.3-1.4 % each** |

   Stacked (CLAIMED): L1 + L2 ≈ **1.42**; L1-L5 ≈ **1.49**.
5. **Distance to the limit.** If every component reached its practical floor on this architecture, the score would be about **2.5-3× stock** (CLAIMED; a crude extrapolation, §C). We are at 1.125. Most of the gap is prefill.
6. **Plan.**
   - First build **v2e = v2d + L1**, and add one log line that makes the fast-layer count visible in the judge's log.
   - In the same H200 start as v2e's stages 2b and 3, run a prefill-MoE microbenchmark on real weights.
   - Check v2e at users = 16, then make a scored run.
   - Next build **v2f = v2e + L2 (+ L3 and L5)** for the last two scored runs. Decode-side squeezing ranks below the prefill work.
7. **The measurement that would most change this ranking** is the prefill MoE time at T = 16,384 on the 297e54fd image, on real weights, for three paths: v2d's WGS loop, stock Marlin and L1. The cheapest way to get it is one H200 start (~5-10 GPU-min), riding on v2e's stage-2b/3 start. If v2d's loop were already well below 11 ms, L1 would shrink and the decode levers would move up.

---

## A. Metric: what the fields count

The organizers' text says: "at each load, your throughput (tokens/s per GPU) at stock SGLang's per-user speed on the same node, divided by stock's throughput; the geometric mean of those ratios" (`serving/organizer_snapshot_20261111T2106Z/llms.txt:172`). No document defines the fields themselves. The readings below are DERIVED from the arithmetic and match every rung.

| field | reading (DERIVED) |
|---|---|
| `tok_s_per_gpu` | (all prompt tokens, **cached included**, + output tokens) / rung wall time / 8 GPUs |
| `tok_s_per_user_e2e` | a user's output tokens / that user's wall time (all turns, TTFT included) |
| `tok_s_per_user_p50` | median over requests of (220 − 1) / (e2e − TTFT): the decode-phase speed |
| `tok_s_per_user_e2e_p50` | median over requests of 220 / e2e |
| draft tokens | not counted; only the 220 output tokens (accepted drafts + bonus tokens) are |
| frontier ratio | our (per-user e2e, tok/s/GPU) curve, **log-log interpolated** at stock's per-user e2e of the same rung, divided by stock's tok/s/GPU; at c32, which has no higher rung, it is just the throughput ratio |
| score | geometric mean of the four ratios |

**Checks (all DERIVED; inputs MEASURED at SR:38, SR:230-286, SR:324-329):**

| check | arithmetic | result |
|---|---|---|
| tokens per conversation | prompt 13 × 74,160 + 973 × (0+1+…+12) = 1,039,974; + output 13 × 220 = **1,042,834** | — |
| cache hit | 1 − (74,160 + 12 × 753) / 1,039,974 = **0.9200** (judge 0.92) | output tokens are cached between turns |
| c1 = 7,279 tok/s/GPU | wall/rep = 2 conv × 2,860 / 157.2 = 36.39 s; 7,279 × 8 × 36.39 / 2 = **1,059,437** tokens/conv | 1.016× the shape ✓ |
| c4 | wall 92.86 s; 1,020,398 tokens/conv | 0.978× ✓ |
| c16 | wall 296.37 s; 1,014,752 tokens/conv | 0.973× ✓ |
| c32 | wall 288.89 s (1 conv/slot); 1,006,576 tokens/conv | 0.965× ✓ ("lengths: varied", SR:325) |
| frontier c1 | log-log 1.1729 vs judge **1.162** (linear in (u, gpu) would give 1.2136) | within 1 % ✓ |
| frontier c4 | 1.1278 vs **1.1242** | ✓ |
| frontier c16 | 1.1165 vs **1.1171** | ✓ |
| frontier c32 | 13,937.2 / 12,695 = **1.0978** = the judge's value | ✓ capped |
| v2c's c16, excluded for TTFT | log-log from c4 to c32 without c16 = 1.0292 vs judge **1.0278** | an excluded rung is re-read from our curve without its own point |
| score | geomean = 1.12504 vs board **1.1251** | ✓ |

**What this means for the score:**
- Every turn has the same token structure, so throughput measures per-turn wall time and nothing else. Output tokens are 0.27 % of what is counted.
- The frontier pays per-user speed with an extra exponent. The effective exponent is e_c = ln F_c / ln(r_c), where r_c is the plain throughput ratio (DERIVED):

  | rung | c1 | c4 | c16 | c32 |
  |---|---|---|---|---|
  | e_c | **1.326** | **1.142** | **1.030** | **1.000** |

  - So a 1 % wall cut at c1 moves that rung's ratio by 1.33 %; at c32 by exactly 1 %.
  - Score model used below: ln S' = ln S + ¼ Σ_c e_c · ln(W_c / W_c').
- Paired reps (SR:42) make the judge's per-rep interpolation differ slightly from interpolating the means. That probably explains (CLAIMED) the ≤ 1 % residual at c1, where the spread is 5.2 % (SR:234).
- A rung whose TTFT goes over 2× is not dropped. Our curve is re-read without that point (the v2c line above).

---

## B. Wall-time budget per rung

**The model, per rep: W = FT + LT + VS + CPU + rest.**
- **FT** (first-turn prefill) = n_first × P1, with n_first = 2c (32 at c32).
  - **P1 = 6.0 s** per 74,160-token turn (DERIVED; range 5.6-6.4). It is the queueing of the first-turn TTFT p90:
    - c16: 84.112 s / 13.5-15 turns queued (SR:270);
    - c32: 182.839 s / 28.9 (SR:285);
    - c4: 21.376 s / 3.7 (SR:255).
  - Independent cross-check: the stock single-GPU layer times on the prefill board add up to **5.03 s** per first turn (DERIVED from PROF:16-19, 4.53 chunk-equivalents × (46 sliding + 16 full) layers). The rest is communication, drafter and the power cap (CLAIMED).
  - At c1: GPU 5.90 s + CPU 0.124 s. The first-turn TTFT mean of 6.025 s is the closure of the c1 wall.
- **LT** (later-turn prefill) = 12 · n_first × P2. P2 = 0.072 s unbatched (c1) and 0.065 s batched (CLAIMED from the board's 753-token layer times PROF:12-15, with WGS in place of Marlin).
- **VS** (verify steps) = N × S, with 55 steps per 220-token turn (acceptance 4.0, SR:230).
  - S(c1) = **14.36 ms** (DERIVED: 219 / 277.1 tok/s / 55, SR:238).
  - S(c4, c16, c32) = 19.0 / 26.5 / 31.0 ms (CLAIMED component model, §C3).
  - N = 1,430 / 1,560 / 1,600 / 1,040 steps per rep. N at c32 is low because the SWA pool (1.58 M tokens, SR log) holds only about 20 conversations of 80k tokens.
- **CPU** (c1 only, where nothing overlaps it): 0.086 s per later turn = TTFT p50 (220/232 − 219/277.1 = 0.158 s, SR:237-238) − P2.
- **rest** is everything the metrics cannot separate: the tail when slots finish at different times, desync, KV thrash at c32, CPU stalls.
- **Stock:** stock's wall = W × (our tok/s/GPU / stock's) (SR:47-70); P1 / 1.012 (CK:235); later turns +8-13 ms; S + the op-level MoE difference ×62 (KB:212, 222).

### B1. Budget, seconds per rep (ours v2d | stock); shares of that rung's wall

| phase | c1 ours | c1 stock | c4 ours | c4 stock | c16 ours | c16 stock | c32 ours | c32 stock |
|---|---|---|---|---|---|---|---|---|
| **wall W** (DERIVED) | **36.39** | **40.75** | **92.86** | **102.89** | **296.37** | **330.01** | **288.89** | **317.16** |
| first-turn prefill (GPU) | 11.80 (32.4 %) | 11.66 (28.6 %) | 48.00 (51.7 %) | 47.43 (46.1 %) | **192.0 (64.8 %)** | 189.7 (57.5 %) | **192.0 (66.5 %)** | 189.7 (59.8 %) |
| later-turn prefill (GPU) | 1.73 (4.7 %) | 2.04 (5.0 %) | 6.24 (6.7 %) | 7.01 (6.8 %) | 24.96 (8.4 %) | 28.03 (8.5 %) | 24.96 (8.6 %) | 28.03 (8.8 %) |
| verify steps (target + drafter + sampling) | **20.53 (56.4 %)** | 27.54 (67.6 %) | 29.64 (31.9 %) | 36.70 (35.7 %) | 42.40 (14.3 %) | 72.41 (21.9 %) | 32.24 (11.2 %) | 54.92 (17.3 %) |
| CPU / HTTP / tokenize on the critical path | 2.31 (6.4 %) | 2.31 (5.7 %) | overlapped | overlapped | overlapped | overlapped | overlapped | overlapped |
| rest (tail, desync, thrash; residual) | 0.0 | −2.81 (see note) | 8.98 (9.7 %) | 11.75 (11.4 %) | 37.01 (12.5 %) | 39.85 (12.1 %) | 39.69 (13.7 %) | 44.48 (14.0 %) |

**Cross-cuts, which are already inside the rows above (ours, CLAIMED):**

| cross-cut | c1 | c4 | c16 | c32 |
|---|---|---|---|---|
| communication (TP all-reduce, all phases) | 2.12 s (5.8 %) | 5.26 s (5.7 %) | 17.0 s (5.7 %) | 16.5 s (5.7 %) |
| DFLASH drafter (context passes + per-step forward) | 2.44 s (6.7 %) | 4.35 s (4.7 %) | 10.0 s (3.4 %) | 8.9 s (3.1 %) |
| sampling and logits | 0.54 s (1.5 %) | 0.80 s (0.9 %) | 1.28 s (0.4 %) | 1.02 s (0.4 %) |
| target verify without those three | 16.70 s (45.9 %) | 24.24 s (26.1 %) | 34.16 s (11.5 %) | 25.85 s (8.9 %) |

TP8/EP8 has no EP dispatch or combine: experts work on replicated tokens and their results meet in one all-reduce (`models/muse_spark.py:715-726`).

**Model check against the measured stock − ours wall gap per rep:**

| rung | measured gap (DERIVED) | model gap | model vs measured |
|---|---|---|---|
| c1 | 4.36 s | 7.17 s | over-predicts by 65 % |
| c4 | 10.03 s | 7.27 s | −28 % |
| c16 | 33.64 s | 30.81 s | −8 % |
| c32 | 28.27 s | 23.47 s | −17 % |

At c1 the model over-predicts. The realized share of the op-level MoE step saving at c1 is **0.60** (DERIVED); that is the stock "rest" of −2.81 s in the table above. Three possible causes, all unproven:
- some (layer, rank) pairs fell back to stock: the fast-layer count is not visible in the judge log;
- the busiest rank's routing at T = 8 is heavier than in the single-H200 op test;
- c1 noise: the spread is 5.2 %.

### B2. Which phase controls the score

Score elasticity = % score change per 1 % change of that phase's time across all rungs = ¼ Σ_c e_c × share_c (DERIVED):

| phase | elasticity | share of the score's sensitivity |
|---|---|---|
| **first-turn prefill** | **0.588** | **52 %** |
| verify steps | 0.343 | 31 % |
| rest (tail, thrash) | 0.094 | 8 % |
| later-turn prefill | 0.078 | 7 % |
| CPU at c1 | 0.021 | 2 % |

**A 10 % cut of one phase (ours).** Cells show the ratio factor F at each rung, with that phase's share of the rung's wall in brackets (DERIVED from §B1 + e_c):

| phase cut 10 % | c1 | c4 | c16 | c32 | score |
|---|---|---|---|---|---|
| first-turn prefill | ×1.045 (32 %) | ×1.063 (52 %) | ×1.071 (65 %) | ×1.071 (67 %) | **1.1251 → 1.195 (+6.2 %)** |
| verify steps | ×1.080 (56 %) | ×1.038 (32 %) | ×1.015 (14 %) | ×1.011 (11 %) | 1.165 (+3.6 %) |
| rest | ×1.000 | ×1.011 | ×1.013 | ×1.014 | 1.136 (+0.9 %) |
| later-turn prefill | ×1.006 | ×1.008 | ×1.009 | ×1.009 | 1.134 (+0.8 %) |
| c1 CPU per turn | ×1.008 | — | — | — | 1.127 (+0.2 %) |

**A 10 % cut of one component (ours):**

| part | component cut 10 % | score |
|---|---|---|
| first-turn prefill | MoE | **+3.2 %** |
| first-turn prefill | dense | +1.2 % |
| first-turn prefill | comm | +0.4 % |
| first-turn prefill | attention | +0.3 % |
| first-turn prefill | norms | +0.3 % |
| verify step | MoE | +1.3 % |
| verify step | dense | +0.8 % |
| verify step | drafter | +0.3 % |
| verify step | norms | +0.3 % |
| verify step | comm | +0.2 % |
| verify step | attention | +0.2 % |
| verify step | router | +0.1 % |
| verify step | sampling | +0.1 % |

---

## C. Roofline per component and phase

Ceilings used:
- **HBM 4.3 TB/s** (MEASURED judge LDG/TMA, `dev/research/ROOFLINE_moe_attn_2026-10-28.md:11`; marginal stream rate 4.08 TB/s, :153).
- **BF16 MMA 600-764 TFLOP/s achieved** (MEASURED: grouped GEMMs 590/630 TF, PN:95; cuBLAS dense 764 TF = 3.23 TFLOP / 4.2366 ms, PROF:96-101). The 989 TFLOP/s spec is CLAIMED.
- **NVLS all-reduce latency** ~3.5 µs per small AR (CLAIMED; no 8-GPU trace exists).
- **Power cap 700 W**: from c4 up, our busy clock is 1,425-1,680 MHz vs stock's 1,650-1,770 (MEASURED, 1-GPU rehearsal, `dev/research/serving_waitshift_2026-10-30/RESULT.md:14-16`).

### C1. First-turn prefill, per 74,160-token turn (ours ≈ stock)

| component | actual s | how | floor s | floor basis | gap s | score if this gap closes (all rungs) |
|---|---|---|---|---|---|---|
| **routed MoE** (v2d: WGS in 43 × 384-token launches per 16K; stock: Marlin) | **3.17** | DERIVED: 11.3 ms × 62 × 4.53 (PN:95) | 0.86 | 1.649 TFLOP per layer-chunk at 600 TF + overlapped dequant | **2.32** | **+29.3 %** |
| dense: qkv, o, **replicated** pooler + unpooler (2.2 of the 3.23 TFLOP) | 1.19 | DERIVED: 4.2366 ms × 62 × 4.53 (PROF:96-101) | 0.65 | pooler/unpooler TP-sharded at 764 TF + 0.6 ms all-gather | 0.54 | +5.6 % |
| TP all-reduce: 268 MB + 134 MB per layer-chunk | 0.40 | CLAIMED | 0.10 | overlapped with compute | 0.30 | +3.0 % |
| attention (FA3, FP8 KV, causal to 74k; hdim 64) | 0.34 | DERIVED: PROF:98,119,134,152 (FA3 runs at ~647 TF-equivalent) | 0.26 | CLAIMED 75 % | 0.09 | +0.9 % |
| norms, boundaries, routing (replicated on 8 ranks) | 0.33 | DERIVED residual of PROF's layer sums | 0.05 | sequence-parallel (1/8) | 0.28 | +2.8 % |
| DFlash drafter context pass | 0.15 | CLAIMED | 0.08 | half | 0.07 | +0.7 % |
| power cap, launches, scheduling | 0.42 | DERIVED residual: P1 − sum | — | not directly addressable | — | — |

### C2. Later-turn prefill, per later turn (~753 new tokens on ~80k context), ms

| component | actual | how | floor | gap | score if closed |
|---|---|---|---|---|---|
| routed MoE (v2d: 2 WGS launches ≈ 0.48 ms/layer; stock Marlin 0.68-0.72) | 29.8 | CLAIMED; stock MEASURED PROF:23,40 | 11.6 (805 MB at 4.3 TB/s × 62) | **18.2** | +2.3 % |
| dense GEMMs | 12.8 | DERIVED: 62 × (PROF:24 + 26 + 29) | 12.0 | 0.8 | +0.1 % |
| attention (full layers 0.418 ms each) | 7.9 | DERIVED: 16 × PROF:41 + 46 × PROF:27 | 7.1 | 0.8 | +0.1 % |
| norms and other | 6.1 | DERIVED PROF:36 − parts | 3.0 | 3.1 | +0.4 % |
| comm + drafter extend | 6.1 | CLAIMED | 3.0 | 3.1 | +0.4 % |

At c1, **CPU per later turn** (tokenize + chat-template ~80k tokens, HTTP) is 86 ms per turn (DERIVED residual). Its floor is ~20 ms with prefix-cached tokenization (CLAIMED); closing the gap is worth **+1.5 %** (c1 only).

### C3. Verify step (target + drafter + sampling), ms per step; the split is CLAIMED and normalized to S

| component | c1 (T=8) | c4 (T=32) | c16 (T=128) | c32 (T≈176) | floor c1/c4/c16/c32 | floor basis | score if closed |
|---|---|---|---|---|---|---|---|
| routed MoE (WGS) | 5.29 | 7.15 | 10.88 | 12.26 | 2.8 / 7.0 / 10.9 / 11.9 | touched-expert bytes at 4.3 TB/s; the measured op is already there at T ≥ 32 (KB:222) | +3.6 % (c1 only) |
| dense: qkv, o, pooler, unpooler | 3.46 | 4.28 | 4.91 | 5.68 | 1.6-1.7 | gemm_ag-sharded pooler/unpooler: 71 MB/layer at 4.3 TB/s + 2 gathers (CP:41 actual) | **+4.7 %** |
| norms and other | 1.50 | 1.68 | 2.03 | 2.48 | ~half | fusion | +1.7 % |
| drafter (5 layers + candidate selector) | 1.44 | 1.83 | 2.50 | 2.79 | half | CLAIMED, never traced on a real node | +1.7 % |
| comm (124 ARs per step) | 0.86 | 1.12 | 1.85 | 2.37 | 0.43-1.3 | NVLS latency + bytes | +1.1 % |
| router (TF32 at T ≤ 8; hi/lo 6-kernel chain above) | 0.31 | 1.02 | 1.25 | 1.39 | 0.25 | 8.4 MB + one launch (CP:43) | +0.7 % |
| attention (FP8 KV, 80k context) | 0.67 | 0.92 | 1.80 | 2.58 | KV bytes / 4.3 TB/s + 2.5 µs/layer | — | +0.9 % |
| sampling + logits (T = 1.0, top-k 64) | 0.38 | 0.51 | 0.80 | 0.98 | 0.15 | — | +0.7 % |
| graph launch gaps | 0.45 | 0.48 | 0.47 | 0.47 | 0 | CP:46 | +0.9 % |
| **total S** | **14.36** (DERIVED) | 19.0 | 26.5 | 31.0 | | | |
| power-cap clock vs stock (c ≥ 4) | — | +0.3 | +1.0 | +1.5 | stock's clock | half the non-MoE step clock-bound | +0.4 % |

### C4. All gaps closed at once

- Rest (tail, desync, thrash at c4-c32): 9-40 s per rep. Closing it would be worth **+10.6 %**, but it is unattributed.
- If every gap in C1-C3 and the rest closed at once, the walls would fall 2.3-2.6× (c1 2.26, c4 2.27, c16 2.50, c32 2.60) and the score would reach **~2.5-3×** stock (CLAIMED; the exponent model is crude at that range). We are at 1.125: roughly 40 % of the practical ceiling of this architecture on this workload.

---

## D. Levers: how to get there

The rules apply to every lever: lossless, BF16 activations, FP8 KV, +2 GB/GPU, `python/sglang/` only, **400 KB** patch, PR quality, TTFT ≤ 2× stock at every rung, and the team's portability rule.
- The live API says `max_patch_bytes` is 409,600 (`serving_api.json`); the brief's 720 KB is out of date (KB:284).
- v2d is 157 KB.

### D1. Ranked table (each lever alone, from 1.1251, CLAIMED)

| rank | lever | wall Δ c1 / c4 / c16 / c32 | score | effort (builder-days) |
|---|---|---|---|---|
| 1 | **L1 prefill MoE large-T path** | −8.8 / −13.8 / −17.3 / −17.7 % | **1.32-1.33 (+17 to +19 %)** at a 5.6-6.0 ms new path; range 1.29-1.39 (6.6-4.5 ms); 1.20 if v2d's prefill MoE is only 9 ms | 3-5 |
| 2 | **L2 token-sharded pooler/unpooler in prefill** | −2.9 / −4.6 / −5.8 / −5.9 % | **1.187 (+5.5 %)** | 2-3 |
| 3 | L10 prefill comm/compute overlap | −1.4 / −2.2 / −2.7 / −2.8 % | 1.153 (+2.5 %) | 3-4 |
| 4 | L4 small-T MoE (T ≤ 16) | −7.1 % at c1 (face value) | 1.153 (+2.5 %); **1.141 (+1.4 %)** at the 0.60 realized c1 factor | 2-4 |
| 5 | L9 later-turn MoE in one WGS launch (chunk 1024) | −0.8 / −1.2 / −1.6 / −1.6 % | 1.141 (+1.4 %) | 1-2 |
| 6 | L3 SM90 gemm_ag (pooler + unpooler, T ≤ 512) + verify tiles | −1.4 / −1.7 / −0.7 / −0.5 % | 1.139 (+1.3 %) | 1-2 |
| 7 | L8 c1 prefix-cached tokenization | −3.3 % at c1 | 1.138 (+1.1 %) | 2 |
| 8 | L7 KV capacity at c32 | 0 / 0 / −0.7 / −2.8 % | 1.135 (+0.9 %) | 0.5-1 |
| 9 | L6 finalize+AR and AR+norm fusion (verify) | −1.2 / −0.7 / −0.3 / −0.2 % | 1.133 (+0.7 %) | 2-3 |
| 10 | L5 fused hi/lo router (8 < T ≤ 256) | 0 / −1.0 / −0.5 / −0.4 % | 1.131 (+0.5 %) | 1-2 |

Stacks (CLAIMED; frontier factors F per rung):

| stack | score | c1 | c4 | c16 | c32 |
|---|---|---|---|---|---|
| **v2e = L1** | **1.334** | ×1.13 | ×1.18 | ×1.22 | ×1.22 |
| L1 + L2 | **1.42** | ×1.18 | ×1.26 | ×1.31 | ×1.31 |
| L1-L5 | 1.49 | — | — | — | — |
| L1-L10 | 1.63 | — | — | — | — |

TTFT: after L1, the first-turn TTFT is ~0.74× stock; after L1 + L2, ~0.65× (CLAIMED, P1-scaled). The 2× bound only gets safer.

### D2. The top five in detail (files and functions at 297e54fd)

#### L1. Prefill MoE large-T path

**Change.**
- In `python/sglang/srt/layers/moe/muse_spark_wgs/runner.py`, `run()` loops over 384-token `CHUNK_TOKENS` launches (patch.diff:2441-2468). Route m > T_big (~2,048) to a new module, `muse_spark_wgs/prefill.py`. Choose T_big by measurement; it is a crossover between kernels, not the judge's load.
- The new path, step by step:
  1. Expert alignment. Reuse SGLang's `moe_align_block_size` and `_map_topk_ids_to_local_experts`, as `_marlin_expert_outputs` does (`layers/muse_spark/muse_spark_fp4_moe.py:380-433`).
  2. **Exact dequant** of the touched experts from the WGS bank layout to BF16 (E2M1 × E4M3 fits BF16 exactly). `packing.py:_unpack_expert` is the Python reference. Tile by expert groups so the scratch stays ≤ 0.8 GB.
  3. BF16 varlen grouped GEMM G1 (gate_up) → SGLang's `silu_and_mul` → G2 (down), with FP32 accumulation and the per-expert global scale applied where stock applies it. Keep stock's BF16 boundaries (cache1 / cache2 / cache3).
  4. Stock's `fused_post_expert_norm_weighted_sum` for the norm and the top-k sum.
- Kernel source: our prefill-board Triton kernels (PN:95, PN:221-230) or an in-image grouped GEMM if the v0.5.23 image has one. `_moe_gemm_kernel` + `_dequant_kernel` are the MEASURED ones.

**Gain (CLAIMED).**
- MoE per 16K layer-chunk: 11.3 → ~5.6-6.0 ms. MEASURED 5.096 ms with 11 experts touched; with all 32 touched, as in real EP8 at 16K, dequant adds ~0.8 ms (PN:221).
- P1: −1.3 to −1.9 s. Per-rung walls and score as in D1.
- The gain does not depend on the P1 uncertainty: the saving is in absolute seconds. It does depend on v2d's real prefill MoE time (see §E).

**Risks.**
- *Agreement:* prefill KL is 0.052 against a bound of 0.11 (SR:26, SR:32). Exact dequant, FP32 accumulation and stock's BF16 boundaries keep it near stock (CLAIMED).
- *Memory:* the scratch sits inside the captured prefill graphs (15.75 GB/rank, SR log), so SGLang shrinks the KV pool by the same amount. The +2 GB check stays green, but KV capacity falls by ~3 % per 0.8 GB. v2c showed that KV loss costs c16/c32 (KB:420, KB:434). Keep the scratch ≤ 0.8 GB, or carve it from the prefill workspace stock already allocates (Marlin's cache13 + cache2 at 16K ≈ 3.2 GB transient).
- *Patch:* +40-70 KB.
- *PR:* a large-M MoE path next to a small-M one is mainstream.
- *Graphs:* the path must be capturable (device-side sizes), or run eager above the captured bucket.
- *Power:* higher MMA utilization draws more power; up to 10-20 % of the gain may go to lower clocks (CLAIMED).
- *Portability:* fine; real serving gains exactly the same.

**Verification.**
1. Local (sm_120): bit-exact dequant against `packing.py`; GEMM against torch at T = 2K-16K.
2. One H200: MoE-alone CUDA-graph replays at T = 753 / 3,012 / 16,384 on real-weight slices: v2e vs v2d's WGS loop vs stock Marlin (297e54fd). Gate: ≥ 1.6× vs v2d at 16,384. Add a large-T case to stage 3.
3. `okc serve check --users 16`. Expect `at_stock_point` ≈ 1.32-1.36 (v2d 1.119) and `ttft_first_p90` ≈ 0.75×.

#### L2. Token-sharded pooler/unpooler in prefill (EXTEND, T > 512)

**Change.** In `models/muse_spark.py`, `MuseSpark1xMoE._forward_experts` (pre_expert_proj, :805-822) and `_reduce_and_unpool` (post_expert_proj, :715-739):
- each rank runs the pooler on its T/8 rows, then an all-gather of [T, 4096];
- the expert all-reduce becomes a reduce-scatter by rows; each rank applies the unpooler to its T/8 rows, then an all-gather of [T, 8192];
- use `sglang.srt.distributed` collectives.

The same idea is what upstream's layernorm SP does on SM100 (`arg_groups/layernorm_sp_hook.py`: it requires `flashinfer_trtllm`, so it is off on H200).

**Gain (CLAIMED).** −7/8 of 2.2 TFLOP per layer-chunk (−2.5 ms at 764 TF) + ~0.6 ms of extra all-gather → −1.9 ms per layer-chunk → P1 −0.53 s → **1.187** alone, **1.42** with L1.

**Risks.**
- The comm cost on the node is unmeasured.
- cuBLAS may choose a different algorithm per row block (tiny numeric differences; the per-row math is the same).
- Prefill graph capture.
- Only an 8-GPU run can test the collectives, so its first real test is stage 4.

**Verification.** Local numerics against the replicated path; stage 3 as usual; `okc serve check --users 32`, the most prefill-bound rung.

#### L10. Prefill comm/compute overlap

**Change.** Split each 16K EXTEND chunk into 2 micro-batches, so the all-reduce of one overlaps the GEMMs of the other (`models/muse_spark.py` forward for EXTEND, or SGLang's `batch_overlap/` machinery).
- v2d's `_check_serving_mode` refuses two-batch overlap because every layer shares one scratch (patch.diff:389-410). The new path needs its own buffers.

**Gain.** Up to 0.3 s of the CLAIMED 0.4 s comm per first turn → **+2.5 %** (CLAIMED). The comm size itself is unmeasured.

**Risks.** Effort, graph capture, interaction with L2.

**Verification.** Only on 8 GPUs: stage 4.

#### L4. Small-T MoE at c1 (T ≤ 16)

**Change.** A T ≤ 16 build of WGS, or a port of the kernel-board `c1b` kernel, that spreads 7-8 touched experts over more CTAs (split-K over K = 4096/8192). Files: `muse_spark_wgs/csrc/*`, `runner.py`.

**Gain.**
- WGS at T = 8: ~89 µs/layer (DERIVED, KB:222 × 167.8).
- c1b measured 66.2 µs on the judge (`dev/research/serving_ep8_rescale_2026-10-30.md` §2 table).
- Floor ~45 µs.
- −1.8 ms per step at face value, −1.1 ms at the 0.60 realized factor → **+1.4 to +2.5 %**.

**Risks.** The new kernel must clear the stage-3 bounds and determinism; c1 noise is 5.2 %, so a users = 1 check (3 reps) is the only clean test.

**Verification.** H200 op replays at T = 8 / 16; `okc serve check --users 1`.

#### L9 / L3. Later-turn MoE in one launch; the SM90 gemm_ag path

- **L9.** A second WGS build with MMAX = 1,024 (`wgs_common.cuh` MMAX = 384, `runner.py` `CHUNK_TOKENS`). A 753-973-token later turn then streams the weights once instead of 2-3 times: −12 ms per later turn → **+1.4 %**. Scratch grows from ~0.2 GB to ~0.4 GB (CLAIMED).
- **L3.** `python/sglang/kernels/ops/communication/muse_spark_all_gather.py:50-77` (`gemm_ag_supported`) allows m ≤ 512 only on SM103; `models/muse_spark.py:815` does the same for the pooler.
  - Enable SM90 (H200 has multicast: "multicast = True", SR startup log) for n ∈ {4096, 8192}, m ≤ 512, if a box A/B shows the gathered column-parallel GEMM beats the replicated 67 MB read.
  - −0.35 to −1.5 ms per verify step → **+1.3 %**.
  - This is an upstream path, so its PR story is easy. The risk is that the multicast-gather cost at m = 128-256 on H200 is unmeasured.

### D3. Smaller levers and non-levers

- **L5, fused router** (8 < T ≤ 256): replace the 6-kernel hi/lo chain in `MuseSpark1xRouter.forward_split2` (`models/muse_spark.py:240`) with one kernel: BF16 hi + lo MMA, FP32 accumulate, top-8. Team rule N1 holds: the router stays FP32 at T ≤ 8. **+0.5 %**.
- **L6, AR fusions.** Push WGS's partial sums straight into the CustomAllReduceV2 workspace (the SM100 `FinalizePushWorkspace` idea), and fuse AR with the next norm (`all_gather_norm_residual` exists). Respect team rules O1/N2: no norm before the full reduction. **+0.7 %**.
- **L7, KV capacity at c32.** Two options:
  - Muse's defaults turn `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` off (`arg_groups/muse_spark_hook.py:24`; upstream default True, `environ.py:728`). So the SWA pool keeps all ~80k tokens of every running request, and only ~20 conversations fit at c32. Freeing out-of-window slots is lossless in principle, but Meta's reference launcher chose False for an unknown reason.
  - Alternatively, spend the unused +2 GB on KV with `--mem-fraction-static`, a flag that is not denied. That competes with L1's scratch and adds no engineering, so it is low priority.
  - c32 ratio vs c16 is +1.8 % ours / +3.2 % stock, which bounds this lever at about **+0.9 %**.
- **L8, prefix-cached tokenization** at c1: `managers/tokenizer_manager.py` + `entrypoints/openai/serving_chat.py`. The 86 ms per turn is a residual, not a measurement. **+1.1 %**.
- **Not levers:**
  - mixed verify + prefill batches: CLAIMED +3-8 % at c16/c32, but a scheduler + DFLASH rewrite, out of reach in 6 days;
  - `--chunked-prefill-size`: no gain once the MoE work per token is fixed;
  - any W4A4 / FP8-activation MoE backend: **RULE-BREAK** (precision), so it is only sized here: prefill MoE would roughly halve again;
  - two-batch overlap for decode: refused by v2d's single scratch.

---

## E. Ranked plan for the remaining ~6 days (closes 2026-11-20 08:00 UTC)

**Constraints.**
- Stage-4 checks waited ~15 h in the queue (KB:447).
- 1 scored run per day.
- Each new byte state needs stages 1-4, and a box GO for stages 2b + 3 (~15 GPU-min).
- So realistically two new patches can reach the board: v2e and v2f.

**Timeline.**

| when | what |
|---|---|
| Nov 14 | Build **v2e = v2d + L1**, plus a one-line `[fast-moe] N/62 fast` summary logged after CUDA-graph capture, where the judge's cut log keeps it. Stage 1 locally. Prepare the H200 job: stages 2b + 3 + the prefill-MoE microbenchmark (T = 753 / 3,012 / 16,384; v2d WGS vs stock Marlin vs v2e; real-weight slices). |
| Nov 15 | H200 start (Yannic's GO). Then `okc serve check --users 16`: comparable with 392431a0's 1.119 and the lowest noise (spread 0.27 %). Pass if `at_stock_point` ≥ ~1.25, no `ttft_over` and memory within +2 GB. |
| Nov 16 | Scored run of v2e (CLAIMED expectation ~1.29-1.33). In parallel, build **v2f = v2e + L2 + L3 + L5**. |
| Nov 17 | v2f stage 1 → H200 start → `okc serve check --users 32`. c32 is the most prefill-bound rung, and the check reports stock's c32 TTFT, which pins stock's P1. |
| Nov 18 | Scored run of v2f, if its check beats v2e at c32 by more than the noise. |
| Nov 19 | Final scored run of the best, submitted by ~12:00 UTC so a 15 h queue still lands before 08:00 UTC on Nov 20. Keep one check in reserve. |

**Order of stacking.** L1 first: it is the largest lever and the one most covered by MEASURED data. Then L2 (structural, but the comm is unmeasured), then L3 and L5 (small, low risk). L4, L8 and L9 only if a builder is idle: they move c1 or later turns, and c1 is noisy.

**Missing measurements, ranked by how much they would change the ranking.**
1. **v2d's prefill MoE time at T = 16,384 on the 297e54fd image** vs stock Marlin and vs L1, on real weights. A 9 ms baseline would cut L1 from +18.6 % to ~+7 %; 11.3 ms confirms it. The TTFT ratio of 1.01 says v2d ≈ stock (DERIVED), but neither absolute value has been measured on this image. Cheapest: one H200 start piggybacked on v2e's stages 2b + 3, ~5-10 GPU-min, no extra start.
2. **The fast-layer count in the judge run.** It explains the 0.60 realized c1 factor and sizes L4. Cheapest: the log line in v2e (zero extra cost).
3. **The real per-step split at c16/c32** (drafter, sampling, comm, CPU). Only an 8-GPU trace gives it. Not available; decode levers stay CLAIMED.

---

## F. What I could not determine, and why

1. **The per-step verify split on a real 8-GPU node.** No trace exists. Comm, the drafter (5-layer DFlash2 + candidate selector) and sampling are CLAIMED. The 1-GPU rehearsal (CP) has synthetic weights, 8× the MoE routes, no comm, and probably shorter contexts.
2. **The 10-14 % "rest" at c4-c32.** Tail when slots finish at different times, desync, KV thrash at c32, CPU stalls: aggregate metrics cannot separate them. It is also where P1 could be larger (up to 6.4 s).
3. **Absolute prefill times on the 297e54fd image.** The prefill-board baselines are SGLang at the older kernel-track image. The Marlin rework could change the absolute MoE time. Only the ratio (TTFT 1.01×) is measured on the new base.
4. **Whether every (layer, rank) runs the fast path in the judge run.** The returned log is cut before the summary (KB:436).
5. **The judge's exact per-rep frontier pairing.** Log-log interpolation of the means fits within 1 %.
6. **Busy clocks on the judge node** (power cap). The only clock data is from the 1-GPU rehearsal.
7. **CPU tokenization cost per turn.** 86 ms is a residual, not a measurement.
8. **Why Meta set `FREE_OUT_OF_WINDOW_SLOTS=False` for Muse.** No comment in the source.
9. **The first-turn length distribution** ("varied"). It moves the P1 inference by about ±7 %.

---

## G. Method notes

- The phase model is additive because SGLang runs prefill before decode and both use the whole GPU. With `prefill_decode_interval` = 0 (SR log), decode waits during prefill: there is no overlap.
- v2d's admission is per layer, not per T: an admitted layer runs WGS for every call. Prefill runs as `ceil(T/384)` launches (patch.diff:2441-2468). A rejected layer runs stock Marlin for every T. No T range is left to stock on admitted layers.
- Rows in `headroom.json`:
  - `score_points` = the change of the four-ratio geomean (1.12504) if that one gap closes at that one rung; lever rows give the lever's whole-score effect.
  - Reference rows hold per-op MEASURED and DERIVED times (`unit` says which).
  - `meta.params` lists every model input with its label and basis.
- Do not size serving levers from per-op kernel ratios alone. At c1 only ~60 % of the op-level MoE saving reached the wall; at c4-c32 the model under-predicts the measured gain by 8-28 %.
