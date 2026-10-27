# Second opinion — `IDEAS_prefill_2026-10-27.md` (independent verification, 2026-10-27)

Scope: the 14 ideas for `muse_prefill_layer` (off the overall board — kept proportionate: I verified the top four
properly and the long tail by code/history grep only). Read-only; the only file written is this one. No GPU, no `okc`.
Source of truth used: `problems/prefill_layer/r10/profiles/cand_r10_f4.d60fc443fc794011.{txt,json}`,
`problems/prefill_layer/{TASK.md,reference.py,NOTES.md}`, `problems/prefill_layer/r10/cand_r10_f4.py`,
`problems/attention_decode/{NOTES.md,DESIGN_r9_prior-art.md}`, `h200/replica_core.py`, `problems/moe_w4a16/NOTES.md`.

---

## 0. The headline: the scoring model is wrong, and every "%" in the list inherits the error

The list says "the judge's headline is the geometric mean over the 8 scored shapes ... verified".
**It is not.** TASK.md says so in words ("the geometric mean, over **loads**"), the repo's own judge replica says so in
code (`h200/replica_core.py:645`: *"Problem speedup = geo-mean over loads of (sum_w SGLang) / (sum_w ours)"*), and the
number settles it. The profile's 8 cases carry three distinct `load` values (`"turn 1"`, `"turn 4"`, `"first turn"`);
the weighted per-load sums are

| load | SGLang µs | ours µs | ratio |
|---|---|---|---|
| turn 1 (46·b1_s + 16·b1_f) | 70 533.6 | 52 767.6 | 1.3367 |
| turn 4 (46·b4_s + 16·b4_f) | 237 555.2 | 163 762.7 | 1.4506 |
| first turn (16·c0 + 138·s32k + 16·f32k + 16·f64k) | 3 351 798.0 | 2 066 358.7 | 1.6221 |

geomean over those three = **1.4651545**; fed the profile JSON's exact ns into `replica_core.aggregate` it returns
**1.4651541444173557 — bit-identical to the judge's `summary.speedup`**. The list's 8-shape equal-weight model gives
1.4653325, i.e. it agrees only to 1.2e-4 by coincidence. Its rejection of the load model ("gives 1.4438 and does not
match") is a miscalculation — no formula I can find produces 1.4438, and the correct one reproduces the judge exactly.

**Corrected marginal value of 1 µs saved** (d ln geo/dΔ = (100/3)·w / *our* load time, %/µs):

| shape | correct %/µs | list %/µs | list/correct | share of sensitivity |
|---|---|---|---|---|
| t1_s (b1 sliding 753) | 0.029058 | 0.016893 | 0.58 | **53.0 %** |
| t1_f (b1 full 753) | 0.010107 | 0.010678 | 1.06 | **18.4 %** |
| t4_s (b4 sliding 753) | 0.009363 | 0.005528 | 0.59 | 17.1 % |
| t4_f (b4 full 753) | 0.003257 | 0.003347 | 1.03 | 5.9 % |
| ft_c0 (16K, ctx 0) | 0.000258 | 0.001113 | **4.31** | 0.5 % |
| ft_s32k (16K sliding) | 0.002226 | 0.001251 | 0.56 | 4.1 % |
| ft_f32k (16K full) | 0.000258 | 0.000883 | **3.42** | 0.5 % |
| ft_f64k (16K full) | 0.000258 | 0.000710 | **2.75** | 0.5 % |

Consequences, in order of how much they change the list:

1. The two 753 shapes are worth **1.7× more** per µs than the list says, not less; the 16K shapes except s32k are worth
   **2.7–4.3× less**. "1 µs at 753 = 24× 1 µs at f64k" is actually **113×**. "The four ft shapes hold 10 % of the
   sensitivity" is actually **5.5 %** (the two 753 shapes hold 71 %).
2. Every gain number moves. I recomputed all of them exactly (not linearised) by rebuilding the three load sums; the
   table in §2 gives the corrected value beside the claimed one.
3. Relative improvements are what count, not absolute µs: 1 % off the `turn 1` load is +0.333 % of the score, and the
   same for `turn 4` and `first turn`. So the ft_s32k case (weight 138) is the *only* 16K shape whose per-µs value is
   within 10× of the 753 ones.
4. Noise: the judge's CI is ≥ ±1.5 % and the t1/t4 router draws move the geomean ±3 %. Under the corrected model
   **P8, P9, P10, P11, P13 are all inside one run's noise** — they cannot be confirmed by a single check, only by a
   paired in-layer A/B on H200.

---

## 1. Answers to the specific questions

### (a) P2 — packed `ex2.approx.f16x2` + "no running max": is it legal, and is it safe?

**The packed-exp half is refuted by hardware, and the record is in the repo.** The other list is right; the file's
claim ("2 exps per MUFU issue → the exp budget halves") is false on sm_90a:

- `problems/attention_decode/NOTES.md:113-115` — *"ex2.approx.f16x2 / bf16x2 on sm_90a = 2 x MUFU.EX2.F16 + PRMT
  (local cuobjdump): no packed MUFU, so FP16x2 exponentials cannot halve the XU work (only add conversions)."*
- `problems/attention_decode/DESIGN_r9_prior-art.md:376-378` — under "Parked or rejected": *"It saves no MUFU work:
  `ex2.approx.f16x2` lowers to 2 MUFU.EX2.F16 on sm_90a ... It also lowers the S precision below FA3's fp32, which is
  the integrity line."*
- `problems/attention_decode/DESIGN_r9.md:234` ("2 MUFU per f16x2 on sm_90a [L]"), `dev/research/attention_opus.md:310`
  and `:352`, `dev/research/hypotheses_attention_decode.md:370`.

This is the same GPU and the same instruction, so it transfers. The list's "there is no `ex2.approx.f16x2` anywhere in
the tree" is true only of *code* — the refutation lives in the notes above, which the idea did not read.

**Rules.** The rule text does not forbid a faster softmax: `problems/prefill_layer/TASK.md` constrains the KV cache
(FP8), the queries ("E4M3 ... and no coarser") and "BF16 wherever SGLang's kernel keeps BF16"; P is an in-register
intermediate, and `reference.py:655-658` measures the *output* against 2.5× the reference's own FP8-query error
(clamped to [0.03, 0.15]). fp16 exp (≈5e-4 relative) is 10–100× inside that. So f16 *P* would pass the checker. That
said, `DESIGN_r9_prior-art.md:378` calls f16 S "the integrity line" — a review-risk flag, not a rule violation.
Verdict on rules: **passes**, with the caveat that a reviewer may read fp16 S as "lower precision than SGLang's
kernel". Verdict on speed: **wrong**.

**Numerics of "no max".** Dropping the running max is exact algebra (softmax is shift-invariant) and underflow-safe,
but the *justification* in the list is wrong: "|logit| ≤ 448²·64·scale ≈ 34 with the given `sm_scale`". With
`sm_scale = 64^-0.5` that bound is 448²·64·0.125 = **1.6e6**, not 34 — the stated arithmetic is off by 4.7e4, and
exp2 overflows fp32 at 128 (fp16 at 16). In practice the logits are ~O(10) here (unit-RMS keys, rmsnormed q), so it
would not overflow — but it is *not* "provably bounded", and the `dist outliers` test plus the 5th (q_len 4096) test
are exactly the places a proof-by-observation breaks. The safe form of the same idea is already in the decode track's
shipped kernel: *"keep the running max unless a row's tile max exceeds it by > TAU"* (`problems/decode_layer/
cand_o10k_cz_frozen.py:8424`), i.e. lazy max with a guard, not "no max".

**Is the gain there at all?** No, not the claimed one. If the running max disappeared entirely, you still pay the exp:
the MUFU exp floor is 61–67 % of the measured attention time, so **even a perfect kernel that leaves only the exp gives
+4.62 % geomean** (my exact recompute: attention → exp bound on the five full-layer shapes). The list claims +7.31 %
from −35 %, which sits *above* that ceiling — impossible without the (refuted) packed exp. Removing the max saves one
FADD per element at best (the FMA becomes a multiply) plus ~0.5 FMUL/element of accumulator rescale, i.e. single-digit
% of the attention kernel → **+0.3…1.0 % geomean**, and only after building a from-scratch sm90 attention kernel (FA3
is a prebuilt in-image binary, `sglang.flash_attn` — `cand_r10_f4.py:65`). The list's own kill test ("no-max alone
≥ 10 %?") is the right instinct but is not a 10-minute H200 item: it needs a rebuilt FA3 template set, and SGLang JIT
in `prepare` is forbidden.

### (b) Scoring model → see §0. No, it is not the geomean over 8 shapes; yes, the load model reproduces 1.46515 exactly.

### (c) P1 — `_dequant_p_kernel` size and the "wider copy"

- **331.9 / 441.8 / 373–407 µs is per *timed call*, not per launch.** The profile row reads `calls 2` and the GPU time
  is the sum of both launches (`331.9/2496.4 = 13.3 %` ✓). The two launches are `_dequant(scratch13)` and
  `_dequant(scratch2)` (`cand_r10_f4.py:1005-1006` and `802-803`); they are byte-split 2:1
  (`w13` = 8192×4096 bf16 = 67.1 MB/expert, `w2` = 4096×4096 = 33.5 MB/expert), so at t4_s it is ≈221 µs + ≈111 µs.
  "Per call" is correct in the sense of *per `kernel_fn` call* (the root `NOTES.md:573` and OVERHEAD_SWEEP item 10 use
  it that way); it is **not** 331–442 µs per launch. The list uses the sum, which is the right quantity to remove, so
  its gain arithmetic is unaffected — but "the dequant alone is 331.9 µs" should say "both dequant launches".
- The list's byte model only closes for ~8 hot experts: one hot expert is 100.66 MB written (bf16) + 28.3 MB read
  (NVFP4) = 129 MB, so 331.9 µs at 3.0–4.0 TB/s ⇒ 8–10 experts, matching its "≈0.8 GB write". The same table's
  "15 experts touched / 425 MB NVFP4" is the *touched* set, not the dequantized one — the dequant runs only on experts
  above the bucket's threshold (`_hcnt_kernel`, thr 128 at 16K and 256 at 3012; at 753 F4 uses all-ckw, thr 2^20, and
  no dequant at all). Two different sets are being mixed in one table; the µs figure is the trustworthy one.
- **No wider weight copy is created by P1** — it dequantizes into registers, which is exactly what
  `problems/prefill_layer/TASK.md:88` allows ("Dequantizing inside your kernels is fine"). P1 is *cleaner* than the
  status quo on this axis: F4 allocates a **3.0 GiB bf16 scratch** for all 32 experts in `prepare`
  (`cand_r10_f4.py:4643-4645`: 32×8192×4096×2 + 32×4096×4096×2 = 2.15 + 1.07 GB) and rewrites the hot part of it every
  call. If P1 lands, that allocation and its prepare-time fill (line 4646-4647) should be deleted, which also takes cost
  out of `prepare` (F4 is at 96–137 s).
- One inconsistency to fix in the text: the mechanism says "TMA-loads ... into smem", but the repo already measured
  TMA/bulk/mbarrier (`ckw2`) as *slower* than the cp.async ring (R10-4: 221/345 vs 201/312 cold-alone). The fused
  kernel should be the shipped `ckw_pass` task loop with a bigger task, not a new ring. The list says this elsewhere
  ("do not rebuild the ring") and contradicts itself here.

### (d) "KPS2/MINB2 never measured" and "cand_r10_lab4.py ready"

**KPS2 was measured, and MINB2 was measured and lost.** Both claims are wrong as written, and both prior results are
directly load-bearing for P4/P12:

- **KPS2 — R10-1** (`problems/prefill_layer/NOTES.md:764-771`, run `9b84f29ef6794fb6`, the r9 lab4):
  *"ck KPS2 (2,3) best: 215/287/241/252 us (−10 % vs F2's ck pair, beats fx at 753#1 and 3012)"* and in-layer
  *"ck KPS2 thr 256 at 753: 813/823/819 vs tbl 832/846/825 (−1.3..−2.7 %)"*, concluding *"a cheap F3 = F2 + ck KPS2 pair
  ... is ~+1 %"*. That is a 4× cold-alone→in-layer discount, measured, on the same task structure. It is the ck
  (mma.sync) pair rather than the ckw (wgmma) pair, so "ckw KPS2 never measured" survives — but the number a ckw KPS2
  would have to beat is **+0.36…0.54 % geomean**, not +1.29 % (P12) and certainly not +5.75 % (P4).
- **MINB2 — R9-3** (`NOTES.md:696`, run `7875088342154598`): *"minb2 (128 regs, 48 B spill) 472/461/455/472"* against
  fx b256 197/321/347/315 — a **2.4× regression** with a 48 B spill. The r10 lab4 pairs are different
  ((2,1,64,4)/(2,1,32,6), 0 spills, ≤128 regs), so they are worth one launch — but the prior is strongly negative.
- **lab4 "ready" is true.** `r10/cand_r10_lab4.py` sha256 = `86823286cd7c…`, matching `NOTES.md:921/933`; the sm_120
  twin smoke-ran the full prepare + LAB (53 s, self-test ok for all 5 timed pairs) and the sm_90a ptxas pass shows 14
  kernels / 0 spills. Timed path = F4's table, so a check cannot regress the row. It has genuinely never been launched.
  What the notes *do not* support is the expected size: the decision rule is "in-layer 1x753 beats F4 on all 3 seeds AND
  MoE-alone ≥ 5 %", and the same-shaped experiment on ck landed at −1.3..−2.7 % in-layer.

---

## 2. Per-idea verdicts, corrected gains

Corrected gain = exact geomean recompute of the idea's *own* stated µs/percentages under the 3-load model (so the
column isolates the model error; where the idea itself is wrong I say so in the verdict).

| # | verdict | claimed | corrected | what changes |
|---|---|---|---|---|
| **P1** fused NVFP4 W4A16 grouped GEMM | **PARTLY** (code facts ✓, rules ✓, history ✓; 16K leg overstated, "TMA" inconsistent, "15 experts" vs "0.8 GB" inconsistent) | +16 % (range +8.3…+22.7) | **+18.3 %** at −40/−25/−30; **+13.4 %** at 753 −20 % / t4 −25 % / 16K −30 %; **+6.30 %** floor (dequant box deleted, GEMM unchanged, up from +4.75); bucket-isolated 753 +8.28, t4 +4.56, 16K +4.50 | 753 is worth 44 % more than the list thought, 16K 30 % less; the floor is bigger than most of the list |
| **P2** packed f16x2 exp + no max | **WRONG** (hardware) + **RULE-RISK** (f16 S) | +7.31 % (−35 %) | ceiling **+4.62 %** for any exp-bound-only kernel; realistic **+0.3…1.0 %** | packed exp does not exist on sm_90a; −35 % is above the physical ceiling |
| **P3** 16K grouped-GEMM schedule 492→700 TF | **VERIFIED** on the fact (1510 GF/3071 µs = 492 TF; lab 755/781 TF at NOTES:256-257) | +4.02 % | **+5.95 %** | ft_s32k carries weight 138, so 16K MoE work is worth more per µs than the list's flat model; but this is the same money as P1's 16K leg |
| **P4** 753 all-expert W4A16 + KPS2/MINB2 | **PARTLY / ALREADY-TRIED** (KPS2 R10-1; MINB2 R9-3 lost 2.4×) | +5.75 % (−40 %), +1.29 % (−10 %) | +8.28 % (−40 %) but the realistic −10 % variant is **+0.36…0.54 %** (KPS2 in-layer precedent) | the -40 % at 753 assumes 700 TF at M=753, which is precisely what ckw has never reached |
| **P5** boundary 24→16 B/elt | **PARTLY** — good byte math, wrong host kernels | +1.87 % | **+2.05 %** | split: 16K leg +0.85 %, t4 +0.66 %, 753 +0.51 % — the 16K shapes are *not* where this idea lives. And *neither* fusion target is fusable as written: `a` comes from the o-proj `F.linear`/nvjet and `f` from `F.linear(moe, unpooler)` (`cand_r10_f4.py:4344`), both cuBLASLt — `_wsum` does **not** hold `f`. Both legs mean writing our own dense GEMMs (the repo's own: 660–790 TF). One leg only = +1.01 % |
| **P6** per-shape cuBLASLt algo matrix | **PARTLY** — premise mis-stated ("one TUNED table for 5 calls" does not exist; the dense calls use the default heuristic) | +1.82 % | +2.01 % | enumerating algos needs ctypes/`load_inline` against libcublasLt inside `prepare`; S effort is optimistic. Best single target is still t1_f's splitK pair (73.4+3.8 µs for a 29 µs floor) |
| **P7** K1→K2 per-expert pipeline | **VERIFIED** (nsys item exists; R10 measured ~70 µs total overlap as the warning) | +1.95 % | **+2.73 %** | 16K-only work is worth more than the list's model; still needs the timeline first |
| **P8** `_wsum` into K2's epilogue | **PARTLY** — byte paragraph is off by 8× | +1.01 % (−100 %) / +0.66 % (−65 %) | +1.09 % / +0.78 % | `y` is `[routes,4096]` in sorted order, not `[T,8,4096]`: 22500·4096·2 = 184 MB, not 137 MB (the list dropped the 8 routes); the round trip is ≈368 MB ≈ 97 µs of the 137, so −65 % is still fair. K2's epilogue is quack's *default* one, G1 is the custom one — effort M, not S |
| **P9** 16K glue consolidation | **VERIFIED** as arithmetic (+0.09 %) | +1.12 % | +0.09 % alone | the list already says "+1.12 % only in combination with P5"; true, and no longer separable since P5's legs need custom GEMMs |
| **P10** per-shape FA3 re-sweep | **ALREADY-TRIED — premise false** | +1.15 % | ≤ +0.2 % | `TUNED` is **already per shape**: `('attn','full',16384,32768/65536)` and `('attn','full',3012,80000)`, keyed by `(layer, T bucket, ctx bucket)` (`cand_r10_f4.py:4369-4374`, `5170`), and `_tune_attn` already sweeps `num_splits {0,1} × pack_gqa {None,T,F} × fa3c` over exactly the 8 `ATTN_CASES` (`:181-183`, `:4891-4921`). Only `num_splits ∈ {2,4,8}` is missing |
| **P11** qkpost/RoPE into attention, KV from the qkv epilogue | **PARTLY / likely misread** | +0.42 % | +0.83 % if the µs are real | the cited "`_qkpost` 25 µs at t1_s, 6.8 at t1_f" are the profile's *flash* row (25.0) and *FlashAttnFwdCombine* row (6.8/7.0) — qkpost is not in the top-12 rows of either profile. Re-derive from the JSON before scheduling |
| P12 KPS2/MINB2 alone | **ALREADY-TRIED** (see (d)) | +1.29 % | +0.36…0.54 % | same lab, same launch cost |
| P13 router+align+`cnt.zero_` | VERIFIED as arithmetic | +0.26 % | +0.26 % | below one run's noise |
| P14 PDL/stream order | VERIFIED (227 µs at ft_c0) | 0…+0.5 % | 0…+0.3 % | agree with the list's own "expect nothing" |

### Structural checks that changed

- §4 "bounds" (component → 0 everywhere), recomputed: MoE **2.8379** (+93.7 %, list 2.6330/+79.7), dense **2.0773**
  (+41.8, list 2.0571/+40.4), attention **1.7009** (+16.1, list 1.8734/**+27.8**), boundary+glue **1.5726** (+7.3,
  list 1.5688/+7.1). **The attention bound is 12 points lower than the list thinks**, which is the same fact as the P2
  ceiling: attention cannot carry a 2.03 row.
- §4 stacks, recomputed: A 1.6809 (list 1.6117), B 1.7644 (1.7396), C 1.8076 (1.7779), D 1.8528 (1.8170),
  S1 1.8223 (1.8403), S3 1.9168 (1.9267), S4 1.9365 (1.9524), S6 1.9570 (2.0134). So "stack S6 ≈ the leader" is wrong:
  **everything in this list, at its own optimistic numbers, reaches 1.96 — still 3.5 % short of 2.0252.** The leader
  has something this list does not.
- Verified code/history facts I checked and found correct (worth keeping): `ckw` worst rel 4.95e-3 and −13…−19 % MoE at
  753 (R10-4), `ckw2` 221/345 vs 201/312 (R10-4), `cp.async`+`.L2::cache_hint` illegal instruction (R10-6), quack
  `gemm_w4a16` 0.89 TB/s at M64 (NOTES:261), pre-gather won at 753/3012 but lost at 16K (R8-4: 2171-2184 vs 1999),
  `rc` boundary 839.6 → 927-955 / 168 → 184 / 51 → 56 (R8-1), `deqside` 2731.7 vs 2732.6 (R4 L1), FA3 knobs are exactly
  `num_splits`/`pack_gqa`/`fa3c`, quack lab 755/781 TF. One mis-citation: the sentence *"the fix is a fused W4A16 GEMM,
  not prepare-time dequant"* is from the **repo-root `NOTES.md:573`** (OVERHEAD_SWEEP), not
  `problems/moe_w4a16/NOTES.md`; and "the 753-token shapes hold 68 % of sensitivity" is 71 %.

---

## 3. Recommended shortlist (ranked, with venue)

1. **P1 as "kill the dequant box", not as "write CUTLASS mixed-input" (priority P1).** The measurable floor is
   **+6.30 %** (delete both dequant launches at t4 + 16K, GEMM unchanged) and it needs no new numerics: extend the
   *shipped, H200-validated* `ckw_pass` to the 3012 and 16K buckets and drop the 3.0 GiB scratch. The full +18 % needs
   ~700 TF at M=753 and at 16K's grouping, which is a research programme. Venue: H200 dev session (one slot: `ckw` with
   all-expert tasks at 16K, measure `_dequant_p_kernel` gone + MoE alone), then one `okc check`.
2. **P4-lab = launch `r10/cand_r10_lab4.py` (priority P2, 10 min, already built).** Free information (timed path is F4's
   table). Expect +0.4-0.5 %, not +5.75 %; the value is PR1/PR2 (does the ring or the decode bind) which also tells you
   whether P1's 753 leg can ever reach 700 TF. Venue: `okc check` (one, from the H200 session; read the LAB lines from
   `log_tail`).
3. **P3 probe (priority P2).** One ncu of `..._q_g1_...` at ft_c0 answering "492 TF or ~700 TF, and what is the L2 hit
   rate". If 492 is a grouping artefact, +5.95 % is real; if not, P3 dies and P8/P7 remain. Same slot as O3's nsys.
   Venue: H200 dev session.
4. **P5 cheap half only (priority P2/P3).** The boundary pair is at 3.9 TB/s (824.9 µs in-profile; the list's 849 is the
   839.6 µs micro-bench) — the only lever is bytes, and the byte math is right, but both fusion hosts are cuBLASLt
   calls. Do the `f`-side *micro* first (T=16384, −4 B/elt) to see if a fused epilogue is worth owning the GEMM; that
   -17 % on the pair (one leg) is +1.01 % geomean. Venue: H200 micro.
5. **P7 (priority P3).** nsys per-expert K1-end/K2-start at ft_c0 — no code change for the measurement, and it shares
   the O3 timeline slot. Corrected ceiling +2.73 %.
6. **P6, keep as insurance (priority P3).** One `prepare`-time `cublasLtMatmulAlgoGetHeuristic` sweep, but budget for the
   ctypes/`load_inline` plumbing and expect the default heuristic to be within a few % on most shapes. t1_f's splitK
   pair is the one call worth fixing.

## 4. Dropped (with reason)

- **P2 (both halves).** f16x2 exp does not exist on sm_90a (three independent in-repo records). "No max" is ≤ 10 % of one
  kernel → +0.3…1.0 %, requires a from-scratch sm90 attention kernel (L), and its stated logit bound is off by 4.7e4.
  The whole idea's ceiling (+4.62 %) is below what P1's floor (+6.30 %) delivers for far less work. Revisit only if a
  future round already owns an attention kernel for another reason.
- **P10.** The premise is false — the FA3 config is already per shape and already swept on exactly the 8 scored cases.
  Only `num_splits ∈ {2,4,8}` is unexplored, worth ~0.2 %, inside the noise.
- **P12 as a standalone, and P4's −40 % as a near-term target.** KPS2 measured −1.3..−2.7 % in-layer; MINB2 measured
  2.4× slower. Fold both into the lab4 launch (item 2) and judge them on the measured in-layer number.
- **P11.** Built on a misread of the profile (flash/combine rows labelled qkpost). Re-derive before spending anything.
- **P9, P13.** +0.09 / +0.26 %, below one run's noise; do them opportunistically inside P5/P6 work.
- **Long shots L1-L10.** I agree with the list's own verdicts, and L1 dies with P2 (packed f16x2). L5/L6 remain invalid
  (precision; L2 residency). Note L10 is largely moot: hdim-64 FA3 is the only kernel in use.

**Bottom line.** The list's *strategy* survives the correction — the score is 71 % in the two 753-token cases, the MoE
is the only component big enough to move it, and P1 is the right first bet. Its *numbers* do not: the model was wrong,
P2's headline is impossible, P10 is already done, KPS2/MINB2 are already measured, and its own best-case stack tops out
at 1.96 against a leader at 2.03. The single most valuable change to the plan is to re-scope P1 as "delete the dequant
box with the kernel we already validated" (+6.3 % floor) instead of "write a new W4A16 GEMM" (+18 % maybe).
