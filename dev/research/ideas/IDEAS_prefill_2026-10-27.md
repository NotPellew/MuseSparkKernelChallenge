# Prefill (`muse_prefill_layer`) — 14 ranked ideas, 2026-10-27

Read-only research pass. No GPU, no `okc`, no source edits. Everything below is arithmetic on
`problems/prefill_layer/r10/profiles/cand_r10_f4.d60fc443fc794011.txt` (the 1.4652× run) plus the rule text in
`problems/prefill_layer/TASK.md` and the measured history in `problems/prefill_layer/NOTES.md` (rounds 4–10).
The only file this pass writes is this one.

---

## 0. Read this first

**The one number.** Base row 1.4652 (r10/cand_r10_f4). Leader 2.0252. `to_first` = **1.3822×**, i.e. the row has to
get **+38.2%** on the geomean. Nothing single-kernel does that (§4 bounds): the gap is roughly
"fused W4A16 MoE (+16%) + a real attention-softmax cut (+7%) + dense/boundary/glue (+5–8%)".

**How the gain numbers in this file were computed (reproducible).**

| shape | sglang µs | yours µs | ratio | value of 1 µs saved |
|---|---|---|---|---|
| t1_s (b1, sliding, 753) | 1027.34 | 739.94 | 1.3884 | **0.01689 %** |
| t1_f (b1, full, 753) | 1454.75 | 1170.65 | 1.2427 | **0.01068 %** |
| t4_s (b4, sliding, 753) | 3449.58 | 2261.19 | 1.5256 | 0.00553 % |
| t4_f (b4, full, 753) | 4929.66 | 3734.25 | 1.3201 | 0.00335 % |
| ft_c0 (ctx 0, full, 16K) | 19106.67 | 11231.46 | 1.7012 | 0.00111 % |
| ft_s32k (sliding, 16K) | 16688.10 | 9988.11 | 1.6708 | 0.00125 % |
| ft_f32k (full, 16K) | 21572.88 | 14152.42 | 1.5243 | 0.00088 % |
| ft_f64k (full, 16K) | 24872.96 | 17616.09 | 1.4119 | 0.00071 % |

`value = 100 / (8 · t_shape)` — the judge's headline is the **geometric mean over the 8 scored shapes**
(verified: the 8-shape geomean of the table above is 1.46533, the judge printed 1.46515; the "per load, weighted by
46/16" reading of TASK.md gives 1.4438 and does **not** match, so per-shape equal weight is the right model).
Every "%" below is `geo(new) / 1.4652 − 1` computed exactly from these eight numbers, not a linearisation.

**What that table means, bluntly.**

- 1 µs at 753 tokens on the sliding layer is worth **24×** what 1 µs at ctx 64K is worth. The two 753-token shapes
  hold **68% of the score's marginal sensitivity** in 3% of its wall time; t4 holds 22%, and all four ft shapes
  together hold 10%.
- The 16K shapes only matter in **milliseconds**: the four ft shapes are ~88% of the wall time but you need ~3 ms on
  each of them to move as much as 200 µs at t1.
- Everything below is therefore ranked on *sensitivity × headroom*, not on "which kernel is biggest".
- Noise: t1/t4 router draws move the geomean ±3% run to run, and each run's CI is ≥±1.5%. Treat any estimate under
  ~1.5% as inside the noise until it is measured twice.

**Where the 60.9 ms (sum of the 8 shapes) actually goes** — scored µs, profile × (yours/total):

| shape | MoE (GEMM+dequant+ck+wsum) | dense | attention | boundary+glue | other |
|---|---|---|---|---|---|
| t1_s | **452.7** (61%) | 195.1 (26%) | 30.0 | 51.7 | 10.4 |
| t1_f | **448.8** (38%) | 252.2 (22%) | 397.8 (34%) | 59.9 | 0 |
| t4_s | **1289.4** (57%) | 695.8 (31%) | 59.8 | 145.3 | 70.9 |
| t4_f | **1419.8** (38%) | 675.8 (18%) | 1369.8 (37%) | 174.6 | 59.8 |
| ft_c0 | **5168.7** (46%) | 4118.5 (37%) | 892.4 | 918.5 | 133.1 |
| ft_s32k | **4470.9** (45%) | 4094.7 (41%) | 301.4 | 929.1 | 190.0 |
| ft_f32k | **4735.9** (33%) | 4133.9 (29%) | 4198.5 (30%) | 944.8 | 138.5 |
| ft_f64k | **4799.7** (27%) | 4141.2 (24%) | 7548.4 (43%) | 935.2 | 189.4 |

Headroom against the physical floor (`yours / judge floor`): t1_s **2.88×**, t1_f 2.36×, t4_s 2.18×, t4_f 1.87×,
ft_c0 2.04×, ft_s32k 1.76×, ft_f32k 1.84×, ft_f64k 1.79×. The two worst shapes are the two 753-token ones — and they
are also the two that pay the most per µs. That is the whole strategy in one sentence.

---

## 1. Ranked top 10

| # | idea | shapes it helps | est. geo | effort | tried before? | test venue |
|---|---|---|---|---|---|---|
| **P1** | Fused NVFP4 **W4A16** grouped GEMM, dequant in-register in the mainloop; kills `_dequant_p_kernel` + its BF16 scratch, and replaces quack-bf16 + ckw with one kernel at every bucket | 753, 3012, all 16K | **+16%** (range +8…+23%) | L | dequant *fusion* never; the pieces (ckw decode-once, quack grouped) yes — R10-2/R10-4 | H200 first (ncu + micro), then `okc check` |
| **P2** | Attention softmax cost: packed `ex2.approx.f16x2` + no-running-max in the FA3 inner loop (full-layer shapes run at 58–67% of the MUFU exp bound) | t1_f, t4_f, ft_c0, ft_f32k, ft_f64k | **+7.3%** (−35%) to +11.1% (−50%) | L | FA3 *config* is exhausted (R9/R10 `TUNED`, `fa3c`, `pack_gqa`); the *math* was never touched | H200 (needs a real GPU to tune); local = correctness only |
| **P3** | Grouped-GEMM schedule recovery at 16K: quack varlen runs at **492 TF** in situ vs 755–781 TF in-lab — contiguous/DeepGEMM-style grouping, padded M, one expert per CTA group | all 16K | **+4.0%** | M | quack swizzle/layout tuning lost (R4 L1, R6); the *grouping strategy* never tried | `okc check` (whole-shape) |
| **P4** | 753-bucket MoE: one fused all-expert W4A16 kernel, 2 CTA/SM, 2 k-steps per pass (the already-built `r10/cand_r10_lab4.py` KPS2/MINB2 probes, then a v2) | t1_s, t1_f | **+5.75%** (at −40%) | M | ckw v1 shipped (R10-4: −13…−19% MoE); ckw2 TMA/WS lost; **KPS2 and MINB2 never measured** | `okc check` (lab4 is ready, unlaunched) |
| **P5** | Boundary pair: 24 → 16 B/elt by writing `h` in the o-proj epilogue and folding boundary-2 into `_wsum`'s epilogue | all 8 | **+1.87%** (at −33%) | M | "rc" (recompute `s1`) lost on H200 (R8-1); *epilogue fusion* is a different change, never tried | H200 micro (`h200/bare_env.sh`) then `okc check` |
| **P6** | GEMM dispatch matrix, chosen per shape in `prepare`: cuBLASLt algo per (m,n,k), no-splitK for the 753 qkv/pooler, quack vs CUTLASS-3 grouped per bucket | t1, t4, 16K dense | **+1.82%** (−8% at 753, −5% at 16K) | S | writing our own dense kernel was dropped (660–790 TF, no headroom); *algo selection* was never swept | `okc check` |
| **P7** | MoE K1→K2 fine-grained pipeline: start K2 for expert *e* as soon as K1(*e*) lands (per-expert event, 2–3 streams) instead of a barrier between the two grouped GEMMs | all 16K, t4 | **+1.95%** | M | coarse "hot/cold" split exists (R10, ~70 µs of overlap); per-expert pipelining never tried | H200 (needs a timeline) then `okc check` |
| **P8** | Fuse `_wsum_hc_kernel` into K2's epilogue (fp32 atomic per token + tiny finalize) — removes a full 2·T·4096 BF16 pass | all 8 | **+1.01%** | S/M | never tried; K2 epilogue is already custom (silu·mul in G1) | `okc check` |
| **P9** | 16K glue consolidation: `_kv_gather` + `_routing` + `_rownorm` + 6 small kernels (918 µs of boundary+glue) → 2–3 PDL-chained kernels | 16K | **+1.12%** (at −30%) | S | PDL chaining partly done; the *count* of small kernels never attacked | `okc check` |
| **P10** | FA3 config re-sweep **per shape** at hdim 64 (num_splits × pack_gqa × 2-CTA × stages), not one table for all | t1_f, t4_f, 16K full | **+1.15%** (at −6%) | S | tuned globally in R9/R10; per-shape grid was coarse | `okc check` |

Marginal, cheap, listed for completeness: **P11** qkpost/RoPE into the attention prologue + KV write from the qkv
epilogue (+0.42%), **P12** ckw micro-variants KPS2/MINB2 alone (+1.29% if −10%), **P13** router+align+`cnt.zero_`
fusion (+0.26%), **P14** PDL/stream order between the three 16K tails (0 to +0.5%, mostly already realised — the
profile shows only 227 µs of the 11475 µs at ft_c0 is *not* overlapped).

P1, P3, P4 overlap each other (same money); P2 and P10 overlap; P5, P8, P9 overlap. Do not add the numbers — §4 has
the stacks.

---

## 2. The ideas

Each block gives: mechanism · target shapes · arithmetic · expected geomean · effort/risk · rule check · tried before ·
test plan · first experiment.

### P1 — Fused NVFP4 W4A16 grouped GEMM (dequant in-register, no scratch) — **+16%**

**Mechanism.** Today the 16K and 3012 buckets run a *two-pass* MoE: `_dequant_p_kernel` expands each touched expert's
NVFP4 (E2M1 + FP8 block-16 scales) into a BF16 scratch bank, then quack's bf16 grouped GEMM re-reads it. Both passes
move the weights through HBM. One kernel that TMA-loads the 4-bit codes + scales into smem, decodes to BF16 in
registers, and feeds RS-wgmma (exactly what `ckw_pass` already does at 753 with `mma.sync`-shaped fragments) removes
the scratch entirely and quarters the weight bytes. This is the one structural change the repo's own roadmap names
("the fix is a fused W4A16 GEMM, not prepare-time dequant", `problems/moe_w4a16/NOTES.md`).

**Target shapes.** All eight, but the money is t4_s/t4_f and the four ft shapes.

**Arithmetic.**

| | t4 (per call) | 16K (per call) | 753 (per call) |
|---|---|---|---|
| experts touched | 15 | 17 | 14 |
| NVFP4 weight bytes | 425 MB | 481 MB | 396 MB |
| BF16 scratch today | ≈0.8 GB write + 0.8 GB re-read (hot subset) | ≈0.9 + 0.9 GB | — (ckw) |
| GEMM FLOPs (100.66 MF/route) | 5700 → 574 GF | 22500 → 2265 GF | 1250 → 126 GF |
| MMA floor @989 TF | 580 µs | 2290 µs | 127 µs |
| bytes floor @4.8 TB/s | 89 µs | 100 µs | 83 µs |
| **measured MoE now** | 1289.4 / 1419.8 | 5168.7 / 4470.9 / 4735.9 / 4799.7 | 452.7 / 448.8 |
| today's efficiency vs MMA floor | 2.22× / 2.45× | 2.26× / 1.95× / 2.07× / 2.10× | 3.56× |
| target at 70% of peak | 830 µs (−35%) | 3271 µs (−34%) | 181 µs (−60%) |
| target at 60% of peak | 967 µs (−25%) | 3817 µs (−24%) | 211 µs (−53%) |

The dequant alone is 331.9 (t4_s), 441.8 (t4_f), 373.1 / 404.9 / 372.7 / 406.7 (16K) profile µs = 3.0 / 2.9 / 2.6 TB/s
of pure scratch traffic. Even if the fused GEMM only matched quack's bf16 throughput, the dequant time and 1.7–1.9 GB
of HBM traffic disappear.

**Expected geomean.** +15.96% at (−40% / −25% / −30%) for (753 / t4 / 16K). Bucket-isolated: 753-only **+5.75%**,
t4-only **+4.67%**, 16K-only **+6.23%**. Honest range: **+8.3%** (60% of peak at t4/16K, 753 untouched) to **+22.7%**
(70% of peak everywhere, 753 at −60%). Substituting "dequant removed, GEMM unchanged" gives +3.21% (t4) + 1.54%
(16K) — that is the *floor* of this idea and it is already bigger than most of the list.

**Effort / risk.** **L**. Risks, in order: (1) block-16 scales inside the mainloop — CUTLASS's mixed-input grouped
example only supports row-wise/group-wise scaling with identical shapes (see §4), so the B-tile transform is ours to
write; (2) register pressure at 128-row × 256-col tiles once the decode lives in the consumer warps — ckw is already
153–238 registers; (3) at 16K the win depends on hiding the decode behind the MMA, which is exactly where ckw v1 lost
(`ckw` is ~1.3 TB/s effective because per-step consumer latency, not bandwidth, binds — R10-4 lesson 3). Mitigation:
the 16K bucket has 4× the arithmetic per byte of the 753 bucket, so decode hides far better there than at 753.

**Rule check.** Clean. TASK.md: "Dequantizing inside your kernels is fine"; weights "stay NVFP4"; activations stay
BF16 (A is BF16, only B is 4-bit) — W4A16, not W4A4. Nothing moves to `prepare` except the *packing* (layout only, same
bits, same width) which is already done (`_ckw_repack_one`). Keep the packing ≤300 s: it is ~28 MB × 32 experts of
pure permutation.

**Tried before?** No. Adjacent: `ckw` (R10-2/R10-4) proved the decode-in-registers → wgmma path is correct on H200
(worst rel 4.95e-3) and won −13…−19% at 753 as an all-expert replacement. `ckw2` (warp-specialized TMA + mbarrier
ring) was **slower** than the cp.async ring (R10-4: 221/345 vs 201/312 cold-alone) — do not rebuild the ring, rebuild
the *task* (bigger N per pass, 2 CTA/SM). quack `gemm_w4a16` is dense-only and was NO-GO at small M (R4 L1,
"0.89 TB/s weight stream").

**Test plan.** Local sm_120: correctness only (the emulation path `r10/t_ckw.py` already validates the decode against
`_moe_reference`, rel ≤6.3e-3). Real tuning needs H200. Then `okc check` on the whole shape (the kernel only pays off
in situ — R10-4's lab numbers and the in-layer numbers differed by 2×).

**First experiment.** Do **not** start at 16K. Start where the arithmetic is friendliest and the score is highest.
`ckw_pass` on H200 is already RS-wgmma fed by decoded NVFP4 fragments (R10 lesson 1); what it is not is
multi-k-step-per-pass or 2-CTA/SM. Run `r10/cand_r10_lab4.py` (KPS2 at the already-validated `(2,1,32,4)` shape, and
MINB2 — written, never launched) and measure the 753 shapes alone. If KPS2 gives ≥15% there, the same skeleton is the
t4/16K kernel. Budget one H200 item + one `okc check`.

---

### P2 — Attention softmax: packed `f16x2` exp + no running max — **+7.3%**

**Mechanism.** Every full-layer shape runs at **58–67% of the MUFU exp bound** (1.5–1.7× the floor; table below). The
kernel is not tensor-bound: Q is already E4M3, the KV cache is FP8, so the MMA floor is half of what it looks like.
The two per-element costs are one `MUFU.EX2` and one subtract (the running-max) plus the per-tile rescale of the
accumulator. Two changes: (a) evaluate the exponential on a packed pair (`ex2.approx.f16x2`, i.e. 2 exps per MUFU
issue → the exp budget halves), (b) drop the running max and rescale when the logits are provably bounded (FP8 E4M3 Q
and K ⇒ |logit| ≤ 448²·64·scale ≈ 34 with the given `sm_scale`; exp2 of ±34 is nowhere near overflow) — or keep the
max but recompute it only every *k* tiles. Legitimate FA3-class numerics: the output tolerance is 2.5× the
reference's own FP8 error (3–15% relative), which is 10–100× looser than fp16 exp.

**Target shapes.** t1_f, t4_f, ft_c0, ft_f32k, ft_f64k (+ s32k, t4_s marginally).

**Arithmetic.**

| shape | softmax elements (q·kv·16 heads) | exp floor @4.18 T/s | f16x2 floor | FP8 MMA floor | measured | exp-bound eff. (floor/meas) |
|---|---|---|---|---|---|---|
| t1_f | 0.96 G | 231 µs | 115 | 62 | 397.8 | 58% |
| t4_f | 3.86 G | 922 | 461 | 249 | 1369.8 | 67% |
| ft_c0 | 2.15 G | 514 | 257 | 139 | 892.4 | 58% |
| ft_f32k | 10.74 G | 2569 | 1284 | 694 | 4198.5 | 61% |
| ft_f64k | 19.33 G | 4624 | 2312 | 1250 | 7548.4 | 61% |

(4.18 T/s = 132 SM × 16 sfumath/clk × 1.98 GHz, the harness's locked clock.) With f16x2 the exp floor halves and the
new binding floor is `max(fp8 MMA, f16x2 exp)` = 2.31 ms at ft_f64k (exp), 1.28 at ft_f32k, 0.46 at t4_f. At the same
60% efficiency that is 3.85 / 2.14 / 0.77 ms (−49% / −49% / −44%); at 45% efficiency, 5.14 / 2.85 / 1.02 (−32% / −32% /
−25%). The +7.3% row below assumes a flat −35% across the five full-layer shapes, i.e. the middle of that band.

**Expected geomean.** −35% on the five full-layer shapes: **+7.31%**. −20%: +3.99%. −50% (f64k at 3.8 ms): +11.13%.
The 753 shapes barely move (t1_s attention is 30 µs) so this is a pure 16K + full-layer play — but because f64k is
43% of its shape it converts into real geomean.

**Effort / risk.** **L**. The attention kernel is `sgl_kernel.flash_attn` — a prebuilt SGLang extension, not something
we can patch at import (and rebuilding SGLang's JIT kernels in `prepare` is forbidden). So P2 means writing the
attention kernel ourselves with `load_inline` (the ck module already does that), or vendoring FA3's sm90 templates
into our own build. Risk: (a) fp16 exp loses ~1e-3 relative on the weights — inside tolerance but must be measured on
the 5 tests, one of which is `dist outliers`; (b) the "no-max" variant is a numerics risk on that same test — keep
max-every-k as the fallback; (c) build time: recompiling FA3's template set is minutes, and `prepare` must stay under
300 s (F4 is at 96–137 s) — budget it, or pre-build a thin kernel that only owns the softmax stage; (d) the payoff is
30–50% of the largest single kernel, but it is a from-scratch kernel against 6 weeks of FA3 tuning.

**Rule check.** Clean, if done carefully: queries stay E4M3 (or BF16), the KV cache stays FP8, P is an activation
whose precision is not separately constrained but *must not* push the output past the 2.5×-reference-error bound. No
sparsity, no block skipping, no top-k (the softmax still covers every key). This is a precision change inside the
allowed envelope, not below it.

**Tried before?** The *configuration* space is exhausted — `num_splits`, `pack_gqa`, `fa3c`, per-bucket warps are all
in `TUNED` (r10 `_attention`, lines 671–700) and R9/R10 concluded "no headroom" from config sweeps. The *instruction
mix* has never been touched: there is no `ex2.approx.f16x2` anywhere in the tree, and no no-max variant.

**Test plan.** Local sm_120: correctness of a standalone softmax stage against a float64 reference on the 5 test
distributions (cheap, catches the outlier case). H200: end-to-end µs. `okc check` last.

**First experiment.** Cheapest version that still measures the idea: patch the *standalone* FA3 call to use a
no-max softmax (one template flag, no new kernel) and time f64k on H200. If no-max alone gives ≥10%, the f16x2 rewrite
is worth the L. If it gives 2%, stop — the 40% is not in the max.

---

### P3 — Grouped-GEMM schedule recovery at 16K (492 TF → 700 TF) — **+4.0%**

**Mechanism.** The 16K K1 (`kernel_cutlass_kernel_quackepiloguefrontendGemmMod__q_g1_…`) does 1510 GF in 3071 µs =
**492 TF = 50% of peak**, while the same library measured 755–781 TF in the lab (R4 L1). The difference is the
*varlen grouping*: at 16K, 22500 routes spread over 17 experts with skew, so per-expert M is irregular and each
group's tiles are padded/ragged; CUTLASS's grouped scheduler then leaves SMs idle between groups. The fix is the
DeepGEMM/`grouped-contiguous` pattern: sort routes into a contiguous [total_M, K] buffer, give each expert a
*rectangular* M (pad to the tile), and launch a normal dense GEMM over a normalized problem — plus TMA multicast
across a 2-CTA cluster so a weight tile is fetched once for two M-tiles.

**Target shapes.** All four ft shapes (t4 too, smaller).

**Arithmetic.** G1 at ft_c0: 22500 routes × 67.1 MF = 1510 GF; 3071 µs → 492 TF. At 700 TF: 2157 µs (**−914**). At
780 TF: 1936 µs (−1135). G2: 755 GF in 1501 µs = 503 TF (same disease) → at 700 TF −290. Total −1180 at ft_c0, −1040
at ft_s32k, −1090 at ft_f32k, −1120 at ft_f64k. At t4, quack is 635 µs of scored time (t4_s) → −25% = −159.

**Expected geomean.** −20% of the 16K MoE: **+4.02%**; −12%: +2.4%.

**Effort / risk.** **M**. Risk: the M-padding waste grows with the number of experts (17 × pad ≤ 128 rows × 8192 cols
of bf16 output = ~35 MB of extra traffic — acceptable), and the sort/permute must stay in the timed call (it already
is: `_align` + `_routing` cost 51–65 µs at 16K, cheap). Second risk: this is *quack-adjacent* — if we rewrite the
grouped GEMM we should rewrite it as P1's W4A16 kernel and get both wins at once (see §4).

**Rule check.** Clean. Same math, same dtype, `prepare` only holds layout metadata.

**Tried before?** quack swizzle/layout knobs were tuned in R4/R6 with no gain; `pre-gather` (route permutation into
contiguous rows) was tried at 16K in R8-4 and lost — but that experiment pre-gathered *for the existing kernel* and
paid an extra copy; it did not give the GEMM rectangular per-expert M. The 492 TF figure itself is new information
from this profile.

**Test plan.** H200 micro-bench (bare_env + our own harness, as R4 L1 did) — the lab number 755-781 TF is the target,
so measure *our* grouping at 16K route distributions, not a synthetic square. Then `okc check`.

**First experiment.** Re-run the existing quack varlen call at ft_c0's exact route distribution (skew 2.5, 17 experts)
on H200 and report TF. If it reproduces 492 TF, the grouping is the problem; if it reports ~700, the loss is elsewhere
(epilogue frontend / `_wsum` interaction) and P3 should be dropped for P8.

---

### P4 — 753-bucket MoE: KPS2 + 2 CTA/SM on the ckw skeleton — **+5.75%**

**Mechanism.** At 753 the MoE is 453 µs against a 127 µs MMA floor (3.56×) and reads only 396 MB (83 µs). It is
*instruction-bound*: F4's profile implies ~1000 cycles per 64-k step per SM where the MMA needs ~512. `ckw_pass` does
one k64 step per pass (KPS 1) at one CTA/SM. Two levers, both already coded as variants and neither measured:
(a) **KPS 2** — two k-steps per pass, halving loop/commit/`__syncthreads` overhead per unit of MMA;
(b) **MINB 2** — two CTAs per SM (halve the block, double occupancy) so the decode of one CTA hides under the MMA of
the other. `r10/cand_r10_lab4.py` (sha 86823286…, "ready, unlaunched") measures exactly these plus two probes
(KPS2, MINB2, PR1/PR2).

**Target shapes.** t1_s, t1_f.

**Arithmetic.** t1: 1250 routes × 100.66 MF = 126 GF → 127 µs; bytes 396 MB → 83 µs. Now 452.7 / 448.8.
−40% → 272 µs (−181 µs), which is the repo's own estimate of the floor band ("MoE floor at 753 is ~180–230 µs",
R10 pre-analysis). −25% → 340.

**Expected geomean.** −40%: **+5.75%**; −25%: +3.4%; −10% (KPS2/MINB2 alone, cheap): **+1.29%**.

**Effort / risk.** **M** for the −10% variants (code exists), **M/L** for the fused all-expert −40% (that is P1's
skeleton applied at small M). Risk: ckw2 already showed the *ring* is not the limiter, so KPS2 must attack the
per-step consumer latency; if PR1/PR2 show the kernel is already at the cp.async issue limit, this stalls.

**Rule check.** Clean.

**Tried before?** ckw v1 shipped and won (R10-4). ckw2 (TMA + bulk + mbarrier, 4 variants) lost by 10–25% (R10-4).
`cp.async` + `.L2::cache_hint` raised illegal instruction on H200 (R10-6 lesson 4) — never use it. KPS2/MINB2: no.

**Test plan.** `okc check` directly — the lab file is ready and the timed path is F4's table, so a failed idea costs
one check and no submit.

**First experiment.** Launch `r10/cand_r10_lab4.py` as-is. Read the four cold-alone numbers it prints for 753 #0/#1
against F4's 342/165 µs (K1/K2). Decision rule: if KPS2 ≥10% better, build the v2 kernel; if MINB2 ≥10%, that alone is
+1.3%.

---

### P5 — Boundary pair: 24 → 16 B/elt via epilogue fusion — **+1.87%**

**Mechanism.** Two row-wise kernels each stream the full `[T, 8192]` hidden state: boundary-1 (read `a` 2 B, read `s`
4 B, write `s1` 4 B, write `h` 2 B = 12 B/elt) and boundary-2 (read `f` 2, read `s1` 4, write `s2` 4, write out 2 =
12 B/elt). Both are already at 3.8 TB/s of 4.8, so the only lever is **bytes**. Fuse boundary-1 into the o-projection
GEMM's epilogue (it already holds `a` in registers → drop `a`'s write+read, −4 B/elt) and boundary-2 into `_wsum`'s
epilogue (it already holds `f` → drop `f`'s write+read, −4 B/elt). 24 → 16 B/elt = −33%.

**Target shapes.** All eight; the ft shapes carry 823–831 µs each.

**Arithmetic.** 16K: 24 B × 8192 × 16384 = 3.22 GB → 671 µs at 4.8 TB/s; measured 849 µs (3.8 TB/s) = 79% of peak.
At 16 B/elt: 2.15 GB → 448 µs floor, ~570 µs at the same 79% → **−280 µs**. t4: 24 B × 8192 × 3012 = 592 MB → −52 µs.
753: −13 µs.

**Expected geomean.** **+1.87%** (−33%). −17% (one fusion only): +0.95%. Combined with P8/P9 the glue block goes
918 → ~600 µs at 16K.

**Effort / risk.** **M** — both epilogues already exist (the o-proj epilogue and `_wsum_hc_kernel` are custom Triton);
the risk is that `s1` must still be written by boundary-1's new host *and* read by boundary-2, so the dependency chain
gets longer, not shorter (the MoE sits between them, so there is slack).

**Rule check.** Clean — `s` stays FP32, `h`/`out` stay BF16, `rmsnorm` computed in FP32 as today. Keep `1 + w` formed
inside the kernel: storing the norm weights pre-multiplied in `prepare` was flagged as a rule violation (R4, Kimi
review — "BF16 norm weights as given, `1+w` formed in FP32 inside `_rownorm`/`_boundary`/`_wsum`").

**Tried before?** The *recompute* variant ("rc": don't store `s1`, recompute it from `s`, `a`, `rs`) lost on H200 — R8-1:
16K 839.6 → 927–955 alone, 941 in situ; 3012 168 → 184; 753 51 → 56 (both the 1-D and 2-D layouts). That is a
different idea (it trades bytes for recompute at the same kernel boundary); *fusing into the neighbours* was never
tried. Also lost: boundary streaming hints (R6).

**Test plan.** H200 micro (the same `T=16384` micro-bench that produced 839.6 µs, `h200/bare_env.sh`) — this is a
30-line change, do not spend a judge check until the micro says ≥25%.

**First experiment.** Take boundary-2's input `f` from `_wsum_hc_kernel`'s registers (single change, −4 B/elt = −17%)
and measure the pair at 16K/3012/753 on H200.

---

### P6 — Per-shape GEMM dispatch matrix in `prepare` — **+1.82%**

**Mechanism.** There is one `TUNED` table for 5 cuBLASLt/`nvjet` calls, chosen by hand. `prepare` may branch on
*shape* (TASK.md: "Branching on shapes and config is fine"), so it can run a real `cublasLtMatmulAlgoGetHeuristic`
sweep per (m,n,k) and per available workspace, and store the winning algo id — the same for the no-splitK decision at
753 (the `nvjet_sm90_tss_64x96_..._splitK` + `splitKreduce` pair costs 73.4 + 3.8 µs at t1_f for a 28.4 GF GEMM whose
floor is 29 µs) and for quack-vs-CUTLASS at 3012.

**Target shapes.** All eight; biggest absolute at 16K (4118 µs dense, 1.32× floor) and biggest per-µs at t1_s (195 µs).

**Arithmetic.** Dense is 4118.5 µs at ft_c0 against a 3123 µs floor (1.32×) and runs at 740–790 TF. −8% on the four
753/t4 shapes = −15.6 / −20.2 / −55.7 / −54.1 µs = **+0.97%**; −5% on the four ft shapes = −206 µs each = **+0.81%**;
total **+1.82%**. t1_f's splitK qkv alone is 73.4 + 3.8 µs for a 28.4 GF GEMM whose floor is 29 µs — fixing that one
call is −38 µs = +0.41%.

**Expected geomean.** **+1.82%**. This is the cheapest item on the list and it is also *insurance*: it makes every
other change measurable without the dense kernels drifting.

**Effort / risk.** **S**. Risk: algo choice is heuristic-dependent and can regress under graph replay (the harness
replays the same graphs, so a prepare-time choice is stable); cuBLASLt workspace must be pre-allocated (no allocation
inside `kernel_fn`).

**Rule check.** Clean — no precision change, no weight copy; `prepare` work is input-independent and shape-keyed.

**Tried before?** "The dense-GEMM idea was dropped (660–790 TF, no headroom)" — that was *writing our own* dense kernel
(R4). A per-shape algo sweep was never run: `TUNED` holds one value per bucket. The splitK pair at t1_f was noted as
noise in the bf16 problem (`B2` in the backlog) but not in prefill.

**Test plan.** `okc check` (whole shape, one check covers all eight).

**First experiment.** CPU-only first: enumerate `cublasLtMatmulAlgoGetHeuristic` results for the 8 scored (m,n,k)
triples in a small script on the H200, keep the top 3 per shape, then bake the winner into `prepare` and measure with
one check.

---

### P7 — MoE K1→K2 fine-grained pipeline — **+1.95%**

**Mechanism.** Today the two grouped GEMMs are separated by a barrier (K1 all experts → silu·mul → K2 all experts).
But K2 for expert *e* only needs K1(*e*). With per-expert completion events and 2–3 streams, K2(*e*) starts while
K1(*e+1*) is still running: the MoE becomes `max(ΣK1, ΣK2) + tail` instead of `ΣK1 + ΣK2`, and the skew tail (one
expert holds a large share of the routes) gets filled with the other phase's work instead of idling SMs.

**Target shapes.** ft (4 shapes), t4. Useless at 753 (K1/K2 are 342/165 µs and already overlap across buckets).

**Arithmetic.** ft_c0: K1 3005 + K2 1469 = 4475 (scored 4671 with ck+wsum). Perfect 2-stage pipeline =
max(3005,1469) + last expert's K2 (~90) = 3095, i.e. −1376. Realistic 10–15% of the MoE because both phases contend
for the same SMs: **−450 to −600**.

**Expected geomean.** −10% of the 16K MoE: **+1.95%**.

**Effort / risk.** **M**. Risks: (a) CUDA-graph capture of many small per-expert launches — capture cost is in
`prepare`/first call, replay is fine, but 17×2 kernel nodes with dependencies is a graph of ~50 nodes; (b) the
allocation of per-expert buffers must be static (already is, `cache13`/`cache2`); (c) R10 measured "all overlap in the
layer is ~70 µs: the hot/cold streams mostly serialize at the SM level" — that is the warning shot for this idea.

**Rule check.** Clean (pure scheduling).

**Tried before?** Two-coarse-streams hot/cold split exists and gives ~70 µs (R10). "Deqside" (dequant on the router's
side stream) was **neutral** on H200 — R4 L1: 2731.7 vs 2732.6 at 3012, noisy ±500 at 16K → dropped. Per-expert
pipelining of K1/K2 was never tried. The persistent-megakernel variant (one kernel doing everything) lost by 2 µs.

**Test plan.** H200 timeline first (this is exactly the kind of thing the dev-session nsys item exists for) — measure
per-expert K1 end and K2 start times; if the gap is already zero (the driver serialises), drop it.

**First experiment.** nsys the ft_c0 MoE for one call, print per-node start/end, and compute the K1→K2 overlap that a
per-expert pipeline *could* create. No code change needed for the first measurement.

---

### P8 — `_wsum` into K2's epilogue — **+1.01%**

**Mechanism.** K2 produces `y[T,8,4096]`, then `_wsum_hc_kernel` reads it (2 B/elt), multiplies by `topk_w`, sums the
8 routes, applies `rmsnorm(y·(1+w))` and writes `f`. K2's tile already has the routes of one expert for a token block;
an fp32 `atomicAdd` into a per-token accumulator plus a tiny finalize (or a last-arriver flag) removes the pass.
Bytes: the `y` read is 2 B × 8 routes × 4096 × T = 137 MB at 16K, which is only ~36 µs at 3.8 TB/s — but the measured
kernel is 137 µs, so ~2/3 of it is the route reduction and the rmsnorm, i.e. work that can happen on data already in
registers. That is why the win is real and not just a byte count.

**Target shapes.** All eight.

**Arithmetic.** measured 10.0 / 9.8 / 24.6 / 23.9 / 137.1 / 125.2 / 127.0 / 130.4 µs. Removing 60–70% → −8 at t1,
−16 at t4, −85 at 16K. The model gives **+1.01%** only if the whole kernel goes; at −65% it is +0.66%.

**Effort / risk.** **S/M** (K2's epilogue is already custom — G1 has a `quackepiloguefrontendGemmMod__q_g1` variant, so
the machinery exists). Risk: atomics in a graph are fine, but fp32 atomics on 16K × 8192 destinations are a
contention hazard; the safer form is "last route for this token arrives last" with a flag.

**Rule check.** Clean (the weighted sum order changes → FP32 accumulate, same as today; check the ≤5×-per-row bound).

**Tried before?** No. The closest loss is `fuse_boundary` in *decode* (worse everywhere: T1 +17, T32 +46 µs) — that
fused the boundary into the moments, a different pair.

**Test plan.** `okc check`.

**First experiment.** Write the K2 epilogue atomic-add variant for T = 3012 only (one bucket, one shape), compare
`_wsum` µs on H200, then decide whether 16K is worth it.

---

### P9 — 16K glue consolidation — **+1.12%**

**Mechanism.** At 16K, outside MoE/dense/attention there are ~9 kernels: `_kv_gather` (42 µs at t4_f, 0 at others),
`_routing` (51–65), `_rownorm` (111–114), `_wsum` (125–137, see P8), `_boundary`×2 (807–831, see P5), plus 6 sub-10 µs
kernels (`cnt.zero_`, `_cky`, splitKreduce, …). Each is launched under PDL so the cost is mostly *bandwidth*, but the
small ones pay a fixed ~2 µs each under graph replay. Merge (a) `cnt.zero_` into `_routing`'s prologue, (b) `_rownorm`
into the pooler GEMM's epilogue, (c) `_kv_gather` into the attention prologue.

**Target shapes.** 16K (all four), t4.

**Arithmetic.** 918 µs (boundary+glue) at ft_c0; the non-boundary part is 111 µs. Removing 30% of the *whole* block
needs P5 as well; on its own this idea is ~−30 µs at 16K = +0.03%. **The 30% figure in §1 assumes P5 is done.**

**Expected geomean.** +1.12% only in combination with P5; alone ~+0.1%. Keep it as the cleanup pass after P5/P8.

**Effort / risk.** **S**. Risk: PDL correctness — never read a predecessor's output before `griddepcontrol.wait`
(the repo has one real bug scar here: R10-6's illegal instruction from a cache-policy variant).

**Rule check.** Clean.

**Tried before?** PDL chaining is in place (the profile's "GPU busy" is 227 µs below the sum at ft_c0). Kernel
*merging* at 16K has not been tried.

**Test plan.** `okc check`.

**First experiment.** Count the kernels in the ft_c0 graph and list the ones <10 µs; merge the three cheapest.

---

### P10 — FA3 per-shape config re-sweep at hdim 64 — **+1.15%**

**Mechanism.** `TUNED` holds one FA3 choice per bucket; the scored shapes within the ft bucket differ by 3.4× in KV
length (8192 vs 73728). A per-shape sweep of `num_splits` (1/2/4/8) × `pack_gqa` (0/1) × scheduler metadata ×
`fa3c` (contiguous KV) with the `scheduler_metadata` precomputed in `prepare` is legal and cheap.

**Target shapes.** t1_f, t4_f, ft_c0, ft_f32k, ft_f64k.

**Arithmetic.** −6% of the five full-layer shapes = **+1.15%**. Anything larger needs P2 (the math, not the config).

**Effort / risk.** **S**. Risk: nearly zero, and it already pays for itself as the *baseline* against which P2 is
measured.

**Rule check.** Clean.

**Tried before?** Yes, partially: `fa3c` + `pack_gqa` were tuned in R9/R10 and `num_splits` was concluded to give
nothing more. Do not re-litigate those two; sweep the *grid per shape* instead, including `scheduler_metadata` reuse.

**Test plan.** `okc check`.

**First experiment.** One check with 5 different `TUNED` rows for the ft shapes.

---

### P11 — RoPE/QK-norm/FP8 write fused into attention + KV write from the qkv epilogue — **+0.42%**

**Mechanism.** `_qkpost_kernel` (25 µs at t1_s, up to 6.8 at t1_f, inside FA3's 66/309 µs rows) normalises and
rotates Q/K then writes Q as FP8; the KV cache write is a separate `_kv_gather` at 16K. Fold both into the attention
prologue (Q) and the qkv GEMM epilogue (KV), removing one HBM round trip of Q and K.

**Arithmetic.** −60 µs at 16K, −20 at t4, −10 at 753 → **+0.42%** on 16K+t4 alone, +0.69% if the 753 shapes are
included (they pay 0.0169 %/µs, so the small shapes are where this is worth anything).

**Effort / risk.** **M**. Risk: the KV write is inside the paged cache with `page_size ∈ {1, 64}` — the epilogue must
handle both (it already does today, just later).

**Rule check.** Clean (the cache stays FP8, Q stays E4M3).

**Tried before?** No.

**Test plan.** `okc check`.

**First experiment.** Merge `cnt.zero_` and `_qkpost` into `_routing`'s neighbouring launch and measure with one check.

---

### P12 — KPS2/MINB2 as a standalone ckw variant — **+1.29%**

This is P4's cheap half: ship the same `ckw_pass` with `KPS=2` (no new task structure), or `MINB=2`. −10% of the 753
MoE is +1.29%; the code is one template parameter and the local emulation already validated the KPS2 math (all 12
cases, rel ≤4.2e-3, `SASS`-identical when KPS=1). **Tried before:** no (lab4 never launched). Venue: `okc check`.

### P13 — Router + align + `cnt.zero_` fusion — **+0.26%**

`_routing_kernel` is 10.3–11.8 µs at 753 and 51–65 at 16K; the zeroing of `cnt` is a separate node. One kernel,
one less launch, and the align/permutation can be produced in the same pass (it is 64.8 µs at ft_s32k). **+0.26%.**
**Tried before:** the bf16 problem has the identical item (`B1`/`B2` in the backlog) — coordinate so the two agents
don't write it twice. Venue: `okc check`.

### P14 — PDL/stream order of the 16K tails — **0 to +0.5%**

ft_c0: sum of kernels 11474.7, GPU busy 11247.7 → 227 µs of overlap already. t4_s: 2496 vs 2213 → 283 µs. The
remaining wins are in *ordering* (start `_kv_gather` before the qkv GEMM finishes; issue the dense GEMM of the next
stage behind the boundary). Given the history (persistent megakernel −2 µs, router side stream neutral, L2 prefetch
neutral-to-worse), expect nothing; measure before building.

---

## 3. Stacks (do not add the individual numbers)

Exact geomeans, same 8 shapes, same baseline:

| stack | components | geo | Δ |
|---|---|---|---|
| — | F4 today | 1.4653 | — |
| **A** | P4 (−40% @753) + P3 (−20% 16K MoE) | 1.6117 | +10.0% |
| **B** | A + P2 (attention −35% full) | 1.7396 | +18.7% |
| **C** | B + P5 (boundary −33%) | 1.7779 | +21.3% |
| **D** | C + P6 (dense −8/−5%) | 1.8170 | +24.0% |
| **S1** | P1 (all buckets) + P2 | 1.8403 | +25.6% |
| **S2** | S1 + P5 | 1.8829 | +28.5% |
| **S3** | S2 + P6 | 1.9267 | +31.5% |
| **S4** | S3 + P8 | 1.9524 | +33.3% |
| **S5** | S4 + P9 | 1.9811 | +35.2% |
| **S6** | S5 + P10 | 2.0134 | +37.4% |

Read: **stack D (all of P2, P3, P4, P5, P6) lands at 1.82 and costs one L (P2) plus four S/M.** Stack S3 is the
leader's 2.03 minus 5%, and it needs P1 (the L) on top. So:

1. First, in this order, because they are cheap and independent: **P6, P10, P8, P12/P4-lab** (≈ +5% for ~2 days).
2. Then the two big bets, and they are *alternative* routes to the same place: **P1** (MoE, +16%) and **P2**
   (attention, +7%). P2 has the better ratio of geomean-per-line-of-code but needs a real attention kernel; P1 is the
   one the repo has already half-built (ckw) and is on the critical path for the 16K shapes anyway.
3. P3 (grouped schedule) should be *absorbed into* P1 if P1 is attempted: the W4A16 kernel is a new grouped GEMM
   anyway, so build it with rectangular per-expert M and TMA multicast from the start. Then P1's 16K target
   (3271 µs at 70% of peak) and P3's (−20%) are the same change; do not count them twice.

Hit probability, honestly: P6/P10/P8/P12 ≈ 80%; P4 −40% ≈ 45% (the −10% variants ≈ 70%); P3 ≈ 40%; P2 −35% ≈ 40%;
P1 +16% ≈ 30% (P1's dequant-removal floor, +4.75%, ≈ 85%).

**H200 asks for the 2026-10-28 session** (each fits a 10–15 min slot beside O1–O5):

1. **P4/P12** — run `problems/prefill_layer/r10/cand_r10_lab4.py` as-is (KPS2, MINB2, PR1, PR2). Already built, never
   launched; the timed path is F4's table, so it cannot regress the row.
2. **P3** — the quack varlen call at ft_c0's real route distribution (skew 2.5, 17 experts): report TF, plus the L2
   hit rate of `..._q_g1_...` from ncu. Decide by "is it 492 TF or ~700?".
3. **P2** — FA3 with a no-max softmax at ft_f64k, wall time only (no correctness yet). Kills or greenlights the L.
4. **P5** — boundary-pair micro at T = 16384 with `f` taken from `_wsum`'s registers (−4 B/elt = −17%).
5. **P7** — nsys of the ft_c0 MoE: per-expert K1 end vs K2 start (reuse the O3 timeline harness).

---

## 4. What a 2.0× row looks like (leader analysis)

The leader is at **2.0252**, i.e. +38.2% over F4. The bounds below are computed by setting one component to zero
everywhere — no kernel can beat them:

| component set to zero | geo | Δ |
|---|---|---|
| MoE only | 2.6330 | +79.7% |
| dense only | 2.0571 | +40.4% |
| attention only | 1.8734 | +27.8% |
| boundary+glue only | 1.5688 | +7.1% |

So arithmetically a 2.02 is "the dense GEMMs become free" — which nobody can do — or, realistically, three
half-wins. The plausible decomposition of the leader's row, given what the floors allow:

- **MoE ≈ 1.5–1.6× at 16K and t4** (5169 → 3300, 1289 → 830): that is a *fused W4A16 grouped GEMM* with a decent
  schedule, not a smarter wrapper. +10…12%.
- **Attention ≈ 1.35–1.5× on full layers** (7548 → 5200): that is 83–96% of the MUFU exp bound, so it needs either a
  near-perfect exp pipeline or a cheaper exp (P2's `f16x2`). +5…7%.
- **dense + boundary + glue ≈ −8%** (4118 → 3790, 849 → 570): autotuned cuBLASLt + fused epilogues. +3…4%.
- Small shapes then follow, but *not* for free: t1_s 740 → ~520 is 1.98×.

Sum: +18…23% → 1.73…1.80, still short of 2.03. Sanity check against stack S4 (1.95): it puts the eight shapes at
521 / 809 / 1811 / 2777 / 8759 / 8047 / 10654 / 12925 µs = **1.97× / 1.80× / 1.90× / 1.78× / 2.18× / 2.07× / 2.03× /
1.92×**. A 2.03 row is that profile plus ~4% everywhere. In other words: **the leader is ~2× on all eight shapes, not
a 16K specialist and not a 753 specialist** — which is what "three half-wins" looks like, and it means the row cannot
be taken by farming one bucket. The most likely single enabler is still a fused W4A16 MoE, because it is the only
change that improves 753 (452 → 270), t4 (1289 → 830) and 16K (5169 → 3300) with one kernel.

Prior art for each piece:

- **CUTLASS Hopper mixed-input grouped GEMM** — the closest thing to P1 that ships:
  <https://github.com/NVIDIA/cutlass/tree/main/examples/69_hopper_mixed_dtype_grouped_gemm> (int4 × bf16 grouped,
  `69_hopper_int4_bf16_grouped_gemm.cu`). Its README is explicit about the gap we have to close: *"Currently, the
  Mixed-input Grouped GEMM only supports row-wise scaling, and group-wise scaling for identical problem shapes across
  all groups"* — our scales are block-16, so the B-tile transform is ours. The single-group version (mainloop
  upconversion pattern) is
  <https://github.com/NVIDIA/cutlass/tree/main/examples/55_hopper_mixed_dtype_gemm>.
- **Marlin** — the canonical "dequantize into the tensor-core organization, order dequant and MMA so both pipelines
  saturate" argument for W4A16 at small M: <https://github.com/IST-DASLab/marlin>. Its README says it is "not yet
  optimized for Hopper", which is exactly why the 753 bucket is stuck at 1.3 TB/s.
- **Machete** (vLLM's Hopper W4A16/W8A16 path) — <https://github.com/vllm-project/vllm/tree/main/csrc/quantization/machete>:
  the reference for mixed-dtype RS-wgmma with per-group scales on sm90.
- **quack** — <https://github.com/Dao-AILab/quack>: CuTe-DSL Hopper GEMM + epilogue, dense only, no W4A16 kernel, so
  it can be the *epilogue* and the bf16 fallback but not the answer.
- **DeepGEMM** — <https://github.com/deepseek-ai/DeepGEMM>: the contiguous/`masked` grouped-GEMM layout and the
  "normalise the group shapes, then run a dense GEMM" trick behind P3.
- **FlashAttention-3** — <https://github.com/Dao-AILab/flash-attention>: hdim-64 specialised sm90 kernels, FP8 QK/PV,
  paged KV, `pack_gqa`, `num_splits` (all already used). Its softmax is `exp2` on `float`, one per element — the reason
  every full-layer shape runs at 58–67% of the MUFU bound, and the target of P2. Paper:
  <https://arxiv.org/abs/2407.08608>.
- **SGLang** — <https://github.com/sgl-project/sglang>: the baseline's Marlin path (`_moe_marlin`, TOPK=8, block-16
  scales) is what we are beating; its block-size heuristic (8/16/32/48/64) is worth reading before P3's padding choice.
- Rules text for every "rule check" above: <https://openkernelchallenge.dev/rules>.

---

## 5. Long shots (flagged: do not schedule without a cheap kill-test)

| # | idea | why it could be big | why it probably is not | kill-test |
|---|---|---|---|---|
| L1 | Attention entirely in **FP8 PV with `f16x2` exp and no max** (P2 taken to −60%) | f64k 7548 → ~3000 µs = +3.2% geo on its own | needs a from-scratch sm90 attention kernel; 6 weeks of FA3 tuning to match on paging/splits | P2's first experiment, then a 2-week cap |
| L2 | **TMA multicast + 2-CTA cluster** grouped GEMM at 16K (weights fetched once for two M-tiles) | 481 MB of weights re-read per expert-tile wave; multicast can halve it | weights are only 100 µs of 4700 — the kernel is not weight-bandwidth bound | ncu L2 hit rate of the current G1 |
| L3 | Persistent **single megakernel** for the whole layer | removes all launch/PDL gaps | measured: −2 µs vs PDL + pre-stage; and 227 µs is already overlapped | none — refuted |
| L4 | **Split-K** the 753 MoE K1 (126 GF over 132 SMs = 0.95 GF/SM, latency-bound) | would fill idle SMs at t1 | ckw already runs 1 CTA/SM at ~1000 cycles/step; split-K adds a reduction over 8 routes × 4096 | P4's PR1/PR2 probes |
| L5 | **fp8 for the dense GEMMs** | 2× tensor throughput on 4118 µs at 16K | forbidden: "BF16 wherever SGLang's kernel keeps BF16" — that is not a rule to bend | none — invalid |
| L6 | Dequantized bank **resident in L2** across the layer | would kill the 331–442 µs dequant | 198 MB of hot NVFP4 weights (≈790 MB once dequantised) vs ~50 MB L2, and every replay starts with a cold L2 by design | none — invalid |
| L7 | **Router on a side stream / speculative top-8** during attention | router is 11–65 µs | routing depends on the post-attention residual; measured neutral (R4 L1) | none — refuted |
| L8 | Custom **`cp.async.bulk` KV gather** at 16K | 42 µs | 42 µs = +0.005% | none |
| L9 | **`num_splits` + DSMEM merge** for t1_f's attention | t1_f attention is 398 µs and its grid is only ~6 M-tiles × 16 heads / `pack_gqa`, i.e. tens of CTAs on 132 SMs | `num_splits` already swept; the merge costs more than the fill | P10 |
| L10 | **Rewrite attention for hdim 64 with 64-wide tiles** (double the CTA count at 753) | the same narrow-grid problem as L9 | FA3's hdim-64 kernel exists because 64 is already the special case | P10 |

---

## 6. Do not re-propose (with the measurement that killed it)

| idea | verdict | evidence |
|---|---|---|
| Recompute boundary ("rc", 22 B/elt, 1-D and 2-D) | **slower on H200** | R8-1: 16K 839.6 → 927/955 alone, 941 in situ; 3012 168 → 184; 753 51 → 56 |
| `deqside`: dequant on the router's side stream | **neutral** | R4 L1: 3012 2731.7 vs 2732.6; 16K ±500 noise |
| `ckw2`: warp-specialized TMA + bulk + mbarrier ring | **slower** | R10-4: 221/345 vs v1 201/312 cold-alone (all 4 variants) |
| `cp.async` + `.L2::cache_hint` + `createpolicy` | **illegal instruction on H200** | R10-6, lesson 4 |
| Pre-gather tokens per expert at 16K | **lost** | R8-4 |
| BK-512 grid dequant / persistent dequant | 753 only, ≤8%, ~0 elsewhere | R8-3, R8-5 |
| Boundary streaming hints / evict_first | neutral to worse | R6 |
| Own dense GEMM (660–790 TF) | no headroom | R4 L2 |
| Persistent megakernel | −2 µs vs PDL + pre-stage | OVERHEAD_SWEEP, backlog |
| L2 prefetch of the next stage during attention | neutral to worse on all 12 shapes | decode NOTES, backlog D-list |
| Fuse boundary into the moments (`fuse_boundary`) | worse everywhere | decode NOTES ~1021 |

Also invariant: no caching/replay, no state across timed calls, no prepare-time dequantized banks, no precision below
the rules, no work outside the timed call, never read a predecessor's output before `griddepcontrol.wait`, prepare
< 300 s (F4 uses 96–137 s).

---

## 7. Provenance / how to check this file

- Times: `problems/prefill_layer/r10/profiles/cand_r10_f4.d60fc443fc794011.txt` (status ok, 5/5, speedup 1.4651541,
  CI [1.4432, 1.4871], score_us 264411.7). Component rows were scaled by `yours/total` per profile block, because the
  profile's row sum includes PDL wait from the previous kernel ("an overlapping kernel's time includes any wait").
- Sensitivity and every "%": `100/(8·t)` and `geo = exp(mean(ln(sglang/t)))` over the 8 shapes; the 8-shape geomean of
  the printed table reproduces the judge's 1.46515 to 0.02%.
- Floors: 989 TF BF16 dense, 1979 TF FP8, 4.8 TB/s HBM, 4.18 T/s `EX2` (132 SM × 16/clk × 1.98 GHz locked), and
  100.66 MFLOP per MoE route (2·4096·8192 + 2·4096·4096).
- MoE per-expert size: `w13` [32, 8192, 2048] uint8 + `w13_sf` [32, 8192, 256] fp8 + `w2` [32, 4096, 2048] +
  `w2_sf` = 28.3 MB/expert; 14/15/17 experts touched at 753/3012/16K.
- History: `problems/prefill_layer/NOTES.md` rounds 4–10 (line refs above), `problems/moe_w4a16/{NOTES,DESIGN_r20}.md`,
  `dev/research/OVERHEAD_SWEEP_2026-10-27.md` items 9–12, `dev/research/hypotheses_prefill_layer.md`.
- This is a read-only analysis: no kernel was run, no check was spent, and the router-draw noise (±3% on t1/t4) is not
  modelled in any number here.
