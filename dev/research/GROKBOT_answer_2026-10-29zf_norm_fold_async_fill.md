# GROKBOT answer 2026-10-29zf: RMSNorm folding/deferral + async fill (CPU/desk only)

Scope: CPU emulation on Yannic's PC (torch 2.11 CPU, `CUDA_VISIBLE_DEVICES=`), desk reading of stack8d / c1b / kb / kernel_map / 29ze.
No okc check/submit, no H200 runs, no GitHub. All µs below are **ESTIMATES** unless a job/file is cited.
Score conversion uses NEXT_LEVERS per-shape %/µs (slow+fast pair): T1 0.217, T8 0.164, T16 0.108, T32 0.083, T128 0.063, T256 0.048 %/µs.

Artifacts (dev/research/norm_fold_29zf/):
- `numerics.py` (fa6f8fb7…) → `numerics_result.json` (e25d60e1…), `numerics_log.txt` (43cb8310…). 240 cases = 4 weight seeds × 6 shapes × 5 input seeds × {gaussian, outlier-heavy}; real attention via `reference._attention` (ctx 64, sliding); fp64 truth.
- `gfold.py` (8aea6cf6…) → `gfold_result.json` (95613bab…). The first gfold block inside numerics.py had a double-gain bug and has been removed.

## TL;DR
1. **Every norm that can be deferred cheaply is already deferred** (O1 at T≤8, RR ρ(p) at T≤16, post-expert ss via atomics in c1b). The q/k and head norms were always local. ρ(f) and ρ(s2) are *output* norms (the result is the normalized vector), so they need a grid-wide sum. Fusing them was measured NO-GO (D-B2FOLD, D-RF-F2 −2.23%, b1px).
2. **Folding g into the weights is not lossless.** 99.8% of BF16 entries round, 5.6% can't be bit-recovered, and 491–500 of 512 columns have collisions. That breaks the lossless-repack rule, and it saves ~0 µs anyway because the gain multiply is free inside a bandwidth-bound pass.
3. **The router is not order-preserving under the missing 1/rms.** Skipping ρ(s1) before top-8 changes the expert set for 16–37.5% of tokens and fails check_routing in up to 12.5% of cases. So ρ(s1) must reach the router, but it's one scalar per token, and O1 already delivers it as producer sums.
4. **What's left is small and only at T≥32:** best is moving top-8 + ρ(p) into the MoE prologue at T128/256 (+1.5..4 µs/shape ≈ +0.1–0.4% decode), then `_boundary1` tuning at T128/256 (+0.1–0.25%). T≤16 ≈ 0 (done).
5. **Async fill:** 29ze's ~0.5–1.5 µs/boundary holds (the parent's "~2 µs" is a ceiling, not typical). The PRE32 pre-stage already fills one DRAM round trip (4.2 MB ≈ 1 µs). More prefetch was measured to *hurt* (PP, PDLKV, pooler PDL +4..+9 µs). Real slack is only the T≥128 visible gaps (3.3–4.0 µs/shape total) → realistic 1–2 µs, +0.1–0.2%.
6. **Next-layer attention is NOT independent work** (correction to the parent's message to Yannic). It needs hidden = rms(s2), which is this layer's final output, and the timed call is a single layer.
7. **MTP:** can't be used on the kernel track (verify loads already *are* the 8-token speculative check; leaders win with faster kernels). On the serving track, stock already runs DFlash spec decode. The allowed levers are a faster drafter plus prompt-lookup/n-gram extra drafts from the requests, under the output-match gate.

## A. Norm-by-norm status (decode_layer; moe_w4a16 has only the post-expert norm)

| # | norm | where 1/rms is computed today | deferrable? producer can emit Σx²? | status | µs left T1/8/16/32/128/256 |
|---|---|---|---|---|---|
| 1 | q/k per-head | locally in attention (head is CTA-local) | n/a, already local | done | 0/0/0/0/0/0 |
| 2 | attn-out per-head × sigmoid gate | locally in attention | n/a | done | 0 all |
| 3+4 | ρ(a), ρ(s1) → h (pre-pooler) | T≤8: **deleted** (O1: o-epilogue emits 2 bf16 rows + 4 per-token sums; pooler/router combine k1=1/ρ(s1), k2=k1/ρ(a); routing warps write s1). T≥16: separate `_boundary1` (incr 4.6/4.7/5.9/10.2 µs at T16/32/128/256) | yes (by linearity: norm moves *later* for free) | done T≤8 | 0 / 0 / ≈0 (lever 8: −1..+2) / 0..+2 / see A2 / see A2 |
| 5 | ρ(p) (router→MoE input) | T≤16: MoE prologue sums the pooler's 128 per-CTA Σx² → `S.frs[t]=rsqrt(v/4096+1e-5)` (stack8d:8755). T32: `_route_split` 4.0 µs. T128/256: `_route` 5.4/6.6 µs | yes; producer emits Σx² already (RR) | done T≤16 | 0/0/0/+0.5..3 (desk: don't)/+1.5..4/+1.5..4 |
| 6 | post-expert ρ(ŷ) | c1b phase-B epilogue atomicAdds per-route Σy² into ss; after the grid barrier the final pass computes Σ w·rsqrt(ss/HD+1e-8)·y | already deferred to the consumer final pass | done | 0 |
| 7+8 | ρ(f), ρ(s2) in `_boundary2` (4.9/4.9/5.0/4.5/6.1/8.7 µs) | separate kernel after MoE | **no**: output norms; would need a grid-wide wait in MoE | NO-GO measured (D-B2FOLD, D-RF-F2 −2.23%, b1px) | 0 |
| — | fold g=(1+w) into weights | — | **not lossless** (gfold.py) | illegal, ~0 µs | 0 |
| — | route on unnormalized h | — | **wrong** (order not preserved) | illegal | — |

Rule (kernel_map): a norm can move *later* into its consumer for free (Σx² from the producer epilogue, rstd as an epilogue scalar). It can never move *earlier* without a grid wait. Algebra alone saves ~0. The µs only come from deleting a launch/boundary or a full read/write pass.

### A1. Numerics (CPU, 240 cases; max over cases; rel-L2 vs fp64)

| shape | p err BASE | p err O1 | worst row BASE / O1 | logits BASE / O1 | check_routing pass BASE / O1 / PRE | tokens with changed expert set BASE / O1 / PRE | W13 out: ρ(p) before / after |
|---|---|---|---|---|---|---|---|
| d1 (T1) | 1.86e-3 | 1.87e-3 | 1.86e-3 / 1.87e-3 | 1.61e-3 / 1.76e-3 | 100% / 100% / 97.5% | 5.0% / 0% / 37.5% | 1.90e-3 / 1.90e-3 |
| v1 (T8) | 1.74e-3 | 1.70e-3 | 1.99e-3 / 1.91e-3 | 1.58e-3 / 1.63e-3 | 100 / 100 / 100 | 0.6 / 1.3 / 16.6 | 1.77e-3 / 1.78e-3 |
| d16 | 1.70e-3 | 1.70e-3 | 1.94e-3 / 1.92e-3 | 1.46e-3 / 1.47e-3 | 100 / 100 / 97.5 | 2.2 / 0.6 / 23.9 | 1.74e-3 / 1.74e-3 |
| d32 | 1.67e-3 | 1.68e-3 | 1.89e-3 / 1.92e-3 | 1.46e-3 / 1.44e-3 | 100 / 100 / 97.5 | 0.9 / 0.8 / 23.3 | 1.70e-3 / 1.71e-3 |
| v16 (T128) | 1.67e-3 | 1.68e-3 | 1.94e-3 / 2.01e-3 | 1.53e-3 / 1.54e-3 | 100 / 100 / 100 | 1.4 / 1.2 / 16.0 | 1.69e-3 / 1.69e-3 |
| v32 (T256) | 1.67e-3 | 1.67e-3 | 1.98e-3 / 2.03e-3 | 1.54e-3 / 1.55e-3 | 100 / 100 / 87.5 | 1.7 / 1.7 / 15.8 | 1.68e-3 / 1.68e-3 |

- BASE = today's path (fp32 norm, bf16 h). O1 = two bf16 rows + fp32 sums, combined in the consumer. PRE = router on unnormalized h (the "skip it" idea). XM before/after = ρ(p) applied to x before W13 vs to the W13 output (O2-style deferral).
- **Margin:** residual/hidden tolerances are 2.5×FP8-query error clamped to [0.03, 0.15]. O1/deferred errors are ≤2.03e-3 per row → **≥15× margin**, the same class as BASE. Routing: O1 changed-set rates are at or below BASE (both are rounding ties well inside ROUTE_TOL 0.05 / KEEP_TOL 0.03).
- fp16 safety for deferred ρ(p) (xm stored fp16): |p·(1+w)| max 8.3 ≪ 65504. ρ(s1) range 0.85–2.64 (a k1 ratio is benign).
- **g-fold (gfold.py, 3 seeds):** rounded 99.8%, not bit-recoverable 5.6–5.7%, columns with collisions 491–500/512, max rel rounding 3.89e-3. The p error is 1.65e-3 vs 1.67e-3 (harmless numerically) but **not lossless** → illegal as a repack, and worth 0 µs.

### A2. Remaining norm/handoff levers (ranked)

| rank | lever | T1 | T8 | T16 | T32 | T128 | T256 | ≈ decode score | confidence |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Delete `_route` at T128/256: top-8 + ρ(p) in the MoE prologue (per-CTA redundant top-8 from logits, ρ(p) per gathered row, fp16 xm cast in the S1 gather). Saves a 5.4/6.6 µs step; costs ~2–3 µs (256×256 scores and 34 MB of L2 traffic per call at T256) | 0 | 0 | 0 | (+0.5..3, desk: don't) | +1.5..3 | +2..4 | +0.1–0.4% | low–med |
| 2 | Tune `_boundary1` at T128/256 (one program per token; reads stream fp32 + S·P fp32, writes s1 fp32 + h bf16 ≈ 112 KB/token → T256 ≈ 28.7 MB, mostly L2-hot P; DRAM floor ≈ 2–5 µs vs 10.2 µs incr). Not a fold, just a better pass (wider programs, s1 only where needed) | 0 | 0 | 0 | 0 | +0.5..2 | +1..3 | +0.08–0.27% | low |
| 3 | O1 at T32 (64-row o instance; delete `_boundary1` 4.7 µs) | 0 | 0 | — | 0..+2 | ✗ (cuBLAS pooler at 2T rows → compute-heavier) | ✗ | ≤ +0.17% | low |
| 4 | O1 at T16 (lever 8) | 0 | 0 | −1..+2 | — | — | — | ≈0 (not recommended) | med |
| — | anything at T≤8 | done | done | — | — | — | — | 0 | high |

Where it's ~0 because it's already done: T1/T8 (O1 + RR + c1b ss), T16 ρ(p) (RR), post-expert norm at all T, the q/k/head norms at all T, and ρ(f)/ρ(s2) (irreducible).

## B. Async fill: can the GPU do independent work while waiting?

### B1. Re-checking "~2 µs per boundary"
- 29ze §6: at T≤32 PDL already hides the boundaries (−10.4..−12.3 µs total vs no PDL); each boundary costs ~0.5–1.5 µs, and glue is 11.5–18.4 µs/shape. At T≥128 the visible gaps add up to +3.3..+4.0 µs/shape. NOTES.md:597: the decode timeline is 99% busy, idle 1.2–3.8 µs per replay. **~2 µs is an upper bound; typical is 0.5–1.5.**

### B2. Model of PDL early launch / persistent prefetch
- Bytes needed in flight to saturate HBM (Little's law): 4.05 TB/s × ~0.8–1 µs ≈ 3.2–4 MB ≈ 25–31 KB per SM. **D-PRE32 (32 KB × 132 = 4.2 MB, −7.26 µs, ADOPTED) already covers exactly one round trip, which is the ramp.**
- Capacity limits: ~227 KB smem/block (≈30 MB/GPU) and 256 KB registers/SM. Registers belong to resident threads, and the sk2 instances are at 124–134 regs, so register prefetch has no room. In theory smem could hold ~7 µs of weights, but the dependent kernel's CTAs only become resident when producer CTAs exit (**tail window ≈ 1–2 µs**). They then compete for the same HBM the producer is still using.
- Measured interference is negative: D-RF-PP prefetch CTAs = REAL LOSS (o 3.87→3.63 µs even with its whole stream in L2 → o is latency-bound; pooler −0.48 µs per 16 MB; attention +0.6..+1.6 µs from the fill traffic). D-RF-PDLKV REAL LOSS 1.0083 (qkv +0.2–1.3 µs). Pooler PDL modes 1/2 +4..+9 µs. D-MEGA persistent megakernel 2.0 µs slower than pre-stage (REFUTED). D-O-PRESTAGE at T128/256: desk NO-GO (+0.106–0.212%).

| bs (T) | boundary tail available (est.) | already used | extra realistic | ≈ score |
|---|---|---|---|---|
| 1 / 8 | ~1–1.5 µs × ~8 boundaries | PRE32 + PDL (−7.3 µs on chain) | 0–0.5 µs total | 0–0.2% |
| 16 / 32 | same | same | 0–0.5 µs | 0–0.05% |
| 128 / 256 | visible gaps 3.3–4.0 µs/shape | partial (K1 PDL off at T≥128) | 1–2 µs | +0.1–0.2% (both shapes) |

### B3. Truly independent work per problem
- **decode_layer:** (i) later kernels' weights, the only large independent data, already pre-staged one round trip deep; (ii) past-token KV (PDLKV tried, lost); (iii) stream-only residual parts (lever 6, built in stack8e, −0.3..−0.6 µs at T≤8 ≈ +0.1–0.2%, not staged); (iv) RoPE/positions/page-table gathers (tiny). Expert weights are known only after routing: speculative prefetch (O6) was closed with the L2-prefetch family (~0.02–0.03 µs/MB).
- **moe_w4a16:** everything is known at kernel start (routing is an input). W2 already overlaps W13, so there's no wait to fill.
- **attention_decode, bf16_proj:** single kernels with no cross-kernel wait to fill.
- **Next-layer attention is NOT independent.** Its q/k/v need hidden = rms(s2), which is this layer's last output, and the timed call is one layer anyway.

### B4. MTP / speculative decoding
- **Kernel track:** not applicable. TASK.md times one layer call on given loads. The T=8/32/128/256 verify loads already are SGLang's speculative recipe (q_len 8). Leaders get ahead with faster kernels, not with MTP.
- **Serving track (Nov 5–19):** stock already runs DFlash spec decode (8 drafts, ~4.3 accepted). RULES: the drafter may be made faster but not changed, retrained or replaced. MTP heads are forbidden. Norms, dtypes, top-8 and the window are fixed, and the output has to match stock about as well as stock matches itself. Allowed levers: (a) faster drafter and verify kernels (target verify is only ~41% of a step at c16/32, so the drafter and the rest matter); (b) extra drafts from the requests themselves (prompt-lookup / n-gram), which suits agentic coding traffic with lots of repetition and could lift acceptance above 4.3/8. Acceptance has to be measured on the serving harness.

## Recommendation
Don't spend more on norm algebra or g-folding. If decode time is spent here, the only candidates are rank 1 (T128/256 `_route` deletion, low–med confidence, +0.1–0.4%) and staging lever 6 (already built). Async-fill beyond PRE32 is ~0 at T≤32 and 1–2 µs at T≥128.
