# Decode small-T attribution: portable keell p3 / trx p2 vs non-portable stack10 (d1s, d1f, v1s, v1f)

Written 2026-11-02 13:16 UTC (`date -u`), research sub-agent (Sonnet 5.5). Read-only analysis: no GPU, okc, git, box. Only this file was written. Scratch scripts were in `/tmp` (not in the repo).

Labels: **MEASURED** = a number printed in a named judge profile (`.txt` line / `.json` field) or a named receipt. **INFERRED** = my reading of source or a reconciliation of measured numbers. **CLAIMED** = estimate, basis given. Judge-noise caution (KB `judge-noise`): believe differences only above roughly 1 µs here; see section 0.

## 0. Read this first: how far the per-kernel numbers can be trusted

Sources (all MEASURED judge profiles, same shapes):

| file | job | md5 / path | speedup |
|---|---|---|---|
| stack10 (non-portable board file) | check `b51f1ab5` | `problems/decode_layer/stack/stack10/profiles/cand_stack10.b51f1ab584ea41e1.{txt,json}` (profile blocks: d1s txt:25-34, d1f :36-45, v1s :107-117, v1f :120-130) | 2.1437x |
| stack10, same md5 `1c7a451e`, second judge draw | scored `5107ee25` | `.../cand_stack10.5107ee258b6a4f05.{txt,json}` | 2.1347x |
| keell p3 (portable) | check `295ea48e` | `problems/decode_layer/pubbase_20261102/keell/profiles/cand_keell_p3.295ea48ecf25401b.{txt,json}` (d1s :25, d1f :40, v1s :115, v1f :132) | 2.0703x |
| trx p2 (portable) | check `6c27b109` | `problems/decode_layer/pubbase_20261102/trx/profiles/cand_trx_p2.6c27b10980764d29.{txt,json}` (d1s :25, d1f :38, v1s :111, v1f :126) | 2.0419x |

Four things limit the precision. All of them matter for how you read the tables:

1. **A kernel's "GPU time" is a span, not a duration.** With PDL (programmatic dependent launch) a kernel starts early and waits inside its own span for the kernel before it. The profile prints this itself: "an overlapping kernel's time includes any wait for the one before it, so the rows add up to more" (stack10 txt:59, 73). So spans do not add up to the layer time. MEASURED: Σ spans minus event median is +2.2 (stack10 d1s), −7.4 (keell d1s), +5.7 (keell v1s), +27.4 (trx v1s). See the "Σ spans − event median" rows.
2. **The MoE span is the noisiest.** Two judge draws of the same stack10 file give MoE 24.0 vs 29.1 µs (d1f), 65.2 vs 72.3 (v1s), 64.5 vs 53.0 (v1f) (MEASURED, rows "stack10" vs "stack10 draw 2" below). keell's own d1f MoE span is 40.0 µs while d1s is 30.3 µs for the same kernel and the same T. I do not use MoE spans as the MoE cost. I use the MoE-board receipts and a residual (section 2).
3. **The non-MoE kernels are stable** (stack10 draw 1 vs draw 2: qkv ±0.1, o ±0.1, pooler ±0.6, boundary2 ±0.1, attention ±0.3). These are the spans I attribute by stage.
4. **A single judge draw of stack10 moves a lot at T=8.** "yours" for v1s is 105.46 µs in draw 1 and 110.13 µs in draw 2 (MEASURED, 4.7 µs apart, same file). Against the mean of the two draws, the keell gap is +18.3 / +19.2 / +17.0 / +15.5 (d1s / d1f / v1s / v1f) instead of +18.1 / +18.5 / +19.4 / +15.5 against draw 1. So the "about +19 µs at T=8" is a number with about ±2 µs of draw noise in it.

How "yours" is built (MEASURED from the json): `median_ns` = `baseline_ns` ÷ `paired_ratio`-style number, and `baseline_ns` already has the replay overhead (`replay_overhead.overhead_ns`, about 4.0–4.5 µs) taken off. It is therefore about the event median minus 3–6 µs, not the event median itself. Use event medians to compare with spans, "yours" to compare with the judge table.

## 1. Per-kernel GPU time, by stage (µs, MEASURED spans; stage mapping INFERRED from source)

### 1.0 Kernel to stage legend (INFERRED)

The profile prints truncated kernel names. I map each by its template signature and by the dispatch code (`stack10 cand_stack10.py:15387-15540` `_after_attention`; `keell cand_keell_p3.py:12518-12601` `_graft_after_attention`; trx the same function at `cand_trx_p2.py:12292`). Cross-checks: the same `sk2_kernel` template arguments appear in all three files for qkv / o / unpooler; the owner finding in `decode/leads_20261101/README.md:33-35` names the same stages for stack10 d1s (MoE 25.0, pooler+router 18.6, qkv 10.8, o 7.4, attention 4.9, unpooler 4.7, `_boundary2` 4.3).

| stage | stack10 kernel | keell p3 kernel | trx p2 kernel |
|---|---|---|---|
| qkv | `sk2_kernel<1,8,3,1,4,2,6,…>` | same; at T=8 `sk2_kernel_narrow_7af26ea…<1,8,3,1,4,2,5>` | same; at T=8 `sk2_kernel_narrow_12cf582…` |
| attention | `attn_kernel<1\|8,false,13\|11\|15>` | same | same |
| o projection | `sk2_kernel<1,8,4,1,4,1,4,…>` **with the O1 epilogue** (writes two scaled rows and four per-token norm sums; `NP_O1=True`, stack10 :15184; used at :15397-15402) | same template, no O1 epilogue | same |
| boundary1 | none: `_boundary1` is deleted at T≤8 (O1) | `glue_cluster_boundary<4,32,false,false,true,…>` (8-CTA cluster b1, also writes the FP32 router copy `hr`; `_graft_boundary` :12485-12500) | same |
| pooler+router | `sk2_kernel<1,16,4,1,8,1,5,…>` = fused pooler + **BF16 hi+lo router** + routing warps (RR) + boundary1 apply + pre-expert norm (stack10 :15440-15470, `bfp_fused_pooler_router(x2, …)` at :15445; KB `D-RF-NP2RR2B`, `D-RF-O1`) | `sk2_kernel_gle9215d8…<1,8,4,1,8,1,6>` = fused pooler + **FP32 router** stages, nothing else | `sk2_kernel_gled38c5…<1,8,4,1,8,1,6>` same |
| route | none (inside the pooler kernel) | `_graft_route` (top-8 + pre-expert norm, 1 warp per token, `launch_pdl`) | same |
| MoE | `okc::moe_fused<false>` multi-layout (TINY/TINY2 builds at T≤8) | `okc::moe_fused<false>` WGS main, **one layout** | same |
| unpooler | `sk2_kernel<1,8,1,1,8,2,4,…>` (sliced 1024-column unpooler at T≤8) | same | same |
| pad-fill / pad-copy | none | `vectorized_elementwise_kernel` (zero fill) + `Memcpy DtoD` (T=1) or `elementwise_kernel<128,4>` (T=8) = `F.pad(P,(0,8192-1024))` (`cand_keell_p3.py:12583-12589`, `F.pad` at :12588) | none (`_boundary2` is called with `nu=1024`, `cand_trx_p2.py:12362`) |
| boundary2 | `_boundary2` (Triton, `nu=1024`) | `_boundary2` (Triton, `nu=8192`) | `_boundary2` (`nu=1024`) |

Launch counts (MEASURED, 1 call per row): stack10 7, keell p3 11, trx p2 9, at all four shapes.

### 1.1 Per-shape tables

Columns "keell − stack10" and "trx − stack10" subtract stack10 draw 1 (`b51f1ab5`).

### d1s: batch=1 sliding decode, T=1

| stage | stack10 (b51f1ab5) | stack10 draw 2 (5107ee25) | keell p3 | trx p2 | keell − stack10 | trx − stack10 |
|---|---|---|---|---|---|---|
| qkv | 10.8 | 10.9 | 10.2 | 10.8 | -0.6 | +0.0 |
| attention | 4.9 | 4.8 | 5.4 | 4.8 | +0.5 | -0.1 |
| o | 7.4 | 7.5 | 5.9 | 6.1 | -1.5 | -1.3 |
| boundary1 | – | – | 2.9 | 2.8 | +2.9 | +2.8 |
| pooler+router | 18.6 | 19.2 | 18.7 | 20.4 | +0.1 | +1.8 |
| route | – | – | 2.9 | 2.8 | +2.9 | +2.8 |
| MoE | 25.0 | 25.1 | 30.3 | 31.9 | +5.3 | +6.9 |
| unpooler | 4.7 | 4.7 | 4.4 | 4.6 | -0.3 | -0.1 |
| pad-fill | – | – | 0.7 | – | +0.7 | +0.0 |
| pad-copy | – | – | 0.9 | – | +0.9 | +0.0 |
| boundary2 | 4.3 | 4.4 | 4.2 | 4.2 | -0.1 | -0.1 |
| **Σ spans (profile "total")** | 75.6 | 76.7 | 86.5 | 88.5 | +10.9 | +12.9 |
| **GPU busy (printed only when kernels overlap)** | – | – | – | – | – | – |
| **launches (kernel/memcpy rows, 1 call each)** | 7 | 7 | 11 | 9 | +4.0 | +2.0 |
| **event median (benchmark, raw)** | 73.4 | 72.7 | 93.9 | 95.0 | +20.6 | +21.7 |
| **Σ spans − event median** | 2.2 | 4.0 | -7.4 | -6.5 | -9.7 | -8.8 |
| **"yours" (judge table = baseline ÷ paired ratio)** | 70.15 | 69.85 | 88.28 | 89.32 | +18.1 | +19.2 |

### d1f: batch=1 full decode, T=1

| stage | stack10 (b51f1ab5) | stack10 draw 2 (5107ee25) | keell p3 | trx p2 | keell − stack10 | trx − stack10 |
|---|---|---|---|---|---|---|
| qkv | 10.4 | 10.3 | 10.1 | 10.1 | -0.3 | -0.3 |
| attention | 10.7 | 10.8 | 10.7 | 10.6 | +0.0 | -0.1 |
| o | 7.4 | 7.4 | 6.2 | 6.2 | -1.2 | -1.2 |
| boundary1 | – | – | 3.3 | 2.9 | +3.3 | +2.9 |
| pooler+router | 18.8 | 18.7 | 19.0 | 19.9 | +0.2 | +1.1 |
| route | – | – | 2.9 | 2.9 | +2.9 | +2.9 |
| MoE | 24.0 | 29.1 | 40.0 | 31.1 | +16.0 | +7.1 |
| unpooler | 4.5 | 5.2 | 7.8 | 4.6 | +3.3 | +0.1 |
| pad-fill | – | – | 0.7 | – | +0.7 | +0.0 |
| pad-copy | – | – | 0.9 | – | +0.9 | +0.0 |
| boundary2 | 4.4 | 4.4 | 4.2 | 4.2 | -0.2 | -0.2 |
| **Σ spans (profile "total")** | 80.1 | 85.9 | 105.9 | 92.5 | +25.8 | +12.4 |
| **GPU busy (printed only when kernels overlap)** | – | – | 101.2 | – | – | – |
| **launches (kernel/memcpy rows, 1 call each)** | 7 | 7 | 11 | 9 | +4.0 | +2.0 |
| **event median (benchmark, raw)** | 79.3 | 78.0 | 101.3 | 99.8 | +21.9 | +20.5 |
| **Σ spans − event median** | 0.8 | 7.9 | 4.6 | -7.3 | +3.9 | -8.1 |
| **"yours" (judge table = baseline ÷ paired ratio)** | 76.91 | 75.57 | 95.42 | 95.89 | +18.5 | +19.0 |

### v1s: batch=1 sliding verify, q_len 8, T=8

| stage | stack10 (b51f1ab5) | stack10 draw 2 (5107ee25) | keell p3 | trx p2 | keell − stack10 | trx − stack10 |
|---|---|---|---|---|---|---|
| qkv | 9.9 | 10.2 | 9.3 | 10.1 | -0.6 | +0.2 |
| attention | 7.0 | 7.3 | 7.8 | 7.6 | +0.8 | +0.6 |
| o | 7.2 | 7.2 | 6.0 | 6.2 | -1.2 | -1.0 |
| boundary1 | – | – | 3.1 | 2.9 | +3.1 | +2.9 |
| pooler+router | 18.7 | 18.7 | 18.9 | 19.8 | +0.2 | +1.1 |
| route | – | – | 3.0 | 3.1 | +3.0 | +3.1 |
| MoE | 65.2 | 72.3 | 70.9 | 88.2 | +5.7 | +23.0 |
| unpooler | 5.6 | 5.8 | 7.8 | 8.3 | +2.2 | +2.7 |
| pad-fill | – | – | 0.9 | – | +0.9 | +0.0 |
| pad-copy | – | – | 2.4 | – | +2.4 | +0.0 |
| boundary2 | 4.2 | 4.2 | 4.4 | 4.9 | +0.2 | +0.7 |
| **Σ spans (profile "total")** | 117.8 | 125.7 | 134.5 | 151.0 | +16.7 | +33.2 |
| **GPU busy (printed only when kernels overlap)** | 115.9 | 123.8 | 130.0 | 145.5 | +14.1 | +29.6 |
| **launches (kernel/memcpy rows, 1 call each)** | 7 | 7 | 11 | 9 | +4.0 | +2.0 |
| **event median (benchmark, raw)** | 109.6 | 111.5 | 128.8 | 123.6 | +19.3 | +14.1 |
| **Σ spans − event median** | 8.2 | 14.2 | 5.7 | 27.4 | -2.6 | +19.1 |
| **"yours" (judge table = baseline ÷ paired ratio)** | 105.46 | 110.13 | 124.83 | 120.30 | +19.4 | +14.8 |

### v1f: batch=1 full verify, q_len 8, T=8

| stage | stack10 (b51f1ab5) | stack10 draw 2 (5107ee25) | keell p3 | trx p2 | keell − stack10 | trx − stack10 |
|---|---|---|---|---|---|---|
| qkv | 10.1 | 10.4 | 10.5 | 10.3 | +0.4 | +0.2 |
| attention | 14.5 | 14.8 | 15.8 | 14.9 | +1.3 | +0.4 |
| o | 7.3 | 7.3 | 6.1 | 6.2 | -1.2 | -1.1 |
| boundary1 | – | – | 3.3 | 3.2 | +3.3 | +3.2 |
| pooler+router | 19.4 | 19.2 | 18.8 | 21.2 | -0.6 | +1.8 |
| route | – | – | 2.9 | 3.0 | +2.9 | +3.0 |
| MoE | 64.5 | 53.0 | 68.2 | 66.4 | +3.7 | +1.9 |
| unpooler | 5.3 | 5.6 | 7.1 | 8.0 | +1.8 | +2.7 |
| pad-fill | – | – | 0.8 | – | +0.8 | +0.0 |
| pad-copy | – | – | 2.4 | – | +2.4 | +0.0 |
| boundary2 | 4.3 | 4.3 | 4.5 | 4.7 | +0.2 | +0.4 |
| **Σ spans (profile "total")** | 125.4 | 114.6 | 140.4 | 138.0 | +15.0 | +12.6 |
| **GPU busy (printed only when kernels overlap)** | 123.6 | 112.6 | 136.6 | 133.6 | +13.0 | +10.0 |
| **launches (kernel/memcpy rows, 1 call each)** | 7 | 7 | 11 | 9 | +4.0 | +2.0 |
| **event median (benchmark, raw)** | 119.2 | 118.2 | 136.7 | 134.0 | +17.5 | +14.8 |
| **Σ spans − event median** | 6.2 | -3.6 | 3.7 | 4.0 | -2.5 | -2.2 |
| **"yours" (judge table = baseline ÷ paired ratio)** | 115.36 | 115.43 | 130.90 | 129.07 | +15.5 | +13.7 |

Table notes (all MEASURED unless marked):
- `Σ spans` equals the profile's "total" line. "GPU busy" is only printed when the profiler saw overlap.
- keell d1f: the MoE span of 40.0 µs and the unpooler span of 7.8 µs are the same inflation (the unpooler waits for the MoE; compare keell d1s 30.3 / 4.4 for the same kernels). I keep them in the table but do not read them as costs.
- trx v1s: MoE span 88.2 µs next to an event median of 123.6 µs. The row "Σ spans − event median" is +27.4. The span is mostly wait. Treat it as unusable.

## 2. Delta per stage (keell p3 minus stack10) and what explains it

### 2.1 Stage deltas, in µs of span (MEASURED), with the explanation (INFERRED unless a receipt is named)

| stage | d1s | d1f | v1s | v1f | explained by | label |
|---|---|---|---|---|---|---|
| qkv | −0.6 | −0.3 | −0.6 | +0.4 | none: keell's own qkv builds (`narrow` direct-escape build at T=8), not a portability change. Inside noise. | MEASURED span, cause INFERRED |
| attention | +0.5 | 0.0 | +0.8 | +1.3 | **BF16 boundaries** in Q/K norm, RoPE, completed attention (keell audit v2 table; `AUDIT_sol.md:130-145`). Attention-board receipt: keell p vs hard3 d1s 5.57 vs 5.26 µs, v1s 7.30 vs 6.93 µs, i.e. +0.31 / +0.37 (judge_checks.md row `544d88ce`). The paired `cvt.rn.bf16x2` version is back at 6.94 (row `4d5c4196`: "conversion-pipe explanation MEASURED"). trx has the same roundings and shows −0.1 / −0.1 / +0.6 / +0.4, so the in-layer +0.8…+1.3 is mostly noise. | MEASURED (board), in-layer INFERRED |
| o | −1.5 | −1.2 | −1.2 | −1.2 | **no O1.** The o kernel does not write the norm sums, so it is faster. KB `D-RF-O1`: "costs left at d1s: o epilogue +1.76 µs, fused +1.20 µs". | MEASURED span; cause matches a MEASURED KB receipt |
| boundary1 | +2.9 | +3.3 | +3.1 | +3.3 | **no O1 / no GLE / no b1x** (N2): boundary 1 must run as its own kernel on the complete o output, after the (serving) all-reduce. One new launch. | MEASURED span, cause from source |
| pooler+router | +0.1 | +0.2 | +0.2 | −0.6 | **FP32 router** (N1) fused into the pooler weight stream: no visible cost. The kernel streams about 59–75 MB (pooler 4096×8192 BF16 with or without the 12-bit codec, plus 8.4 MB of router rows; INFERRED from shapes), i.e. 3.1–4.0 TB/s in 18.7 µs, near the 3.9–4.2 TB/s marginal HBM rate (KB `D-BW`). So it is bound by HBM, and the FP32 router rows cost the same bytes as the old hi+lo rows (CLAIMED, `leads README` R-a: "equal bytes"). Note stack10's kernel also does routing + boundary-1 apply inside; keell's does neither (see next two rows). | MEASURED span; "equal bytes" CLAIMED |
| route | +2.9 | +2.9 | +3.0 | +2.9 | the FP32 pooler kernel has **no routing warps**, so top-8 + pre-expert norm is a separate `_graft_route` launch. stack10's `NP_RR` puts it inside the pooler kernel. This is a design difference that comes with the FP32-router path (N1), not a rule by itself. | MEASURED span, cause INFERRED |
| MoE | +5.3 | +16.0 | +5.7 | +3.7 | **one MoE layout** (WGS stream-K at every T, B3). Spans are unreliable (section 0). Use the residual in 2.2 and the MoE board: bs1 39.82 vs 25.08 µs (+14.7), bs8 72.46 vs 66.24 µs (+6.2) (judge_checks.md rows `1c51e51c` vs `484c9891`, MEASURED). | span MEASURED but noisy; layout cause = MEASURED on the MoE board (bs16/bs32 equal, so BF16 GEMM boundaries and fences are not the main part: INFERRED) |
| unpooler | −0.3 | +3.3 | +2.2 | +1.8 | same kernel, same template arguments in all three files, so this is not new unpooler work. It is the wait for the one-layout MoE's tail inside the span. At T=1 it only shows in the noisy d1f draw. | INFERRED |
| pad (fill + copy) | +1.6 | +1.6 | +3.3 | +3.2 | **N2b, general boundary2 with the full-width identity-all-gather stand-in** (`F.pad`). trx has none of it. | MEASURED span; cause from source |
| boundary2 | −0.1 | −0.2 | +0.2 | +0.2 | **BF16 boundaries / full-width read.** No visible cost (the Triton kernel reads 8192 columns instead of 1024: 128 KB at T=8). | MEASURED |
| Σ spans | +10.9 | +25.8 | +16.7 | +15.0 | | MEASURED |
| event median | +20.6 | +21.9 | +19.3 | +17.5 | | MEASURED |

trx p2 minus stack10 (same method, spans): qkv −0.3…+0.2, attention −0.1…+0.6, o −1.0…−1.3, boundary1 +2.8…+3.2, pooler+router +1.1…+1.8 (trx's pooler kernel is 1–2 µs slower than keell's), route +2.8…+3.1, unpooler −0.1…+2.7, boundary2 −0.2…+0.7, **no pad**. Event median +21.7 / +20.5 / +14.1 / +14.8.

### 2.2 Reconciliation: where the event-median gap sits (INFERRED, closes well at T=1)

Event-median gap = (Σ of non-MoE stage deltas) + (event median − non-MoE spans, which is "MoE plus gaps"). I call the second term the MoE residual.

| shape (keell p3) | event Δ | non-MoE span Δ | MoE residual | MoE-board tax (MEASURED) |
|---|---|---|---|---|
| d1s | +20.6 | +5.5 | +15.1 | bs1 +14.7 |
| d1f | +21.9 | +9.6 (includes the +3.3 unpooler wobble) | +12.3 | bs1 +14.7 |
| v1s | +19.3 | +11.0 | +8.3 | bs8 +6.2 |
| v1f | +17.5 | +11.3 | +6.2 | bs8 +6.2 |
| mean T=1 | +21.2 | +7.5 | +13.7 | +14.7 |
| mean T=8 | +18.4 | +11.2 | +7.3 | +6.2 |

The residual reproduces the standalone MoE-board tax at both T (13.7 vs 14.7; 7.3 vs 6.2). That is a consistency check, not proof: the resolution is about ±4 µs (stack10's own two draws differ by up to 7 µs in the MoE span). For trx the same residual is +15.6 (T=1) and +4.0 (T=8).

Cross-check against earlier MEASURED paired A/Bs of the same ideas, in the BF16-router world (KB `decode_layer.md` rows `D-RF-O1`, `D-RF-NP2RR2B`): O1b "d1 / v1 REAL WIN 0.974–0.986" is about 1.0–1.8 µs at d1 and 1.5–2.9 µs at v1. My net O1 loss for keell is (boundary1 + o) = +1.4 / +2.1 / +1.9 / +2.1 µs. Those agree. np2rr v2bw4 "REAL WIN d1 / d1-q8 0.969–0.989" is about 0.8–2.2 µs at d1 (1.2–3.4 µs at v1); my `_graft_route` span is 2.9 µs.

### 2.3 Summary by portability change (keell p3 − stack10, µs, T=1 mean / T=8 mean)

| portability change | T=1 | T=8 | label |
|---|---|---|---|
| one MoE layout (B3) | about +13.7 (residual) | about +7.3 (residual) | MEASURED on the MoE board (+14.7 / +6.2); in-layer residual INFERRED |
| FP32 router (N1), fused in the pooler | about +0.1 in the pooler kernel, **+2.9 for the separate route kernel** | about −0.2 and **+3.0** | MEASURED spans; link to N1 INFERRED |
| no O1 / GLE / b1x (N2) | +3.1 (boundary1) − 1.4 (o) = **+1.7** | +3.2 − 1.2 = **+2.0** | MEASURED spans; MEASURED KB cross-check |
| N2b general boundary2 (keell's full-width `F.pad`) | **+1.6** (2 launches) | **+3.2** (2 launches) | MEASURED spans; cause from source |
| BF16 boundaries and F2F conversions (attention, boundary2, pooler, MoE GEMM boundaries) | +0.2 attention, −0.1 boundary2 (about 0.1 µs, below noise) | +1.1 attention, +0.2 boundary2 | MEASURED spans; attention board +0.3 / +0.4 MEASURED; MoE part is inside the layout row (not separable) |
| other: unpooler MoE-tail wait, qkv | +1.0 (+1.5 unpooler − 0.5 qkv) | +1.9 (+2.0 − 0.1) | INFERRED (the unpooler part may already be inside the MoE residual) |
| sum | about +20 | about +17–19 | event Δ +21.2 / +18.4 |

## 3. Can a portable design win it back? Cheapest route per delta of 1 µs or more

Closed items checked first: `dev/kb/decode_layer.md` "Do not retry" (lines 145-167), `dev/kb/decode_layer_20261101.md` "Do not retry", and `decode/leads_20261101/README.md`. None of the proposals below is on those lists. Items near them are named.

| # | delta (keell p3 vs stack10) | cheapest portable way to win it back | CLAIMED µs saved | basis | status / closed-list check |
|---|---|---|---|---|---|
| R1 | one-layout MoE tax at **T=1**: +12…+16 | small-T SOW kernel on the single WGS bank at M≤4 (built: `smallt_onelayout_20261102/cand_sow8_v1.py`; decode drop-ins `keell/cand_keell_p3_sow.py` md5 `e3c3e1ff…`, `trx/cand_trx_p2_sow.py` `0b3ba952…`, local + preflight PASS) | **d1s/d1f −8 to −10 each** | MEASURED MoE board, check `d311b8ff`: bs1 29.93 vs 39.82 µs (−9.9) with the same one bank; c1b multi-layout bs1 is 25.08. The in-layer residual (+13.7) matches the board tax, so I expect it to transfer. About 2.0% board (CALCULATED: 9 µs × 0.2225 %/µs, weights from `leads README` C6) | not closed. No decode judge check of the `_sow` files in `judge_checks.md` yet. |
| R1b | MoE tax at **T=8**: +6…+8 | do **not** use SOW at T=8. The same check shows bs8 84.20 vs 72.46 µs (+11.7, MEASURED regression), so `SOW_MAX_M=4`. Remaining options are knob-level: PA1 (producer pacing off at M≤16) and extending B4FIN (distributed final pass) to M≤16 | 0 to 2 (low confidence) | `smallt_onelayout_20261102/NOTES.md`: PA1 "CLAIMED 0 to +1 µs", final pass "about 2 µs CLAIMED"; Sol L3 B4FIN "≈3 µs d32" CLAIMED | not closed, but no receipt. This is the biggest piece I cannot recover cheaply. |
| R2 | pad stand-in: **+1.6 (T=1) / +3.2–3.3 (T=8)** | (a) trx's route: call `_boundary2` with `nu=1024` and no `F.pad` (trx p2, `cand_trx_p2.py:12362`, passed G3 Sol review). (b) If Yannic keeps keell's strict reading (all 8192 columns materialized): have the unpooler write straight into a persistent `[8,8192]` BF16 buffer whose tail columns are never written, so there is no fill and no copy (needs an output row-stride argument in the `sk2` epilogue; I have not checked that it exists) | **−1.6 d1, −3.3 v1** (spans; real saving is probably higher because memcpy/memset graph nodes cannot take a programmatic edge: INFERRED) | MEASURED: trx p2 has no pad rows and 9 instead of 11 launches. Its v1s / v1f event medians are 5.2 / 2.7 µs below keell's although its MoE and pooler spans are not better (d1s/d1f: +1.1 / −1.5). About 0.85% board (CALCULATED: 1.6 × 0.2225 + 3.3 × 0.1487 %) | not closed. **Policy question: the two audits disagree.** Opus (trx) accepts `nu=1024` as portable because the kernel is parametric; Sol (keell) insists on materializing the gathered width. |
| R3 | separate `_graft_route`: **+2.9** | put top-8 + pre-expert norm into the FP32 pooler kernel as routing warps (stack10's np2rr v2bw4 design, router stages first, 4 routing warps, adapted to the FP32 stages). This is Lead #1 R-a/RINT in `leads README` (contract E2, probe v4 pending) | **−1.5 to −2.5 at d1 and v1** | MEASURED: v2bw4 REAL WIN at d1/d1-q8 0.969–0.989 (KB row `D-RF-NP2RR2B`); stack10's pooler with routing inside (18.6–19.2) is as fast as keell's without (18.7); trx/alygg MEASURED single glue-launch deletion 1.2–2.0 µs (`AUDIT_opus.md` E). About 0.7% board (CALCULATED, 2 µs both T) | not closed but close to closed items: avoid `D-RT` (router into the lsk epilogue, ≤0.5 µs), np2rr v1/v2a/v2b/v2b8 variants (REAL LOSS at T≥16; tail-placed routing), 8 routing warps (spills at the 96-register cap), RINT v1/v2 de-vectorized dot loads, and trx's own negative "router GEMM + top-k fusion −4.2 % layer". Risk is real. |
| R4 | boundary1 launch: **+2.9…+3.3** gross, **+1.7…+2.1** net of the cheaper o | the only portable fold is consumer-side recompute inside the pooler prologue (each pooler CTA re-reads the completed o output and the residual stream). Cluster b1 is already faster than stack10's Triton `_boundary1` (4.3–4.7 µs span at T=16/32, stack10 txt:56, 70; different T, so only indicative). | 0 to 1 (low confidence) | KB: consumer-side B1 recompute is on the Do-not-retry list (`D-RF-B1RM`) but `leads README` owner synthesis reopened it "T=1 screen only, no positive net bound". I do not recommend building this before R1–R3. | borderline: do not retry without the T=1 screen. |
| R5 | unpooler wait at **T=8**: +1.8…+2.2 | probably the one-layout MoE's final pass (one CTA per token, two passes over 8 FP32 rows: "about 2 µs CLAIMED" in the MoE notes) showing up in the next kernel's span. Same fix as R1b | 0 to 2 | INFERRED. Smallest distinct test: one nsys pass of keell p3 at v1s (per the standing nsys rule). It tells whether the unpooler is waiting or slow, and shows the gaps | open question |
| R6 | attention BF16 boundaries: +0.3 (MEASURED board) up to +1.3 (in-layer, noisy) | paired `cvt.rn.bf16x2` conversions (`finalpush_20261102/cand_hard3_pf.py`, board check `4d5c4196`: v1s 6.94 vs keell p 7.30) | 0.3–0.4 per attention shape | MEASURED on the attention board | below 1 µs; listed for completeness |

Not recoverable by design: the stack10 advantage from O1 (N2) and BF16 router (N1) at the o-to-pooler seam is portable-illegal. The portable floor for boundary 1 is one launch.

**If R1–R3 all work (all CLAIMED)**: T=1 gap 18.3 → about 5–6 µs; T=8 gap about 17–19 → about 12–14 µs. Board effect about +3.6% multiplicative (2.0% + 0.85% + 0.74%), i.e. keell p3 2.070 → about 2.14–2.15, level with the non-portable stack10 board row (2.1347). This matches trx's own CALCULATED "recovering the small-T MoE gap gives 2.12–2.14" (judge_checks.md row `6c27b109`).

## 4. Why the T=8 gap (about +19 µs) is bigger than the MoE tax there (+6 µs)

Plain version: the gap has two parts, a **MoE part** and a **glue part**. The MoE part shrinks a lot between T=1 and T=8. The glue part does not shrink. It grows.

**The MoE part (one layout instead of several).** At T=1 the tiny multi-layout MoE build is very good (25 µs). The one-layout WGS kernel has a fixed startup cost: from the end of routing to the first weight stage being ready it takes 7.5 µs at bs1 (MEASURED, H200 T0 receipts 0871, cited in `smallt_onelayout_20261102/NOTES.md`), and its stream-K units are cut across CTAs. That is why the tax is +14.7 µs at bs1. At T=8 the multi-layout build is itself slower (66 µs; INFERRED: more local experts are hit, so more bytes), so the same fixed cost is a smaller share: +6.2 µs. That is the MoE-board measurement. My in-layer residual gives 13.7 (T=1) and 7.3 (T=8).

**The glue part (the stages around the MoE).** keell p3 has 11 launches where stack10 has 7. Four of them are extra, and each extra one costs a span of about 1–3 µs. Averaged over the two layer types at each T (keell − stack10, µs):

| stage | T=1 | T=8 | what happens |
|---|---|---|---|
| boundary1 launch | +3.1 | +3.2 | stack10 hides this work in the o epilogue and the pooler prologue (O1). That is not portable, so keell runs a separate cluster kernel. |
| o projection | −1.4 | −1.2 | keell's o is cheaper because it no longer writes the norm sums. This partly pays for the extra launch above. |
| route launch | +2.9 | +3.0 | stack10 routes inside the pooler kernel; keell's FP32-router pooler does not. |
| pad (2 launches) | +1.6 | +3.2 | `F.pad` to 8192 columns. At T=1 the copy is a single contiguous 8 KB `Memcpy` (0.9 µs). At T=8 it is 8 rows of 2 KB inside 16 KB rows, which needs a real strided copy kernel (2.4 µs), plus the zero fill (0.8–0.9 µs). |
| attention (q_len 8) | +0.2 | +1.1 | BF16 rounding conversions on a longer q8 path. |
| unpooler | +1.5 | +2.0 | waits for the MoE tail (INFERRED); may be part of the MoE tax, not extra. |
| qkv, pooler, boundary2 | −0.5, +0.1, −0.1 | −0.1, −0.2, +0.2 | nothing. |
| **glue total** | **+7.5** | **+11.2** | |
| **MoE (residual)** | **+13.7** | **+7.3** | |
| **sum / event median gap** | **21.2 / 21.2** | **18.5 / 18.4** | |

So going from T=1 to T=8 the MoE part falls by about 6.4 µs, while the glue part rises by about 3.7 µs: the pad copy kernel costs +1.6 more, the q8 attention +0.9 more, and the unpooler wait +0.5 more, with the rest flat. The extra launches (boundary1, route, pad) do not get cheaper with T; they are fixed costs per launch. The shape the user sees is therefore "MoE +6 plus glue +11, minus a little overlap": 6.2 + 11.2 = 17.4 against the measured +19.3 (v1s, draw 1) and +17.5 (v1f). About 2 µs remains unattributed at T=8 (at T=1 the table closes to 0.4 µs). If the unpooler wait is really MoE tail, it is double counted, and the unattributed part grows to about 4 µs.

Two honest caveats for the learning reader:
1. **Draw noise.** stack10 itself is 105.5 µs in one judge draw and 110.1 µs in another at v1s. Against the mean of both draws the T=8 gap is +17.0 / +15.5 (v1s / v1f), not +19.4 / +15.5. The structure above does not change, but the "+19" is the high end.
2. **Do not read the MoE span as the MoE cost.** It contains wait. The 6.2 comes from the MoE board; the 7.3 is a residual of the layer, not a direct measurement.

## 5. What would settle the open points (smallest distinct tests, none run here)

1. One nsys timeline of keell p3 at v1s (and d1s): confirms the unpooler wait (R5) and counts real inter-kernel gaps. It is the same pass as the standing nsys rule.
2. A judge check of `cand_keell_p3_sow.py` (R1): the only number in this file that I expect to be worth more than 2%.
3. A yes/no from Yannic on R2: "Should keell p3 follow trx p2 and call `_boundary2` with `nu=1024` without `F.pad`?" (recommended: yes, since trx p2 passed the G3 review with exactly that, and it is worth about 1.6 µs at d1 and 3.3 µs at v1).

## Provenance

Scripts: `/tmp/attr_calc.py`, `/tmp/sec1_gen.py` (parse the four `.json` profile reports; stage by regex on the printed kernel name). All spans, events and "yours" values are read from the `.json` `profiles[i].report` and `benchmarks[i]` fields at index 0 (d1s), 1 (d1f), 6 (v1s), 7 (v1f). Sources read: `keell/AUDIT_sol.md` (v1–v3), `trx/AUDIT_opus.md`, `smallt_onelayout_20261102/NOTES.md`, `dev/kb/judge_checks.md` rows `1c51e51c`, `484c9891`, `d311b8ff`, `6c27b109`, `295ea48e`, `544d88ce`, `4d5c4196`, `dev/kb/decode_layer.md`, `dev/kb/decode_layer_20261101.md`, `decode/leads_20261101/README.md`, `dev/research/serving_portability_audit_2026-10-31.md`.
