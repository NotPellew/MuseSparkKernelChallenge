# VERIFY bundling / read-once ideas — Grok, 2026-10-27

Independent check of Yannic's bundling list (`BUNDLING_IDEAS`, 2026-10-27) and of the scale-index lead. CPU only. No okc check, no submit, no GPU. Current kernel family: `problems/moe_w4a16/r20/cand_r20_fc.py`. Feed numbers from `dev/kl_probe/moe_feed_2026-10-27.md` (r14–r19 family on the H200). This note does not edit the backlog.

The scale histograms below are from `problems/moe_w4a16/nvfp4.py` `random_weights` itself: one `torch.Generator`, `W13` with `leading=(n,)` then `W2` with `leading=(n,)`, which is the order `generate_weights` uses. A per-expert loop (randint one expert, randn one expert, repeat) is the same distribution and is **not** the judge tensor: official `randn` starts only after every expert's codes. Slice, code-entropy, and `wide_scales` rows are single `random_weights` calls, so they are the judge's draw.

## Verdict

| Idea | Where it stands | Verdict | MoE board | decode_layer | Why |
|---|---|---|---|---|---|
| Scale (b) 5-bit index, per matrix, fallback if distinct > 32 | New. Best format that fits this generator. Backlog M10 estimates +2–4% MoE / +2–3% decode. | **DROP** | Ceiling ~+1.9% geomean if the unpack is free and only bs 8/16/32 move. Expected value is inside the ±1.5% CI. | Ceiling ~3.0 µs on a 187 µs d32s layer (~1.6%). v32 does not move. | 4.17% fewer expert bytes, 0 escapes in 168 matrices. The bytes are real. The time is not: dequant+MMA is already co-bound with the loads, and a LUT is the path `cand_r20_fc` already compiles out. |
| Scale (a) 6-bit index, fixed 47-entry table | New. Always lossless on this generator. | **DROP** | ~2/3 of (b), same unpack. | ~2 µs ceiling at d32s. | Dominated by (b). 192 B/row is sector-aligned, which is the only thing it does better, and that does not pay for a build. |
| Scale (c) 4-bit index + escape | New. | **DROP** | The 5.41% net-byte figure does not become time. | Same. | Element escape 1.300%, but 96.3–96.9% of 256-scale rows contain at least one escape. A row fallback stores the raw row. |
| 1. Fuse K1→K2, keep the intermediate on chip | **Being built.** Opus `fsk` (`DESIGN_r21.md`, ~19:30 UTC, nothing checked). Kimi `zgc` (`r21k/`) is a different fuse: K2 epilogue + grid-wide combine, not an on-chip intermediate. | **KEEP** the fsk schedule. Drop the "HBM round trip" framing. Do not open a second intermediate-cache lane. | fsk's own forecast. Kill: effective (W13+W2)/time ≥ 3.6 TB/s. | Same engine, after it wins on the MoE board. | K1's fp32 `y` is ~16 KB per local pair: 0.80 MB at bs32 (50 pairs), 3.08 MB at bs128 (192.7 pairs). L2 is 50 MB. The cold flush is before the call, so the K1→K2 read is an L2 hit. The fuse is worth launch and schedule, which DFL already overlaps at bs≥8. |
| 2. Entropy-coded 4-bit codes | Measured here. Backlog M12. | **DROP** on kernel boards. | 0 | 0 | Codes are `torch.randint(0, 256)`. One full W13, seed 5252: nibble entropy **4.000000** (counts ~2.095e6 of each of 16). Variable-length decode on the inner loop buys no bytes. |
| 3. Reuse each weight across more tokens | **Already done.** Backlog M13. r18 adaptive 8/16-token tiles, per-expert grouping, dequant-once K1 at buckets 256/1024. | **DROP** as new work. | 0 new | 0 new | At bs1 there is nothing to share. At bs256 the kernel is compute-bound (full 222 µs vs wonly 140). Cross-call reuse is not allowed. |
| Merging two layers' matrices | List's own rejection. | **DROP** | — | — | SwiGLU sits between gate/up and down. |
| Shared low-rank across experts | List's own rejection. | **DROP** | — | — | Lossy. `TASK.md` line 76. |
| Even persistent MoE schedule | **Being built** as fsk. wsk is already persistent at bs 128/256 (r20). | **KEEP.** This is the MoE work. | bs1–64 consume rate (board is ~3.2 TB/s vs a 4.0–4.4 roof). | d32s MoE is 137 of 187 µs busy. | Routing-independent balance is what protects held-out reruns. Not additive with a separate TMA project. |
| TMA producer pipeline | r20b already measured large copies. Old in-kernel PT/BK/cp.async rings lost (`DESIGN_r9_prior-art.md` §6). | **KEEP only inside fsk**, under fsk's kill criterion. Do not start a third TMA lane. | The condition "a stream probe beats 3.6 TB/s" is already met for contiguous ≥8 KB TMA (4.37–4.41). Flat LDG of these experts is 3.6–3.7, and the kernel's wonly probe is 3.57. | Only if fsk wins and is ported. | A producer that cannot beat 3.57 on this expert layout does not change the board. |
| L2 prefetch at bs1–4 | **Measured lost.** | **DROP** | 0, and it has been slower. | 0 | `NOTES` ~1479–1513. Backlog "Do not repeat": MoE pf/pf2/pf4 and K1→W2 prefetch, neutral to much worse. `DESIGN_r9_prior-art.md` §6 says the same. |
| bf16 one-kernel router / small-layer fusions | **Measured lost.** | **DROP** for this list. | — | Does not move decode rank. | Every legal split-keeping router variant lost, including the H200 first-writer at 1.22–1.25× (backlog B4). The list's "rank → top 50" claim for that router does not hold. B2/B3 stay with the bf16 owner. |
| Entropy-coded weights on the serving track | Not measurable here. No checkpoint in the repo. | **DROP** until a real histogram exists. | — | — | Kernel boards use this generator. Serving (Nov 5–19) uses Muse Spark weights. Histogram the checkpoint before anyone writes a decoder. |

Recommendation: the next days stay on the even MoE schedule (fsk). zgc is the combine-side race. The scale lead is a confirmed fact about this generator and a rejected time claim. Do not spend an H200 slot on it unless fsk's kill criterion has already fired and a lab is otherwise idle. The optional overturn is named under (b), not as the default next measurement.

## 1. What was measured

### 1.1 The alphabet

Positive finite E4M3 values in `[8, 448]`: **47**. Exponent fields 10–14 give 40 values; exponent 15, mantissa 0–6, gives 256, 288, 320, 352, 384, 416, 448. A 6-bit index has 64 slots, so this set always fits with no escape. A 5-bit index has 32 slots. Positive finite E4M3 overall is 126 values; `wide_scales` uses 119 normals.

`random_weights` default (`nvfp4.py` 108–123): codes `randint(0, 256)`, scales `exp2(7 + 0.4·z).clamp(8, 448).to(float8_e4m3fn)`, then one fp32 global scale. `wide_scales=True` draws log-uniform from `2^-6` to 448. MoE `WEIGHTS_SEED` is 5252. Decode `WEIGHTS_SEED` is 5353, same `random_weights`, then `gs *= exp(randn)`. That extra multiply changes the global scale only. It does not change block-scale bytes.

### 1.2 Slice, six seeds (reproduces the lead)

One `random_weights(2048, 4096)` per seed. `n = 524,288` scales.

| seed | distinct | H (bits) | top 8 | top 16 | top 31 | esc rate outside top 16 | outside [8, 448] |
|---|---|---|---|---|---|---|---|
| 0, 1, 7, 5252, 5353, 99 | 29–31 | 3.7117–3.7150 | 78.7–78.8% | 98.676–98.712% | 100% | 1.29–1.32% | 0 |

Seed 1 is H = 3.7150, top 16 = 98.676%, 31 distinct. Seed 5252 is 31 distinct, H = 3.7141, top 16 = 98.712%. The orchestrator's 3.715 bits / 31 distinct / 98.69% is this generator.

### 1.3 Full experts, official API

168 matrix-draws: seeds 5252 and 5353 at `n=8` and `n=32`, seed 1 at `n=4`, each as W13 (8192×4096) and W2 (4096×4096). The `n=8` and `n=32` calls are different tensors (one `randint` of the whole leading dimension), not prefixes of each other.

| draw | pool distinct | pool H | per-matrix distinct min/mean/max | per-matrix esc outside top 16 | per-matrix esc outside top 32 | outside [8, 448] | 256-scale rows dirty for a top-16 table |
|---|---|---|---|---|---|---|---|
| s5252 W13 ×32 (judge shape) | 33 | 3.7136 | 30 / 31.06 / 32 | 1.300% | **0** | 0 | 96.31% |
| s5252 W2 ×32 | 32 | 3.7134 | 30 / 30.62 / 32 | ~1.30% | **0** | 0 | 96.75% |
| s5353 W13 ×32 (decode seed) | 33 | 3.7136 | 30 / 31.12 / 32 | 1.298% | **0** | 0 | 96.61% |
| s5353 W2 ×32 | 32 | 3.7135 | 29 / 30.75 / 32 | ~1.30% | **0** | 0 | 96.29% |
| s5252 W13 ×8 | 33 | 3.7135 | 30 / 31.12 / 32 | 1.298% | 0 | 0 | 96.81% (e0) |
| s5252 W2 ×8 | 32 | 3.7133 | 30 / 30.88 / 32 | ~1.30% | 0 | 0 | 96.09% |
| s5353 W13 ×8 | 32 | 3.7136 | 30 / 31.00 / 32 | 1.298% | 0 | 0 | 96.18% |
| s5353 W2 ×8 | 32 | 3.7142 | 30 / 30.75 / 31 | ~1.30% | 0 | 0 | 96.58% |
| s1 W13 ×4 | 32 | — | 30 / 30.50 / 31 | ~1.30% | 0 | 0 | 96.63% |
| s1 W2 ×4 | 31 | — | 30 / 30.75 / 31 | ~1.30% | 0 | 0 | 96.90% |

What survives:

- **(b) fits with zero escape** on every measured matrix. Max per-matrix distinct is 32, so a per-matrix 5-bit table needs no escape on this sample.
- **A global 32-entry table does not fit.** Pooled distinct is 32 or 33 (5252 W13 ×32 and 5353 W13 ×32 are both 33). The table has to be per matrix, or the index has to be 6 bits.
- **(a) fits globally** for this generator: 47 legal values, 6-bit slots, no escape, and no per-matrix table.
- **(c) does not fit as a tile format.** Element escape is only 1.300%, but a 256-scale row (the kernel's scale row, 256 B today) is dirty on 96.3–96.9% of rows. Theory for an i.i.d. 1.30% escape is `(1 − 0.013)^256 ≈ 3.5%` clean rows, which matches. A per-row fallback therefore saves nothing. The escapes are sprinkled, not clustered.
- **Nothing in the default generator leaves `[8, 448]`.** `outside = 0` on every draw.

### 1.4 Codes

One full W13, seed 5252: nibble entropy **4.000000**. Byte entropy 7.999990 (the maximum is 8). There is no skew for an entropy code to buy.

### 1.5 `wide_scales`

One W13 expert, seed 5252, `wide_scales=True`: `n = 2,097,152`, **119 distinct**, H = 6.8732, top 16 covers 17.2%, and 1,268,183 scales (~60.5%) are below 8. A 2048×4096 slice is the same picture (119 distinct, H = 6.8728). None of (a), (b), or (c) fit. 6 bits cannot name 119 values.

Grep of `reference.py`, `nvfp4.py`, both `TASK.md` files, and the decode harness: **no scored case, no test, and no nearby case passes `wide_scales=True`.** `generate_weights` never does. The flag is the function default plus a local self-test in `problems/decode_layer/PRESUBMIT_sonnet_o10i.md` ("120 of 120 OK") and comments in `DESIGN_r9_prior-art.md` and `REVIEW_EARLY.md`. A held-out rerun can turn it on. The fallback then keeps correctness and deletes the speedup.

### 1.6 Bit exactness of the fast path

For all 47 legal bytes, `(byte * 16 + 0x7700) & 0xFFFF` viewed as bf16 equals `float(e4m3) * 2**118` cast to bf16. **0 mismatches.** That is the value `scale2x` already produces (`cand_r20_fc.py` 398–422, and the same formula at the mkw and wsk copies, lines 2755–2758 and 3823–3825). A LUT that stores raw fp16 of the scale is the wrong operand: the HMUL2 consumes bf16 of `sf · 2^118`. Raw fp16 of these 47 scales is also 47 distinct numbers, and it is still the wrong dtype.

The per-expert global scale `gsc` (`gs * 256`) is one fp32 multiply in the epilogue (`cand_r20_fc.py` 902–917: `z0 = acc * gs * nw[row]`). Decode multiplies `gs` by an extra `exp(randn)` per expert. Do not bake `gs` into the scale LUT. It is a different number per expert, it is fp32, and folding it in would be lossy for no byte saving (it is not in the block-scale stream).

## 2. Bytes, then time

### 2.1 Per expert

`D = 4096`. Three matrices. Bytes/value = `0.5 + 1/16 = 0.5625`. Scale share = `1/9 = 11.111%`.

| | bytes |
|---|---|
| One expert (W13 + W2) | 28,311,552 |
| W13 (8192×4096) | 18,874,368 |
| W2 (4096×4096) | 9,437,184 |
| Scales per expert | 3,145,728 |
| (a) 6-bit, tight, no escape | save 786,432 (25% of scales, **2.778%** of the expert) |
| (b) 5-bit, tight, no escape | save 1,179,648 (37.5% of scales, **4.167%**) |
| (c) 4-bit raw | save 1,572,864 (50% of scales, 5.556%) |
| (c) plus a raw escape byte at the measured 1.300% | net save ≈ 1,531,970 (**5.41%**), and this net is unavailable because the dirty rows fall back |

At the wonly rate of 3.57 TB/s (`moe_feed` §2: bs16 K1, 220 MB / (66.77 − 5.18) µs), 1e6 bytes is 0.280 µs. Per touched expert, fully exposed: (a) 0.220 µs, (b) 0.330 µs, (c)-net 0.429 µs. These are ceilings.

### 2.2 MoE scored shapes

The kernel reads every touched expert. The floor's `0.75 × router_distinct` is the judge's credit, not the traffic. Distinct means are the 200-seed CPU run cited in `VERIFY_moe_2026-10-27.md` and `DESIGN_r21.md` (bs 1/8/16/32/128: 2.56 / 8.54 / 12.05 / 16.17 / 22.58; bs256 24.79 from the same 200-seed run). A 40-seed rerun this session landed on 2.55 / 8.62 / 11.85 / 16.23 / 22.02 / 24.32. The table uses the 200-seed means. Shape times are r19 FC, `DESIGN_r21.md`.

Fully exposed µs at 3.57 TB/s, if the unpack is free:

| bs | experts | (a) MB / µs | (b) MB / µs | (c)-net MB / µs | shape µs | what that shape actually is |
|---|---|---|---|---|---|---|
| 1 | 2.56 | 2.013 / 0.56 | 3.020 / 0.85 | 3.922 / 1.10 | 33.0 | Latency. Feed study: K1 22 vs 13.6 µs stream, K2 12.9 vs 6.8, ~14 µs non-streaming, 3–5 round trips per SM. A shorter scale row does not remove a round trip. Realistic ≪ 0.85 µs. |
| 8 | 8.54 | 6.72 / 1.88 | 10.07 / 2.82 | 13.08 / 3.66 | 76.1 | Wall time already equals the K1 stream (DFL overlap complete, `DESIGN_r21`). Feed-exposed. |
| 16 | 12.05 | 9.48 / 2.65 | 14.21 / 3.98 | 18.46 / 5.17 | 106.4 | full ≈ loads-only. Feed-exposed. |
| 32 | 16.17 | 12.72 / 3.56 | 19.08 / 5.34 | 24.77 / 6.94 | 136.2 | Same. |
| 128 | 22.58 | 17.76 / 4.97 | 26.64 / 7.46 | 34.59 / 9.69 | wsk | Mixed. r20 wsk owns this bucket. |
| 256 | 24.79 | 19.50 / 5.46 | 29.24 / 8.19 | 37.98 / 10.64 | compute-bound | full 222 vs wonly 140. Realistic ~0. |

Free-unpack ceiling on the six-shape geomean, giving bs 8/16/32 their full (b) fraction (2.82/76.1 = 3.71%, 3.98/106.4 = 3.74%, 5.34/136.2 = 3.92%) and giving bs 1, 128, and 256 nothing:

`(1.0371 × 1.0374 × 1.0392)^(1/6) − 1 = +1.9%`.

That is the top. It is already under the backlog M10 estimate of +2–4%, and it assumes the unpack is free. It is not (section 3). The ±1.5% CI sits on top of this. A result inside that band is not a board move.

### 2.3 Decode buckets

Same expert shape, 32 local experts, seed 5353, same default scale law. Distinct below is inverted from `speed_of_light_ns`, not counted from tokens: expert µs = floor − (non-expert bytes / 4.8 TB/s), distinct = expert bytes / `(0.75 × 28,311,552)`. Sliding and full agree, which is the check that the inversion is reading the MoE term.

| shape | distinct (sliding / full) | (b) fully exposed µs at 3.57 TB/s |
|---|---|---|
| d1 | 2.49 / 2.50 | 0.82 |
| d16 | 7.62 / 7.45 | 2.5 |
| d32 | 8.94 / 9.06 | 2.95 |
| v1 | 7.50 / 7.49 | 2.48 |
| v16 | 18.38 / 18.51 | 6.1 |
| v32 | 21.31 / 21.38 | 7.0 |

d32 sliding MoE is K1 64.1 + K2 56.3 + combine 16.9 ≈ **137 of 187 µs** busy (`bottlenecks_2026-10-27.md`, profile `3ae65678`). A 3.0 µs cut is 1.6% of the layer and 2.2% of the MoE busy time, before the unpack, and the combine does not shrink. v32 sliding MoE is **376 of 464 µs** and about 4× its floor: compute-bound, same as MoE bs256. The 7 µs ceiling does not move it. Decode score is the geomean of six loads. Two of them (v16, v32) are the heavy compute side, and d1 is latency. A +2–3% decode claim needs several of those loads to move by more than the ceiling. They will not.

## 3. What the kernel does with a scale today

Three copies of the same fast path, in the board `moe_gemm`, in mkw, and in wsk. `scale2x` (`cand_r20_fc.py` 409–422):

- Fast path, `sf_fast` true: one `__byte_perm` plus one IMAD (`×16 + 0x77007700`), then low/high bf16×2 broadcasts. Two scale bytes per call.
- `SFGEN` true: a 256-entry smem LUT of those same bf16×2 patterns. This is the **slow fallback**, compiled only when some scale byte is not a positive normal E4M3. Prepare sets `sf_fast` at lines 2188–2191. The default generator always takes the fast path (`outside = 0`).

Inner loop, wsk tile (`4178–4207`), which is the shape the feed study is about: a 2304 B tile = 2048 B codes + 256 B scales. `soff = base + 2048`. One `lds64` pulls 8 scale bytes. `scale2x` runs once per two 32-bit code words, then `dequant13` (the L13 9-int unpack) and **4× HMUL2** per code word. The board loop (around 819–870) is the same pairing: one `scale2x` per `cc`, two code words, 4 HMUL2 each.

So per 32-bit code word today, fast path:

- 0.5 × (PRMT + IMAD + two broadcasts)
- 9 integer ops of `dequant13`
- 4 HMUL2

A 5-bit LUT replaces the half PRMT+IMAD with an unaligned 5-bit extract plus an LDS. It does **not** remove the 4 HMUL2s. It does **not** remove `dequant13`. It puts back the class of operation `SFGEN` already lost, on a kernel the feed study measured at its issue ceiling.

Feed study, H200, this family:

- Dequant is ~13.5 non-MMA SASS ops per code word, and at most ~1 more op is saveable.
- comp (compute-only) = 87–90% of full, so the whole compute path is nearly co-bound with the loads. full ≈ loads-only at bs16/32.
- DQL, a 4-op fake dequant, saved only 4–6% at bs16/32, and that was on the older 11-op dequant. The 9-op L13 path has less to give.
- HS, dropping half the HMUL2s, saved 1–2%. A LUT does not drop any HMUL2.
- Scale bytes are called inherent, not overhead: 256 B per row-block step, 11% of the bytes. The steady wonly rate, 3.57 TB/s, matches a flat stream of these experts (~3.6 TB/s), not the 4.8 spec.
- Backlog merge note: about 0.8% per removed inner-loop instruction, and the kernel is at its own IPC ceiling. Adding an LDS is the wrong direction on that budget.

### 3.1 Would the bytes show up as time?

On bs1 and d1, no. The loss is round trips, prologue, the KS reduction, and the tail. Shortening each scale row by 64–96 B does not remove a transaction when a CTA only has 3–5 in flight.

On bs256 and v32, no. Compute is the longer pole (222 vs 140 µs; v32 MoE at ~4× floor).

On bs8/16/32 and on d16/d32, the load side is the longer pole by about 10–13% (comp = 87–90% of full, full ≈ loads). A free 4.17% shrink of the expert stream would still leave loads longer than compute, so in that narrow sense the bytes are exposed. Two things eat it:

1. The unpack tax. Replacing PRMT+IMAD with extract+LDS is a cost, and the only scale-arithmetic cut that has been measured (HS, −2 HMUL2) returned 1–2%. The expected remainder of a 3.7% shape move is inside the noise.
2. Alignment. Today the tile is 2304 B = 36 × 64 B sectors (2048 codes + 256 scales). A 6-bit row is 192 B = 3 sectors, tile 2240 B, still aligned, and it only saves 2.78%. A 5-bit row is 160 B = 2.5 sectors. Packed tight, the next tile's codes start at a 32 B offset, so every later sector splits. Pad the 5-bit index out to 192 B to stay aligned, and the byte cut collapses to the 6-bit cut while the unpack stays. The feed unit is 144 B per warp per code word (128 B codes + 16 B scales). Changing the scale width changes the box the copy instruction issues.

`DESIGN_r9_prior-art.md` line 381 already parked this: "Lossless scale compression: about 5.6% of bytes… `wide_scales` exists… held-out weights may not compress. Last-mile only. Do not spend checks." The 5.6% figure is the raw 4-bit cut (half of 11.1%). The measurement here says even that cut is not available, and the cut that is available (4.17%) is smaller than the number that note already declined to spend checks on.

## 4. Rules

`problems/moe_w4a16/TASK.md` line 76, and the same sentence in `problems/decode_layer/TASK.md` and the root `TASK.md`: repack in `prepare()`, compress losslessly, NVFP4 stays NVFP4 or smaller, dequant inside the kernel is fine. `prepare()` is untimed, up to 300 s. Building a per-matrix table there is allowed.

A bijection from a small index back to the exact E4M3 byte, decoded to the same bf16(`sf · 2^118`) pattern the fast path already emits, is bit-exact on the 47 legal values (section 1.6, 0 mismatches). That satisfies the letter on this generator. A format that stores a rounded fp16 scale and HMUL2s it as bf16 does not: it is a different value, and it is the wrong dtype for the instruction the kernel uses.

`wide_scales`, and any real checkpoint whose scales leave the 47-value set, must fall back to the raw bytes. The fallback is what keeps the letter. It is also what makes the speedup vanish on the rerun that turns the flag on, and AGENTS.md says a kernel that is much slower on a nearby shape gets a closer look. Two code paths (indexed vs raw) are that risk.

Serving (Nov 5–19, the prize) uses real Muse Spark weights. Kernel boards carry no prizes. Top 50 overall at kernel close get serving-queue priority. This generator's alphabet is not a promise about a checkpoint: `wide_scales` is the in-tree counterexample, 119 values, entropy 6.87. No checkpoint is in the repo, so there is nothing to histogram. Shipping an index format tuned to `log2 ~ N(7, 0.4)` into the serving patch, without that histogram and without a fallback that is just as fast, fails the north star in AGENTS.md (upstreamable speedups on the weights that actually run).

## 5. The one measurement that would overturn a DROP

Only (b) has a measurement that could change the verdict. It is not the default next lab.

One H200 lab. Not an okc check. Not built into `cand_r20_fc.py` while fsk and zgc own that load path.

- bs16 and bs32, both.
- wonly **and** full.
- Three payloads, same copy path: 256 B (today), 192 B (the aligned 6-bit size), 160 B (tight 5-bit). This column answers whether the bytes are even visible. If wonly does not drop by ~3% on the 160 B payload at both batch sizes, stop.
- A second column on the full kernel: dummy 5-bit extract + LDS in place of `scale2x`'s PRMT+IMAD, scales still the raw bytes. This is the unpack tax alone.
- Adopt only if the **full** kernel drops by ≥3% at both bs16 and bs32 with the packed payload and the real unpack. A wonly-only win does not count: comp is 87–90% of full, and the unpack sits on that side.

(a) needs no measurement; it is dominated once (b) has been rejected, and the 192 B column above is its byte experiment for free. (c) needs no measurement; the row-dirty rate already killed it. Entropy coding needs no kernel measurement; the histogram is 4.000 bits. Fuse, TMA, L2 prefetch, the bf16 router, and weight reuse are already assigned or already lost. Their deciding measurements have been run.

## 6. Notes on the other lanes, so this list does not spawn a third

- fsk (`DESIGN_r21.md`) is the even persistent schedule plus the K1→K2 fuse. Its problem statement is the consume rate (~3.2 TB/s vs a 4.0–4.4 roof), the tail from 590 KB tasks, and DFL waiting on all 32 K1 tasks of an expert. The intermediate-on-chip story is not the mechanism (section verdict, row 1). Leave fsk's kill criterion alone: effective (W13+W2)/time ≥ 3.6 TB/s.
- zgc keeps the r20_fc GEMM feed and replaces K3 with a grid-wide combine. That targets the combine spans (4–20 µs), which a scale index does not touch. It is not an on-chip-intermediate design, and it should not grow one.
- r20b (job `78ea6fad`): contiguous TMA ≥ 8 KB reaches 4.37–4.41 TB/s; a 1-lane 2 KB TMA does 2.33–2.38; flat LDG of these expert codes is 3.6–3.7. The TMA win is about bulk size, which is fsk's "one big TMA per ring stage", not a new pipeline.
