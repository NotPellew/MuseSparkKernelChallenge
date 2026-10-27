# VERIFY — bundling / read-once ideas + the E4M3-scale-index lead

DeepSeek, 2026-10-27. Independent verifier (second opinion to a Grok pass; I did not read its verdict).
Target files: `problems/moe_w4a16/r20/cand_r20_fc.py` (board) and `problems/decode_layer/cand_o11a_cz_frozen.py`
(the same kernel family). Input: Yannic's `BUNDLING_IDEAS_2026-10-27.md`, `dev/kl_probe/moe_feed_2026-10-27.md`,
`dev/research/ideas/BACKLOG_2026-10-27.md` (row M10), `DESIGN_r21.md` (Opus/fsk), `DESIGN_r21k.md` (Kimi/zgc).

Tags: **[cpu]** = measured here by running the judge's own generator arithmetic in torch on CPU;
**[sass]** = `nvcc 13.4 -arch=sm_90a -O3` on the extracted inner loops, counts from `nvdisasm`;
**[calc]** = arithmetic on quoted measurements; **[quoted]** = repo doc I did not re-run.
No `okc check`, no submit, no GPU run.

---

## 0. Verdict table

| # | idea | status | verdict | MoE board | decode_layer (d32s) | one-line reason |
|---|---|---|---|---|---|---|
| 1 | Keep K1→K2 intermediates on chip (fuse the two GEMMs) | **already partly done + being built twice**: r14 DFL is in DEFAULTS [quoted feed §2b]; `moe_mega` (K1+barrier+K2+barrier+combine, bs≤64) is **already written** in `cand_r20_fc.py:1507` but never dispatched; `fz` (combine inside K2) is dispatched by default (`FEATURES.FUSE`, `:2549`). Opus builds "fsk" (`r21/`), Kimi builds "zgc" (`r21k/`) | **KEEP — but it is their race, not a new idea** | +1…+2 µs at bs1, +3…+8 µs at bs8–32 (≈+1.5–5 % on those shapes); ~0 at bs128/256 | same shape of win (combine is 16.9 µs of 184.5 at d32s) | the premise is wrong on bytes: `inter` never reaches DRAM (21 KB…3.2 MB, read back at an L2-grade reuse distance). What is left is one launch + the K2 ramp + the K3 combine |
| 2a | Entropy-code the 4-bit **codes** (shorter codes for common values) | **measured before** (BACKLOG "Do not repeat" / this file) | **DROP** | 0 | 0 | codes are `torch.randint(0,256)`: measured H = 3.999999 bits/nibble, 7.999990 bits/byte [cpu]. There is nothing to code. |
| 2b | **6-bit scale index** (a), table over the 48 E4M3 codes in [8,448] | **new**; noted once as "last mile" in `DESIGN_r9_prior-art.md:381` ("about 5.6 % of bytes … last-mile only"), never counted or built | **KEEP (small, sequenced after the r21 race)** | **+1.3…+1.8 %** (2.78 % of weight bytes, ~0.6–0.9 of it converts) | **+1.3…+2.0 %** | always lossless, no escape path, but only −2.78 % bytes and it costs ~+1.5–2 ops per code word |
| 2c | **5-bit index + escape** (b), 32-entry table 0x5F..0x7E | **new** | **NEEDS-MEASUREMENT** (best trade, one lab probe decides) | **+2.0…+2.6 %** | **+2.0…+3.0 %** | −4.17 % bytes for the *same* op cost as 6-bit; escape mass 1.5e-8 (0.03 scales per matrix) so a never-taken branch or a 0.4 %-of-matrices fallback suffices |
| 2d | **4-bit index + escape** (c), 16-entry table 0x68..0x77 | **new** | **DROP** | ≤ +1.5 % (not the +3.4 % the bytes promise) | ≤ +1.5 % | 1.30 % escape rate is 27 k escapes per matrix; one warp instruction covers 64 scales, so **57 % of warp groups** would take the escape path. The escape traffic (≈0.28 B/scale) eats over half the 0.5 B/scale saving. |
| 3 | Reuse each weight for more tokens | **already done** (the file says so; r18 adaptive tiles + r19 dequant-once buckets) | **DROP (nothing to build)** | 0 | 0 | reuse is capped by routing concentration (bs1: 1 pair/expert); at bs≥128 the kernel is compute-bound (`full 222 µs vs weights-only 140`) [quoted feed §1b] |
| 4 | Merge two layers' matrices | impossible (nonlinearity between) | **DROP** | — | — | correct as stated |
| 5 | Shared low-rank structure across experts | lossy | **DROP** | — | — | not allowed, and a real accuracy hit |
| L1 | Even persistent schedule / balanced per-CTA work | **being built** (fsk does exactly this: strips of 31.03 columns/CTA, ≤1.031 imbalance) | **KEEP (biggest lever, already owned)** | the r20/fsk upside | the r20/fsk upside | this is the only line that attacks the 3.2→3.57 TB/s consume-rate gap |
| L2 | TMA producer pipeline at bs≥16 | **measured** (H200 r20b: TMA 4.37–4.41 TB/s with ≥8 KB ops [quoted BACKLOG:90–96]; judge steady state already 3.57 TB/s = flat stream [quoted feed §2a]) | **DROP for the board**, keep for serving | ~0 | ~0 | the feed is not the limiter on judge nodes; the lab's 4.4 TB/s is a rental-node number |

**Bottom line.** Of Yannic's list, one idea is already done (3), one is dead on measurement (2a), one is
impossible (4, 5), and the one worth building (1) is already being built twice by better-positioned agents.
The orchestrator's new scale lead is **real but ~2× smaller than the backlog row M10 estimates**
(≈+2–4 % MoE, ≈+2–3 % decode): 2 of the 6 MoE shapes are compute-bound and bs1 is latency-bound, so a
constant 2.78 %/4.17 % byte fraction lands as +1.3…+2.6 % on the MoE board and +1.3…+3.0 % on decode.
It is legal, it is seed-proof, and it is a *post-race* delta on the winner's file — not a parallel lane.

---

## 1. Yannic's three ideas, one by one

### 1.1 "Keep intermediates on chip (fuse K1→K2)" — KEEP, but the premise is wrong

The claim is "today K1 writes its output to HBM and K2 reads it back". It does not reach HBM.

`inter` is `torch.empty((bs*8, HD), bf16)` (`cand_r20_fc.py:2352`), pair-indexed, written by K1's epilogue
and read by K2 as its `x`. Touched bytes at the scored shapes [calc: 8 KB per local pair]:

| bs | local pairs (mean) | `inter` written | L2 |
|---|---|---|---|
| 1 | 2.6 | 21 KB | ≪ 50 MB |
| 8 | 13.6 | 111 KB | ≪ |
| 16 | 25.6 | 210 KB | ≪ |
| 32 | 50.0 | 410 KB | ≪ |
| 128 | 192.7 | 1.6 MB | ≪ |
| 256 | 393.9 | 3.2 MB | ≪ |

And it is already overlapped: r14's DFL per-expert dataflow is in DEFAULTS, so K2's task for expert *e*
starts as soon as *e*'s last K1 task releases. The reuse distance is one expert's W2 stream (9.4 MB), which
fits L2, so the round trip is an L2 round trip, not DRAM. **The answer to the idea's own "to check" question
is: yes, it is already resident.**

So what is actually left?

- one graph node (~0.5–1 µs; the judge subtracts ~4 µs of replay fixed cost per TASK.md, and M7 measured
  launch+routing at 2.6–5.4 µs over an empty graph for the whole chain),
- the K2 ramp at bs1–8 (feed §2b: K2 launches 396 CTAs for 333 tasks — one wave, pure latency),
- and, separately, the K3 combine (**4.1 / 9.2 / 20.4 / 16.8 / 20.3 / 36.0 µs at bs 1/8/16/32/128/256**,
  profile `9578a411`, verified).

This is precisely what fsk and zgc target, and both are further along than a fresh start: r20's `moe_mega`
already does K1 → grid barrier → K2 + sum z² → barrier → combine in one kernel (built, self-tested, **not
dispatched** — `_fused()` never calls `ext.mega`), and `fz` (combine folded into K2) *is* dispatched by
default. My verdict: **KEEP the direction, DROP it as a new work item** — it belongs to the r21 race. If
neither fsk nor zgc lands, wiring the existing `moe_mega` into `_pick()` is the cheap fallback (zero new
code, one dispatch branch, one lab A/B).

Expected gain, my own numbers: bs1 +1…+2 µs (3–6 %), bs8–32 +3…+8 µs (2–5 %), 0 at bs128/256 where the
combine is 7–9 % of a compute-bound shape and there is no launch to remove. zgc's own table (1–8 µs) is in
that band; fsk's additional claim depends on beating 3.57 TB/s, which the feed study says is the box's
stream ceiling — so fsk's *feed* premise is the weaker half of its design, its balance premise is the strong half.

### 1.2 "Fewer bits per weight, losslessly" — two halves, one dead, one alive

**(a) The 4-bit codes: DROP, measured.** `random_weights` draws `torch.randint(0, 256)` per byte
(`nvfp4.py:115`), so the codes are uniform by construction: I measured H = **3.999999 bits per nibble and
7.999990 bits per byte** over 16.8 M bytes [cpu]. There is no code distribution to entropy-code, and no
run-length or nibble-pair structure. (The 12-bit lskc precedent, `dev/compress/czk.cu` + okc lab
`cz_check4`, is a *BF16* weight codec on a different problem — it does not transfer.)

**(b) The E4M3 block scales: alive.** One scale per 16 values = 1/16 B per weight = **11.11 % of the NVFP4
stream** (3,145,728 B of 28,311,552 B per expert). The scales are *not* uniform: log2 ~ N(7, 0.4) clamped to
[8,448] (`nvfp4.py:119–123`). That is the orchestrator's lead and it holds up — see §2–§4.

### 1.3 "Reuse each weight for more tokens" — DROP, already done

Correctly marked ALREADY DONE in the input file. The r20 file already groups pairs per expert, reads each
expert's W13 and W2 exactly once (`DESIGN_r21.md` §0: "the whole cost is streaming the touched experts
once"), uses 8- or 16-token tiles adaptively, and has dequant-once buckets. The binding limit is routing
concentration (bs1: 2.6 local pairs over 2.56 experts = 1 pair/expert) and, at bs≥128, compute
(`full 222 µs vs weights-only 140 µs` [quoted feed §1b]). Nothing to build.

### 1.4 The two "what does NOT work" items — confirmed

Merging two layers' matrices is invalid through a nonlinearity (gate/up → SwiGLU → down). Shared low-rank
structure across experts is lossy and the rules forbid storing weights at a different precision. Both correct.

---

## 2. The scale lead, measured

### 2.1 What the judge's generator actually does

`reference.generate_weights(seed=5252)` calls `random_weights(2*4096, 4096, …)` and
`random_weights(4096, 4096, …)` with `leading=(256,)` and **`wide_scales` unset** (default `False`).

I grepped the whole repo for `wide_scales=True`: **zero call sites**. The only mention outside `nvfp4.py` is
`problems/decode_layer/PRESUBMIT_sonnet_o10i.md:178`, a hand-run robustness test ("wide-scale experts
(`wide_scales=True`, block scales 2^-6..448): 120 of 120 OK") — i.e. someone *tested* the kernel against a
wider scale distribution, but no test, scored, nearby or held-out case ever generates one. `decode_layer`
(`reference.py:100–101`) and `prefill_layer` use the same default. So **every judge case is log-normal,
clamped to [8,448]**, for any seed. Held-out seeds change the draws, not the distribution.

The support of `exp2(7+0.4z).clamp(8,448) → fp8_e4m3fn` is therefore fixed: E4M3 codes `0x50..0x7F`
(= [8,448]) plus nothing else. Measured population support: **33 distinct codes** in 64 M scales.

### 2.2 Entropy, distinct values, coverage — [cpu], the judge's own arithmetic

Full matrices (W13 = 8192×4096, W2 = 4096×4096 per expert, 2.1 M / 1.05 M scales), 8 seeds × 8 experts:

| quantity | measured | note |
|---|---|---|
| entropy H | **3.7137** (population) / 3.710–3.716 per matrix | matches the orchestrator's 3.715 |
| distinct codes per matrix | **30–32** (mean 31.08 W13, 30.73 W2) | population has 33 |
| top-4 coverage | 47.53 % | |
| top-8 | 78.79 % | |
| **top-16** | **98.697 %** | matches "98.69 %" exactly |
| top-24 | 99.9817 % | |
| top-32 | **99.9999985 %** | 0.03 escaping scales per 2.1 M-scale matrix |
| P(matrix has > 32 distinct) | **0.4 %** (1 of 256 matrices) | per-matrix-table fallback rate |

Two structural facts that make the codec cheaper than it looks:

- **the top-16 set is exactly the contiguous E4M3 range `0x68..0x77`** = {64, 72, 80, 88, 96, 104, 112, 120,
  128, 144, 160, 176, 192, 208, 224, 240}. Not "16 arbitrary values" — a 16-long byte interval, so the decode
  is `idx*16 + const` (one IMAD), not a table lookup.
- **the top-32 set is exactly `0x5F..0x7E`** (26 … 416), also contiguous. So the 5-bit code is *also* a pure
  affine decode.

### 2.3 Escape rates for (b) and (c) — [cpu]

- **(b) 5-bit, global 32-entry table 0x5F..0x7E:** escape mass 1.49e-8 → **0.031 escaping scales per
  matrix**; 3.1 % of matrices contain even one escape. With a *per-matrix* top-32 table instead, escape rate =
  P(matrix has > 32 distinct) = **0.4 % of matrices**, and zero escapes in 99.6 % of them. Either way, a
  never-taken branch or a per-matrix fallback to plain bytes is enough — no hot-path cost.
- **(c) 4-bit, global 16-entry table 0x68..0x77:** escape mass 1.299e-2 → **27,300 escaping scales per W13
  matrix** (13,600 per W2). That number is fatal, not because of the bytes but because of the warp: one
  `scale2x` covers 32 lanes × 2 scales = **64 scales**, and P(at least one of 64 escapes) = **56.9 %**. The
  escape path is therefore taken by more than half of all warp instructions, so it must be branch-free, so it
  costs an extra load per group — see §3.4.

### 2.4 wide_scales and other distributions (the generalization check)

For the record, with `wide_scales=True`: H = **6.873 bits**, **119 distinct** codes, top-16 covers only
**17.2 %**, top-48 47.1 % [cpu]. A 6-bit [8,448] table would cover **47 %** of it and escape on the rest, and
it includes subnormals and possibly zeros. That is exactly why the proposal's "fall back to the plain format"
is mandatory, and why this codec is *not* a single format — it is a per-bank format decision.

### 2.5 Exact bytes saved per call

Per expert: 28,311,552 B total, of which **3,145,728 B are scales (11.11 %)**. Saving is a *constant fraction*
of the MoE weight stream, independent of how many experts are touched:

| format | scale bytes | saving on scales | **saving on the whole NVFP4 stream** |
|---|---|---|---|
| (a) 6-bit | 0.75× | 25.0 % | **2.78 %** |
| (b) 5-bit | 0.625× | 37.5 % | **4.17 %** |
| (c) 4-bit | 0.5× | 50.0 % | **5.56 %** |
| perfect entropy coder | 0.464× | 53.6 % | 5.95 % (the floor; (c) is within 7 % of it) |

Per scored shape, using the measured touched-expert counts (r21 route stats, 200 seeds, CPU) and the r19
board times (profile `9578a411`):

| bs | experts | weight MB | board µs | achieved TB/s | 6-bit MB | 5-bit MB | 4-bit MB |
|---|---|---|---|---|---|---|---|
| 1 | 2.56 | 72.5 | 33.04 | 2.19 | 2.01 | 3.02 | 4.03 |
| 8 | 8.54 | 241.8 | 76.14 | 3.18 | 6.72 | 10.07 | 13.43 |
| 16 | 12.05 | 341.2 | 106.38 | 3.21 | 9.48 | 14.21 | 18.95 |
| 32 | 16.17 | 457.8 | 136.23 | 3.36 | 12.72 | 19.07 | 25.43 |
| 128 | 22.58 | 639.3 | 227.26 | 2.81 | 17.76 | 26.64 | 35.52 |
| 256 | 24.79 | 701.8 | 300.06 | 2.34 | 19.50 | 29.24 | 38.99 |

decode_layer is the same table: its MoE holds the same 32 experts of the same size, so a d32s call with ~16
touched experts saves 12.7 / 19.1 / 25.4 MB for (a)/(b)/(c).

---

## 3. The lead's kernel cost

### 3.1 How `cand_r20_fc.py` applies scales today

- **Layout:** scales are a lossless permutation of the E4M3 bytes into `uint8 [nrb, 16, 16, 16]`
  (`_repack_one`, `:2146–2170`), one **256 B chunk per row block per super-step**, adjacent to the codes in
  the IL2 block (`[8 × 2048 B codes][8 × 256 B scales]`, `_il2_copy`, `:2206`).
- **Every path is dimensioned on 2304 B/row-block/super-step**: `CPA_SLOT = 2304  // 4 × 512 B codes + 256 B
  scales` (`:189`), the TMA copies `bulk_g2s(…, 2048u)` + `bulk_g2s(…, 256u)` (`:474–475`), the mega/PT
  producer (`:663–666`, offsets `16384 + j0*256`, `GB*256u`), the wsk engine (`:4062`, `kidx * 2304`), and
  `_il2_copy`'s `[..., 256]` reshape. A compressed scale span is a **layout change in ≥6 places**, not an
  arithmetic change — in three load paths (LDG ring, CPA ring, TMA/PT producer) plus prepare.
- **Decode:** the fast path (`scale2`, `:400–408`) turns one E4M3 byte into a broadcast bf16x2 of
  `sf × 2^118` with

  ```cuda
  const uint32_t sel = 0x4040u | (byte << 8) | byte;
  return __byte_perm(sw, 0u, sel) * 16u + 0x77007700u;   // PRMT + LEA, 2 ops per 2 code words
  ```

  i.e. **1 ALU op per 32-bit code word**. The `2^118` fold makes the global scale free (it cancels against
  the 2^-125-ish placement the L3 dequant leaves in the operand, so the epilogue's `× gs` stays a single
  float multiply). The scale decode is *already* the cheapest thing in the loop.
- **Measured, not guessed [sass]:** I compiled the exact inner loop (`dequant13` + 4 `HMUL2` + `mma16816`,
  `__byte_perm` scale path) and counted the SASS: **16 instructions per 16 code words for the scale decode**
  (8 PRMT + 8 LEA), i.e. 1.0/word, on top of 30 for the dequant masks/shifts and 64 HMUL2. Total non-MMA
  ≈ 7.3 ops/word — the same order as the feed study's 13.5 (which also counts addressing and IMADs).

### 3.2 What a packed index costs — [sass]

Same micro-loop, three decodes, all producing the identical bf16x2 pairs:

| variant | scale-decode ops per 16 words | per word | delta vs today |
|---|---|---|---|
| today: E4M3 byte, PRMT+LEA | 16 | **1.0** | — |
| (c) 4-bit nibbles, `(b&0xF)*16+C` + `(b&0xF0)+C` | 46 | 2.9 | **+1.9** |
| (b/a) 6-bit field, 12-bit pair + `funnelshift` | 55 | 3.4 | **+2.4** |

Those are measured on a *dynamic* byte index. In the real kernel the `cc` loop is fully unrolled, so the
byte/field offset is a compile-time constant and one `sel` disappears: the honest model is

- 4-bit: `PRMT` + 2×(LOP3 + IMAD) = 5 ops per 2 words → **+1.5 ops/word**
- 5/6-bit: 2×(SHF + LOP3 + IMAD) = 6 ops per 2 words → **+2.0 ops/word**

because a non-byte-aligned field cannot be had for less than shift+mask+multiply. On a 14-op word that is
**+11 % to +14 % of the non-MMA instruction count**. The heap isn't the LUT (a smem byte→bf16x2 LUT is one
`LDS` per 2 scales, *cheaper* than today) — it is getting the index out of the packed stream.

**A free A/B already exists:** the LUT form is compiled today as the `sfgen=1` fallback variant
(`scale2`/`scale2x` `SFGEN` branch, `:398–421`, 256-entry table of `bf16x2 {sf·2^118, sf·2^118}`). Nobody has
ever timed it — `NOTES.md:930` only mentions it as "never on" for correctness. Running one bucket with
`sfgen=1` gives the LUT-vs-PRMT cost with zero new code.

### 3.3 Does the byte saving turn into time? Regimes

Model: time = max(load path, compute path) + non-overlapped structure. From the feed study, at bs16/32
`comp = 87–90 % of full` and `full ≈ loads-only`, so there is ~10–13 % of compute headroom; at bs256 the
kernel is compute-bound (`full 222 vs wonly 140`); at bs1 14 µs of 33 is non-streaming.

| regime | shapes | load-bound share | byte saving converts? | net (a)/(b)/(c) |
|---|---|---|---|---|
| latency-bound | bs1 | 0.62 | mostly no — the same round trips, fewer bytes each | +1.0 / +1.5 / +2.0 % |
| feed-bound, headroom | bs8, 16, 32, 64 | 0.80–0.92 | **yes**, minus the +1.5–2 ops/word (≈1–2 % of full) | +1.5–2.2 / +2.5–3.3 / (c) n/a |
| feed-bound, no headroom | bs128 | 0.79 | partly — the bucket-256 config already runs at 2.81 TB/s of the 3.57 ceiling | +1.0–1.8 / +1.5–2.7 / n/a |
| compute-bound | bs256 | 0 | no; extra ops are a straight loss | −0.5 / −0.5 / −1.0 % |
| decode d32s | T=32 | W13 leg yes, **W2 leg no** (56.3 µs for 9.44 MB/expert ≈ 2.0–2.7 TB/s, i.e. not byte-limited) | only the W13 leg converts | +1.0–1.3 / +1.5–2.0 / n/a |

Board-level (geometric mean over the 6 equally-weighted loads, which is the actual score):

- **(a) 6-bit: +1.3…+1.8 %** on the MoE board, **+1.3…+2.0 %** on decode d32s;
- **(b) 5-bit: +2.0…+2.6 %** MoE, **+2.0…+3.0 %** decode;
- **(c) 4-bit: not achievable** — see below.

That is roughly **half** the backlog's M10 estimate (≈+2–4 % MoE, ≈+2–3 % decode). The gap is not the byte
arithmetic (which is right: 11.11 % × 25/37.5/50 %); it is that two of the six MoE shapes cannot use the
saving and one cannot use much of it.

### 3.4 Why (c) 4-bit + escape dies, quantitatively

1. 1.299 % of scales escape → 27,300 per W13 matrix.
2. One `scale2x` instruction group covers 64 scales → **56.9 %** of groups contain an escape.
3. So the escape path cannot be a branch (divergence at 57 % is worse than always doing it) and must be a
   predicated load. A predicated load still fetches a 32 B sector when any lane is active →
   ≈32 B per group ≈ **18 B per 64 scales**.
4. Packed 4-bit indices cost 32 B per 64 scales; the baseline is 64 B. So 32 + 18 = **50 B against 64 B =
   22 % saved**, not 50 % — and you paid a load plus a popcount/LOP3 path to get it.
5. The compact form of the same thing (a per-row-block variable-length escape list) is ~0.125 B/scale of
   sector traffic → 0.5 + 0.125 = 0.625 B/scale, which is **exactly the 5-bit format** with far more
   machinery.

Conclusion: once you pay for the escapes, 4 bits converges to 5 bits. Use 5.

---

## 4. Rules: spirit and letter

**Letter — passes.**
- TASK.md: *"Repack them in `prepare()`, and compress them losslessly if you like, but don't store them at a
  different precision … or smaller, losslessly."* A fixed-width index into a table that reconstructs the
  exact E4M3 byte is lossless and is smaller; the precedent is the accepted 12-bit BF16 codec on the bf16
  problem (`dev/compress/czk.cu`, okc lab `cz_check4`). Nothing is dequantized early or stored at lower
  precision; the reconstructed bytes are bit-identical to the input.
- CUDA-graph rules: the format is chosen in `prepare()`; the kernel branches on a *variant flag*, not on input
  values. `sf_fast` already sets exactly this precedent (`:2188–2191`).
- Fresh inputs: no state survives a call.

**Letter — exactness on held-out seeds: yes.** The support is `{0x50..0x7F}` for *any* seed, so a 6-bit table
is exact on every seed the judge can generate, held-out included. The 5-bit table is exact on 99.6 % of
matrices and takes the plain fallback on the rest (0.4 %), which is also exact.

**Spirit — two caveats, and they matter.**
1. The 33-value support is a property of *this generator*, not of NVFP4. On real Muse Spark checkpoints the
   block scales come from a real quantization pass: typically log-normal-ish but with outlier blocks, and with
   subnormals/zeros possible. The codec's fallback keeps it correct there, but its *win* is unproven. Since the
   north star is "real speedups that can be upstreamed" and the kernel boards carry no prizes, an item whose
   whole gain comes from the synthetic scale distribution is exactly what a reviewer will read closely. It is
   legal; it is just not a *convincing* speedup until measured on real weights.
2. Prepare budget: decode's prepare is already 169.1 s of the 300 s limit (BACKLOG:91). Re-encoding
   113 M scales is ~1–3 s on GPU, so it fits — but it is not free, and it must not push the admission ladder
   over.

**Verdict on rules: no objection to (a) or (b).** (c) is also legal but pointless as shown.

---

## 5. Verdicts and the single cheapest measurement that decides each

| idea | verdict | cheapest decisive measurement | cost |
|---|---|---|---|
| 1. fuse K1→K2 | **KEEP** (owned by fsk/zgc; fallback = dispatch `moe_mega`) | the paired lab A/B fsk/zgc are already running; if both fail, one lab A/B of `_pick()` wired to `ext.mega` at bs1/8/16/32 | 0 new code, 1 check |
| 2a. entropy-code the codes | **DROP** | none needed — H = 4.000 bits measured | done |
| 2b. 6-bit scale index | **KEEP, sequenced after the r21 race** | H200 lab, **loads-only probe**: repack the scale span 256 B → 192 B and read garbage scales (no correctness work). If K1 loads-only at bs16/32 does not drop ≈2 %, the lead does not convert and dies. | ~1 h lab + 1 check |
| 2c. 5-bit + escape | **NEEDS-MEASUREMENT** (preferred if 2b's probe passes) | same probe at 160 B; plus the already-done CPU count (0.4 % of matrices need the fallback) | shares 2b's run |
| 2d. 4-bit + escape | **DROP** | none — 1.30 % escape × 64-scale warp granularity = 57 % of groups is decisive | done |
| 3, 4, 5 | **DROP** | none | done |
| L1 balanced schedule | **KEEP** (fsk) | already in flight | — |
| L2 TMA producer | **DROP for the board** | already measured (r20b 4.37–4.41 TB/s lab vs 3.57 TB/s judge steady state) | done |

**Sequencing, which is the important part of the recommendation:** do **not** start this now as a parallel
lane. It rewrites `CPA_SLOT`, the IL2 block, the TMA byte counts and three load paths — the exact constants
that fsk and zgc are both re-cutting. It is a half-day delta on whichever file wins the r21 race, gated to
buckets ≤ 64, with a per-expert format flag and the plain layout kept for bs ≥ 128.

---

## 6. Corrections to numbers that are circulating

1. **"K1 writes its output to HBM and K2 reads it back."** No — `inter` is 21 KB…3.2 MB, written and read
   inside one replay at a one-expert reuse distance; it is an L2 round trip already, and DFL already overlaps
   it. Idea 1's gain is a launch + ramp + the K3 combine, not bytes.
2. **"Entropy coding could reach 3–3.5 bits/weight."** The codes are exactly 4.000 bits. Only the *scales*
   have entropy (3.714 bits), and they are 11.11 % of the bytes, so the whole-stream floor is 5.95 %.
3. **M10's "≈+2–4 % MoE bs ≤ 64, ≈+2–3 % decode."** My number is +1.3…+2.6 % MoE and +1.3…+3.0 % decode,
   because bs128 and bs256 are in the scoring set and cannot use a byte cut, and bs1 is latency-bound.
4. **"The scale LUT decode is cheap."** The LUT is cheap; extracting a sub-byte field is not (+1.5…+2 ops per
   code word, +11…+14 % of non-MMA ops). Today's PRMT+IMAD at 1 op/word is close to optimal *because* the
   scale is byte-aligned — the proposal trades that alignment for bytes.
5. **"4-bit is just 5.56 % of bytes."** It is, until you pay the escape, which costs more than half of it.

## 7. Confidence

- High: the entropy/coverage/escape counts (§2) — they are the judge's own arithmetic, reproduced on
  16+ matrices and 8 seeds, and they agree with the orchestrator to 4 digits.
- High: the byte fractions and the per-shape tables (pure arithmetic on measured touched-expert counts).
- Medium-high: the op counts (§3.2) — measured SASS on the extracted inner loop, with a modelled correction
  for the unrolled case.
- Medium: the conversion-to-time estimates (§3.3). They rest on the feed study's `comp = 87–90 % of full` and
  the 3.57 TB/s stream ceiling, both of which are [quoted] H200 numbers I did not reproduce. The single probe
  in §5 decides it.
