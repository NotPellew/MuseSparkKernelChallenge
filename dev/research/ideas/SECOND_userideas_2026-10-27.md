# Second opinion — `IDEAS_2026-10-27.md` (outside-source bf16_proj list)

Independent verifier #2 (DeepSeek V4.1 Flash), 2026-10-27. Read-only pass: no GPU, no `okc`, no ssh, no edits to
source or idea files; only this file was written. **Independence:** I did not read any `VERIFY_*.md` or `SECOND_*.md`
file (in particular not `SECOND_bf16_2026-10-27.md`); where I cite Grok or another verifier it is via `NOTES.md` /
`BACKLOG_2026-10-27.md`, which I read as history.

Verified against: `TASK.md`, `reference.py`, `checks.py`, `dev/r12/cand_r12_a.py`, the judge profile of the baseline
(`dev/r12/profiles/cand_r12_a.9a6aabaa811e487f.{txt,log}`, job `9a6aabaa811e487f`, 1.3763475), `dev/r12/NOTES.md`,
`dev/{r2,r7,tough,cz7,r9,r10,r11}/NOTES.md`, root `NOTES.md`, today's rental ncu log
(`h200/results/rental_mirror/20261027_083818/logs/bf16.nx.r9.ncu_m128.log`), today's lab logs
(`dev/r12/logs/h200_0003_lab4.tail.log`, `h200_0004_lab6.tail.log`), `dev/research/OVERHEAD_SWEEP_2026-10-27.md`,
`problems/{decode,prefill}_layer/reference.py` + `local_check.py` + `dev_harness.py`, and `h200/replica_core.py`.
The geomean model is recomputed from scratch (`/tmp/opencode/geo*.py`): 25 scored shapes = 5 layers × 6 loads,
`score = exp(mean(ln(ΣSGLang / Σours)))`.

## Bottom line

1. **The arithmetic is exact.** All six load sums reproduce the file's table to 0.01 µs, the geomean recomputes to
   1.3764 (job: 1.3763), and every per-idea number reproduces: rk_zero 1.3841 (file 1.385), one-shot 1.4304 (1.430),
   m128 1.4011 (1.401), compressed qkv16/32 1.3921 (1.391). The problem is not the model.
2. **Three of the four ideas are already measured, and they lost.** Idea 1's zero-fold is refuted by today's H200
   lab (`lab4` first-writer 1.22–1.25× *slower*, cluster 1.4552, `tz` split-1 2.7–4.8×). Ideas 1 and 2 both reuse
   `dev/tough`'s wstream design (one CTA/SM, W streamed from the first cycle), which lost on **every** m≤32 shape in
   two checks. Idea 4b (compressed qkv at m16/32) has now been proposed four times (r2 per B9, cz7, r7, r12) and never
   won.
3. **The file's biggest systematic error is mixing scored µs with kernel µs.** `o` at m16/m32 is quoted as
   "~6.2 µs vs 3.5 floor"; the same profile's kernel rows say **3.7 / 3.9 µs** against floors 3.56 / 3.62 — i.e.
   96–98 % of the roofline. The 6.2 is the *scored per-layer* time, which carries ~1–2.5 µs of graph-node cost that no
   kernel change removes. The same confusion inflates the unpooler and router "fixed cost" bullets.
4. **Idea 3 is the one real prize, but for a different reason than stated.** ncu shows cuBLAS at m128 already reads
   every weight byte from DRAM **exactly once** (38.0 / 16.3 / 66.0 / 65.0 MB vs W = 37.75 / 16.78 / 67.11 / 67.11 MB
   = 0.97–1.01×; m256: 0.98–1.06×). The gap is **rate** (2.9–3.5 TB/s at m128), not redundancy — and the file's own
   "all four layers at ~4 TB/s: 1.423" is the correct, slightly conservative statement of it (my model: 1.4357; 1.4601
   at the 4.5 TB/s our own `_tma` kernel achieves on `o` at m16/32).
5. **Idea 4a (m256 stream-K) is genuinely new** and has the best physics case in the file: qkv256 runs 96 CTAs at
   500 TFLOP/s (73.7 % tensor on the *active* SMs); 96→132 at the same per-SM rate is 687 TFLOP/s, which
   unpooler256's measured ≈690 TFLOP/s (682 from the kernel row, 721 from scored) shows the chip sustains. Net of a 1 µs reduce: **1.3883**, not 1.396.
6. **"All four stacked: ~1.61×" is wrong by its own numbers** (1.5252). The surviving set is **1.4711–1.4741** if the
   m128 rate lever works, 1.385–1.40 if only the cheap items land.

| # | idea | verdict | file's gain | corrected gain | prio | venue |
|---|---|---|---|---|---|---|
| 1 | router as one kernel (drop rk_zero, 132×64 KB) | **ALREADY-TRIED / refuted** (mechanism), arithmetic on the rest | 1.385 / 1.436 | 1.376–1.386 (**0** for the mechanism) | P3 | none; local CPU analysis done |
| 2 | one-shot `o` (m≤32) + sliced unpooler (m1/m8) | **ALREADY-TRIED** + **WRONG** premise for `o` m16/32 | 1.430 | **1.3885–1.4158** | P3 (P2 for one diagnostic) | one `okc check` if a 2-CTA/SM variant exists |
| 3 | replace cuBLAS at m128 | **PARTLY**: right target, wrong diagnosis, mechanism tried twice | 1.401 / 1.423 | **1.401 (half already in flight) … 1.4357** | **P1** | H200 (wgmma); cheap precursor = `okc check` |
| 4a | m256 stream-K, exactly 132 CTAs | **NEW**, physics verified | ~1.396 | **1.3883** | **P2** | `okc check` (existing `sk` code) |
| 4b | compressed qkv at m16/32 | **ALREADY-TRIED ×4** (r2, cz7, r7, r12) | 1.391 | **0** | drop | — |
| — | "all four stacked ~1.61×" | **WRONG** | 1.61 | 1.4711–1.4741 (surviving) | — | — |

---

## 1. Router as one kernel — ALREADY-TRIED (both mechanisms), remaining arithmetic refuted

**Claim:** drop `rk_zero` (last-CTA sum + reset, or cluster reduce in smem), plus 132 CTAs each holding ~64 KB of W in
shared memory; "removing rk_zero alone ≈ 1.385×; router at ~3–5 µs for all m ≈ 1.436×"; risk "low–medium".

What I checked:

- **`rk_zero` is real and small.** Profile rows: `rk::rk_zero` 0.7 µs (m32, 16.7 % of the router), 0.8 µs (m128),
  0.9 µs (m256); the router uses a single kernel at m1/m8/m16 (no zero node). So the file's 1.385 is exactly the
  "−0.7/−0.8/−0.9 µs at m32/128/256" case (my recompute 1.3841).
- **The mechanism is already measured and lost.** H200 `lab4` (first-writer, scored split): 1.2462 / 1.2212 / 1.2175 —
  i.e. 22–25 % **slower** at m32/128/256. Cluster-reduce variant (check B): 1.4552 (45 % slower). `tz` split-1:
  2.7–4.8× slower. Local `tma` ATOMIC=2 1.056–1.078× and prologue-zero 1.088–1.125× (both slower). `NOTES.md` 582: "Router: in-kernel
  zero still open (taking the zero out of the timed call would be illegal; split-1 store 2.7–4.8× slower)".
  `OVERHEAD_SWEEP` item 7 puts the whole family at 1.2 % geomean *if* it worked.
- **The 132×64 KB variant is `dev/tough`'s wstream design, and its own fit predicts a loss.** `tough/NOTES.md:40-43`:
  "wstream lost on every m≤32 shape … o m1 Triton 9.89 vs ws S=1 128 CTAs 12.67 (+2.8 us on a 4.1 us kernel) …
  Fit `t = A + bytes_per_CTA/B`: **B ≈ 40 GB/s/SM, A ≈ 3 µs**". For the router: 8.39 MB / 132 = 63.6 KB per CTA →
  1.6 µs of streaming + ~3 µs prologue = **4.6 µs**, worse than today's 3.7 µs kernel. (`tz`'s grid was 4, so
  "132 CTAs × 64 KB" is not literally the same file — but it is the same one-CTA-per-SM, stream-W-from-cycle-0
  design that lost on every m≤32 shape in the harvested set.)
- **Where the 1.436 actually sits.** Router = 3.5 µs at *every* load gives 1.4365 (3.0 µs → 1.4503, 4.0 µs → 1.4230).
  So the headline needs 10.6 MB / 3.5 µs = **3.0 TB/s at m128** (today 1.78 TB/s) and 2.4 TB/s at m1 — above the best
  rate any router kernel has measured (2.27 TB/s at m1). The router also has n = 256 (`reference.py:20`), so with a
  64-row W tile the grid is **4 CTAs**; the whole layer is latency, not bandwidth (its floor is 1.75–2.68 µs).

**Corrected gain:** 1.3841 for the zero-drop is arithmetically right but not achievable (the zero must stay inside the
call and every measured way to do that costs 1.2–1.45×). 1.436 is beyond the measured envelope. Realistic: **0 to
+0.7 %** (1.376 → ~1.386), and only if someone finds a zero-free split that does not re-read the output tile.
**Priority P3. Venue:** none — the two candidate mechanisms are already timed on H200; the only cheap follow-up is a
measurement (why m128's router is 1.78 TB/s when m1's is 2.27).

## 2. One-shot `o` (m≤32) and sliced unpooler (m1/m8) — ALREADY-TRIED, and the `o` premise is wrong

**Claim:** one CTA per SM, all 127 KB of `o` requested from cycle 0, fits in smem; target `o` ≈ 4.5 µs, unpooler ≈ 3.0;
≈ 1.430×.

What I checked:

- **`o` at m16/m32 has no kernel headroom.** Profile rows (`_tma_kernel`): **3.7 µs at m16** and **3.9 µs at m32**
  against floors 3.56 / 3.62 → 96–98 % of roofline (≈4.5 TB/s read). The file's "~6.2 µs vs 3.5" is the *scored*
  per-layer number, and it is only true at **m1** (kernel 6.2 µs, 2.7 TB/s). Real `o` headroom: 2.7 µs at m1, ~0.9 µs
  at m8, ≤0.3 µs at m16/32.
- **The mechanism is `dev/tough`'s wstream, verbatim, and it lost twice.** `tough/NOTES.md:39-43` (check 1: "lost on
  every m≤32 shape") and `:78` (check 2: o m1 64-row tile, Triton 10.02 vs wstream TMA 12.42 vs 8 LDGSTS warps 14.05).
  The file's own design number reproduces today's time: 127 KB / 40 GB/s/SM = 3.2 µs + A≈3 µs = **6.2 µs** — exactly
  the `o` m1 value it promises to beat. To hit 4.5 µs the CTA must stream at 85 GB/s, >2× the measured per-CTA rate.
- **The unpooler m1/m8 part is real but smaller than claimed.** Kernel 3.8 / 4.5 µs, scored 4.83 / 4.82, floor 1.75 /
  1.76 (8.39 MB = the 1024-row slice, `reference.py:22-23`). Decomposition: 1.75 stream + ~1.1 node + ~2 in-kernel
  prologue. A *short-prologue* kernel (Triton's A ≈ 0.9 µs vs wstream's ≈ 3) could reach ~3.75 µs scored, i.e.
  −1.1 µs at m1/m8 — not 3.0 µs. (Note the profile noise: m1 kernel 3.8 vs m8 kernel 4.5 for the same bytes, while
  scored is identical at 4.83/4.82 — that is the ±1 µs band `OVERHEAD_SWEEP` warns about.)

**Corrected gain:** file's 1.4304 reproduces exactly, but it needs `o` = 4.5 µs at m16/m32 (impossible: the kernel is
already 3.7/3.9 + node) and unpooler = 3.0 (needs the prologue to vanish). Removing the phantom: `o` m1/m8 at 4.5 + unp m1/m8 at 3.0 = **1.4158**; a short-prologue unpooler
(~1.1 µs, 3.75) alone = **1.3885**, and that plus `o` m1 = 1.3981. Realistic corrected gain: **1.3885–1.4158,
central ≈1.398**.
**Priority P3** as stated; **P2 for one diagnostic** (why does the 8.4 MB sliced unpooler at m1 run at 1.7–2.2 TB/s
when the 16.8 MB `o` at m16 runs at 4.5?). **Venue:** local RTX (correctness only) + one `okc check` if a 2-CTA/SM
variant is written; no H200 time.

## 3. Replace cuBLAS at m128 — PARTLY (right target, wrong diagnosis, mechanism tried twice)

**Claim:** swap operands (W rows on the wgmma M side, all 128 tokens on N) "so each CTA reads each weight byte once",
~4-way split-K, reduce through clusters; pooler 17.5 + qkv 12 → 1.401; all four at 4 TB/s → 1.423.

What I checked:

- **"Read each weight byte once" is already true.** Today's rental ncu (r10d file, cold; same `nvjet` kernels
  the r12a profile runs): qkv 38.0 MB, o 16.3, pooler 66.0,
  unpooler 65.0 against W = 37.75 / 16.78 / 67.11 / 67.11 MB → **0.97–1.01×**. At m256: 40.0 / 16.5 / 68.0 / 66.0 →
  0.98–1.06×. There is no operand-order redundancy left to remove.
- **The gap is per-CTA stream rate, not CTA count.** With profile µs, m128 runs at 2.9–3.5 TB/s (38/13.2, 18.4/5.3,
  66/22.6, 65/19.5); m256 at 2.1–2.7 TB/s. ncu shows all four at **168 regs/thread = 1 CTA/SM** and 12.9–13.5 % achieved
  occupancy, and `long_scoreboard` is the top stall in all four (10.3 / 8.4 / 12.2 / 9.7 stall-samples, next reason
  ≤2). Three of the four (`o`, pooler, unpooler) already run **128 CTAs** (grid 2×64), so "4-way split-K to fill 132
  SMs" fixes nothing there: each CTA streams 144 / 548 / 541 KB at only **27 / 24 / 28 GB/s**, against the
  **40 GB/s/SM** single-CTA rate `dev/tough` measured (`tough/NOTES.md:43`) and the 36.4 GB/s/SM that 4.8 TB/s over
  132 SMs needs. Our own `_tma` kernel does **4.5 TB/s** on `o` at m16 with the same 16.78 MB, so the rate is a
  property of the m128 kernel's pipeline, not of the chip. Only qkv128 is CTA-starved (96 of 132).
- **Swap-AB itself has been tried and lost:** quack swap-AB + split-K 4/8 = 4.0–5.6× slower (r12 H2); all eight
  quack configs compiled and missed precision nowhere, best ratio **1.066** (H2b). The pinned same-tile no-reduce
  clone qkv128 `LTt:66/28/k1r0` confirmed **1.7337×** slower (H4); only a *different* split-1 tile won on pooler128
  (ratio 0.8944 = −10.56 %). Also note the wgmma constraint that makes the split-K unavoidable: with M = 64-row W
  tiles, qkv's 2304 rows give only **36 CTAs**, hence 4-way K-split and a reduce.
- **The file's numbers are honest.** 3a reproduces exactly (1.4011); "all four at 4 TB/s" reproduces at 1.4357, so
  1.423 is conservative. But 3a's two components are **already in flight** as B2 (qkv128 `splitKreduce` 2.8 µs) and B3
  (pooler128 LT no-reduce, paired-ratio gate) — and `NOTES.md` 582 records the frozen r12_a with two cuBLASLt m128/256
  overrides checking at **1.394×**. So the m128 "replace cuBLAS" prize is partly being collected without a new kernel.
- **m256 caveat:** at m256, qkv/pooler/unpooler are FLOP-bound (intensity ≈230 FLOP/byte vs ridge 206), so their DRAM
  rate is *not* the lever — 4 TB/s there buys nothing. Only `o` m256 (byte-bound, floor 4.48 µs) is in this family.

**Corrected gain:** keep **1.4011** for 3a (≈half already landed by B2/B3) and **1.4357** for the true "m128 at
4 TB/s" case (1.4601 at 4.5 TB/s). The mechanism to get there is *not* swap-AB per se; it is "a byte-bound m128 kernel
with ≥4 TB/s", which our `_tma` already demonstrates at m16. **Priority P1 — the only route to the leader.**
**Venue:** H200 (wgmma required; local sm_120 = correctness only). Cheap precursor on `okc check`: route `('o',128)` to
the existing `_tma_kernel` (same N=8192/K=1024, only m changes) and measure; that single row tests the rate hypothesis
before any wgmma work.

## 4a. m256 stream-K — NEW (physics verified)

**Claim:** split into exactly 132 equal K-chunks so no SM idles; "stream-K alone ~1.396×".

What I checked:

- **Not tried at m256.** r2's stream-K (`dev/r2/NOTES.md:67`) covered "qkv m<=32 (36 tiles), unp-1024, pooler,
  router" at 0…+1.5 % — small shapes. The r12 candidate keeps the machinery (`cand_r12_a.py:1046-1180`, `STREAM=True`
  "allows any G (stream-K: a CTA may finish one tile and start the next, e.g. exactly 132 CTAs for qkv's 36 tiles)")
  and uses it at qkv m32 (`_sk_kernel` 10.0 µs). The m256 cuBLAS path has never been replaced.
- **The physics is right.** qkv256 = `nvjet 96x64 … 2x4`, grid 8×12 = **96 CTAs** on 132 SMs; 19.3 µs for
  2·256·2304·8192 = 9.66 GFLOP = **500 TFLOP/s**, and ncu's tensor pipe is **73.7 % on the active SMs**
  (73.7 % × 96/132 = 53.6 % ≈ 500/989). 96→132 at the same per-SM efficiency = 687 TFLOP/s = 14.05 µs. That is not
  hand-waving: unpooler256 already sustains **≈690 TFLOP/s** (128 CTAs; 682 from its 25.2 µs kernel row,
  721 from 23.84 µs scored) in the same profile.
- **Charge the reduce.** 132 CTAs over 96 tiles leaves 36 tiles with two owners: 36 × 96×64 fp32 = 0.88 MB of partials
  plus a ~1 µs reduce/fixup (the m128 split-Kreduce moves ~4.5 MB in 2.8 µs; this is 0.88 MB, ~1/5), or MODE 1's
  self-resetting atomics with no extra node. With −1 µs: **1.3883**; without: 1.3912. The file's 1.396 assumes ~1.42×
  (>the 1.375 cap).
- **The real risk is Triton, not the idea:** 132 CTAs of a Triton GEMM must match cuBLAS's per-SM efficiency on a
  42 MB working set. That has never been shown at m256.

**Corrected gain: 1.3883** (1.3912 if the reduce is free). **Priority P2. Venue:** `okc check` — add
`('qkv_gate',256) → sk, G=132, STREAM=True, MODE 0/1` as a frozen table row and run one check; only if that wins is
H200 wgmma stream-K worth a session.

## 4b. Compressed qkv at m16/m32 — ALREADY-TRIED ×4

- `BACKLOG_2026-10-27.md` B9: "qkv m=32 onto the compressed path … lost in r2, cz7, and r7" (Grok's drop).
- r7: "Not compressed (lzk loses there): … qkv16, qkv32".
- cz7: the board's `lskc` qkv16 C138 winner measured **11.58–11.82 µs**.
- r12 itself: the frozen run ships the **uncompressed** kernel at m16 (`lsk_kernel<2,2,1,false,3,true>`, 9.7 µs) and m32 (`_sk_kernel`, 10.0 µs)
  with the `lskc` table entry for qkv16 not adopted.
- The premise ("uncompressed lsk/_sk") is correct (`IDEAS` line 32 ✓), but the conclusion was measured against a
  1.8–2.0 µs kernel gap and compression did not close it: at m16 the layer is instruction/latency-bound, not
  byte-bound. **Corrected gain 0. Drop.**

---

## 5. Measured-claim audit (the six claims in question)

| claim | verdict | evidence |
|---|---|---|
| per-load table (SGLang / ours / floor / speedup) | **VERIFIED exact** | all 6 sums recompute to 0.01 µs (41.14 / 41.22 / 53.97 / 60.39 / 70.06 / 85.91 ours; 59.46 / 75.40 / 75.13 / 76.96 / 85.78 / 101.70 SGLang); geomean 1.3764 vs job 1.3763475 |
| "each extra kernel in the CUDA graph costs about 1 µs (two-kernel vs one-kernel replay ≈ 0.96 µs)" | **PARTLY** | the ~1 µs node cost is corroborated (`NOTES.md:579` "graph node ≈ 1.0 µs"; profile scored−Σkernels = 5.7/4.9/5.0/7.6 µs at m1/m8/m16/m32 over 5–6 nodes = **1.0–1.3 µs/node**), but it is **0.1–0.2 µs/node at m128/m256** (70.06−69.3, 85.91−85.3). The specific 0.96 figure has no source in our notes; and the claim is used to price `rk_zero`, which only exists at m32/128/256 — where the profile already gives the exact 0.7/0.8/0.9 µs and the node argument adds nothing |
| "`o` (16.8 MB) at m≤32: ~6.2 µs vs 3.5 floor (~2.7 TB/s)" | **WRONG for m16/m32** | scored 6.12/5.93/6.28/6.17, but the profile's kernel rows are `lsk` 6.2 (m1), `_tma` 4.4 (m8), **3.7 (m16), 3.9 (m32)** vs floors 3.50/3.53/3.56/3.62. 2.7 TB/s is true only at m1 |
| "qkv at m16/m32: 11.5 / 12.9 vs ~8 µs uncompressed floor; uses uncompressed lsk / _sk" | **VERIFIED** (numbers are scored, not kernel) | kernels 9.7 / 10.0 vs floors 7.93 / 8.00 → the *kernel* gap is 1.8–2.0 µs; both paths are uncompressed (`lsk_kernel<2,2,1,…>` m16, `_sk_kernel` m32) |
| "m128 uses cuBLAS (nvjet) at 2.5–3.6 TB/s although memory-bound (~128 FLOP/byte vs ~206 ridge)" | **VERIFIED (approx.)** | intensity 111–125 FLOP/byte vs ridge 206 ✓; rates by profile 2.9–3.5 TB/s (qkv 2.88, o 3.47, poo 2.92, unp 3.33); ncu DRAM counters alone give 2.0–3.3 (o is the low outlier at 1.9). "3.6" is at the top of the range, not the middle |
| "m256 is compute-bound: qkv ~500 and o ~517 TFLOP/s vs 989; qkv has only 18 tiles of 128 rows for 132 SMs" | **PARTLY — the tile description is wrong** | TFLOP/s ✓ (qkv 500, o 517 from kernel µs). But the m256 kernel is `nvjet_sm90_tst_96x64_64x10_2x4` with grid **8×12 = 96 CTAs** (24 n-tiles × 4 m-tiles), not 18 tiles of 128 rows (18 = 2304/128 is the count for a hypothetical 128-row tile). The *conclusion* holds: 96 of 132 SMs → 73.7 % tensor per active SM |

Two more, since the ideas lean on them:

- "1 µs saved at m1/m8 counts about twice as much as 1 µs at m256" — **VERIFIED** (0.399 % vs 0.193 % per µs = 2.07×).
- "every shape at floor + 2 µs ≈ 1.60×" — **VERIFIED** (1.6015).

## 6. The forum claim: does the judge grade the *change* to the residual stream?

**Claim under test:** "the judge grades decode_layer/prefill on the change to the residual stream, not the full
stream; a local harness comparing the full stream may pass kernels the judge fails."

**Answer: true for the residual, false as stated, and backwards on the risk.**

`problems/decode_layer/reference.py:640-679` (`check_implementation`) does *all* of:

1. `check_routing(ids, front["biased"], front["local_start"])` — routing must match;
2. `compare(stream - carried, ref_stream - carried, tol)` where `carried = alpha1*alpha2*data["stream"]` — the
   **residual update only**, with a bound scaled by how far an E4M3-query reference moves
   (`query_precision_bound(…)`), comment: "The residual stream mostly carries its input through; compare what the
   layer added";
3. `compare(hidden, ref_hidden, hidden_tol)` — the **full** next-attention input, not a delta (its own bound);
4. `compare` on the new **k/v cache** entries.

So the residual stream is compared as a delta (the carried part is factored out), but "not the full stream" is wrong:
`hidden` is compared in full, and the KV cache and routing are checked too. A harness that compares only the full
stream would be *stricter* than the judge, not laxer — the stated failure mode cannot happen.

**Do our local checks match the judge? Yes.** `problems/decode_layer/local_check.py:86` and `:132` call
`reference.check_implementation` on a freshly re-collected output; `problems/prefill_layer/dev_harness.py:138` does the
same; `h200/replica_core.py:335/444` introspects and calls `self.ref.check_implementation`. And
`problems/{decode,prefill}_layer/reference.py` are **byte-identical** (`diff -q` clean), as are their `checks.py`, so
decode and prefill have the same correctness contract. There is no local-vs-judge gap here.

## 7. "Other problems" notes

- **Standings** (bf16 1.376 #233 | leader 1.637; attention 2.184 #100 | 3.032; moe 1.930 #224 | 2.620; decode 1.794
  #169 | 2.399; prefill 1.465 #199 | 2.025): **consistent with the 14:00 UTC board snapshot**; gaps are
  self-consistent (decode score 12.61 ms → 9.43 ms = 3.2 ms; bf16 3.51 ms → 2.95 ms = 0.56 ms). Snapshot only —
  the o11a/r19 decode port and the frozen r12_a (1.394) may have moved both numbers since.
- **"If the overall score sums decode-step time … decode_layer and moe matter most" — WRONG as stated.**
  `NOTES.md:576`: "**KEY FINDING: the overall board follows the decode_layer ranking.** … 176 of the top-200 overall
  ranks equal the team's decode_layer rank exactly (ours 166 = 166); the gaps are teams without a decode run, ranked
  by their parts (TASK.md: 'how much your best runs together would speed up a decode step')". It is not a sum of
  per-problem times; the overall rank *is* the decode-layer rank for 88 % of the top 200. Consequence: standalone
  bf16/attention/moe wins move the overall rank **only once ported into the decode-layer file** — which is why the
  port round is running. The file's practical conclusion ("decode and moe matter most") is right; its mechanism is not.
- **"Prefill may not count (leaders show 4 problems)"** — **plausible, unverified** (leaderboard display only).
- **"Practical notes"** (dev/gpurun lock, no git, backups) — correct as far as I can see.

## 7b. Rules and nearby shapes

- **No rule-breaking in the list.** All four keep their work inside the timed call and prepare only input-independent
  weights (the 12-bit `lzk`/`lskc` encode is already accepted and is *narrower*, not wider, than the given weights; the
  router's BF16 hi+lo split is lossless at 1e-4). The one illegal variant is named and rejected in the file itself:
  taking the zero-fill out of the timed call (`NOTES.md` 582).
- **Nearby-shape risk is real for idea 4a, and it is bigger than it looks.** The frozen tables are keyed on
  `M_BUCKETS = (1, 8, 16, 32, 64, 128, 256)` and `bucket = next(b for b in M_BUCKETS if m <= b)`
  (`cand_r12_a.py:64`, `:464`), so a `('qkv_gate', 256)` entry covers **every m from 129 to 256**. A 132-CTA stream-K
  tuned at m=256 gives each CTA 0.73 of a tile there, but at m=160 the same split has each CTA working on 0.5 of a
  tile while the reduce/fixup cost stays whole. Gate the entry on the bucket's low end (m≈160–192), or add an
  intermediate table key, before shipping — the final review reruns nearby shapes.
- The other ideas only touch m≤32 shapes whose buckets are narrow (1, 8, 16, 32), so their nearby-shape exposure is
  limited to the same-m neighbours the checks already cover.

## 8. Appendix — geomean recomputation (so the numbers can be re-derived)

Baseline sums (ours / SGLang / floor): m1 41.14 / 59.46 / 28.86; m8 41.22 / 75.40 / 28.99; m16 53.97 / 75.13 / 41.42;
m32 60.39 / 76.96 / 41.76; m128 70.06 / 85.78 / 43.90; m256 85.91 / 101.70 / 51.67 → 1.3764.

| scenario | geomean |
|---|---|
| baseline | 1.3764 |
| drop rk_zero (file 1.385) | 1.3841 |
| router 4 µs at m≥32 / 5 µs / 3.5 µs everywhere / 3.0 µs everywhere | 1.4069 / 1.3966 / **1.4365** / 1.4503 |
| o=4.5 (m≤32) + unp=3.0 (m1/m8) (file 1.430) | 1.4304 |
| o m1+m8=4.5 + unp m1/m8=3.0 / + unp 3.75 (o m1 only) | 1.4158 / 1.3981 |
| unp m1/m8=3.0 only / unp 3.75 only | 1.3973 / 1.3885 |
| m128 poo 17.5 + qkv 12.0 (file 1.401) | 1.4011 |
| m128 four layers at 4.0 / 4.5 TB/s (file 1.423) | 1.4357 / 1.4601 |
| qkv256 ×96/132 (file ~1.396) | 1.3912, **1.3883** with a 1 µs reduce |
| compressed qkv16/32 −1.8/−2.0 µs (file 1.391) | 1.3921 |
| file's four ideas stacked | **1.5252** (not 1.61) |
| surviving stack (m128 4 TB/s + 4a + o m1 + unp 3.75) | 1.4741 (1.4711 with reduce) |

Not verified / out of reach for me: the "0.96 µs" two-vs-one-kernel replay figure, SGLang PR #36557, the leader's exact
route to 1.637, and the overall-score formula (only its empirical behaviour). The ±1–2 µs profile-vs-score band
(`OVERHEAD_SWEEP`) means every single-shape claim in this file — including the ones I confirm — should be settled by a
check, not by the profile alone.

---

## 9. Ranked shortlist — genuinely promising and not yet tried

1. **P1 — a byte-bound m128 kernel at ≥4 TB/s (idea 3's target, not its mechanism).** m128 alone is worth
   0.236 %/µs of geomean and is 70 of the 353 µs the six loads sum to; the full lever is 1.4357 at 4 TB/s
   (1.4601 at 4.5).
   *First experiment:* one `okc check` with `('o',128)` dispatched to the existing `_tma_kernel` (the one that does
   `o` m32 at 4.5 TB/s) instead of `nvjet` — same N/K, only m changes, one frozen table row. If the rate transfers,
   build the wgmma 64-row × 2-way-K pooler/qkv/unpooler version (B6); if it does not, the missing piece is wgmma
   pipelining and B6 is the only route.
2. **P2 — qkv m256 stream-K at exactly 132 CTAs (idea 4a).** The only idea here whose physics is *positively* proven
   by a measurement in the same profile (unpooler256 ≈690 TFLOP/s at 128 CTAs; qkv256 500 at 96).
   *First experiment:* one `okc check` with `('qkv_gate',256) → sk, G=132, STREAM=True, MODE 0` (existing code,
   `cand_r12_a.py:1046-1180`); compare against 19.59 µs. Budget the ~1 µs reduce, and read the m=160/192 numbers in
   the same run — the 256 bucket covers 129–256 (§7b).
3. **P2 (measurement only) — why the sliced unpooler m1/m8 (8.4 MB) runs at 1.7–2.2 TB/s while `o` m16 (16.8 MB) runs
   at 4.5.** If it is prologue latency (A≈0.9 µs Triton vs ≈3 µs TMA/wstream), a short-prologue variant is worth
   ~1.1 µs at two shapes (+0.9 %, 1.3885). *First experiment:* no check needed — one local `dev/gpurun` cold-L2
   microbench of the current `lsk<1,1,2,false,2,false>` with CUPTI spans, then one `okc check` only if a 2-CTA/SM
   variant is obvious.
4. **P3 — m128 qkv's 2.8 µs `splitKreduce`** (already B2) and **pooler128 no-reduce LT** (B3): not from this file,
   but they collect ~half of idea 3a and are already gated. Nothing to add.
5. **P3 — bounce `('o',256)`** (byte-bound at m256, floor 4.48 µs vs 9.18) off the same `_tma` experiment as item 1;
   it is the only m256 layer whose DRAM rate is a lever.

## 10. Drop list (with reasons)

- **Idea 1 in full — drop.** (a) last-CTA sum / in-kernel zero / cluster reduce: measured 1.22–1.25× slower (lab4),
  1.4552 (check B), 2.7–4.8× (`tz`), 1.06–1.13 local — the zero must stay inside the call and every measured way to
  fold it in costs more than the 0.7–0.9 µs it saves. (b) 132 CTAs × 64 KB in smem: that is `dev/tough`'s wstream,
  which lost on every m≤32 shape in two checks; the fitted per-CTA rate (40 GB/s/SM, A≈3 µs) predicts 4.6 µs against
  today's 3.7. The router's n=256 caps the grid at 4 CTAs per 64-row tile, so the layer is latency-bound, not
  bandwidth-bound. 1.436 needs 3.5 µs at *every* m (1.4365 in my model) = 3.0 TB/s at m128 vs 1.78 measured.
- **Idea 2 — drop as stated; keep one diagnostic.** The `o` m≤32 premise is a scored-vs-kernel confusion (kernel
  3.7/3.9 vs floor 3.56/3.62), and the one-CTA/SM mechanism is wstream, refuted twice (`+2.8 µs` on a 4.1 µs kernel).
  The 127 KB/CTA arithmetic reproduces today's 6.2 µs, so the design cannot beat it. Only the unpooler m1/m8 prologue
  question survives, at ~+0.9 % (item 3 above).
- **Idea 3's *mechanism* (swap-AB / no-reduce clones) — drop; keep the target.** "Each CTA reads each weight byte
  once" is already true (ncu 0.97–1.01× at m128, 0.98–1.06× at m256). quack swap-AB 4.0–5.6× slower, all 8 configs
  best 1.066, the pinned LT no-reduce same-tile clone 1.7337× slower. Keep only "get a byte-bound m128 kernel to ≥4 TB/s".
- **Idea 4b (compressed qkv m16/32) — drop.** Fourth proposal; measured in r2, cz7 (11.58–11.82 µs), r7 and r12/B9;
  the frozen run ships the uncompressed kernel at both shapes. Gain 0, and the layer is latency-bound there.
- **"All four stacked ~1.61×" — drop the number.** Its own per-idea deltas stack to 1.5252; with the refutations the
  surviving set is 1.4711–1.4741 at 4 TB/s (1.4992 at 4.5 TB/s) and 1.385–1.40 without the m128 rate lever.
- **"The overall score sums decode-step time" — drop the mechanism** (it *is* the decode-layer rank, `NOTES.md:576`);
  keep the action item (port wins into decode).
