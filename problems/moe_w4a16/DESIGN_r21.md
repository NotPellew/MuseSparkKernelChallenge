# DESIGN r21: "fsk", a fused split-K strip engine for small batch (bs 1-64)

Status 2026-10-27 ~19:30 UTC, Opus MoE small-batch agent. Base: r20/cand_r20_fc.py (r19_fc + wsk at bs 91-362).
All work lives in r21/. Nothing here is checked yet.

## 0. The problem in numbers

**Routing at the scored shapes** (r21/route_stats*.py, 200-300 seeds of reference.generate_input, CPU):

| bs | experts touched (mean / max) | local pairs | biggest expert's pairs (mean / max) | experts with c <= 2 | ceil(c/8) / E | ceil(c/16) / E |
|---|---|---|---|---|---|---|
| 1 | 2.56 / 6 | 2.6 | 1 / 1 | 100% | 1.000 | 1.000 |
| 8 | 8.54 / 16 | 13.6 | 3.9 / 8 | 88% | 1.000 | 1.000 |
| 16 | 12.05 / 19 | 25.6 | 7.4 / 16 | 76% | 1.031 | 1.000 |
| 32 | 16.17 / 23 | 50.0 | 14.7 / 32 | 64% | 1.093 | 1.019 |
| 64 | 19.31 / 26 | 97.2 | 30.5 / 64 | 45% | 1.249 | 1.075 |
| 128 | 22.58 / 28 | 192.7 | 54.7 / 128 | 29% | 1.633 | 1.209 |

**The whole cost is streaming the touched experts once:** 28.3 MB each (W13 18.9 + W2 9.4).

| bs | bytes (all touched) | board ours (judge) | implied rate | at 4.0 TB/s | at 3.6 TB/s |
|---|---|---|---|---|---|
| 1 | 72 MB | 33.0 us | 2.2 TB/s | 18.1 us | 20.1 us |
| 8 | 242 MB | 76.1 | 3.2 | 60.4 | 67.1 |
| 16 | 341 MB | 106.4 | 3.2 | 85.3 | 94.7 |
| 32 | 458 MB | 136.2 | 3.4 | 114.5 | 127.2 |

- At bs8 the board's K1 / K2 DFL overlap is already near complete: 242 MB / 3.16 TB/s (K1's own rate) = 76 us, which
  is the measured total. **The loss is the consume rate, not the chain:** ~3.2 TB/s steady vs a 4.0-4.4 roof.
- **wsk lost at bs 8-64 for structural reasons, not on its consumer** (r20e, P2 ncu):
  - granularity: 590 KB tasks, 4.2 avg / 5 max per CTA at bs16, ~14 us of tail;
  - DFL waits: phase B waits for all 32 K1 tasks of its expert;
  - starvation: 23% of consumer samples.
  - Fed and balanced (bs256), the same consumer streams ~3.9 TB/s decode-equivalent.
- So the design goals are:
  1. no cross-CTA dependency inside the streaming kernel;
  2. per-CTA work equal to within a few percent at every bs;
  3. a consumer at <= ~17 instructions per code word, always fed;
  4. one big TMA per ring stage.

## 1. Decomposition: fused column strips with deterministic split-K over the inter dimension

- For expert e and inter columns [c0, c1), the result needs W13 rows gate[c0:c1] and up[c0:c1] over all of K (phase A),
  then W2[:, c0:c1] (phase B). **A strip is self-contained:** its phase B needs only the inter columns its own phase A
  made.
- Phase B therefore yields a *partial* y over K2 = inter, for all 4096 output rows. Partials of one expert are summed
  in a fixed order by the combine.
- This is split-K of the down GEMM over K2, aligned with gate/up row tiles. The only cross-CTA step is the final
  reduction, done by a separate PDL kernel: no flags, no counters, no in-grid waiting.

**Units and balance.**
- Each active expert, or each virtual expert when it has more than NT tokens (section 5), contributes 256 granules of 16
  inter columns. A granule is:
  - 2 W13 row blocks (rb = 8 gate + 8 up rows, the board's _row_order);
  - one k16 slab of W2.
  It holds 110.6 KB of weights.
- The granules of all V virtual experts are concatenated, U = 256 V. CTA b of G = #SMs gets the contiguous range
  [floor(U b / G), floor(U (b+1) / G)).
- The range is cut into at most 2 segments at expert boundaries: a range is 31.03 V columns, under 4096 for any V <= 132.
- Max / avg work = ceil(U/G) / (U/G) <= 1.031 at every V. It is 3% because 4096/132 = 31.03 columns per CTA per expert.
- Compare wsk Fh at bs16: 5 / 4.3 = 1.16. The board: 1-2 short tasks of imbalance per CTA plus DFL waits.

**Per-CTA work per call:**

| bs | V | per CTA | segments / CTA |
|---|---|---|---|
| 1 | 2.56 | 79 cols = 549 KB, ~16 us at 33 GB/s / SM | 1.02 |
| 8 | 8.54 | 265 cols = 1.83 MB | 1.06 |
| 16 | 12.05 | 374 cols | 1.09 |
| 32 | 16.17 | 502 cols | 1.12 |

## 2. CTA structure (1 CTA / SM, 17 warps = 16 consumers + 1 TMA producer, persistent over its range)

**Ring.**
- S = 4 stages x 36,864 B (147 KB; S = 3 is a variant). One `cp.async.bulk` per stage, with an L2 evict_first hint.
- **Little's law:** 4.2 TB/s / 132 = 31.8 GB/s per SM at ~2 us loaded latency needs ~64 KB in flight. The ring keeps up
  to 147 KB in flight, and each op is 36.9 KB (rate card: >= 8 KB per op reaches 4.4 TB/s at 64 KB in flight).
- Both weight layouts below make every stage one contiguous 36,864-B range, so the producer issues 1 TMA instruction per
  stage, ~1.16 us of streaming. Its cost is negligible: r20b measured ~120 ns per TMA warp-instruction.
- Full / empty mbarriers.
- Consumers release a stage right after their LDS of it: `fence.proxy.async.shared::cta`, `__syncwarp`, then a lane-0
  arrive, empty count 16. So the effective ring depth is the full S, not S-1.

**Phase A (gate/up, one stage = one rb over all K).**
- Layout "FA": the board's L13 repack, re-blocked per rb. It is a lossless permutation:
  `[e][rb 512][super-step 16][2048 B codes | 256 B scales]`, 36,864 B per rb.
- Warp w owns k-slice w (k256 super-step w) for the whole segment. Its x fragments for that slice sit in registers, loaded
  once per segment: 8 chunks x uint4 = 32 regs at N=8, 64 at N=16. **No x instruction in the hot loop.**
  - The board's k-permutation inside each k32 chunk keeps x in natural order and shares one scale pair across 2 words.
- Per rb, warp w:
  - LDS 4 x 128-bit codes and 1 x 128-bit scales (conflict-free, the board's lane order);
  - 8 chunks x (scale2x, 2 x (dequant13 + 4 HMUL2 + N/8 HMMA)), into 2 accumulator sets (j = 0 / 1) so the HMMA chain
    is 8 deep, not 16.
  - Then STS.128 of the partial into red[rb % D][w][lane] (D = 4, 8 KB per slot at N=8) and arrive red_full.
- **Lagged in-CTA reduction:**
  - warp (rb mod 16) reduces rb after it has computed rb+1: waits red_full (all 16 warps), sums w = 0..15 in fixed
    order, applies gs13, SwiGLU in-thread (c0/c1 gate, c2/c3 up; the board's epilogue math);
  - it writes bf16 inter into inter_seg (double-buffered) and arrives red_empty;
  - cost: ~100 instructions per rb on one warp, 2.4% of the consumer issue.
- Every warp does identical work for every rb, so phase A is balanced for any segment length.

**Phase B (down).**
- Layout "FB": `[e][rb-batch 4 (64 rbs = 1024 rows)][k32 chunk 128][warp 16][256 B codes (4 rbs x 2 words x 32 lanes)
  | 32 B scales]`, 18,432 B per (batch, chunk). Stage = 2 chunks of one batch = 36,864 B, contiguous for any chunk range.
- Warp w owns rbs 4w..4w+3 of the batch, k-outer over the segment's chunks:
  - accumulators 4 rbs x N/8 x 4 = 16 regs (N=8) / 32 (N=16);
  - inter B fragments: 1 LDS.128 per chunk per n8 from inter_seg ([chunk][tok][32 cols] bf16, conflict-free), shared by
    the 4 rbs.
- After the segment's last chunk, the batch flushes:
  - `y_part[slot = 2b + segi][tok < c][row]` fp32, x gs2, real tokens only;
  - 32-B sector stores, c x 16 KB per segment.
- 16-column segment boundaries cut a k32 chunk. The two halves use disjoint lanes (tig 0-1 vs 2-3) of the board's
  permutation, so inter_seg zero-fills the other half's columns. The boundary chunk is fetched by both CTAs (one
  wasted half chunk per boundary, ~0.1%).
- Phase B also balances for any segment length: 256 rbs over 16 warps.

**Phase switch.**
- One bar.sync over the 16 consumer warps per segment: the last lagged reductions are done, and inter_seg is complete.
- The producer has already filled the ring with phase-B stages, so the bubble is only the reduction latency, ~0.3 us
  per segment.
- inter_seg is double-buffered, guarded by an inter_empty bar.sync at the end of phase B.

**x for the next segment:**
- prefetched to L2 by the producer at kernel start (<= 2 segments x c x 8 KB);
- loaded into the dead x registers during phase B of the current segment. Zero stall.

**smem (N <= 8):**

| item | size |
|---|---|
| ring | 147,456 |
| red ring | 32,768 |
| inter_seg (2 x 32 chunks x 8 tok x 64 B) | 32,768 |
| routing / schedule | ~4 KB |
| total | ~217 KB of 227 KB |

**Registers:**
- __launch_bounds__(544, 1) caps at 120 per thread.
- N=8: x 32, acc 8, codes 8 (two halves), scales 4, temps ~12, address / loop ~12, ~76 total.
- N=16 (template NT8 = 2): x 64, ~110. Tight; it gets its own variant and SASS spill check.

## 3. Instruction budget per code word (8 weights, one thread)

| item | board (bs32 SASS) | wsk | fsk phase A | fsk phase B |
|---|---|---|---|---|
| dequant13 | 9 | 9 | 9 | 9 |
| scale prep | 1 | 2 | 1 (pair per 2 words) | 1 |
| HMUL2 | 4 | 4 | 4 | 4 |
| MMA | 1 HMMA | 1 wgmma / k16 | 1 (N=8) / 2 (N=16) | 1 / 2 |
| x / inter fragments | 0.3-0.5 | 0 | **0** (registers) | 0.125 (LDS.128 per 8 words) |
| weight LDS | 0.3 | 0.4 | 0.31 | 0.38 |
| ring, barrier, loop | ~5-6 | ~3-4 | ~0.6 (2 mbarrier ops per 16 words) | ~0.6 |
| reduction / flush | in task | EP warp | ~0.4 (STS + lagged reduce) | ~0.1 |
| **total** | **~21.6** | **~20** | **~16.4** | **~16.2** |

- At 4.2 TB/s and 1.98 GHz each SM must take 3.74 words per cycle: IPC 0.48 per SMSP at 16.4 instructions per word.
  The board needs 0.63, which is why it caps near 3.2-3.4 TB/s.
- The integer pipe (16 lanes per SMSP, 2 cycles per warp instruction) is ~45% busy at 4.2 TB/s with ~10 ALU ops per
  word.
- Shifts emitted as IMAD.SHL move to the FMA pipe. That is a later lever: pipe balance, not op count. The 9-op floor
  stays.

## 4. Combine (separate kernel, PDL, griddepcontrol.wait before any partial read)

- One thread-block cluster per token, CL = 16 CTAs x 256 columns (non-portable size 16; CL = 8 x 512 as the fallback).
- For each of the token's local pairs, in top-k slot order:
  - y = the sum of its virtual expert's slots in CTA order;
  - z = y (1 + w);
  - a per-CTA partial sum of z^2.
- Then one cluster barrier, and each CTA reads the CL partials through DSMEM in rank order to get rstd.
- out = sum over pairs of g z rstd, in slot order, then bf16. Every token row is written, zero when it has no local pair.
- **Deterministic:** every sum has a fixed order. No atomics, no self-zeroing buffer.
- Partial reads: n_seg(v) x c x 16 KB, summed over v.

  | bs | partial reads |
  |---|---|
  | 1 | 2.7 MB (53 slots per expert) |
  | 8 | 4.6 MB |
  | 16 | 6.7 MB |
  | 32 | ~8-10 MB |

  All of it is L2-resident: the partials are written with normal priority while the weights stream evict_first.
- Estimate: ~1.5-2 us after the main kernel. bs1 is the worst case, with 16 CTAs reading 136 KB each. If bs1 shows more
  than 2.5 us, the variant is a split y-sum (grid of all SMs) plus a tiny normalize kernel.

## 5. Hot experts (c > N)

- An expert with c > NT tokens becomes ceil(c/NT) virtual experts, consecutive in the granule order. Each is streamed
  and decoded separately.
- Because the CTA ranges are uniform, copy k of an expert is processed at about the same time as copy k+1 on CTAs
  256 G / U further on. So the second read is an L2 hit, not HBM; the extra cost is consumer issue.
- Extra decode work (ceil(c/NT) / E):

  | bs | NT = 8 | NT = 16 |
  |---|---|---|
  | 16 | +3.1% | 0 |
  | 32 | +9.3% | +1.9% |
  | 64 | +25% | +7.5% |

  So NT16 is needed from bs32 up, and above bs64 the engine is not the right tool. Buckets >= 128 keep wsk.
- **Skew robustness** (decode's "dist soft" routing, nearby skewed shapes): cost grows with sum ceil(c/NT). The prepare
  self-tests include a skewed routing per bucket, and the lab measures fsk vs r19 on skewed bs 16 / 32 / 64. A bucket
  goes to fsk only if skewed routing at that bucket is no worse than r19 by more than 2%.

## 6. Predicted judge times (us; routing prologue 1.0 + first stage 1.2 + bytes / R + drain 0.8 + phase switches + combine)

| bs | board (r19 FC run) | fsk @ 4.0 TB/s | fsk @ 3.6 TB/s | floor |
|---|---|---|---|---|
| 1 | 33.0 | 24 | 26 | 11.4 |
| 8 | 76.1 | 66 | 72 | 37.3 |
| 16 | 106.4 | 93 (NT8) | 103 | 52.5 |
| 32 | 136.2 | 122 (NT16) | 135 | 70.8 |
| 128 / 256 | wsk (r20) | unchanged | | |

**MoE score:**
- at R = 4.0 the product of the four ratios is 2.03, so x1.125: **~2.22** (from 1.975 for FC / 2.00 for FA);
- at R = 3.6: x1.058, **~2.09**.
- The kill criterion follows from this: **fsk must reach >= 3.6 TB/s effective** (W13 + W2 bytes / main-kernel time)
  at bs8 / 16 in the lab, or it does not beat the board.

**Decode (overall board), carrying the same engine into `_ms_` at T <= 64:**
- MoE is ~55-58% of the layer at T1-32.
- -27% MoE at T1 and ~-10-13% at T8-32 gives ~-15% (d1), -7% (d16), -6% (d32), -6.5% (v1).
- That is about **+6% on decode's geomean**, the overall-board lever. The bottleneck file's +10-13% assumed bs128 / 256
  at 65% of SOL too.

## 7. Plug-in

**MoE file.**
- `_fsk_run(x, ids, topw, state)` for buckets 1 / 4 / 8 / 16 / 32 (bs <= 90) when `state["fsk_ok"][bucket]` is set.
  Otherwise r19_fc's `_fused`; bs >= 91 stays on r20's wsk.
- prepare:
  - build the fsk module (its own load_inline, own hash);
  - repack FA / FB from the board's L13 tensors with torch permutes (~0.1 s; +1.8 GB);
  - self-test eagerly and under graph capture vs the fp32 torch path at bs 1 / 4 / 8 / 12 / 16 / 24 / 33 / 48 / 64
    normal plus 16 / 32 / 64 skewed;
  - sweep every bs <= 90 once vs r19_fc, as r20's prepare sweep does.

**Decode `_ms_`.**
- The same `_ms_fsk_run` with the layer's (x, ids, topw) in place of `_ms_fused2` at T <= 64.
- The layer's routing kernel writes ids on a side stream. fsk launches with PDL and runs griddepcontrol.wait before its
  ids read, so its launch and smem setup overlap the pooler epilogue.
- No DFL counters are involved, so there is nothing to reset in the combine. That is one hazard class fewer than r19 /
  r20.

## 8. Correctness hazards and how each is closed

- **TMA-refilled stage read by generic LDS:** every consumer lane runs `fence.proxy.async.shared::cta` before
  `__syncwarp` + the empty arrive (r20 WSK_PFENCE lesson).
- **red / inter buffers:** they are written by generic stores and read by generic loads, so mbarrier / bar.sync ordering
  suffices. Phase parity is (use / D) & 1. A writer can lead the reducer by at most D-1 slots, enforced by red_empty.
- **No in-grid waiting** in the main kernel, so no cooperative requirement. The combine reads partials only after
  griddepcontrol.wait (PDL lesson).
- **Determinism:** the partial slots are fixed (2b + segi), the reductions are fixed-order (w = 0..15, CTAs ascending,
  pairs by slot). The bitwise soak gate applies as in r20.
- **Padded tokens (n >= c):**
  - x fragments are zero, and output columns >= c are never stored;
  - inter_seg columns outside [c0, c1) are zero;
  - every stage byte count is exact (expect_tx = bytes copied).
- **No weight copy wider than given:** FA and FB are pure permutations of the same NVFP4 bytes. Codes of zero-scale
  groups are zeroed as on the board, sf_fast as on the board, and the SFGEN fallback is kept.

## 9. Build stages (each gated locally on sm_120 through dev/gpurun; mma.sync, TMA and clusters all run natively there)

1. **S1 kernel + combine**, NT8 = 1. Local correctness at bs 1-90 normal / skewed vs the torch fp32 reference and vs
   r19. Local timing is not evidence.
2. **S2 lab:** `r21/cand_r21a_lab.py` = r20_fc + fsk, check-only, kernel_fn = r20_fc.
   - prepare runs a paired in-prepare A/B: B (r19_fc route) vs F (fsk), alternating order, 5 routings x 6 rounds;
   - sizes: scored bs 1 / 8 / 16 / 32 (plus 128 / 256 as controls) and nearby 4 / 12 / 24 / 33 / 48 / 64;
   - it also prints the main-kernel-only time and the effective TB/s;
   - **hypotheses written before each check** (section 6: R >= 3.6 TB/s at bs8 / 16; F faster than B by >= 2% mean and
     median at bs 1 / 8 / 16).
3. **S3:** NT16 variant, S3 / S4 ring, combine variants, from the S2 data.
4. **S4 freeze:** `cand_r21_fa.py` (fsk at its winning buckets, r20_fc elsewhere), self-tests + sweep. Then the exact
   check, reviews, the H200 soak, and Yannic.

## 10. Revisions after the first builds (10-27 ~21:30 UTC)

**Skew.**
- NT8 virtual experts re-decode a hot expert once per 8 tokens. Local bs32 skewed +205% and bs16 skewed +82% vs the
  board.
- **At bs <= 8 an expert holds at most bs <= 8 tokens, so fsk never splits an expert there.** Buckets 1 / 4 / 8 are
  skew-safe by construction. Bucket 8 runs to bs11, where a skewed expert can split once.
- From bs16 up, fsk needs NT16 / NT32 before it can own a bucket.

**Registers.**
- 17 warps put 5 warps on one SMSP, which caps the RF at 96 per thread. So NT16's 64 x-fragment registers do not fit.
- The fix is 16 warps with no producer warp: the consumer whose arrive completes a stage's empty phase (arrive returns
  the state; test_wait on it) issues that slot's refill.

**Combine.**
- The per-item serial slot-list build is gone:
  - slots are compact in CTA order, which is also (v, granule) order;
  - main writes each virtual expert's slot run [s0, s1);
  - fsk_sum issues 4-slot batches of loads before adding (fixed order).
- Locally the tail fell from ~34 to ~6-13 us. H200 TBD.

**Feed ceiling (dev/kl_probe/moe_feed_2026-10-27.md).**
- On judge nodes the touched experts streamed at 3.5-3.7 TB/s with LDG (r16-era LABSTREAM). r20b read a contiguous 512 MB
  at 4.3-4.4.
- Lab r21b measures TMA and LDG, contiguous and interleaved, on exactly fsk's bytes.
- If no TMA probe beats ~3.6, the section 6 predictions at bs16 / 32 fall to the 3.6 column (about a tie with the board)
  and fsk's case is bs1-8: ramp, tail, single launch, no K2 wave.

**Scale path.** It stays modular (separate scale blocks, one scale2x per chunk), so the verified compressed-scale
index + LUT idea can replace it alone.

## 11. Outcome (10-27 ~21:00 UTC): stopped by the pre-registered rule after judge labs aa9d638b and f0f80812

| bs | B_net (board, whole path) | fsk main alone (F3m) | fsk loads-only (P3m) | best fsk FULL_net |
|---|---|---|---|---|
| 1 | 31.3 | 27.6 | 22.3 | 34 (r21b) |
| 8 | 79.5 | 74.7 | 68.4 | 84 |
| 16 | 109.1 | 104.5 | 97.4 | 116 |
| 32 | 136.6 | 134.1 | 125.1 | 149 |

- The feed and structure predictions held: TMA beats LDG by 10-15% on the judge, and the loads-only path is 9-11 us
  under the board.
- Two things did not:
  - section 4's ~2 us combine. Measured 6.3-11.2 us with two PDL kernels, and 15.5-19.8 us with the one-kernel
    last-arriver rewrite.
  - section 3's consumer (IPC 0.48 at 16.4 instr / word): measured IPC ~0.39, latency-bound under the 96-register cap.
    Main alone runs 1.1-1.24x loads-only.
- **Lesson:** split-K over the inter dimension turns y into a cross-CTA sum. On the judge, a separate reduction kernel
  costs more than the fixed costs the persistent kernel saves at bs1-8.
- Running context and untested levers: r21/HANDOFF.md.

## 12. Proposal (not built; for the orchestrator / Yannic): "fsk feed, DFL layout" (fdl)

**Idea.** Keep what fsk proved and drop the split-K over inter:
- one persistent cooperative CTA per SM with the balanced contiguous TMA stage feed (36.9 KB stages, 1 bulk copy each);
- K1 = fsk phase A unchanged (W13 row blocks, k-split over 16 warps, in-CTA reduction + SwiGLU). It writes final
  bf16 inter rows to global and releases per-expert counters.
- K2 = **the same phase-A machinery applied to W2**:
  - W2 re-blocked like FA, 36.9 KB per 16-row block over all 4096 K;
  - inter is the B operand, each warp holding its 256-col k-slice in registers, loaded once per K2 segment after an
    acquire of the expert's counter;
  - in-CTA reduction, then final fp32 y rows.
  - No partial slots and no cross-CTA y sum: K2 owns full y rows, as in the board's DFL.
- Then the board's moe_combine (one PDL kernel, reads y once, resets the counters).
- Balance: K1 has 512 row blocks per expert and K2 has 256, both split contiguously over the CTAs. That is the same
  <= 3% granularity as fsk. R3m ~= F3m shows the in-CTA reductions are free.

**Expected judge times (estimate, built from measured f0f80812 / aa9d638b numbers).**
- Model: T ~= P3m (feed + routing + launch) + consumer gap + ~1.5 us K1->K2 skew (producer prefetches W2 meanwhile) +
  ~3.5 us combine - ~0.5 us (no partial flush or boundary chunks).

| bs | B_net | consumer gap as in fsk (5.3-9.0 us) | gap halved | gap hidden (~1 us) |
|---|---|---|---|---|
| 1 | 31.3 | ~32.1 (+3%) | ~29.4 (-6%) | ~26.8 (-14%) |
| 8 | 79.5 | ~79.2 (0%) | ~76.0 (-4%) | ~72.9 (-8%) |
| 16 | 109.1 | ~109 (0%) | ~105.5 (-3%) | ~101.9 (-7%) |
| 32 | 136.6 | ~138.6 (+1.5%) | ~134 (-2%) | ~129.6 (-5%) |
| MoE score | | ~0 | ~+2.6% | ~+6% |

- The decode port would carry roughly the same per-T fractions on its MoE share (~55-58%).
- **The whole gain hinges on the consumer gap, not on the combine.**

**Main risks.**
1. The fsk consumer gap (main 1.1-1.24x loads-only; latency-bound at IPC ~0.39 under 96 regs) is unexplained. fdl
   inherits it.
2. The in-grid K1->K2 wait needs a cooperative launch and costs consumer idle time at the transition. Small at bs1-8
   only if CTAs finish K1 within ~1 us of each other.
3. The combine stays a PDL kernel (~3-4 us). It cannot be cheaper than the board's.
4. Skew at bs >= 16: NT8 re-decodes hot experts. NT16 needs 64 x-fragment registers, i.e. the 128-reg (NP 1) budget.
   At bs <= 8 it is safe (c <= bs).
5. Counter-reset and replay hazards (the DFL lessons): reset in the combine on every path, plus a poison test.

**First paired labs.**
- **Gate lab first (zero build effort): r21/cand_r21d_lab.py** (r21d_post.py, built, locally green, unchecked).
  - Rows: B vs F3 / N3 / N4 FULL; main-alone F3m / N3m / N4m; loads-only P3m / PN3m at bs 1 / 4 / 8 / 12 / 16 / 24 / 32.
  - Question: does NP 1 (16 warps, 116 regs) cut the consumer gap (main - loads-only) by >= 40% at bs1 / 8?
  - If not, fdl's expected gain is ~0: do not build it.
- **Then the fdl lab, only if the gate passes.**
  - Rows: B vs S (fdl + board combine); S main alone; S loads-only probe (same stage sequence and DFL waits, no
    compute), to separate feed / transition / consumer; NP 0 vs NP 1.
  - Sizes: bs 1 / 4 / 8 / 12 / 16, plus 32 and 16-skewed as controls.
  - Rule: S must beat B by >= 3% at bs1 AND bs8.
