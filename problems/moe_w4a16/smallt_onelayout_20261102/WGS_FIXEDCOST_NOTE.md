# WGS small-M fixed cost: design note (2026-11-02 ~14:50 UTC, desk only, no build)

Scope: the WGS build (`moe_fused`, `MOE_DEFINES` NW 16 + `-DOKC_WGS=1`, PRMT / SC6) that runs the decode MoE at
4 <= T <= 16 in keell p3 / p3_sow3 (T <= 3: SOW). Sources: KB (dev/kb/moe_w4a16.md, dev/kb/decode_layer.md),
problems/moe_w4a16/fixedcost/HANDOFF.md (box 0547 / 0564 stamps), the three keell judge profiles, and the kernel source
(cand_keell_p3_sow3.py, moe_fused at line ~6357).

## 0. Correction of my own model

"WGS 24.2 us fixed + 5.95 us per expert" was a two-point fit (bs1, bs8). Its slope is below the physical stream time
per expert (about 28.3 MB at the measured TMA feed of 3.84-4.05 TB/s is 7.0-7.4 us), so the fixed part is overstated.
Physical reading:
- MoE board bs8 (WGS, 72.46 us) minus 8.48 experts x 7.2 us: about 11 us over the pure stream.
- Decode T = 8: moe_fused spans 65.1-77.8 us (profiles 295ea48e, db023ebf) against a stream of about 61 us.

The removable pool at T = 8 is therefore the ~6-7 us one-layout tax (WGS vs the old TINY2 start / tail), not 24 us.

## 1. Contributors at M = 8..16

Stamps are box 0547 (c1, WGS at bs16, debug-inflated, us from the first CTA start).
"Excess" is relative to the small builds (TINY2: weights issued at entry, first MMA 3.8 us, last MMA -> exit 3.2 us).

| # | contributor | MEASURED basis | CLAIMED excess at M = 8..16 |
|---|---|---|---|
| 1 | serial prologue before the first weight request: griddepcontrol.wait -> route() (all 512 threads) -> ranges (x-producer warp) -> jrow scan -> global x gather into xA -> fence + xready release -> CTA join; the weight producer starts only at the join | route end 1.9, gather 2.1 us, join 4.1, weights issued 4.3 (TINY2: at entry). DRAM idle until then | **3.5-4.3 us** (the largest item) |
| 2 | first-weight latency: all 132 CTAs burst 3 x 36 KB at the join | issued 4.3 -> landed 8.7 = 4.4 us (TINY2: 3.8 from entry) | +0.6 us (the rest is inherent) |
| 3 | x path: xA (other CTAs' gathers) -> xready poll -> x-producer TMA; x lands after the weights | x landed 9.4 vs weights 8.7; first MMA 9.7 / 10.8 (med / max); EG / ES: the start is x-gated | +0.7 us, and it gates any earlier weight start |
| 4 | grid barrier | none in this build: OKC_MFIN = 1, MFQ & 4 (per-expert completion counters); the older barrier measured 0.83-1.06 us | 0 |
| 5 | phase A -> B handoff | per-stage doneAs already. 0415 re-analysis: B at each CTA's own A end would save only 0.1-1.8 % per shape | ~0.3-0.5 us; no cheap lever |
| 6 | B-end spread (max - median CTA): the final's MFIN poll waits for the slowest unit of the token's experts | 4.45-6.2 us at bs32-256 (c1b 0564); systematic per CTA. Static geometry rebalance removes <= 0.5 us (M-HOLES-BCUT, D-WGSB); dynamic tickets lost (D-DYNTAIL) | ~3 us at M = 8..16 (extrapolated); **closed** |
| 7 | final pass: main build = OKC_WGSFINSS 2-pass, one token per CTA (pass 1 y^2 + 16-warp smem reduce, pass 2 re-reads y) | M-HOLES-FINX: round 4.1-4.5 us incl. stamp overhead (pass 1 1.6-1.9, reduce 0.5-0.9, pass 2 1.4-1.6, store 0.2-0.35); single-pass skinny 0.6-1.2 | **~1.0-1.5 us** over a single-pass final |
| 8 | cooperative launch, no PDL early start (cooperative launches never start early, same as SOW) | coop <= 0.2 us (940fe6ba); MoE enters 0.29-0.32 us after the previous kernel's last CTA (D-RF-NP2RR-P4) | ~0.3 us; not removable while the grid must be co-resident |
| 9 | small prologue work: other-parity counter zeroing, barrier init, gen atomicInc, x L2 prefetch | source; inside item 1 | <= 0.2 us |

Sum against TINY2: start (9.7 - 3.8 = 5.9) plus tail (5.7 - 3.2 = 2.5) = 8.4 us debug-inflated. That fits T3's ~7 us
in-layer tax at v1.

Two of the named do-not-retry items, "flush-warp" and "cost-table refit", are not in dev/kb under those names (grep).
Neither cut below touches the split-unit flush (WGSDFIN) or the cost tables.

## 2. Closed items, not re-proposed

- EG / ES (start the weights at the ranges or after the gather loads): NOISE at bs32 / 128 / 256 because x was the
  gate (M-FC-EG, M-B256-ES).
- FINSS0 / FIN2 / FINC: spills or a loss (96-register WGS).
- L1b last-arriver combine (M-FZ again); D-WGSB / M-HOLES-BCUT static rebalance; D-DYNTAIL.
- M-RINGNS (deeper ring); D-RF-NP2G (routing in the MoE prologue); D-L1-O7SPLITK (combine into the unpooler).

## 3. Cuts (keep the single WGS bank, the async rules, and the BF16 boundaries)

**C1 (cheap): the b4 build (B4FIN final) also at 4 <= T <= 16.**
- Change: `_moe` key `b4` for M <= 32 instead of 16 < M <= 32. One dispatch line.
- b4 is already built at every prepare (`_moe(32, st)`) and runs d32 in this file (Sol-audited p3).
- Its partials come from the BF16-rounded GEMM2 output times BF16(1 + w) (decode file line ~5961: the same value it
  stores in ybuf). So it is not the upstream RULE-BREAK variant the KB warns about.
- Its TORCH_CHECK admits M <= 32.
- Final: 4 M (token, 1024-column) items over all CTAs, one y read, fixed-order partial sums.
- Why it was off at M <= 16: keell's original policy ran its tiny / mid builds there, which p3 removed (B3). As far as
  I can find, b4 at M <= 16 was never measured.
- CLAIMED -1.0 to -1.5 us per MoE call at T = 8 and T = 16 (item 7), minus a small phase-B epilogue cost (two FMAs, a
  3-level shuffle and two stores per tile).

**C2 (structural): early weight issue at M <= 16, FAST1-style, before route().**
- After griddepcontrol.wait, the weight-producer warp alone:
  - loads topk_ids (E <= 128, 4 per lane);
  - forms the per-expert counts with __match_any (as the tiny FAST1 SPLIT path does; at M <= 16 every touched expert is
    one job, ordered by expert as the decode build orders WGS jobs);
  - builds the same cost prefix wgs_ranges uses (wgs_cost table, OKC_WGSU), takes its CTA's phase-A start with
    wgs_stage_at, and issues its first OKC_WGSNS stages (own barrier init and fence, as FAST1);
  - the main loop then skips those (`preissued`).
- Consumers, ranges, gather and epilogues are unchanged. The REORD first-unit rule decides which stages are "first";
  the warp must mirror wgs_split exactly.
- CLAIMED: weights issued at ~1.0 us instead of 4.3, so -2.5 to -3.5 us per call at T = 8 and T = 16, if x keeps up.
- Risk: the EG / ES lesson (the burst stretches the gather). At M <= 16 the gather is at most ~1 row per CTA, so the
  stretch should be small, but it is unmeasured.
- Optional C2x: an x producer that reads its job rows straight from p.x (LDG + STS in the KPERM3 slot layout +
  fence.proxy.async.shared::cta + arrive). It drops the xA / xready path, removes the x-gating risk, and adds +0.5-1 us.
  More code; only if C2's stamps show x gating.

C1 + C2 CLAIMED: -3.5 to -5 us at T = 8, -3 to -4.5 us at T = 16. The asked 4-6 us is the upper end, reachable only
with C2x as well.

## 4. Decode board effect (model on db023ebf's table, L2's -2 us at d1 included: 2.1283)

| cut per MoE call at T = 8 and T = 16 (v1s, v1f, d16s, d16f) | board | vs p3_sow3 |
|---|---|---|
| 1.5 us (C1 alone, high end) | 2.1364 | +0.38 % |
| 2.5 us | 2.1419 | +0.64 % |
| 3.5 us (C1 + C2, low end) | 2.1474 | +0.89 % |
| 4.5 us (C1 + C2, high end) | 2.1529 | +1.16 % |
| 6.0 us | 2.1614 | +1.55 % (the gate) |

On model numbers the gate needs about 6 us at both T. With p3_sow's T >= 16 draw instead of db023ebf's, the same cuts
would put the board 1-1.5 % higher, so the gate is within draw noise but not reached on the model.

## 5. Honest build + test time (WGS is sm_90a wgmma: no local run; the box and the judge are the only tests)

- **C1:** ~1.5-2 h (exact-once generator patch on p3_sow3, preflight: WGS SASS unchanged, review), then one decode
  judge check. Before a submit, the 2,000-replay soak at v1 / d16 (another build runs there), which can share the C2 box
  batch.
- **C2:** ~6-8 h to build:
  - mirror route / ranges / REORD exactly;
  - barrier-init and fence order;
  - preissued accounting;
  - preflight war / lda;
  - a host emulation test of "early stages == consumer stages" over many routings, which can run locally on CPU.
  Then one box batch of ~3-4 h: smoke, stamps (did the issue move? is x gating?), A/B with 6 blocks + A/A, 2,000-replay
  soak per scored shape, nsys pass. Then reviews.
  - Realistic: a judge check on 2026-11-03 evening if started now, one fix iteration of slack, submit by 2026-11-04
    18:00 UTC.
  - Risk: the EG / ES precedent (NOISE at larger M) and a no-local-run WGS edit.

Recommendation: build C1 now; it is cheap, and a check gives the T = 8 / 16 number within a day. Start C2 only with an
explicit GO for a box batch tomorrow. Its value is ~+0.6 % and it is the only route to the gate besides draw noise.
