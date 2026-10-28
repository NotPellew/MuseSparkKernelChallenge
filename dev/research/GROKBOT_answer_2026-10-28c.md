# GROKBOT answer c — 2026-10-28 (written 19:20 CET)

Sources: code, generator docstrings, git log, raw okc output, raw A/B block JSONs, and nsys CSV traces. Per-call spans
come from my parser (/tmp/gk/span.py). It splits iterations on the memset node, skips the L2-flush kernel, and groups
sliding and full layers of the same signature. I did not read NOTES/HANDOFF/ROOFLINE/IDEAS/kb.
No GPU runs, no submits or checks, no git writes. All times are CET (UTC+1).

## 0. TL;DR — the "real wins" ranked by gain/effort

| # | Avenue | Pattern | Est. geomean | Effort | Prior attempt |
|---|---|---|---|---|---|
| 1 | Decode: put top-8 in the **last router CTA of the fused pooler+router (pr) kernel**. Pre-expert norm stats via atomics in the pooler epilogue, already written in np2g. Delete `_route_split` | 1-to-N (last-CTA) | **+1.0–2.0%** (vanish bound +2.80%, job 0253) | M (reuses np2g parts) | np2g put top-8 in **every MoE CTA**: lost (+1.5 µs at T16, +3.8 at T32) |
| 2 | Decode: rebuild F2 (`_boundary2` in the unpooler epilogue) **without `cudaLaunchAttributeCooperative`**. Trigger `launch_dependents` only after the barrier arrive. Preload s1/constants before the wait. Move SA to `_boundary1` | 1-to-1 plus a software grid barrier | **+0.7–1.2%** (bound +3.35%) | S–M (np2d exists) | np2d: correct but slower (+3.7 µs d1, +7.8 v1, +37 d16) |
| 3 | Decode: the same rebuild for F1 (`_boundary1` in the o-proj epilogue, np2f) | same | +0.6–1.0% (bound +2.74%) | M | np2f: slower |
| 4 | Prefill: **gather → MoE A-operand load** (cp.async row gather by route index). Delete `moe_gather_kernel` | producer→consumer, no round trip | +0.5–1.2% (bound: mean gather share 1.26%) | M–L | none in git |
| 5 | MoE/decode: fix the **per-expert phase-B readiness flags** (`cand_const_readyall`) hang. This replaces the A→B grid barrier | 1-to-N flags | +0.3–1% decode, MoE problem similar | M (debug) | readyall hangs at bs32 (0412) |
| 6 | Decode T=1 only: dissolve `_boundary1` 1-to-N. Stats via o epilogue atomics, h rebuilt in each pr CTA's prologue | 1-to-N (redundant recompute) | +0.3–0.4% | M | gluev2 (parallel glue) is tuned off everywhere |

Decisions that need no new code: bf16 check 3160 µs vs board 3218 (~1.8%); attention check 1451.5 vs board 1468.6
(1.2%). Both are unsubmitted. Spending a submit is your call.

**Closed this round, don't retry.** The PDL window for weight traffic is closed. All of these lost:
- pdln16: d1 88.14 vs 84.96 µs
- skpf32: 93.86
- pf1: 112.2
- pf2: 153.2
- pp_e/o/op: +0.37–0.44% geomean
- pdlkv

The chain is **not** HBM-idle during hops, so extra early traffic only delays the critical path.

## 1. What was tried since 2f7555b (11:57 CET) and nearby, with medians

| Item | Result (B/A, <1 = faster; medians pooled over blocks) |
|---|---|
| Prefill hard2b **submit** (12:24) | 214.21 ms, 1.8086×, now rank 33 |
| MoE hard5 **submit** (13:10) | 5797.4 µs, 2.320×, now rank 105. Chunked check 13:21: 5912 µs (worse) |
| MoE fence cost (hard5 vs base) | +0.74% geomean (correctness cost, kept) |
| elect.sync | reject: MoE +0.40%, prefill +1.02% |
| setmaxnreg | noise −0.16% |
| MoE constant reruns 0412 | all reject; readyall hangs at bs32, route1 hangs at bs1 |
| Decode np2c (read-only fences) | REAL WIN geo 0.99706 (6 blocks: −0.25%), but flagged unsafe by fence stress 0393 (WAR) |
| np2ce | NOISE 1.0011 (+0.20%), REAL LOSS on bs1 (+0.3..0.8%) |
| v_elsk2 / nnun / np1b | NOISE 0.9993 / 0.9998 / 1.0008 |
| np2d (F2: `_boundary2` in the unpooler, cooperative barrier) | slower: spans d1 84.96→88.66, d16 183.8→220.9, d32 248.1→325.0, v1 104.5→112.3 |
| np2f (F1: `_boundary1` in the o-proj, cooperative) | slower (commit 5516499 "correct but slower") |
| np2g (R2M: top-8 redundantly in every MoE CTA prologue + pooler-epilogue norm stats) | d1 85.71→85.55, d16 182.7→184.2, d32 248.0→251.8, v1 104.5→106.8; A/B −1.4% slower, parked |
| Multi-CTA / cluster glue v_glue (np_b1 8-CTA DSMEM, np_route), job 0431 | every kernel slower (nsys gl_b1/gl_rt +0.3–1 µs) |
| Prefetch piggyback (extra attention CTAs doing L2 prefetch) | pp_e (empty CTAs) +0.42%, pp_o +0.44%, pp_op +0.37%: the extra CTAs cost about 1 µs at bs1 and prefetch recovers nothing |
| PDLKV / PDLKVQ (K/V issued before the wait) | REAL LOSS (spans d1 86.4 vs 85.7) |
| BFP_PDL_N 2→16, sk2 L2 self-prefetch 32 stages, pf1/pf2 | all slower (see TL;DR) |
| qkv stream-K | closed (0395/0414) |

## 2. State per problem (okc, read 19:14 CET)

| Problem | Board | Rank | Best unsubmitted check | Runs/checks left today |
|---|---|---|---|---|
| bf16_proj | 1.501× | 187 | 3160 µs vs 3218 board (~1.8%) | 10/20 |
| attention_decode | 1468.6 µs, 2.565× | 83 | 1451.5 µs (1.2%) | 9/17 |
| moe_w4a16 | 5797.4 µs, 2.320× | 105 | — | 9/14 |
| decode_layer | 10.87 ms, 2.081× | 107 | 10.78 ms (noise level) | 9/16 |
| prefill_layer | 214.21 ms, 1.809× | 33 | — | 9/17 |

Leaders (× from okc; µs derived from our time × our speedup ÷ theirs): bf16 1.637×; attention ~1242 µs (3.032×); MoE 5008 µs; decode 9414 µs; prefill 190.8 ms (2.030×).

## 3. Producer→consumer maps

### 3a. Decode (np2b/np2c; roofline_np2b.json, raw incr µs)
The chain at T≤32 is 9–10 PDL launches:
`qkv sk2 → attn → o sk2 → _boundary1 → pr sk2 (pooler+router; 2 kernels at T32) → _route_split → moe_fused → un sk2 → _boundary2`.

| Edge | Intermediate | Size T=1 / T=32 / T=256 | Where it lives |
|---|---|---|---|
| attn → o | attn out bf16 | 2 KB / 64 KB / 0.5 MB | L2 |
| o → bnd1 | a (bf16, or S fp32 partials) | 16 KB / 0.5 MB / 4 MB | L2 |
| bnd1 → pr | h bf16 | 16 KB / 0.5 MB / 4 MB | L2 |
| bnd1 → bnd2 | s1 fp32 | 32 KB / 1 MB / 8 MB | L2 |
| pr → route | pooled + logits fp32 | 18 KB / 0.6 MB | L2 |
| route → moe | ids, weights, x' | <10 KB / 0.3 MB | L2 |
| moe → un → bnd2 | f bf16 | 2–16 KB / 0.5 MB | L2 |

**Honest point.** Every decode intermediate is L2-resident (50 MB L2; the largest is 8 MB at T=256). Fusion therefore
saves ~0 HBM bytes. The only currency is hop latency.

Measured hop costs:
- incr per glue kernel: bnd1 5.2, route 3.7, bnd2 5.0 µs at d1 slide (span 83.3)
- glue total: ~14 µs at d1/d16/d32, 25 µs at v32
- vanish bounds (0253): bnd1 +2.74%, route +2.80%, bnd2 +3.35%; all glue together +9.4%

Weight streams are already near floor (o lost 0.07 µs, pr ~1 µs). The PDL-window prefetch family lost every time.
So the remaining slack is (a) the three glue hops, (b) MoE phase/barrier spread (lost 10 µs d1 → 45 µs v32), and
(c) attention at q8/full.

### 3b. Prefill (hard2b, okc profile 7ea4a2e9, µs)
Chain: `qkv GEMM → qk_prep → attn → o GEMM → boundary mode1 → router GEMM (side stream) ‖ moe_route → pooler GEMM →
gather(+plan) → moe_fused → combine → unpooler GEMM → boundary mode2`.

| Kernel | T=753 sliding (589 total) | 16K ctx0 full (9631 total) | Bound |
|---|---|---|---|
| moe_fused | 294.6 | 3755 | weight-BW at 753; MMA-bound at 16K (~815 TF/s) |
| dense GEMMs (nvjet) | ~205 | ~3980 | ~811 TF/s average at 16K |
| boundary1 / boundary2 | 18.4 / 20.4 | 281.8 / 459.4 | HBM ceiling (1.07 GB / 1.88 GB at 16K) |
| gather | 10.8 | 136.8 | round trip of x rows (~250 MB write+read at 16K) |
| combine | 9.5 | 131.0 | round trip of expert outputs |
| route / qk_prep | 5.2 / – | 27.2 / 22.0 | small |

Memory-bound glue is ~11% of 16K time (1058 µs) and ~11.5% of turn-1 sliding (68 µs).

Boundary floor if both kernels stay: stream is read twice (bnd1 needs Σs1², bnd2 must emit s2). Byte reduction there
needs fusion into a custom GEMM epilogue with cross-tile row stats. That is too heavy for a compute-bound cuBLAS GEMM,
so it is ranked low.

## 4. Ranked avenues: mechanism, math, experiment

**A1. Top-8 in the last router CTA of pr (route dissolved 1-to-N).** Rank 1.
- Mechanism:
  - pr at T≤16 is one fused sk2 grid with pooler rows and router rows (router = 256 hi+lo rows).
  - Router logits are final once all router CTAs finish. Those CTAs only stream 8.4 MB, versus 50 MB for the pooler.
  - Each router CTA: stores logits → `__threadfence()` → `atomicAdd(ticket)`. The CTA that draws ticket == nRouterCTAs−1
    runs top-8 for all T tokens (a warp per token, np2g's redux code), writes ids/weights/local ids, and resets the
    ticket to 0 (self-resetting, so it is graph-replay idempotent and needs no memset).
  - Give router CTAs the lowest blockIdx so they dispatch first. Their top-8 then runs **under the pooler stream** and
    is off the critical path. This is the difference from np2g, where 132 MoE CTAs did it serially before FAST1.
  - Pre-expert norm: np2g item 2 is reused verbatim (xss atomics in the pooler epilogue, rstd at the 9 phase-A SwiGLU
    sites).
  - MoE reads ids after its normal griddepcontrol.wait.
- Residency: last-CTA needs none. No spin and no deadlock risk. Graph-safe.
- T=32 (pooler and router are separate sk2 launches): launch the router first, with the last-CTA top-8 in it. Its
  output is consumed by MoE 2 kernels later.
- Math: removes ~2.2 µs per case on 8 T≤32 cases (d1 79.5/87.9, v1 102.6/103.8, d16 136.5/228.7, d32 175.3/320.3) →
  Σ ≈ 14.1% / 12 cases ≈ **+1.2% geomean**. The ceiling is the measured +2.80%.
- Cheapest experiment: np2h = np2g with top-8 moved from the MoE prologue to the last router CTA (T≤16 first). Run
  nsys spans in the same session against np2c.
  - **Pass:** d1 span ≤ 84.0 µs (np2c 84.96), v1 ≤ 103.5 (104.5), d16 ≤ 182.5, and ids bit-exact in prepare's
    self-check. Then a 6-block A/B.

**A2. F2 v2: `_boundary2` in the unpooler epilogue with a software barrier.** Rank 2.
- Why np2d lost, from its code:
  1. `cudaLaunchAttributeCooperative` + PDL. A cooperative grid must be fully resident at once, so it cannot start
     while the persistent MoE holds the SMs. This costs the overlap (hypothesis; it matches +3.7 µs at d1).
  2. s1 (fp32) and the constants are read **after** the GEMV, on the critical path.
  3. SA = Σ(α2·s1)² is computed in the epilogue, although `_boundary1` holds the full s1 row and gets it free.
  4. T 9..32 switched to a 128-CTA config (unpooler32_r144) to fit the cooperative grid. That likely caused the +37 µs
     at d16.
- Fix:
  - Plain PDL launch (≤128 CTAs, 1/SM, so all become resident once the MoE exits; the MoE never waits on the unpooler).
  - Barrier = arrive (red.release) → `griddepcontrol.launch_dependents` → spin (ld.acquire). PDL launches dependents
    only after **every** primary CTA has triggered or exited, so no dependent can steal a slot from a not-yet-resident
    peer: no deadlock.
  - SA from bnd1 into the [T,4] buffer.
  - s1 columns and constants loaded before the wait.
  - Keep the original configs.
- Math: hop ~2.8 µs − barrier/epilogue ~1 µs ≈ 1.8 µs on 8 cases ≈ **+0.9%**. The ceiling is +3.35%.
- Cheapest experiment, in 2 steps:
  1. np2d with only the cooperative attribute removed and the trigger after arrive, at T≤8. Run nsys.
     **Pass:** d1 ≤ 84.0, v1 ≤ 103.5.
  2. If it passes, add steps 2–4 above.

**A3. F1 v2: `_boundary1` in the o-proj epilogue.** Same recipe as A2 (np2f).
- o runs 256 CTAs at 2/SM. Co-residency holds once attention exits (264 slots).
- The trigger-after-arrive rule is **mandatory**. Otherwise the early-launched pr CTAs can take slots and the o grid
  deadlocks.
- About +0.8%. Do it after A2 passes.

**A4. Prefill gather → MoE A-load.** The MoE producer loads A rows via cp.async/ld by route index straight from x'
(pooler output), not from a gathered copy.
- Saves the gather kernel and its write+read: 10.8 µs at 753, 137 µs at 16K. Per-case share 0.8–1.8%, mean 1.26% →
  ceiling about +1.25% geomean.
- Risk: at 16K the MoE is MMA-bound, so the A-path must stay off the critical issue slots. A TMA im2col/gather is not
  available on sm_90; use 1 producer warp issuing cp.async 16B per row.
- Cheapest experiment: T=753 alone, where the MoE is weight-bound and a gather-in-producer is free.
  **Pass:** sliding turn-1 total −8 µs or more.

**A5. MoE A→B per-slab readiness flags.**
- Mechanism: phase-B work for expert e spins on doneA[e] == epoch instead of waiting at the grid barrier.
- Moe_phases d1: B done 26.9 → barrier 27.9 → exit 28.1 µs; at d16 B done 67.3 → barrier 70.9. Gain ~1–3.6 µs per
  case, plus the spread the barrier hides.
- Prior attempt: cand_const_readyall hangs at bs32. The likely cause is a residency/order violation: a CTA spins on a
  slab whose producer item is not yet scheduled, or epoch reuse across graph replays.
- Rule: spin only on items with a lower ticket than your own (persistent ticket order). Use an epoch (replay counter
  bumped by the first kernel), not memsets.
- Cheapest experiment: a watchdog build (globaltimer-bounded spin that writes the stuck (cta, slab, seen) and traps)
  at bs32 to locate the hang.

**A6. `_boundary1` dissolved 1-to-N at T=1 only.**
- The o epilogue emits a plus 4 per-token sums via atomics: Σa², Σα²s², Σαβsa, Σβ²a². These follow from
  Σs1² = Σα²s² + 2rΣαβsa + r²Σβ²a².
- Each of the 256 pr CTAs rebuilds the full h row in its prologue from a, s, and the gate (α, β recomputed from the bf16
  gate, plus 1+w, staged in smem before the wait; 32 KB).
- bnd2's s1 is recomputed as α s + β r a (prefill's BND_RECOMPUTE).
- Redundant cost: 48 KB per CTA after the wait (vs 16 KB now) ≈ +0.5 µs.
- Math: saves ~2.3 µs on 2 cases ≈ +0.35% geomean.
- At T=8 it costs 384 KB per CTA (~3 µs), so it is a loss; T=1 only. Smem pressure on pooler8h_r72 (2 CTAs/SM) is the
  risk.
- Numerics: reassociated fp32 should be checked against tolerance.

## 5. Dedicated section: 1-to-N dissolution, per glue kernel

**Cross-CTA mechanisms and their constraints (CUDA graphs + PDL)**

| Mechanism | Needs co-residency? | Graph replay safety | Critical-path cost |
|---|---|---|---|
| Kernel boundary (griddepcontrol.wait) | no | free | ~1–2 µs hop (the thing we want to remove) |
| Last-CTA counter (threadfence + atomic ticket; last CTA finalizes and resets the ticket) | **no** | self-reset → idempotent | the last CTA's serial work; free if it runs under someone else's stream (A1) |
| Arrival counter + spin (software grid barrier) | **yes**: grid ≤ resident slots, and no early-launched dependent may hold slots → trigger launch_dependents only after arrive | counter zeroed earlier in the same call (np2d does it in bnd1) or epoch | ~1 µs plus the slowest-CTA tail |
| Cooperative attribute | guaranteed | ok | costs the PDL overlap (np2d evidence) |
| Per-slab flags (epoch-tagged) | spin only on lower tickets / already-scheduled producers | epoch, not memset | lowest, but fragile (readyall hang) |
| Redundant per-consumer recompute | no | n/a | replicated work on **every** consumer's critical path (np2g's failure) |

**Per glue kernel**

- **`_boundary1`** (residual + 2 dependent full-row norms; also sums the S split-K partials)
  - Producer side: the o epilogue can produce a plus the 4 sums with atomics. Its CTAs already own column slices; s
    and α, β are not produced by any predecessor, so they load before the wait.
  - Consumers: pr (pooler+router, 256 CTAs, each needs the **full** K=8192 h row) and bnd2 (needs s1).
    "Next-qkv prologue" does not apply inside this layer (qkv consumes the layer input).
  - Redundant cost: each consumer CTA rebuilds T×8192 elements from L2 (48 KB per token). That is acceptable at T=1
    (+0.5 µs vs a ~2.3 µs hop) and a loss at T≥8 (≥3 µs).
  - Verdict: 1-to-N only at T=1 (A6). For T≥8 use the barrier version (A3).
  - Prior: gluev2 (vjeux's parallel boundary/router kernels) exists; NP_GLUEV2 is False for every T (tuner); v_glue
    multi-CTA lost (0431).
- **`_route_split`** (top-8 + sigmoid weights + pre-expert norm)
  - The norm part dissolves cleanly 1-to-N: stats via pooler-epilogue atomics, rstd folded into MoE phase A by exact
    algebra. np2g already has this, correct and self-checked.
  - The top-8 part dissolved into every MoE CTA (np2g) **lost**. Replicated 8-round warp argmax for T tokens in each
    of 132 CTAs, serial before FAST1, cost +1.5 µs (T16) to +3.8 µs (T32), more than the hop it saved.
  - Verdict: do top-8 once, in the last router CTA, **hidden under the pooler stream** (A1). That is 1-to-1 into the
    producer side, combined with np2g's 1-to-N norm.
- **`_boundary2`** (residual + 2 norms; produces the layer outputs s2 fp32 and h bf16)
  - It has **no in-layer consumer**, so 1-to-N to consumers is impossible. The outputs belong to the harness / next
    layer.
  - Options:
    - the unpooler grid barrier (A2)
    - T=1 only: last-CTA finalize (one CTA does 8192 columns: ~100 KB, ~1 µs; T=8 would be ~8 µs, a loss)
  - "Combine" is already inside moe_fused (S.frw final combine), so "combine+residual in the unpooler epilogue" reduces
    to A2.
- **MoE A→B grid barrier** → per-slab readiness flags (A5). Prior: readyall hangs at bs32.
- **Prefill analogues**
  - gather → MoE producer (A4, a real round-trip removal).
  - combine → down-proj epilogue scatter-add (fp32 red) + bf16 cast for the unpooler. A memset of 268 MB plus the cast
    eats most of the 131 µs; CIT is dead (TRICKS 5.16). Low.
  - qk_prep → qkv epilogue: needs a custom GEMM, saves 22 µs (0.2%). Low.
  - boundary1 → pooler/router prologue: the consumers are compute-bound cuBLAS GEMMs. No.

## 6. Uncertainty
- "Cooperative launch kills the PDL overlap" is a hypothesis from np2d's code and spans. A2 step 1 tests exactly that.
- Gains use incr-based hop estimates (~2.2–2.8 µs). Vanish bounds are measured (0253), realized fractions are not.
- The np2c WAR hazard (fence stress 0393) applies to anything built on np2c (np2d, np2f, np2g). Build A1–A3 on np2b or
  re-add the fences. I did not read the war_audit txts for the submitted files.
- Prefill GEMM mapping per nvjet kernel is unclear: one assignment would exceed 989 TF/s. Only the aggregate (~811 TF/s)
  is used here.
