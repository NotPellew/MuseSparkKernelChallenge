# 29g — Attention lever 3: single-phase sliding kernel (scoping, no GPU)

Grok Bot, 2026-10-29 (CET). No GPU, no okc, and no git were used. Labels: **MEASURED** means the number is in a cited file. **MODELED** means arithmetic on measured numbers. **ESTIMATED** means judgement, with the reasoning given.

## TL;DR

1. **Correction to the premise.** The 7.08 µs sd1 breakdown (`problems/attention_decode/NOTES.md:503-527`) belongs to the **r11_b SL-cluster route**, our old kernel, not to the frozen `cand_vj_hard3/4`. hard3 sd1 is **4.90 µs dev, kernel-only (ncu)** and **5.26 µs judge-like** (MEASURED, `dev/research/ROOFLINE_moe_attn_2026-10-28.md:180-207, 409-411`). hard3's sliding path is already a **single launch** per shape. Inside that launch it runs three phases: prologue (q-norm, RoPE, new-row store), split-KV tiles, and a workspace-atomic merge with a last-CTA or cooperative finalize (`cand_vj_hard3.py` `_plan`, lines 5207-5276). So "single-phase" here means *removing the global merge phase and the serial chain inside the kernel*, not removing launches.
2. **The cluster plus DSMEM version of this was already built and lost on hard3's own shapes.** `_plan` comments, all H200 judge-like and MEASURED:
   - b1 q1: plain split 6.5 µs vs clusters.
   - b16/b32 q8: plain 17.2/21.1 µs vs clusters of 8 at 19.0/22.0.
   - b32 q1: plain 13.1 µs vs clusters of 4 at 14.4, because of GPC packing.
   - b1 q8: plain coop 10.2 µs vs clusters at 13.0.
   - r11 SL n16 cluster sd1: 7.08 µs judge.
   
   A new single-phase design has to beat these, not the r11 numbers.
3. **The calibration is good.** The score model below, built from the ncu per-shape times and SGLang per-shape times, reproduces **2.5905** vs the judge's **2.5948** for hard3 (MODELED; offset 0 µs).
4. **What it would take to match the leader.** If every sliding shape (with full shapes unchanged) reaches **~3.95 µs**, the attention score becomes **~3.05**, which equals the leader LeshengJin's 3.054 (29e). At 3.5 µs it would be 3.13. That is a MODELED identity. **How** the leader gets there is **unknown**; it may come from full shapes too.
5. **Realistic single-phase result (ESTIMATED):**

| case | attention score | change |
|---|---|---|
| conservative | 2.671 | +3.1% |
| central | 2.732 | +5.5% |
| optimistic | 2.830 | +9.3% |

   Only the central case and above clear T3's ≥ +5% build gate (0548). This is a **coin-flip build**. The gain is concentrated in sv1 and sd1, which carry **2.0%** and **1.4%** of score per µs saved (MODELED). Batch 16/32 shapes carry only 0.22–0.44%/µs.

## B1. Phase-latency model

### Inputs (MEASURED)

**hard3 sliding, dev box, ncu kernel-only** (ROOFLINE:180-207, §4.2):

| shape | µs | MB | CTAs |
|---|---|---|---|
| sd1 (b1 q1) | 4.90 | 0.58 | 32 |
| sd16 | 8.42 | 8.70 | 256 |
| sd32 | 10.08 | 17.38 | 256 |
| sv1 (b1 q8) | 7.30 | 0.64 | 33 |
| sv16 | 11.65 | 9.68 | 128 |
| sv32 | 14.98 | 19.39 | 128 |

- Fits: `4.7 + MB/3.2` at q1 and `7.0 + MB/2.4` at q8, with residuals ≤ 1.1 µs.
- SM busy is 1.7–24.5%, and `barrier` is the top stall on 4 of 6 shapes.

**Element costs from the r11 sd1 breakdown (NOTES:503-527), same H200 physics:**
- Graph node: ~1.0 µs. This is judge-side and is not in the ncu kernel time.
- DRAM dependency chain (seqlen → page_table → KV rows, page size 1): **2.0–2.3 µs**.
- One 32/64-key tile of compute after landing: ~1.05 µs (r11 f16 path).
- In-CTA merge: 0.45 µs. Cluster barrier: 0.4–0.7 µs. DSMEM push: 0.45 µs. Final: 1.2 µs. Exit: 0.1 µs.
- The instruction-fetch hypothesis is refuted (≈0.3 µs).
- WV9 q8 consumer: softmax 0.44–0.45 µs per 64-key tile, which is the largest piece (span sv16 7.7 = QK 0.54 + softmax 1.77 + PV 0.12 + waits). This is r11 WV9, MEASURED.

### hard3 sd1 phase model (MODELED; one tile per CTA, 32 CTAs, `n_splits` = tiles, nc = 1)

| phase | µs | source |
|---|---|---|
| prologue + first KV issue (IDXFIRST, early issue already in hard3) | 0.2–0.4 | sliding/HANDOFF |
| dependency chain to first KV byte | 2.0–2.3 | NOTES:503-527 |
| one tile of QK, softmax, PV | 0.6–0.9 | fp8 path is cheaper than r11's 1.05 |
| workspace atomics, fence, counter, last-CTA finalize | 1.1–1.5 | ESTIMATED from the r11 final of 1.2 plus the atomics |
| **sum** | **3.9–5.1** | vs **4.90 MEASURED** ✔ |

So sd1 is about **45% dependency chain, 15% compute and 30% merge**. Only the merge and compute parts are addressable without breaking the chain.

### b16/b32 model (MODELED)

At the 3.2–4.0 TB/s achieved in full layers, the stream needs 2.2–2.7 µs (sd16), 4.3–5.4 µs (sd32), 2.4–3.0 µs (sv16) and 4.8–6.1 µs (sv32). The measured 8.4 / 10.1 / 11.7 / 15.0 µs therefore contain **5–9 µs** of non-overlapped time:
- the chain, ~2.2 µs;
- per-tile barrier and sync steady state (2 CTAs/SM, 2–4 tiles each, `STAGES` 4 → min(n,3) in flight);
- the merge, ~1.1–1.7 µs;
- at q8, the softmax chain: 0.45 µs per tile × tiles per CTA.

## B2. Single-phase design (what is new vs what was tried)

**Goal:** each (request, KV head) finishes inside one CTA, or inside one 2-CTA cluster. That means no global workspace, no atomics, no last-CTA election, and no second pass.

| element | design | why it can differ from the losing cluster runs |
|---|---|---|
| ownership | **b16/b32:** 1 CTA per (req, KV head) when reqs·2 ≥ 128 (32/64 CTAs is too few at b16, so use **2-CTA clusters** → 64/128 CTAs). **b1:** 8-CTA cluster per KV head = 16 CTAs, each 4 × 64-key tiles. | Clusters of 4/8/16 lost to GPC packing and resident-limit effects (`_plan` 5256-5266). 2-CTA clusters fit any TPC pair, so they avoid the packing cliff. This variant is **untried**. |
| merge | Peer pushes (m, l, O[8×128 or 1×128 per head]) to the leader through DSMEM `st.async` plus an mbarrier (not a cluster barrier). The leader normalizes and stores bf16. With 2 CTAs this is one push, about 0.5 µs, vs 1.1–1.5 µs for the workspace merge. | The r11 n16 route paid cluster barrier 0.4–0.7 + push 0.45 + final 1.2. An mbarrier-wait at 2 peers removes the 16-way barrier. The push variant already won ×1.056 at r11 sd1 (A-18). |
| chain | Unchanged at 2.0–2.3 µs. At b1, prefetch the page_table row slice `[seqlen-2048, seqlen)` as one bulk copy into smem right after the seqlen load, then issue all KV TMAs. This is already IDXFIRST in hard3. | Cannot be removed legally without cross-call state, so there is **no lever here**. |
| compute q8 | FP8 QK is **already in hard4**: Q is rounded to E4M3 and QK runs as `wgmma m64n64k32.e4m3` (`cand_vj_hard4.py:228,346,1120-1160`). PV is already FP8 (`OKC_PV8`), so there is no FP8-Q lever left. Use **128-key tiles** at q8 (G1 fix 2), which halves the softmax/rescale round trips. Two consumer warpgroups ping-pong softmax and MMA (G1 fix 1). | fullq8 PV-defer, pf2/3 and W0 were full-layer variants, and TURN was no gain. Ping-pong on **sliding** q8 with 128-key tiles is **untried**. |
| compute q1 | Unchanged math. Fewer tiles per warp chain: keep 64-key tiles but spread over 4 consumer warps per CTA. | ESTIMATED −0.2 µs at most. |
| graph | One node, no PDL needed. hard3 already uses one node per sliding shape. | No change. |

### Bytes per shape (MODELED; unchanged by the design, since it adds no reads or writes)

The table below is MEASURED ncu MB, which includes the Q, out and page_table reads.
- The workspace write and read are removed, at 2·reqs·heads·d·4 B per split: about 0.26 MB at sd16/32, 2.1 MB at sv16/32, and ~0.1 MB at b1. These are L2-resident, so the gain is latency, not bytes.

| shape | MB | stream at 3.9 TB/s (µs) |
|---|---|---|
| sd1 | 0.58 | 0.15 |
| sd16 | 8.70 | 2.23 |
| sd32 | 17.38 | 4.46 |
| sv1 | 0.64 | 0.16 |
| sv16 | 9.68 | 2.48 |
| sv32 | 19.39 | 4.97 |

### Achievable µs (ESTIMATED; kernel-only on the same scale as ncu)

| shape | now | floor (chain + stream + merge 0.5 + one tile) | cons | central | opt |
|---|---|---|---|---|---|
| sd1 | 4.90 | ≈3.3 | 4.6 | 4.4 | 4.0 |
| sd16 | 8.42 | ≈5.4 | 7.4 | 6.8 | 6.0 |
| sd32 | 10.08 | ≈7.6 | 9.0 | 8.4 | 7.4 |
| sv1 | 7.30 | ≈3.6 | 6.6 | 6.0 | 5.2 |
| sv16 | 11.65 | ≈6.0 | 10.4 | 9.6 | 8.4 |
| sv32 | 14.98 | ≈8.7 | 13.4 | 12.2 | 10.6 |

How the central column is reached:
- Removing the merge phase saves 0.5–1.0 µs on every shape.
- At q8, ping-pong plus 128-key tiles saves 0.6–1.0 µs per tile-chain (sv1 has one tile per CTA, so the gain there is mostly the merge plus the coop finalize: hard3's sv1 coop finalize is 0.4 µs worse than plain).
- At b16/b32, one fewer pass of barrier steady state.

### Resulting attention score (MODELED)

`T_load = 46·sliding + 16·full` with the ncu times. SGLang per-shape times are from `dev/research/hypotheses_attention_decode.md:50-57`. The score is the geomean over 6 loads. hard3 calibrates to 2.5905 (model) vs 2.5948 (judge).

| scenario | score | vs hard3 |
|---|---|---|
| conservative | **2.671** | +3.1% |
| central | **2.732** | +5.5% |
| optimistic | **2.830** | +9.3% |
| sv1 only, central | — | +1.9% |
| sd1 only, central | — | +1.0% |
| all sliding 4.0 µs | 3.045 | +17.5% |
| all sliding 3.5 µs | 3.130 | +20.8% |
| sliding at 0 (ceiling) | 4.01 | — |

**Per µs saved (MODELED):**

| shape | % per µs |
|---|---|
| sd1 | 2.04 |
| sv1 | 1.41 |
| sd16 | 0.44 |
| sv16 | 0.37 |
| sd32 | 0.25 |
| sv32 | 0.22 |

The q8 shapes save more µs, but b1 is worth 5–9× more per µs. **Build b1 first.**

## B3. Tried and lost (do not repeat), with sources

**`cand_vj_hard3.py` `_plan`, H200 judge-like:**
- Clusters at b1 q1 lost to plain one-tile split (6.6 → 6.5).
- Clusters of 8 at b16/b32 q8 lost (19.0/22.0 vs 17.2/21.1).
- Clusters of 4 at reqs ≥ 24 lost to GPC packing (q1 14.4 → 13.1, q8 27.7 → 23.5).
- Clusters at b1 q8 lost to coop finalize (13.0 → 10.2).
- Clusters on full b1 were slower. `OKC_CLSM` was an experiment.

**`problems/attention_decode/sliding/HANDOFF.md`:**
- REAL LOSS: ring4 1.067, ring6 1.090, ready 1.134, last 1.047, fin4 1.045, st4 1.019, st6 1.029.
- dist8/dist8s: per-shape loss.
- Second gate prefetch: NOISE.

**NOTES/r11:**
- fd1 cluster variants n4c66/n8c33/n2c96: ×0.80–0.83.
- sd1 n8 ×1.028 and m3 ×0.95.
- **n1 clusters with DSMEM are INVALID (memcheck).**
- icache diet: refuted.
- loadpath grid4/6 and fullq8 PV-defer/pf2/pf3/W0: no win.

**Already in hard3** (do not re-propose): Q→E4M3 FP8 QK and FP8 PV (`OKC_QDIRECT`, `OKC_PV8`), IDXFIRST, early KV issue (ROOFLINE G4 fix 2), STN = 3, `OKC_CLR2`/`CLR4` DSMEM compact reduce, `MERGE2`/`MERGE3`, `PVSPLIT`, `LATESYNCN`, e4m3 P packing.

**Also lost:** K3 cooperative launch, REAL LOSS 1.0087 (rebase/HANDOFF:11).

**What remains genuinely untried:**
1. 2-CTA clusters (GPC-safe) with an mbarrier DSMEM push instead of the cluster barrier, for b16/b32.
2. Sliding q8 ping-pong consumers with 128-key tiles.
3. ~~FP8-Q QK~~. Checked: hard4 already does Q→E4M3 with FP8 QK wgmma and FP8 PV (`cand_vj_hard4.py:228,346,404,1120-1160`). Not a lever.

## Builder spec (1 page)

**Base:** `cand_vj_hard4.py` (md5 fb98ce31…). Fork it to `problems/attention_decode/single_phase/cand_sp.py`, matching the directory T3 named in 0548. Do not edit hard3/hard4.

**Step 0:** done. Q is already E4M3 with FP8 QK/PV in hard4, so item 3 is ping-pong plus 128-key tiles only.

**Variants, built in this order, one hunk each, sliding routes only (full routes are byte-identical):**
1. **SP-b1** (sd1, sv1):
   - 8-CTA cluster per KV head (16 CTAs), 4 × 64-key tiles per CTA.
   - Peers `st.async` (m, l, O) to rank 0 and arrive on the rank-0 mbarrier (expected tx bytes). Rank 0 waits, merges, normalizes and stores.
   - No workspace, no atomics.
   - Kill rule: sd1 judge-like > 4.90 or sv1 > 7.10.
2. **SP-2c** (sd16/32, sv16/32):
   - `__cluster_dims__(2)`, one cluster per (req, KV head) = 64 CTAs at b16 and 128 at b32.
   - Tiles per CTA = window / 64 / 2 = 16. Ring `STAGES` 4. Same 2-peer mbarrier push.
   - If b16 at 64 CTAs underfills, fall back to 4-CTA clusters **only at b16**. reqs = 32 → 128 CTAs fits 132 only if not GPC-limited, so check `cudaOccupancyMaxActiveClusters` ≥ reqs and fall back to hard4's plan otherwise.
3. **SP-q8pp** (sv*):
   - 128-key tiles, two consumer warpgroups ping-ponging softmax and wgmma over two accumulator sets.
   - Register cap: check `setmaxnreg`. No spills (ptxas -v).

**Gates (all required):**
- ≥ 5 paired blocks with a shared A/A on the H200 dev box (label the box line H200 devbox). 5070 Ti relative runs are only labeled non-H200 smoke tests.
- No per-shape REAL LOSS.
- `compute-sanitizer` memcheck plus synccheck clean.
- ≥ 2000 graph replays with changing inputs (seqlens near 2048 ± 63, page tables permuted) and bit-for-tolerance checks.
- Nearby shapes: b2/4/8/24/48, q_len 2–7, window < 64 tiles, seqlen < window.
- Graph-capturable: no host sync, no dynamic cluster attributes outside capture.
- **Never n1 clusters with DSMEM.** No sparse/top-k.

**Success:** attention ≥ +5% vs hard4 on the judge-like harness (central model: +5.5%). **Stop** if SP-b1 alone does not show sd1 ≤ 4.6 and sv1 ≤ 6.6 after the first 5-block run: that is the conservative line, and below it the whole design tops out at about +3%.

**Report:** per-shape µs, the merge-phase stamp (pre-push → leader store), and `cudaOccupancyMaxActiveClusters` for each plan.
