# Where the leaders' lead comes from (KernelLab 29q, 2026-10-29)

Question (Yannic): the leaders are far ahead; is there a lever we are missing?
Short answer: **there's no hidden layer-level lever.** If you take our decode layer and swap in the leaders'
*standalone component* speeds (bf16 / attention / MoE boards), you get the leaders' decode-layer score to within
±3% for six teams. For pjmullin3 the error is 0.5%. About **60% of the decode gap is the MoE**, ~18% is attention and ~20% is bf16.
The overall board ranks by decode_layer only, so prefill doesn't count.

Data: `okc leaderboard --json`, pulled 08:54 CET. `okc status --json` of our board jobs.
Scripts are in /tmp: gap29q.py and gap29q.json, plus the inline decompositions below. bf16 entropy is in the box script bf16_entropy.py.
Our recomputed speedups match the board exactly.

## 1. Per-problem table

"Leader implied" means our per-load times scaled uniformly by ours/leader (that's an assumption: leader per-shape
times are unknown). "Floor" is the TASK floor (4.8 TB/s / 989 TF). Ratios are time/floor, as a range over the loads.

| problem | leader (CET) | us (rank) | time gap | leader step / ours | ours / floor | leader-implied / floor | official cap | verdict |
|---|---|---|---|---|---|---|---|---|
| decode_layer (**drives overall**) | pjmullin3 2.4029 (10-28 10:54) | 2.1229 (84/904) | 13.2% | 9413.9 / 10655.6 us | 1.69-2.12 | 1.49-1.87 | 3.889 | gap = component gaps (sec. 2) |
| moe_w4a16 | dolanzhao 2.6888 (10-29 01:39) | 2.3226 (115/1033) | 15.8% | 5001.7 / 5790.4 us | 1.77-2.20 (official floor undercounts bytes ~1.33x) | 1.53-1.90 | 4.401 | **main lever**: stream efficiency |
| attention_decode | LeshengJin 3.0542 (10-28 23:26) | 2.5645 (105/985) | 19.1% | 1233.2 / 1468.6 us | sliding 3-68x (0.1 us floor), full 1.33-3.34 | — | 6.701 | sliding fixed-cost chain (29e) |
| bf16_proj | colinlikescode 1.6367 (10-26 02:03) | 1.5011 (212/1298) | 9.0% | 2951.5 / 3218.2 us | 1.14-1.59 | 1.04-1.46 | 2.002 | execution at m>=32, not bits |
| prefill_layer (not in overall) | zzz0906 2.0325 (10-29 01:01) | 1.8086 (39/604) | 12.4% | 190.60 / 214.21 ms | 1.57-2.29 per shape | 1.42-1.88 | 3.219 | not on the overall board |

No leader number needs a time below any floor. Every leader-implied load is still 1.04-1.9x above the official floor.

## 2. Key evidence: the decode gap decomposes into the component gaps

Model: for each decode_layer shape, our layer time × (Σ comp_i·r_i / Σ comp_i), where comp_i = our standalone
bf16 (sum of 5 projections) / attention (same layer type) / MoE time for that load, and r_i = our board score / team board score.

| team | bf16 / att / MoE board | predicted decode | actual decode | err | MoE-only | att-only | bf16-only |
|---|---|---|---|---|---|---|---|
| pjmullin3 | 1.5836 / 3.0316 / 2.6853 | 2.3920 | 2.4029 | -0.5% | 2.2943 | 2.1705 | 2.1571 |
| colinlikescode | 1.6367 / 2.9969 / 2.576 | 2.3592 | 2.3797 | -0.9% | 2.2450 | 2.1674 | 2.1779 |
| mpeng19 | 1.5687 / 2.7402 / 2.616 | 2.3182 | 2.3770 | -2.5% | 2.2633 | 2.1424 | 2.1511 |
| abhishekgahlot2 | 1.5641 / 2.8432 / 2.5055 | 2.2743 | 2.3477 | -3.1% | 2.2122 | 2.1529 | 2.1493 |
| zzz0906 | 1.5893 / 3.0077 / 2.5899 | 2.3456 | 2.3215 | +1.0% | 2.2514 | 2.1684 | 2.1594 |
| vjeux (public) | 1.5014 / 2.6104 / 2.3267 | 2.1304 | 2.1019 | +1.4% | 2.1249 | 2.1282 | 2.1230 |
| us | 1.5011 / 2.5645 / 2.3226 | (2.1228) | 2.1229 | — | | | |

What this means:
- The leaders don't get extra speed from layer-level tricks (megakernel, graph tricks, cross-kernel overlap) beyond what their components show:
  the residual is ≤ ±3%, and it's -0.5% for #1. That fits our own D-MEGA (+2.0 us slower) and the closed
  fill-the-HBM-idle family (D-PFA, D-RF-PF1/PF2/PP).
- For pjmullin3, MoE alone is worth +8.1% decode (2.1228 → 2.2943), attention +2.2% and bf16 +1.6%.
- MoE is 35-70% of our standalone component time per decode shape. It's 63-70% on the d16/d32/v16/v32 sliding shapes.
- Our MoE (2.3226) and attention (2.5645) are at the public vjeux level (2.3267 / 2.6104). The top-10 decode teams all have
  MoE ≥ 2.50 and attention ≥ 2.74.

## 3. Hidden-lever checklist

| lever | verdict | numbers |
|---|---|---|
| (a) entropy coding of bf16 weights (DFloat11-like) | legal ("compress losslessly"), **not the leader's lever** | Exact fp64 entropy of N(0,1/K) rounded to bf16 = **10.464 bits**: exponent 2.54 + sign/mantissa 7.92, the same for K=1024/4096/8192, matching the measured 10.46. A 3-bit exponent window holds 97.5-98.8%, so an 11-bit code has 1.2-2.5% escapes. Model with our current kernels, only the c12 shapes re-bitted, decode free: bf16 1.5009 → 1.537 (11 bit) → 1.5575 (10.46 bit). That's ≤ +3.8%, less than the 9% gap. An ideal 12-bit stream at 4.45 TB/s + 1.5 us/call already models **1.824** (1.719 at 2.0 us) > leader 1.6367, so the leader doesn't need sub-12 bits. |
| (b) megakernel | ruled out as the leader's edge | decomposition residual -0.5% for #1; D-MEGA measured +2.0 us |
| (c) L2 residency | ruled out | judge cold-flushes L2 before every timed replay (TASK); in-call prefetch family closed (D-RF-PP etc.) |
| (d) CUDA-graph tricks | ruled out as the leader's edge | same residual argument |
| (e) FP8 Q, split-KV | FP8 Q is legal ("queries may be rounded to FP8 E4M3"); part of the attention gap | attention is only ~18% of the decode gap (+2.2% for pjmullin3) |
| (f) prefill precision | FP8 GEMMs are illegal (BF16 where SGLang keeps BF16; weights stay at their precision) | prefill isn't on the overall board anyway |
| (g) public writeups | none from the top-10 | public: vjeux (decode 2.1019, rank 108; our base), bigboateng (1.7352). bigboateng lists "L2 prefetch of constant weights before the dependency wait", which is our closed D-PFA family. |

## 4. Top hypotheses (ranked by decode impact)

### H1: MoE expert-stream efficiency at bs16-256 (worth up to ~+8% decode)
- Evidence: MoE is ~60% of the decode gap. Our MoE / official floor is 1.77-1.84 at d16..v16. Dividing by the ~1.33x real-byte undercount
  and rescaling to the 4.45 TB/s practical ceiling gives ~1.23-1.28x of a pure stream. A uniform leader would sit at ~1.06-1.10x.
  The D-RF-MOE phase stamps (vjeux base) show the phases streaming at **3.6-3.8 TB/s**, plus routing tables 1.8-2.8 us, a gather of 2-4.6 us,
  a combine of 4-6.5 us at T ≥ 128 and a phase-A spread of 11-16 us at T ≥ 128. Lifting 3.7 → ~4.3 TB/s is −14% stream time, which is about the
  MoE gap (−13.6% time to dolanzhao).
- Our weakest MoE loads relative to SGLang are d32 1.625x and d16 1.951x, and they feed the decode d32-sliding outlier
  (1.645x vs 1.96-2.35x elsewhere). Fixing d32 sliding alone to 2.09x would lift that load 1.8226 → 2.0914, which is **+2.3% decode**.
- Cheap test: CPU, from existing stamps/profiles: per T, (expert bytes actually read) / (sum of phase-A..combine
  time) → effective TB/s, plus the idle time between phases. If the in-phase stream is ≥ 4.2 TB/s, the gap is phase overhead (gather/combine/
  spread), not bandwidth. Then one H200 loads-only probe (same tiles, same order, no math) gives the reachable stream.
  Unknown: the real per-T expert byte counts on the judge's routing. Read them from the routing tables; don't guess.

### H2: lossless E4M3 scale compression in the MoE (worth ≤ ~6% MoE bytes, ~+2-3% decode)
- Evidence: the NVFP4 codes are 4.000 bits (incompressible). Scales are 11.11% of the bytes with entropy 3.714 bits, so a 4-bit code saves 5.56% of
  the stream, a 5-bit code 4.17%, and the entropy floor is 5.95%. It's legal (lossless). It could be ~40% of the MoE gap, and only matters where the
  stream is the limiter (bs16+). KB row M10 is DISPUTED.
- Cheap test: CPU. Check that a 16-entry per-matrix scale table round-trips exactly on generator weights for every seed range
  (and count the escapes). Then rerun the H1 loads-only probe with 4.44% fewer bytes. Do this only after H1 shows the stream is the limiter.

### H3: attention sliding fixed cost + bf16 at m ≥ 32 (together ~+3.8% decode for pjmullin3)
- Attention: the sliding shapes run at 3-68x their 0.1-3.7 us floors, so they're latency chains (29e: ~4.7 us + MB/3.2 TB/s).
  Getting them to ~3.5 us gives ≈3.08x, which is the leader's score.
- bf16: by load, ours / ideal-12-bit (R 1.5 us) is d1 0.885, d16 0.88, **d32 0.765**, v1 0.85, **v16 0.668 (m=128 not 12-bit)**, v32 0.915.
  In the layer, cz is only used at small T, so v16/v32 projections stream raw bf16.
- Cheap test: CPU, from the bf16_desk_check rows. Model the decode loads with the v16/v32 projections at 12-bit
  (−25% of their bytes) to bound the in-layer gain before any kernel work.

## 5. Ranking
- By gap: attention 19.1% > MoE 15.8% > decode 13.2% > prefill 12.4% > bf16 9.0%.
- By overall-board impact (decode-weighted): **MoE >> bf16 ≈ attention**. Prefill = 0.
- Plausibility that one lever explains it: MoE stream efficiency (H1) high, scale coding (H2) medium, bf16 sub-12-bit entropy coding low
  (the ideal 12-bit ceiling is already above the leader).

Unknowns: leader per-shape times (all leader-implied numbers assume uniform scaling), the leaders' methods (none published),
and the real per-T MoE byte counts.
