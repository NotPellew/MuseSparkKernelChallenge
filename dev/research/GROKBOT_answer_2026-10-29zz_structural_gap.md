# GROKBOT 29zz: where the leaders must differ structurally (Yannic "Go study", 20:50 CET)

Desk + existing data only. No box, no okc check/submit, no GPU runs. Labels: MEASURED (repo file / judge record), DERIVED (arithmetic shown), ESTIMATE, MISSING.
Scripts: `dev/research/structural_gap_2026-10-29/resid.py` (component -> layer residual per team), `sc.py` (µs -> score, exact load geomean on our judge records `/tmp/gap29q.json`).

## 0. Answer in five lines
1. **Per-shape leader times are MISSING.** The board (and `okc status` for other teams' jobs: "no such job") gives only aggregates, so every "leader µs" below assumes the leader is uniformly faster than us across shapes (DERIVED, crude).
2. **New: the decode lead is not just components for several top teams.** Predicting each team's decode score from its own bf16/attention/MoE board scores (our shape mix, uniform ratios) leaves mpeng19 (#1) **+4.3 %** above prediction, Aspect5 +6.2 %, PierreNowak +7.8 %, tonybolivar +13.9 % (components submitted the same morning as its decode), bomboclatdaru +8.1 % (decode submitted *before* its components). The strong-component teams (pjmullin3 +0.5 %, colinlikescode +0.9 %, zzz0906 −1.0 %, olety −2.5 %) sit at ~0. 29q's "decode = components ±3 %" held for the top 6 of that pull, not for today's #1. Confound: a team whose standalone kernels carry fixed costs that PDL hides in-layer also shows a positive residual. So this is evidence of layer-level structure, not proof.
3. **MoE: leader-implied savings ≈ our own measured overhead over a pure stream.** M-FEED-PROBE (KB moe_w4a16) V1−V3 = 7.1 / 9.6 / 9.9 / 22.1 / 24.7 / 36–38 µs (bs 1/8/16/32/128/256); leader-uniform savings = 3.4 / 9.0 / 13.2 / 17.3 / 24.4 / 30.0 µs. The leader runs at about the speed of our unit stream with the phase structure, exposed math and final combine taken out. That is a structural difference (scheduling/dataflow), not a tuning one.
4. **Best structural bet: MoE dataflow schedule ("expert-lag" pipeline), with no-split ≤256-token jobs and a lagged final.** ESTIMATE MoE +0.8 % (lo) … +5.2 % (hi), decode +0.4 … +2.9 %. Its first gate costs 0 GPU-h (a CPU replay on stamps that already exist).
5. Attention (sliding latency chain) and the glue are mostly closed by our own measurements (A-SP-*, D-RF-PDLKV, D-RF-GLUE, D-B2FOLD, D-MEGA*). §4 lists what stays open.

## 1. Floors vs ours vs leader (weighted µs per step; floors = official max(bytes/4.8 TB/s, flops/989 TF))
"Leader-uniform" = ours × our_score / leader_score (ESTIMATE, uniform assumption). Gap = ours − leader-uniform.

| part (load) | ours | official floor | realistic floor (note) | leader-uniform | gap |
|---|---|---|---|---|---|
| bf16 d1 / v32 | 2194.8 / 5111.9 | 1791.8 / 3211.6 | not re-analysed here | 2013.0 / 4688.4 | 182 / 424 |
| attention d1 / d32 | 411.3 / 3162.0 | 73.4 / 2174.2 | sliding b1 ≈ 3–3.5 µs per shape: launch 0.66 + 2–3 dependent DRAM trips (ESTIMATE) | 345.4 / 2655.0 | 66 / 507 |
| MoE bs1 / bs16 / bs32 / bs256 (per shape) | 25.08 / 96.59 / 126.9 / 220.61 | 11.4 / 52.5 / 70.8 / 108.9 | true bytes @4.45 TB/s: 16.3 / 76.7 / 102.9 / 157.7 (29e; the official floor undercounts ~1.33x) | 21.7 / 83.4 / 109.6 / 190.6 | 3.4 / 13.2 / 17.3 / 30.0 |
| decode d1 sliding / full (per shape) | 73.15 / 81.21 | 40.0 / 44.2 | Σ lone-kernel floors 50.5 / 55.6 (idle_budget_sonnet, MEASURED curve) | 64.2 / 71.3 | 8.9 / 9.9 |
| decode v32 sliding / full | 328.3 / 496.22 | 143.8 / 267.2 | 217.1 / 355.0 | 288.3 / 435.7 | 40 / 60 |
| prefill turn1 sliding / full | 589.02 / 916.57 | 257.0 / 496.7 | — | 524.1 / 815.6 (vs zzz0906 2.0325) | 65 / 101 |

Live boards (~20:50 CET): bf16 1.5011 vs 1.6367 (9.0 % time), attention 2.5645 vs 3.0542 (19.1 %), MoE 2.3226 vs 2.6888 (15.8 %), decode 2.1229 vs 2.4178 (13.9 %), prefill 1.8086 vs 2.0325 (12.4 %).
Validation: applying the leader-uniform MoE savings through `sc.py` gives 2.6884 against the leader's 2.6888.

## 2. Ranked: gaps too big for tuning
1. **MoE (≈60 % of the decode gap, 29q).** Leader-uniform needs 9–30 µs per shape at bs ≥ 8. Our measured overhead over a pure stream of our own units (V1−V3) is the same size at every bs (§0.3). Decomposition (M-FEED-PROBE, MEASURED µs, bs 1/8/16/32/128/256): structure (waits) 5.7 / 7.6 / 8.8 / 10.2 / 12.6 / 18.5, math 0.8 / 1.2 / 0 / 7.7 / 7.8 / 10.4, final 0.5 / 0.8 / 1.1 / 4.3 / 4.2 / 8.5. c1b per-CTA stamps (round2_opus1, MEASURED): median own-A-done → first-B start = **1.02 / 2.82 / 2.82 µs** at bs1/8/16 on every CTA, plus in-A waits wwA 0.93 / 1.73 / 5.3 µs.
2. **Decode-layer level (glue/handoffs):** the residual in §0.2, plus our own tier-1 upper bound of +9.3 % (idle_budget_sonnet). Every fusion we built lost. Open, but no new design beats our measured handoff costs on paper (see §4).
3. **Attention sliding b1/v1:** 5.18 / 6.77 µs against a ~3–3.5 µs latency floor (ESTIMATE). The structural options are closed (A-SP lane killed; D-RF-PDLKV REAL LOSS 1.0083/1.0061). KB item 7 (single-tile compute chain, 0.3–0.5 µs/shape) is the only open item and it is tuning.
4. bf16 m ≥ 128 (v16/v32 at 1.5–1.6x floor): a 4–9 % gap; not re-analysed in this study. Lower priority.

## 3. MoE structural designs (what the leader can be doing that we don't)
Today (c1b): A (W13+SiLU) for all experts, then B (W2) behind a per-expert global A-done flag; A ranges are contiguous per CTA, so every expert's A finishes at about the end of phase A (M-CHUNK row: "every K slice is ready only at its owners' phase-A end"). B waits on every CTA; then the final runs.

**D1, expert-lag software pipeline (new; not in the KB).** Order each CTA's unit list as A(e1) | A(e2)+B(e1) | A(e3)+B(e2) | … | B(e_last). Expert k's A is spread over all CTAs and done early, so B(e_k) is ready when a CTA reaches it. Only B(e_last) still waits (≈ the A skew, 0.5–1 µs). Same kernel, same flags; the change is the device-side unit-table order. This differs from M-CHUNK (k-slices, contiguous A), M-MEGA-B-SINGLEOWNER (dynamic claiming) and RR (re-read reorder).
- Prior art: no public kernel has this cross-GEMM lag. SGLang and CUTLASS run W13 and W2 as separate grouped GEMMs (the kernel boundary is the barrier). CUTLASS/DeepGEMM persistent tile schedulers order tiles statically for overlap, the same mechanism applied within one GEMM.
- Legality: OK. The routing-dependent schedule is built on device (as today), with no host branch and no sync.
- ESTIMATE saving: 30–90 % of the measured bubble = 0.3–0.9 (bs1), 0.8–2.5 (bs8/16), bs32+ assumed the same (WGS stream-K stamps MISSING).
**D2, no-split jobs up to 256 tokens per expert at bs128/256.** Each expert with >64 tokens is split into jobs that each re-stream it: 7.41 µs per extra read (M-SPLIT-REREAD, KB moe_w4a16). Our wsk already uses register-A wgmma (KB moe_w4a16: wsk Fh is RS wgmma), as Machete does: "we can avoid restoring them into shared memory by computing Y^T = W^T * X^T … allowing them to be sourced directly from registers" (https://developers.redhat.com/articles/2024/10/14/introducing-machete-mixed-input-gemm-kernel). So N up to 256 tokens per weight pass is the natural extension (m64nNk16, N ≤ 256). The judge-mean count of extra reads is MISSING. ESTIMATE 0–7.4 µs at bs256, 0 at bs128.
**D3, lagged final.** Combine expert k's (t,e) rows when B(e_k) completes, so the final overlaps the remaining stream. That removes part of final = 4.3–8.5 µs at bs ≥ 32. ESTIMATE 0–60 % of it. Risk: M-FZ / M-ZGC (last-arriver combines) lost as built. D3 must use the lag, not a last-arriver.
**R3 (rejected again):** split-K over inter (fsk). Its loads-only path was 9–11 µs faster, but the cross-CTA y reduction costs +6.6–12.3 µs in the consumer plus 6.3–19.8 µs for the combine (M-FSK).

µs → score (`sc.py`, exact load geomean, our judge records; ESTIMATES):

| design | MoE | decode (same µs in-layer) |
|---|---|---|
| D1 lo | +0.79 % | +0.42 % |
| D1 hi | +2.47 % | +1.33 % |
| D1+D2 hi | +3.06 % | +1.67 % |
| D1+D2+D3 hi | +5.23 % | +2.88 % |
| 60 % of all V1−V3 overhead | +11.4 % | +5.8 % |
| leader-uniform | +15.75 % | +8.46 % |

## 4. Decode-layer structure: what stays open
- Residual table: run `resid.py` (top 55 decode teams). Teams with fresh components and a big residual (tonybolivar, PierreNowak, Aspect5, mpeng19) are the ones whose layer is better than their parts.
- Our measured lower bounds already limit layer designs: in-kernel flag handoff 0.768 vs PDL edge 0.512 µs (R2); one-CTA finish ≥ 3.7 µs at T=1 (D-B2FOLD); co-resident early-trigger CTAs slow qkv 0.2–1.3 µs (D-RF-PDLKV).
- A layer-level win must therefore come from removing kernels without adding a handoff. The one family with no measured loss is **MoE-internal** (D1–D3), which is also the in-layer K7 tier-2 term (8.0 µs at d1s, up to 78 µs tier-2 total at v32f with attention).
- A leader writeup is MISSING (29e: no top-10 writeups). Per-shape leader data is MISSING.

## 5. Best bet per GPU-hour
**D1 (expert-lag schedule).**
- Gate 0, 0 GPU-h: a CPU replay. Feed the per-CTA A/B unit costs from the existing c1b stamps (`h200/results/round2_opus1/stp_cta_h200_p{1,2}.npz`; the template is dev/research/megakernel/opus_singleowner_sim.py) through both orders. GO if the bs8/16 B-end moves ≥ 1.5 µs earlier.
- Gate 1, ~0.5 GPU-h (ESTIMATE): one box A/B on c1b with the reordered unit table. Needs Yannic's GO and the KernelLab job-list review.
- Expected value: +0.8–2.5 % MoE / +0.4–1.3 % decode for ≤ 1 GPU-h.
- D2 needs its judge-mean extra-read count first (0 GPU-h, CPU, from judge seeds). D3 only after D1 lands.
- Local 5070 Ti: not used. These are schedule effects, and sm_120 timings would not transfer.
