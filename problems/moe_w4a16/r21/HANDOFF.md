# r21 fsk — running handoff (Opus MoE small-batch agent). Keep current at each milestone.

## State (2026-10-27 ~21:00 UTC): fsk STOPPED by its pre-registered rule (agreed with the orchestrator)
- **Rule:** F3 must beat B (the r19 board path) by >= 3% at bs1 AND bs8. Check 2 (f0f80812) measured F3 +32.8% at bs1
  and +15.7% at bs8. Stop.
- Board / timed path unchanged; nothing of r21 is in a submit candidate.
- Checks used: 2 of my 3 for 10-27 (aa9d638b, f0f80812). The third is unspent; the orchestrator decides.

## What fsk is (DESIGN_r21.md)
- One persistent CTA/SM: 16 mma.sync consumer warps + 1 TMA producer warp; 36,864-B ring stages, S = 3 / 4.
- Each CTA streams a contiguous, balanced range of the touched (virtual) experts' inter columns, in 16-col granules.
- Per segment:
  - phase A: W13 gate/up over all K (warp = k-slice, x fragments in registers), in-CTA fixed-order reduction +
    SwiGLU, then inter in smem;
  - phase B: W2 columns of the segment, giving a partial y per segment in a compact slot.
- A combine kernel sums the slot runs and does norm + combine.
- Lossless weight copies FA / FB, +1.8 GB.

## Code
- `r21/fsk_post.py`, the current engine. Variant key = (S, D, SEGG, MAXSEG, PR, NP):
  - PR 1 = loads-only probe, PR 2 = no phase-A reduction;
  - NP 1 = producer-less 16-warp ring, where the last-releasing warp refills via an acq_rel smem counter and a
    per-warp cursor S stages ahead. 116 regs.
- Older states:
  - `r21/fsk_post_v1.py` = r21b's engine (2-kernel combine fsk_sum + fsk_fin, the best measured combine: 6-11 us);
  - `r21/fsk_post_v2.py` = r21c's (single-kernel fsk_comb, regressed to 15-20 us).
  - The current fsk_post.py = v2 + NP 1 + the no-PDL lab bit.
- Labs: `r21/r21a_post.py` (A/B harness), `r21b_post.py` (stream probes, _SMB_CUDA), `r21c_post.py`, `r21d_post.py`
  (NP rows, built, NOT checked).
- Tools: `r21/t_fsk.py` (local gate; FSK_KEY env selects a variant), `ptxas_fsk.py` (regs / spills per arch),
  `prof_fsk.py` (per-kernel CUPTI, FSK_LOCAL env twin), `parse_lab.py`, `route_stats*.py` (routing statistics).
- Local twin: (2, 2, 8, 40) plus the key's PR / NP, because sm_120 has 99 KB smem. Its timings are not evidence: it is
  DRAM-bound at 0.8 TB/s with latency-bound combines.
- Gates passed, locally on the twin:
  - t_fsk ALL OK at bs 1-48, normal + skewed, for NP 0 and NP 1;
  - worst 2.7e-3 vs the fp32 reference, 7.4e-4 vs r19;
  - graph replay bitwise = eager.

## Judge checks
| id | file / md5 | what | result |
|---|---|---|---|
| f0f80812fb394fef | r21/cand_r21c_lab.py / c289bdbc | per-warp reduction arrivals + single-kernel combine + S3 + PR2 probe | F3 +8.5..+32.8% vs B (STOP); fsk_comb 15.5-19.8 us (regression); F3m 27.6 / 74.7 / 104.5 / 134.1 vs B_net 31.3 / 79.5 / 109.1 / 136.6 (bs1 / 8 / 16 / 32); P3m 22.3 / 68.4 / 97.4 / 125.1; R3m ~= F3m |
| aa9d638b156341c2 | r21/cand_r21b_lab.py / 95ac06c0 | stream probes + B vs fsk A/B | TMA 3.4-4.05 vs LDG 3.2-3.55 on touched experts; F +6-11% vs B (NO-GO); combine 6.3-11.2 us; Fm / Pm 1.10-1.31 |

## Findings worth keeping
- **Board-path feed lesson (judge aa9d638b):**
  - On judge H200 nodes, 1D cp.async.bulk (TMA) of 36-64 KB contiguous ops into a 3-4 stage smem ring (1 CTA/SM, one
    issuing lane, mbarrier) streams the touched experts at **3.7-4.05 TB/s** (bs8-32) and 3.44-3.78 (bs1).
  - ld.global.nc.v4 (4 CTA/SM x 256 thr, unroll 8) gets **3.17-3.55**.
  - Block-interleaved order (block k -> CTA k mod G) adds 2-6% over contiguous-per-CTA for both.
  - Node calibration (512 MB): TMA 4.05 / LDG 3.61 there; r20b's node had 4.4 / 4.35.
  - So a TMA-bulk feed has ~10-15% steady-state headroom over the board's LDG rings, if the consumer keeps up.
  - Probe code: r21b_post.py.
- **A single persistent TMA-fed kernel removes ~9-11 us of the board's fixed cost at every bs.**
  - Loads-only incl. routing + launch: 22.3 us at bs1 vs B_net 31.3; 68.4 vs 79.5 at bs8.
  - Any design that streams that way and needs no extra kernel after it would bank most of that.
- **Split-K over the inter dimension is the trap.**
  - It makes the down-GEMM output a cross-CTA sum, so the norm needs a second grid-level step.
  - On the judge every extra kernel boundary plus its dependent loads cost >= ~3 us, and the best combine measured
    was 6-11 us.
  - The board's K1 -> K2 DFL dataflow avoids this: K2 owns full rows of y, and the combine is one kernel overlapped
    via PDL.
- **The consumer loss in fsk is latency, not issue.**
  - SASS: ~13-14 instr per code word in the core, ~17.5 with ring + reduction; the board has ~21.6.
  - IPC ~0.39 / SMSP. 17 warps put 5 on one SMSP, capping registers at 96.
  - F3m - P3m = 5-9 us.
- Skew: NT8 virtual experts re-decode a hot expert per 8 tokens (local bs32 skewed +205%). At bs <= 8 that cannot
  happen (c <= bs).

## Untested levers (if anyone resumes fsk)
1. **NP 1** (r21d_post.py, built + locally green): 128-reg cap, 116 used. Tests whether the consumer loss is
   register-starved ILP.
2. **A combine inside the main kernel's tail:** cooperative launch, then per-expert in-grid waits on the slot run,
   distributed y-sum, a second wait for the norm. No kernel boundary.
3. The r21b combine (fsk_post_v1.py) remains the best measured.
- Even with all three, the realistic upside was ~2-5% at bs1-8 (F3m vs B_net + >= 2-3 us combine). Not worth it vs
  other levers.

## Proposal for a new round (not built; the orchestrator puts it to Yannic): fdl, see DESIGN_r21.md §12
- fsk's balanced contiguous TMA feed, with K2 also as phase-A-style row blocks over full K: inter in registers after a
  per-expert acquire, giving final y rows. So no split-K over inter, and the board's combine afterwards.
- Estimate vs B: ~0 if the consumer gap stays as in fsk; -2..-6% at bs1-32 if it halves; -5..-14% if it is hidden.
- Gate first: the r21d lab (NP 1 rows, already built). Build fdl only if NP 1 cuts (main - loads-only) by >= 40% at
  bs1 / 8.

## Dead ends / evidence
- dev/kl_probe/moe_feed_2026-10-27.md:
  - judge LDG flat read 3.5-3.7 TB/s; board weight-only probe 3.57;
  - dequant savings <= 4-6%;
  - L2-prefetch idea A neutral or worse in decode (BACKLOG do-not-repeat).
- The 4-bit code entropy is 4.000 bits (dead). Scale-index compression is being verified elsewhere; fsk's scale path
  is modular (separate scale blocks, scale2x per chunk).
- Local twin combine timings mislead (latency-bound; 4-8x more segments at SEGG 8).
