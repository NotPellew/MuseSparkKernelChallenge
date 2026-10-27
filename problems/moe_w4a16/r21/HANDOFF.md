# r21 fsk — running handoff (Opus MoE small-batch agent). Keep current at each milestone.

## State (2026-10-27 ~22:00 UTC)
- **Design:** problems/moe_w4a16/DESIGN_r21.md. fsk = fused split-K column-strip engine for bs <= 64:
  - one persistent CTA per SM: 16 mma.sync consumer warps + 1 TMA producer warp, 36,864-B ring stages, S = 4;
  - each CTA streams one contiguous, balanced range of the touched (virtual) experts' inter columns (16-col granules);
  - phase A: W13 gate/up over all K (warp = k-slice, x fragments in registers), fixed-order in-CTA reduction + SwiGLU
    into smem inter;
  - phase B: W2 columns of the segment -> partial y into a compact slot;
  - fsk_sum (PDL): per (v, 32 cols) sums v's slot run, z = y (1 + w), sum z^2 per 32 cols;
  - fsk_fin (PDL): norm + weighted combine;
  - deterministic, with no cross-CTA dependency in the main kernel.
- **Code:**
  - `r21/fsk_post.py`: engine + host glue, appended to r20/cand_r20_fc.py.
  - `r21/cand_r21_dev.py`: r20_fc + fsk_post, FSK_TABLE empty.
  - `r21/t_fsk.py`: local gate.
  - `r21/ptxas_fsk.py`: regs / spills per arch.
  - `r21/prof_fsk.py`: per-kernel CUPTI.
  - `r21/r21a_post.py` + `r21/r21b_post.py`: labs.
- **Variant key** = (S, D, SEGG, MAXSEG, PR). The judge uses (4, 4, 64, 4, 0). The local twin (sm_120, 99 KB smem) =
  (2, 2, 8, 40, PR): same code, smaller constants.
- **Registers:** sm_90 fsk_main 96 regs. 17 warps put 5 warps on one SMSP, which caps the RF at 96 per thread. Small
  spill reloads at the loop heads only.

## Gates passed (local)
- t_fsk ALL OK:
  - bs 1, 2, 3, 4, 5, 8, 11, 12, 16, 22, 24, 32, 33, 40, 48, normal + skewed x 3 seeds;
  - worst 2.7e-3 vs the fp32 reference (bound 1.5e-2), 7.4e-4 vs r19;
  - graph replay bitwise = eager at bs 1-33 with fresh inputs.

## Judge checks
| id | file / md5 | what | result |
|---|---|---|---|
| aa9d638b156341c2 | r21/cand_r21b_lab.py / 95ac06c0 | stream probes + B vs fsk A/B (check 1 of 3 today) | TMA 3.4-4.05 vs LDG 3.2-3.55 on touched experts; F +6-11% vs B at bs1-32 (NO-GO by rule); combine 6-11 us, consumer Fm/Pm 1.10-1.12 (1.31 at bs1); Pm 9-11 us below B_net everywhere. Full table in NOTES. |

## Decisions / rules
- Go / no-go (NOTES r21 hypotheses H1-H5):
  - continue fsk (NT16, combine, freeze) only if F beats B by >= 5% at bs1 or bs8, or if a TMA probe on the touched
    experts reaches >= 3.9 TB/s at bs16 / 32 (H1) and Fm <= 1.10 Pm (H4);
  - if no TMA probe beats ~3.6, fsk's bs >= 16 case rests on structure alone: focus on bs1-8.
- Skew is fsk's known weakness: NT8 virtual experts re-decode a hot expert per 8 tokens (local bs32s +205%). Before any
  bucket goes to fsk:
  - NT16 needs >= 128 regs, i.e. 16 warps. Plan: drop the producer warp; the warp completing a stage's empty phase
    (arrive + test_wait on the returned state) issues the refill;
  - plus a skewed-routing self-test / lab row per bucket.

## Dead ends / evidence
- dev/kl_probe/moe_feed_2026-10-27.md:
  - judge LDG flat read of the touched experts 3.5-3.7 TB/s; board weight-only probe 3.57;
  - dequant savings <= 4-6%;
  - L2-prefetch idea A was neutral or worse in decode (BACKLOG do-not-repeat); only the narrow per-CTA next-task
    form at bs1-4, low priority.
- r20b (judge): contiguous 512 MB read = 4.3-4.4 TB/s, LDG and TMA alike.
- 4-bit code entropy coding is dead (4.000 bits). The scale-index compression idea is being verified by others; fsk
  keeps its scale path separate (scale2x per chunk, separate scale blocks) so it can be swapped in.

## Next steps
1. Read aa9d638b: [smb] rows → H1 / H2, FULL / MAIN rows → H3-H5. Fill the table above and the NOTES r21 section.
2. Then branch on the rule above.
