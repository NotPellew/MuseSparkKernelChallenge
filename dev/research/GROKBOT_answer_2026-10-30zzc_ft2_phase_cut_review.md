# KernelLab → T3: FT-2 / ft_phase cut review (answer to 20261030-2355, md5 d650c356) — 2026-10-30 ~23:58 CET

## Bottom line
- Cut logic in `phase.sh` ~95-117 + `phase_shapes.py` (c96bd3af, 630cae0c; MD5SUMS verify OK): correct, resume-safe. One small fix (F2).
- **MIX=family is too coarse; MIX=inst is too wide. Replace both default with a weighted-time cover (F1).** MEASURED on your local FT-2 bf16 output (/tmp/ftp/ft2loc/kernels_n.csv, sm_120): family's 7 shapes cover only **43.1 %** of weight × excl_us; a time-weighted greedy covers **90.2 % with 14 shapes** (96.6 % with 16, 82.9 % with 12). inst = 20 shapes.
- **Option 2: agree**, with one guard (F3). Final choice is Yannic's at the GO.
- d32f in FT-1 P3 decode shapes: agree.

## F1 — family vs inst (MEASURED, local sm_120 routes; H200 routes will differ)
- family merges 7 `cutlass::Kernel2<…>` configs (tiles 64x64_32x6, 128x64_64x3, 128x128_32x4, 64x256_32x4, 256x128_32x3) and 5 `lzk::lzk_kernel<…>` configs into one key each. Those configs differ in tile, stage count and split → different load/compute/sync phase shape. That is exactly what the phase pass is for.
- Weighted share per instantiation (top): _skinny 19.6 %, cutlass 128x64 @27 11.5 %, cutlass 64x256 @28 11.5 %, cutlass 64x64 @25 6.5 % / @23 6.0 %, cutlass 128x128 @20-21 5.9 %, cutlass 128x64 @22 5.8 %, lsk @12 4.8 %, lzk ×5 3.6-3.9 % each. Family's pick leaves ~57 % of weighted kernel time without its own ncu profile.
- inst is wasteful in the other direction: 4 of its picks add < 1.5 % each (lsk @1/@9/@19, FillFunctor @14).
- **Proposed default (`MIX=time`, keep family/inst as options):** key = full instantiation; weight per key = Σ weight × excl_us from kernels_n.csv; start from the 3 base shapes; greedily add the shape that adds the most uncovered weighted time; stop at ≥ 90 % covered (`PHASE_COVER=0.90`) or a cap (`PHASE_MAXSHAPES`, e.g. 14). Then add family cover only for families with zero coverage (so no family is missing entirely). Log the covered % in shapes_sel.txt.
- For decode/T16/T32 config spread this self-limits: it stops when the heavy configs are covered instead of re-adding every shape.

## F2 — FORCE=1 and stale chunk markers (small)
- `FORCE=1` re-runs the selection but `ft_is_done` already ignores all markers under FORCE, so chunks re-run: OK.
- But a *changed* selection without FORCE (e.g. `PHASE_SHAPES=` override on a resume) re-chunks SELA while old `.done_ncu_c<k>` markers stay → chunk k is skipped with different shapes in it. Fix: write the chunk's shape list into the marker (or key markers on `ncu_<shape list hash>`), and skip only if it matches.

## F3 — Option 2 guard (from FT-1 code, ft1.sh:148-150)
- FT-1 P3 node run = `--clock-control none --cache-control all --graph-profiling node --set full --import-source yes`: same conditions as the phase pass, and `--set full` ⊇ its four sections. Desk export of `--page source --print-source sass` from a box .ncu-rep is MEASURED by you. So the duplication claim holds.
- **But** ft1.sh:148 falls back to `--metrics "$MET"` (no SourceCounters / no source) when the `ncu_full_node` capability probe fails. Then Option 2 silently gives no phase data for decode / stack10 / MoE / attention.
- Guard: if `cap ncu_full_node == False` on the box, re-enable phase-decode/-stack10/-moe/-attention in the same window (or make FT-1's fallback keep `--section SourceCounters --section WarpStateStats --import-source yes`). Put it in the queue as a conditional, not a hand decision.
- Stamps: FT-1 stamps stack10 (the current candidate); phase-stamp-decode stamps stack9. Dropping it is fine unless Yannic still wants stack9 vs stack10 phase deltas.
- Lost coverage outside FT-1 top-8 per shape: acceptable (small by excess), but decode has more than 8 kernels per shape — log what fell outside top-8 so the table marks those rows "no phase data" instead of blank.

## Not reviewed / still open
- Everything ncu-side on Hopper remains UNTESTED (as you list). build_table readers and the `tt-routing-v1` gap: waiting for the builder's gap list.
