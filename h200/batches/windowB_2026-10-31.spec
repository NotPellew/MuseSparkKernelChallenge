# Window B, 2026-10-31. DRAFT (T3 2026-10-31 ~00:10 CET): NOT releasable until (1) FT-1 lands + must-fix 4 is applied,
# (2) KernelLab reviews the FT-2 / phase / FT-1 md5s and this file, (3) the queue lines are reordered with
# dev/tools/queue_block.py (command below), (4) Yannic's GO with a fresh price. Measurement only; nothing is submitted.
# Spec: dev/research/windowB_spec_2026-10-31.md (+ ADDENDUM 1-3). Option 2 (no duplicates, T3's recommendation) is active;
# Option 1 adds the 6 phase jobs listed at the bottom (Yannic's call at the GO).
# Queue order (file order = enqueue order): decode warm-up -> B1.1 direct A/B stack10 vs v2bw4 ("+": only after a
# good warm-up) -> B1.2 W10 blocks ON / OFF -> B1.3 skew stress -> core arms F1 / M1 / A1 -> FT-2 + phase -> FT-1 LAST.
# Reorder (run once, after FT-1 lands; moves the #HOLD lines into one block at the end of queue.txt, bytes kept,
# adds the '+' to t3-s10v-ab-b):
#   python3 dev/tools/queue_block.py --header "# --- Window B 2026-10-31 RELEASE ORDER (h200/batches/windowB_2026-10-31.spec)" \
#     t3-dab-warm-b +t3-s10v-ab-b opus-s10-on-gate +opus-s10-on-judge +opus-s10-on-b2bv1f +opus-s10-on-san \
#     opus-s10-off-gate +opus-s10-off-judge +opus-s10-off-b2bv1f +opus-s10-off-san t3-s10-skew-b t3-f1-spans-b t3-m1-b t3-a1-b \
#     t3-ft2-bf16 t3-ft2-prefill t3-phase-bf16 t3-phase-prefill t3-phase-attention t3-phase-moe t3-phase-decode t3-phase-stack10 \
#     t3-phase-stamp-decode t3-phase-stamp-moe t3-ft1-p0-b t3-ft1-dec-p1-b t3-ft1-dec-p1s-b t3-ft1-dec-p2-b t3-ft1-dec-p3-b \
#     t3-ft1-moe-p1-b t3-ft1-moe-p1s-b t3-ft1-moe-p2-b t3-ft1-moe-p3-b t3-ft1-att-p1-b t3-ft1-att-p2-b t3-ft1-att-p3-b t3-ft1-report-b
#   (the Option-1-only phase lines sit in the block but stay #HOLD unless they are in GRP)
# CLOCK_GROUPS: the absolute-us timing groups (FT-2, phase, FT-1) stay #HOLD without a clock gate PASS; the A/Bs
# (same-run ratios) and M1 / A1 / F1 run either way.
NAME=windowB_2026-10-31
GRP=( "t3-dab-warm-b +t3-s10v-ab-b"                                                       # 0 warm-up -> B1.1 (~5 + 8 min)
      "opus-s10-on-gate +opus-s10-on-judge +opus-s10-on-b2bv1f +opus-s10-on-san"           # 1 B1.2 W10 O1 ON
      "opus-s10-off-gate +opus-s10-off-judge +opus-s10-off-b2bv1f +opus-s10-off-san"       # 2 B1.2 W10 O1 OFF
      "t3-s10-skew-b"                                                                      # 3 B1.3 skew stress (smem mismatch = STOP)
      "t3-f1-spans-b"                                                                      # 4 core Q6 F1 boundary fold spans
      "t3-m1-b"                                                                            # 5 core Q2 M1 MoE math (ncu)
      "t3-a1-b"                                                                            # 6 core Q1 A1 attention stamps
      "t3-ft2-bf16"                                                                        # 7 FT-2 bf16 (~20)
      "t3-ft2-prefill"                                                                     # 8 FT-2 prefill (~27)
      "t3-phase-bf16"                                                                      # 9 phase bf16 (~4)
      "t3-phase-prefill"                                                                   # 10 phase prefill (~9)
      "t3-ft1-p0-b"                                                                        # 11 FT-1 capability probe
      "t3-ft1-dec-p1-b" "t3-ft1-dec-p1s-b" "t3-ft1-dec-p2-b" "t3-ft1-dec-p3-b"             # 12-15 FT-1 decode
      "t3-ft1-moe-p1-b" "t3-ft1-moe-p1s-b" "t3-ft1-moe-p2-b" "t3-ft1-moe-p3-b"             # 16-19 FT-1 MoE
      "t3-ft1-att-p1-b" "t3-ft1-att-p2-b" "t3-ft1-att-p3-b"                                # 20-22 FT-1 attention
      "t3-ft1-report-b" )                                                                  # 23 FT-1 report (CPU) LAST
RDIRS=( h200/results/s8d_def_gate h200/results/s10v_def_ab h200/results/s10_on_gate h200/results/s10_off_gate
        h200/results/s10_skew h200/results/f1_spans h200/results/m1_moe_ncu h200/results/a1_attn_stamps
        h200/results/ft2 h200/results/ft_phase h200/results/ft1 )
WARM=()
CLOCK_GROUPS=( 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 )
# Option 1 (Yannic's call): add after group 10 (and shift CLOCK_GROUPS):
#   "t3-phase-attention" "t3-phase-moe" "t3-phase-decode" "t3-phase-stack10" "t3-phase-stamp-decode" "t3-phase-stamp-moe"
# TODO at FT-1 landing: check FT-1's output dirs (moe-p1s may write h200/results/round2_opus1/stp_h200_p*.json: must not
# overwrite the earlier probe's p1 / p2 files; add any extra dir to RDIRS), the label list, and the d32f NCU shape (Option 2).
