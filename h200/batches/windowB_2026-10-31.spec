# Window B, 2026-10-31. DRAFT (T3 2026-10-31 ~00:15 CET): NOT releasable until (1) FT-1 lands + must-fix 4 + d32f are applied (DONE),
# (2) KernelLab reviews the FT-2 / phase / FT-1 md5s and this file, (3) the queue lines are reordered with
# dev/tools/queue_block.py (command below), (4) Yannic's GO with a fresh price. Measurement only; nothing is submitted.
# Spec: dev/research/windowB_spec_2026-10-31.md (+ ADDENDUM 1-4). OPTION 2 (Yannic t265u, 2026-10-30 23:56 CET): the phase pass
# runs for bf16 + prefill; decode / stack10 / MoE / attention get their phase split at the desk from FT-1's P3 reports, GUARDED:
# t3-phase-attention / -moe / -decode / -stack10 carry PHASE_GUARD_FT1=1 and run only when FT-1 p0 says its P3 has no
# source-level ncu (KernelLab zzc F3), so they sit right after t3-ft1-p0-b. The phase stamp jobs are dropped (FT-1 P1s stamps
# stack10 itself and the MoE).
# Queue order (file order = enqueue order = run order for exclusive jobs, MEASURED 10-30 job logs): decode warm-up -> B1.1
# direct A/B stack10 vs v2bw4 ("+": only after a good warm-up) -> B1.2 W10 blocks ON / OFF -> B1.3 skew stress -> core arms
# F1 / M1 / A1 -> FT-2 + phase bf16 / prefill -> FT-1 p0 -> guarded phase jobs -> FT-1 P1 / P1s / P2 groups -> the three FT-1 P3
# groups (their base-clock subset never precedes clean timing; ft1.sh also re-applies up's clock lock after it, must-fix 4) -> report
# -> the power-study (b) tail: J0 warm (cpu lane), J2 waitbench (D1), J1 smoke (KernelLab 31c; ~10 min; sizes window C).
# Reorder (run once, after FT-1 lands; moves the #HOLD lines into one block at the end of queue.txt, bytes kept,
# adds the '+' to t3-s10v-ab-b):
#   python3 dev/tools/queue_block.py --header "# --- Window B 2026-10-31 RELEASE ORDER (h200/batches/windowB_2026-10-31.spec)" \
#     t3-dab-warm-b +t3-s10v-ab-b opus-s10-on-gate +opus-s10-on-judge +opus-s10-on-b2bv1f +opus-s10-on-san \
#     opus-s10-off-gate +opus-s10-off-judge +opus-s10-off-b2bv1f +opus-s10-off-san t3-s10-skew-b t3-f1-spans-b t3-m1-b t3-a1-b t3-floors-b \
#     t3-ft2-bf16 t3-ft2-prefill t3-phase-bf16 t3-phase-prefill t3-ft1-p0-b \
#     t3-phase-attention t3-phase-moe t3-phase-decode t3-phase-stack10 \
#     t3-ft1-dec-p1-b t3-ft1-dec-p1s-b t3-ft1-dec-p2-b t3-ft1-moe-p1-b t3-ft1-moe-p1s-b t3-ft1-moe-p2-b \
#     t3-ft1-att-p1-b t3-ft1-att-p2-b t3-ft1-dec-p3-b t3-ft1-moe-p3-b t3-ft1-att-p3-b t3-ft1-report-b
#   then: bash h200/release_batch.sh h200/batches/windowB_2026-10-31.spec --check   (0b validates the order and every '+')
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
      "t3-floors-b"                                                                        # 7 measured floors (gap B3): stream curve, graph launch floor, GEMM rate (~6-8)
      "t3-ft2-bf16"                                                                        # 8 FT-2 bf16 (~20)
      "t3-ft2-prefill"                                                                     # 9 FT-2 prefill (~27)
      "t3-phase-bf16"                                                                      # 10 phase bf16 (~4-6; MIX=time pick)
      "t3-phase-prefill"                                                                   # 11 phase prefill (~9)
      "t3-ft1-p0-b"                                                                        # 12 FT-1 capability probe (writes p0/capability.json)
      "t3-phase-attention" "t3-phase-moe" "t3-phase-decode" "t3-phase-stack10"             # 13-16 GUARDED (seconds when FT-1 P3 has source; ~32 min if not)
      "t3-ft1-dec-p1-b" "t3-ft1-dec-p1s-b" "t3-ft1-dec-p2-b"                               # 17-19 FT-1 decode P1 / P1s / P2
      "t3-ft1-moe-p1-b" "t3-ft1-moe-p1s-b" "t3-ft1-moe-p2-b"                               # 20-22 FT-1 MoE P1 / P1s / P2
      "t3-ft1-att-p1-b" "t3-ft1-att-p2-b"                                                  # 23-24 FT-1 attention P1 / P2
      "t3-ft1-dec-p3-b" "t3-ft1-moe-p3-b" "t3-ft1-att-p3-b"                                # 25-27 FT-1 P3 (ncu; base subset last in each)
      "t3-ft1-report-b"                                                                    # 28 FT-1 report (CPU)
      "b-pcap-warm" "b-pcap-waitbench" "b-pcap-smoke" )                                    # 29-31 power (b) TAIL (KernelLab 31c): J0 cpu warm, J2 waitbench = D1, J1 smoke (~10 min; ungated: same-run relative)
RDIRS=( h200/results/s8d_def_gate h200/results/s10v_def_ab h200/results/s10_on_gate h200/results/s10_off_gate
        h200/results/s10_skew h200/results/f1_spans h200/results/m1_moe_ncu h200/results/a1_attn_stamps
        h200/results/floors_b h200/results/ft2 h200/results/ft_phase h200/results/ft1 h200/results/power_cap_b )
WARM=()
CLOCK_GROUPS=( 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 )
# FT-1 landing checks (T3 2026-10-31 ~00:15 CET): moe-p1s writes round2_opus1/stp_h200_pft1a / pft1b.json (never p1 / p2;
# no --agree, so gate_c1.txt is untouched) and copies them into h200/results/ft1/moe/p1 (in RDIRS); labels match; d32f added;
# must-fix 4 = BASECLK + restore_clocks in ft1.sh; pick.json logs outside_top_n (zzc). ft1/MD5SUMS 48f97532 (zze R1 + 31a label nits: ft1.sh c480c9fb).
