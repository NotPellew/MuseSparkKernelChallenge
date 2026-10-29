# DRAFT morning window 2026-10-30 (Yannic 22:40 CET: one combined run, cheapest falsifiers first). NOT final:
# pending the round-3 extension (Opus session), the serving rehearsal (Opus builder) and KernelLab's B7 reconcile.
# Finalize + md5 + KernelLab review before Yannic's GO.
NAME=morning_2026-10-30
GRP=( "opus-s9-clock +opus-s9-restamp"   # 0 stack9 re-stamp R (~8 min); S / W stay #HOLD unless A2_DECISION KEEP
      "opus-r3-arms"                     # 1 MoE round 3a+3b: NW=16, TG, V1z control, release diet V1r, ablation E1-E3 (timing only), D3 stamp; cap 55m (2 x 1500 s if cold)
      "opus-r3-ncu"                      # 2 info only
      "kl-r1-arms" )                     # 3 R1-lite integer cut (KernelLab zzj, ~4 min)
RDIRS=( h200/results/s8d_stamp h200/results/round3_opus h200/results/r1cut )
WARM=( "problems/moe_w4a16/round3/warm_r3.py all" "problems/moe_w4a16/r1cut/warm_r1.py all" )
CLOCK_GROUPS=()
