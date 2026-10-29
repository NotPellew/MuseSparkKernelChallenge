# Morning window 2026-10-30 (Yannic 22:40 CET: one combined run, cheapest falsifiers first). Measurement only; nothing is submitted.
# Pending: the kernel-order survey review (N1 arm if justified). KernelLab reviews this spec before Yannic's GO.
NAME=morning_2026-10-30
GRP=( "opus-s9-clock +opus-s9-restamp"   # 0 stack9 re-stamp R (~8 min); S / W stay #HOLD unless A2_DECISION KEEP
      "opus-r3-arms"                     # 1 MoE round 3a+3b: NW=16, TG, V1z control, release diet V1r, ablation E1-E3 (timing only), D3 stamp; cap 55m (2 x 1500 s if cold)
      "opus-r3-ncu"                      # 2 info only
      "kl-r1-arms"                       # 3 R1-lite integer cut (KernelLab zzj, ~4 min)
      "rh-prep +rh-portcheck +rh-ours"   # 4 serving rehearsal: build the shard models (cpu) -> port check -> ours (split layout)
      "rh-stock"                         # 5 stock Marlin
      "rh-det-image" "rh-det-stock"      # 6, 7 determinism: image SGLang, our tree with the port off
      "rh-det-ours +rh-summary"          # 8 determinism ours -> summary (rules D1-D7)
      "rh-wgs" )                         # 9 one-weight-copy layout: decides the Nov 5 memory question
RDIRS=( h200/results/s8d_stamp h200/results/round3_opus h200/results/r1cut h200/results/serving_rehearsal )
WARM=( "problems/moe_w4a16/round3/warm_r3.py all" "problems/moe_w4a16/r1cut/warm_r1.py all" "serving/rehearsal_2026-10-30/warm_port.py serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py split" )
CLOCK_GROUPS=()
