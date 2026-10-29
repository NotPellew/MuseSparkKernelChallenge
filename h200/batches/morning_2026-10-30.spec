# Morning window 2026-10-30 (Yannic 22:40 CET: one combined run, cheapest falsifiers first). Measurement only; nothing is submitted.
# KernelLab zzn: GO-able after F1-F3 (applied). The survey's N1 is not built (premise false). Kimi's serving-port blockers fixed (MD5SUMS 8c6d0602, tests 33 + 23 + 3 + offline pass).
NAME=morning_2026-10-30
GRP=( "opus-s9-clock +opus-s9-restamp"   # 0 stack9 re-stamp R (~8 min); S / W stay #HOLD unless A2_DECISION KEEP
      "opus-r3-arms"                     # 1 MoE round 3a+3b: NW=16, TG, V1z control, release diet V1r, ablation E1-E3 (timing only), D3 stamp; cap 55m (2 x 1500 s if cold)
      "opus-r3-ncu"                      # 2 info only
      "kl-r1-arms"                       # 3 R1-lite integer cut (KernelLab zzj, ~4 min)
      "rh-prep +rh-portcheck +rh-wgs"   # 4 serving rehearsal: build the shard models (lane x) -> port check -> ours, one-copy wgs layout (split dropped: OOM, zzn F1)
      "rh-stock"                         # 5 stock Marlin
      "rh-det-image" "rh-det-stock"      # 6, 7 determinism: image SGLang, our tree with the port off
      "rh-det-ours +rh-summary"          # 8 determinism ours (wgs) -> summary (rules D1-D7 in code)
      "rh-summary-final" )               # 9 summary over the full manifest, runs even if a GPU job failed
RDIRS=( h200/results/s8d_stamp h200/results/round3_opus h200/results/r1cut h200/results/serving_rehearsal )
WARM=( "problems/moe_w4a16/round3/warm_r3.py all" "problems/moe_w4a16/r1cut/warm_r1.py all" "serving/rehearsal_2026-10-30/warm_port.py serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py wgs" )
CLOCK_GROUPS=()
