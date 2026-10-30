# Window A, 2026-10-31 (combined plan 30k + amendment; KernelLab reviewed 30p/30q/30r/30s/30t; Yannic's GO). Measurement only; nothing is submitted.
# Queue order (file order = enqueue order): V1z pad -> U01 -> decode chain -> serving rev 4 -> C7 LAST.
# C2 decode A/B retry (commands byte-identical to the reviewed 0696-0702, fresh "-a" labels; warm-up first, "+" chained)
#    + the V1z smem-pad / forced-carveout arms (MoE harness, round3z rev 2). C4 U01 V3p falsifier (rev 3).
# C3 serving rehearsal rev 4 (wgs + stock; det jobs skipped: window-3 det valid). C7 ncu clock + graph-mode test, LAST.
# Soaks / sanitizers stay #HOLD until an A/B win; any win still needs a same-md5 okc check before submit (standing rule).
NAME=windowA_2026-10-31
GRP=( "t3-v1zpad-a"                      # 0 C2 V1z pad + V1zc (~6-11 min)
      "t3-u01-v3p-a"                     # 1 C4 U01 V3p (~4-5 min warm, 8-11 cold)
      "t3-dab-warm-a +t3-s9-gate-a +t3-s9-ab-a +t3-s10-smoke-a +t3-s10-gate-a +t3-s10-ab-a"   # 2 C2 decode chain (~90 min expected, 2.7 h worst)
      "t3-s10-bitid-a"                   # 3 C2 info: tokens-per-local-expert histogram
      "rh-prep +rh-portcheck +rh-wgs"    # 4 C3 serving: overlay + shards -> port check -> ours (wgs)
      "rh-stock"                         # 5 C3 stock
      "rh-summary-final"                 # 6 C3 summary over the manifest
      "t3-c7-ncuclock-a" )               # 7 C7 LAST (~6-10 min; 25 m line)
RDIRS=( h200/results/round3z_pad h200/results/v3p_2026-10-30 h200/results/s9_def_gate h200/results/s9_def_ab h200/results/s10_def_gate h200/results/s10_def_ab h200/results/serving_rehearsal h200/results/c7_ncu_clock )
WARM=( "serving/rehearsal_2026-10-30/warm_port.py serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py wgs"
       "LOCALWARM_CACHE=$HOME/okc_v3p_ext dev/probes/v3p_2026-10-30/warm_v3p.py problems/moe_w4a16/round2/stp_c1b.py all" )
CLOCK_GROUPS=()
