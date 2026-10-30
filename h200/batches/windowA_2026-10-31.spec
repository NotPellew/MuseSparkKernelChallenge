# Window A, 2026-10-31 (combined plan 30k + amendment; KernelLab reviews, Yannic's GO). Measurement only; nothing is submitted.
# C2 decode A/B retry (commands byte-identical to the reviewed 0696-0702, fresh "-a" labels; warm-up first, "+" chained)
#    + the V1z smem-pad arm (MoE harness). C3 serving rehearsal rev 4 (wgs + stock, det jobs skipped: window-3 det valid).
# C7 ncu clock + graph-mode test (stack8d T1; failing ncu steps are results). C4 U01 V3p (added when its build is back).
# Soaks / sanitizers stay #HOLD until an A/B win; any win still needs a same-md5 okc check before submit (standing rule).
NAME=windowA_2026-10-31
GRP=( "t3-dab-warm-a +t3-s9-gate-a +t3-s9-ab-a +t3-s10-smoke-a +t3-s10-gate-a +t3-s10-ab-a"   # 0 C2 decode chain (~90 min expected, 2.7 h worst)
      "t3-s10-bitid-a"                   # 1 C2 info: tokens-per-local-expert histogram
      "t3-v1zpad-a"                      # 2 C2 V1z pad arm (~6-9 min)
      "rh-prep +rh-portcheck +rh-wgs"    # 3 C3 serving: overlay + shards -> port check -> ours (wgs)
      "rh-stock"                         # 4 C3 stock
      "rh-summary-final"                 # 5 C3 summary over the manifest
      "t3-c7-ncuclock-a" )               # 6 C7 (~6-10 min; 15 m line timeout)
RDIRS=( h200/results/s9_def_gate h200/results/s9_def_ab h200/results/s10_def_gate h200/results/s10_def_ab h200/results/round3z_pad h200/results/serving_rehearsal h200/results/c7_ncu_clock )
WARM=( "serving/rehearsal_2026-10-30/warm_port.py serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py wgs" )
CLOCK_GROUPS=()
