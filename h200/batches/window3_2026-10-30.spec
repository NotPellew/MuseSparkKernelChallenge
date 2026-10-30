# Window 3, 2026-10-30. Measurement only; nothing is submitted. Decode chain first (warm-up first: cold-prepare rule), then the serving rehearsal rev 3.
# Decode: stack9 (A2 + V3; provisional KEEP) and stack10 (stack9 + V1z) A/B vs stack8d with A/A. stack10 hangs off stack9's chain.
# Soaks / sanitizers (W blocks) stay #HOLD until an A/B win. Any win still needs a same-md5 okc check before submit (standing rule).
NAME=window3_2026-10-30
GRP=( "opus-s9-warm +opus-s9-smoke +opus-s9-bitid +opus-s9-def-gate +opus-s9-def-ab +opus-s10-smoke +opus-s10-bitid +opus-s10-def-gate +opus-s10-def-ab"   # 0 decode chain (~99 min)
      "rh-prep +rh-portcheck +rh-wgs"    # 1 serving: overlay + shards -> port check -> ours (wgs layout)
      "rh-stock"                         # 2 stock Marlin (image tree)
      "rh-det-image" "rh-det-stock"      # 3, 4 determinism
      "rh-det-ours +rh-summary"          # 5 determinism ours (wgs) -> summary
      "rh-summary-final" )               # 6 summary over the full manifest
RDIRS=( h200/results/s9_restamp h200/results/s8d_stamp h200/results/s9_def_gate h200/results/s9_def_ab h200/results/s10_def_gate h200/results/s10_def_ab h200/results/serving_rehearsal )
WARM=( "serving/rehearsal_2026-10-30/warm_port.py serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py wgs" )
CLOCK_GROUPS=()
