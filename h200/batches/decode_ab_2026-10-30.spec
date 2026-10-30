# Decode A/B rerun 2026-10-30 (Yannic GO 'Queue them after serving'). Measurement only. Warm-up first, '+' chained.
NAME=decode_ab_2026-10-30
GRP=( "t3-dab-warm +t3-s9-gate +t3-s9-ab +t3-s10-smoke +t3-s10-gate +t3-s10-ab"   # 0 ~2.4 h worst case, ~90 min expected
      "t3-s10-bitid" )                                                             # 1 info: histogram
RDIRS=( h200/results/s9_def_gate h200/results/s9_def_ab h200/results/s10_def_gate h200/results/s10_def_ab )
WARM=()
CLOCK_GROUPS=()
