# Combined probe window for the top-50 push (T3, 2026-10-29 ~20:00Z). Measurement only, nothing is submitted.
# Release ONLY after KernelLab's list review and Yannic's GO: bash h200/release_batch.sh h200/batches/combined_2026-10-29.spec
# Queue order = run order: warm-up, r2c mio, r2c ncu, stamp clock -> +stamp run, attention flags. Each group is independent.
NAME=combined_2026-10-29
GRP=( "t3-s8d-warm"                          # 0 throwaway stack8d prepare + 2 reps (cold-prepare rule)
      "opus-r2c-mio"                         # 1 H-HMIO falsifier: V1n / V1m / V1f / V1h, bs1/8/16, 2 processes x 120 rounds
      "opus-r2c-ncu"                         # 2 ncu stall balance at bs8 / bs16, then the h_hmio.txt decision
      "opus-stamp-clock +opus-stamp-run"     # 3 lever A + L1 stamps (the clock job exits 4 below 1950 MHz, then the run is skipped)
      "kimi-attn-flags" )                    # 4 q8 build flags PK2 / W0 on verify-16/32 full
RDIRS=( h200/results/round2c_opus1 h200/results/s8d_stamp h200/results/attn_flags )
WARM=( "problems/moe_w4a16/round2/warm_r2c.py all" "problems/decode_layer/attn_full/warm_flags.py all" )
# group 3 gates itself on the clock under load; no CLOCK_GROUPS, so a gate FAIL in `up` doesn't hold an A/B-style probe
CLOCK_GROUPS=()
