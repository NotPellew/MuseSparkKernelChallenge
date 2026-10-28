#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/loadpath
NCU="${OKC_NCU:-}"
if [[ ! -x "$NCU" ]]; then
  for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do
    [[ -x "$c" ]] && { NCU="$c"; break; }
  done
fi
[[ -x "$NCU" ]]
metrics=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sector_hit_rate.pct,smsp__issue_active.avg.pct_of_peak_sustained_active,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio
for arm in "$@"; do
  "$NCU" --profile-from-start off --clock-control none --cache-control all --launch-count 1 \
    --metrics "$metrics" --csv --log-file "$P/results/ncu_${arm}.csv" \
    python3 -u "$P/run.py" --ncu "$arm" > "$P/results/ncu_${arm}.log" 2>&1
  echo "NCU_OK $arm"
done
