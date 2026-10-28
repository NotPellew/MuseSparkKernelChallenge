#!/usr/bin/env bash
# Work-distribution ncu. Same ncu invocation as lab/fusion_profile.sh (job 0235),
# which profiled every kernel node of all 12 shapes on cand_vj_np2b.
# usage (repo root, inside okc_dev): bash dev/research/workdist/job.sh <tag> <shape-indices>
# shape indices are local_check.SCORED: 0..5 decode 1/16/32 sliding then full, 6..11 verify the same.
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="problems/decode_layer${PYTHONPATH:+:$PYTHONPATH}"
TAG=${1:?tag}
SHAPES=${2:?shapes}
OUT=dev/research/workdist/results
mkdir -p "$OUT"
NCU=${OKC_NCU:-$(command -v ncu)}
# np2w's graph-node replays LaunchFailed under ncu 2025.3 (0456, 0472, 0483).
# 0235 measured np2b with the invocation below; the kernels match apart from the
# skinny_tma consume-before-arrive WAR.
CAND=problems/decode_layer/rebase/cand_vj_np2b.py
echo "ncu=$NCU"
"$NCU" --version 2>/dev/null | tail -1
echo "== list-sections (workload / launch / occupancy)"
"$NCU" --list-sections 2>/dev/null | grep -i -E "Workload|Launch|Occupancy" || echo "(no section names matched)"
echo "WorkloadDistribution section is not passed: job 0456 LaunchFailed when it was."
echo "SM activity is the fusion metric list plus sm__cycles_active.min."
# lab/fusion_profile.sh line 19, plus sm__cycles_active.min (avg/max are already there).
MET=gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,sm__cycles_active.avg,sm__cycles_active.max,sm__cycles_active.min,gpc__cycles_elapsed.max,launch__grid_size,launch__block_size,launch__waves_per_multiprocessor,launch__occupancy_limit_registers,sm__warps_active.avg.pct_of_peak_sustained_active,dram__throughput.avg.pct_of_peak_sustained_elapsed
export WD_SHAPES=$SHAPES
# Names first, outside ncu. The profiled process matches fusion_driver's ncu mode:
# flush outside the range, cudaProfilerStart, one graph replay, stop.
echo "== list kernels"; date -u
WD_MODE=list python3 -u dev/research/workdist/drive.py "$CAND" "$OUT/$TAG" > "$OUT/$TAG.list.log" 2>&1
lrc=$?
echo "list rc=$lrc"
tail -15 "$OUT/$TAG.list.log"
[[ $lrc -eq 0 ]] || exit $lrc
echo "== ncu nodes"; date -u
# Flags copied from lab/fusion_profile.sh (the 0235 pass).
"$NCU" --profile-from-start off --graph-profiling node --cache-control all --clock-control none \
  --section PmSampling --pm-sampling-interval 1000 --metrics "$MET" -f -o "$OUT/$TAG" \
  python3 dev/research/workdist/drive.py "$CAND" "$OUT/$TAG" > "$OUT/$TAG.log" 2>&1
rc=$?
echo "ncu rc=$rc"
tail -3 "$OUT/$TAG.log"
if [[ ! -f "$OUT/$TAG.ncu-rep" ]]; then
  echo "retry without the PM sampling interval"
  "$NCU" --profile-from-start off --graph-profiling node --cache-control all --clock-control none \
    --section PmSampling --metrics "$MET" -f -o "$OUT/$TAG" \
    python3 dev/research/workdist/drive.py "$CAND" "$OUT/$TAG" > "$OUT/$TAG.log" 2>&1
  rc=$?
  echo "ncu rc=$rc"
  tail -3 "$OUT/$TAG.log"
fi
if grep -q "LaunchFailed\|ERR_NVGPUCTRPERM" "$OUT/$TAG.log"; then
  echo "ncu launch or counter error; not exporting a partial report as success"
  exit 1
fi
if [[ -f "$OUT/$TAG.ncu-rep" ]]; then
  "$NCU" -i "$OUT/$TAG.ncu-rep" --page raw --csv --print-metric-instances values > "$OUT/${TAG}_raw.csv"
  "$NCU" -i "$OUT/$TAG.ncu-rep" --page details > "$OUT/${TAG}_details.txt" || true
  python3 dev/research/workdist/sniff.py "$OUT/${TAG}_raw.csv" "$OUT/${TAG}_details.txt" || true
fi
echo "WD JOB DONE $TAG rc=$rc rep=$([[ -f $OUT/$TAG.ncu-rep ]] && echo yes || echo no) cand=$CAND"
date -u
[[ -f "$OUT/$TAG.ncu-rep" ]] && exit 0
exit "$rc"
