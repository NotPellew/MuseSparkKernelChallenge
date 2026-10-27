#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4} PATH=${CUDA_HOME:-/usr/local/cuda-13.4}/bin:$PATH
PY=${PY:-/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python}
SAN=${SAN:-/usr/local/cuda-13.4/bin/compute-sanitizer}
L=$1; O=r12/gate; mkdir -p $O
SH="batch 1, ctx 3000, heads tp8, layer sliding, page 1, dist edges|8,0,8,1,1,1;batch 1, ctx 2047, heads tp8, layer sliding, page 64, kv_scale 0.015625|8,0,8,1,0,1;batch 3, ctx 2500, heads tp8, layer sliding, page 1|6,0,8,1,1,1;batch 1, ctx 9000, heads tp8, layer full, page 1|2,0,8,132,1,1;batch 1, ctx 5000, heads tp8, layer full, page 16, kv_scale 0.015625|2,0,8,40,0,1;batch 1, ctx 33, heads tp8, layer sliding, page 1|4,0,8,1,1,1"
for tool in memcheck synccheck; do
  timeout 2400 $SAN --tool $tool --kernel-name regex=sl_kernel $PY r12/san_pipe.py $L normal "$SH" > $O/pipe_san_${tool}.log 2>&1
  echo "pipe san $tool exit $? $(grep -h 'ERROR SUMMARY' $O/pipe_san_${tool}.log | tail -1) | $(grep -h '^done' $O/pipe_san_${tool}.log)"
done
timeout 2400 $SAN --tool racecheck --kernel-name regex=sl_kernel $PY r12/san_pipe.py $L syncload "$SH" > $O/pipe_san_race_sync.log 2>&1
echo "pipe san racecheck syncload exit $? $(grep -h 'RACECHECK SUMMARY' $O/pipe_san_race_sync.log | tail -1) | $(grep -h '^done' $O/pipe_san_race_sync.log)"
timeout 2400 $SAN --tool racecheck --kernel-name regex=sl_kernel $PY r12/san_pipe.py $L normal "$SH" > $O/pipe_san_race_normal.log 2>&1
echo "pipe san racecheck normal (cp.async) exit $? $(grep -h 'RACECHECK SUMMARY' $O/pipe_san_race_normal.log | tail -1) | $(grep -h '^done' $O/pipe_san_race_normal.log)"
timeout 1200 $SAN --tool racecheck --kernel-name regex=sl_kernel $PY r12/san_pipe.py $L racy "batch 1, ctx 3000, heads tp8, layer sliding, page 1, dist edges|8,0,8,1,1,1" > $O/pipe_san_poscontrol.log 2>&1
echo "pipe san racecheck POSITIVE CONTROL (no new-token wait) exit $? $(grep -h 'RACECHECK SUMMARY' $O/pipe_san_poscontrol.log | tail -1) (must be > 0)"
echo "PIPE SAN DONE $(date -u +%T)"
