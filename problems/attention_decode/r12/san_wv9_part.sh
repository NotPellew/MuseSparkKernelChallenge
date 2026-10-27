#!/usr/bin/env bash
# the WV9 PW part of r12/gate_r12c.sh alone. usage: bash problems/attention_decode/r12/san_wv9_part.sh <cand.py>
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4} PATH=${CUDA_HOME:-/usr/local/cuda-13.4}/bin:$PATH
PY=${PY:-python3}; SAN=${SAN:-compute-sanitizer}; C=$1; O=r12/gate; mkdir -p $O; B=$(basename "${C%.py}")
WSH="batch 16, ctx 3000, heads tp8, layer sliding, page 1, spread agentic, q_len 8;batch 32, ctx 2000, heads tp8, layer sliding, page 16, spread agentic, q_len 8, kv_scale 0.015625;batch 1, ctx 3000, heads tp8, layer full, page 1, q_len 8;batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8;batch 16, ctx 3000, heads tp8, layer full, page 1, spread agentic, q_len 8;batch 3, ctx 1500, heads tp8, layer full, page 64, spread agentic, q_len 8;batch 36, ctx 600, heads tp8, layer full, page 1, spread agentic, q_len 8"
for tool in memcheck synccheck racecheck; do
  extra=""; [ $tool = racecheck ] && extra="--racecheck-memcpy-async no"
  timeout 2400 $SAN --tool $tool $extra --kernel-name regex=wv9 $PY r12/san_wv9.py "$C" normal "$WSH" > $O/${B}_wv9_san_${tool}.log 2>&1
  echo "wv9 PW san $tool exit $? $(grep -h 'RACECHECK SUMMARY\|ERROR SUMMARY' $O/${B}_wv9_san_${tool}.log | tail -1) | $(grep -h '^done' $O/${B}_wv9_san_${tool}.log)"
done
timeout 2400 $SAN --tool racecheck --kernel-name regex=wv9_kernel $PY r12/san_wv9.py "$C" syncload "$WSH" > $O/${B}_wv9_san_race_sync.log 2>&1
echo "wv9 PW san racecheck syncload exit $? $(grep -h 'RACECHECK SUMMARY' $O/${B}_wv9_san_race_sync.log | tail -1) | $(grep -h '^done' $O/${B}_wv9_san_race_sync.log)"
grep -h "^PASS\|^FAIL" $O/${B}_wv9_san_memcheck.log | cut -c1-120
