#!/usr/bin/env bash
# r11 local gate of a frozen candidate (run under ONE dev/gpurun; sm_120 = WV9 emulation build):
# judge tests / scored / nearby (eager + graph), judge-like stress (capture once, fresh input + L2 flush + reference
# check per replay) on the WV9 routes and neighbours (B1-40, ctx 500 / 3K / 20K / 80K, kv_scale extremes, mixed
# lengths, pages 1 / 16 / 64), compute-sanitizer memcheck / synccheck / racecheck (normal build) + racecheck on the
# sync-load build. usage: r11/gate_r11.sh <cand.py> [reps]
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
C=$1
N=${2:-20}
O=r11/gate
mkdir -p $O
B=$(basename "${C%.py}")
for set in tests scored nearby; do
  timeout 2400 $PY harness_ad.py "$C" --set $set --graph > $O/${B}_${set}.log 2>&1
  echo "harness $set exit $? $(grep -c '^PASS' $O/${B}_${set}.log) pass $(grep -c '^FAIL\|^ERROR' $O/${B}_${set}.log) fail $(grep -h '\[r11\]' $O/${B}_${set}.log | head -1)"
done
SH="batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent;\
batch 32, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent;\
batch 5, ctx 3000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft;\
batch 8, ctx 500, heads tp8, layer full, page 1, spread mixed, q_len 8, dist edges;\
batch 12, ctx 20000, heads tp8, layer full, page 16, spread mixed, q_len 8, dist coherent;\
batch 24, ctx 20000, heads tp8, layer full, page 64, spread agentic, q_len 5, dist soft, kv_scale 0.015625;\
batch 16, ctx 64000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft, kv_scale 0.015625;\
batch 32, ctx 96000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist edges;\
batch 32, ctx 3000, heads tp8, layer full, page 1, spread mixed, q_len 8, dist coherent;\
batch 36, ctx 20000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent;\
batch 40, ctx 3000, heads tp8, layer full, page 64, spread mixed, q_len 8, dist soft, kv_scale 0.015625;\
batch 40, ctx 50000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent;\
batch 33, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 7, dist soft;\
batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent;\
batch 2, ctx 20000, heads tp8, layer full, page 1, q_len 8, dist edges;\
batch 4, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent;\
batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft;\
batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft;\
batch 48, ctx 20000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent;\
batch 64, ctx 3000, heads tp8, layer full, page 16, spread mixed, q_len 8, dist soft, kv_scale 0.015625;\
batch 44, ctx 8000, heads tp8, layer full, page 64, spread agentic, q_len 6, dist edges;\
batch 65, ctx 2000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist soft"
timeout 3600 $PY o12/attn_stress.py "$C" $N "$SH" > $O/${B}_stress.log 2>&1
echo "stress x$N exit $? $(grep -c '^OK' $O/${B}_stress.log) ok $(grep -c '^FAIL' $O/${B}_stress.log) fail $(tail -1 $O/${B}_stress.log)"
SAN_SH="batch 16, ctx 3000, heads tp8, layer full, page 1, spread agentic, q_len 8;batch 6, ctx 2000, heads tp8, layer full, page 16, spread mixed, q_len 8, kv_scale 0.015625;batch 36, ctx 600, heads tp8, layer full, page 1, spread agentic, q_len 8;batch 1, ctx 3000, heads tp8, layer full, page 1, q_len 8;batch 3, ctx 1500, heads tp8, layer full, page 1, spread agentic, q_len 8;batch 16, ctx 3000, heads tp8, layer sliding, page 1, spread agentic, q_len 8;batch 50, ctx 400, heads tp8, layer full, page 1, spread agentic, q_len 8"
for tool in memcheck synccheck racecheck; do
  extra=""; [ $tool = racecheck ] && extra="--racecheck-memcpy-async no"
  timeout 2400 $SAN --tool $tool $extra --kernel-name regex=wv9 $PY r11/san_wv9.py "$C" normal "$SAN_SH" > $O/${B}_san_${tool}.log 2>&1
  echo "san $tool exit $? $(grep -h 'RACECHECK SUMMARY\|ERROR SUMMARY' $O/${B}_san_${tool}.log | tail -1) | $(grep -h '^done' $O/${B}_san_${tool}.log)"
done
timeout 2400 $SAN --tool racecheck --kernel-name regex=wv9_kernel $PY r11/san_wv9.py "$C" syncload "$SAN_SH" > $O/${B}_san_race_sync.log 2>&1
echo "san racecheck syncload exit $? $(grep -h 'RACECHECK SUMMARY' $O/${B}_san_race_sync.log | tail -1) | $(grep -h '^done' $O/${B}_san_race_sync.log)"
echo "GATE R11 DONE $(date -u +%T)"
