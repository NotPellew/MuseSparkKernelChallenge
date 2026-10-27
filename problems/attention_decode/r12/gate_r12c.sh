#!/usr/bin/env bash
# r12 local gate of a frozen candidate (ONE dev/gpurun; sm_120: SL native with clusters <= 8, WV9 emulation):
# harness tests / scored / nearby (eager + graph); judge-like stress (capture once, fresh input + L2 flush + reference
# check per replay) on the r12 routes and neighbours (sliding / full decode B1-2 ctx 10 / 500 / 1.7K / 3K / 20K / 80K /
# 100K, pages 1 / 16 / 64, kv_scale 1/64, edges; + the r11 WV9 set); compute-sanitizer memcheck / synccheck / racecheck
# on the SL push routes (incl. forced push + ncl > 1 at short contexts). usage: r12/gate_r12.sh <cand.py> [reps]
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.4} PATH=${CUDA_HOME:-/usr/local/cuda-13.4}/bin:$PATH
PY=${PY:-/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python}
SAN=${SAN:-/usr/local/cuda-13.4/bin/compute-sanitizer}
C=$1
N=${2:-20}
O=r12/gate
mkdir -p $O
B=$(basename "${C%.py}")
for set in tests scored nearby; do
  timeout 2400 $PY harness_ad.py "$C" --set $set --graph > $O/${B}_${set}.log 2>&1
  echo "harness $set exit $? $(grep -c '^PASS' $O/${B}_${set}.log) pass $(grep -c '^FAIL\|^ERROR' $O/${B}_${set}.log) fail $(grep -h '\[r11\]' $O/${B}_${set}.log | head -1)"
done
SH="batch 1, ctx 80000, heads tp8, layer sliding, page 1, dist soft;\
batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent;\
batch 1, ctx 3000, heads tp8, layer sliding, page 1, dist edges;\
batch 1, ctx 2100, heads tp8, layer sliding, page 64, dist soft, kv_scale 0.015625;\
batch 1, ctx 1700, heads tp8, layer sliding, page 16, dist edges;\
batch 1, ctx 500, heads tp8, layer sliding, page 1, dist soft;\
batch 1, ctx 20000, heads tp8, layer sliding, page 64, dist coherent;\
batch 1, ctx 70000, heads tp8, layer full, page 64, dist soft, kv_scale 0.015625;\
batch 1, ctx 100000, heads tp8, layer full, page 1, dist edges;\
batch 1, ctx 67000, heads tp8, layer full, page 16, dist coherent;\
batch 2, ctx 80000, heads tp8, layer sliding, page 1, dist soft;\
batch 2, ctx 80000, heads tp8, layer full, page 1, dist coherent;\
batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft;\
batch 32, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft;\
batch 1, ctx 80000, heads tp8, layer sliding, page 1, q_len 8, dist soft;\
batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, q_len 8, dist soft;\
batch 1, ctx 80000, heads tp8, layer full, page 1, q_len 8, dist coherent;\
batch 16, ctx 80000, heads tp8, layer full, page 1, spread agentic, q_len 8, dist coherent"
timeout 3600 $PY r12/attn_stress.py "$C" $N "$SH" > $O/${B}_stress.log 2>&1
echo "stress x$N exit $? $(grep -c '^OK' $O/${B}_stress.log) ok $(grep -c '^FAIL' $O/${B}_stress.log) fail $(tail -1 $O/${B}_stress.log)"
SAN_SH="batch 1, ctx 3000, heads tp8, layer sliding, page 1, dist edges;\
batch 1, ctx 2100, heads tp8, layer sliding, page 64, kv_scale 0.015625;\
batch 1, ctx 9000, heads tp8, layer full, page 1|sl=2,0,8,132,1;\
batch 1, ctx 5000, heads tp8, layer full, page 16, kv_scale 0.015625|sl=2,0,8,40,1;\
batch 1, ctx 3000, heads tp8, layer sliding, page 1|sl=8,0,8,1,1;\
batch 3, ctx 2500, heads tp8, layer sliding, page 1|sl=6,0,8,1,1"
for tool in memcheck synccheck racecheck; do
  timeout 2400 $SAN --tool $tool --kernel-name regex=sl_ $PY r12/san_sl.py "$C" "$SAN_SH" > $O/${B}_san_${tool}.log 2>&1
  echo "san $tool exit $? $(grep -h 'RACECHECK SUMMARY\|ERROR SUMMARY' $O/${B}_san_${tool}.log | tail -1) | $(grep -h '^done' $O/${B}_san_${tool}.log)"
done
# positive control: racecheck must report hazards on the racy SL build (same shape class as the push routes)
timeout 1200 $SAN --tool racecheck --kernel-name regex=sl_ $PY r12/san_sl.py "$C" "pos:batch 1, ctx 3000, heads tp8, layer sliding, page 1, dist edges|sl=8,0,8,1,1" > $O/${B}_san_poscontrol.log 2>&1
echo "san racecheck POSITIVE CONTROL exit $? $(grep -h 'RACECHECK SUMMARY' $O/${B}_san_poscontrol.log | tail -1) (must be > 0 hazards)"
# r12 PIPE routes (full decode B1 n2/c66/p/q): memcheck / synccheck / racecheck with async-copy tracking off (racecheck does
# not follow cp.async.mbarrier.arrive; the protocol check is r12/san_pipe.sh: sync-load build 0 + new-token positive control)
PSH="batch 1, ctx 9000, heads tp8, layer full, page 1|sl=2,0,8,66,1,1,1;batch 1, ctx 3000, heads tp8, layer sliding, page 1, dist edges|sl=8,0,8,1,1,0,1;batch 3, ctx 2500, heads tp8, layer sliding, page 64, kv_scale 0.015625|sl=6,0,8,1,1,0,1;batch 1, ctx 9000, heads tp8, layer full, page 1|sl=2,0,8,66,1,1;batch 1, ctx 5000, heads tp8, layer full, page 16, kv_scale 0.015625|sl=2,0,8,20,1,1;batch 1, ctx 80000, heads tp8, layer full, page 1, dist coherent;batch 1, ctx 3000, heads tp8, layer sliding, page 1|sl=8,0,8,1,1,1"
for tool in memcheck synccheck; do
  timeout 2400 $SAN --tool $tool --kernel-name regex=sl_ $PY r12/san_sl.py "$C" "$PSH" > $O/${B}_pipe_san_${tool}.log 2>&1
  echo "pipe san $tool exit $? $(grep -h 'ERROR SUMMARY' $O/${B}_pipe_san_${tool}.log | tail -1) | $(grep -h '^done' $O/${B}_pipe_san_${tool}.log)"
done
timeout 2400 $SAN --tool racecheck --racecheck-memcpy-async no --kernel-name regex=sl_ $PY r12/san_sl.py "$C" "$PSH" > $O/${B}_pipe_san_race.log 2>&1
echo "pipe san racecheck (async off) exit $? $(grep -h 'RACECHECK SUMMARY' $O/${B}_pipe_san_race.log | tail -1) | $(grep -h '^done' $O/${B}_pipe_san_race.log)"
# WV9 PW routes (r12 PW: PDL after the blocked pre-kernel): sanitizers on the normal (M2) build and the sync-load build
WSH="batch 16, ctx 3000, heads tp8, layer sliding, page 1, spread agentic, q_len 8;batch 32, ctx 2000, heads tp8, layer sliding, page 16, spread agentic, q_len 8, kv_scale 0.015625;batch 1, ctx 3000, heads tp8, layer full, page 1, q_len 8;batch 16, ctx 3000, heads tp8, layer full, page 1, spread agentic, q_len 8;batch 3, ctx 1500, heads tp8, layer full, page 64, spread agentic, q_len 8;batch 36, ctx 600, heads tp8, layer full, page 1, spread agentic, q_len 8"
for tool in memcheck synccheck racecheck; do
  extra=""; [ $tool = racecheck ] && extra="--racecheck-memcpy-async no"
  timeout 2400 $SAN --tool $tool $extra --kernel-name regex=wv9 $PY r12/san_wv9.py "$C" normal "$WSH" > $O/${B}_wv9_san_${tool}.log 2>&1
  echo "wv9 PW san $tool exit $? $(grep -h 'RACECHECK SUMMARY\|ERROR SUMMARY' $O/${B}_wv9_san_${tool}.log | tail -1) | $(grep -h '^done' $O/${B}_wv9_san_${tool}.log)"
done
timeout 2400 $SAN --tool racecheck --kernel-name regex=wv9_kernel $PY r12/san_wv9.py "$C" syncload "$WSH" > $O/${B}_wv9_san_race_sync.log 2>&1
echo "wv9 PW san racecheck syncload exit $? $(grep -h 'RACECHECK SUMMARY' $O/${B}_wv9_san_race_sync.log | tail -1) | $(grep -h '^done' $O/${B}_wv9_san_race_sync.log)"
CUDA_VISIBLE_DEVICES= DSW=${DSW:-0} DPW=${DPW:-0} timeout 600 $PY r12/sim_prepare12.py "$C" > $O/${B}_sim_prepare.log 2>&1
echo "sim_prepare exit $? $(grep -i 'worst' $O/${B}_sim_prepare.log | tail -2 | tr '\n' ' ')"
echo "GATE R12 DONE $(date -u +%T)"
