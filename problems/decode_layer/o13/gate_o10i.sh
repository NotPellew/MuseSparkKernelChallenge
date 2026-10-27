#!/usr/bin/env bash
# o13 local gate of cand_o10i_frozen.py / cand_o10i_cz_frozen.py (5070 Ti). Each step takes the GPU lock on its own
# (dev/gpurun), so other agents' jobs interleave.  usage: bash problems/decode_layer/o13/gate_o10i.sh [stage ...]
# stages: tests scored nearby cz stress dfslow nopoll san  (default: all)
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
F=${F:-cand_o10i_frozen.py}
FZ=${FZ:-cand_o10i_cz_frozen.py}
O=o13/gate
mkdir -p $O
stages=${*:-tests scored nearby cz stress dfslow nopoll san}
has() { [[ " $stages " == *" $1 "* ]]; }

# judge-like replay cases: T = 1 4 5 8 9 16 17 32 33 64 128 129 256 264, full + sliding (q_len 8 for the verify T's)
mk() { # batch q ctx layer extra
  local b=$1 q=$2 c=$3 l=$4 x=${5:-}
  local s="batch $b, ctx $c, layer $l, page 1"
  [[ $q == 8 ]] && s="$s, q_len 8"
  [[ $b -gt 1 ]] && s="$s, spread agentic"
  echo "$s, dist soft$x"
}
CASES=""
for l in sliding full; do
  for spec in "1 1 80000" "4 1 20000" "5 1 20000" "8 1 20000" "9 1 20000" "16 1 80000" "17 1 20000" "32 1 80000" "33 1 20000" "64 1 20000" \
              "129 1 8000" "1 8 80000" "16 8 80000" "32 8 80000" "33 8 20000" "128 1 8000"; do
    set -- $spec
    CASES="$CASES$(mk $1 $2 $3 $l);"
  done
done
CASES=${CASES%;}

if has tests; then
  echo "== tests (eager + graph) $(date -u +%T)"
  $GR timeout 2400 $PY local_check.py $F --graph --cases tests > $O/local_tests.log 2>&1; echo "tests exit $? $(grep -c '^PASS' $O/local_tests.log) pass $(grep -c 'graph FAIL\|^FAIL\|^ERROR' $O/local_tests.log) fail"
fi
for set in scored nearby; do
  if has $set; then
    echo "== $set $(date -u +%T)"
    $GR timeout 2400 $PY local_check.py $F --graph --cases $set > $O/local_${set}.log 2>&1; echo "$set exit $? $(grep -c '^PASS' $O/local_${set}.log) pass $(grep -c 'graph FAIL\|^FAIL\|^ERROR' $O/local_${set}.log) fail"
  fi
done
if has cz; then
  echo "== cz twin: tests + nearby, every cz config on $(date -u +%T)"
  $GR timeout 2400 $PY o11/budget_sim_o11.py $FZ --scale 0 --cases tests,nearby --cz-nocores --tag cz_o10i > $O/cz_tests_nearby.log 2>&1
  echo "cz exit $? $(grep -c '^PASS' $O/cz_tests_nearby.log) pass $(grep -c '^FAIL\|^ERROR' $O/cz_tests_nearby.log) fail"; grep -o "adopted.*" $O/cz_tests_nearby.log | head -1 | cut -c1-200
fi
if has stress; then
  echo "== judge-like stress (graph captured once, fresh input + L2 flush + reference check + rdy==0 every replay), 32 shapes x 40 $(date -u +%T)"
  $GR timeout 7200 $PY o13/stress13.py $F --reps 40 --seed 31000 --cases "$CASES" > $O/stress_o10i.log 2>&1
  echo "stress exit $? ok-lines $(grep -c '^OK' $O/stress_o10i.log) fail-lines $(grep -c '^FAIL' $O/stress_o10i.log)"; grep "^FAIL\|ALL OK\|SOME" $O/stress_o10i.log | cut -c1-300
fi
C32="batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft;batch 32, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 24, ctx 40000, layer sliding, page 1, spread agentic, dist soft;batch 33, ctx 20000, layer full, page 1, spread mixed;batch 3, ctx 20000, layer sliding, page 16, q_len 8"
C8="batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft;batch 5, ctx 5000, layer sliding, page 1, spread mixed, q_len 8;batch 4, ctx 6000, layer sliding, q_len 8, dist soft;batch 6, ctx 3000, layer full, page 1;batch 9, ctx 5000, layer sliding, page 1, spread mixed"
C128="batch 16, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft;batch 16, ctx 20000, layer sliding, page 1, q_len 8, spread agentic;batch 12, ctx 9000, layer sliding, page 64, q_len 8, spread agentic"
if has dfslow; then
  echo "== DFSLOW (every 5th DFL K1 CTA sleeps 40 us per task: K2 really waits on the counters) $(date -u +%T)"
  $GR timeout 3000 $PY local_check.py o13/_local_o10i_slow.py --graph --cases "$C32;$C8;$C128" > $O/dfslow.log 2>&1; echo "dfslow exit $?"; grep "dfl check" $O/dfslow.log | cut -c1-330; tail -1 $O/dfslow.log
  $GR timeout 3000 $PY o13/stress13.py o13/_local_o10i_slow.py --reps 20 --cases "$C32;$C8;$C128" > $O/dfslow_stress.log 2>&1; echo "dfslow stress exit $?"; grep -c "^OK" $O/dfslow_stress.log; grep "^FAIL\|ALL OK\|SOME" $O/dfslow_stress.log | cut -c1-300
fi
if has nopoll; then
  echo "== NOPOLL control (K2 does not wait: the DF check must turn DF OFF at the DF buckets, layer passes) $(date -u +%T)"
  $GR timeout 3000 $PY local_check.py o13/_local_o10i_nopoll.py --graph --cases "$C32;$C8;$C128" > $O/nopoll.log 2>&1; echo "nopoll exit $?"; grep "dfl check" $O/nopoll.log | cut -c1-400; tail -1 $O/nopoll.log
  echo "== NOPOLL with the DF check disabled (must FAIL: the polls are what keeps DF correct) $(date -u +%T)"
  $GR timeout 3000 $PY local_check.py o13/_local_o10i_nopoll_nocheck.py --graph --cases "$C32;$C8;$C128" > $O/nopoll_nocheck.log 2>&1; echo "nopoll+nocheck exit $? fails $(grep -c 'FAIL\|ERROR' $O/nopoll_nocheck.log)"
fi
if has san; then
  echo "== sanitizers (small; the GPU is shared) $(date -u +%T)"
  SC="batch 32, ctx 3000, layer full, page 1, spread agentic;batch 24, ctx 3000, layer sliding, page 1;batch 16, ctx 3000, layer full, page 1, spread agentic;batch 1, ctx 3000, layer sliding, q_len 8;batch 5, ctx 3000, layer full, page 1;batch 3, ctx 3000, layer full, page 1"
  $GR timeout 5400 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=moe_gemm $PY local_check.py $F --cases "$SC" > $O/san_racecheck_moe.log 2>&1; echo "racecheck exit $?"; grep "RACECHECK SUMMARY" $O/san_racecheck_moe.log
  $GR timeout 5400 $SAN --tool memcheck --kernel-name regex=moe $PY local_check.py $F --cases "$SC" > $O/san_memcheck_moe.log 2>&1; echo "memcheck exit $?"; grep "ERROR SUMMARY\|Invalid\|Program hit" $O/san_memcheck_moe.log | sort | uniq -c | head
  $GR timeout 5400 $SAN --tool synccheck --kernel-name regex=moe $PY local_check.py $F --cases "$SC" > $O/san_synccheck_moe.log 2>&1; echo "synccheck exit $?"; grep "ERROR SUMMARY" $O/san_synccheck_moe.log
fi
echo GATE DONE $(date -u +%T)
