#!/usr/bin/env bash
# o14 local gate of the o11a lab (5070 Ti). Each step takes the GPU lock on its own (dev/gpurun).
# O11_SKIP_LAB=1 skips the in-prepare A/B. Local ratios are not an adoption.
# usage: bash problems/decode_layer/o14/gate_o11a.sh [stage ...]
# stages: pair sass tests scored nearby stress san   (default: pair sass tests scored nearby stress)
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
export O11_SKIP_LAB=1
export OKC_MEM=${OKC_MEM:-12G}
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
F=${F:-o14/cand_o11a_lab.py}
O=${GATE_DIR:-o14/gate}
mkdir -p "$O"
stages=${*:-pair sass tests scored nearby stress}
has() { [[ " $stages " == *" $1 "* ]]; }

if has pair; then
  echo "== pair $(date -u +%T)"
  $GR timeout 3600 $PY o14/pair_o11.py > "$O/pair.log" 2>&1
  echo "pair exit $? $(grep -c '^PASS' "$O/pair.log") pass"
  grep -E "^PASS|^FAIL|ALL OK|SOME FAILED|self-test|prepare |direct " "$O/pair.log" | cut -c1-240
fi
if has sass; then
  echo "== sass sm_90a $(date -u +%T)"
  $GR timeout 1800 $PY o14/dump_sass.py "$F" > "$O/sass.log" 2>&1
  echo "sass exit $?"
  grep -E "SASS OK|SASS FAIL|^FAIL|wfirst|split " "$O/sass.log" | cut -c1-240
fi
if has tests; then
  echo "== tests $(date -u +%T)"
  $GR timeout 2400 $PY local_check.py "$F" --graph --cases tests > "$O/local_tests.log" 2>&1
  echo "tests exit $? $(grep -c '^PASS' "$O/local_tests.log") pass $(grep -c 'graph FAIL\|^FAIL\|^ERROR' "$O/local_tests.log") fail"
fi
for set in scored nearby; do
  if has "$set"; then
    echo "== $set $(date -u +%T)"
    $GR timeout 2400 $PY local_check.py "$F" --graph --cases "$set" > "$O/local_${set}.log" 2>&1
    echo "$set exit $? $(grep -c '^PASS' "$O/local_${set}.log") pass $(grep -c 'graph FAIL\|^FAIL\|^ERROR' "$O/local_${set}.log") fail"
  fi
done
if has stress; then
  echo "== stress rdy==0 $(date -u +%T)"
  CASES=""
  for l in sliding full; do
    for spec in "1 1 80000" "8 1 20000" "16 1 80000" "32 1 80000" "1 8 80000" "16 8 80000" "32 8 80000"; do
      set -- $spec
      s="batch $1, ctx $3, layer $l, page 1"
      [[ $2 == 8 ]] && s="$s, q_len 8"
      [[ $1 -gt 1 ]] && s="$s, spread agentic"
      CASES="$CASES$s, dist soft;"
    done
  done
  CASES=${CASES%;}
  $GR timeout 7200 $PY o13/stress13.py "$F" --reps 40 --seed 31000 --cases "$CASES" > "$O/stress.log" 2>&1
  echo "stress exit $? ok-lines $(grep -c '^OK' "$O/stress.log") fail-lines $(grep -c '^FAIL' "$O/stress.log")"
  grep "^FAIL\|ALL OK\|SOME" "$O/stress.log" | cut -c1-300
fi
if has san; then
  echo "== sanitizers $(date -u +%T)"
  SC="batch 32, ctx 3000, layer full, page 1, spread agentic;batch 1, ctx 3000, layer sliding, q_len 8;batch 16, ctx 3000, layer full, page 1, q_len 8, spread agentic"
  $GR timeout 5400 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=mkw $PY local_check.py "$F" --cases "$SC" > "$O/san_racecheck_mkw.log" 2>&1
  echo "racecheck exit $?"; grep "RACECHECK SUMMARY" "$O/san_racecheck_mkw.log"
  $GR timeout 5400 $SAN --tool memcheck --kernel-name regex=mkw $PY local_check.py "$F" --cases "$SC" > "$O/san_memcheck_mkw.log" 2>&1
  echo "memcheck exit $?"; grep "ERROR SUMMARY" "$O/san_memcheck_mkw.log"
  $GR timeout 5400 $SAN --tool synccheck --kernel-name regex=mkw $PY local_check.py "$F" --cases "$SC" > "$O/san_synccheck_mkw.log" 2>&1
  echo "synccheck exit $?"; grep "ERROR SUMMARY" "$O/san_synccheck_mkw.log"
fi
echo GATE DONE $(date -u +%T)
