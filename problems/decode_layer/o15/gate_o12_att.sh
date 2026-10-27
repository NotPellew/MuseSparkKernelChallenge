#!/usr/bin/env bash
# o15 local gate of the o12 attention port (5070 Ti, sm_120: SL2 native, WV9 emulation). Each step takes the GPU lock
# on its own (dev/gpurun). Local ratios are never an adoption.
#   port    o15/test_o12_att_local.py on the LAB file: SL2 variants vs base routes (UNR bitwise), graphs, PF bytes,
#           + the SL2 build time base vs port (PREP_EST_S delta)
#   sass    o15/sass_sl2.py: sm_90a SASS of every base SL2 kernel identical in the port (CPU-only builds)
#   lab     the LAB file's prepare with the in-prepare A/B ON (code path; local ratios meaningless) + scored cases
#   tests / scored / nearby / stress   local_check / o13/stress13.py on the FREEZE-ALL file (every row adopted)
#   san     compute-sanitizer memcheck / synccheck / racecheck (async off) on the SL2 port kernels, + racecheck of the
#           SL_SYNC_LOAD build (PIPE protocol), + a positive control (racecheck must report the injected hazard)
# usage: bash problems/decode_layer/o15/gate_o12_att.sh [stage ...]   env: LAB=<lab.py> ALL=<freeze-all.py>
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
export OKC_MEM=${OKC_MEM:-12G}
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
BASE=${BASE:-cand_o11a_cz_frozen.py}
LAB=${LAB:-o15/cand_o12att_lab_cz.py}
ALL=${ALL:-o15/cand_o12att_all.py}
O=${GATE_DIR:-o15/gate}
mkdir -p "$O"
stages=${*:-port sass lab tests scored nearby stress san}
has() { [[ " $stages " == *" $1 "* ]]; }

if has port; then
  echo "== port $(date -u +%T)"
  $GR timeout 2400 $PY o15/test_o12_att_local.py "$LAB" --build "$BASE" > "$O/port.log" 2>&1
  echo "port exit $? $(grep -c '^PASS' "$O/port.log") pass $(grep -c '^FAIL' "$O/port.log") fail"
  grep -E "^FAIL|BUILD|ALL OK|FAILED" "$O/port.log" | cut -c1-260
fi
if has sass; then
  echo "== sass sm_90a $(date -u +%T)"
  OKC_NOLOCK=1 $GR timeout 2400 $PY o15/sass_sl2.py "$BASE" "$LAB" > "$O/sass.log" 2>&1
  echo "sass exit $?"
  grep -E "^DIFF|^FAIL|^NEW|SASS ALL SAME|SASS .* DIFFER" "$O/sass.log" | cut -c1-200
fi
if has lab; then
  echo "== lab A/B code path $(date -u +%T)"
  $GR timeout 3600 $PY local_check.py "$LAB" --graph --cases "batch 1, ctx 80000, layer full, page 1, dist soft;batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft" > "$O/lab.log" 2>&1
  echo "lab exit $? rows $(grep -c '\[o12a\] RATIO' "$O/lab.log") adopt-line: $(grep '\[o12a\] ADOPT [a-z ]*$' "$O/lab.log" | tail -1)"
  grep -E "\[o12a\]|^PASS|^FAIL|prepare \(o12a\)" "$O/lab.log" | cut -c1-300
fi
if has tests; then
  echo "== tests $(date -u +%T)"
  $GR timeout 2400 $PY local_check.py "$ALL" --graph --cases tests > "$O/local_tests.log" 2>&1
  echo "tests exit $? $(grep -c '^PASS' "$O/local_tests.log") pass $(grep -c 'graph FAIL\|^FAIL\|^ERROR' "$O/local_tests.log") fail"
  grep -E "\[a9\]|\[plans\]" "$O/local_tests.log" | head -20 | cut -c1-260
fi
for set in scored nearby; do
  if has "$set"; then
    echo "== $set $(date -u +%T)"
    $GR timeout 2400 $PY local_check.py "$ALL" --graph --cases "$set" > "$O/local_${set}.log" 2>&1
    echo "$set exit $? $(grep -c '^PASS' "$O/local_${set}.log") pass $(grep -c 'graph FAIL\|^FAIL\|^ERROR' "$O/local_${set}.log") fail"
  fi
done
if has stress; then
  echo "== stress rdy==0 $(date -u +%T)"
  CASES=""
  for spec in "1 1 80000 sliding" "1 1 80000 full" "2 1 40000 full" "16 1 80000 sliding" "32 1 80000 sliding" "24 1 80000 sliding" "32 8 80000 sliding" "8 1 2047 sliding"; do
    set -- $spec
    s="batch $1, ctx $3, layer $4, page 1"
    [[ $2 == 8 ]] && s="$s, q_len 8"
    [[ $1 -gt 1 ]] && s="$s, spread agentic"
    CASES="$CASES$s, dist soft;"
  done
  CASES=${CASES%;}
  $GR timeout 7200 $PY o13/stress13.py "$ALL" --reps 30 --seed 32000 --cases "$CASES" > "$O/stress.log" 2>&1
  echo "stress exit $? ok-lines $(grep -c '^OK' "$O/stress.log") fail-lines $(grep -c '^FAIL' "$O/stress.log")"
  grep "^FAIL\|ALL OK\|SOME" "$O/stress.log" | cut -c1-300
fi
if has san; then
  echo "== sanitizers (SL2 port kernels) $(date -u +%T)"
  export O12T_QUICK=1
  for tool in memcheck synccheck; do
    $GR timeout 5400 $SAN --tool $tool --kernel-name regex=sl_ $PY o15/test_o12_att_local.py "$LAB" > "$O/san_${tool}.log" 2>&1
    echo "$tool exit $?"; grep "ERROR SUMMARY" "$O/san_${tool}.log"
  done
  $GR timeout 5400 $SAN --tool racecheck --racecheck-memcpy-async no --racecheck-report hazard --kernel-name regex=sl_ $PY o15/test_o12_att_local.py "$LAB" > "$O/san_racecheck.log" 2>&1
  echo "racecheck (async off) exit $?"; grep "RACECHECK SUMMARY" "$O/san_racecheck.log"
  O12T_SYNC_LOAD=1 $GR timeout 5400 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=sl_ $PY o15/test_o12_att_local.py "$LAB" > "$O/san_racecheck_sync.log" 2>&1
  echo "racecheck (SL_SYNC_LOAD build) exit $?"; grep "RACECHECK SUMMARY" "$O/san_racecheck_sync.log"
  O12T_SYNC_LOAD=1 O12T_POSCTL=1 $GR timeout 5400 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=sl_ $PY o15/test_o12_att_local.py "$LAB" > "$O/san_racecheck_posctl.log" 2>&1
  echo "racecheck positive control (must report hazards) exit $?"; grep "RACECHECK SUMMARY" "$O/san_racecheck_posctl.log"
fi
echo GATE DONE $(date -u +%T)
