#!/usr/bin/env bash
# o12 local gate of cand_o10h_frozen.py / cand_o10h_cz_frozen.py (C1 = the o10g fix + fold + early prologue)
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
H=cand_o10h_frozen.py
HZ=cand_o10h_cz_frozen.py
O=o12/gate_h
mkdir -p $O
echo "== c1 unit (full) $(date -u +%T)"
$GR timeout 2400 $PY o12/c1_unit.py $H > $O/c1_unit_full.log 2>&1; echo "exit $?"; grep "^\[c1_unit\]\|^BAD" $O/c1_unit_full.log | tail -2
$GR timeout 3000 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=dec_kernel $PY o12/c1_unit.py $H --san > $O/san_racecheck_c1.log 2>&1; echo "racecheck exit $?"; grep "RACECHECK SUMMARY" $O/san_racecheck_c1.log
$GR timeout 3000 $SAN --tool memcheck --kernel-name regex=dec_kernel $PY o12/c1_unit.py $H --san > $O/san_memcheck_c1.log 2>&1; echo "memcheck exit $?"; grep "ERROR SUMMARY" $O/san_memcheck_c1.log; grep -c "Invalid __global__\|Invalid __shared__\|out of bounds\|misaligned" $O/san_memcheck_c1.log
echo "== plain: tests / scored / nearby, eager + graph $(date -u +%T)"
for set in tests scored nearby; do
  $GR timeout 2400 $PY local_check.py $H --graph --cases $set > $O/local_${set}.log 2>&1; echo "$set exit $? $(grep -c '^PASS' $O/local_${set}.log) pass $(grep -c '^FAIL\|^ERROR' $O/local_${set}.log) fail"
done
echo "== cz twin: tests + nearby, every cz config on $(date -u +%T)"
$GR timeout 1800 $PY o11/budget_sim_o11.py $HZ --scale 0 --cases tests,nearby --cz-nocores --tag cz_o10h > $O/cz_tests_nearby.log 2>&1; echo "cz exit $? $(grep -c '^PASS' $O/cz_tests_nearby.log) pass $(grep -c '^FAIL\|^ERROR' $O/cz_tests_nearby.log) fail"; grep -o "adopted.*" $O/cz_tests_nearby.log | head -1 | tr ' ' '\n' | grep -c "="
echo "== judge-like stress on the C1 shapes, 30 replays $(date -u +%T)"
C1S="batch 16, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 32, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625;batch 33, ctx 20000, layer full, spread mixed, page 1;batch 16, ctx 20000, layer full, spread mixed, dist soft, page 1;batch 1, ctx 3000, layer full;batch 24, ctx 60000, layer full, page 1, spread agentic, dist soft;batch 32, ctx 80000, layer full, page 16, spread agentic, dist soft;batch 8, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 64, ctx 20000, layer full, page 1, spread agentic;batch 12, ctx 9000, layer full, page 64, spread mixed;batch 40, ctx 4000, layer full, page 1, spread agentic, kv_scale 0.015625"
$GR timeout 5400 $PY o9/stress9h.py $H --reps 30 --seed 41000 --cases "$C1S" > $O/stress_o10h.log 2>&1; echo "stress exit $?"; grep -c "^OK" $O/stress_o10h.log; grep "^FAIL\|ALL OK\|SOME" $O/stress_o10h.log | cut -c1-300
echo GATE H DONE $(date -u +%T)
