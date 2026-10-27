#!/usr/bin/env bash
# o12 local gate of cand_o10g_frozen.py / cand_o10g_cz_frozen.py (5070 Ti): bash problems/decode_layer/o12/gate_o10g.sh
# (each step is its own dev/gpurun job, so the GPU lock is released between steps)
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
GR=../../dev/gpurun
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
G=cand_o10g_frozen.py
GZ=cand_o10g_cz_frozen.py
O=o12/gate
mkdir -p $O
echo "== c1 unit (full: 84 cases x 5 configs) $(date -u +%T)"
$GR timeout 2400 $PY o12/c1_unit.py $G > $O/c1_unit_full.log 2>&1; echo "exit $?"; grep "^\[c1_unit\]\|^BAD" $O/c1_unit_full.log | tail -3
echo "== sanitizers on c1 dec_kernel $(date -u +%T)"
$GR timeout 3000 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=dec_kernel $PY o12/c1_unit.py $G --san > $O/san_racecheck_c1.log 2>&1; echo "racecheck exit $?"; grep "RACECHECK SUMMARY\|^\[c1_unit\]" $O/san_racecheck_c1.log
$GR timeout 3000 $SAN --tool memcheck --kernel-name regex=dec_kernel $PY o12/c1_unit.py $G --san > $O/san_memcheck_c1.log 2>&1; echo "memcheck exit $?"; grep "ERROR SUMMARY\|^\[c1_unit\]" $O/san_memcheck_c1.log
$GR timeout 3000 $SAN --tool synccheck --kernel-name regex=dec_kernel $PY o12/c1_unit.py $G --san > $O/san_synccheck_c1.log 2>&1; echo "synccheck exit $?"; grep "ERROR SUMMARY\|^\[c1_unit\]" $O/san_synccheck_c1.log
echo "== plain: tests / scored / nearby, eager + graph $(date -u +%T)"
for set in tests scored nearby; do
  $GR timeout 2400 $PY local_check.py $G --graph --cases $set > $O/local_${set}.log 2>&1; echo "$set exit $? $(grep -c '^PASS' $O/local_${set}.log) pass $(grep -c '^FAIL\|^ERROR' $O/local_${set}.log) fail"
done
echo "== cz twin: tests + nearby, eager + graph, every cz config on (CZ_CORES off locally) $(date -u +%T)"
$GR timeout 1800 $PY o11/budget_sim_o11.py $GZ --scale 0 --cases tests,nearby --cz-nocores --tag cz_o10g > $O/cz_tests_nearby.log 2>&1; echo "cz exit $? $(grep -c '^PASS' $O/cz_tests_nearby.log) pass $(grep -c '^FAIL\|^ERROR' $O/cz_tests_nearby.log) fail"; grep "adopted" $O/cz_tests_nearby.log | cut -c1-250
echo "== judge-like stress: scored 12 + C1 nearby 10, 30 replays each $(date -u +%T)"
SC=""
for q in "" ", q_len 8"; do for b in 1 16 32; do for l in sliding full; do
  sp=""; [ $b -gt 1 ] && sp=", spread agentic"
  SC="$SC;batch $b, ctx 80000, layer $l, page 1$q$sp, dist soft"
done; done; done
C1N="batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625;batch 33, ctx 20000, layer full, spread mixed, page 1;batch 16, ctx 20000, layer full, spread mixed, dist soft, page 1;batch 1, ctx 3000, layer full;batch 24, ctx 60000, layer full, page 1, spread agentic, dist soft;batch 32, ctx 80000, layer full, page 16, spread agentic, dist soft;batch 8, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 64, ctx 20000, layer full, page 1, spread agentic;batch 12, ctx 9000, layer full, page 64, spread mixed;batch 40, ctx 4000, layer full, page 1, spread agentic, kv_scale 0.015625"
$GR timeout 5400 $PY o9/stress9h.py $G --reps 30 --seed 31000 --cases "${SC#;};$C1N" > $O/stress_o10g.log 2>&1; echo "stress exit $?"; grep -c "^OK" $O/stress_o10g.log; grep "^FAIL\|ALL OK\|SOME" $O/stress_o10g.log | cut -c1-300
echo GATE DONE $(date -u +%T)
