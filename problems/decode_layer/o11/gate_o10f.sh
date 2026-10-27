#!/usr/bin/env bash
# o11 local gate of cand_o10f_frozen.py (5070 Ti, one GPU-lock hold): dev/gpurun bash problems/decode_layer/o11/gate_o10f.sh
set -u
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
SAN=/usr/local/cuda-13.4/bin/compute-sanitizer
F=cand_o10f_frozen.py
O=o11/gate
mkdir -p $O
echo "== stress $(date -u +%T)"
# judge-like: graph captured once, fresh input + L2 flush + full reference check every replay; the changed buckets
# (T16 DF off: T9..T16; T32 on DFL: T17..T32) at scored + nearby shapes, plus one shape per unchanged bucket
C16="batch 16, ctx 80000, layer sliding, page 1, dist soft;batch 16, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 9, ctx 3000, layer sliding, page 1;batch 12, ctx 9000, layer full, page 64, spread mixed;batch 2, ctx 50000, layer full, page 1, q_len 8, dist soft"
C32="batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft;batch 32, ctx 80000, layer full, page 1, spread agentic, dist soft;batch 17, ctx 3000, layer full, page 1;batch 24, ctx 40000, layer sliding, page 1, spread agentic, dist soft;batch 3, ctx 20000, layer sliding, page 16, q_len 8;batch 4, ctx 30000, layer full, page 1, q_len 8, kv_scale 0.015625;batch 32, ctx 2000, layer full, page 1, kv_scale 0.015625"
COTH="batch 1, ctx 80000, layer sliding, page 1, q_len 8, dist soft;batch 16, ctx 80000, layer full, page 1, q_len 8, spread agentic, dist soft;batch 32, ctx 80000, layer sliding, page 1, q_len 8, spread agentic, dist soft;batch 40, ctx 4000, layer full, page 1, spread agentic, kv_scale 0.015625"
timeout 3000 $PY o9/stress9h.py $F --reps 60 --cases "$C16;$C32;$COTH" > $O/stress_o10f.log 2>&1; echo "stress exit $?"; tail -1 $O/stress_o10f.log
echo "== DFSLOW / NOPOLL $(date -u +%T)"
timeout 1800 $PY local_check.py o11/_local_o10f_slow.py --graph --cases "$C32;batch 16, ctx 80000, layer full, page 1, spread agentic, dist soft" > $O/dfslow_o10f.log 2>&1; echo "dfslow exit $?"; grep "dfl check" $O/dfslow_o10f.log | cut -c1-200; tail -1 $O/dfslow_o10f.log
timeout 1800 $PY o9/stress9h.py o11/_local_o10f_slow.py --reps 30 --cases "$C32" > $O/dfslow_stress_o10f.log 2>&1; echo "dfslow stress exit $?"; tail -1 $O/dfslow_stress_o10f.log
timeout 1800 $PY local_check.py o11/_local_o10f_nopoll.py --graph --cases "$C32" > $O/nopoll_o10f.log 2>&1; echo "nopoll exit $? (DF check must turn T32 DF OFF, layer passes)"; grep "dfl check" $O/nopoll_o10f.log | cut -c1-300; tail -1 $O/nopoll_o10f.log
timeout 1800 $PY local_check.py o11/_local_o10f_nopoll_nocheck.py --graph --cases "$C32" > $O/nopoll_nocheck_o10f.log 2>&1; echo "nopoll+nocheck exit $? (must FAIL: the polls are what keeps T32 DF correct)"; grep -c "^FAIL\|^ERROR" $O/nopoll_nocheck_o10f.log
echo "== sanitizers $(date -u +%T)"
SC="batch 32, ctx 3000, layer full, page 1, spread agentic;batch 24, ctx 3000, layer sliding, page 1;batch 16, ctx 3000, layer full, page 1, spread agentic"
timeout 3000 $SAN --tool racecheck --racecheck-report hazard --kernel-name regex=moe_gemm $PY local_check.py $F --cases "$SC" > $O/san_racecheck_moe_o10f.log 2>&1; echo "racecheck exit $?"; grep "RACECHECK SUMMARY" $O/san_racecheck_moe_o10f.log
timeout 3000 $SAN --tool memcheck --kernel-name regex=moe $PY local_check.py $F --cases "$SC" > $O/san_memcheck_moe_o10f.log 2>&1; echo "memcheck exit $?"; grep "ERROR SUMMARY\|Invalid\|Program hit" $O/san_memcheck_moe_o10f.log | sort | uniq -c | head
echo "== cz twin: tests + nearby, eager + graph, every cz config on (CZ_CORES off locally) $(date -u +%T)"
timeout 1800 $PY o11/budget_sim_o11.py cand_o10f_cz_frozen.py --scale 0 --cases tests,nearby --cz-nocores --tag cz_tests_nearby > $O/cz_tests_nearby.log 2>&1; echo "cz exit $? $(grep -c '^PASS' $O/cz_tests_nearby.log) pass"; grep "adopted" $O/cz_tests_nearby.log | cut -c1-250
echo GATE DONE $(date -u +%T)
