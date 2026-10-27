#!/usr/bin/env bash
# one GPU-lock acquisition for the whole local gate of an r10 candidate (lskc + lzk + composition)
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
PY=.venv-judge/bin/python
C=${1:-dev/r10/cand_r10_a.py}
T=${2:-r10a}
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH R10_CAND=$PWD/$C
run() { local name=$1; shift; echo "=== $name $(date -u +%T)"; "$@" > dev/r10/${name}_${T}.log 2>&1; local rc=$?; echo "=== $name exit $rc $(date -u +%T)"; tail -2 dev/r10/${name}_${T}.log; }
run guard $PY dev/r10/guard_test.py $C
run exact_cz7 $PY dev/r10/rv/exact_cz7.py --seeds 5151,1234 --sweep-seeds 5151
run exact_lzk $PY dev/r9/exact_check.py $C --seeds 5151,1234 --quick
run adv_lzk $PY dev/r9/adv_check.py $C
run adv_cz7 $PY dev/r10/rv/adv_cz7.py
run replay $PY dev/r10/replay_r10.py $C --mock --force-frozen --reps 100
run gate $PY dev/r5/gate_r5.py $C --mock
run san_race compute-sanitizer --tool racecheck --racecheck-report all $PY dev/r10/rv/san_cz7_opus.py
run san_mem compute-sanitizer --tool memcheck $PY dev/r10/rv/san_cz7_opus.py
echo ALLDONE
