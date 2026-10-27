#!/usr/bin/env bash
# local gate of a frozen r10 file that adds LT (and maybe zg) to r10_a: smoke m 65..256 + gate + forced-frozen replays
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
PY=.venv-judge/bin/python
C=$1; T=$2
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH R10_CAND=$PWD/$C
run() { local name=$1; shift; echo "=== $name $(date -u +%T)"; "$@" > dev/r10/${name}_${T}.log 2>&1; local rc=$?; echo "=== $name exit $rc $(date -u +%T)"; tail -2 dev/r10/${name}_${T}.log; }
run ltlocal $PY dev/r10/lt_local.py $C
run gate $PY dev/r5/gate_r5.py $C --mock
run replay $PY dev/r10/replay_r10.py $C --mock --force-frozen --reps 50
echo ALLDONE
