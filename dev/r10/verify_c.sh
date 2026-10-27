#!/usr/bin/env bash
# local gate of cand_r10_c (r10_b + qkv1/qkv8 on lzk Z17 S3): exact one-hot sweeps of the frozen lzk entries,
# forced-frozen judge-like replays, gate, m>=65 smoke, sanitizers on lzk var 17 incl. S3
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
PY=.venv-judge/bin/python
C=${1:-dev/r10/cand_r10_c.py}; T=${2:-r10c}
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH R10_CAND=$PWD/$C
run() { local name=$1; shift; echo "=== $name $(date -u +%T)"; "$@" > dev/r10/${name}_${T}.log 2>&1; local rc=$?; echo "=== $name exit $rc $(date -u +%T)"; tail -2 dev/r10/${name}_${T}.log; }
run exact_lzk $PY dev/r9/exact_check.py $C --seeds 5151,1234 --quick
run replay $PY dev/r10/replay_r10.py $C --mock --force-frozen --reps 100
run gate $PY dev/r5/gate_r5.py $C --mock
run ltlocal $PY dev/r10/lt_local.py $C
run san_race_lzk env LZK_CORE=lzk_core_final.py LZK_SAN_VARS=17 compute-sanitizer --tool racecheck $PY dev/r10/san_lzk3.py
run san_mem_lzk env LZK_CORE=lzk_core_final.py LZK_SAN_VARS=17 compute-sanitizer --tool memcheck $PY dev/r10/san_lzk3.py
echo ALLDONE
