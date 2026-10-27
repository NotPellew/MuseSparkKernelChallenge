#!/usr/bin/env bash
# local gate of an r11 candidate. usage: dev/gpurun bash dev/r11/verify_r11.sh <cand.py> <tag> <lossless|routing|all>
#  lossless: the lossless-decode checks of the r10 gate (guard window, independent lskc decoder, lzk one-hot sweeps, adversarial)
#  routing : judge-like replays (all scored shapes + the nearby list, every layer, fresh inputs, cold L2, check on every replay) + routing
#            identity, the 9 judge tests + 260 nearby + graph (gate_r5), late build failures (each module and all), cold-cache prepare time
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
PY=.venv-judge/bin/python
mkdir -p /tmp/okc_cold_${2:-r11a}
C=${1:-dev/r11/cand_r11_a.py}; T=${2:-r11a}; WHAT=${3:-all}
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH R10_CAND=$PWD/$C
run() { local name=$1; shift; echo "=== $name $(date -u +%T)"; "$@" > dev/r11/${name}_${T}.log 2>&1; local rc=$?; echo "=== $name exit $rc $(date -u +%T)"; tail -2 dev/r11/${name}_${T}.log; }
if [[ $WHAT == lossless || $WHAT == all ]]; then
  run guard $PY dev/r10/guard_test.py $C
  run exact_cz7 $PY dev/r10/rv/exact_cz7.py --seeds 5151,1234 --sweep-seeds 5151
  run exact_lzk $PY dev/r9/exact_check.py $C --seeds 5151,1234 --quick
  run adv_lzk $PY dev/r9/adv_check.py $C
  run adv_cz7 $PY dev/r10/rv/adv_cz7.py
fi
if [[ $WHAT == routing || $WHAT == all ]]; then
  run replay $PY dev/r11/replay_r11.py $C --mock --force-frozen
  run gate $PY dev/r5/gate_r5.py $C --mock
  # late build failures: each CUDA module fails after 20 s, then all four at once (prepare must stay far below 300 s)
  run fail_lzk $PY dev/r11/replay_r11.py $C --mock --fail okc_lzk --fail-delay 20 --reps 6 --scored-reps 10 --no-extra --max-prepare 250
  run fail_lt $PY dev/r11/replay_r11.py $C --mock --fail okc_lt_ --fail-delay 20 --reps 6 --scored-reps 10 --no-extra --max-prepare 250
  run fail_lsk $PY dev/r11/replay_r11.py $C --mock --fail okc_lsk --fail-delay 20 --reps 6 --scored-reps 10 --no-extra --max-prepare 250
  run fail_rk $PY dev/r11/replay_r11.py $C --mock --fail okc_rk --fail-delay 20 --reps 6 --scored-reps 10 --no-extra --max-prepare 250
  run fail_all $PY dev/r11/replay_r11.py $C --mock --fail okc_lsk,okc_rk,okc_lzk,okc_lt_ --fail-delay 30 --reps 6 --scored-reps 10 --no-extra --max-prepare 250
  # cold caches: every build from scratch, as on the judge
  run cold env TMPDIR=/tmp/okc_cold_$T TORCH_EXTENSIONS_DIR=/tmp/okc_cold_ext_$T $PY dev/r11/replay_r11.py $C --mock --force-frozen --reps 4 --scored-reps 4 --no-extra --max-prepare 280
fi
echo ALLDONE
