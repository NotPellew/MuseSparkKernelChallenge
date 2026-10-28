#!/usr/bin/env bash
# Exclusive lane: phase-0 ablation timing + stamps (phase0.py run), then ncu --set full (source counters) on
# base and pvd2 for b32 / b16 full q_len 8. Results in problems/attention_decode/fullq8/results/.
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=problems/attention_decode/fullq8/phase0.py
R=problems/attention_decode/fullq8/results
mkdir -p $R
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader
python3 -u $P run --reps 30 --stamp-reps 5 || exit 1
NCU=""
for c in /usr/local/cuda/bin/ncu /usr/local/cuda-*/bin/ncu /opt/nvidia/nsight-compute/*/ncu; do [[ -x "$c" ]] && { NCU=$c; break; }; done
[[ -n "$NCU" ]] || { echo "NO_NCU"; exit 0; }
$NCU --version | tail -1
for v in base pvd2; do for sh in 1 0; do
  n=$R/ncu_${v}_s${sh}
  $NCU --profile-from-start off --target-processes all --clock-control none --cache-control all \
       --kernel-name-base demangled --kernel-name regex:attn_kernel --launch-count 1 --set full --import-source on \
       -f -o $n python3 -u $P ncu --variant $v --shape $sh > $n.log 2>&1
  echo "NCU $v s$sh rc=$? $(grep -c ERR_NVGPUCTRPERM $n.log) perm-errors"
  $NCU -i $n.ncu-rep --page details > $n.details.txt 2>&1
  $NCU -i $n.ncu-rep --page source --print-source sass --csv > $n.sass.csv 2>&1
  $NCU -i $n.ncu-rep --page raw --csv > $n.raw.csv 2>&1
done; done
echo PHASE0_JOB_DONE
