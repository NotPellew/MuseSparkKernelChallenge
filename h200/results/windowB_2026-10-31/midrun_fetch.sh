#!/usr/bin/env bash
# Mid-run fetch of window B's early result dirs (merged results plan + KernelLab 0036 conditions): runs only while M1
# (ncu, no clean timing) is on the box, read-only, niced on both ends, bandwidth-capped; start / stop UTC logged.
cd "$(dirname "$0")/../../.."
LOG=h200/results/windowB_2026-10-31/midrun_fetch.log
echo "FETCH START $(date -u +%FT%TZ) (box job running: $(timeout 60 bash h200/remote_dev.sh jobs okc-h200p 2>/dev/null | awk '$2=="running"{print $1}' | tr '\n' ' '))" | tee -a $LOG
for d in s8d_def_gate s10v_def_ab s10_on_gate s10_off_gate s10_skew f1_spans; do
  nice -n 19 ionice -c3 timeout 600 rsync -a --bwlimit=20000 --rsync-path="nice -n 19 ionice -c3 rsync" \
    okc-h200p:/home/okc/MuseSparkKernelChallenge/h200/results/$d/ h200/results/$d/ 2>&1 | tail -2 | tee -a $LOG
  echo "  $d rc=${PIPESTATUS[0]} $(date -u +%T)" | tee -a $LOG
done
echo "FETCH STOP $(date -u +%FT%TZ) (box job running: $(timeout 60 bash h200/remote_dev.sh jobs okc-h200p 2>/dev/null | awk '$2=="running"{print $1}' | tr '\n' ' '))" | tee -a $LOG
