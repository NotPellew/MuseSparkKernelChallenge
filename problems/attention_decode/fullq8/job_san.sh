#!/usr/bin/env bash
# Shared lane: compute-sanitizer memcheck / synccheck / racecheck on the flat q_len 8 kernel, candidate AND base
# (the base's known upstream flat-kernel barrier report is the reference: the candidate must not add to it).
#   bash job_san.sh CAND.py OUTDIR
set -uo pipefail
cd "$(dirname "$0")/../../.."
G=problems/attention_decode/fullq8/gate_fq8.py
B=problems/attention_decode/rebase/cand_vj_hard3.py
O=$2; mkdir -p $O
CS=""; for c in /usr/local/cuda/bin/compute-sanitizer /usr/local/cuda-*/bin/compute-sanitizer; do [[ -x $c ]] && { CS=$c; break; }; done
[[ -n $CS ]] || { echo NO_SANITIZER; exit 1; }
for tool in memcheck synccheck racecheck; do
  for side in cand base; do
    f=$1; [[ $side == base ]] && f=$B
    extra=(); [[ $tool == racecheck ]] && extra=(--racecheck-memcpy-async no)
    $CS --tool $tool "${extra[@]}" --kernel-name regex=attn_kernel --print-limit 60 python3 -u $G "$f" --mode san > $O/${tool}_${side}.log 2>&1
    rc=$?
    echo "SAN $tool $side rc=$rc $(grep -E 'ERROR SUMMARY|RACECHECK SUMMARY' $O/${tool}_${side}.log | tail -1) gate=$(grep -c GATE_ALL_OK $O/${tool}_${side}.log)"
    grep -oE 'at (0x[0-9a-f]+ in )?[^ ]*attn_kernel[^ ]*\+0x[0-9a-f]+|\+0x[0-9a-f]+ in attn_kernel[^ ]*' $O/${tool}_${side}.log | sort | uniq -c | head -8
  done
done
echo SAN_JOB_DONE
