#!/usr/bin/env bash
# Shared lane (correctness only): reference gate (tests + scored + nearby, eager + graph) and the changing-input soak.
#   bash job_gate.sh CAND.py
set -uo pipefail
cd "$(dirname "$0")/../../.."
G=problems/attention_decode/fullq8/gate_fq8.py
python3 -u $G "$1" --mode reference || exit 1
python3 -u $G "$1" --mode soak --reps 2000 || exit 1
echo GATE_JOB_OK
