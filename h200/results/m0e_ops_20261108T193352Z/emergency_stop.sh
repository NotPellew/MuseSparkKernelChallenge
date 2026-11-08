#!/usr/bin/env bash
set -uo pipefail
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
exec >>/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T193352Z/emergency_stop.log 2>&1
date -u
cp -p /home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0e_ops_20261108T193352Z/hold_original h200/HOLD_START
timeout 180 bash h200/vmctl.sh stop
timeout 60 bash h200/vmctl.sh status
date -u
