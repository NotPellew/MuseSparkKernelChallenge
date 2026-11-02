#!/bin/bash
set -eu
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
date -u
avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
echo "MemAvailable_kB=$avail MAX_JOBS=$MAX_JOBS"
test "$avail" -ge 10485760
test "$MAX_JOBS" = 1
.venv/bin/python -B problems/decode_layer/pubbase_20261102/keell/semantic_screen_p2.py
.venv/bin/python -B problems/decode_layer/pubbase_20261102/keell/p2_triton_screen.py
