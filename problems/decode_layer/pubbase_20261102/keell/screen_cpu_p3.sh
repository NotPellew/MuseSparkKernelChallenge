#!/bin/bash
set -eu
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
date -u
avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
echo "MemAvailable_kB=$avail MAX_JOBS=$MAX_JOBS"
test "$avail" -ge 10485760
test "$MAX_JOBS" = 1
root=problems/decode_layer/pubbase_20261102/keell
.venv/bin/python -B "$root/source_screen_p3.py"
.venv/bin/python -B "$root/host_launch_screen_p3.py"
.venv/bin/python -B "$root/semantic_screen_p3.py"
