#!/bin/bash
set -eu
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
date -u
avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
echo "MemAvailable_kB=$avail MAX_JOBS=$MAX_JOBS"
test "$avail" -ge 10485760
.venv/bin/python problems/decode_layer/pubbase_20261102/keell/extra_screen.py "${1:-problems/decode_layer/pubbase_20261102/keell/cand_keell_p.py}"
