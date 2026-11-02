#!/bin/bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
date -u
avail=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
echo "MemAvailable_kB=$avail MAX_JOBS=$MAX_JOBS"
test "$avail" -ge 10485760 || exit 1
test "$MAX_JOBS" = 1 || exit 1
root=problems/decode_layer/pubbase_20261102/keell
.venv/bin/python -B "$root/stock_screen_p3.py" > "$root/preflight_p3.log" 2>&1
stock_rc=$?
echo "stock_preflight_rc=$stock_rc"
.venv/bin/python -B "$root/extra_screen_p3.py" "$root/cand_keell_p3.py" > "$root/extra_preflight_p3.log" 2>&1
extra_rc=$?
echo "expanded_screen_rc=$extra_rc"
exit $((stock_rc || extra_rc))
