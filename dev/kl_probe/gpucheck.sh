#!/usr/bin/env bash
# kl_probe: idle check before a GPU run (compute processes + utilization + lock), prints a one-line verdict
date '+%H:%M:%S %Z'
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
c=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
echo "compute apps: ${c:-none}"
if flock -n /tmp/okc_gpu.lock true; then echo "lock: free"; else echo "lock: HELD"; exit 1; fi
[[ -z "$c" ]] || exit 1
