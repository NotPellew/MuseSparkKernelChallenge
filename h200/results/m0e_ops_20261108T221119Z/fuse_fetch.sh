#!/usr/bin/env bash
# Invoked by independent fuse BEFORE stop; best effort, no secret/weight paths. 15-s outer cap in fuse.
set -euo pipefail
ops="$(cd "$(dirname "$0")" && pwd)"
[[ -f "$ops/remote_operator_path" ]] || exit 0
op=$(cat "$ops/remote_operator_path")
[[ "$op" =~ ^/home/okc/m0e_ops_[A-Za-z0-9]+$ ]] || exit 2
mkdir -p "$ops/fuse_recovery/operator"
rsync -az --max-size=200000000 --include='*/' --include='*.json' --include='*.txt' --include='*.log' --include='*.exitcode' --exclude='*' \
 -e 'ssh -o BatchMode=yes -o ConnectTimeout=3' "okc-h200p:$op/" "$ops/fuse_recovery/operator/" || true
# Exact result path comes from local operator receipt, written on first successful discovery.
if [[ -f "$ops/result_dir.txt" ]]; then rel=$(cat "$ops/result_dir.txt")
else
 remote_result=$(ssh -o BatchMode=yes -o ConnectTimeout=3 okc-h200p "cat '$op/results_path'" 2>/dev/null) || exit 0
 rel=${remote_result#/home/okc/MuseSparkKernelChallenge/}
fi
[[ "$rel" =~ ^h200/results/m0e_[0-9TZ]+_[A-Za-z0-9]+$ ]] || exit 2
mkdir -p "$ops/fuse_recovery/results"
rsync -az --rsync-path='sudo -n rsync' --max-size=200000000 --include='*/' --include='*.json' --include='*.log' --include='*.txt' --include='*.rc' --exclude='*' \
 -e 'ssh -o BatchMode=yes -o ConnectTimeout=3' "okc-h200p:/home/okc/MuseSparkKernelChallenge/$rel/" "$ops/fuse_recovery/results/"
