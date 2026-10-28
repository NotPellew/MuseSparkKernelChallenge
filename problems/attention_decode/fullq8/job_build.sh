#!/usr/bin/env bash
# CPU lane: compile every phase-0 lab variant into the shared extension cache (no kernel launches).
set -uo pipefail
cd "$(dirname "$0")/../../.."
export MAX_JOBS=8
P=problems/attention_decode/fullq8/phase0.py
pids=()
for grp in "base base2" "nocomp noload" "noload2 noexp" "notr noexptr" "pvd2 stamp"; do
  python3 -u $P build --only $grp & pids+=($!)
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "BUILD_ALL rc=$rc"; exit $rc
