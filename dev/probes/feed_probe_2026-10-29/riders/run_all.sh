#!/usr/bin/env bash
# Rider runner (T3, KernelLab + T3 joint plan 20261029-1455): ONLY the T3 riders R1 (q/k/v readiness) and R2
# (handoff_probe_v2). Its own queue line AFTER Opus #1's opus-fp29-warm / opus-fp29-run (which run KernelLab's feed probe),
# so a rider failure cannot touch the main probe's results. One exclusive GPU job inside the judge container.
#   bash dev/probes/feed_probe_2026-10-29/riders/run_all.sh
# Fails loudly: exit 1 if any step returns non-zero, prints a Traceback / CUDA ERROR / FAIL line, a rider build spills, or
# a rider md5 does not match riders/MD5SUMS. Outputs: h200/results/feed_probe_2026-10-29/riders/ (never the probe's files).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
RD=dev/probes/feed_probe_2026-10-29/riders; OUT=h200/results/feed_probe_2026-10-29/riders
mkdir -p $OUT
FAIL=0
step() {   # step <name> <cmd...>: log to $OUT/<name>.log, show its tail, fail loudly
  local name=$1; shift
  echo "== $name $(date -u +%T)"
  "$@" > $OUT/$name.log 2>&1; local rc=$?
  tail -n 20 $OUT/$name.log
  if [ $rc != 0 ] || grep -qE "Traceback|CUDA ERROR|^FAIL" $OUT/$name.log; then echo "STEP $name FAILED rc=$rc"; FAIL=1; fi
  return 0
}
echo "RUN_ALL start $(date -u +%FT%TZ)"
(cd $RD && md5sum -c --quiet MD5SUMS) || { echo "RIDER MD5 MISMATCH vs riders/MD5SUMS"; exit 1; }

# riders: build on the box (the judge image's CUDA toolkit; no host shim needed there)
NVCC="$(python3 -c 'import torch.utils.cpp_extension as c; print(c.CUDA_HOME)')/bin/nvcc"
step build_r1 "$NVCC" -O3 -std=c++17 -gencode=arch=compute_90a,code=sm_90a -Xptxas -v -o $OUT/qkv_ready_probe $RD/qkv_ready_probe.cu
step build_r2 "$NVCC" -O3 -std=c++17 -gencode=arch=compute_90a,code=sm_90a -Xptxas -v -o $OUT/handoff_probe_v2 $RD/handoff_probe_v2.cu
grep -h "spill" $OUT/build_r1.log $OUT/build_r2.log | grep -v " 0 bytes spill stores, 0 bytes spill loads" && { echo "SPILLS in a rider build"; FAIL=1; }
if [ -x $OUT/qkv_ready_probe ] && [ -x $OUT/handoff_probe_v2 ]; then
  # R1: 3 fresh processes x 5 interleaved rounds x 20 replays per arm (cold-L2 read before every replay)
  for k in 1 2 3; do step r1_p$k timeout 300 $OUT/qkv_ready_probe 5; done
  # R2: 3 fresh processes x 60 replays per arm (interleaved batches of 20), then the 2000-replay changing-input soak
  for k in 1 2 3; do step r2_time_p$k timeout 300 $OUT/handoff_probe_v2 time 60; done
  step r2_soak timeout 300 $OUT/handoff_probe_v2 soak 2000
else
  echo "rider binaries missing: riders skipped"; FAIL=1
fi
grep -h "R1_DECISION\|^DELTA\|^ARM \|STAMP_AA\|R2_TIME\|R2_TABS\|R2_SOAK" $OUT/r1_p*.log $OUT/r2_*.log 2>/dev/null | tee $OUT/summary.txt
echo "RUN_ALL DONE $(date -u +%FT%TZ) fail=$FAIL"
exit $FAIL
