#!/usr/bin/env bash
# sanitizer gate for the wsk kernels (r20): racecheck exact + two racecheck positive controls (WSK_CTRL 1 / 2) +
# memcheck + synccheck, filtered to the wsk kernels (--kernel-name regex=wsk); everything else runs uninstrumented.
# Raw sanitizer output of every section goes to $RAW (default /tmp/gate_san_wsk_raw); the section summaries below grep it.
# usage (from problems/moe_w4a16):  OKC_MEM=12G ../../dev/gpurun bash r20/gate_san_wsk.sh 2>&1 | tee r20/logs/gate_san_wsk.log
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge/problems/moe_w4a16
export CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:$PATH
PY=/home/yannic/Documents/Repos/MuseSparkKernelChallenge/.venv-judge/bin/python
CS="compute-sanitizer --print-limit 3 --kernel-name regex=wsk"
MOD=r20/cand_r20_dev.py
DRV=r20/san_wsk.py
RAW=${RAW:-/tmp/gate_san_wsk_raw}
mkdir -p "$RAW"
export WSV="[(4,4,1,3,16,1,0,1),(2,2,2,3,16,1,0,1),(2,1,2,3,32,1,0,1),(4,4,1,3,16,1,0,0),(2,1,2,3,32,1,0,0)]"
IT="8:normal:0:(4,4,1,3,16,1,0,1);16:skewed:1:(2,2,2,3,16,1,0,1):(4,4,1,3,16,1,0,0);33:normal:1:(2,1,2,3,32,1,0,1):(2,1,2,3,32,1,0,0)"
CIT="16:normal:0:(2,2,2,3,16,1,0,1)"
# lines that matter: the driver's per-item lines + summary, the sanitizer's summaries and any python error
KEEP='^bs[0-9]\|SAN_WSK_SUMMARY\|RACECHECK SUMMARY\|ERROR SUMMARY\|Traceback\|Error\|assert\|killed\|Killed'
rc() {  # rc <name> <WSK_CTRL> <items> <sanitizer args...>
  local name=$1 ctrl=$2 items=$3; shift 3
  date +%T
  WSK_SPIN=31 WSK_CTRL=$ctrl timeout 3000 $CS "$@" $PY $DRV $MOD "$items" > "$RAW/$name.txt" 2>&1
  echo "exit=$? (raw: $RAW/$name.txt)"
  grep "$KEEP" "$RAW/$name.txt" | head -20
  date +%T
}
echo "=== 1. racecheck exact, 3 items (expect 0 hazards, ok=True, rdy=0)"
rc racecheck_exact 0 "$IT" --tool racecheck --racecheck-report hazard
echo "=== 2. racecheck POSITIVE CONTROL WSK_CTRL=1 (consumers release a ring stage before reading it; expect hazards and/or ok=False)"
rc racecheck_ctrl1 1 "$CIT" --tool racecheck --racecheck-report hazard
echo "=== 3. racecheck POSITIVE CONTROL WSK_CTRL=2 (x producers signal before their cp.async landed; expect hazards and/or ok=False)"
rc racecheck_ctrl2 2 "$CIT" --tool racecheck --racecheck-report hazard
echo "=== 4. memcheck exact (expect 0 errors)"
rc memcheck_exact 0 "$IT" --tool memcheck
echo "=== 5. synccheck exact (expect 0 errors)"
rc synccheck_exact 0 "$IT" --tool synccheck
echo GATE_SAN_WSK_DONE
