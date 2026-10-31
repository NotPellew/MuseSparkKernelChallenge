#!/usr/bin/env bash
# Window C, unlocked first job (both variants): the cheap checks that decide whether the locked part (the falsifier) can run at all.
# Box job, repo root inside okc_dev. Exit 0 only if shard62 (DONE, 62 layers) and the reviewed serving files are present. release_locked.sh
# reads this job's end state: not rc 0 => the lock is never taken.   bash h200/spec/windowC/pc_preflight.sh
# The overlay is only reported: the falsifier lines call make_overlay.py themselves (about a minute) when it is missing.
set -uo pipefail
cd "$(dirname "$0")/../../.."
R=serving/rehearsal_2026-10-30; W=h200/spec/windowC; RH=${RH_CACHE:-/okc_cache/rh}
OUT=h200/results/power_cap_1400; mkdir -p "$OUT"
rc=0
{
  echo "PCW_PREFLIGHT start $(date -u +%FT%TZ) host $(hostname)"
  md5sum -c --quiet "$R/MD5SUMS" && echo "ok   rehearsal MD5SUMS" || { echo "FAIL rehearsal MD5SUMS (stale sync?)"; rc=1; }
  ( cd $W && md5sum -c --quiet MD5SUMS ) && echo "ok   windowC MD5SUMS" || { echo "FAIL windowC MD5SUMS (stale sync?)"; rc=1; }
  if [[ -f $RH/shard62/DONE ]] && grep -q "layers=62 " "$RH/shard62/DONE"; then echo "ok   $RH/shard62/DONE: $(cat $RH/shard62/DONE | head -c 200)"
  else echo "FAIL no complete $RH/shard62 (needs jobs.sh prep, ~1 h: this window cannot run the falsifier)"; rc=1; fi
  pm=$(md5sum "$R/out/patch_c1b.diff" | cut -c1-8)
  [[ -d $RH/overlay/$pm/python ]] && echo "ok   overlay $RH/overlay/$pm" || echo "warn overlay $RH/overlay/$pm missing: the falsifier lines will build it (~1 min)"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | grep -q . && { echo "FAIL GPU not idle"; nvidia-smi; rc=1; } || echo "ok   GPU idle"
  nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,power.draw,power.limit,clocks_event_reasons.active --format=csv
  df -BG "$RH" | tail -1
  python3 -c "import torch; print('torch', torch.__version__)" 2>&1 | tail -1
  echo "PCW_PREFLIGHT rc=$rc $(date -u +%FT%TZ)"
  exit $rc
} 2>&1 | tee "$OUT/preflight.txt"
exit "${PIPESTATUS[0]}"   # the block exits with $rc (a pipeline subshell cannot set the parent's rc)
