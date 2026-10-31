#!/usr/bin/env bash
# Window C, the D2 probe (power_merge.md D2, KernelLab 31c): ourswgs at c32 under the host SM lock, 4 turns (~75 s busy), then the validity
# rule of study (c) applied to it. Box job, repo root inside okc_dev. The lock is set by the HOST (release_locked.sh) BEFORE this job starts.
#   bash h200/spec/windowC/pc_probe.sh 1400          -> h200/results/power_cap_1400/probe/{ourswgs/,verdict.json}
# Exit 0 whenever a verdict was computed (VALID or INVALID is a result, not a failure); non-zero = no verdict (server did not start, files missing).
set -uo pipefail
cd "$(dirname "$0")/../../.."
L=${1:?lock MHz}; R=serving/rehearsal_2026-10-30; RH=${RH_CACHE:-/okc_cache/rh}
O=h200/results/power_cap_$L/probe; mkdir -p "$O"; rm -rf "$O/ourswgs" "$O/verdict.json"
echo "PCW_PROBE lock=$L start $(date -u +%FT%TZ)"
md5sum -c --quiet "$R/MD5SUMS" || { echo "PCW_PROBE_FAIL md5 vs $R/MD5SUMS"; exit 10; }
nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw --format=csv | tee "$O/clock_before.txt"
pm=$(md5sum "$R/out/patch_c1b.diff" | cut -c1-8)
python3 "$R/make_overlay.py" --patch "$R/out/patch_c1b.diff" --out "$RH/overlay/$pm" || { echo "PCW_PROBE_FAIL overlay"; exit 15; }
export RH_TREE="$RH/overlay/$pm/python"
python3 -u "$R/rehearse.py" --model "$RH/shard62" --arm ourswgs --rungs 32 --turns 4 --prompt 4096 --out "$O" \
    --startup-timeout 900 --deadline 1020 --trace-wait 30 --prewarm
echo "PCW_PROBE rehearse rc=$?"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active,power.draw --format=csv | tee "$O/clock_after.txt"
python3 -I h200/spec/windowC/lockvalid.py probe "$O" --lock "$L" --rungs 32 --out "$O/verdict.json"
rc=$?
echo "PCW_PROBE lockvalid rc=$rc $(date -u +%FT%TZ)"
exit $rc
