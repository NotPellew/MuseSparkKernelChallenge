#!/usr/bin/env bash
# One-off release of the 2026-10-29 long batch (Yannic: "After KernelLab's review"; KernelLab reviews the list
# to_kernellab/20261029-1936_LONG_BATCH_review_request.md). From the repo root: bash h200/release_long_2026-10-29.sh
# KernelLab 29zp split: stack8e runs only smoke + def-gate -> def-ab now; the ON soak tail (on-gate/judge/b2bv1f/san)
# and the OFF chain stay #HOLD for a later window, only if def-ab wins (CI low > 0).
# 1 lift HOLD_START + start (one attempt) -> 2 push the MoE r2b builds -> 3 unhold ONLY the labels below -> 4 flush
# -> 5 map labels to job ids -> 6 batch_watch (independent groups; fetch every results dir; re-arm HOLD_START; stop).
set -uo pipefail
cd "$(dirname "$0")/.."
Q=h200/next_window/queue.txt
GRP=( "opus-s8d2-def-ab" "opus-s8d-nsys" "opus-s8d-ncu"
      "opus-s8e-smoke"
      "opus-s8e-def-gate opus-s8e-def-ab"
      "opus-r2b-hl" "opus-r2b-ncu" "opus-r2b-wgs" )
RDIRS="h200/results/long_2026-10-29,h200/results/s8d_def_ab,h200/results/s8d_nsys,h200/results/s8d_ncu,h200/results/s8e_on_gate,h200/results/s8e_def_gate,h200/results/s8e_def_ab,h200/results/round2b_opus1"
now() { date -u +%Y-%m-%dT%H:%M:%S+00:00; }
echo "$(now) capacity: $(timeout 60 python3 h200/capacity_ok.py 2>&1 | tail -1)"
rm -f h200/HOLD_START
echo "$(now) orchestrator: HOLD_START removed for the long batch ONLY (labels in h200/release_long_2026-10-29.sh)" >> h200/results/vmctl.log
timeout 900 bash h200/devbox_ensure.sh 2>&1 | tail -3; rc=${PIPESTATUS[0]}
if [[ $rc != 0 ]]; then touch h200/HOLD_START; echo "$(now) start failed (devbox_ensure rc=$rc): HOLD_START re-armed, nothing released" | tee -a h200/results/vmctl.log; exit 1; fi
timeout 900 env LOCALWARM_NOPUSH=0 bash dev/tools/localwarm.sh problems/moe_w4a16/round2/warm_r2b.py all 2>&1 | tail -1
for g in "${GRP[@]}"; do for l in $g; do
  n=$(grep -c -E "^#HOLD [+]?${l}\|" "$Q"); [[ $n == 1 ]] || { echo "label $l found $n times as #HOLD: abort"; touch h200/HOLD_START; bash h200/vmctl.sh stop; exit 1; }
  sed -i -E "s/^#HOLD ([+]?${l}\|)/\1/" "$Q"
done; done
echo "$(now) pending after unhold: $(grep -c -v -E '^\s*(#|$)' "$Q")"
bash h200/next_window_flush.sh
ARGS=(); first=1
for g in "${GRP[@]}"; do
  (( first )) || ARGS+=(--); first=0
  for l in $g; do
    # the NEWEST #QUEUED line for the label (2026-10-29: the first match picked an old 0635 for opus-s8d2-def-ab)
    id=$(awk -v L="$l" '$1 == "#QUEUED" { lab = $4; sub(/^[+]/, "", lab); sub(/\|.*/, "", lab); if (lab == L) id = $2 } END { print id }' "$Q")
    [[ -n "$id" ]] || { echo "no #QUEUED id for $l: abort watch (jobs may be queued: check!)"; exit 1; }
    ARGS+=("$id")
  done
done
echo "$(now) watch: ${ARGS[*]}"
# detached, so a T3 / Claude restart cannot kill the watcher (2026-10-29 18:5xZ): it still fetches and stops the VM
setsid nohup bash h200/batch_watch.sh "$RDIRS" "${ARGS[@]}" > h200/results/long_2026-10-29/watch.log 2>&1 < /dev/null &
echo "$(now) watcher detached (pid $!), log h200/results/long_2026-10-29/watch.log"
