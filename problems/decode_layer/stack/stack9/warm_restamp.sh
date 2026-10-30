#!/usr/bin/env bash
# First line of the decode window (orchestrator 2026-10-30): a decode warm-up, then the same-run re-stamp.
#   bash problems/decode_layer/stack/stack9/warm_restamp.sh
# 1. Warm-up: stack8d's harness smoke (s8d_jobs.sh smoke def). The first decode prepare after a VM start took 267 s
#    (job 0667) and made stack8d fall back to O1 OFF / RR OFF; every later prepare takes 12-15 s.
# 2. Re-stamp, both halves in one warm run (stamp_jobs.sh restamp -> A2_DECISION). DIAGNOSTIC: it does not gate
#    chain S. Its failure is printed loudly, but the exit code of this line is the warm-up's alone (chain S hangs on it with '+').
set -uo pipefail
cd "$(dirname "$0")/../../../.."
echo "WARM_RESTAMP start $(date -u +%FT%TZ) $(md5sum problems/decode_layer/stack/stack9/warm_restamp.sh | cut -c1-8)"
bash problems/decode_layer/stack/s8d_jobs.sh smoke def; rc=$?
echo "WARM-UP rc=$rc $(date -u +%T)"
bash problems/decode_layer/stack/stamp/stamp_jobs.sh restamp; r2=$?
[ $r2 = 0 ] && echo "RESTAMP OK" || echo "RESTAMP FAILED rc=$r2 (diagnostic only: does not gate chain S)"
grep -h "^A2_DECISION\|^CMP" h200/results/s9_restamp/cmp.txt 2>/dev/null
echo "WARM_RESTAMP DONE $(date -u +%FT%TZ) warm-up rc=$rc"
exit $rc
