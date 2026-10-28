#!/bin/bash
# Prefill hard1 gate. No set -e: a numeric miss still records the A/B cost.
# Queued as: bash problems/prefill_layer/rebase/run_hard1_gate.sh
# Do not put a pipe in the remote_dev queue command that launches this file.
cd "$(dirname "$0")/../../.."
date -u
echo "HARD1_GATE_START $(date -u +%FT%TZ)"
python3 -u problems/prefill_layer/rebase/vj_bigcheck.py numeric
echo "NUMERIC_RC:$?"
python3 -u problems/prefill_layer/rebase/vj_bigcheck.py soak
echo "SOAK_RC:$?"
python3 -u dev/tools/vj_ab.py run prefill --blocks 5 --reps 24 --out problems/prefill_layer/rebase/ab_hard1/hard1.json
echo "AB_RC:$?"
mkdir -p /tmp
SYNC_PAGE64=small compute-sanitizer --tool synccheck --print-limit 40 --kernel-name-exclude regex=flash \
  python3 -u problems/prefill_layer/rebase/vj_sync.py problems/prefill_layer/rebase/cand_vj_hard1.py \
  > /tmp/prefill_hard1_sync.log 2>&1
echo "SYNC_SAN_RC:$?"
python3 -u problems/prefill_layer/rebase/vj_sync.py --sync-log /tmp/prefill_hard1_sync.log
echo "SYNC_RC:$?"
echo "HARD1_GATE_END $(date -u +%FT%TZ)"
date -u
