#!/usr/bin/env bash
# WAR in-flight-load audit of the SUBMITTED files (preflight war column), one candidate at a time (<= 3 nvcc).
cd "$(dirname "$0")/../../.."
for f in problems/decode_layer/rebase/cand_vj_np2b.py problems/attention_decode/rebase/cand_vj_hard3.py \
         problems/moe_w4a16/rebase/cand_vj_hard5.py problems/prefill_layer/rebase/cand_vj_hard2b.py dev/r12/cand_r12_a.py; do
  n=$(basename "$f" .py)
  echo "== $(date -u +%T) $f $(md5sum "$f" | cut -c1-8)"
  .venv/bin/python dev/tools/preflight.py --jobs 3 "$f" > dev/research/war_audit/$n.txt 2>&1
  echo "rc=$? $(grep -c ' war ' dev/research/war_audit/$n.txt) kernel lines"
done
echo AUDIT_DONE
