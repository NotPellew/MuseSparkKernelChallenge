#!/usr/bin/env bash
# Local nvcc 13.0 preflight of every sweep variant against hard5.
# Holds the global compile slots only inside nvcc13 (3 jobs). Does not edit hard5.
set -u
cd "$(dirname "$0")/../../../.."
OUT=problems/moe_w4a16/push/sweep/results
mkdir -p "$OUT"
BASE=problems/moe_w4a16/rebase/cand_vj_hard5.py
cp "$BASE" problems/moe_w4a16/push/sweep/_war_base.py

run() {
  local name=$1 cand=$2
  shift 2
  echo "===== $(date -u +%H:%M:%SZ) START $name"
  OKC_NOLOCK=1 OKC_MEM=12G dev/gpurun .venv/bin/python dev/tools/preflight.py --jobs 3 "$cand" "$@" \
    > "$OUT/$name.preflight.txt" 2>&1
  echo "RC $name $?  $(date -u +%H:%M:%SZ)"
}

run hard5 problems/moe_w4a16/push/sweep/_war_base.py
mv -f problems/moe_w4a16/push/sweep/_war_base.preflight.json "$OUT/hard5.preflight.json"
rm -f problems/moe_w4a16/push/sweep/_war_base.py

for c in problems/moe_w4a16/push/sweep/cand_sw_mid_ns2.py \
         problems/moe_w4a16/push/sweep/cand_sw_mid_blk1.py \
         problems/moe_w4a16/push/sweep/cand_sw_t2_ns2.py \
         problems/moe_w4a16/push/sweep/cand_sw_t2_f1.py \
         problems/moe_w4a16/push/sweep/cand_sw_wgs_gs1.py \
         problems/moe_w4a16/push/sweep/cand_sw_wgs_gb16.py; do
  name=$(basename "$c" .py)
  run "$name" "$c" --base "$BASE"
done

python3 problems/moe_w4a16/push/sweep/war_diff.py "$OUT/hard5.preflight.json" \
  problems/moe_w4a16/push/sweep/cand_sw_mid_ns2.preflight.json \
  problems/moe_w4a16/push/sweep/cand_sw_mid_blk1.preflight.json \
  problems/moe_w4a16/push/sweep/cand_sw_t2_ns2.preflight.json \
  problems/moe_w4a16/push/sweep/cand_sw_t2_f1.preflight.json \
  problems/moe_w4a16/push/sweep/cand_sw_wgs_gs1.preflight.json \
  problems/moe_w4a16/push/sweep/cand_sw_wgs_gb16.preflight.json
echo "ALL_DONE $(date -u +%H:%M:%SZ)"
