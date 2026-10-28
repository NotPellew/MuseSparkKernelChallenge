#!/bin/bash
set -e
cd "$(dirname "$0")/../../.."
CAND="$PWD/problems/moe_w4a16/chunked/cand_chunked.py"
OUT="$PWD/problems/moe_w4a16/chunked/results"
mkdir -p "$OUT"
python3 -u problems/moe_w4a16/rebase/soak_change.py "$CAND"
python3 -u problems/moe_w4a16/rebase/gate_m385.py "$CAND"
compute-sanitizer --tool synccheck --print-limit 40 --kernel-name regex=moe_fused \
  python3 -u problems/moe_w4a16/rebase/vj_sync.py "$CAND" > "$OUT/synccheck.log" 2>&1
python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log "$OUT/synccheck.log"
compute-sanitizer --tool memcheck --print-limit 40 --kernel-name regex=moe_fused \
  python3 -u problems/moe_w4a16/rebase/vj_sync.py "$CAND" > "$OUT/memcheck.log" 2>&1
python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log "$OUT/memcheck.log"
