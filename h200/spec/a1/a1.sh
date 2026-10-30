#!/usr/bin/env bash
# A1 (window B, Q1 sliding attention): per-step %globaltimer / clock64 stamps inside one KV tile + the finalize chain of the
# attention board kernel hard3 (h200/candidates/attention_decode/board1030_hard3, md5 8c222e43), at sd1 (batch 1 q_len 1 sliding)
# and sv1 (batch 1 q_len 8 sliding), standalone, 2 processes, cold-L2 graph replays. See README.md.
#   bash h200/spec/a1/a1.sh          env: OUT=... REPS=80
# One exclusive GPU job, ~8 min (process 1 compiles the stamped module if it is not cached: +2-3 min). A failing step does not stop the job.
set -uo pipefail
cd "$(dirname "$0")/../../.."
D=h200/spec/a1
OUT=${OUT:-h200/results/a1_attn_stamps}
REPS=${REPS:-80}
mkdir -p "$OUT"
echo "A1 start $(date -u +%FT%TZ)" | tee "$OUT/stamp.txt"
md5sum h200/candidates/attention_decode/board1030_hard3/cand_vj_hard3.py $D/a1_hard3_stamps.py | tee -a "$OUT/stamp.txt"
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.mem,clocks_event_reasons.active,power.limit --format=csv | tee -a "$OUT/stamp.txt"
# static audit (CPU): the stamped copy minus its stamps == hard3
python3 $D/a1_audit.py 2>&1 | tee "$OUT/audit.txt"
LOGGER=""
trap '[[ -n "$LOGGER" ]] && kill $LOGGER 2>/dev/null' EXIT
for k in 1 2; do
  echo "== process $k $(date -u +%T)"
  nvidia-smi --query-gpu=timestamp,clocks.sm,clocks_event_reasons.active,power.draw --format=csv,noheader -lms 100 > "$OUT/clk_p$k.csv" 2>&1 & LOGGER=$!
  tmo=900; [[ $k == 2 ]] && tmo=420
  timeout -k 10 $tmo python3 -u $D/a1_drv.py run --proc $k --reps "$REPS" --out "$OUT" > "$OUT/run_p$k.log" 2>&1; echo "rc=$?"
  kill $LOGGER 2>/dev/null; wait $LOGGER 2>/dev/null; LOGGER=""
  grep -h "A1_SHAPE\|A1_IDENT\|A1_REF_FAIL\|Traceback\|Error" "$OUT/run_p$k.log" | cut -c1-400
  python3 $D/a1_drv.py table "$OUT" > "$OUT/table.txt" 2>&1     # partial table after every process
done
cat "$OUT/table.txt"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,clocks_event_reasons.active --format=csv | tee -a "$OUT/stamp.txt"
echo "A1 DONE $(date -u +%FT%TZ)"
