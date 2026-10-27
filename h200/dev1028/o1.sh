#!/usr/bin/env bash
# O1 -- compute-sanitizer (racecheck + synccheck + memcheck) on the attention r11 board's B33-64 routes.
#
# DEV_SESSION O1: "real-HW compute-sanitizer on attention r11_b B33-64 routes (WV9 static SYNC,
# merge_t<4)" -- both reviews only saw the sm_120 emulation.
# Shapes: batch 33/48/64, full layer, q_len 8, ctx 20000 (not in the board's _TABLE, so the r11 branch
# picks ("wv9", (132//b, (128,4,2,0,0), "t")) = static SYNC + merge_t). Step 0 profiles one eager call
# per shape and prints the kernel names as route evidence; steps 1-3 run one sanitizer tool each with
# --kernel-name regex:wv9 (covers wv9_kernel and wv9m_kernel), then the logs are summarised into one
# DECISION line.
#
# usage: bash h200/dev1028/o1.sh [driver args]          e.g. --shapes 33,64
# output: h200/results/dev1028/o1/ (o1_shapes.json, san_<tool>.log, o1_san.json, run.log)  -> fetch
# est: 5-8 min (prepare once per tool; the load_inline cache is warm after step 0)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
SAN="${OKC_SAN:-compute-sanitizer}"
DRV="$HERE/o1_attention_san.py"
OUT="${OKC_DEV1028_OUT:-$REPO/h200/results/dev1028}"
D="$OUT/o1"; mkdir -p "$D"
KNS="${O1_KNS:-regex=wv9}"
ARGS=("$@")
DRY=""
for a in "${ARGS[@]}"; do [ "$a" = "--dry-run" ] && DRY=1; done
t0=$(date +%s)
echo "[o1] $(date -u +%H:%M:%S) python=$("$PY" -V 2>&1) san=$("$SAN" --version 2>&1 | head -1) out=$D"

if [ -n "$DRY" ]; then
  "$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"; rc=${PIPESTATUS[0]}
  echo "[o1] rc=$rc (dry run)"; exit $rc
fi

echo "== step 0: route evidence (no sanitizer) =="
"$PY" "$DRV" --check-route "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"
route_rc=${PIPESTATUS[0]}

for tool in racecheck synccheck memcheck; do
  echo "== $tool ($KNS) =="
  if [ "$tool" = "memcheck" ]; then export PYTORCH_NO_CUDA_MEMORY_CACHING=1; else unset PYTORCH_NO_CUDA_MEMORY_CACHING; fi
  extra=(); [ "$tool" = racecheck ] && extra=(--racecheck-memcpy-async no)   # cp.async/mbarrier blind spot (gate_r11.sh; REVIEW_grok_r12b.md "O1 racecheck classification")
  "$SAN" --tool "$tool" "${extra[@]}" --kernel-name "$KNS" --launch-count 400 --target-processes all \
    "$PY" "$DRV" --no-check-route "${ARGS[@]}" >"$D/san_$tool.log" 2>&1
  rc=$?
  echo "  rc=$rc  $(grep -E 'ERROR SUMMARY' "$D/san_$tool.log" | tail -1)"
  if grep -q "ERR_NVGPUCTRPERM" "$D/san_$tool.log"; then
    echo "[o1] PROFILING BLOCKED: ERR_NVGPUCTRPERM on $tool"
  fi
  if [ $rc -ne 0 ] && ! grep -q "ERROR SUMMARY" "$D/san_$tool.log"; then
    echo "  (no sanitizer summary; tail:)"; tail -5 "$D/san_$tool.log" | sed 's/^/    /'
  fi
done

echo "== summarise =="
"$PY" "$DRV" --summarize "$D" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"
prc=${PIPESTATUS[0]}
echo "[o1] route rc=$route_rc summarise rc=$prc elapsed $(( $(date +%s) - t0 ))s"
exit $(( prc != 0 ? prc : route_rc ))
