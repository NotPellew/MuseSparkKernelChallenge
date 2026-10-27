#!/usr/bin/env bash
# O2 -- compute-sanitizer (racecheck + synccheck + memcheck) on the MoE r19 board's mkw buckets.
#
# DEV_SESSION O2: "real-HW sanitizer on MoE r19_fc mkw buckets 256/512/1024/2048 (native wgmma, a4
# cold hybrid, W128/S=8 one-pass)" -- only judge-side coverage existed.
# The driver builds the mkw kernels without their (very slow) self-tests and runs ONE _kw_fused per
# shipped KW_TABLE entry (+ the all-mkw native pair at bs 256), each checked against the reference and
# with state["rdy"]==0. One sanitizer tool per process, --kernel-name regex:mkw; the logs are folded
# into one DECISION line.
#
# usage: bash h200/dev1028/o2.sh [driver args]        e.g. --buckets 256,2048 --no-native
# output: h200/results/dev1028/o2/ (o2_shapes.json, san_<tool>.log, o2_san.json, run.log)  -> fetch
# est: 10-14 min (mkw build+repack ~100-200 s in each of the 3 tool processes)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
SAN="${OKC_SAN:-compute-sanitizer}"
DRV="$HERE/o2_moe_san.py"
OUT="${OKC_DEV1028_OUT:-$REPO/h200/results/dev1028}"
D="$OUT/o2"; mkdir -p "$D"
KNS="${O2_KNS:-regex=mkw}"
ARGS=("$@")
DRY=""
for a in "${ARGS[@]}"; do [ "$a" = "--dry-run" ] && DRY=1; done
t0=$(date +%s)
echo "[o2] $(date -u +%H:%M:%S) python=$("$PY" -V 2>&1) san=$("$SAN" --version 2>&1 | head -1) out=$D"

if [ -n "$DRY" ]; then
  "$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"; rc=${PIPESTATUS[0]}
  echo "[o2] rc=$rc (dry run)"; exit $rc
fi

echo "== step 0: correctness pass, no sanitizer (also warms the extension build) =="
"$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"
crc=${PIPESTATUS[0]}

for tool in racecheck synccheck memcheck; do
  echo "== $tool ($KNS) =="
  if [ "$tool" = "memcheck" ]; then export PYTORCH_NO_CUDA_MEMORY_CACHING=1; else unset PYTORCH_NO_CUDA_MEMORY_CACHING; fi
  extra=(); [ "$tool" = racecheck ] && extra=(--racecheck-memcpy-async no)   # cp.async/mbarrier blind spot (gate_r11.sh; REVIEW_grok_r12b.md "O1 racecheck classification")
  OKC_DEV1028_SAN=1 "$SAN" --tool "$tool" "${extra[@]}" --kernel-name "$KNS" --launch-count 400 --target-processes all \
    "$PY" "$DRV" "${ARGS[@]}" >"$D/san_$tool.log" 2>&1
  rc=$?
  echo "  rc=$rc  $(grep -E 'ERROR SUMMARY' "$D/san_$tool.log" | tail -1)"
  if grep -q "ERR_NVGPUCTRPERM" "$D/san_$tool.log"; then
    echo "[o2] PROFILING BLOCKED: ERR_NVGPUCTRPERM on $tool"
  fi
  if ! grep -q "ERROR SUMMARY" "$D/san_$tool.log"; then
    echo "  (no sanitizer summary; tail:)"; tail -5 "$D/san_$tool.log" | sed 's/^/    /'
  fi
done

echo "== summarise =="
"$PY" "$DRV" --summarize "$D" 2>&1 | tee -a "$D/run.log"
prc=${PIPESTATUS[0]}
echo "[o2] correctness rc=$crc summarise rc=$prc elapsed $(( $(date +%s) - t0 ))s"
exit $(( prc != 0 ? prc : crc ))
