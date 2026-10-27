#!/usr/bin/env bash
# O6 -- in-image BF16 GEMM libraries (deep_gemm, flashinfer) vs our cuBLASLt route, m=128/256.
#
# DEV_SESSION O6. Measures, on the judge's own weights/inputs and the judge's replay (cold-L2 flush +
# CUDA graph), the board file h200/candidates/bf16_proj/board1027/r11b_cand_r11_b.py against
# torch.matmul, deep_gemm.bf16_gemm_nt and flashinfer.mm_bf16, for all five projections at m=128/256.
# Every output goes through reference.check_implementation. Each library's import + first-call cost is
# measured in a fresh process with a hard 150 s cap (prepare() must stay under 300 s).
#
# usage: bash h200/dev1028/o6.sh [driver args]        e.g. --layers pooler --ms 128 --reps 3
# output: h200/results/dev1028/o6/ (run.log, jit_*.json, o6.json)  -> fetch
# est: 6-8 min (board prepare + 5 layers x 2 shapes x ~1 s)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
DRV="$HERE/o6_lib_gemm.py"
OUT="${OKC_DEV1028_OUT:-$REPO/h200/results/dev1028}"
D="$OUT/o6"; mkdir -p "$D"
ARGS=("$@")
DRY=""
for a in "${ARGS[@]}"; do [ "$a" = "--dry-run" ] && DRY=1; done
t0=$(date +%s)
echo "[o6] $(date -u +%H:%M:%S) python=$("$PY" -V 2>&1) out=$D"

if [ -z "$DRY" ]; then
  echo "== JIT/import probe (fresh process per library, hard cap ${JIT_HARD:-150}s) =="
  for lib in deep_gemm flashinfer flashinfer_cudnn; do
    rm -f "$D/jit_$lib.json"
    s=$(date +%s)
    timeout "${JIT_HARD:-150}" "$PY" "$DRV" --jit-probe "$lib" >"$D/jit_$lib.probe" 2>&1
    r=$?
    e=$(( $(date +%s) - s ))
    if [ $r -eq 124 ]; then
      printf '{"error": "timeout > %ss"}' "${JIT_HARD:-150}" >"$D/jit_$lib.json"
      echo "[jit] $lib TIMEOUT (${e}s) -> counted as over budget"
    elif [ $r -ne 0 ]; then
      "$PY" -c 'import json,sys; print(json.dumps({"error": open(sys.argv[1]).read()[-300:]}))' \
        "$D/jit_$lib.probe" >"$D/jit_$lib.json"
      echo "[jit] $lib FAILED after ${e}s (see $D/jit_$lib.probe)"
    else
      cp "$D/jit_$lib.probe" "$D/jit_$lib.json"
      echo "[jit] $lib ok, ${e}s wall: $(tail -1 "$D/jit_$lib.probe" | cut -c1-200)"
      tot=$(tail -1 "$D/jit_$lib.probe" | "$PY" -c 'import json,sys;print(int(float(json.load(sys.stdin).get("total_s") or 0)))' 2>/dev/null)
      if [ -n "${tot:-}" ] && [ "$tot" -gt 120 ]; then
        echo "[jit] WARNING $lib needs ${tot}s of prepare budget (> 120s cap): only worth it with a large win"
      fi
    fi
  done
  "$PY" "$DRV" --jit-merge "$D" >/dev/null 2>&1
fi

"$PY" "$DRV" "${ARGS[@]}" --jit "$D/jit.json" 2>&1 | tee -a "$D/run.log"
rc=${PIPESTATUS[0]}
echo "[o6] rc=$rc elapsed $(( $(date +%s) - t0 ))s"
exit $rc
