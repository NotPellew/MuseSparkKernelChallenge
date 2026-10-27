#!/usr/bin/env bash
# O3 -- decode chain nsys timeline, all 12 scored shapes in ONE process (prepare is ~170-210 s).
#
# DEV_SESSION O3: per-kernel start/end, idle gaps between links, PDL overlap per shape under the
# judge's replay (gate -> cold-L2 flush -> CUDA graph), --cuda-graph-trace=node.
# Runs o3_decode_timeline.py under `nsys profile`, exports the cuda_gpu_trace CSV and parses it with
# o3_nsys_parse.py (span / busy / idle / overlap per shape, largest inter-link gaps, DECISION).
#
# usage: bash h200/dev1028/o3.sh [driver args]     e.g. --reps 8 --shapes 0,2,4
# output: h200/results/dev1028/o3/ (o3.nsys-rep, o3_cuda_gpu_trace.csv, o3_manifest.json,
#         o3_analysis.json, run.log)  -> fetch
# est: 8-12 min (prepare 3-4 min + 12 shapes x (input, capture, 5 replays) + nsys export)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
NSYS="${OKC_NSYS:-nsys}"
DRV="$HERE/o3_decode_timeline.py"
OUT="${OKC_DEV1028_OUT:-$REPO/h200/results/dev1028}"
D="$OUT/o3"; mkdir -p "$D"
TAG=o3
ARGS=("$@")
DRY=""
for a in "${ARGS[@]}"; do [ "$a" = "--dry-run" ] && DRY=1; done
t0=$(date +%s)
echo "[o3] $(date -u +%H:%M:%S) python=$("$PY" -V 2>&1) nsys=$("$NSYS" --version 2>&1 | tail -1) out=$D"

if [ -n "$DRY" ]; then
  "$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"; rc=${PIPESTATUS[0]}
  echo "[o3] rc=$rc (dry run, no nsys)"; exit $rc
fi

echo "== nsys profile (--trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi) =="
OKC_DEV1028_NSYS=1 "$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --force-overwrite true -o "$D/$TAG" "$PY" "$DRV" --tag "$TAG" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"
rc=${PIPESTATUS[0]}
if [ ! -f "$D/$TAG.nsys-rep" ]; then
  echo "[o3] ERROR: no $D/$TAG.nsys-rep (nsys failed, rc=$rc)"; exit 1
fi
echo "== nsys stats (cuda_gpu_trace csv) =="
"$NSYS" stats --report cuda_gpu_trace --format csv --force-export true -o "$D/$TAG" \
  "$D/$TAG.nsys-rep" >>"$D/run.log" 2>&1
CSV="$D/${TAG}_cuda_gpu_trace.csv"
if [ ! -f "$CSV" ]; then
  echo "[o3] ERROR: nsys stats produced no $CSV (see run.log)"; exit 1
fi
echo "== parse =="
"$PY" "$HERE/o3_nsys_parse.py" --csv "$CSV" --manifest "$D/${TAG}_manifest.json" \
  --json "$D/${TAG}_analysis.json" 2>&1 | tee -a "$D/run.log"
prc=${PIPESTATUS[0]}
echo "[o3] driver rc=$rc parse rc=$prc elapsed $(( $(date +%s) - t0 ))s"
exit $(( rc != 0 ? rc : prc ))
