#!/usr/bin/env bash
# O5b -- bf16 pooler byte model: is x re-read from DRAM or does it hit L2 (m=16, m=32, m=256)?
#
# DEV_SESSION O5b: "ncu dram__bytes_read.sum vs lts__t_bytes.sum on pooler m=16, m=32, m=256 (board
# kernels, cold L2) -- settles whether x re-reads hit DRAM (IDEAS_bf16 headline; Grok: L2 hits)".
# One process, one marker kernel per shape, one eager call inside the profiled region; the graph
# replays (judge-like, cold L2) are timed outside it. Compares DRAM read against the stored weight
# bytes (50.33 MB lskc at m 16/32, 67.11 MB BF16 at m 256) and prints a DECISION line.
#
# usage: bash h200/dev1028/o5b.sh [driver args]
#        OKC_DEV1028_CC=all bash h200/dev1028/o5b.sh     (cold-before-every-kernel upper bound)
# output: h200/results/dev1028/o5b/ (o5b.ncu-rep, o5b_raw.csv, o5b_graph.json, o5b_bytes.json, run.log)
# est: 6-9 min (bf16 board prepare + 3 shapes x ~30-60 s ncu)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
NCU="${OKC_NCU:-ncu}"
DRV="$HERE/o5b_pooler_bytes.py"
OUT="${OKC_DEV1028_OUT:-$REPO/h200/results/dev1028}"
D="$OUT/o5b"; mkdir -p "$D"
CC="${OKC_DEV1028_CC:-none}"
METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes.sum.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,launch__grid_size,lts__t_bytes.sum"
ARGS=("$@")
DRY=""
for a in "${ARGS[@]}"; do [ "$a" = "--dry-run" ] && DRY=1; done
t0=$(date +%s)
echo "[o5b] $(date -u +%H:%M:%S) python=$("$PY" -V 2>&1) ncu=$("$NCU" --version 2>&1 | grep -i version | head -1) out=$D"

if [ -n "$DRY" ]; then
  "$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"; rc=${PIPESTATUS[0]}
  echo "[o5b] rc=$rc (dry run, no ncu)"; exit $rc
fi

echo "== ncu profile (graph node, cache-control $CC, profile-from-start off) =="
rm -f "$D/o5b.ncu-rep"
OKC_DEV1028_NCU=1 "$NCU" --target-processes all --clock-control none --profile-from-start off \
  --graph-profiling node --cache-control "$CC" --metrics "$METRICS" \
  -f -o "$D/o5b" "$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"
rc=${PIPESTATUS[0]}
if [ ! -f "$D/o5b.ncu-rep" ]; then
  if grep -q "ERR_NVGPUCTRPERM" "$D/run.log"; then
    echo "[o5b] PROFILING BLOCKED: ERR_NVGPUCTRPERM (counters not permitted in this container)"; exit 3
  fi
  echo "[o5b] ERROR: no $D/o5b.ncu-rep (ncu rc=$rc)"; exit 1
fi
echo "== ncu export (raw csv) =="
"$NCU" -i "$D/o5b.ncu-rep" --csv --page raw --print-units base >"$D/o5b_raw.csv" 2>>"$D/run.log"
if [ ! -s "$D/o5b_raw.csv" ]; then
  echo "[o5b] ERROR: empty $D/o5b_raw.csv (see run.log)"; exit 1
fi
echo "== parse =="
"$PY" "$DRV" --parse-dir "$D" 2>&1 | tee -a "$D/run.log"
prc=${PIPESTATUS[0]}
echo "[o5b] driver rc=$rc parse rc=$prc elapsed $(( $(date +%s) - t0 ))s"
exit $(( rc != 0 ? rc : prc ))
