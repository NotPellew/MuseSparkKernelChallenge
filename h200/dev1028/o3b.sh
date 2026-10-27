#!/usr/bin/env bash
# O3b -- DRAM bytes + achieved bandwidth per decode kernel, all measured shapes in ONE process.
#
# DEV_SESSION O3b: "DRAM bytes + achieved bandwidth per decode kernel (ncu dram__bytes_read.sum,
# gpu__time_duration.sum per kernel on the graph-replayed layer, T1 sliding/full + T16/T32)".
# Decides projection-bandwidth round vs fusion round (projections >= 3.9 TB/s -> the 1.5-3.1 TB/s
# claim, and idea I1, are dead).
#
# ncu: --cache-control none (a kernel that runs right after its producer may hit L2; `all` would force
# every read from DRAM), --profile-from-start off so the 3-4 min prepare is not profiled. The driver opens
# ONE torch.cuda.profiler.start()/stop() range per shape that contains exactly the marker + one eager
# kernel_fn call -- not make_input, not the graph capture, not the graph replays. The graph timings are
# taken OUTSIDE the range: an ncu-intercepted graph launch is replayed node by node and the event delta
# then measures the instrumented replay (~350 ms), which is what the 2026-10-27 run reported.
# The parser additionally keeps only the kernels of the timed call (h200/dev1028/o3b_reanalyze.py: OURS /
# EXCLUDE), so a name that slips into the range still cannot pollute the table.
# Profile then export: this ncu cannot write the CSV in the same pass as counters are collected.
#
# usage: bash h200/dev1028/o3b.sh [driver args]        e.g. --shapes 0,4 --reps 3
#        OKC_DEV1028_CC=all bash h200/dev1028/o3b.sh   (cold-before-every-kernel variant, pessimistic)
#        OKC_DEV1028_KN=1 bash h200/dev1028/o3b.sh     (also pass --kernel-name: fewer kernels profiled,
#                                                       faster, but a kernel missing from the regex is lost)
# output: h200/results/dev1028/o3b/ (o3b.ncu-rep, o3b_raw.csv, o3b_graph.json, o3b_bytes.json, run.log)
# est: 10-15 min (prepare 3-4 min + 4-5 shapes x ~30-60 s ncu)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
NCU="${OKC_NCU:-ncu}"
DRV="$HERE/o3b_decode_bytes.py"
OUT="${OKC_DEV1028_OUT:-$REPO/h200/results/dev1028}"
D="$OUT/o3b"; mkdir -p "$D"
CC="${OKC_DEV1028_CC:-none}"
METRICS="gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__bytes.sum.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,launch__grid_size,lts__t_bytes.sum"
# optional include filter (OKC_DEV1028_KN=1): every kernel of the decode layer + the shape marker
KN="regex:(lsk::lsk_kernel|moe::moe_gemm|moe::moe_combine|sl::sl_kernel|sl::sl_merge|wv9|bnd::|"
KN+="_skinny_kernel|_routing_kernel|_routing_align_kernel|_row_norm_kernel|_attn_boundary_kernel|"
KN+="_ffn_boundary_kernel|_post_expert_kernel|_l2pf_experts_kernel|mkw|dev1028_marker)"
KNARG=()
[ -n "${OKC_DEV1028_KN:-}" ] && KNARG=(--kernel-name "$KN" --kernel-name-base demangled)
ARGS=("$@")
DRY=""
for a in "${ARGS[@]}"; do [ "$a" = "--dry-run" ] && DRY=1; done
t0=$(date +%s)
echo "[o3b] $(date -u +%H:%M:%S) python=$("$PY" -V 2>&1) ncu=$("$NCU" --version 2>&1 | grep -i version | head -1) out=$D"

if [ -n "$DRY" ]; then
  "$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"; rc=${PIPESTATUS[0]}
  echo "[o3b] rc=$rc (dry run, no ncu)"; exit $rc
fi

echo "== ncu profile (one range per shape around the eager call, cache-control $CC, kernel filter ${#KNARG[@]}) =="
rm -f "$D/o3b.ncu-rep"
OKC_DEV1028_NCU=1 "$NCU" --target-processes all --clock-control none --profile-from-start off \
  --graph-profiling node --cache-control "$CC" --metrics "$METRICS" "${KNARG[@]}" \
  -f -o "$D/o3b" "$PY" "$DRV" "${ARGS[@]}" 2>&1 | tee -a "$D/run.log"
rc=${PIPESTATUS[0]}
if [ ! -f "$D/o3b.ncu-rep" ]; then
  if grep -q "ERR_NVGPUCTRPERM" "$D/run.log"; then
    echo "[o3b] PROFILING BLOCKED: ERR_NVGPUCTRPERM (counters not permitted in this container)"; exit 3
  fi
  echo "[o3b] ERROR: no $D/o3b.ncu-rep (ncu rc=$rc)"; exit 1
fi
echo "== ncu export (raw csv) =="
"$NCU" -i "$D/o3b.ncu-rep" --csv --page raw --print-units base >"$D/o3b_raw.csv" 2>>"$D/run.log"
if [ ! -s "$D/o3b_raw.csv" ]; then
  echo "[o3b] ERROR: empty $D/o3b_raw.csv (see run.log)"; exit 1
fi
echo "== parse =="
"$PY" "$DRV" --parse-dir "$D" 2>&1 | tee -a "$D/run.log"
prc=${PIPESTATUS[0]}
echo "[o3b] driver rc=$rc parse rc=$prc elapsed $(( $(date +%s) - t0 ))s"
exit $(( rc != 0 ? rc : prc ))
