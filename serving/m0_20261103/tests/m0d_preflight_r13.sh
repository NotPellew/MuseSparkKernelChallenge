#!/usr/bin/env bash
# Round 13: the M0d device-code preflight (dev/tools/preflight.py, judge nvcc 13.0, sm_90a, device-only), serially:
#   OKC_DET=0 (explicit) in all six serving states and OKC_DET absent (SC6) vs M0c's same build: device code must be IDENTICAL;
#   OKC_DET=1 (the M0d serving builds) in all six states vs M0c's same build: regs / spills / instruction counts.
#   OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 bash serving/m0_20261103/tests/m0d_preflight_r13.sh
# Receipts: serving/m0_20261103/preflight/<cand>.vs.<base>.r13.preflight.log; the SASS of every build is kept in
# $PREFLIGHT_DUMP_SASS (default /tmp/m0d_sass_r13) for tests/m0d_sass_inventory.py.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PF=serving/m0_20261103/preflight
export PREFLIGHT_DUMP_SASS="${PREFLIGHT_DUMP_SASS:-/tmp/m0d_sass_r13}"
rc_all=0
for pair in det0_sc6:sc6 det0_plain:plain det0_lut:lut det0_dai0_sc6:dai0_sc6 det0_dai0_plain:dai0_plain det0_dai0_lut:dai0_lut \
            detabsent_sc6:sc6 sc6:sc6 plain:plain lut:lut dai0_sc6:dai0_sc6 dai0_plain:dai0_plain dai0_lut:dai0_lut; do
  c="compile_m0d_${pair%%:*}" b="compile_m0c_${pair##*:}"
  avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  free=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  ((avail >= 10 && free >= 3)) || { echo "PREFLIGHT_R13 refused before $c: MemAvailable ${avail} GiB, / free ${free} GB"; exit 2; }
  log="$PF/$c.vs.$b.r13.preflight.log"
  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_NOLOCK=1 OKC_MEM=6G dev/gpurun .venv/bin/python dev/tools/preflight.py \
    "$PF/$c.py" --base "$PF/$b.py" --jobs 1 > "$log" 2>&1
  rc=$?
  echo "PREFLIGHT_R13 $c vs $b: rc $rc | $(grep -E '^VERDICT|device code' "$log" | tr '\n' ' ')"
  case "$c" in *det0*|*detabsent*) grep -q "device code  IDENTICAL" "$log" || rc_all=1 ;; *) ((rc == 0 || rc == 2)) || rc_all=1 ;; esac
done
echo "PREFLIGHT_R13 done rc_all=$rc_all"
exit "$rc_all"
