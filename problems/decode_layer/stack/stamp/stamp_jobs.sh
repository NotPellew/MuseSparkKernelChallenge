#!/usr/bin/env bash
# Stamp probe (lab only): lever A falsifier + KernelLab L1, on the stamp lab copy of stack8d. From the repo root:
#   bash problems/decode_layer/stack/stamp/stamp_jobs.sh clock   # SM clock UNDER LOAD (nvidia-smi + spin): exit 4 unless steady >= 1800 MHz
#   bash problems/decode_layer/stack/stamp/stamp_jobs.sh run     # stamps at T 1/2/4/8/16 + stamp_sum.py decisions
# Fails loudly: exit 1 on an md5 mismatch, a non-zero step, a Traceback, STAMP DRV FAILED or STAMP_SUM FAILED;
# exit 4 if the SM clock under load is not steady (stamp_drv.py stability rule: >= 1800 MHz, min >= median - 15, no
# power / thermal bits, spin within 2 % of nvidia-smi; the box sits at 1830, 1980 is not reachable).
set -uo pipefail
cd "$(dirname "$0")/../../../.."
S=problems/decode_layer/stack/stamp
C=$S/cand_s8d_stamp.py
OUT=h200/results/s8d_stamp
mkdir -p $OUT
echo "STAMP JOB $1 start $(date -u +%FT%TZ)"
(cd $S && md5sum -c --quiet MD5SUMS) || { echo "MD5 MISMATCH vs stamp/MD5SUMS"; exit 1; }
echo "cand $(md5sum $C)" | tee $OUT/stamp_$1.txt
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
for d in $S/ext_cache/*/; do
  [ -d "$d" ] || continue
  n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,clocks.applications.graphics,clocks_event_reasons.active --format=csv 2>&1 | sed 's/^/(idle) /' | tee -a $OUT/stamp_$1.txt
case $1 in
  clock)
    # the lock belongs to the host (remote_dev.sh up runs h200/clock_gate.sh); here only a loaded readback:
    # nvidia-smi sampled during a warm 1 GiB read loop + a cycle-counted spin; exit 4 unless the stability rule holds
    timeout 300 python3 $S/stamp_drv.py --clock-only 2>&1 | tee $OUT/clock.log
    rc=${PIPESTATUS[0]}
    [ $rc = 0 ] && grep -q "^CLOCK OK" $OUT/clock.log || { echo "CLOCK CHECK FAILED rc=$rc"; exit $(( rc == 4 ? 4 : 1 )); }
    echo "STAMP JOB clock DONE fail=0"; exit 0 ;;
  run)
    timeout 900 python3 $S/stamp_drv.py $C $OUT --reps 30 > $OUT/drv.log 2>&1; rc=$?
    grep -E "^\[clock\]|^\[drv\]|^\[o1\]|^\[path\]|^FAIL|CLOCK|STAMP DRV" $OUT/drv.log | cut -c1-260
    FAIL=0
    if [ $rc != 0 ] || grep -q "Traceback" $OUT/drv.log || ! grep -q "^STAMP DRV OK" $OUT/drv.log; then
      echo "STAMP DRV step FAILED rc=$rc"; grep -A4 Traceback $OUT/drv.log | tail -6; FAIL=1
      [ $rc = 4 ] && exit 4
    fi
    python3 $S/stamp_sum.py $OUT > $OUT/summary.txt 2>&1 || FAIL=1
    cat $OUT/summary.txt
    grep -q "^STAMP_SUM OK" $OUT/summary.txt || { echo "STAMP_SUM not OK"; FAIL=1; }
    echo "STAMP JOB run DONE fail=$FAIL"; exit $FAIL ;;
  *) echo "usage: stamp_jobs.sh clock|run"; exit 2 ;;
esac
