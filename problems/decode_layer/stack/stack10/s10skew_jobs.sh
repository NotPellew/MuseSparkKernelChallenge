#!/usr/bin/env bash
# stack10 skew-stress job (H200 dev box). From the repo root:
#   bash problems/decode_layer/stack/stack10/s10skew_jobs.sh all|smem|cases|compare|san      (exit 1 on any failure; exit 2 = STOP)
#   smem    = check 4 first: moe_fused<false> / <true> dynamic smem in the TINY2 and MID builds, cudaFuncGetAttributes + the real launch
#             (smem10.py). Expected 147,328 B. A MISMATCH makes the job exit 2 at once: nothing else runs ("all" stops here).
#   cases   = checks 1 + 2: skewed routing at T 8 / 9 / 16 (+ uneven 8-of-9 and 15-of-16), seven sides (stack10 O1 on / off / default,
#             stack9 on / off, stack8d default / O1 off): reference check, router ids + routing-weight bits, outputs, eager and graph
#             (skew10.py, then its compare phase, which is CPU only and also runs after a timeout)
#   san     = check 3: compute-sanitizer memcheck on moe_fused at T 9 / T 16 skew cases (san_skew.py), default file
# Pre-registered pass / fail rules: SKEW_README.md. Logs and results: h200/results/s10_skew/.
set -uo pipefail
FAIL=0
chk() {  # chk <rc> <log>: a non-zero rc or a Traceback in the log fails the step
  if [ "$1" != 0 ] || grep -q "Traceback" "$2"; then echo "STEP FAILED rc=$1 ($2)"; grep -A3 "Traceback\|Error" "$2" | tail -6; FAIL=1; fi
}
L=problems/decode_layer; S=$L/stack; SK=$S/stack10
(cd $SK && md5sum -c --quiet MD5SUMS) || { echo "MD5 MISMATCH vs stack10/MD5SUMS"; exit 1; }
(cd $SK && md5sum -c --quiet MD5SUMS_skew) || { echo "MD5 MISMATCH vs stack10/MD5SUMS_skew"; exit 1; }
MODE=${1:-all}
C=$SK/cand_stack10.py
D=${TORCH_EXTENSIONS_DIR:-/okc_cache/torch_ext}
export TORCH_EXTENSIONS_DIR=$D
for d in $S/stack10/ext_cache/*/ $S/stack9/ext_cache/*/ $S/ext_cache/*/ $L/v2b_t16/ext_cache/*/ $L/o1_nobarrier/ext_cache/*/ $L/np2rr_v2b/ext_cache/*/; do
  n=$(basename $d); [ -d $D/$n ] || { cp -a $d $D/$n && rm -f $D/$n/lock && echo "installed $n"; }
done
G=h200/results/s10_skew; mkdir -p $G
case $MODE in all|smem) rm -rf $G/smem ;; esac     # a rerun starts clean (skew10.py resumes only inside one job, after a trap)
case $MODE in all|cases) rm -rf $G/cases ;; esac
md5sum $C $SK/skewlib.py $SK/skew10.py $SK/smem10.py $SK/san_skew.py $S/repro/s10_o1on.py $S/repro/s10_o1off.py $S/repro/s9_o1on.py \
  $S/repro/s9_o1off.py $S/cand_stack8d.py $S/repro/s8d_o1off.py
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.limit --format=csv,noheader 2>/dev/null | head -1

step_smem() {
  echo "== smem (check 4) $(date -u +%T)"
  timeout 360 python3 $SK/smem10.py --out $G/smem > $G/smem.log 2>&1; r=$?
  grep -E "^\[smem\]|^SMEM" $G/smem.log | cut -c1-260
  if [ $r = 2 ]; then echo "S10SKEW STOP: smem mismatch (exit 2); no further checks"; echo "S10SKEW JOB smem STOP"; exit 2; fi
  if [ $r = 4 ]; then echo "smem: UNVERIFIED (nothing mismatched, but a measurement could not be made)"; FAIL=1
  else chk $r $G/smem.log; grep -q "^SMEM OK" $G/smem.log || { echo "smem: no SMEM OK line"; FAIL=1; }; fi
}

step_cases() {
  echo "== skew cases (checks 1 + 2) $(date -u +%T)"
  timeout 540 python3 $SK/skew10.py --out $G/cases --phase run > $G/cases_run.log 2>&1; r=$?
  echo "run rc=$r"; [ $r = 124 ] && { echo "skew run: TIMEOUT (partial results are compared and the missing pairs fail)"; FAIL=1; }
  grep -E "^\[skew10\]|^\[skew\]" $G/cases_run.log | cut -c1-260
  [ $r != 124 ] && chk $r $G/cases_run.log
  python3 $SK/skew10.py --out $G/cases --phase compare > $G/cases_compare.log 2>&1; r=$?
  echo "compare rc=$r"; cut -c1-300 $G/cases_compare.log
  grep -q "^SKEW10 ALL OK" $G/cases_compare.log || { echo "SKEW10 not ALL OK"; FAIL=1; }
}

step_san() {
  echo "== memcheck moe_fused, skew T9 / T16 (check 3) $(date -u +%T)"
  timeout 240 compute-sanitizer --tool memcheck --print-limit 20 --kernel-name kns=moe_fused python3 $SK/san_skew.py $C "S9,S16,U16" \
    > $G/san_memcheck.log 2>&1; r=$?
  chk $r $G/san_memcheck.log
  grep -q "ERROR SUMMARY: 0 errors" $G/san_memcheck.log || { echo "memcheck: errors or no summary"; FAIL=1; }
  grep -qE "^(FAIL|ERROR)" $G/san_memcheck.log && { echo "memcheck: FAIL lines"; FAIL=1; }
  grep -q "^SAN DONE" $G/san_memcheck.log || { echo "memcheck: no SAN DONE"; FAIL=1; }
  [ "$(grep -c '^PASS rr=True' $G/san_memcheck.log)" = 6 ] || { echo "memcheck: not 6 PASS-with-RR (3 cases x 2 calls)"; FAIL=1; }
  echo "rc=$r $(grep -c '^PASS rr=True' $G/san_memcheck.log) PASS-with-RR $(grep -cE '^(FAIL|ERROR)' $G/san_memcheck.log) FAIL"
  grep -E "^PASS|^FAIL|SAN |ERROR SUMMARY|error detected|Invalid|Program hit" $G/san_memcheck.log | cut -c1-260 | head -14
}

case $MODE in
  smem) step_smem ;;
  cases) step_cases ;;
  compare) python3 $SK/skew10.py --out $G/cases --phase compare > $G/cases_compare.log 2>&1; r=$?; cut -c1-300 $G/cases_compare.log
    grep -q "^SKEW10 ALL OK" $G/cases_compare.log || FAIL=1 ;;
  san) step_san ;;
  all) step_smem; step_cases; step_san ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
echo "S10SKEW JOB $MODE DONE fail=$FAIL"
[ $FAIL = 0 ] && echo "S10SKEW ALL OK"
exit $FAIL
