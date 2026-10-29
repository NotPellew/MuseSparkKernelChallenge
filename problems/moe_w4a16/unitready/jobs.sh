#!/bin/bash
# unitready box jobs (repo root on the box). usage: bash problems/moe_w4a16/unitready/jobs.sh smoke|phase|ab|gate [cand]
cd "$(dirname "$0")/../../.."
MODE=$1
CAND=$(readlink -f "${2:-problems/moe_w4a16/unitready/cand_ur_tg.py}")
U=problems/moe_w4a16/unitready
mkdir -p $U/results
date -u; echo "UR_JOB $MODE $CAND $(md5sum "$CAND" | cut -c1-8) start $(date -u +%FT%TZ)"
case $MODE in
  smoke)  # correctness of the WS builds (bs <= 16, custom J=1/2/3 and split cases) + the WGS shapes, vs hard5 outputs
    python3 -u $U/local_check.py "$CAND" --h200 ;;
  phase)  # OKC_DEBUG phase stamps: hard5(+stamps) vs candidate, bs 1 / 8 / 16 / 32
    python3 -u $U/phase_ur.py "$CAND" ;;
  ab)     # 6-block paired A/B vs hard5 + A/A, then abstat v2.1
    unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
    export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
    export AB_B_PATH="$CAND"
    export AB_AA_OLD="okc_moe_w4a16_v216h5_" AB_AA_NEW="okc_moe_w4a16_v216h5aa_"
    tag=$(basename "$CAND" .py)
    python3 -u dev/tools/vj_ab.py run moe --blocks 6 --reps 24 --out $U/results/ab_${tag}.json
    echo "AB_RC:$?"
    python3 -u dev/tools/abstat.py $U/results/ab_${tag}.json
    echo "ABSTAT_RC:$?" ;;
  gate)   # changing-input soak (incl. M=385), the M=385 empty tail, synccheck, memcheck (bs 1 / 8 / 16 WS builds)
    python3 -u problems/moe_w4a16/rebase/soak_change.py "$CAND"; echo "SOAK_RC:$?"
    python3 -u problems/moe_w4a16/rebase/gate_m385.py "$CAND"; echo "M385_RC:$?"
    compute-sanitizer --tool synccheck --print-limit 40 --kernel-name regex=moe_fused \
      python3 -u problems/moe_w4a16/rebase/vj_sync.py "$CAND" > $U/results/ur_sync.log 2>&1
    echo "SYNC_SAN_RC:$?"
    python3 -u problems/moe_w4a16/rebase/vj_sync.py --sync-log $U/results/ur_sync.log; echo "SYNC_RC:$?"
    compute-sanitizer --tool memcheck --print-limit 40 --kernel-name regex=moe_fused \
      python3 -u problems/moe_w4a16/rebase/vj_sync.py "$CAND" > $U/results/ur_mem.log 2>&1
    echo "MEM_SAN_RC:$?"; grep -E "ERROR SUMMARY|========= (Invalid|Error)" $U/results/ur_mem.log | head -5 ;;
  *) echo "mode: smoke|phase|ab|gate"; exit 2 ;;
esac
echo "UR_JOB $MODE end $(date -u +%FT%TZ)"
