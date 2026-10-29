#!/bin/bash
# bs256 lab box jobs (repo root on the box). usage: bash problems/moe_w4a16/bs256/jobs.sh warm|smoke|ab|abseeds [cand]
cd "$(dirname "$0")/../../.."
MODE=$1
CAND=$(readlink -f "${2:-problems/moe_w4a16/bs256/cand_l2r.py}")
B=problems/moe_w4a16/bs256
mkdir -p $B/results
date -u; echo "B256_JOB $MODE $CAND $(md5sum "$CAND" | cut -c1-8) start $(date -u +%FT%TZ)"
case $MODE in
  warm)   python3 -u problems/moe_w4a16/unitready/warm_ur.py "$CAND" ;;
  smoke)  python3 -u $B/smoke_l2r.py "$CAND" ;;
  ab)     # 6-block paired A/B vs hard5 + A/A (order alternated by the harness), then abstat v2.1
    unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW
    export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
    export AB_B_PATH="$CAND"
    export AB_AA_OLD="okc_moe_w4a16_v216h5_" AB_AA_NEW="okc_moe_w4a16_v216h5aa_"
    tag=$(basename "$CAND" .py)
    python3 -u dev/tools/vj_ab.py run moe --blocks 6 --reps 24 --out $B/results/ab_${tag}.json
    echo "AB_RC:$?"
    python3 -u dev/tools/abstat.py $B/results/ab_${tag}.json
    echo "ABSTAT_RC:$?" ;;
  abseeds)  # multi-seed A/B vs hard5: the judge's case seeds + 2 split-expert seeds each at bs128 / 256 (found on this GPU)
    R=h200/results/opus_b256; mkdir -p $R
    python3 -u $B/find_split_seeds.py 2 7000 | tee $R/split_seeds.log
    SPLIT=$(grep '^AB_SEEDS_SPLIT=' $R/split_seeds.log | tail -1 | cut -d= -f2)
    [[ -n "$SPLIT" ]] || { echo "B256: no split seeds found"; exit 3; }
    unset AB_A_PATH AB_B_PATH AB_AA_OLD AB_AA_NEW AB_SEED_BASE
    export AB_A_PATH="$PWD/problems/moe_w4a16/rebase/cand_vj_hard5.py"
    export AB_B_PATH="$CAND"
    export AB_AA_OLD="okc_moe_w4a16_v216h5_" AB_AA_NEW="okc_moe_w4a16_v216h5aa_"
    export AB_SEEDS="judge,$SPLIT"
    echo "AB_SEEDS=$AB_SEEDS"
    tag=$(basename "$CAND" .py)
    python3 -u dev/tools/vj_ab.py run moe --blocks 6 --reps 24 --out $R/ab_seeds_${tag}.json
    echo "AB_RC:$?"
    python3 -u dev/tools/abstat.py $R/ab_seeds_${tag}.json
    echo "ABSTAT_RC:$?" ;;
  *) echo "mode: warm|smoke|ab|abseeds"; exit 2 ;;
esac
echo "B256_JOB $MODE end $(date -u +%FT%TZ)"
