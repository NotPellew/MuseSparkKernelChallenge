#!/usr/bin/env bash
set -u
cd /home/yannic/Documents/Repos/MuseSparkKernelChallenge
export CUDA_HOME=/usr/local/cuda-13.4
export PATH=/usr/local/cuda-13.4/bin:$PATH
PY=.venv-judge/bin/python
SCRIPT=dev/research/r11a_review_work/replay_review.py
CAND=dev/r11/cand_r11_a.py
OUT=dev/research/r11a_review_work
: > "$OUT/failure_status.log"
run_one() {
    local tag=$1
    local modules=$2
    local delay=$3
    echo "=== $tag modules=$modules delay=$delay start $(date -u +%FT%TZ)" | tee -a "$OUT/failure_status.log"
    "$PY" "$SCRIPT" "$CAND" --tag "$tag" --mock --reps 1 --scored-reps 1 \
        --fail "$modules" --fail-delay "$delay" > "$OUT/$tag.log" 2>&1
    local rc=$?
    echo "=== $tag exit=$rc end $(date -u +%FT%TZ)" | tee -a "$OUT/failure_status.log"
    tail -8 "$OUT/$tag.log" | tee -a "$OUT/failure_status.log"
}
run_one fail_lzk okc_lzk 20
run_one fail_lt okc_lt_ 20
run_one fail_lsk okc_lsk 20
run_one fail_rk okc_rk 20
run_one fail_all okc_lsk,okc_rk,okc_lzk,okc_lt_ 30
echo FAILURE_MATRIX_DONE | tee -a "$OUT/failure_status.log"
