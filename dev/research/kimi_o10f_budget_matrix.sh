#!/usr/bin/env bash
set -u
ROOT=/home/yannic/Documents/Repos/MuseSparkKernelChallenge
PY=$ROOT/.venv-judge/bin/python
SIM=$ROOT/problems/decode_layer/o11/budget_sim_o11.py
PLAIN=$ROOT/problems/decode_layer/cand_o10f_frozen.py
CZ=$ROOT/problems/decode_layer/cand_o10f_cz_frozen.py
OUT=$ROOT/dev/research/kimi_o10f_budget
mkdir -p "$OUT"
run() {
  local tag=$1 cand=$2 scale=$3 fail=$4 cases=$5 extra=${6:-}
  echo "START $tag $(date -u +%T)"
  "$ROOT/dev/gpurun" timeout 900 env CUDA_HOME=/usr/local/cuda-13.4 PATH=/usr/local/cuda-13.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONDONTWRITEBYTECODE=1 \
    "$PY" "$SIM" "$cand" --scale "$scale" --fail "$fail" --cases "$cases" --tag "$tag" \
    --est ms=52.2,swv=40.3 $extra > "$OUT/$tag.log" 2>&1
  local rc=$?
  echo "END $tag rc=$rc $(date -u +%T)"
}
for s in 1.00 1.12 1.15 1.30; do
  for f in none csl2 swv csl2,swv csl2,sl2 swv,wv8 swv,wv9 lt; do
    ff=$f
    [[ $f == none ]] && ff=""
    cases=none
    [[ $s == 1.15 && $f == csl2,swv ]] && cases=scored
    run "plain_x${s}_${f}" "$PLAIN" "$s" "$ff" "$cases"
  done
done
run plain_x1.30_all "$PLAIN" 1.30 csl2,swv,sl2,wv8,wv9,lt scored
for f in csl2,sl2 swv,wv8 swv,wv9; do
  run "plain_x0.85_${f}" "$PLAIN" 0.85 "$f" scored
done
for s in 1.00 1.12 1.15 1.30; do
  for f in none cz csl2,swv,cz; do
    ff=$f
    [[ $f == none ]] && ff=""
    cases=none
    [[ $s == 1.00 && $f == cz ]] && cases=scored
    [[ $s == 1.30 && $f == csl2,swv,cz ]] && cases=scored
    run "cz_x${s}_${f}" "$CZ" "$s" "$ff" "$cases" --cz-nocores
  done
done
echo MATRIX_DONE
