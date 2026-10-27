#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../../../.."
export CUDA_HOME=/usr/local/cuda-13.4
export PATH="$CUDA_HOME/bin:$PATH"
export O11_SKIP_LAB=1
PY=.venv-judge/bin/python
OUT=problems/decode_layer/o14/kimi_review/budget
mkdir -p "$OUT"
run() {
  local tag=$1 cand=$2 scale=$3 fail=$4 extra=${5:-}
  echo "== $tag"
  "$PY" -c "import sys; sys.path.insert(0, 'problems/decode_layer/o11'); import budget_sim_o11 as b; b.SLOW_S['mkw'] = 50.0; b.PREFIX = (('dl_mkw_', 'mkw'),) + b.PREFIX; b.main()" \
    "$cand" --scale "$scale" --fail "$fail" --cases scored --tag "$tag" --est ms=52.2,swv=45.5 $extra \
    > "$OUT/$tag.log" 2>&1
  echo "$tag exit $?"
}
P=problems/decode_layer/cand_o11a_frozen.py
C=problems/decode_layer/cand_o11a_cz_frozen.py
run plain_x0.85_none "$P" 0.85 ""
run plain_x1.00_none "$P" 1.00 ""
run plain_x1.00_mkw "$P" 1.00 mkw
run plain_x1.00_csl2_swv_mkw "$P" 1.00 csl2,swv,mkw
run plain_x1.15_none "$P" 1.15 ""
run plain_x1.15_mkw "$P" 1.15 mkw
run plain_x1.15_csl2_swv_mkw "$P" 1.15 csl2,swv,mkw
run plain_x1.30_none "$P" 1.30 ""
run plain_x1.30_all "$P" 1.30 csl2,swv,sl2,wv8,wv9,lt,mkw
run cz_x0.85_none "$C" 0.85 "" --cz-nocores
run cz_x1.00_none "$C" 1.00 "" --cz-nocores
run cz_x1.00_mkw "$C" 1.00 mkw --cz-nocores
run cz_x1.00_cz "$C" 1.00 cz --cz-nocores
run cz_x1.00_csl2_swv_mkw_cz "$C" 1.00 csl2,swv,mkw,cz --cz-nocores
run cz_x1.15_none "$C" 1.15 "" --cz-nocores
run cz_x1.30_none "$C" 1.30 "" --cz-nocores
run cz_x1.30_all "$C" 1.30 csl2,swv,sl2,wv8,wv9,lt,mkw,cz --cz-nocores
